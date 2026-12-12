import json
import re
from dataclasses import dataclass, field, replace
from itertools import islice
from math import isfinite
from secrets import token_hex
from typing import Annotated, Callable, Literal
from unicodedata import normalize

from pydantic import (AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints,
                      ValidationError, model_validator)

from ..archive_catalog import CATEGORIES, ID, OTHER
from ..cart_commands import CART_LIMIT, Operation
from .cart_authority import AuthorizedCartCommand, ConversationFocus, ProposedCartCommand, resolve_cart_authority
from .context import (MAX_COMPARE_PRODUCTS, CompareNavigation, ObservedItem, ObservedSource,
                      PageContext, ProductPage, ReadObservation)
from .fence import fence
from .recommendations import RecommendationCatalog, RecommendationQuery


_MAX_CENTS = 2**63 - 1  # SQLite signed INTEGER.
_MAX_CARDS = 6
_MAX_REASON_CHARS = 140
_MAX_RESULT_BYTES = 16_384
_MAX_PAGE_TITLE_CHARS = 150
_REASON_MARKUP = re.compile(r'[<>\[\]`\\*_~]|&(?:#|[a-z][a-z0-9]*;)|^ *(?:#+|-+|\+|[0-9]+[.)])(?: |$)',
                            re.IGNORECASE)


def _integer(value) -> int:
    if type(value) is not int:
        raise ValueError('Expected an integer.')
    return value


def _utf8_text(value) -> str:
    if type(value) is not str:
        raise ValueError('Expected text.')
    value.encode('utf-8')
    return value


def _plain_reason(text: str) -> str:
    if not text.isprintable() or not fence(text, _MAX_REASON_CHARS).text or _REASON_MARKUP.search(normalize('NFKC', text)):
        raise ValueError('Expected a single line of plain text.')
    return text


_Category = Annotated[Literal['', *CATEGORIES, OTHER], BeforeValidator(_utf8_text)]
_ListingID = Annotated[str, StringConstraints(min_length=10, max_length=10, pattern=f'^{ID.pattern}$'),
                       BeforeValidator(_utf8_text)]
_Cents = Annotated[int, Field(ge=0, le=_MAX_CENTS), BeforeValidator(_integer)]


@dataclass(frozen=True)
class ArchiveReads:
    search: Callable[[str, str, int | None, int | None], list[dict]]
    details: Callable[[str], dict | None]
    reviews: Callable[[str, str], list[dict]]
    listings: Callable[[list[str]], list[dict]]


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class ToolCapability:
    name: str
    kind: Literal['read', 'present']
    description: str
    input_schema: dict[str, object]


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    name: str
    content: str


@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    product_id: str
    kind: Literal['listing', 'review']
    excerpt: str
    review_id: int | None


@dataclass(frozen=True)
class ProductCard:
    id: str
    title: str
    price: int | None
    category: str
    photo: str | None
    reason: str
    source_id: str | None
    label: str = 'Chosen by the assistant'


class _Args(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')

    @model_validator(mode='before')
    @classmethod
    def _plain_object(cls, value):
        if type(value) is not dict or len(value) > len(cls.model_fields) or any(type(key) is not str for key in value):
            raise ValueError('Expected a tool argument object.')
        return value


class _Search(_Args):
    q: Annotated[str, StringConstraints(max_length=120), BeforeValidator(_utf8_text)] = ''
    category: _Category = ''
    minimum: _Cents | None = None
    maximum: _Cents | None = None
    limit: Annotated[int, Field(ge=1, le=12), BeforeValidator(_integer)] = 12

    @model_validator(mode='after')
    def _budget_order(self):
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError('Minimum price exceeds maximum price.')
        return self


class _Details(_Args):
    id: _ListingID


class _Reviews(_Details):
    keyword: Annotated[str, StringConstraints(max_length=80), BeforeValidator(_utf8_text)] = ''
    limit: Annotated[int, Field(ge=1, le=5), BeforeValidator(_integer)] = 5


class _Pick(_Details):
    source_id: Annotated[str, StringConstraints(min_length=2, max_length=5, pattern=r'^s[1-9][0-9]{0,3}$'),
                         BeforeValidator(_utf8_text)]
    reason: Annotated[str, StringConstraints(min_length=1, max_length=_MAX_REASON_CHARS),
                      BeforeValidator(_utf8_text), AfterValidator(_plain_reason)]


def _card_objects(value) -> list:
    if type(value) is not list or not 1 <= len(value) <= _MAX_CARDS or any(type(pick) is not dict for pick in value):
        raise ValueError('Expected a bounded list of card objects.')
    return value


class _Show(_Args):
    picks: Annotated[list[_Pick], Field(min_length=1, max_length=_MAX_CARDS), BeforeValidator(_card_objects)]


class _ContextPick(_Pick):
    source_id: Annotated[str, StringConstraints(min_length=36, max_length=38,
                                                pattern=r'^s_[0-9a-f]{32}_[1-9][0-9]{0,2}$'),
                         BeforeValidator(_utf8_text)]


class _ContextShow(_Show):
    picks: Annotated[list[_ContextPick], Field(min_length=1, max_length=_MAX_CARDS), BeforeValidator(_card_objects)]


class _OpenCompare(_Args):
    product_ids: Annotated[list[_ListingID], Field(min_length=2, max_length=MAX_COMPARE_PRODUCTS)]

    @model_validator(mode='after')
    def _distinct_products(self):
        if len(set(self.product_ids)) != len(self.product_ids):
            raise ValueError('Expected distinct product IDs.')
        return self


class _CartQuantity(_Details):
    amount: Annotated[int, Field(ge=1, le=CART_LIMIT), BeforeValidator(_integer)]


class ToolRejected(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass
class _BatchEffects:
    cards: list[ProductCard]
    next_source: int
    observations: list[ReadObservation] = field(default_factory=list)
    compare: CompareNavigation | None = None
    cart_command: AuthorizedCartCommand | ProposedCartCommand | None = None


_TOOL_ERROR_GUIDANCE = {
    'unknown_tool': 'Choose one of the offered tools.',
    'invalid_tool': 'Check the offered tool schema and resend with valid arguments.',
    'unseen_product': 'Use a product ID from an earlier search result. Search first if needed.',
    'page_unavailable': 'This page could not be read. Ask which product the shopper means or search by name.',
    'compare_unavailable': 'These products could not be verified. Search again or ask which products to compare.',
    'compare_already_staged': 'Keep one Compare request per turn. Do not resend a request that succeeded earlier.',
    'cart_not_authorized': 'Match the cart action, product and quantity in the current shopper message. '
                           'Ask for a direct command if any part is unclear.',
    'cart_already_staged': 'Only one cart change can be staged per turn. Do not repeat a successfully staged request.',
    'cart_unavailable': 'The product could not be verified. Search again or ask the shopper which product they mean.',
    'unverified_reason': 'Use a source ID from an earlier detail or review result for the same product.',
    'batch_skipped': 'No results from this batch were applied. Resend any calls you still need.',
}


def _rejected_batch(calls: tuple[ToolCall, ...], rejected_id: str, rejected_code: str,
                    *, contextual: bool = False) -> tuple[ToolResult, ...]:
    results = []
    for call in calls:
        code = rejected_code if call.call_id == rejected_id else 'batch_skipped'
        guidance = _TOOL_ERROR_GUIDANCE[code]
        if contextual and code == 'unseen_product':
            guidance = 'Use an ID from retained evidence or an earlier result. For items on the page, call get_page first.'
        content = json.dumps({'error': {'code': code, 'guidance': guidance}}, separators=(',', ':'))
        results.append(ToolResult(call.call_id, call.name, content))
    return tuple(results)


def _archive_id(value: str) -> str:
    if not ID.fullmatch(value):
        raise ValueError('Invalid archive ID.')
    return value


def _count(value: int) -> int:
    if type(value) is not int or not 0 <= value <= _MAX_CENTS:
        raise ValueError('Invalid archive number.')
    return value


def _price(value: int | None) -> int | None:
    return None if value is None else _count(value)


def _card_text(value: str, limit: int) -> str:
    if type(value) is not str or not 0 < len(value) <= limit:
        raise ValueError('Invalid archive card text.')
    return value


def _review_window(body: str, keyword: str) -> str:
    body = body[:1200]
    match = re.search(re.escape(keyword), body, re.IGNORECASE) if keyword else None
    if match and match.end() > _MAX_REASON_CHARS:
        start = max(0, match.start() - 30)
        boundary = body.find(' ', start, match.start())
        return body[start if boundary == -1 else boundary + 1:]
    return body


class TurnTools:
    def __init__(self, archive: ArchiveReads, evidence: tuple[ReadObservation, ...] | None = None,
                 *, question: str, page: PageContext | None = None, focus: ConversationFocus | None = None,
                 cart_mode: Literal['off', 'direct', 'confirm'] = 'direct',
                 recommendations: RecommendationCatalog | None = None,
                 excluded_recommendations: tuple[str, ...] = (), compare_only: bool = False):
        self._archive = archive
        self._page = page
        self._cart_mode = cart_mode
        self._recommendations = recommendations
        self._excluded_recommendations = excluded_recommendations
        self._tools = _tool_registry(contextual=evidence is not None, allow_cart=cart_mode != 'off',
                                     recommendations=recommendations is not None, compare_only=compare_only)
        self._cart_authority = (resolve_cart_authority(question, page=page, focus=focus)
                                if evidence is not None and cart_mode == 'direct' else None)
        self._seen: set[str] = set()
        self._sources: dict[str, SourceRecord] = {}
        self._next_source = 1
        self._namespace: str | None = None
        self.cards: list[ProductCard] = []
        self.tool_status: list[str] = []
        self.observations: list[ReadObservation] = []
        self.compare: CompareNavigation | None = None
        self.cart_command: AuthorizedCartCommand | ProposedCartCommand | None = None
        self.recommendation_terminal = False
        self.recommendation_card_count = 0
        self.recommendation_title_relaxed = False
        if evidence is not None:
            self._remember(evidence)
            self._namespace = token_hex(16)
            while any(handle.startswith(f's_{self._namespace}_') for handle in self._sources):
                self._namespace = token_hex(16)

    def _remember(self, observations: list[ReadObservation] | tuple[ReadObservation, ...]) -> None:
        for observation in observations:
            for item in observation.items:
                self._seen.add(item.product_id)
                for source in item.sources:
                    excerpt = source.fenced_excerpt.removeprefix('<archive_data>').removesuffix('</archive_data>')
                    self._sources[source.source_id] = SourceRecord(
                        source.source_id, item.product_id, source.kind, excerpt, source.review_id)

    @property
    def cited_sources(self) -> tuple[SourceRecord, ...]:
        return tuple(self._sources[card.source_id] for card in self.cards if card.source_id is not None)

    def run_batch(self, calls: tuple[ToolCall, ...]) -> tuple[ToolResult, ...]:
        if any(call.name == 'recommend_products' for call in calls):
            if self._tools.get('recommend_products') is not _RECOMMEND_TOOL or self._recommendations is None:
                return _rejected_batch(calls, next(call.call_id for call in calls
                                                   if call.name == 'recommend_products'), 'unknown_tool')
            if len(calls) != 1:
                raise ToolRejected('invalid_batch')
            call = calls[0]
            try:
                query = RecommendationQuery.model_validate(call.arguments)
                effects = _BatchEffects(self.cards.copy(), self._next_source, compare=self.compare,
                                        cart_command=self.cart_command)
                self._recommend(query, effects)
                cards = effects.cards[len(self.cards):]
            except (ValidationError, KeyError, TypeError, ValueError):
                raise ToolRejected('invalid_tool') from None
            all_cards = self.cards + cards
            if (len(all_cards) > _MAX_CARDS
                    or len({card.id for card in all_cards}) != len(all_cards)):
                raise ToolRejected('invalid_tool')
            self.cards = effects.cards
            self.recommendation_terminal = True
            self.recommendation_card_count = len(cards)
            self.tool_status.append('recommend_products')
            return ()
        prepared = []
        contextual = self._namespace is not None
        for call in calls:
            tool = self._tools.get(call.name)
            if tool is None:
                return _rejected_batch(calls, call.call_id, 'unknown_tool')
            if type(call.arguments) is not dict:
                return _rejected_batch(calls, call.call_id, 'invalid_tool')
            try:
                args = tool.arguments.model_validate(call.arguments)
            except ValidationError:
                return _rejected_batch(calls, call.call_id, 'invalid_tool')
            prepared.append((call, tool, args))

        effects = _BatchEffects(self.cards.copy(), self._next_source, compare=self.compare,
                                cart_command=self.cart_command)
        results = []
        for call, tool, args in prepared:
            try:
                payload = tool.execute(self, args, effects)
            except ToolRejected as error:
                if error.code not in ('unseen_product', 'unverified_reason', 'page_unavailable',
                                      'compare_unavailable', 'compare_already_staged', 'cart_not_authorized',
                                      'cart_already_staged', 'cart_unavailable'):
                    raise
                if contextual:
                    self._next_source = effects.next_source
                return _rejected_batch(calls, call.call_id, error.code, contextual=contextual)
            content = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
            if len(content.encode('utf-8')) > _MAX_RESULT_BYTES:
                raise ValueError('Tool result exceeds the size limit.')
            results.append(ToolResult(call.call_id, call.name, content))


        # Only a subsequent model step can have seen this batch's evidence.
        self._remember(effects.observations)
        self._next_source = effects.next_source
        if contextual:
            self.observations.extend(effects.observations)
        self.cards = effects.cards
        self.compare = effects.compare
        self.cart_command = effects.cart_command
        self.tool_status.extend('cart_command_staged' if result.name in _CART_TOOLS else result.name for result in results)
        return tuple(results)

    def _require_seen(self, product_id: str) -> None:
        if product_id not in self._seen:
            raise ToolRejected('unseen_product')

    def _excerpt(self, effects: _BatchEffects, sources: list[ObservedSource], raw: str,
                 review_id: int | None = None) -> dict:
        text = fence(raw, _MAX_REASON_CHARS)
        if not text.text:
            return {'source_id': None, 'excerpt': text.fenced}
        prefix = 's' if self._namespace is None else f's_{self._namespace}_'
        source_id = f'{prefix}{effects.next_source}'
        effects.next_source += 1
        kind = 'listing' if review_id is None else 'review'
        sources.append(ObservedSource(source_id, kind, text.fenced, review_id))
        return {'source_id': source_id, 'excerpt': text.fenced}

    def _recommend(self, args: RecommendationQuery, effects: _BatchEffects) -> dict:
        if self._recommendations is None:
            raise ToolRejected('unknown_tool')
        selection = self._recommendations.choose(args, self._excluded_recommendations)
        self.recommendation_title_relaxed = selection.relaxed_title
        for row in selection.cards:
            effects.cards.append(ProductCard(id=row['id'], title=_card_text(row['title'], 1024),
                                             price=_price(row['price']), category=_card_text(row['category'], 80),
                                             photo=None if row['photo'] is None else _card_text(row['photo'], 2048),
                                             reason='', source_id=None, label='Recommended for you'))
        return {}

    def _search(self, args: _Search, effects: _BatchEffects) -> dict:
        rows = self._archive.search(args.q, args.category, args.minimum, args.maximum)[:args.limit]
        items = [{
            'id': _archive_id(row['id']),
            'title': fence(row['title'], 160).fenced,
            'category': fence(row['category'], 80).fenced,
            'price': _price(row['price']),
            'review_count': _count(row['review_count']),
        } for row in rows]
        effects.observations.append(ReadObservation(
            'search_products', tuple(ObservedItem(item['id'], item['title']) for item in items)))
        return {'items': items}

    def _get_page(self, _args: _Args, effects: _BatchEffects) -> dict:
        page = self._page
        if page is None:
            raise ToolRejected('page_unavailable')
        if isinstance(page, ProductPage):
            view, ids = 'product', (page.product_id,)
        else:
            view, ids = page.view, page.product_ids
        if not ids:
            raise ToolRejected('page_unavailable')
        rows = self._ordered_listings(ids, 'page_unavailable')
        if any(type(row.get('title')) is not str for row in rows):
            raise ToolRejected('page_unavailable')

        items = [{'id': row['id'], 'title': fence(row['title'], _MAX_PAGE_TITLE_CHARS).fenced} for row in rows]
        effects.observations.append(ReadObservation(
            'get_page', tuple(ObservedItem(item['id'], item['title']) for item in items)))
        return {'view': view, 'items': items}

    def _ordered_listings(self, ids: tuple[str, ...], rejection_code: str) -> list[dict]:
        try:
            rows = self._archive.listings(list(ids))
        except ValueError:
            raise ToolRejected(rejection_code) from None
        if type(rows) is not list or len(rows) != len(ids) or any(
            type(row) is not dict or type(row.get('id')) is not str or row['id'] != product_id
            for product_id, row in zip(ids, rows)
        ):
            raise ToolRejected(rejection_code)
        return rows

    def _open_compare(self, args: _OpenCompare, effects: _BatchEffects) -> dict:
        if effects.compare is not None:
            raise ToolRejected('compare_already_staged')
        ids = tuple(args.product_ids)
        for product_id in ids:
            self._require_seen(product_id)
        self._ordered_listings(ids, 'compare_unavailable')
        effects.compare = CompareNavigation(ids)
        return {'staged': True}

    def _stage_cart(self, operation: Operation, product_id: str, amount: int | None, effects: _BatchEffects) -> dict:
        authority = self._cart_authority
        if self._cart_mode == 'confirm':
            command = ProposedCartCommand(operation, product_id, amount)
        else:
            if authority is None or (operation, product_id, amount) != (authority.operation, authority.asin, authority.amount):
                raise ToolRejected('cart_not_authorized')
            command = authority
        if effects.cart_command is not None:
            raise ToolRejected('cart_already_staged')
        self._require_seen(product_id)
        self._ordered_listings((product_id,), 'cart_unavailable')
        effects.cart_command = command
        return {'requires_confirmation': True} if self._cart_mode == 'confirm' else {'staged': True}

    def _add_to_cart(self, args: _CartQuantity, effects: _BatchEffects) -> dict:
        return self._stage_cart('adjust', args.id, args.amount, effects)

    def _update_cart(self, args: _CartQuantity, effects: _BatchEffects) -> dict:
        return self._stage_cart('set', args.id, args.amount, effects)

    def _remove_from_cart(self, args: _Details, effects: _BatchEffects) -> dict:
        return self._stage_cart('remove', args.id, None, effects)

    def _details(self, args: _Details, effects: _BatchEffects) -> dict:
        self._require_seen(args.id)
        row = self._archive.details(args.id)
        if row is None or row['id'] != args.id:
            raise ValueError('Searched listing is missing.')
        sources: list[ObservedSource] = []
        payload = {
            'id': args.id,
            'title': fence(row['title'], 160).fenced,
            'category': fence(row['category'], 80).fenced,
            'price': _price(row['price']),
            'description': [self._excerpt(effects, sources, text) for text in row['description'][:4]],
            'features': [self._excerpt(effects, sources, text) for text in row['features'][:6]],
            'specs': [{'key': fence(key, 64).fenced, 'value': self._excerpt(effects, sources, str(value))}
                      for key, value in islice(row['specs'].items(), 8)
                      if type(value) in (str, int) or (type(value) is float and isfinite(value))],
            'histogram': {star: _count(row['histogram'].get(star, 0)) for star in range(1, 6)},
        }

        effects.observations.append(ReadObservation(
            'get_product_details', (ObservedItem(args.id, payload['title'], tuple(sources)),)))
        return payload

    def _reviews(self, args: _Reviews, effects: _BatchEffects) -> dict:
        self._require_seen(args.id)
        rows = self._archive.reviews(args.id, args.keyword)[:args.limit]
        sources: list[ObservedSource] = []
        reviews = [{
            'review_id': _count(row['id']),
            'stars': _count(row['stars']),
            'title': fence(row['title'], 120).fenced,
            'body': self._excerpt(effects, sources, _review_window(row['body'], args.keyword), _count(row['id'])),
        } for row in rows]
        effects.observations.append(ReadObservation(
            'get_reviews', (ObservedItem(args.id, sources=tuple(sources)),)))
        return {'id': args.id, 'reviews': reviews}

    def _show(self, args: _Show, effects: _BatchEffects) -> dict:
        ids = [pick.id for pick in args.picks]
        shown_ids = {card.id for card in effects.cards}
        if len(set(ids)) != len(ids) or shown_ids.intersection(ids) or len(effects.cards) + len(ids) > _MAX_CARDS:
            raise ToolRejected('invalid_tool')
        for pick in args.picks:
            self._require_seen(pick.id)
            source = self._sources.get(pick.source_id)
            if source is None or source.product_id != pick.id:
                raise ToolRejected('unverified_reason')

        rows = self._archive.listings(ids)
        for pick, row in zip(args.picks, rows, strict=True):
            if row['id'] != pick.id:
                raise ValueError('Listing lookup returned a different ID.')
            photo = row['photo']
            effects.cards.append(ProductCard(
                id=pick.id,
                title=_card_text(row['title'], 1024),
                price=_price(row['price']),
                category=_card_text(row['category'], 80),
                photo=None if photo is None else _card_text(photo, 2048),
                reason=pick.reason,
                source_id=pick.source_id,
            ))
        return {'shown': ids}


@dataclass(frozen=True)
class _Tool:
    kind: Literal['read', 'present']
    description: str
    arguments: type[_Args]
    execute: Callable[..., dict]


_TOOLS = {
    'search_products': _Tool('read', 'Search archive titles and categories. Price bounds are inclusive integer cents.',
                             _Search, TurnTools._search),
    'get_product_details': _Tool('read', 'Read listing details for a product returned by search.',
                                 _Details, TurnTools._details),
    'get_reviews': _Tool('read', 'Read archived review excerpts for a product returned by search.',
                         _Reviews, TurnTools._reviews),
    'show_products': _Tool('present',
                           'Show archive cards. Cite a source ID from an earlier detail or review result for the same '
                           'item. Use only that evidence to explain the pick in your own words in one line of plain text. '
                           'Distinguish listing facts from reviewer opinions and attribute opinions to reviewers. '
                           'Make no unsupported claims.',
                           _Show, TurnTools._show),
}


_CART_TOOLS = {
    'add_to_cart': _Tool('present', 'Stage adding the given amount to the cart, not setting the total. '
                         'Pass 1 if the shopper explicitly asks to add the item without a number.',
                         _CartQuantity, TurnTools._add_to_cart),
    'update_cart': _Tool('present', 'Stage setting the cart quantity to the exact amount requested by the shopper.',
                         _CartQuantity, TurnTools._update_cart),
    'remove_from_cart': _Tool('present', 'Stage removing the item from the cart entirely as requested by the shopper.',
                              _Details, TurnTools._remove_from_cart),
}


_RECOMMEND_TOOL = _Tool('present', 'Find unseen ranked products using category, brand, price, title, and explicit '
                        'include/exclude feature filters. Carry forward needs from recent conversation and update them '
                        'when corrected. Price bounds are integer hundredths. This is terminal; cards go directly to '
                        'the shopper, with no product details or tool result to inspect or repeat.',
                        RecommendationQuery, TurnTools._recommend)

_CONTEXT_TOOLS = {
    **_TOOLS,
    'get_product_details': replace(_TOOLS['get_product_details'],
                                   description='Read listing details for a product already returned by a tool.'),
    'get_reviews': replace(_TOOLS['get_reviews'],
                           description='Read archived review excerpts for a product already returned by a tool.'),
    'show_products': replace(_TOOLS['show_products'], arguments=_ContextShow),
    'get_page': _Tool('read', 'Read the products on the current page in displayed order.', _Args, TurnTools._get_page),
    'open_compare': _Tool('present', 'Stage Compare in the given order with 2 to 4 distinct product IDs from retained '
                          'evidence or earlier successful read results. Stage at most one Compare per turn.',
                          _OpenCompare, TurnTools._open_compare),
    **_CART_TOOLS,
}


def _tool_registry(*, contextual: bool, allow_cart: bool, recommendations: bool = False,
                   compare_only: bool = False) -> dict[str, _Tool]:
    if not contextual:
        return {} if compare_only else _TOOLS
    if compare_only:
        return {name: _CONTEXT_TOOLS[name] for name in ('get_page', 'get_product_details', 'get_reviews')}
    tools = dict(_CONTEXT_TOOLS if allow_cart else
                 {name: tool for name, tool in _CONTEXT_TOOLS.items() if name not in _CART_TOOLS})
    if recommendations:
        tools['recommend_products'] = _RECOMMEND_TOOL
    return tools


def tool_capabilities(*, contextual: bool = False, allow_cart: bool = True,
                      recommendations: bool = False, compare_only: bool = False) -> tuple[ToolCapability, ...]:
    tools = _tool_registry(contextual=contextual, allow_cart=allow_cart, recommendations=recommendations,
                           compare_only=compare_only)
    return tuple(ToolCapability(name, tool.kind, tool.description, tool.arguments.model_json_schema())
                 for name, tool in tools.items())
