import re
from dataclasses import dataclass
from typing import Literal

from ..archive_catalog import Archive
from .cart_authority import ProposedCartCommand, resolve_cart_authority
from .context import CompareNavigation, PageContext, PageSelection, ProductPage
from .loop import CompletedTurn
from .tools import ProductCard


@dataclass(frozen=True)
class CompareFirst:
    count: int


LocalIntent = Literal['account', 'recommendations', 'product', 'compare_selection', 'cart', 'unsupported'] | CompareFirst


@dataclass(frozen=True)
class DemoShopper:
    label: str
    recommendations: tuple[ProductCard, ...]


@dataclass(frozen=True)
class LocalTurn(CompletedTurn):
    compare: CompareNavigation | None = None
    proposal: ProposedCartCommand | None = None


_COUNTS = {word: n for n, word in enumerate(('one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'), 1)}
_BASKET_ADD = re.compile(rf'put (?P<count>{"|".join(_COUNTS)}|[1-9]|10)(?: of (?:these|this|it))? in (?:my |the )?(?:basket|cart)')
_ADD_CURRENT = re.compile(r'add (?:(?:this|the|a) )?(?:product|item|this) to (?:my )?cart')
_FIRST = re.compile(r'compare (?:the )?first (two|three|four|[2-4])(?: (?:items|products|results))?')


def local_intent(text: str) -> LocalIntent | None:
    phrase = ' '.join(text.lower().split()).rstrip('?.!').removeprefix('please ').removesuffix(' please')
    if (_ADD_CURRENT.fullmatch(phrase)
            or re.search(r'\b(?:my (?:cart|basket)|quantity of|to (?:the|a) (?:cart|basket))\b', phrase)
            or _BASKET_ADD.fullmatch(phrase)):
        return 'cart'
    account_phrase = phrase.replace('logged in', 'signed in')
    if account_phrase in ('who am i', 'who am i signed in as', 'which account am i signed in to', 'am i signed in', 'what is my name'):
        return 'account'
    if re.fullmatch(r'(?:recommend (?:something|a product) for me|(?:show (?:me )?)?my (?:saved )?(?:recommendations|picks))', phrase):
        return 'recommendations'
    if re.fullmatch(r'what (?:(?:product|item|listing|instrument|guitar) )?am i (?:looking at|viewing)|what (?:product|item|listing) is this', phrase):
        return 'product'
    if re.fullmatch(r'compare(?: (?:my selection|(?:the |my )?selected products|these(?: (?:two|products))?))?', phrase):
        return 'compare_selection'
    first = _FIRST.fullmatch(phrase)
    if first:
        count = first[1]
        return CompareFirst(_COUNTS[count] if count in _COUNTS else int(count))
    if re.search(r'\b(?:who am i|signed in|my account|my (?:purchase )?history|my (?:purchases|recommendations|picks)|what i bought|my profile|'
                 r'i am looking at|what am i looking at|on this page|this (?:product|listing)|'
                 r'compare (?:the )?first|(?:put|add|remove|update) .*\b(?:cart|basket))\b', phrase):
        return 'unsupported'
    return None


def _cart_proposal(text: str, page: PageContext | None) -> ProposedCartCommand | None:
    phrase = text.strip(' ').lower().removesuffix('.').removeprefix('please ').removesuffix(' please')
    basket = _BASKET_ADD.fullmatch(phrase)
    if _ADD_CURRENT.fullmatch(phrase) and isinstance(page, ProductPage):
        text = 'add this to my cart'
    elif basket and text.isascii() and isinstance(page, ProductPage):
        count = basket['count']
        text = f'add {_COUNTS.get(count, count)} of this to my cart'
    authority = resolve_cart_authority(text, page=page)
    visible = (page.product_id,) if isinstance(page, ProductPage) else page.product_ids if isinstance(page, PageSelection) else ()
    if authority is None or authority.asin not in visible:
        return None
    return ProposedCartCommand(authority.operation, authority.asin, authority.amount)


def answer_local(intent: LocalIntent, text: str, page: PageContext | None, selected_ids: tuple[str, ...],
                 shelf: Archive, shopper: DemoShopper | None, signed_in: bool) -> LocalTurn:
    def reply(message: str, *, cards: tuple[ProductCard, ...] = (), compare: CompareNavigation | None = None,
              proposal: ProposedCartCommand | None = None) -> LocalTurn:
        return LocalTurn(message, cards, (), (), compare=compare, proposal=proposal)

    if intent in ('account', 'recommendations'):
        if shopper is None:
            return reply('No Fretline demo shopper is available in this demo.')
        if not signed_in:
            return reply('You are signed out of the Fretline demo shopper. Use Account to sign in.')
        if intent == 'account':
            return reply(f'You are signed in to Fretline as {shopper.label}.')
        if not shopper.recommendations:
            return reply('No saved recommendations are available for this demo shopper.')
        return reply('Here are your recommendations.', cards=shopper.recommendations)
    if intent == 'product':
        if isinstance(page, ProductPage):
            return reply(f'You are looking at {page.display_title}.')
        return reply('I cannot identify one product on this page. Open a product listing and ask again.')
    if intent == 'compare_selection' or isinstance(intent, CompareFirst):
        ids = selected_ids
        if isinstance(intent, CompareFirst):
            if not isinstance(page, PageSelection) or page.view != 'browse' or len(page.product_ids) < intent.count:
                return reply(f'Open a Browse page with at least {intent.count} catalog results, or select products and ask to compare your selection.')
            ids = page.product_ids[:intent.count]
        if len(ids) < 2 or len(set(ids)) != len(ids):
            return reply('Select two to four distinct products first, then ask to compare your selection.')
        if not all(shelf.contains(asin) for asin in ids):
            return reply('At least one of those listings is unavailable. Select available products and try again.')
        return reply(f'Opening Compare with {len(ids)} products.', compare=CompareNavigation(ids))
    if intent == 'cart':
        proposal = _cart_proposal(text, page)
        if proposal is None:
            return reply('No cart change was staged. Open one product listing and try "Put two of these in my basket."')
        return reply('Review the exact cart change before confirming.', proposal=proposal)
    return reply('I cannot do that from this question. Try asking what product you are looking at, who you are signed in as, or for your saved recommendations. You can also ask to compare your selection or stage a cart change from a product listing.')
