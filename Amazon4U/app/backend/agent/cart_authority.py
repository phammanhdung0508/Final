import re
from dataclasses import dataclass

from ..archive_catalog import ID
from ..cart_commands import Operation
from .context import PageContext, PageSelection, ProductPage


@dataclass(frozen=True)
class AuthorizedCartCommand:
    operation: Operation
    asin: str
    amount: int | None


@dataclass(frozen=True)
class ProposedCartCommand:
    operation: Operation
    asin: str
    amount: int | None


@dataclass(frozen=True)
class ConversationFocus:
    """Use a canonical ID only for an explicit, singular, shopper-visible focus."""

    product_id: str | None
    is_current: bool


_ORDINALS = {
    f'the {word} one': index
    for index, word in enumerate(('first', 'second', 'third', 'fourth',
                                  'fifth', 'sixth', 'seventh', 'eighth'))
}
_TARGETS = rf'{ID.pattern}|it|this'
_TARGET = rf'(?P<target>{_TARGETS})'
_ADD_TARGET = rf'(?P<target>{_TARGETS}|{"|".join(_ORDINALS)})'
_AMOUNT = r'(?P<amount>[1-9]|10)'
_GRAMMAR: tuple[tuple[Operation, re.Pattern[str]], ...] = tuple(
    (operation, re.compile(pattern, re.ASCII | re.IGNORECASE))
    for operation, pattern in (
        ('adjust', rf'add {_ADD_TARGET} to my cart'),
        ('adjust', rf'add {_AMOUNT} of {_TARGET} to my cart'),
        ('set', rf'set quantity of {_TARGET} to {_AMOUNT}'),
        ('remove', rf'remove {_TARGET} from my cart'),
    )
)


def _resolve_target(target: str, page: PageContext | None,
                    focus: ConversationFocus | None) -> str | None:
    if target in _ORDINALS:
        index = _ORDINALS[target]
        if type(page) is PageSelection and index < len(page.product_ids):
            return page.product_ids[index]
        return None
    if target not in ('it', 'this'):
        return target.upper()

    if page is not None and type(page) not in (ProductPage, PageSelection):
        return None
    page_id = page.product_id if type(page) is ProductPage else None
    if focus is None:
        return page_id
    if (type(focus) is not ConversationFocus or focus.is_current is not True
            or type(focus.product_id) is not str or not ID.fullmatch(focus.product_id)):
        return None
    if page_id is not None and page_id != focus.product_id:
        return None
    return focus.product_id


def resolve_cart_authority(text: str, *, page: PageContext | None = None,
                           focus: ConversationFocus | None = None) -> AuthorizedCartCommand | None:
    """Bind one whole current shopper imperative, or return no command.

    The host must verify authorship, current page order and focus before calling.
    Do not pass model output, raw browser context or an unverified page snapshot.
    Pass an ID-less focus for known ambiguity, not an absent focus that can fall
    back to a product page. The result grants no session access or provenance.

    Grammar allows ASCII case and spaces, one leading or trailing ``please``,
    and one trailing period. An unquantified add also accepts ``the first one``
    through ``the eighth one`` against the host's current ordered page.
    """
    if type(text) is not str or not text.isascii():
        return None
    text = re.sub(r' +', ' ', text.strip(' ').lower()).removesuffix('.')
    if text.startswith('please '):
        text = text.removeprefix('please ')
    else:
        text = text.removesuffix(' please')

    for operation, pattern in _GRAMMAR:
        match = pattern.fullmatch(text)
        if match is None:
            continue
        asin = _resolve_target(match['target'], page, focus)
        if asin is None:
            return None
        count = match.groupdict().get('amount')
        amount = int(count) if count is not None else 1 if operation == 'adjust' else None
        return AuthorizedCartCommand(operation, asin, amount)
    return None
