import json
from dataclasses import InitVar, asdict, dataclass, field
from typing import Literal

from ..archive_catalog import ID, PAGE_SIZE
from .fence import fence


MAX_JOURNAL_TURNS = 4
MAX_JOURNAL_BYTES = 512 * 1024
MAX_RECOMMENDATION_HISTORY = 48
MAX_COMPARE_PRODUCTS = 4
_PAGE_LIMITS = {'browse': PAGE_SIZE, 'compare': MAX_COMPARE_PRODUCTS}


@dataclass(frozen=True)
class CompletedExchange:
    question: str
    answer: str


@dataclass(frozen=True)
class ObservedSource:
    source_id: str
    kind: Literal['listing', 'review']
    fenced_excerpt: str
    review_id: int | None


@dataclass(frozen=True)
class ObservedItem:
    product_id: str
    fenced_title: str | None = None
    sources: tuple[ObservedSource, ...] = ()


@dataclass(frozen=True)
class ReadObservation:
    tool: Literal['search_products', 'get_product_details', 'get_reviews', 'get_page']
    items: tuple[ObservedItem, ...]


@dataclass(frozen=True)
class CommittedTurn:
    exchange: CompletedExchange
    observations: tuple[ReadObservation, ...]


class JournalEntryTooLarge(ValueError):
    pass


@dataclass(frozen=True)
class ConversationJournal:
    turns: tuple[CommittedTurn, ...] = ()
    shown_recommendation_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (type(self.shown_recommendation_ids) is not tuple
                or len(self.shown_recommendation_ids) > MAX_RECOMMENDATION_HISTORY
                or any(type(asin) is not str or not ID.fullmatch(asin)
                       for asin in self.shown_recommendation_ids)
                or len(set(self.shown_recommendation_ids)) != len(self.shown_recommendation_ids)):
            raise ValueError('Recommendation history must contain unique archive IDs.')
        turns = self.turns[-MAX_JOURNAL_TURNS:]
        sizes = tuple(len(json.dumps(asdict(turn), ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
                      for turn in turns)
        for start in range(len(turns)):
            remaining = sizes[start:]
            if sum(remaining) + len(remaining) + 1 <= MAX_JOURNAL_BYTES:  # JSON brackets and commas.
                object.__setattr__(self, 'turns', turns[start:])
                return
        if turns:
            raise JournalEntryTooLarge

    def append(self, turn: CommittedTurn) -> 'ConversationJournal':
        return ConversationJournal((*self.turns, turn), self.shown_recommendation_ids)

    def remember_recommendations(self, ids: tuple[str, ...]) -> 'ConversationJournal':
        combined = tuple(dict.fromkeys((*self.shown_recommendation_ids, *ids)))
        return ConversationJournal(self.turns, combined[-MAX_RECOMMENDATION_HISTORY:])


@dataclass(frozen=True)
class ProductPage:
    product_id: str
    title: InitVar[str]
    fenced_title: str = field(init=False)
    display_title: str = field(init=False)

    def __post_init__(self, title: str) -> None:
        if type(self.product_id) is not str or not ID.fullmatch(self.product_id):
            raise ValueError('Expected an archive page ID.')
        safe_title = fence(title, 160)
        object.__setattr__(self, 'fenced_title', safe_title.fenced)
        object.__setattr__(self, 'display_title', safe_title.text)


@dataclass(frozen=True)
class PageSelection:
    view: Literal['browse', 'compare']
    product_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.view) is not str or self.view not in _PAGE_LIMITS:
            raise ValueError('Expected a Browse or Compare page.')
        if type(self.product_ids) is not tuple or len(self.product_ids) > _PAGE_LIMITS[self.view]:
            raise ValueError('Expected a bounded tuple of archive page IDs.')
        ids = []
        for product_id in self.product_ids:
            if type(product_id) is not str:
                raise ValueError('Expected an archive page ID.')
            stripped = product_id.strip()
            canonical = stripped.upper()
            if not stripped.isascii() or not ID.fullmatch(canonical):
                raise ValueError('Expected an archive page ID.')
            ids.append(canonical)
        if len(set(ids)) != len(ids):
            raise ValueError('Expected distinct archive page IDs.')
        object.__setattr__(self, 'product_ids', tuple(ids))


PageContext = ProductPage | PageSelection


@dataclass(frozen=True)
class CompareNavigation:
    product_ids: tuple[str, ...]
