from dataclasses import dataclass
from datetime import date
from typing import Literal


Source = Literal['amazon_review']


@dataclass(frozen=True)
class FeedbackRecord:
    id: str
    source: Source
    product_id: str
    product_title: str
    rating: int
    title: str
    text: str
    created_at_ms: int
    verified: bool
    helpful_votes: int


@dataclass(frozen=True)
class TopicMatch:
    topic_id: str
    topic_label: str
    rule_id: str
    matched_term: str


@dataclass(frozen=True)
class VocFilters:
    date_from: date | None = None
    date_to: date | None = None
    source: Source | None = None
    topic: str | None = None
    product_id: str | None = None
    ratings: tuple[int, ...] = ()
    verified: bool | None = None
    q: str = ''
    page: int = 1
    page_size: int = 25
    sort: Literal['date', 'helpfulness'] = 'date'


@dataclass(frozen=True)
class DateWindow:
    start: date
    end: date


@dataclass(frozen=True)
class ProductInvestigationScope:
    product_id: str
    window: DateWindow
    source: Source | None = None


@dataclass(frozen=True)
class ProductRatingCount:
    rating: int
    count: int


@dataclass(frozen=True)
class ProductTopicCount:
    topic_id: str
    volume: int


@dataclass(frozen=True)
class ProductInvestigationSummary:
    product_id: str
    product_title: str
    period: DateWindow
    volume: int
    rating_counts: tuple[ProductRatingCount, ...]
    topic_counts: tuple[ProductTopicCount, ...]


@dataclass(frozen=True)
class TopicCounts:
    topic_id: str
    label: str
    volume: int
    low_rated: int

    @property
    def low_share(self) -> float:
        return self.low_rated / self.volume if self.volume else 0.0


@dataclass(frozen=True)
class IssueDelta:
    topic_id: str
    label: str
    current: TopicCounts
    previous: TopicCounts
    delta_percentage_points: float
