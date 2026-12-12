"""Typed, local-only recommendation selection over rankings and the full archive."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import (BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints,
                      model_validator)

from ..archive_catalog import CATEGORIES, ID, OTHER


def _text(value):
    if type(value) is not str:
        raise ValueError('Expected text.')
    value.encode('utf-8')
    return value


_Category = Annotated[Literal['', *CATEGORIES, OTHER], BeforeValidator(_text)]


class RecommendationQuery(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')

    query: Annotated[str, StringConstraints(max_length=120), BeforeValidator(_text)] = Field(
        default='', description='Optional literal product or model title hint. Use the brand field for a brand. '
        'Do not put features or preferences here.')
    brand: Annotated[str, StringConstraints(max_length=80), BeforeValidator(_text)] = Field(
        default='', description='Exact product brand explicitly requested by the shopper. Match the catalog brand '
        'field or product title.')
    include_terms: list[Annotated[str, StringConstraints(min_length=1, max_length=48), BeforeValidator(_text)]] = Field(
        default_factory=list, max_length=6,
        description='Explicit wanted product features or uses from the current or recent shopper messages. '
        'Use short searchable terms, not inferred needs.')
    exclude_terms: list[Annotated[str, StringConstraints(min_length=1, max_length=48), BeforeValidator(_text)]] = Field(
        default_factory=list, max_length=6,
        description='Explicit product features the shopper ruled out in the current or recent messages.')
    category: _Category = Field(default='', description='An exact archive category, only when explicitly requested.')
    minimum: int | None = Field(default=None, ge=0, le=2**63 - 1,
                                 description='Inclusive price floor in integer hundredths; $100.00 is 10000. '
                                 'Leave unset unless the shopper gave a minimum.')
    maximum: int | None = Field(default=None, ge=0, le=2**63 - 1,
                                 description='Inclusive price ceiling in integer hundredths; $500.00 is 50000. '
                                 'Leave unset unless the shopper gave a maximum.')
    limit: int = Field(default=6, ge=1, le=6, description='Maximum number of matching ranked cards to return.')

    @model_validator(mode='before')
    @classmethod
    def _object(cls, value):
        if type(value) is not dict or any(type(key) is not str for key in value):
            raise ValueError('Expected a recommendation filter object.')
        return value

    @model_validator(mode='after')
    def _valid(self):
        if self.category not in ('', *CATEGORIES, OTHER):
            raise ValueError('Invalid category.')
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError('Invalid price range.')
        if self.brand != self.brand.strip():
            raise ValueError('Brand must not have surrounding whitespace.')
        if any(term != term.strip() for term in (*self.include_terms, *self.exclude_terms)):
            raise ValueError('Preference terms must not have surrounding whitespace.')
        include = [term.casefold() for term in self.include_terms]
        exclude = [term.casefold() for term in self.exclude_terms]
        if (len(set(include)) != len(include) or len(set(exclude)) != len(exclude)
                or set(include).intersection(exclude)):
            raise ValueError('Preference terms must be unique and cannot conflict.')
        return self


@dataclass(frozen=True)
class RecommendationSelection:
    cards: tuple[dict, ...]
    source: Literal['personalized', 'kg_only', 'popularity', 'archive_search', 'none']
    relaxed_title: bool = False


@dataclass(frozen=True)
class RecommendationCatalog:
    ranked_ids: tuple[str, ...]
    select: Callable[[tuple[str, ...], RecommendationQuery], list[dict]]
    kg_only_ids: tuple[str, ...] = ()
    popularity_ids: tuple[str, ...] = ()
    archive_search: Callable[[RecommendationQuery, tuple[str, ...]], list[dict]] | None = None

    def __post_init__(self):
        for label, ids in (('Recommendation', self.ranked_ids), ('KG-only fallback', self.kg_only_ids),
                           ('Popularity fallback', self.popularity_ids)):
            if type(ids) is not tuple or len(set(ids)) != len(ids):
                raise ValueError(f'{label} IDs must be an ordered tuple of unique ASINs.')
            if any(type(asin) is not str or not ID.fullmatch(asin) for asin in ids):
                raise ValueError(f'{label} IDs must be valid ASINs.')
        if not callable(self.select):
            raise ValueError('Recommendation selector must be callable.')
        if self.archive_search is not None and not callable(self.archive_search):
            raise ValueError('Archive recommendation search must be callable.')

    def choose(self, query: RecommendationQuery, exclude_ids: tuple[str, ...] = ()) -> RecommendationSelection:
        if (type(exclude_ids) is not tuple or any(type(asin) is not str or not ID.fullmatch(asin)
                                                  for asin in exclude_ids)):
            raise ValueError('Excluded recommendation IDs must be archive IDs.')
        excluded = set(exclude_ids)
        sources = (('personalized', self.ranked_ids), ('kg_only', self.kg_only_ids),
                   ('popularity', self.popularity_ids))
        for source, ids in sources:
            available = tuple(asin for asin in ids if asin not in excluded)
            if available:
                cards = [card for card in self.select(available, query) if card['id'] not in excluded]
                if cards:
                    return RecommendationSelection(tuple(cards), source)
        if self.archive_search is not None:
            cards = [card for card in self.archive_search(query, exclude_ids) if card['id'] not in excluded]
            if cards:
                return RecommendationSelection(tuple(cards[:query.limit]), 'archive_search')
        if query.query:
            broader = query.model_copy(update={'query': ''})
            for source, ids in sources[1:]:
                available = tuple(asin for asin in ids if asin not in excluded)
                if available:
                    cards = [card for card in self.select(available, broader) if card['id'] not in excluded]
                    if cards:
                        return RecommendationSelection(tuple(cards), source, relaxed_title=True)
            if self.archive_search is not None:
                cards = [card for card in self.archive_search(broader, exclude_ids) if card['id'] not in excluded]
                if cards:
                    return RecommendationSelection(tuple(cards[:broader.limit]), 'archive_search',
                                                   relaxed_title=True)
        return RecommendationSelection((), 'none', relaxed_title=bool(query.query))

    def cards(self, query: RecommendationQuery) -> list[dict]:
        return list(self.choose(query).cards)
