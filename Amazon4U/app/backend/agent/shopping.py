from dataclasses import asdict
from typing import Annotated, Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ..archive_catalog import Archive
from .context import CompareNavigation, PageContext, PageSelection, ProductPage
from .loop import CompletedTurn


class ShoppingQuestion(BaseModel):
    model_config = ConfigDict(extra='forbid')
    text: str = Field(min_length=1, max_length=2000)
    view: Literal['browse', 'product', 'listing', 'compare', 'other'] = 'other'
    product: str | None = Field(default=None, pattern=r'^[A-Z0-9]{10}$')
    ids: list[Annotated[str, Field(pattern=r'^[A-Z0-9]{10}$')]] = Field(default_factory=list, max_length=4)
    q: str = Field(default='', max_length=120)
    category: str = Field(default='', max_length=80)
    page: int = Field(default=1, ge=1, le=99999999)


def resolve_page(payload: ShoppingQuestion, shelf: Archive, *, storefront_order=False) -> PageContext | None:
    try:
        if payload.view == 'browse':
            page_ids = shelf.browse_page_ids if storefront_order and shelf.browse_page_ids is not None else shelf.page_ids
            return PageSelection('browse', tuple(page_ids(payload.q, payload.category, payload.page)))
        if payload.view == 'compare':
            return PageSelection('compare', tuple(payload.ids))
        if payload.view in ('product', 'listing') and payload.product:
            item, = shelf.listings([payload.product])
            return ProductPage(item['id'], item['title'])
    except (ValueError, HTTPException):
        return None
    return None


def shopping_reply(turn: CompletedTurn, compare: CompareNavigation | None = None) -> dict:
    return {'text': turn.text, 'cards': [asdict(card) for card in turn.cards],
            'sources': [asdict(source) for source in turn.sources],
            'compare': compare.product_ids if compare is not None else None}
