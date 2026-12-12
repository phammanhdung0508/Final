import sqlite3
from collections import OrderedDict
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from secrets import token_urlsafe
from threading import Lock
from time import monotonic

from fastapi import Cookie, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from ..archive_catalog import Archive
from ..cart_commands import (CART_LIMIT, CartCommand, CartCommandError, execute_cart_command,
                             snapshot_cart_line, undo_cart_command)
from .cart_authority import ProposedCartCommand
from .observability import NoopTraceSink, TraceSink, TurnTrace, new_trace_id


OpenState = Callable[[], AbstractContextManager[sqlite3.Connection]]


class CartToken(BaseModel):
    model_config = ConfigDict(extra='forbid')
    token: str = Field(pattern=r'^[A-Za-z0-9_-]{43}$')


@dataclass(frozen=True)
class PendingCartChange:
    command: CartCommand
    title: str
    before: int
    after: int
    expires: float
    trace_id: str


class CartProposals:
    def __init__(self, shelf: Archive, open_state: OpenState, *, trace_sink: TraceSink | None = None):
        self.shelf = shelf
        self.open_state = open_state
        self.trace_sink = trace_sink or NoopTraceSink()
        self.pending: OrderedDict[str, PendingCartChange] = OrderedDict()
        self.lock = Lock()

    def publish(self, sid: str, proposed: ProposedCartCommand | None, *, trace_id: str | None = None) -> dict:
        with self.lock:
            self.pending.pop(sid, None)
            if proposed is None:
                return {}
            pending = self._prepare(sid, proposed, trace_id or new_trace_id())
            if pending is None:
                return {'cartIssue': f'No cart change to confirm. Check the item and the limit of {CART_LIMIT} per item.'}
            self.pending[sid] = pending
            if len(self.pending) > 16:
                self.pending.popitem(last=False)
            return {'cartProposal': {'token': pending.command.key, 'title': pending.title,
                                     'before': pending.before, 'after': pending.after}}

    def _prepare(self, sid: str, proposed: ProposedCartCommand, trace_id: str) -> PendingCartChange | None:
        try:
            item, = self.shelf.listings([proposed.asin])
            if item['id'] != proposed.asin:
                return None
            with self.open_state() as db:
                before, version = snapshot_cart_line(db, sid, proposed.asin)
        except (CartCommandError, ValueError):
            return None
        if proposed.operation == 'remove':
            after = 0
        elif proposed.amount is None:
            return None
        elif proposed.operation == 'set':
            after = proposed.amount
        else:
            after = before + proposed.amount
        if not (0 <= before <= CART_LIMIT and 0 <= after <= CART_LIMIT) or before == after:
            return None
        command = CartCommand(proposed.operation, proposed.asin, 'agent', token_urlsafe(32),
                              proposed.amount, expected_version=version)
        return PendingCartChange(command, item['title'], before, after, monotonic() + 300, trace_id)

    def mount(self, api: FastAPI, chat_path: str, guard: Callable[[Request], None]) -> None:
        @api.post(f'{chat_path}/cart/confirm')
        def confirm(payload: CartToken, request: Request, fretline: str | None = Cookie(None)):
            guard(request)
            with self.lock:
                pending = self.pending.get(fretline) if fretline else None
                if pending is None or payload.token != pending.command.key:
                    raise HTTPException(404, 'This cart proposal is not available')
                if monotonic() >= pending.expires:
                    raise HTTPException(404, 'This cart proposal expired')
                try:
                    with self.open_state() as db:
                        receipt = execute_cart_command(db, fretline, pending.command, available=self.shelf.contains)
                except CartCommandError as error:
                    if error.code == 'session_inactive':
                        raise HTTPException(404, 'This cart proposal is not available') from None
                    raise HTTPException(409, 'The cart changed. Ask for a new proposal.') from None
            self.trace_sink.record(TurnTrace(trace_id=new_trace_id(), event='cart_confirmation',
                                              route='local_action', intent='cart',
                                              result_status='completed', cart_outcome='confirmed'))
            return {'before': receipt.before, 'after': receipt.after, 'undoToken': receipt.undo_token}

        @api.post(f'{chat_path}/cart/undo')
        def undo(payload: CartToken, request: Request, fretline: str | None = Cookie(None)):
            guard(request)
            try:
                with self.open_state() as db:
                    receipt = undo_cart_command(db, fretline, payload.token, available=self.shelf.contains)
            except CartCommandError as error:
                if error.code == 'undo_not_found':
                    raise HTTPException(404, 'This cart change is not available') from None
                raise HTTPException(409, 'The cart changed. Undo did not replace the newer edit.') from None
            self.trace_sink.record(TurnTrace(trace_id=new_trace_id(), event='cart_undo',
                                              route='local_action', intent='cart',
                                              result_status='completed', cart_outcome='undone'))
            return {'quantity': receipt.after}
