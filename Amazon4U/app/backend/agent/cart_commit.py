"""Uninstalled cart bridge for trusted server callers.

The caller verifies the original session, shopper authorship, and that the
journal, page and focus belong to this request. Pass the currently verified
session again at finalization, using the same state database. Neither step
creates or renews a session. The prepared and bound objects are in-process
values from this module, not credentials or deserializable input. Do not build
or replace them from model, browser or other turn data. Neither a completion
object nor the executor's agent origin authenticates a request.

Retry finalization with the same bound turn and stable request key. This does
not deduplicate a new chat turn or persist a conversation journal. All cart
writers must use the versioned executor for the snapshot check to hold.
"""

import sqlite3
from dataclasses import dataclass

from ..cart_commands import (CART_LIMIT, Availability, CartCommand, CartCommandError, CartReceipt,
                             execute_cart_command, snapshot_cart_line)
from .cart_authority import AuthorizedCartCommand, ConversationFocus, resolve_cart_authority
from .context import ConversationJournal, PageContext
from .loop import CompletedTurn, ContextualCompletedTurn, ModelPort, TurnFailure, run_turn
from .tools import ArchiveReads


@dataclass(frozen=True)
class _PreparedCartRequest:
    session_id: str
    request_key: str
    question: str
    context: ConversationJournal
    page: PageContext | None
    focus: ConversationFocus | None
    authorized: AuthorizedCartCommand
    quantity: int
    version: int


@dataclass(frozen=True)
class _BoundCartTurn:
    prepared: _PreparedCartRequest
    turn: CompletedTurn | TurnFailure


def prepare_cart_request(db: sqlite3.Connection, *, session_id: str | None, request_key: str,
                         question: str, context: ConversationJournal | None = None,
                         page: PageContext | None = None, focus: ConversationFocus | None = None
                         ) -> _PreparedCartRequest | None:
    """Return no prepared write for text that does not authorize a cart command."""
    authorized = resolve_cart_authority(question, page=page, focus=focus)
    if authorized is None:
        return None
    if session_id is None:
        raise CartCommandError('session_inactive')
    if type(request_key) is not str or not request_key:
        raise ValueError('Expected a stable cart request key')
    quantity, version = snapshot_cart_line(db, session_id, authorized.asin)
    journal = ConversationJournal() if context is None else context
    return _PreparedCartRequest(session_id, request_key, question, journal, page, focus,
                                authorized, quantity, version)


def run_prepared_cart_turn(prepared: _PreparedCartRequest, model: ModelPort, archive: ArchiveReads) -> _BoundCartTurn:
    """Bind the actual loop result to its prepared request without a state transaction."""
    turn = run_turn(prepared.question, model, archive, context=prepared.context,
                    page=prepared.page, focus=prepared.focus)
    return _BoundCartTurn(prepared, turn)


def finalize_cart_turn(db: sqlite3.Connection, session_id: str | None, bound: _BoundCartTurn,
                       *, available: Availability) -> CartReceipt | None:
    """Commit only a matching staged command and return its committed receipt."""
    prepared, turn = bound.prepared, bound.turn
    if type(turn) is not ContextualCompletedTurn or turn.cart_command is None:
        return None
    if session_id != prepared.session_id:
        raise ValueError('The prepared cart request belongs to another session')
    authorized = prepared.authorized
    if turn.cart_command != authorized:
        raise ValueError('The staged cart command does not match the prepared request')
    # The expected version protects this quantity too. Undo cannot restore above the cap.
    if prepared.quantity > CART_LIMIT:
        raise CartCommandError('quantity_cap')
    command = CartCommand(authorized.operation, authorized.asin, 'agent', prepared.request_key,
                          authorized.amount, expected_version=prepared.version)
    return execute_cart_command(db, prepared.session_id, command, available=available)
