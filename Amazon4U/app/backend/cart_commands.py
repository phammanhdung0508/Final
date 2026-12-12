"""SQLite cart commands for trusted server callers. Origin is not authorization.

Initialize after the existing app state schema, even for a new database. Use an
idle sqlite3 connection with foreign keys enabled. This module owns the write
transaction. SQLite busy errors propagate. All cart writers must use this
module before version checks can be relied on. Do not mix old and new writers.

Pass the original session ID and a local, side-effect-free catalog membership
check for canonical ASINs. We check availability only when writing a nonzero
quantity. We neither create nor renew sessions. Commands and Undo require the
app's seven-day idle window, including replays. Keep their records until the
session is deleted. Request authorization and route and browser wiring are
outside this module.

Keys are scoped by (session, origin). Keep the key and command identical on
retry. For manual PATCH, pass the original canonical UUID string as the key.
A matching legacy PATCH raises legacy_replay so the adapter can return its old
response without making up a historical receipt. A mismatch raises key_conflict.
"""

import re
import secrets
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Literal


CART_LIMIT = 10
SESSION_TTL = 7 * 86400

Operation = Literal['adjust', 'set', 'remove']
Origin = Literal['manual', 'agent']
Availability = Callable[[str], bool]
ErrorCode = Literal['session_inactive', 'key_conflict', 'legacy_replay', 'stale_line',
                    'quantity_cap', 'quantity_below_zero', 'listing_unavailable',
                    'undo_not_found', 'undo_stale']


class CartCommandError(Exception):
    def __init__(self, code: ErrorCode):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class CartCommand:
    """Adjust uses a signed nonzero delta. Set uses an exact quantity. Remove takes neither."""

    operation: Operation
    asin: str
    origin: Origin
    key: str
    amount: int | None = None
    expected_version: int | None = None

    def __post_init__(self):
        if not isinstance(self.asin, str) or re.fullmatch(r'[A-Z0-9]{10}', self.asin) is None:
            raise ValueError('Expected a canonical ASIN')
        if self.origin not in ('manual', 'agent') or not isinstance(self.key, str) or not self.key:
            raise ValueError('Expected a trusted origin and nonempty key')
        if self.operation == 'remove':
            if self.amount is not None:
                raise ValueError('Remove takes no quantity or delta')
        elif (self.operation not in ('adjust', 'set') or type(self.amount) is not int
              or (self.operation == 'adjust' and not self.amount)):
            raise ValueError('Expected an exact integer quantity or nonzero delta')
        if self.expected_version is not None and (
            self.origin != 'agent' or type(self.expected_version) is not int or self.expected_version < 0
        ):
            raise ValueError('Only agent commands can check a nonnegative line version')


@dataclass(frozen=True)
class CartReceipt:
    asin: str
    before: int
    after: int
    version: int
    undo_token: str | None = None


@contextmanager
def _write_transaction(db: sqlite3.Connection) -> Iterator[None]:
    if db.in_transaction:
        raise ValueError('Cart commands require an idle connection')
    if db.execute('PRAGMA foreign_keys').fetchone()[0] != 1:
        raise ValueError('Cart commands require PRAGMA foreign_keys=ON')
    db.execute('BEGIN IMMEDIATE')
    try:
        yield
        db.execute('COMMIT')
    except BaseException:
        if db.in_transaction:
            db.execute('ROLLBACK')
        raise


def initialize_cart_commands(db: sqlite3.Connection) -> None:
    """Add the command tables without updating any existing state rows."""
    with _write_transaction(db):
        db.execute('''CREATE TABLE IF NOT EXISTS cart_line_versions (
            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            parent_asin TEXT NOT NULL, version INTEGER NOT NULL CHECK(version > 0),
            PRIMARY KEY(session_id, parent_asin))''')
        db.execute('''CREATE TABLE IF NOT EXISTS cart_command_receipts (
            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            origin TEXT NOT NULL, command_key TEXT NOT NULL, parent_asin TEXT NOT NULL,
            operation TEXT NOT NULL, amount INTEGER, expected_version INTEGER,
            before_quantity INTEGER NOT NULL, after_quantity INTEGER NOT NULL,
            line_version INTEGER NOT NULL, undo_token TEXT UNIQUE, undo_version INTEGER,
            PRIMARY KEY(session_id, origin, command_key))''')


def _session_active(db: sqlite3.Connection, session_id: str | None) -> bool:
    return db.execute('SELECT 1 FROM sessions WHERE id=? AND last_used>=?',
                      (session_id, int(time.time()) - SESSION_TTL)).fetchone() is not None


def _line(db: sqlite3.Connection, session_id: str, asin: str) -> tuple[int, int]:
    quantity, version = db.execute('''SELECT
        COALESCE((SELECT quantity FROM cart_items WHERE session_id=? AND parent_asin=?), 0),
        COALESCE((SELECT version FROM cart_line_versions WHERE session_id=? AND parent_asin=?), 0)''',
        (session_id, asin, session_id, asin)).fetchone()
    return quantity, version


def snapshot_cart_line(db: sqlite3.Connection, session_id: str, asin: str) -> tuple[int, int]:
    """Read (quantity, version) of an active session's line without holding a transaction."""
    if db.in_transaction:
        raise ValueError('Cart snapshots require an idle connection')
    if not _session_active(db, session_id):
        raise CartCommandError('session_inactive')
    return _line(db, session_id, asin)


def _write_line(db: sqlite3.Connection, session_id: str, asin: str, quantity: int,
                version: int, available: Availability) -> None:
    if quantity:
        if not available(asin):
            raise CartCommandError('listing_unavailable')
        db.execute('''INSERT INTO cart_items(session_id, parent_asin, quantity) VALUES (?, ?, ?)
            ON CONFLICT(session_id, parent_asin) DO UPDATE SET quantity=excluded.quantity''',
            (session_id, asin, quantity))
    else:
        db.execute('DELETE FROM cart_items WHERE session_id=? AND parent_asin=?', (session_id, asin))
    db.execute('''INSERT INTO cart_line_versions(session_id, parent_asin, version) VALUES (?, ?, ?)
        ON CONFLICT(session_id, parent_asin) DO UPDATE SET version=excluded.version''',
        (session_id, asin, version))


def _resulting_quantity(command: CartCommand, before: int) -> int:
    if command.operation == 'remove':
        return 0
    amount = command.amount
    assert amount is not None
    if command.operation == 'adjust':
        after = before + amount
        if before == 0 and amount == -1 and command.origin == 'manual':
            return 0
        if after > CART_LIMIT and amount < 0:
            return after
    else:
        after = amount
    if after < 0:
        raise CartCommandError('quantity_below_zero')
    if after > CART_LIMIT:
        raise CartCommandError('quantity_cap')
    return after


def execute_cart_command(db: sqlite3.Connection, session_id: str | None, command: CartCommand,
                         *, available: Availability) -> CartReceipt:
    """Commit a new write or replay its original receipt, not the current line.

    A line has version zero until its first executor write, even on an old cart.
    Each accepted new command advances the version, even if the quantity stays
    the same. Deltas are exact except for manual -1 at zero. Only negative deltas
    can leave a legacy line above the cap.
    """
    with cart_command_transaction(db) as execute:
        return execute(session_id, command, available=available)


@contextmanager
def cart_command_transaction(db: sqlite3.Connection) -> Iterator[partial[CartReceipt]]:
    """Let callers prepare the session and read the current quantity under the write lock."""
    with _write_transaction(db):
        yield partial(_execute_cart_command, db)


def _execute_cart_command(db: sqlite3.Connection, session_id: str | None, command: CartCommand,
                          *, available: Availability) -> CartReceipt:
    if session_id is None or not _session_active(db, session_id):
        raise CartCommandError('session_inactive')
    key = (session_id, command.origin, command.key)
    fingerprint = (command.asin, command.operation, command.amount, command.expected_version)
    prior = db.execute('''SELECT parent_asin, operation, amount, expected_version,
        before_quantity, after_quantity, line_version, undo_token
        FROM cart_command_receipts WHERE session_id=? AND origin=? AND command_key=?''', key).fetchone()
    if prior is not None:
        if prior[:4] != fingerprint:
            raise CartCommandError('key_conflict')
        return CartReceipt(command.asin, *prior[4:])
    if command.origin == 'manual':
        legacy = db.execute('SELECT parent_asin, delta FROM cart_actions WHERE session_id=? AND action_id=?',
                            (session_id, command.key)).fetchone()
        if legacy is not None:
            if command.operation == 'adjust' and tuple(legacy) == (command.asin, command.amount):
                raise CartCommandError('legacy_replay')
            raise CartCommandError('key_conflict')
    before, version = _line(db, session_id, command.asin)
    if command.expected_version is not None and version != command.expected_version:
        raise CartCommandError('stale_line')
    after = _resulting_quantity(command, before)
    version += 1
    token = secrets.token_urlsafe(32) if command.origin == 'agent' and before != after else None
    _write_line(db, session_id, command.asin, after, version, available)
    db.execute('''INSERT INTO cart_command_receipts(session_id, origin, command_key, parent_asin,
        operation, amount, expected_version, before_quantity, after_quantity, line_version, undo_token)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''', (*key, *fingerprint, before, after, version, token))
    return CartReceipt(command.asin, before, after, version, token)


def undo_cart_command(db: sqlite3.Connection, session_id: str | None, token: str | None,
                      *, available: Availability) -> CartReceipt:
    """Restore the prior quantity only at the original post-version.

    Undo cannot restore an over-cap or unavailable nonzero line. Such failures
    do not consume the token. A successful Undo replays its original receipt.
    """
    with _write_transaction(db):
        if session_id is None or not token or not _session_active(db, session_id):
            raise CartCommandError('undo_not_found')
        committed = db.execute('''SELECT parent_asin, before_quantity, after_quantity, line_version, undo_version
            FROM cart_command_receipts WHERE session_id=? AND undo_token=?''', (session_id, token)).fetchone()
        if committed is None:
            raise CartCommandError('undo_not_found')
        asin, restore, before, committed_version, undo_version = committed
        if undo_version is not None:
            return CartReceipt(asin, before, restore, undo_version)
        _, version = _line(db, session_id, asin)
        if version != committed_version:
            raise CartCommandError('undo_stale')
        if restore > CART_LIMIT:
            raise CartCommandError('quantity_cap')
        version += 1
        _write_line(db, session_id, asin, restore, version, available)
        db.execute('UPDATE cart_command_receipts SET undo_version=? WHERE session_id=? AND undo_token=?',
                   (version, session_id, token))
        return CartReceipt(asin, before, restore, version)
