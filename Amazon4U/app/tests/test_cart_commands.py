import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import FrozenInstanceError, replace
from threading import Event

import pytest

from backend.cart_commands import (
    CartCommand,
    CartCommandError,
    CartReceipt,
    execute_cart_command,
    initialize_cart_commands,
    undo_cart_command,
)
from backend.store_api import STATE, TTL


A = 'B000000001'
B = 'B000000002'
SESSION = 'shopper'
OTHER = 'other'
LEGACY_KEY = '00000000-0000-0000-0000-000000000001'
AVAILABLE = frozenset({A, B}).__contains__
UNAVAILABLE = frozenset().__contains__


def connect(path, **kwargs):
    db = sqlite3.connect(path, **kwargs)
    db.execute('PRAGMA foreign_keys=ON')
    return closing(db)


def create_app_state(db):
    db.executescript(STATE)
    now = int(time.time())
    with db:
        db.executemany('INSERT INTO sessions(id, created, last_used) VALUES (?, ?, ?)',
                       [(sid, now, now) for sid in (SESSION, OTHER)])


@pytest.fixture
def state_path(tmp_path):
    path = tmp_path / 'state.sqlite'
    with connect(path) as db:
        create_app_state(db)
        initialize_cart_commands(db)
    return path


@pytest.fixture
def db(state_path):
    with connect(state_path) as connection:
        yield connection


def command(key, operation='adjust', amount=1, *, asin=A, origin='manual', expected_version=None):
    return CartCommand(operation=operation, asin=asin, origin=origin, key=key, amount=amount,
                       expected_version=expected_version)


def execute(db, action, *, session=SESSION, available=AVAILABLE):
    return execute_cart_command(db, session, action, available=available)


def undo(db, token, *, session=SESSION, available=AVAILABLE):
    return undo_cart_command(db, session, token, available=available)


def cart(db, session=SESSION):
    return dict(db.execute('SELECT parent_asin, quantity FROM cart_items WHERE session_id=?',
                           (session,)))


def test_execute_add_set_remove_and_cap(db):
    assert execute(db, command('add', amount=8)) == CartReceipt(A, 0, 8, 1)
    assert execute(db, command('add2', amount=2)) == CartReceipt(A, 8, 10, 2)
    with pytest.raises(CartCommandError, match='^quantity_cap$'):
        execute(db, command('overfill', amount=2))
    assert cart(db) == {A: 10}
    assert execute(db, command('set', 'set', 3)) == CartReceipt(A, 10, 3, 3)
    assert execute(db, command('overfill', amount=2)) == CartReceipt(A, 3, 5, 4)
    assert execute(db, command('remove', 'remove', None)) == CartReceipt(A, 5, 0, 5)
    assert cart(db) == {}
    assert execute(db, command('decrement-empty', amount=-1)) == CartReceipt(A, 0, 0, 6)
    assert execute(db, command('reinsert')) == CartReceipt(A, 0, 1, 7)


@pytest.mark.parametrize('fields', [
    {'asin': 'b000000001'}, {'amount': True}, {'amount': 1.5}, {'amount': 0}, {'key': ''},
    {'operation': 'remove'}, {'origin': 'model'}, {'expected_version': 0},
    {'origin': 'agent', 'expected_version': -1},
])
def test_cart_command_rejects_noncanonical_shape(fields):
    with pytest.raises(ValueError):
        replace(command('key'), **fields)


def test_cart_command_rejects_out_of_range_exact_values_without_saturation(db):
    execute(db, command('initial', amount=8))
    with pytest.raises(CartCommandError, match='^quantity_cap$'):
        execute(db, command('addition', amount=3))
    with pytest.raises(CartCommandError, match='^quantity_cap$'):
        execute(db, command('set', 'set', 11))
    with pytest.raises(CartCommandError, match='^quantity_below_zero$'):
        execute(db, command('decrement', amount=-9))
    assert cart(db) == {A: 8}
    assert execute(db, command('addition', amount=2)) == CartReceipt(A, 8, 10, 2)


def test_execute_replays_immutable_receipt_and_rejects_key_reuse(db):
    action = command('key', origin='agent', expected_version=0)
    original = execute(db, action)
    assert original.undo_token
    with pytest.raises(FrozenInstanceError):
        original.after = 5
    execute(db, command('later', 'set', 3))
    assert execute(db, action, available=UNAVAILABLE) == original
    for different in (replace(action, amount=2), replace(action, asin=B),
                      replace(action, operation='set'), replace(action, expected_version=None)):
        with pytest.raises(CartCommandError, match='^key_conflict$'):
            execute(db, different)
    assert cart(db) == {A: 3}
    assert execute(db, action, session=OTHER).version == 1
    assert execute(db, command('key')).version == 3
    assert cart(db, OTHER) == {A: 1}


def test_initialize_preserves_legacy_cart_and_keys_without_backfill(tmp_path):
    with connect(tmp_path / 'legacy.sqlite') as db:
        create_app_state(db)
        db.executescript('''CREATE TABLE chat_turns (id INTEGER PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE, payload TEXT NOT NULL)''')
        with db:
            db.execute('INSERT INTO cart_items VALUES (?, ?, 13)', (SESSION, A))
            db.execute('INSERT INTO cart_actions VALUES (?, ?, ?, 1)', (SESSION, LEGACY_KEY, A))
            db.execute('INSERT INTO chat_turns(session_id,payload) VALUES (?, ?)', (SESSION, '{}'))
        initialize_cart_commands(db)
        initialize_cart_commands(db)
        assert cart(db) == {A: 13}
        with pytest.raises(CartCommandError, match='^legacy_replay$'):
            execute(db, command(LEGACY_KEY))
        for mismatched in (command(LEGACY_KEY, amount=-1), command(LEGACY_KEY, asin=B)):
            with pytest.raises(CartCommandError, match='^key_conflict$'):
                execute(db, mismatched)
        with pytest.raises(CartCommandError, match='^quantity_cap$'):
            execute(db, command('add'))
        receipt = execute(db, command('lower', amount=-1, origin='agent', expected_version=0))
        assert (receipt.before, receipt.after, receipt.version) == (13, 12, 1)
        with pytest.raises(CartCommandError, match='^legacy_replay$'):
            execute(db, command(LEGACY_KEY))
        with pytest.raises(CartCommandError, match='^quantity_cap$'):
            undo(db, receipt.undo_token)
        assert cart(db) == {A: 12}
        with pytest.raises(CartCommandError, match='^quantity_cap$'):
            undo(db, receipt.undo_token)
        removed = execute(db, command('remove', 'remove', None, origin='agent'))
        assert (removed.before, removed.after, removed.version) == (12, 0, 2)
        with pytest.raises(CartCommandError, match='^quantity_cap$'):
            undo(db, removed.undo_token)
        assert cart(db) == {}
        assert db.execute('SELECT * FROM cart_actions').fetchall() == [(SESSION, LEGACY_KEY, A, 1)]
        assert db.execute('SELECT payload FROM chat_turns').fetchall() == [('{}',)]
        initialize_cart_commands(db)
        assert execute(db, command('remove', 'remove', None, origin='agent')) == removed


def test_initialize_rolls_back_partial_schema_creation(tmp_path):
    with connect(tmp_path / 'startup.sqlite') as db:
        create_app_state(db)
        db.execute('CREATE INDEX cart_command_receipts ON sessions(last_used)')
        with pytest.raises(sqlite3.OperationalError, match='already an index'):
            initialize_cart_commands(db)
        assert not db.in_transaction
        assert db.execute("SELECT name FROM sqlite_master WHERE name='cart_line_versions'").fetchone() is None
        db.execute('DROP INDEX cart_command_receipts')
        initialize_cart_commands(db)
        assert execute(db, command('first')) == CartReceipt(A, 0, 1, 1)


def test_availability_guards_positive_writes_and_restoring_undo(db):
    with pytest.raises(CartCommandError, match='^listing_unavailable$'):
        execute(db, command('add'), available=UNAVAILABLE)
    execute(db, command('add'))
    removed = execute(db, command('remove', 'remove', None, origin='agent'), available=UNAVAILABLE)
    with pytest.raises(CartCommandError, match='^listing_unavailable$'):
        undo(db, removed.undo_token, available={B}.__contains__)
    assert cart(db) == {}
    assert undo(db, removed.undo_token) == CartReceipt(A, 0, 1, 3)
    added = execute(db, command('add-B', asin=B, origin='agent'))
    assert undo(db, added.undo_token, available=UNAVAILABLE) == CartReceipt(B, 1, 0, 2)
    assert cart(db) == {A: 1}


def test_undo_allows_an_unrelated_edit_and_replays_after_later_same_line_write(db):
    move = command('move', amount=2, origin='agent')
    changed = execute(db, move)
    execute(db, command('unrelated', asin=B))
    reverted = undo(db, changed.undo_token)
    assert reverted == CartReceipt(A, 2, 0, 2)
    assert cart(db) == {B: 1}
    execute(db, command('later', 'set', 4))
    assert undo(db, changed.undo_token, available=UNAVAILABLE) == reverted
    assert execute(db, move) == changed
    assert cart(db) == {A: 4, B: 1}


@pytest.mark.parametrize('edits', [[('set', 2)], [('set', 3), ('set', 2)],
                                   [('remove', None), ('adjust', 2)]])
def test_undo_rejects_later_manual_same_quantity_aba_and_reinsert(db, edits):
    changed = execute(db, command('agent', amount=2, origin='agent'))
    for index, (operation, amount) in enumerate(edits):
        execute(db, command(str(index), operation, amount))
    with pytest.raises(CartCommandError, match='^undo_stale$'):
        undo(db, changed.undo_token)
    assert cart(db) == {A: 2}
    assert execute(db, command('next')).version == changed.version + len(edits) + 1


def test_undo_never_revives_older_token_and_no_ops_have_no_token(db):
    empty = execute(db, command('empty', 'remove', None, origin='agent'))
    first = execute(db, command('older', origin='agent'))
    second = execute(db, command('newer', origin='agent'))
    assert empty == CartReceipt(A, 0, 0, 1)
    assert second.undo_token != first.undo_token
    assert undo(db, second.undo_token) == CartReceipt(A, 2, 1, 4)
    with pytest.raises(CartCommandError, match='^undo_stale$'):
        undo(db, first.undo_token)
    assert cart(db) == {A: 1}
    assert execute(db, command('same', 'set', 1, origin='agent')) == CartReceipt(A, 1, 1, 5)


def test_expected_agent_version_rejects_stale_commit_but_allows_exact_replay(db):
    prior = execute(db, command('initial'))
    staged = command('agent', origin='agent', expected_version=prior.version)
    execute(db, command('same', 'set', 1))
    with pytest.raises(CartCommandError, match='^stale_line$'):
        execute(db, staged)
    assert cart(db) == {A: 1}
    staged = replace(staged, expected_version=2)
    receipt = execute(db, staged)
    assert (receipt.before, receipt.after, receipt.version) == (1, 2, 3)
    assert execute(db, staged) == receipt


def test_active_original_session_required_for_command_and_undo(db):
    action = command('agent', origin='agent')
    used = execute(db, action)
    undo(db, used.undo_token)
    pending = execute(db, replace(action, key='pending'))
    for session, token in ((OTHER, pending.undo_token), (None, pending.undo_token),
                           ('missing', pending.undo_token), (SESSION, 'unknown'), (SESSION, None)):
        with pytest.raises(CartCommandError, match='^undo_not_found$'):
            undo(db, token, session=session)
    for session in (None, 'missing'):
        with pytest.raises(CartCommandError, match='^session_inactive$'):
            execute(db, action, session=session)
    last_used = int(time.time()) - TTL - 10
    with db:
        db.execute('UPDATE sessions SET last_used=? WHERE id=?', (last_used, SESSION))
    for token in (used.undo_token, pending.undo_token):
        with pytest.raises(CartCommandError, match='^undo_not_found$'):
            undo(db, token)
    for attempt in (action, command('fresh')):
        with pytest.raises(CartCommandError, match='^session_inactive$'):
            execute(db, attempt)
    assert cart(db) == {A: 1} and cart(db, OTHER) == {}
    assert db.execute('SELECT last_used FROM sessions WHERE id=?', (SESSION,)).fetchone() == (last_used,)
    assert db.execute('SELECT count(*) FROM sessions').fetchone() == (2,)
    with db:
        db.execute('DELETE FROM sessions WHERE id=?', (SESSION,))
    for table in ('cart_items', 'cart_line_versions', 'cart_command_receipts'):
        assert db.execute(f'SELECT count(*) FROM {table}').fetchone() == (0,)


def test_command_and_undo_roll_back_if_receipt_write_fails(db):
    db.execute('''CREATE TRIGGER fail_receipt BEFORE INSERT ON cart_command_receipts
                  BEGIN SELECT RAISE(ABORT, 'receipt failed'); END''')
    action = command('agent', origin='agent')
    with pytest.raises(sqlite3.IntegrityError, match='receipt failed'):
        execute(db, action)
    assert not db.in_transaction and cart(db) == {}
    db.execute('DROP TRIGGER fail_receipt')
    receipt = execute(db, action)
    assert receipt.version == 1
    db.execute('''CREATE TRIGGER fail_undo BEFORE UPDATE ON cart_command_receipts
                  BEGIN SELECT RAISE(ABORT, 'undo failed'); END''')
    with pytest.raises(sqlite3.IntegrityError, match='undo failed'):
        undo(db, receipt.undo_token)
    assert not db.in_transaction and cart(db) == {A: 1}
    db.execute('DROP TRIGGER fail_undo')
    assert undo(db, receipt.undo_token) == CartReceipt(A, 1, 0, 2)


def test_cart_commands_require_transaction_ownership_and_foreign_keys(state_path):
    with connect(state_path) as db:
        db.execute('BEGIN')
        with pytest.raises(ValueError, match='idle connection'):
            execute(db, command('nested'))
        with pytest.raises(ValueError, match='idle connection'):
            initialize_cart_commands(db)
        assert db.in_transaction
        db.rollback()
    with closing(sqlite3.connect(state_path)) as db:
        with pytest.raises(ValueError, match='foreign_keys'):
            initialize_cart_commands(db)
        with pytest.raises(ValueError, match='foreign_keys'):
            execute(db, command('unprotected'))
        assert cart(db) == {} and not db.in_transaction


def test_receipt_and_undo_replay_survive_restart(state_path):
    action = command('original', origin='agent')
    with connect(state_path) as db:
        original = execute(db, action)
    with connect(state_path, isolation_level=None) as db:
        initialize_cart_commands(db)
        execute(db, command('unrelated', asin=B))
        assert execute(db, action) == original
        reverted = undo(db, original.undo_token)
    with connect(state_path) as db:
        assert undo(db, original.undo_token) == reverted == CartReceipt(A, 1, 0, 2)
        assert execute(db, action) == original
        assert cart(db) == {B: 1}


def contend(path, first, second):
    locked, retrying, release = Event(), Event(), Event()

    def pause_commit(sql):
        if sql == 'COMMIT':
            locked.set()
            release.wait(10)

    def first_writer():
        with connect(path) as db:
            db.set_trace_callback(pause_commit)
            return first(db)

    def second_writer():
        with connect(path, timeout=0) as db:
            with pytest.raises(sqlite3.OperationalError) as busy:
                second(db)
            assert busy.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
            assert not db.in_transaction
            db.execute('PRAGMA busy_timeout=5000')
            db.set_trace_callback(lambda sql: retrying.set() if sql == 'BEGIN IMMEDIATE' else None)
            try:
                return second(db)
            except CartCommandError as error:
                return str(error)

    with ThreadPoolExecutor(max_workers=2) as pool:
        winning = pool.submit(first_writer)
        try:
            assert locked.wait(5), 'first writer did not reach its commit'
            contending = pool.submit(second_writer)
            assert retrying.wait(5), 'second writer did not get SQLITE_BUSY and retry'
        finally:
            release.set()
        return winning.result(), contending.result()


def test_initialize_two_connections_can_compete_on_fresh_app_state(tmp_path):
    path = tmp_path / 'startup.sqlite'
    with connect(path) as db:
        create_app_state(db)
        contend(path, initialize_cart_commands, initialize_cart_commands)
        assert execute(db, command('first')) == CartReceipt(A, 0, 1, 1)


@pytest.mark.parametrize('same_key', [True, False])
def test_execute_two_connections_contend_on_the_same_line(db, state_path, same_key):
    execute(db, command('seed', 'set', 9))
    one = command('one', origin='agent')
    other = one if same_key else command('other')
    first, second = contend(state_path, lambda conn: execute(conn, one),
                            lambda conn: execute(conn, other))
    assert (first.before, first.after, first.version) == (9, 10, 2)
    assert second == (first if same_key else 'quantity_cap')
    assert cart(db) == {A: 10}
    assert execute(db, command('next', amount=-1)).version == 3


@pytest.mark.parametrize('undo_first', [True, False])
def test_undo_and_manual_command_serialize_under_two_connection_contention(db, state_path, undo_first):
    receipt = execute(db, command('agent', origin='agent'))

    def manual(conn):
        return execute(conn, command('manual', 'set', 5))

    def restore(conn):
        return undo(conn, receipt.undo_token)

    if undo_first:
        assert contend(state_path, restore, manual) == (CartReceipt(A, 1, 0, 2), CartReceipt(A, 0, 5, 3))
        assert undo(db, receipt.undo_token) == CartReceipt(A, 1, 0, 2)
    else:
        assert contend(state_path, manual, restore) == (CartReceipt(A, 1, 5, 2), 'undo_stale')
    assert cart(db) == {A: 5}


def test_manual_command_wins_against_staged_agent_on_second_connection(db, state_path):
    staged = command('agent', origin='agent', expected_version=0)
    first, second = contend(state_path, lambda conn: execute(conn, command('manual')),
                            lambda conn: execute(conn, staged))
    assert (first, second) == (CartReceipt(A, 0, 1, 1), 'stale_line')
    assert cart(db) == {A: 1}
