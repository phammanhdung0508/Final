import sqlite3
import time
from dataclasses import FrozenInstanceError, replace

import pytest

from backend.agent import FinalAnswer, TurnFailure, run_turn
from backend.agent.cart_commit import finalize_cart_turn, prepare_cart_request, run_prepared_cart_turn
from backend.agent.context import ConversationJournal, ProductPage
from backend.agent.loop import ContextualCompletedTurn
from backend.cart_commands import (SESSION_TTL, CartCommandError, CartReceipt, execute_cart_command,
                                   undo_cart_command)
from test_cart_commands import A, AVAILABLE, B, OTHER, SESSION, cart, command, connect, db, state_path
from test_shopping_agent import ScriptedModel, assert_tool_error, batch, payload
from test_shopping_cart_staging import archive


ADD = f'Add {A} to my cart'
SET = f'Set quantity of {A} to 3'
REMOVE = f'Remove {A} from my cart'
ANSWER = FinalAnswer('The cart change has been staged.')
SEARCH = batch('search', 'search_products')
ADD_TOOL = batch('cart', 'add_to_cart', id=A, amount=1)
SET_TOOL = batch('cart', 'update_cart', id=A, amount=3)
REMOVE_TOOL = batch('cart', 'remove_from_cart', id=A)


def prepare(db, question=ADD, *, key='request', session=SESSION, **kwargs):
    return prepare_cart_request(db, session_id=session, request_key=key, question=question, **kwargs)


def stage(prepared, reads, tool=ADD_TOOL, final=ANSWER):
    return run_prepared_cart_turn(prepared, ScriptedModel(SEARCH, tool, final), reads)


def finalize(db, bound, session=SESSION):
    return finalize_cart_turn(db, session, bound, available=AVAILABLE)


def assert_no_agent_receipts(db):
    assert db.execute("SELECT command_key FROM cart_command_receipts WHERE origin='agent'").fetchall() == []


@pytest.mark.parametrize(('question', 'tool', 'before', 'after'), [
    (ADD, ADD_TOOL, 0, 1),
    (SET, SET_TOOL, 1, 3),
    (REMOVE, REMOVE_TOOL, 4, 0),
])
def test_finalize_commits_staged_add_update_remove_and_undo_restores_quantity(
        db, state_path, archive, question, tool, before, after):
    reads, _ = archive
    version = 0
    if before:
        version = execute_cart_command(db, SESSION, command('seed', amount=before), available=AVAILABLE).version
    bound = stage(prepare(db, question), reads, tool)
    assert type(bound.turn) is ContextualCompletedTurn
    assert 'cart_command_staged' in bound.turn.tool_status
    assert cart(db) == ({A: before} if before else {})
    assert_no_agent_receipts(db)

    receipt = finalize(db, bound)
    assert receipt.undo_token
    assert receipt == CartReceipt(A, before, after, version + 1, receipt.undo_token)
    with connect(state_path) as observer:
        assert cart(observer) == ({A: after} if after else {})
        restored = undo_cart_command(observer, SESSION, receipt.undo_token, available=AVAILABLE)
        assert restored == CartReceipt(A, after, before, version + 2)
    assert cart(db) == ({A: before} if before else {})


def test_prepared_request_binds_verified_page_and_cannot_be_changed(db, archive):
    reads, _ = archive
    prepared = prepare(db, 'Add it to my cart', page=ProductPage(A, 'Classic guitar'))
    with pytest.raises(FrozenInstanceError):
        prepared.session_id = OTHER
    model = ScriptedModel(batch('page', 'get_page'), ADD_TOOL, ANSWER)
    bound = run_prepared_cart_turn(prepared, model, reads)
    assert payload(model.requests[-1], 'cart') == {'staged': True}
    assert finalize(db, bound).asin == A
    assert cart(db) == {A: 1}


@pytest.mark.parametrize(('question', 'tool', 'quantity'), [(SET, SET_TOOL, 3), (REMOVE, REMOVE_TOOL, 0)])
def test_staged_no_op_has_receipt_without_undo_token(db, archive, question, tool, quantity):
    reads, _ = archive
    version = 0
    if quantity:
        version = execute_cart_command(db, SESSION, command('seed', amount=quantity), available=AVAILABLE).version
    bound = stage(prepare(db, question), reads, tool)
    assert finalize(db, bound) == CartReceipt(A, quantity, quantity, version + 1)
    assert cart(db) == ({A: quantity} if quantity else {})


@pytest.mark.parametrize('steps', [(), (SEARCH, SET_TOOL)])
def test_authorized_text_without_matching_staged_command_has_no_receipt(db, archive, steps):
    reads, _ = archive
    model = ScriptedModel(*steps, FinalAnswer('No cart change was staged.'))
    bound = run_prepared_cart_turn(prepare(db), model, reads)
    assert type(bound.turn) is ContextualCompletedTurn
    assert bound.turn.cart_command is None
    assert finalize(db, bound) is None
    assert cart(db) == {}
    assert_no_agent_receipts(db)


def test_non_authorized_text_cannot_prepare_a_write_even_if_model_requests_one(db, archive):
    reads, _ = archive
    question = f'Can you tell me about {A}?'
    assert prepare(db, question) is None
    model = ScriptedModel(SEARCH, ADD_TOOL, FinalAnswer('No cart change was staged.'))
    turn = run_turn(question, model, reads, context=ConversationJournal())
    assert type(turn) is ContextualCompletedTurn
    assert turn.cart_command is None
    assert_tool_error(model.requests[-1], 'cart', 'cart_not_authorized')
    assert cart(db) == {}
    assert_no_agent_receipts(db)


def test_invalid_terminal_answer_after_staging_does_not_write(db, archive):
    reads, _ = archive

    def invalid_answer(request):
        assert payload(request, 'cart') == {'staged': True}
        return FinalAnswer(' ')

    bound = stage(prepare(db), reads, final=invalid_answer)
    assert isinstance(bound.turn, TurnFailure)
    assert bound.turn.code == 'invalid_answer'
    assert finalize(db, bound) is None
    assert cart(db) == {}
    assert_no_agent_receipts(db)


@pytest.mark.parametrize('manual_quantity', [1, 2])
def test_line_version_captured_before_model_rejects_intervening_manual_write(
        db, state_path, archive, manual_quantity):
    reads, _ = archive
    execute_cart_command(db, SESSION, command('seed'), available=AVAILABLE)
    prepared = prepare(db)

    def finish_with_manual_edit(request):
        assert payload(request, 'cart') == {'staged': True}
        with connect(state_path, timeout=0) as writer:
            execute_cart_command(db=writer, session_id=SESSION,
                                 command=command('manual', 'set', manual_quantity), available=AVAILABLE)
        return ANSWER

    bound = stage(prepared, reads, final=finish_with_manual_edit)
    assert type(bound.turn) is ContextualCompletedTurn
    with pytest.raises(CartCommandError, match='^stale_line$'):
        finalize(db, bound)
    assert cart(db) == {A: manual_quantity}
    assert_no_agent_receipts(db)


@pytest.mark.parametrize('session', [None, 'missing'])
def test_prepare_requires_an_existing_active_session(db, session):
    with pytest.raises(CartCommandError, match='^session_inactive$'):
        prepare(db, session=session)
    assert_no_agent_receipts(db)


def test_expired_original_session_never_writes_to_current_session(db, archive):
    reads, _ = archive
    prepared = prepare(db)

    def expire_session(request):
        assert payload(request, 'cart') == {'staged': True}
        with db:
            db.execute('UPDATE sessions SET last_used=? WHERE id=?',
                       (int(time.time()) - SESSION_TTL - 60, SESSION))
        return ANSWER

    bound = stage(prepared, reads, final=expire_session)
    with pytest.raises(CartCommandError, match='^session_inactive$'):
        finalize(db, bound)
    with pytest.raises(ValueError, match='another session'):
        finalize(db, bound, OTHER)
    assert cart(db) == cart(db, OTHER) == {}
    assert_no_agent_receipts(db)


def test_active_cross_session_or_mismatched_staged_target_cannot_commit(db, archive):
    reads, _ = archive
    bound = stage(prepare(db), reads)
    other_target = stage(prepare(db, f'Add {B} to my cart', key='other-target'), reads,
                         batch('cart', 'add_to_cart', id=B, amount=1))
    assert other_target.turn.cart_command.asin == B
    with pytest.raises(ValueError, match='another session'):
        finalize(db, bound, OTHER)
    with pytest.raises(ValueError, match='does not match'):
        finalize(db, replace(bound, turn=other_target.turn))
    assert cart(db) == cart(db, OTHER) == {}
    assert_no_agent_receipts(db)


def test_same_prepared_operation_replays_original_receipt_but_changed_payload_conflicts(db, archive):
    reads, _ = archive
    bound = stage(prepare(db), reads)
    changed = stage(prepare(db, f'Add 2 of {A} to my cart'), reads, batch('cart', 'add_to_cart', id=A, amount=2))
    original = finalize(db, bound)
    execute_cart_command(db, SESSION, command('manual', 'set', 4), available=AVAILABLE)
    assert finalize(db, bound) == original
    with pytest.raises(CartCommandError, match='^key_conflict$'):
        finalize(db, changed)
    assert cart(db) == {A: 4}


def test_undo_rejects_foreign_session_and_intervening_manual_edit(db, archive):
    reads, _ = archive
    receipt = finalize(db, stage(prepare(db), reads))
    execute_cart_command(db, OTHER, command('other-cart'), available=AVAILABLE)
    with pytest.raises(CartCommandError, match='^undo_not_found$'):
        undo_cart_command(db, OTHER, receipt.undo_token, available=AVAILABLE)
    execute_cart_command(db, SESSION, command('manual', 'set', 2), available=AVAILABLE)
    with pytest.raises(CartCommandError, match='^undo_stale$'):
        undo_cart_command(db, SESSION, receipt.undo_token, available=AVAILABLE)
    assert cart(db) == {A: 2}
    assert cart(db, OTHER) == {A: 1}


@pytest.mark.parametrize(('question', 'tool'), [(SET, SET_TOOL), (REMOVE, REMOVE_TOOL)])
def test_agent_rejects_legacy_quantity_undo_cannot_restore_but_manual_repair_works(db, archive, question, tool):
    reads, _ = archive
    with db:
        db.execute('INSERT INTO cart_items VALUES (?, ?, 13)', (SESSION, A))
    bound = stage(prepare(db, question), reads, tool)
    assert 'cart_command_staged' in bound.turn.tool_status
    with pytest.raises(CartCommandError, match='^quantity_cap$'):
        finalize(db, bound)
    assert cart(db) == {A: 13}
    assert_no_agent_receipts(db)
    repair = execute_cart_command(db, SESSION, command('manual-repair', amount=-1), available=AVAILABLE)
    assert repair == CartReceipt(A, 13, 12, 1)
    assert cart(db) == {A: 12}


def test_receipt_failure_rolls_back_quantity_and_version_then_same_turn_can_retry(db, archive):
    reads, _ = archive
    bound = stage(prepare(db), reads)
    db.execute('''CREATE TRIGGER reject_agent_receipt BEFORE INSERT ON cart_command_receipts
        BEGIN SELECT RAISE(ABORT, 'receipt rejected'); END''')
    with pytest.raises(sqlite3.IntegrityError, match='receipt rejected'):
        finalize(db, bound)
    assert not db.in_transaction
    assert cart(db) == {}
    assert_no_agent_receipts(db)
    db.execute('DROP TRIGGER reject_agent_receipt')

    receipt = finalize(db, bound)
    assert receipt.undo_token
    assert receipt == CartReceipt(A, 0, 1, 1, receipt.undo_token)
    assert cart(db) == {A: 1}
