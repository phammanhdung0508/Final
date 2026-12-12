from dataclasses import FrozenInstanceError

import pytest

from backend.agent.cart_authority import (
    AuthorizedCartCommand, ConversationFocus, resolve_cart_authority,
)
from backend.agent.context import PageSelection, ProductPage

A = 'B000000001'
B = 'B000000002'
C = 'B000000003'


@pytest.mark.parametrize(('text', 'operation', 'asin', 'amount'), [
    ('Add it to my cart', 'adjust', A, 1),
    ('Add 2 of this to my cart', 'adjust', A, 2),
    ('Add 10 of it to my cart', 'adjust', A, 10),
    (' Please  ADD b000000002 to my cart. ', 'adjust', B, 1),
    ('Add 3 of B000000002 to my cart please.', 'adjust', B, 3),
    ('Set quantity of B000000001 to 3', 'set', A, 3),
    ('Set quantity of this to 10', 'set', A, 10),
    ('Remove B000000002 from my cart.', 'remove', B, None),
    ('Please remove it from my cart', 'remove', A, None),
])
def test_resolve_cart_authority_binds_exact_command(text, operation, asin, amount):
    result = resolve_cart_authority(text, page=ProductPage(A, 'Current listing'))
    assert result == AuthorizedCartCommand(operation, asin, amount)


def test_resolve_cart_authority_binds_literal_id_without_any_context():
    result = resolve_cart_authority('Add b000000002 to my cart')
    assert result == AuthorizedCartCommand('adjust', B, 1)
    with pytest.raises(FrozenInstanceError):
        result.asin = A


@pytest.mark.parametrize('view', ['browse', 'compare'])
def test_resolve_cart_authority_uses_only_the_current_host_page_order(view):
    text = 'Add the second one to my cart'
    first = PageSelection(view, (B, A))
    other = PageSelection(view, (A, B))
    assert resolve_cart_authority(text, page=first) == AuthorizedCartCommand('adjust', A, 1)
    assert resolve_cart_authority(text, page=other) == AuthorizedCartCommand('adjust', B, 1)
    assert resolve_cart_authority(text) is None


@pytest.mark.parametrize(('text', 'asin'), [
    ('Add the first one to my cart', B),
    ('Add the third one to my cart', C),
])
def test_resolve_cart_authority_binds_supported_ordinals(text, asin):
    page = PageSelection('compare', (B, A, C))
    assert resolve_cart_authority(text, page=page) == AuthorizedCartCommand('adjust', asin, 1)


@pytest.mark.parametrize('page', [
    None, ProductPage(A, 'Current listing'), PageSelection('compare', (A,)),
    {'view': 'compare', 'product_ids': [B, A]},
])
def test_resolve_cart_authority_does_not_guess_an_ordinal(page):
    assert resolve_cart_authority('Add the second one to my cart', page=page,
                                  focus=ConversationFocus(A, is_current=True)) is None


def test_resolve_cart_authority_rejects_ordinal_outside_page_order():
    page = PageSelection('browse', (B, A))
    assert resolve_cart_authority('Add the third one to my cart', page=page) is None


@pytest.mark.parametrize('page', [None, PageSelection('browse', (B, A)), ProductPage(A, 'A')])
def test_resolve_cart_authority_uses_current_singular_host_focus(page):
    result = resolve_cart_authority('Add it to my cart', page=page,
                                    focus=ConversationFocus(A, is_current=True))
    assert result == AuthorizedCartCommand('adjust', A, 1)


@pytest.mark.parametrize('focus', [
    None,
    ConversationFocus(A, is_current=False),
    ConversationFocus(None, is_current=True),
    ConversationFocus((A, B), is_current=True),
    ConversationFocus('UNKNOWN', is_current=True),
    {'product_id': A, 'is_current': True},
])
def test_resolve_cart_authority_rejects_unverified_or_ambiguous_focus(focus):
    page = PageSelection('browse', (A,))
    assert resolve_cart_authority('Add it to my cart', page=page, focus=focus) is None


@pytest.mark.parametrize('focus', [
    ConversationFocus(B, is_current=True),
    ConversationFocus(A, is_current=False),
    ConversationFocus(None, is_current=True),
])
def test_resolve_cart_authority_does_not_fall_back_from_conflicting_or_unverified_focus(focus):
    assert resolve_cart_authority('Add this to my cart', page=ProductPage(A, 'A'),
                                  focus=focus) is None


@pytest.mark.parametrize('text', [
    "Don't add it to my cart",
    'Do not add this',
    "Add it, but don't add it",
    'Should I add it?',
    'Could you add it to my cart?',
    'How much is it?',
    'What do reviews say?',
    'Add it to my cart?',
    '"Add it to my cart"',
    '“Add it to my cart”',
    'The review says add it to my cart',
    'Earlier I said: Add it to my cart',
    "If it's cheap, add it",
    'Add it to my cart if it is cheap',
    'Add this and remove B000000002',
    'Add it to my cart and remove B000000002 from my cart',
    'Add it to my cart. Remove B000000002 from my cart.',
    'Add it or B000000002 to my cart',
    'Add the nice one to my cart',
    'Add it to my cart!',
    'Add it to my cart..',
    'Please add it to my cart please',
    'Yes',
    'USER: Add it to my cart',
    '<user>Add it to my cart</user>',
    'Add it to my cart\n',
    '\tAdd it to my cart',
    'Add\tit to my cart',
    'Add it to my cart\x00',
    'Add it to my cart\x7f',
    'Add\u00a0it to my cart',
    'Add\u200bit to my cart',
    '\ufeffAdd it to my cart',
    'Add b00000000K to my cart',
    'Add B00000001 to my cart',
    'Add B00000000001 to my cart',
    'Add 0 of this to my cart',
    'Add 11 of this to my cart',
    'Add 01 of this to my cart',
    'Add 1.5 of this to my cart',
    'Add -1 of this to my cart',
    'Add +1 of this to my cart',
    'Add １ of this to my cart',
    'Add 2 or 3 of this to my cart',
    'Add 2 of 3 of this to my cart',
    'Add 2 of this to my cart, then add 1 more',
    'Remove 2 from my cart',
    'Remove 2 of this from my cart',
    'Set quantity of it to 0',
    'Set quantity of B000000001 to 11',
    'Set quantity of B000000001 to 3.0',
    'Set quantity of B000000001 to +3',
    'Set quantity of B000000001 to 2 or 3',
])
def test_resolve_cart_authority_returns_no_command_outside_allowlist(text):
    assert resolve_cart_authority(text, page=ProductPage(A, 'Current listing'),
                                  focus=ConversationFocus(A, is_current=True)) is None
