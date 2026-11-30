import pytest

from backend.shop_assistant import Decision, LocalDemoProvider, named_guitars


NAMES = {'A': 'LyxPro 39" Telecaster', 'B': 'IYV IP-350', 'C': 'Monoprice Cali Classic', 'D': 'Donner DST-152R kit'}


@pytest.mark.parametrize(('text', 'expected'), [
    ('Add the LyxPro to my cart', ['A']),
    ('What do buyers say about the Monoprice?', ['C']),
    ('Compare the IYV and the Donner', ['B', 'D']),
    ('Is the Telecaster good?', ['A']),
    ('Add the guitar to my cart', []),
])
def test_a_guitar_can_be_named_by_any_word_only_it_has(text, expected):
    assert named_guitars(text, NAMES) == expected


def test_a_word_two_guitars_share_names_neither():
    assert named_guitars('the Squier please', {'X': 'Squier Bullet Strat', 'Y': 'Squier Affinity Tele'}) == []


@pytest.mark.parametrize(('text', 'expected'), [
    ('Is the third one good as a first guitar?', Decision('evidence', 'beginner', (2,))),
    ('Is this a good first guitar?', Decision('evidence', 'beginner', ())),
    ('What pickups does the first guitar have?', Decision('evidence', 'pickups', (0,))),
    ('I want a left-handed one', Decision('filters')),
    ("I'd like one with an amp", Decision('filters')),
    ('compare first and fifth', Decision('compare', positions=(0, 4))),
    ('Do not add the first guitar to my cart', Decision('unknown')),
])
def test_local_provider_reads_common_buyer_questions(text, expected):
    assert LocalDemoProvider().decide(text) == expected
