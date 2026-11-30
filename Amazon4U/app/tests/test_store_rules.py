import pytest

from backend.store_rules import (Filters, RankRow, filter_candidates, interpret, pickup_class, quote_matches, rank, rerank,
                                 retrieve, short_name, shortlist, setup_total)


def test_budget_and_order():
    rows = [RankRow('B', 4, True, 25000, 'right', 'Squier', False, False),
            RankRow('A', 4, True, 24999, 'right', 'Squier', False, False),
            RankRow('C', 100, True, 25001, 'right', 'Squier', False, False),
            RankRow('D', 101, False, 1, 'right', 'Squier', False, False),
            RankRow('E', 102, True, 1, 'left', 'Squier', False, False)]
    result = shortlist(rows, Filters(budget=25000))
    assert result['ids'] == ['A', 'B', 'C']
    assert result['within'] == 2
    assert result['close'] == []
    assert shortlist(rows, Filters(hand='left', brand='Squier'))['close'] == [('C', 'hand'), ('A', 'hand'), ('B', 'hand')]
    assert shortlist(rows, Filters(hand='left', brand='Ibanez'))['fixes'] == [('brand', 1)]


@pytest.mark.parametrize(('text', 'expected'), [('About $250.', 25000), ('Under 250.', 25000),
                                                   ('$1,000', 100000), ('$1,000.25.', 100025),
                                                   ('$1,00', None), ('$250.001', None)])
def test_budget_is_a_whole_amount(text, expected):
    assert interpret(text, [])['filters']['budget'] == expected


def test_negated_needs_do_not_become_positive_filters():
    result = interpret('No amp, not a kit. I do not want bright sound.', [])
    assert result['filters']['amp'] is False and result['filters']['sound'] == ''
    assert {'not', 'kit', 'bright'} <= set(result['youSaid'])


def test_setup_and_text_rules():
    assert setup_total(14899, False, True) == 24898
    assert setup_total(19999, True, True) == 19999
    assert setup_total(None, True, True) is None
    parsed = interpret('First guitar for my 12-year-old. About $250 total. They want to play rock.', [])
    assert parsed['filters']['budget'] == 25000
    assert parsed['filters']['hand'] == 'right'
    assert {'age 12', 'rock'} <= set(parsed['youSaid'])
    assert interpret('Cheap left-handed guitar', [])['budgetChoices'] == [15000, 25000, 40000]
    assert pickup_class('H-S-S') == 'mixed'
    assert pickup_class('Magnetic Combination') == 'not listed'
    assert not quote_matches('12 fret model', ['age 12'])
    assert quote_matches('Bought this for a 12-year-old.', ['age 12'])
    assert not quote_matches('A rocking design', ['rock'])


def test_you_said_drops_filler_words():
    parsed = interpret('First guitar for my 12-year-old. About $250 total. They want to play rock.', [])
    assert parsed['youSaid'] == ['rock', 'age 12']


def test_music_style_quotes_need_a_music_word():
    assert not quote_matches('It included a Pock Rock, headphone amp, and effects processor.', ['rock'])
    assert not quote_matches('I paired it with a pock rock effects, headphone, and amp output.', ['rock'])
    assert not quote_matches('Once the set ups are done these things rock.', ['rock'])
    assert not quote_matches('Rock on!', ['rock'])
    assert quote_matches('I play rock and worship at church and this may be my go-to.', ['rock'])
    assert quote_matches('I can get the rock/heavy metal sound but also a clean sound.', ['rock'])
    assert not quote_matches('After researching many beginner guitars ' + 'and reading reviews ' * 10, ['beginner'])


def test_short_name_fallback_keeps_brand_and_model():
    assert short_name('Monoprice Cali Classic Electric Guitar - White, 6 Strings', 'Monoprice') == 'Monoprice Cali Classic'
    assert short_name('Squier by Fender Affinity Stratocaster Beginner Electric Guitar - Maple', 'Squier') == 'Squier Affinity Stratocaster'
    assert short_name('Electric Guitar 39 Inch Kit', 'Donner').startswith('Donner')


def test_each_stage_does_one_job():
    rows = [RankRow('A', 9, True, 30000, 'right', 'Squier', False, False),
            RankRow('B', 5, True, 20000, 'right', 'Squier', False, False),
            RankRow('C', 7, True, 26000, 'left', 'Squier', False, False),
            RankRow('D', 99, False, 1, 'right', 'Squier', False, False)]
    candidates = retrieve(rows)
    assert [row.parent_asin for row in candidates] == ['A', 'B', 'C']
    matches, near = filter_candidates(candidates, Filters())
    assert [row.parent_asin for row in matches] == ['A', 'B'] and [(row.parent_asin, why) for row, why in near] == [('C', 'hand')]
    assert [row.parent_asin for row in rank(matches)] == ['A', 'B']
    within, over = rerank(rank(matches + [rows[2]]), 25000)
    assert [row.parent_asin for row in within] == ['B'] and [row.parent_asin for row in over] == ['C', 'A']
