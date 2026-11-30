import pytest

from backend.review_keywords import Keyword, compare_labels, match_labels


WORDS = (
    Keyword('Lightweight', 'pro', ('light', 'lightweight')),
    Keyword('Damage', 'con', ('arrived damaged',)),
    Keyword('Fret buzz', 'con', ('fret buzz',)),
)


@pytest.mark.parametrize(('stars', 'text', 'expected'), [
    (5, 'The LIGHT guitar is lightweight.', {'Lightweight'}),
    (5, 'The lightest guitar.', set()),
    (4, 'It is not very light.', set()),
    (5, 'It wasn’t all that light.', set()),
    (5, 'It is not an especially very light guitar.', {'Lightweight'}),
    (5, 'Not very light. Later I found it lightweight.', {'Lightweight'}),
    (5, 'Arrived damaged.', set()),
    (3, 'Arrived damaged. Fret buzz on every string.', {'Damage', 'Fret buzz'}),
    (2, 'No noticeable fret buzz.', set()),
    (1, 'Light guitar, but cracked.', set()),
])
def test_review_matching(stars, text, expected):
    assert match_labels(stars, text, WORDS) == expected


def test_review_agreement_reports_missing_and_extra_labels():
    row = {'review_id': '7', 'stars': '3', 'review_title': 'Arrived damaged',
           'review_body': '', 'human_labels': 'Fret buzz'}
    assert compare_labels([row], WORDS) == [
        {'review_id': '7', 'missing': ['Fret buzz'], 'unexpected': ['Damage']},
    ]
    assert compare_labels([{**row, 'human_labels': 'Damage'}], WORDS) == []
    with pytest.raises(ValueError, match='Unfinished'):
        compare_labels([{**row, 'human_labels': ''}], WORDS)
