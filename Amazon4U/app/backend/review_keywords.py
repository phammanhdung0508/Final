import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Keyword:
    label: str
    side: str
    phrases: tuple[str, ...]


def tokens(text):
    return tuple(re.findall(r"[^\W_]+(?:'[^\W_]+)*", text.casefold().replace('’', "'")))


def negated(words, start):
    return any(word in ('not', 'no', 'never') or word.endswith("n't")
               for word in words[max(0, start - 3):start])


def match_labels(stars, text, keywords):
    if stars not in (1, 2, 3, 4, 5):
        raise ValueError('Stars must be between 1 and 5')
    words = tokens(text)
    side = 'pro' if stars >= 4 else 'con'
    matches = set()
    for keyword in keywords:
        if keyword.side != side:
            continue
        for phrase in keyword.phrases:
            needle = tokens(phrase)
            if needle and any(words[i:i + len(needle)] == needle and not negated(words, i)
                              for i in range(len(words) - len(needle) + 1)):
                matches.add(keyword.label)
                break
    return matches


def compare_labels(rows, keywords):
    keywords = tuple(keywords)
    eligible_labels = {side: {word.label for word in keywords if word.side == side} for side in ('pro', 'con')}
    differences = []
    for row in rows:
        review_id = row['review_id']
        raw = row['human_labels'].strip()
        if not raw:
            raise ValueError(f'Unfinished human labels for review {review_id}')
        stars = int(row['stars'])
        expected = set() if raw.casefold() == 'none' else {value.strip() for value in raw.split(';')}
        if not expected <= eligible_labels['pro' if stars >= 4 else 'con']:
            raise ValueError(f'Unrecognized or wrong-side human label for review {review_id}')
        actual = (match_labels(stars, row['review_title'], keywords) |
                  match_labels(stars, row['review_body'], keywords))
        if expected != actual:
            differences.append({'review_id': review_id, 'missing': sorted(expected - actual),
                                'unexpected': sorted(actual - expected)})
    return differences


def main():
    parser = argparse.ArgumentParser(description='Compare Fretline keyword rules with 50 human-labeled reviews')
    parser.add_argument('keywords', type=Path)
    parser.add_argument('sample', type=Path)
    args = parser.parse_args()
    try:
        document = json.loads(args.keywords.read_text(encoding='utf-8'))
        if document['status'] != 'reviewed':
            raise ValueError('Review the proposed keywords before running the agreement check')
        keywords = tuple(Keyword(row['label'], row['side'], tuple(row['phrases'])) for row in document['entries'])
        if not keywords or any(not word.label or word.side not in ('pro', 'con') or not word.phrases or
                               any(not tokens(phrase) for phrase in word.phrases) for word in keywords):
            raise ValueError('Each keyword entry needs a label, a pro or con side, and nonempty phrases')
        if len({word.label for word in keywords}) != len(keywords):
            raise ValueError('Keyword labels must be unique')
        with args.sample.open(newline='', encoding='utf-8') as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 50 or len({row['review_id'] for row in rows}) != 50:
            raise ValueError('Expected 50 distinct human-labeled reviews')
        differences = compare_labels(rows, keywords)
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({'reviews_compared': len(rows), 'mismatches': differences}, indent=2))
    return int(bool(differences))


if __name__ == '__main__':
    raise SystemExit(main())
