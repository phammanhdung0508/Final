"""Write versioned home-picks exports from offline demo-shopper reports."""

import argparse
import datetime
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path


_SOURCE_V1 = 'Amazon4U Musical_Instruments training split only (5core last_out train.csv)'
_POPULAR_RULE_V1 = 'most training interactions, all ratings; ties by parent_asin'
_RUN19_SHA256 = '1fa9171d2ebaae51b350f30d2048f635c40a9d0f58b46f9f86465d5473321058'
_ASIN = re.compile(r'[A-Z0-9]{10}')


def _legacy_export(report, archive: Path):
    with closing(sqlite3.connect(archive.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        def title(asin):
            row = db.execute('SELECT title FROM products WHERE parent_asin=?', (asin,)).fetchone()
            if row is None:
                raise ValueError(f'{asin} is not in the archive')
            return row[0]

        history = [{'parent_asin': item['parent_asin'], 'title': title(item['parent_asin']),
                    'rating': item['rating'],
                    'date': datetime.datetime.fromtimestamp(item['timestamp_ms'] / 1000,
                                                            datetime.UTC).date().isoformat()}
                   for item in report['history']]
        recommended = [item['parent_asin'] for item in report['kgGnnTop']]
        popular = [item['parent_asin'] for item in report['popularityTop']]
        for asin in recommended + popular:
            title(asin)
    return {
        'version': 1,
        'source': _SOURCE_V1,
        'popular': {'rule': _POPULAR_RULE_V1, 'items': popular},
        'shopper': {'label': 'Demo shopper', 'rule': report['rule'], 'model': report['model'],
                    'scoredProducts': report['pool']['scoredProducts'], 'history': history,
                    'recommended': recommended},
    }


def _validate_run19(report, prior, db):
    model = report['model']
    spec = {'graph': 'kg_v3', 'condition': 'all_ratings', 'seed': 42,
            'design': 'buyers_full_weight', 'loss': 'softmax_dot'}
    ranked = report['rankedProductIds']
    if (model['run'] != 19 or model['spec'] != spec or model['sha256'] != _RUN19_SHA256
            or report['pool']['scoredProducts'] != 24556 or len(ranked) != 24270
            or len(set(ranked)) != len(ranked)):
        raise ValueError('Run-19 report metadata or ranked pool is invalid')
    if any(type(asin) is not str or not _ASIN.fullmatch(asin) for asin in ranked):
        raise ValueError('Ranked product IDs must be valid ASINs')
    top_eight = [item['parent_asin'] for item in report['kgGnnTop']]
    if top_eight != ranked[:8]:
        raise ValueError('Run-19 top-eight list does not match the ranked prefix')
    old_history = prior['shopper']['history']
    if Counter(item['parent_asin'] for item in old_history) != Counter(
            item['parent_asin'] for item in report['history']):
        raise ValueError('Prior home-picks history does not match the run-19 shopper')
    popular = [item['parent_asin'] for item in report['popularityTop']]
    if popular != prior['popular']['items']:
        raise ValueError('Run-19 Popularity items do not match the v1 artifact')

    result = db.execute('''WITH ranked AS (SELECT value, type FROM json_each(?))
        SELECT count(*), count(DISTINCT value),
               sum(CASE WHEN type <> 'text' OR length(value) <> 10 OR value GLOB '*[^A-Z0-9]*'
                        THEN 1 ELSE 0 END),
               sum(CASE WHEN p.parent_asin IS NULL THEN 1 ELSE 0 END)
        FROM ranked LEFT JOIN products p ON p.parent_asin = ranked.value''',
        (json.dumps(ranked),)).fetchone()
    count, distinct_count, invalid_count, missing_count = result
    if (count != len(ranked) or distinct_count != len(ranked) or invalid_count
            or missing_count != 0):
        raise ValueError('Ranked IDs must be unique, valid archive products')
    return ranked


def _validate_popularity_ranking(report, db):
    ranked = report['popularityProductIds']
    top_eight = [item['parent_asin'] for item in report['popularityTop']]
    if (type(ranked) is not list or len(ranked) != report['pool']['scoredProducts']
            or len(set(ranked)) != len(ranked) or ranked[:8] != top_eight):
        raise ValueError('Popularity ranking is incomplete or does not match the recorded top eight')
    if any(type(asin) is not str or not _ASIN.fullmatch(asin) for asin in ranked):
        raise ValueError('Popularity product IDs must be valid ASINs')
    result = db.execute('''WITH ranked AS (SELECT value, type FROM json_each(?))
        SELECT count(*), count(DISTINCT value),
               sum(CASE WHEN type <> 'text' OR length(value) <> 10 OR value GLOB '*[^A-Z0-9]*'
                        THEN 1 ELSE 0 END),
               sum(CASE WHEN p.parent_asin IS NULL THEN 1 ELSE 0 END)
        FROM ranked LEFT JOIN products p ON p.parent_asin = ranked.value''',
        (json.dumps(ranked),)).fetchone()
    count, distinct_count, invalid_count, missing_count = result
    if count != len(ranked) or distinct_count != len(ranked) or invalid_count or missing_count != 0:
        raise ValueError('Popularity IDs must be unique, valid archive products')
    return ranked


def _run19_export(report, archive: Path, prior):
    if prior is None or prior.get('version') != 1:
        raise ValueError('Run-19 export requires the existing v1 home-picks artifact')
    with closing(sqlite3.connect(archive.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        ranked = _validate_run19(report, prior, db)
    return {
        'version': 2,
        'source': _SOURCE_V1,
        'popular': prior['popular'],
        'shopper': {
            'label': prior['shopper']['label'],
            'rule': report['rule'],
            'model': report['model'],
            'scoredProducts': report['pool']['scoredProducts'],
            'history': prior['shopper']['history'],
            'recommended': ranked[:8],
            'rankedProductIds': ranked,
        },
    }


def _run19_popularity_export(report, archive: Path, prior):
    if prior is None or prior.get('version') != 2:
        raise ValueError('Popularity fallback export requires the existing v2 home-picks artifact')
    with closing(sqlite3.connect(archive.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        ranked = _validate_run19(report, prior, db)
        popularity = _validate_popularity_ranking(report, db)
    if prior['shopper'].get('rankedProductIds') != ranked:
        raise ValueError('Prior v2 run-19 ranking does not match the fresh report')
    return {
        'version': 3,
        'source': _SOURCE_V1,
        'popular': prior['popular'],
        'shopper': {
            'label': prior['shopper']['label'],
            'rule': report['rule'],
            'model': report['model'],
            'scoredProducts': report['pool']['scoredProducts'],
            'history': prior['shopper']['history'],
            'recommended': ranked[:8],
            'rankedProductIds': ranked,
            'popularityProductIds': popularity,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--version', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--prior-picks', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists')
    report = json.loads(args.report.read_text())
    try:
        if args.version == 1:
            output = _legacy_export(report, args.archive)
        else:
            prior = json.loads(args.prior_picks.read_text()) if args.prior_picks else None
            if args.version == 2:
                output = _run19_export(report, args.archive, prior)
            else:
                output = _run19_popularity_export(report, args.archive, prior)
    except (KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(output, stream, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
