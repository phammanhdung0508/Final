import argparse
import csv
import hashlib
import json
import os
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

from .store_rules import AMP, CABLE, Filters, RANK_COLUMNS, RankRow, pickup_class, sentences, setup_total, short_name, shortlist


DESIGN_DEMO_IDS = ['B0C4CJND96', 'B0CBSSQ6RC', 'B08XL4NHL3', 'B09MK4X8YN']


SCHEMA = '''
PRAGMA foreign_keys=ON;
CREATE TABLE listings (
    parent_asin TEXT PRIMARY KEY, title TEXT NOT NULL, catalog_class TEXT NOT NULL,
    price INTEGER NOT NULL, brand TEXT NOT NULL, name TEXT NOT NULL, raw_hand TEXT, hand TEXT NOT NULL,
    pickup TEXT NOT NULL, amp INTEGER NOT NULL, cable INTEGER NOT NULL, unsure INTEGER NOT NULL,
    specs_json TEXT NOT NULL, features_json TEXT NOT NULL, description_json TEXT NOT NULL, setup_total INTEGER
);
CREATE TABLE popularity (
    parent_asin TEXT PRIMARY KEY REFERENCES listings(parent_asin), popularity_count INTEGER NOT NULL
);
CREATE TABLE reviews (
    id INTEGER PRIMARY KEY, parent_asin TEXT NOT NULL REFERENCES listings(parent_asin), stars INTEGER NOT NULL,
    title TEXT NOT NULL, body TEXT NOT NULL, timestamp_ms INTEGER NOT NULL
);
CREATE INDEX reviews_listing ON reviews(parent_asin, stars, timestamp_ms DESC, id DESC);
CREATE TABLE quote_sentences (review_id INTEGER REFERENCES reviews(id), position INTEGER, sentence TEXT,
    PRIMARY KEY(review_id, position));
CREATE TABLE metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE VIEW rank_inputs AS
    SELECT l.parent_asin, p.popularity_count, (l.setup_total IS NOT NULL) AS eligible,
        l.setup_total, l.hand, l.brand, l.amp, l.cable
    FROM listings l JOIN popularity p ON l.parent_asin=p.parent_asin;
'''


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def training_counts(path, ids):
    if path.resolve().name != 'Musical_Instruments.train.csv':
        raise ValueError('Use only Musical_Instruments.train.csv')
    with path.open(newline='', encoding='utf-8') as handle:
        return Counter(row['parent_asin'] for row in csv.DictReader(handle) if row['parent_asin'] in ids)


def normalize_hand(value):
    value = str(value or '').strip().casefold()
    return {'right':'right','right-handed':'right','left':'left','left-handed':'left',
            'ambidextrous':'both','both':'both'}.get(value, '')


def brand_for(title, value):
    value = str(value or '').strip()
    words = title.casefold().split()
    if value.casefold() in ('fender','squier') and ('squier' in words or 'fender' in words):
        return 'Squier' if 'squier' in words else 'Fender'
    return value


def prepare(source, review_list, training, output):
    if output.exists():
        raise FileExistsError(output)
    reviewed = json.loads(review_list.read_text(encoding='utf-8'))
    classes = reviewed['classes']
    status = reviewed.get('status', 'agent draft')
    names = reviewed.get('names', {})
    complete = {asin for asin, kind in classes.items() if kind == 'complete_guitar'}
    includes_amp, includes_cable = (set(reviewed['includes'][item]) for item in ('amp', 'cable'))
    unsure = set(reviewed['unsure'])
    if not (includes_amp | includes_cable | unsure | set(names)) <= complete:
        raise ValueError('Included items, unsure items and names must refer to complete guitars')
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=f'.{output.name}.', delete=False) as file:
        stage = Path(file.name)
    try:
        with closing(sqlite3.connect(source.resolve().as_uri() + '?mode=ro', uri=True)) as raw, closing(sqlite3.connect(stage)) as db:
            raw.row_factory = sqlite3.Row
            catalog = {row['parent_asin']:row for row in raw.execute("SELECT * FROM products WHERE app_product_type='electric_guitars'")}
            priced = {key for key, row in catalog.items() if row['archived_price_cents'] is not None}
            if priced != set(classes):
                raise ValueError('Reviewed classification does not cover every priced electric guitar listing')
            for asin, _, price in (AMP, CABLE):
                record = raw.execute('SELECT archived_price_cents FROM products WHERE parent_asin=?', (asin,)).fetchone()
                if record is None or record[0] != price:
                    raise ValueError(f'Fixed accessory price does not match archive for {asin}')
            count = training_counts(training, catalog)
            db.executescript(SCHEMA)
            with db:
                brand_conflicts = []
                for asin, kind in sorted(classes.items()):
                    row = catalog[asin]
                    specs = json.loads(row['specs_json'])
                    raw_hand = specs.get('Hand Orientation')
                    listing_brand = str(specs.get('Brand') or '').strip()
                    brand = brand_for(row['title'], listing_brand)
                    name = names.get(asin) or short_name(row['title'], brand)
                    if listing_brand.casefold() != brand.casefold():
                        brand_conflicts.append({'parent_asin':asin,'listingBrand':listing_brand,'titleBrand':brand})
                    amp, cable = asin in includes_amp, asin in includes_cable
                    price = row['archived_price_cents']
                    total = setup_total(price, amp, cable) if asin in complete else None
                    db.execute('INSERT INTO listings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', (
                        asin,row['title'],kind,price,brand,name,raw_hand,
                        normalize_hand(raw_hand),pickup_class(specs.get('Guitar Pickup Configuration')),amp,cable,
                        asin in unsure,row['specs_json'],row['features_json'],row['description_json'],total))
                    db.execute('INSERT INTO popularity VALUES (?, ?)',(asin,count[asin]))
                review_count = 0
                for review in raw.execute('SELECT id,parent_asin,stars,title,body,timestamp_ms FROM reviews ORDER BY id'):
                    if review['parent_asin'] not in complete:
                        continue
                    db.execute('INSERT INTO reviews VALUES (?, ?, ?, ?, ?, ?)',tuple(review))
                    review_count += 1
                    if review['stars'] >= 4:
                        db.executemany('INSERT INTO quote_sentences VALUES (?, ?, ?)',
                                       ((review['id'], position, value) for position,value in enumerate(sentences(review['body']))))
                ranking = db.execute('SELECT * FROM rank_inputs')
                if tuple(item[0] for item in ranking.description) != RANK_COLUMNS:
                    raise ValueError('Rank input columns do not match the allowlist')
                demo = shortlist([RankRow(*row) for row in ranking], Filters(budget=25000))
                metadata = {
                    'catalogVersion': digest(source), 'catalogReviewVersion': digest(review_list), 'catalogReviewStatus': status,
                    'rankerVersion': digest(training), 'rulesVersion': digest(Path(__file__).with_name('store_rules.py')),
                    'candidateListings': len(catalog), 'unknownPrice': len(catalog)-len(priced),
                    'unknownHand': sum(not normalize_hand(json.loads(row['specs_json']).get('Hand Orientation')) for row in catalog.values()),
                    'completeGuitars': len(complete), 'excludedPricedListings': len(priced)-len(complete),
                    'unreviewedTypeListings': len(catalog)-len(classes),
                    'unresolvedPricedTypes': len(priced-set(classes)),
                    'listingBrandConflicts': len(brand_conflicts), 'brandConflictDetails': brand_conflicts,
                    'uncertainIncludedCableListings': len(unsure),
                    'currencyBasis': 'USD display convention for the demo; currency not specified by archive',
                    'reviews': review_count, 'automatedReviewCounts': 'deferred',
                    'demoWithin': demo['within'], 'demoIds': demo['ids'], 'demoMatchesDesign': demo['ids'] == DESIGN_DEMO_IDS,
                    'namedByReview': len(set(names) & complete), 'namedByRule': len(complete - set(names)),
                }
                db.executemany('INSERT INTO metadata VALUES (?, ?)', ((key,json.dumps(value)) for key,value in metadata.items()))
            if db.execute('PRAGMA integrity_check').fetchone() != ('ok',) or db.execute('PRAGMA foreign_key_check').fetchone():
                raise ValueError('Prepared SQLite catalog failed integrity checks')
        os.link(stage, output)
    finally:
        stage.unlink(missing_ok=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description='Prepare a new Fretline store catalog')
    for arg in ('source','catalog-review','training','output'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--report', type=Path, help='Write the audit to a new JSON file')
    args = parser.parse_args()
    if args.report is not None and (args.report.exists() or args.report.resolve() == args.output.resolve()):
        parser.error('Report must be a new path, separate from the database')
    report = json.dumps(prepare(args.source,args.catalog_review,args.training,args.output),indent=2) + '\n'
    if args.report is not None:
        with args.report.open('x',encoding='utf-8') as handle:
            handle.write(report)
    print(report, end='')


if __name__ == '__main__':
    main()
