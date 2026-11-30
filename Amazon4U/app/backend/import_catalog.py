import argparse
import gzip
import hashlib
import json
import os
import re
import sqlite3
import tempfile
from contextlib import closing
from decimal import Decimal
from pathlib import Path

import duckdb


DEMO_GUITARS = frozenset({'B07J9JR6VP', 'B07D5TR3R2', 'B09W9ZJBKC', 'B0BGQG84Y4'})
KNOWN_PARTS = frozenset({'B00TH94BAK', 'B0148JN7QM'})
SPECS = (
    'Brand', 'Number of Strings', 'Body Material', 'Guitar Pickup Configuration',
    'Guitar Bridge System', 'Fretboard Material', 'Neck Material Type', 'Hand Orientation',
)

SCHEMA = '''
PRAGMA foreign_keys = ON;
PRAGMA user_version = 2;
CREATE TABLE products (
    parent_asin TEXT PRIMARY KEY NOT NULL,
    title TEXT NOT NULL,
    listing_status TEXT NOT NULL CHECK (listing_status IN ('demo_guitar', 'known_part', 'unreviewed')),
    archived_price_raw TEXT,
    archived_price_cents INTEGER CHECK (archived_price_cents > 0),
    currency TEXT,
    in_training_catalog INTEGER CHECK (in_training_catalog IN (0, 1)),
    app_product_type TEXT,
    categories_json TEXT NOT NULL,
    features_json TEXT NOT NULL,
    description_json TEXT NOT NULL,
    specs_json TEXT NOT NULL
);
CREATE TABLE reviews (
    id INTEGER PRIMARY KEY,
    parent_asin TEXT NOT NULL REFERENCES products(parent_asin),
    stars INTEGER NOT NULL CHECK (stars BETWEEN 1 AND 5),
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL
);
CREATE INDEX products_status_price ON products(listing_status, archived_price_cents);
CREATE INDEX reviews_product_stars ON reviews(parent_asin, stars);
CREATE TABLE import_metadata (key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL);
'''


def price_cents(value):
    value = (value or '').strip()
    if not re.fullmatch(r'[0-9]{1,9}(?:\.[0-9]{1,2})?', value):
        return None
    cents = int(Decimal(value) * 100)
    return cents or None


def listing_status(asin):
    if asin in DEMO_GUITARS:
        return 'demo_guitar'
    if asin in KNOWN_PARTS:
        return 'known_part'
    return 'unreviewed'


def load_products(db, catalog_paths, product_types, review_ids, training):
    with closing(duckdb.connect(config={'memory_limit': '512MB', 'threads': '1', 'temp_directory': ''})) as source:
        paths = list(map(str, catalog_paths))
        if training is None:
            training_ids = None
            rows = source.execute('''
                SELECT parent_asin, title, price, categories, features, description, details
                FROM read_parquet(?) WHERE parent_asin IN (SELECT unnest(?))
            ''', [paths, sorted(review_ids)])
        else:
            training_ids = {row[0] for row in source.execute('''
                SELECT DISTINCT parent_asin FROM read_csv(?, all_varchar=true)
            ''', [str(training)]).fetchall()}
            if not training_ids or None in training_ids or '' in training_ids:
                raise ValueError('Training catalog must contain valid product IDs')
            rows = source.execute('''
                SELECT parent_asin, title, price, categories, features, description, details
                FROM read_parquet(?)
            ''', [paths])
        missing_review_ids = set(review_ids)
        missing_training_ids = set(training_ids or ())
        count = 0
        while batch := rows.fetchmany(256):
            products = []
            for asin, title, price, categories, features, description, details in batch:
                raw_specs = json.loads(details) if details else {}
                specs = {name: raw_specs[name] for name in SPECS if isinstance(raw_specs, dict) and name in raw_specs}
                products.append((
                    asin, title, listing_status(asin), price, price_cents(price),
                    None if training_ids is None else int(asin in training_ids), product_types.get(asin),
                    json.dumps(categories or []), json.dumps(features or []),
                    json.dumps(description or []), json.dumps(specs),
                ))
                missing_review_ids.discard(asin)
                missing_training_ids.discard(asin)
            db.executemany('INSERT INTO products VALUES (?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?)', products)
            count += len(products)
    if missing_review_ids or missing_training_ids:
        raise ValueError(f'Missing metadata: {len(missing_review_ids)} reviewed IDs and {len(missing_training_ids)} training IDs')
    return count


def review_rows(path, ids):
    with gzip.open(path, 'rt', encoding='utf-8') as source:
        for line in source:
            review = json.loads(line)
            asin = review['parent_asin']
            if asin not in ids:
                continue
            stars = review['rating']
            if type(stars) not in (int, float) or stars not in (1, 2, 3, 4, 5):
                raise ValueError(f'Invalid review rating for {asin}')
            yield asin, int(stars), review['title'] or '', review['text'] or '', review['timestamp']


def fingerprint(path):
    with path.open('rb') as source:
        return {'file': path.name, 'sha256': hashlib.file_digest(source, 'sha256').hexdigest()}


def import_catalog(catalog_paths, review_dir, output, training=None):
    if output.exists():
        raise FileExistsError(output)
    if training is not None and not training.resolve().name.endswith('.train.csv'):
        raise ValueError('Training input must be a .train.csv file')
    product_file = review_dir / 'products.json'
    review_file = review_dir / 'reviews.jsonl.gz'
    manifest_file = review_dir / 'manifest.json'
    product_types = json.loads(product_file.read_text(encoding='utf-8'))
    ids = (set(product_types) if training is not None else
           {asin for asin, product_type in product_types.items() if product_type == 'electric_guitars'})
    if not ids:
        raise ValueError('No matching listings in the review extract')
    manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
    expected_reviews = (manifest['reviews_kept'] if training is not None else
                        manifest['reviews_per_type']['electric_guitars'])
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=f'.{output.name}.', delete=False) as temp:
        staging = Path(temp.name)
    try:
        with closing(sqlite3.connect(staging)) as db:
            db.executescript(SCHEMA)
            with db:
                products = load_products(db, catalog_paths, product_types, ids, training)
                db.executemany('INSERT INTO reviews(parent_asin, stars, title, body, timestamp_ms) VALUES (?, ?, ?, ?, ?)',
                               review_rows(review_file, ids))
                count, covered = db.execute('SELECT count(*), count(DISTINCT parent_asin) FROM reviews').fetchone()
                if count != expected_reviews or covered != len(ids):
                    raise ValueError(f'Review coverage mismatch: {count} reviews over {covered} listings')
                inputs = [*catalog_paths, product_file, review_file, manifest_file]
                if training is not None:
                    inputs.append(training)
                metadata = {
                    'review_source_revision': manifest['source_revision'],
                    'catalog_scope': 'all_musical_instruments' if training is not None else 'electric_guitars',
                    'inputs': [fingerprint(path) for path in inputs],
                }
                db.executemany('INSERT INTO import_metadata VALUES (?, ?)',
                               ((key, json.dumps(value)) for key, value in metadata.items()))
            if db.execute('PRAGMA integrity_check').fetchone() != ('ok',) or db.execute('PRAGMA foreign_key_check').fetchone():
                raise ValueError('SQLite integrity check failed')
        os.link(staging, output)
    finally:
        staging.unlink(missing_ok=True)
    return products, count


def main():
    parser = argparse.ArgumentParser(description='Build a new local Fretline SQLite catalog')
    parser.add_argument('--catalog', nargs='+', type=Path, required=True)
    parser.add_argument('--reviews', type=Path, required=True)
    parser.add_argument('--training', type=Path, help='Import all catalog rows and mark product IDs in this training CSV')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    products, reviews = import_catalog(args.catalog, args.reviews, args.output, args.training)
    print(f'{args.output}: {products} listings, {reviews} archived reviews')


if __name__ == '__main__':
    main()
