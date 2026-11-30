import gzip
import json
import sqlite3
from contextlib import closing

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from backend.import_catalog import import_catalog, price_cents


@pytest.mark.parametrize(('raw', 'expected'), [
    ('249.99', 24999), ('250', 25000), ('None', None), (None, None),
    ('$250', None), ('2.999', None), ('0', None),
])
def test_price_conversion(raw, expected):
    assert price_cents(raw) == expected


def test_import_is_scoped_and_does_not_overwrite(tmp_path):
    guitar, part, other, no_reviews = 'B07J9JR6VP', 'B00TH94BAK', 'B000000001', 'B000000002'
    catalog = tmp_path / 'catalog.parquet'
    pq.write_table(pa.table({
        'parent_asin': [guitar, part, other, no_reviews], 'title': ['Guitar', 'Neck', 'Other', 'Drum'],
        'price': ['249.99', '99', '50', '70'], 'categories': [['Music']] * 4,
        'features': [['feature']] * 4, 'description': [['description']] * 4,
        'details': ['{"Brand":"Test"}'] * 4,
    }), catalog)
    (tmp_path / 'products.json').write_text(json.dumps({
        guitar: 'electric_guitars', part: 'electric_guitars', other: 'headphones',
    }))
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'source_revision': 'fixture', 'reviews_kept': 3,
                                    'reviews_per_type': {'electric_guitars': 2}}))
    with gzip.open(tmp_path / 'reviews.jsonl.gz', 'wt') as reviews:
        for asin in (guitar, part, other):
            reviews.write(json.dumps({'parent_asin': asin, 'rating': 4, 'title': '', 'text': 'Review', 'timestamp': 1}) + '\n')

    output = tmp_path / 'output.sqlite'
    assert import_catalog([catalog], tmp_path, output) == (2, 2)
    with closing(sqlite3.connect(output)) as db:
        assert db.execute('SELECT listing_status, archived_price_cents, currency FROM products WHERE parent_asin=?', (guitar,)).fetchone() == ('demo_guitar', 24999, None)
        assert db.execute('SELECT listing_status FROM products WHERE parent_asin=?', (part,)).fetchone() == ('known_part',)
        assert not db.execute('SELECT 1 FROM reviews WHERE parent_asin=?', (other,)).fetchone()
    with pytest.raises(FileExistsError):
        import_catalog([catalog], tmp_path, output)

    training = tmp_path / 'fixture.train.csv'
    training.write_text(f'user_id,parent_asin,rating,timestamp\nprivate,{guitar},5,1\nprivate,{no_reviews},4,2\n')
    full = tmp_path / 'full.sqlite'
    assert import_catalog([catalog], tmp_path, full, training) == (4, 3)
    with closing(sqlite3.connect(full)) as db:
        assert {row[0] for row in db.execute('SELECT parent_asin FROM products WHERE in_training_catalog = 1')} == {guitar, no_reviews}
        assert db.execute('SELECT app_product_type FROM products WHERE parent_asin=?', (other,)).fetchone() == ('headphones',)
        assert db.execute('SELECT count(*) FROM reviews WHERE parent_asin=?', (no_reviews,)).fetchone() == (0,)
        assert {row[1] for row in db.execute('PRAGMA table_info(products)')}.isdisjoint({'user_id', 'rating', 'timestamp'})
    with pytest.raises(ValueError, match=r'\.train\.csv'):
        import_catalog([catalog], tmp_path, tmp_path / 'rejected.sqlite', tmp_path / 'fixture.test.csv')
    training.write_text('parent_asin\nNOT_IN_CATALOG\n')
    missing = tmp_path / 'missing.sqlite'
    with pytest.raises(ValueError, match='1 training IDs'):
        import_catalog([catalog], tmp_path, missing, training)
    assert not missing.exists()

    manifest.write_text(json.dumps({'source_revision': 'fixture', 'reviews_per_type': {'electric_guitars': 3}}))
    invalid_output = tmp_path / 'invalid.sqlite'
    with pytest.raises(ValueError, match='Review coverage mismatch'):
        import_catalog([catalog], tmp_path, invalid_output)
    assert not invalid_output.exists()
