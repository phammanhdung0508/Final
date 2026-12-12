import json
import sqlite3
from contextlib import closing

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.archive_catalog import OTHER, register_archive


GUITARS = 'Guitars'
ACCESSORIES = 'Instrument Accessories'


@pytest.fixture
def make_archive(tmp_path):
    def build(products, ranked=None):
        path = tmp_path / 'archive.sqlite'
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript('''
                CREATE TABLE products(parent_asin TEXT PRIMARY KEY, title TEXT, archived_price_cents INTEGER,
                    categories_json TEXT, description_json TEXT NOT NULL DEFAULT '[]',
                    features_json TEXT NOT NULL DEFAULT '[]', specs_json TEXT NOT NULL DEFAULT '{}');
                CREATE TABLE reviews(parent_asin TEXT);
            ''')
            db.executemany('''INSERT INTO products(parent_asin, title, archived_price_cents, categories_json,
                description_json, features_json, specs_json) VALUES (?, ?, ?, ?, ?, ?, ?)''', [
                (asin, title, price, json.dumps(['Musical Instruments', category] if category else []),
                 *(metadata if metadata else ('[]', '[]', '{}')))
                for product in products
                for asin, title, price, category, _ in [product[:5]]
                for metadata in [product[5:8]]
            ])
            db.executemany('INSERT INTO reviews VALUES (?)', [
                (asin,) for product in products
                for asin, _, _, _, reviews in [product[:5]] for _ in range(reviews)
            ])
        order_path = None
        if ranked is not None:
            order_path = tmp_path / 'browse_order.sqlite'
            with closing(sqlite3.connect(order_path)) as db, db:
                db.execute('CREATE TABLE product_order(position INTEGER PRIMARY KEY, asin TEXT NOT NULL UNIQUE)')
                db.executemany('INSERT INTO product_order(position, asin) VALUES (?, ?)', enumerate(ranked))
        api = FastAPI()
        return register_archive(api, path, set(), lambda _: None, lambda _: {}, order_path), api

    return build


def ids(rows):
    return [row['id'] for row in rows]


@pytest.mark.parametrize('category', ['', GUITARS])
def test_classic_comfortable_guitar_keeps_strong_and_partial_title_matches(make_archive, category):
    archive, _ = make_archive([
        ('B000000001', 'Classic Comfortable Guitar', 50000, GUITARS, 0),
        ('B000000002', 'Classic Student Guitar', 49999, GUITARS, 11),
        ('B000000003', 'Comfortable Cedar Guitars', 48000, GUITARS, 1),
        ('B000000004', 'Classical Guitar', 49999, GUITARS, 24),
        ('B000000005', 'Classic Comfortable Stool', 10000, ACCESSORIES, 35),
        ('B000000006', 'Classic Comfortable Guitarist Handbook', 2000, GUITARS, 35),
    ])
    rows = archive.search_for_agent('classic comfortable guitar', category, None, 50000)
    assert ids(rows) == ['B000000001', 'B000000002', 'B000000003', 'B000000004']
    assert [row['review_count'] for row in rows] == [0, 11, 1, 24]


def test_classical_guitar_ranks_instruments_before_accessories_and_only_then_caps(make_archive):
    bundle, acoustic, case, unclassified = (f'B{n:09}' for n in range(1, 5))
    strings = [f'B{n:09}' for n in range(20, 34)]
    archive, _ = make_archive([
        (bundle, 'Classical Guitar Bundle with Classical Guitar Gig Bag', 50000, GUITARS, 0),
        (acoustic, 'Classical Acoustic Guitar', 49000, GUITARS, 0),
        (case, 'Classical Guitar Case', 4500, GUITARS, 30),
        (unclassified, 'Classical Guitar', 30000, None, 40),
        *((asin, 'Classical Guitar Strings', 1200, GUITARS, 20) for asin in strings),
        ('B000000090', 'Classical Guitar Strings', 1000, ACCESSORIES, 50),
    ])
    for category in ('', GUITARS):
        found = ids(archive.search_for_agent('classical guitar', category, None, 50000))
        assert found[:2] == [bundle, acoustic]
        assert len(found) == len(set(found)) == 12
    assert ids(archive.search_for_agent('classical guitar', '', None, 50000))[2] == unclassified
    assert ids(archive.search_for_agent('classical guitar strings', '', None, 50000))[0] == 'B000000090'
    assert ids(archive.search_for_agent('strings for classical guitar', '', None, 50000))[0] == 'B000000090'


@pytest.mark.parametrize('title', ['Classical Guitar, Gig Bag Included',
                                  'Classical Guitar Includes a Classical Guitar Gig Bag'])
def test_classical_guitar_with_an_included_bag_keeps_its_guitar_rank(make_archive, title):
    archive, _ = make_archive([
        ('B000000001', title, 49000, GUITARS, 0),
        ('B000000002', 'Classical Guitar Case', 3000, GUITARS, 20),
    ])
    assert ids(archive.search_for_agent('classical guitar', GUITARS, None, 50000)) == ['B000000001', 'B000000002']


def test_guitar_search_prefers_instruments_but_explicit_miniature_search_finds_models(make_archive):
    guitar, miniature = 'B000000001', 'B000000002'
    archive, _ = make_archive([
        (guitar, 'Student 3/4 Size Guitar', 12000, GUITARS, 0),
        (miniature, 'Classic Sunburst Finish Miniature Guitar', 3000, GUITARS, 24),
    ])
    assert ids(archive.search_for_agent('classic comfortable guitar', GUITARS, None, 50000)) == [guitar, miniature]
    assert ids(archive.search_for_agent('miniature guitar', GUITARS, None, 50000))[0] == miniature


def test_title_phrase_then_local_reviews_then_stable_id_resolve_equal_overlap(make_archive):
    archive, _ = make_archive([
        ('B000000002', 'Cedar/Tone Guitar', 50000, GUITARS, 2),
        ('B000000003', 'Cedar Tone Guitar', 50000, GUITARS, 2),
        ('B000000004', 'Cedar Tone Guitar', 50000, GUITARS, 0),
        ('B000000005', 'Tone Cedar Guitar', 50000, GUITARS, 40),
        ('B000000006', 'Tone Guitar', 50000, GUITARS, 50),
    ])
    assert ids(archive.search_for_agent('CEDAR---TONE guitar guitar', GUITARS, None, None)) == [
        'B000000003', 'B000000002', 'B000000004', 'B000000005', 'B000000006',
    ]


@pytest.mark.parametrize('query', ['classical guitar', '   '])
def test_price_bounds_and_category_apply_to_text_and_blank_queries(make_archive, query):
    at, below, above, unknown, elsewhere, unclassified = (f'B{n:09}' for n in range(1, 7))
    archive, _ = make_archive([
        (at, 'Student Guitar', 50000, GUITARS, 0),
        (below, 'Classical Guitar', 49999, GUITARS, 4),
        (above, 'Classical Guitar', 50001, GUITARS, 5),
        (unknown, 'Classical Guitar', None, GUITARS, 6),
        (elsewhere, 'Classical Guitar Strings', 50000, ACCESSORIES, 12),
        (unclassified, 'Classical Guitar', 50000, None, 15),
    ])
    assert ids(archive.search_for_agent(query, GUITARS, 50000, 50000)) == [at]
    assert ids(archive.search_for_agent(query, GUITARS, 50000, None)) == [above, at]
    assert ids(archive.search_for_agent(query, GUITARS, None, 50000)) == [below, at]
    assert ids(archive.search_for_agent(query, GUITARS, None, None)) == [unknown, above, below, at]
    assert ids(archive.search_for_agent(query, OTHER, 50000, 50000)) == [unclassified]
    assert archive.search_for_agent(query, GUITARS, None, 49998) == []


def test_blank_category_query_caps_after_ranking(make_archive):
    archive, _ = make_archive([
        (f'B{n:09}', 'Guitar', 10000, GUITARS, 20 - n) for n in range(1, 15)
    ])
    assert ids(archive.search_for_agent('', GUITARS, None, None)) == [f'B{n:09}' for n in range(1, 13)]


def test_known_asin_never_falls_back_to_an_impostor_title(make_archive):
    exact, impostor, model, unpriced = (f'B{n:09}' for n in range(1, 5))
    archive, _ = make_archive([
        (exact, 'Cedar Guitar', 50000, GUITARS, 1),
        (impostor, f'Case for {exact}', 5000, ACCESSORIES, 10),
        (model, 'Cedar Guitar XT12345678', 42000, GUITARS, 0),
        (unpriced, 'Maple Guitar', None, GUITARS, 0),
    ])
    row, = archive.search_for_agent(f' {exact.lower()} ', '', 50000, 50000)
    assert row == {'id': exact, 'title': 'Cedar Guitar', 'price': 50000, 'category': GUITARS,
                   'guided': False, 'photo': None, 'review_count': 1}
    assert ids(archive.search_for_agent(exact, '', None, None)) == [exact]
    assert archive.search_for_agent(exact, ACCESSORIES, None, None) == []
    assert archive.search_for_agent(exact, '', None, 49999) == []
    assert ids(archive.search_for_agent(unpriced, GUITARS, None, None)) == [unpriced]
    assert archive.search_for_agent(unpriced, GUITARS, 0, None) == []
    assert ids(archive.search_for_agent('xt12345678', '', None, None)) == [model]
    assert archive.search_for_agent('XT1234567Z', '', None, None) == []


@pytest.mark.parametrize('query', ['%_--!?$', "unrelated' OR 1=1 --", 'a b c d e f g h cedar'])
def test_nonempty_query_without_a_matching_bounded_term_returns_nothing(make_archive, query):
    archive, _ = make_archive([('B000000001', 'Cedar Guitar', 50000, GUITARS, 0)])
    assert archive.search_for_agent(query, GUITARS, None, None) == []


def test_recommendations_filter_ranked_ids_before_limit_and_include_boundaries(make_archive):
    from backend.agent.recommendations import RecommendationQuery

    ranked = ('B000000003', 'B000000001', 'B000000002', 'B000000004')
    archive, _ = make_archive([
        ('B000000001', 'Classic Guitar', 10000, GUITARS, 0),
        ('B000000002', 'Classic Guitar', 10001, GUITARS, 0),
        ('B000000003', 'Classic Bass', 10000, 'Bass Guitars', 0),
        ('B000000004', 'Classic Guitar', None, GUITARS, 0),
    ])
    query = RecommendationQuery.model_validate({'query': 'classic', 'category': GUITARS,
                                                'minimum': 10000, 'maximum': 10000, 'limit': 1})
    rows = archive.select_recommendations(ranked, query)
    assert ids(rows) == ['B000000001']

    unrestricted = RecommendationQuery.model_validate({'query': 'classic', 'limit': 2})
    assert ids(archive.select_recommendations(ranked, unrestricted)) == ['B000000003', 'B000000001']


def test_brand_filter_matches_catalog_brand_or_title_in_ranked_and_archive_search(make_archive):
    from backend.agent.recommendations import RecommendationQuery

    yamaha_spec, yamaha_title, pearl = (f'B{n:09}' for n in range(1, 4))
    archive, _ = make_archive([
        (yamaha_spec, 'Electronic Drum Kit', 30000, 'Drums & Percussion', 1,
         '[]', '[]', '{"Brand":"Yamaha"}'),
        (yamaha_title, 'Yamaha Acoustic Snare Drum', 12000, 'Drums & Percussion', 2,
         '[]', '[]', '{}'),
        (pearl, 'Pearl Drum Kit', 25000, 'Drums & Percussion', 20,
         '[]', '[]', '{"Brand":"Pearl"}'),
    ])
    query = RecommendationQuery.model_validate({'brand': 'Yamaha', 'category': 'Drums & Percussion'})
    assert ids(archive.select_recommendations((pearl, yamaha_spec, yamaha_title), query)) == [yamaha_spec, yamaha_title]
    assert ids(archive.search_for_agent('', 'Drums & Percussion', None, None, brand='Yamaha')) == [
        yamaha_title, yamaha_spec,
    ]


def test_refined_recommendations_apply_features_and_skip_already_shown_items(make_archive):
    from backend.agent.recommendations import RecommendationQuery

    shown, electronic, acoustic, quiet = (f'B{n:09}' for n in range(1, 5))
    archive, _ = make_archive([
        (shown, 'Acoustic Drum Kit', 30000, 'Drums & Percussion', 10,
         '[]', '["acoustic shell"]', '{}'),
        (electronic, 'Electronic Drum Kit', 25000, 'Drums & Percussion', 20,
         '[]', '["electronic"]', '{}'),
        (acoustic, 'Acoustic Snare Drum', 12000, 'Drums & Percussion', 5,
         '[]', '["wood shell"]', '{}'),
        (quiet, 'Quiet Acoustic Practice Drum', 8000, 'Drums & Percussion', 3,
         '[]', '["acoustic"]', '{}'),
    ])
    query = RecommendationQuery.model_validate({
        'query': 'drum', 'category': 'Drums & Percussion', 'include_terms': ['acoustic'],
        'exclude_terms': ['electronic'], 'limit': 6,
    })
    expected = [acoustic, quiet]
    assert ids(archive.select_recommendations((electronic, acoustic, quiet), query)) == expected
    assert ids(archive.search_for_agent('drum', 'Drums & Percussion', None, None,
                                        include_terms=query.include_terms, exclude_terms=query.exclude_terms,
                                        exclude_ids=(shown,), limit=6)) == expected


def test_browse_keeps_substring_and_filter_and_descending_id_pages(make_archive):
    archive, api = make_archive([
        *((f'B{n:09}', 'Classical Guitarist Handbook', 2000, GUITARS, n) for n in range(1, 26)),
        ('B000000098', 'Classical Guitar Strings', 1500, ACCESSORIES, 0),
        ('B000000099', 'Classical Handbook', 2000, GUITARS, 0),
    ])
    with TestClient(api) as client:
        params = {'q': 'guita classical', 'category': GUITARS}
        first = client.get('/api/archive', params=params).json()
        last = client.get('/api/archive', params={**params, 'page': 3}).json()
    assert (first['page'], first['pages'], first['total']) == (1, 2, 25)
    assert ids(first['items']) == [f'B{n:09}' for n in range(25, 1, -1)]
    assert (last['page'], ids(last['items'])) == (2, ['B000000001'])
    assert archive.page_ids('guita classical', GUITARS, 2) == ['B000000001']


def test_browse_ranks_graph_products_first_then_keeps_every_cold_listing(make_archive):
    products = [(f'B{n:09}', 'Classical Guitar', 2000, GUITARS, 0) for n in range(1, 27)]
    ranked = ['B000000025', 'B000000003', 'B000000001', 'B000000020']
    archive, api = make_archive(products, ranked=ranked)
    expected = ranked + sorted({asin for asin, *_ in products} - set(ranked), reverse=True)
    with TestClient(api) as client:
        first = client.get('/api/archive', params={'category': GUITARS}).json()
        last = client.get('/api/archive', params={'category': GUITARS, 'page': 2}).json()
    assert (first['total'], first['pages']) == (26, 2)
    assert ids(first['items']) == expected[:24]
    assert (last['page'], ids(last['items'])) == (2, expected[24:])
    assert archive.page_ids('', GUITARS, 2) == sorted({asin for asin, *_ in products}, reverse=True)[24:]
    assert archive.browse_page_ids('', GUITARS, 2) == expected[24:]
    from backend.agent.shopping import ShoppingQuestion, resolve_page
    request = ShoppingQuestion(text='Compare the first two', view='browse', category=GUITARS)
    assert resolve_page(request, archive).product_ids == tuple(sorted({asin for asin, *_ in products}, reverse=True)[:24])
    assert resolve_page(request, archive, storefront_order=True).product_ids == tuple(expected[:24])
