import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.store_api import TTL, create_app, rows_from


CATALOG = Path(__file__).resolve().parents[1] / 'data/fretline-p1-v5.sqlite'
IDS = ['B0C4CJND96', 'B0CBSSQ6RC', 'B08XL4NHL3', 'B09MK4X8YN']


@pytest.fixture
def store(tmp_path):
    if not CATALOG.is_file():
        pytest.skip('Prepare the local P1 catalog to run archive integration tests')
    state = tmp_path / 'session.sqlite'
    with TestClient(create_app(CATALOG, state)) as client:
        yield client, state


def test_ranker_rejects_review_data_even_with_valid_ranking_columns():
    with sqlite3.connect(':memory:') as db:
        db.execute('''CREATE VIEW rank_inputs AS SELECT 'A' AS parent_asin, 5 AS popularity_count,
            1 AS eligible, 100 AS setup_total, 'right' AS hand, 'Brand' AS brand,
            0 AS amp, 0 AS cable, 99 AS rating_number''')
        with pytest.raises(RuntimeError, match='Invalid ranking columns'):
            rows_from(db)


def test_demo_search_and_compare(store):
    client, _ = store
    interpreted = client.post('/api/interpret', json={'text': 'First guitar for my 12-year-old. About $250 total. They want to play rock.'}).json()
    assert interpreted['filters']['budget'] == 25000 and {'age 12', 'rock'} <= set(interpreted['youSaid'])
    first = client.post('/api/search', json=interpreted['filters']).json()
    second = client.post('/api/search', json=interpreted['filters']).json()
    assert first['within'] == 12 and first['revision'] == second['revision']
    assert [r['parent_asin'] for r in first['items']] == IDS
    assert [r['setup_total'] for r in first['items']] == [21097,24078,22097,19999]
    ordered = [IDS[3], IDS[1]]
    compared = client.post('/api/compare', json={'ids': ordered, 'budget': 25000}).json()
    assert [r['parent_asin'] for r in compared['items']] == ordered
    assert '$199.99' in compared['summary'][1]
    assert client.post('/api/compare', json={'ids': [IDS[0],IDS[0]]}).status_code == 422
    assert client.get('/api/products/B00TH94BAK').status_code == 404


def test_prior_search_keeps_its_private_words(store):
    client, _ = store
    rock = client.post('/api/interpret', json={'text': 'About $250 total rock'}).json()
    jazz = client.post('/api/interpret', json={'text': 'About $250 total jazz'}).json()
    assert rock['context'] != jazz['context']
    payload = rock['filters'] | {'context': rock['context']}
    assert client.post('/api/search', json=payload).json()['youSaid'] == ['rock']
    assert client.post('/api/search', json=rock['filters']).json()['youSaid'] == []
    with TestClient(client.app) as other:
        assert other.post('/api/search', json=payload).json()['youSaid'] == []


def test_cart_adds_are_atomic_and_retry_safe(store):
    client, _ = store
    route = f'/api/cart/{IDS[3]}'
    assert client.put(route, json={'quantity': 1}).status_code == 200
    with TestClient(client.app, cookies=dict(client.cookies)) as second:
        for tab, action_id in ((client, 'c6bbe81f-a71c-4ace-98ca-85397f633a88'), (second, 'a6bbe81f-a71c-4ace-98ca-85397f633a88')):
            pending = {'delta': 1, 'action_id': action_id}
            assert tab.patch(route, json=pending).status_code == 200
            assert tab.patch(route, json=pending).status_code == 200
    assert client.get('/api/cart').json()['items'][0]['quantity'] == 3


def test_cart_renews_idle_cookie_and_reports_expiry(store):
    client, _ = store
    assert client.put(f'/api/cart/{IDS[0]}', json={'quantity':1}).status_code == 200
    cookies = client.get('/api/cart').headers.get_list('set-cookie')
    assert any(cookie.startswith('fretline=') and f'Max-Age={TTL}' in cookie for cookie in cookies)
    client.cookies.delete('fretline')
    assert client.get('/api/cart').json() == {'items':[], 'expired':True}


def test_exact_search_ignores_incidental_brand_and_explains_conflicts(store):
    client, _ = store
    assert client.post('/api/search', json={'model':'PRS','hand':'any'}).json()['items'] == []
    exact = client.post('/api/search', json={'model':'IYV IP-350','hand':'any'}).json()
    assert [item['parent_asin'] for item in exact['items']] == [IDS[1]]
    card = client.get('/api/products/B07J9JR6VP').json()
    assert card['brand'] == 'Squier'
    assert card['specEvidence']['Brand'] == {'status':'conflict','value':'Fender','source':'2023 listing details','filterValue':'Squier','filterSource':'2023 listing title'}
    assert card['priceCurrencyBasis'] == 'demo convention; currency not specified by archive'


def test_photo_comes_only_from_an_existing_local_file(tmp_path):
    if not CATALOG.is_file():
        pytest.skip('Prepare the local P1 catalog to run archive integration tests')
    media = tmp_path / 'photos'
    media.mkdir()
    (media / f'{IDS[0]}.jpg').write_bytes(b'local photo fixture')
    with TestClient(create_app(CATALOG, tmp_path / 'state.sqlite', photos=media)) as client:
        assert client.get(f'/api/products/{IDS[0]}').json()['photo'] == f'/api/photos/{IDS[0]}'
        response = client.get(f'/api/photos/{IDS[0]}')
        assert response.content == b'local photo fixture' and response.headers['content-type'] == 'image/jpeg'
        assert client.get(f'/api/products/{IDS[1]}').json()['photo'] is None
        assert client.get(f'/api/photos/{IDS[1]}').status_code == 404


def test_review_and_session_paths(store):
    client, state = store
    result = client.get(f'/api/products/{IDS[3]}/reviews?stars=5').json()
    assert result['items'] and all(review['stars'] == 5 for review in result['items'])
    review = result['items'][0]['id']
    assert len(client.get(f'/api/products/{IDS[3]}/reviews?review_id={review}').json()['items']) == 1
    for asin in (IDS[0], IDS[3], IDS[3]):
        assert client.put(f'/api/cart/{asin}',json={'quantity':1}).status_code == 200
    assert [(r['parent_asin'],r['quantity']) for r in client.get('/api/cart').json()['items']] == [(IDS[3],1),(IDS[0],1)]
    with sqlite3.connect(state) as db:
        db.execute('UPDATE sessions SET last_used=?', (int(time.time()) - TTL - 1,))
    assert client.get('/api/cart').json() == {'items':[], 'expired':True}
    assert client.post('/api/search',json={'budget':25000}).json()['within'] == 12
    assert client.post('/api/chat',json={}).status_code == 404


def test_review_text_has_line_breaks_not_html_tags(store):
    client, _ = store
    page = client.get(f'/api/products/{IDS[3]}/reviews').json()
    bodies = [review['body'] for review in page['items']]
    assert bodies and not any('<br' in body for body in bodies)
    assert any('\n' in body for body in bodies)
