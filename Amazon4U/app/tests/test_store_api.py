import json
import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.store_api import TTL, create_app, rows_from


CATALOG = Path(__file__).resolve().parents[1] / 'data/fretline-p1-v6.sqlite'
IDS = ['B0C4CJND96', 'B0CBSSQ6RC', 'B08XL4NHL3', 'B09MK4X8YN']


@pytest.fixture
def store(tmp_path):
    if not CATALOG.is_file():
        pytest.skip('Prepare the local P1 catalog to run archive integration tests')
    state = tmp_path / 'session.sqlite'
    with TestClient(create_app(CATALOG, state)) as client:
        yield client, state


def test_browse_covers_full_archive_without_expanding_guitar_cart(tmp_path):
    archive = CATALOG.with_name('catalog-musical-instruments-v2.sqlite')
    if not CATALOG.is_file() or not archive.is_file():
        pytest.skip('Prepare both local catalogs to run archive integration tests')
    with TestClient(create_app(CATALOG, tmp_path / 'archive-state.sqlite', archive=archive)) as client:
        first = client.get('/api/archive').json()
        assert first['total'] == 213593 and len(first['items']) == 24
        assert 'Drums & Percussion' in first['categories']
        drums = {'category': 'Drums & Percussion'}
        a = client.get('/api/archive', params=drums).json()
        b = client.get('/api/archive', params=drums | {'page': 2}).json()
        assert a['total'] == b['total'] == 14530 and b['page'] == 2
        assert len(a['items']) == len(b['items']) == 24
        assert all(item['category'] == drums['category'] for item in a['items'] + b['items'])
        assert {item['id'] for item in a['items']}.isdisjoint(item['id'] for item in b['items'])
        assert client.get('/api/archive', params={'category': 'unrecognized'}).status_code == 422
        mic = client.get('/api/archive', params={'q': 'Shure SM7B'}).json()['items']
        assert mic and all('sm7b' in item['title'].lower() and not item['guided'] for item in mic)
        item = client.get('/api/archive/0000989983').json()
        assert item['price'] is None and item['photo'] is None and not item['guided']
        assert client.put('/api/cart/0000989983', json={'quantity': 1}).status_code == 404
        assert client.get('/api/archive/B0C4CJND96').json()['guided'] is True


def test_startup_rejects_catalog_with_stale_rules(tmp_path):
    catalog, state = tmp_path / 'catalog.sqlite', tmp_path / 'state.sqlite'
    with sqlite3.connect(catalog) as db:
        db.executescript('''CREATE TABLE metadata(name TEXT, value TEXT);
            INSERT INTO metadata VALUES ('rulesVersion', '"old-rules"');
            CREATE TABLE rank_inputs(parent_asin, popularity_count, eligible, setup_total, hand, brand, amp, cable);''')
    with pytest.raises(ValueError, match='Catalog rules version does not match.*Rebuild'):
        create_app(catalog, state)
    assert not state.exists()


def test_local_assistant_uses_current_products_and_never_adds_to_cart(tmp_path):
    if not CATALOG.is_file():
        pytest.skip('Prepare the local P1 catalog to run archive integration tests')
    state = tmp_path / 'chat.sqlite'
    with TestClient(create_app(CATALOG, state, assistant_enabled=True)) as client:
        filters = {'budget': 25000}
        revision = client.post('/api/search', json=filters).json()['revision']
        base = {'filters': filters, 'view': 'shortlist', 'revision': revision}
        first = client.post('/api/chat', json=base | {'text':'What pickups does the first guitar have?'}).json()
        assert first['evidence'][0]['parent_asin'] == IDS[0]
        assert first['evidence'][0]['kind'] == 'listing'
        comparison = client.post('/api/chat', json=base | {'text':'Compare the first two guitars'}).json()
        assert comparison['action'] == {'kind':'compare', 'ids':IDS[:2]}
        proposal = client.post('/api/chat', json=base | {'text':'Add the second guitar to my cart'}).json()
        assert proposal['action'] == {'kind':'cart', 'parent_asin':IDS[1]}
        assert client.get('/api/cart').json()['items'] == []
        assert len(client.get('/api/chat/history').json()['items']) == 3
        with TestClient(client.app) as other:
            assert other.get('/api/chat/history').json()['items'] == []
        stale = client.post('/api/chat', json=base | {'revision':'0' * 64, 'text':'Compare the first two guitars'})
        assert stale.status_code == 409


def test_assistant_history_does_not_rerun_provider_and_unknown_fit_has_no_sources(tmp_path):
    if not CATALOG.is_file():
        pytest.skip('Prepare the local P1 catalog to run archive integration tests')
    from backend.shop_assistant import LocalDemoProvider

    class CountingProvider(LocalDemoProvider):
        calls = 0

        def decide(self, text):
            self.calls += 1
            return super().decide(text)

    provider = CountingProvider()
    with TestClient(create_app(CATALOG, tmp_path / 'history.sqlite', assistant_enabled=True, assistant_provider=provider)) as client:
        base = {'filters':{}, 'view':'product', 'product_id':IDS[3]}
        review = client.post('/api/chat', json=base | {'text':'What do buyers say about tuning?'}).json()
        assert review['evidence'][0]['kind'] == 'review'
        assert review['evidence'][0]['parent_asin'] == IDS[3]
        review_id = review['evidence'][0]['review_id']
        assert len(client.get(f'/api/products/{IDS[3]}/reviews?review_id={review_id}').json()['items']) == 1
        fit = client.post('/api/chat', json=base | {'text':'Do these strings fit this exact model?'}).json()
        assert "can't verify compatibility" in fit['answer'] and not fit['evidence'] and fit['action'] is None
        avoid = client.post('/api/chat', json=base | {'text':"Don't add this guitar to the cart"}).json()
        assert avoid['action'] is None
        for _ in range(2):
            assert len(client.get('/api/chat/history').json()['items']) == 3
        assert provider.calls == 3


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


def test_non_guitar_details_and_reviews_are_listing_scoped(tmp_path):
    archive = CATALOG.with_name('catalog-musical-instruments-v2.sqlite')
    if not CATALOG.is_file() or not archive.is_file():
        pytest.skip('Prepare both local catalogs to run archive integration tests')
    details = tmp_path / 'details.sqlite'
    with sqlite3.connect(details) as db:
        db.execute('CREATE TABLE listing_specs(asin TEXT PRIMARY KEY, specs TEXT NOT NULL)')
        db.execute('INSERT INTO listing_specs VALUES (?,?)', ('B0B89ZSYS7', '{"Connector type":"XLR Connector"}'))
    with TestClient(create_app(CATALOG, tmp_path / 'state.sqlite', archive=archive, archive_details=details)) as client:
        mic = client.get('/api/archive/B0B89ZSYS7').json()
        assert mic['specs']['Connector type'] == 'XLR Connector' and mic['specs']['Brand'] == 'Shure'
        assert mic['categoryPath'][-1] == 'Vocal' and mic['histogram'] == {}
        assert client.get('/api/archive/B0B89ZSYS7/reviews').json()['items'] == []
        phones = client.get('/api/archive/B003LPTAYI').json()
        assert sum(phones['histogram'].values()) == 4749
        reviews = client.get('/api/archive/B003LPTAYI/reviews?stars=5&page=2').json()
        assert len(reviews['items']) == 5 and reviews['page'] == 2
        assert all(row['stars'] == 5 for row in reviews['items'])
        assert client.get('/api/archive/ZZZZZZZZZZ/reviews').status_code == 404


def test_gallery_is_listing_scoped_and_disabled_for_offline_photos(tmp_path):
    archive = CATALOG.with_name('catalog-musical-instruments-v2.sqlite')
    if not CATALOG.is_file() or not archive.is_file():
        pytest.skip('Prepare both local catalogs to run archive integration tests')
    mic = 'B0CKHSKKVZ'
    photo = 'https://m.media-amazon.com/images/I/gallery._AC_.jpg'
    source = {'src': photo, 'thumb': photo}
    index = tmp_path / 'media.sqlite'
    with sqlite3.connect(index) as db:
        db.executescript('CREATE TABLE queue(asin TEXT PRIMARY KEY, urls TEXT);'
                         'CREATE TABLE galleries(asin TEXT PRIMARY KEY, photos TEXT);')
        db.execute('INSERT INTO galleries VALUES (?,?)', (mic, json.dumps([source, {'src':'https://example.org/no.jpg'}])))
    kwargs = {'archive': archive, 'gallery_index': index}
    with TestClient(create_app(CATALOG, tmp_path / 'direct.sqlite', photo_index=index, **kwargs)) as client:
        assert client.get(f'/api/photo-gallery/{mic}').json() == [source]
        assert client.get('/api/photo-gallery/ZZZZZZZZZZ').status_code == 404
        assert client.get('/api/photo-gallery/B0B89ZSYS7').json() == []
    with TestClient(create_app(CATALOG, tmp_path / 'offline.sqlite', **kwargs)) as client:
        assert client.get(f'/api/photo-gallery/{mic}').json() == []


def test_direct_photos_are_opt_in_and_use_only_approved_cdn_urls(tmp_path):
    archive = CATALOG.with_name('catalog-musical-instruments-v2.sqlite')
    if not CATALOG.is_file() or not archive.is_file():
        pytest.skip('Prepare both local catalogs to run archive integration tests')
    index = tmp_path / 'photo-index.sqlite'
    direct = 'https://m.media-amazon.com/images/I/test-photo._AC_.jpg'
    mic = 'B0CKHSKKVZ'
    with sqlite3.connect(index) as db:
        db.execute('CREATE TABLE queue(asin TEXT PRIMARY KEY, urls TEXT NOT NULL)')
        db.executemany('INSERT INTO queue VALUES (?,?)', [(mic, f'["{direct}"]'), (IDS[0], '["https://example.org/image.jpg"]')])
    with TestClient(create_app(CATALOG, tmp_path / 'direct.sqlite', archive=archive, photo_index=index)) as client:
        assert client.get(f'/api/archive/{mic}').json()['photo'] == direct
        assert client.get('/api/archive', params={'q': mic}).json()['items'][0]['photo'] == direct
        assert client.get('/api/photo-links', params=[('id', mic), ('id', IDS[0])]).json() == {mic: direct, IDS[0]: None}
    with TestClient(create_app(CATALOG, tmp_path / 'offline.sqlite', archive=archive)) as client:
        assert client.get(f'/api/archive/{mic}').json()['photo'] is None


def test_archive_listing_photos_use_only_local_files_for_catalog_items(tmp_path):
    archive = CATALOG.with_name('catalog-musical-instruments-v2.sqlite')
    if not CATALOG.is_file() or not archive.is_file():
        pytest.skip('Prepare both local catalogs to run archive integration tests')
    media = tmp_path / 'photos'
    media.mkdir()
    item, unrelated = 'B0CKHSKKVZ', 'ZZZZZZZZZZ'
    (media / f'{item}.jpg').write_bytes(b'local archive photo fixture')
    (media / f'{unrelated}.jpg').write_bytes(b'not a listing')
    with TestClient(create_app(CATALOG, tmp_path / 'state.sqlite', photos=media, archive=archive)) as client:
        photo = f'/api/photos/{item}'
        result = next(row for row in client.get('/api/archive').json()['items'] if row['id'] == item)
        assert result['photo'] == client.get(f'/api/archive/{item}').json()['photo'] == photo
        response = client.get(photo)
        assert response.content == b'local archive photo fixture' and response.headers['content-type'] == 'image/jpeg'
        assert client.get(f'/api/photos/{unrelated}').status_code == 404


def test_buyer_reviews_return_five_per_page_and_count_filtered_pages(store):
    client, _ = store
    path = f'/api/products/{IDS[3]}/reviews'
    first = client.get(path, params={'page': 1}).json()
    second = client.get(path, params={'page': 2}).json()
    assert first['page'] == 1 and second['page'] == 2
    assert len(first['items']) == len(second['items']) == 5
    assert {item['id'] for item in first['items']}.isdisjoint(item['id'] for item in second['items'])
    detail = client.get(f'/api/products/{IDS[3]}').json()
    count = detail['histogram']['5']
    last = client.get(path, params={'page': 99999, 'stars': 5}).json()
    assert last['page'] == last['pages'] == (count + 4) // 5
    assert len(last['items']) == (count - 1) % 5 + 1
    assert all(item['stars'] == 5 for item in last['items'])
    exact = client.get(path, params={'review_id': first['items'][0]['id'], 'page': 2}).json()
    assert exact == {'items': first['items'][:1], 'page': 1, 'pages': 1}
    assert client.get(path, params={'page': 0}).status_code == 422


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


def test_assistant_answers_the_open_archive_listing_and_distinguishes_unknowns(tmp_path):
    archive = CATALOG.with_name('catalog-musical-instruments-v2.sqlite')
    if not CATALOG.is_file() or not archive.is_file():
        pytest.skip('Prepare the local catalogs to run archive integration tests')
    details = tmp_path / 'details.sqlite'
    with sqlite3.connect(details) as db:
        db.execute('CREATE TABLE listing_specs(asin TEXT PRIMARY KEY, specs TEXT NOT NULL)')
        db.execute('INSERT INTO listing_specs VALUES (?,?)', ('B0B89ZSYS7', '{"Connector type":"XLR Connector"}'))
    with TestClient(create_app(CATALOG, tmp_path / 'chat.sqlite', archive=archive, archive_details=details, assistant_enabled=True)) as client:
        ask = lambda text, **extra: client.post('/api/chat', json={
            'filters':{}, 'view':'listing', 'product_id':'B0B89ZSYS7', 'text':text} | extra).json()
        connector = ask('What connector does this have?')
        assert 'XLR Connector' in connector['answer']
        assert connector['evidence'][0]['view'] == 'listing'
        assert connector['evidence'][0]['parent_asin'] == 'B0B89ZSYS7'
        assert '$399.00' in ask('How much is this?')['answer']
        assert 'reviews' in ask('What do buyers say?')['answer']
        assert 'Try asking' in ask('Hello!')['answer']
        assert 'Open a product' in ask('How much is this?', view='browse', product_id=None)['answer']


def test_assistant_fixes_from_review(tmp_path):
    if not CATALOG.is_file():
        pytest.skip('Prepare the local P1 catalog to run archive integration tests')
    with TestClient(create_app(CATALOG, tmp_path / 'chat.sqlite', assistant_enabled=True)) as client:
        filters = {'budget': 25000}
        ask = lambda text, **extra: client.post('/api/chat', json={'text': text, 'filters': filters} | extra)
        listing = ask('What pickups does this one have?', view='listing')
        assert listing.status_code == 200
        selected = ask('Compare my selected guitars', view='product', product_id=IDS[0], ids=IDS[:2]).json()
        assert selected['action'] == {'kind': 'compare', 'ids': IDS[:2]}
        assert selected['answer'] == 'I opened Compare with these 2 guitars.'
        tight = {'budget': 15000}
        found = client.post('/api/search', json=tight).json()
        assert found['within'] == 1
        third = client.post('/api/chat', json={'text': 'Add the third guitar to my cart', 'filters': tight,
                                               'view': 'shortlist', 'revision': found['revision']}).json()
        assert third['action'] is None and 'not on this page' in third['answer']


def test_archive_search_uses_at_most_eight_words():
    from backend.archive_catalog import MAX_SEARCH_WORDS, archive_filter
    clauses, args = archive_filter(' '.join(f'w{i}' for i in range(60)), '')
    assert MAX_SEARCH_WORDS == 8 and len([a for a in args if str(a).startswith('w')]) == 8


SHOPPER = CATALOG.parent / 'demo-shopper-v1.json'


def shopper_client(tmp_path, shopper=SHOPPER):
    if not CATALOG.is_file():
        pytest.skip('Prepare the local P1 catalog to run archive integration tests')
    return TestClient(create_app(CATALOG, tmp_path / 'account.sqlite', demo_shopper=shopper))


def test_demo_shopper_signs_in_per_session_and_shows_training_history(tmp_path):
    with shopper_client(tmp_path) as client, TestClient(client.app) as other:
        assert client.get('/api/account').json() == {'signedIn': False}
        assert client.post('/api/account/sign-in').json() == {'signedIn': True}
        account = client.get('/api/account').json()
        dates = [item['date'] for item in account['history']]
        assert len(dates) == 22 and dates == sorted(dates, reverse=True)
        assert {'title', 'rating', 'date', 'photo'} <= account['history'][0].keys()
        recommended = json.loads(SHOPPER.read_text())['recommended'][:4]
        assert [item['parent_asin'] for item in account['recommended']] == recommended
        assert account['label'] == 'Demo shopper' and 'never shown' in account['note']
        assert other.get('/api/account').json() == {'signedIn': False}
        assert client.post('/api/account/sign-out').json() == {'signedIn': False}
        assert client.get('/api/account').json() == {'signedIn': False}


def test_demo_shopper_absent_without_file_and_bad_recommendation_fails_startup(tmp_path):
    with shopper_client(tmp_path, None) as client:
        assert client.get('/api/account').json() == {'available': False}
        assert client.post('/api/account/sign-in').status_code == 404
    bad = json.loads(SHOPPER.read_text())
    bad['recommended'][0] = 'B000000000'
    bad_file = tmp_path / 'bad.json'
    bad_file.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='outside the guided store'):
        shopper_client(tmp_path, bad_file)


def test_history_photos_are_served_from_local_files_only(tmp_path):
    shopper = json.loads(SHOPPER.read_text())
    owned = shopper['history'][0]['parent_asin']
    media = tmp_path / 'photos'
    media.mkdir()
    (media / f'{owned}.jpg').write_bytes(b'jpeg')
    (media / 'B000000000.jpg').write_bytes(b'jpeg')
    if not CATALOG.is_file():
        pytest.skip('Prepare the local P1 catalog to run archive integration tests')
    with TestClient(create_app(CATALOG, tmp_path / 's.sqlite', photos=media, demo_shopper=SHOPPER)) as client:
        assert client.get(f'/api/photos/{owned}').status_code == 200
        assert client.get('/api/photos/B000000000').status_code == 404
        assert client.get('/api/photos/..%2F..%2Fx').status_code == 404
