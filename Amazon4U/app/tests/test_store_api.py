import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import store_api
from backend.cart_commands import (
    CartCommand,
    CartCommandError,
    execute_cart_command,
    initialize_cart_commands,
    undo_cart_command,
)
from backend.store_api import STATE, TTL, create_app, rows_from


CATALOG = Path(__file__).resolve().parents[1] / 'data/fretline-p1-v6.sqlite'
IDS = ['B0C4CJND96', 'B0CBSSQ6RC', 'B08XL4NHL3', 'B09MK4X8YN']


@pytest.fixture
def store(tmp_path):
    if not CATALOG.is_file():
        pytest.skip('Prepare the local P1 catalog to run archive integration tests')
    state = tmp_path / 'session.sqlite'
    with TestClient(create_app(CATALOG, state)) as client:
        yield client, state


def test_browse_covers_full_archive(tmp_path):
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
        assert client.get('/api/archive/B0C4CJND96').json()['guided'] is True


def test_demo_cart_accepts_archive_products_and_keeps_unknown_prices(tmp_path):
    archive = CATALOG.with_name('catalog-musical-instruments-v2.sqlite')
    if not CATALOG.is_file() or not archive.is_file():
        pytest.skip('Prepare both local catalogs to run archive integration tests')
    state = tmp_path / 'mixed-cart.sqlite'
    with TestClient(create_app(CATALOG, state, archive=archive)) as client:
        mic = next(item for item in client.get('/api/archive', params={'q': 'Shure SM7B'}).json()['items']
                   if item['price'] is not None)
        route = f'/api/cart/{mic["id"]}'
        assert client.get('/api/cart').json()['items'] == []
        plus = {'delta': 1, 'action_id': '00000000-0000-0000-0000-000000000001'}
        assert client.patch(route, json=plus).json()['quantity'] == 1
        assert client.patch(route, json=plus).json()['quantity'] == 1
        assert client.put('/api/cart/0000989983', json={'quantity': 1}).status_code == 200
        assert client.put(f'/api/cart/{IDS[0]}', json={'quantity': 1}).status_code == 200
        assert client.put('/api/cart/ZZZZZZZZZZ', json={'quantity': 1}).status_code == 404
        items = {item['parent_asin']: item for item in client.get('/api/cart').json()['items']}
        assert set(items) == {mic['id'], '0000989983', IDS[0]}
        assert items[mic['id']] == {'parent_asin': mic['id'], 'name': mic['title'], 'price': mic['price'],
                                    'photo': mic['photo'], 'quantity': 1}
        assert items['0000989983']['price'] is None
        assert client.put(route, json={'quantity': 10}).status_code == 200
        assert client.put(route, json={'quantity': 11}).status_code == 422
        assert client.patch(route, json=plus | {'action_id': '00000000-0000-0000-0000-000000000002'}).status_code == 409
        assert client.patch(route, json={'delta': -1, 'action_id': '00000000-0000-0000-0000-000000000003'}).json()['quantity'] == 9
        assert client.put(route, json={'quantity': 0}).json()['quantity'] == 0
        assert mic['id'] not in {item['parent_asin'] for item in client.get('/api/cart').json()['items']}


def test_demo_uses_default_browse_order_when_make_exports_an_empty_value(monkeypatch, tmp_path):
    app = tmp_path / 'app'
    order = app / 'data/browse-order-kg-only-v1.sqlite'
    order.parent.mkdir(parents=True)
    order.touch()
    monkeypatch.setattr(store_api, 'APP', app)
    photo_dir = tmp_path / 'shared/photos'
    photo_dir.mkdir(parents=True)
    photo_index = photo_dir / 'archive-photo-queue.sqlite'
    photo_index.touch()
    gallery_index = tmp_path / 'shared/archive-photo-gallery-v1.sqlite'
    gallery_index.touch()
    for name in ('FRETLINE_BROWSE_ORDER', 'FRETLINE_CATALOG', 'FRETLINE_STATE', 'FRETLINE_ARCHIVE',
                 'FRETLINE_ARCHIVE_DETAILS', 'FRETLINE_HOME_PICKS', 'FRETLINE_PHOTOS', 'FRETLINE_PHOTO_DIR',
                 'FRETLINE_PHOTO_GALLERY', 'FRETLINE_VOC_PREFERENCES',
                 'FRETLINE_VOC_CUSTOMER_PROFILES', 'FRETLINE_VOC_CUSTOMER_USER_MAP',
                 'FRETLINE_VOC_MODEL_ROOT', 'FRETLINE_VOC_RATING_CHECKPOINT'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('FRETLINE_BROWSE_ORDER', '')
    monkeypatch.setenv('FRETLINE_PHOTOS', 'direct')
    monkeypatch.setenv('FRETLINE_PHOTO_DIR', str(photo_dir))
    monkeypatch.setenv('FRETLINE_PHOTO_GALLERY', str(gallery_index))
    expected = object()
    captured = {}

    def fake_create_app(*args, **kwargs):
        captured['args'] = args
        captured['kwargs'] = kwargs
        return expected

    monkeypatch.setattr(store_api, 'create_app', fake_create_app)
    assert store_api.demo() is expected
    assert captured['kwargs']['browse_order'] == order
    assert captured['args'][3] == photo_dir
    assert captured['kwargs']['photo_index'] == photo_index
    assert captured['kwargs']['gallery_index'] == gallery_index
    assert captured['kwargs']['voc_preferences_artifact'] == app / 'data/recommendation-preferences-v1.json'
    assert captured['kwargs']['voc_customer_profiles_artifact'] == app / 'data/customer-profiles-v2.json'
    assert captured['kwargs']['voc_customer_profile_user_map_artifact'] == app / 'data/customer-profile-users-v1.json'
    assert captured['kwargs']['voc_model_data_root'] == app.parent
    assert captured['kwargs']['voc_rating_checkpoint'] == app.parent / '.worktrees/rating-lstm-experiment/Amazon4U/rating_lstm/results/runs/kaggle-20261211T031742Z-c77f6c6f/rating_lstm.pt'


def test_startup_rejects_catalog_with_stale_rules(tmp_path):
    catalog, state = tmp_path / 'catalog.sqlite', tmp_path / 'state.sqlite'
    with sqlite3.connect(catalog) as db:
        db.executescript('''CREATE TABLE metadata(name TEXT, value TEXT);
            INSERT INTO metadata VALUES ('rulesVersion', '"old-rules"');
            CREATE TABLE rank_inputs(parent_asin, popularity_count, eligible, setup_total, hand, brand, amp, cable);''')
    with pytest.raises(ValueError, match='Catalog rules version does not match.*Rebuild'):
        create_app(catalog, state)
    assert not state.exists()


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
    assert client.post('/api/compare', json={'ids': [IDS[3], IDS[1]]}).status_code == 404
    assert client.get('/api/products/B00TH94BAK').status_code == 404


def test_compare_takes_any_archived_products_and_lines_up_their_specs(tmp_path):
    if not CATALOG.is_file() or not ARCHIVE.is_file():
        pytest.skip('Prepare the local catalogs to run archive integration tests')
    details = tmp_path / 'details.sqlite'
    with sqlite3.connect(details) as db:
        db.execute('CREATE TABLE listing_specs(asin TEXT PRIMARY KEY, specs TEXT NOT NULL)')
        db.execute('INSERT INTO listing_specs VALUES (?,?)', ('B0B89ZSYS7', '{"Connector type":"XLR Connector","brand":"Shure"}'))
    with TestClient(create_app(CATALOG, tmp_path / 's.sqlite', archive=ARCHIVE, archive_details=details)) as client:
        ordered = ['B0B89ZSYS7', IDS[0], 'B0BCK6L7S5']
        compared = client.post('/api/compare', json={'ids': ordered}).json()
        assert [item['id'] for item in compared['items']] == ordered
        assert [item['guided'] for item in compared['items']] == [False, True, False]
        assert compared['rows'][0] == 'Brand' and compared['rows'].count('Brand') == 1
        assert compared['items'][0]['specs']['Connector type'] == 'XLR Connector'
        assert 'Connector type' not in compared['items'][1]['specs']
        assert compared['summary'][0] == 'Lowest listed price: Donner Guitar Delay Pedal, Yellow Fall… at $39.99.'
        assert compared['summary'][1].startswith('Different categories: ')
        assert client.post('/api/compare', json={'ids': [IDS[0], IDS[0]]}).status_code == 422
        assert client.post('/api/compare', json={'ids': [IDS[0], 'B000000000']}).status_code == 404
        assert client.post('/api/compare', json={'ids': [IDS[0], '../x']}).status_code == 422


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


@pytest.mark.parametrize('edit', ['same_quantity', 'remove_and_reinsert', 'patch_same_line', 'unrelated_line'])
def test_manual_cart_edits_invalidate_undo_only_on_the_edited_line(store, edit):
    client, state = store
    asin, other = IDS[:2]
    route = f'/api/cart/{asin}'
    increment = {'delta': 1, 'action_id': '00000000-0000-0000-0000-000000000001'}
    assert client.put(route, json={'quantity': 0}).status_code == 200
    sid = client.cookies['fretline']
    with closing(sqlite3.connect(state)) as db:
        db.execute('PRAGMA foreign_keys=ON')
        initialize_cart_commands(db)
        available = {asin, other}.__contains__
        receipt = execute_cart_command(db, sid, CartCommand('adjust', asin, 'agent', 'seed', 1),
                                       available=available)
        assert receipt.undo_token
        if edit == 'same_quantity':
            assert client.put(route, json={'quantity': 1}).json() == {'quantity': 1}
        elif edit == 'remove_and_reinsert':
            assert client.put(route, json={'quantity': 0}).json() == {'quantity': 0}
            assert client.patch(route, json=increment).json()['quantity'] == 1
        elif edit == 'patch_same_line':
            assert client.patch(route, json=increment).json()['quantity'] == 2
        else:
            assert client.put(f'/api/cart/{other}', json={'quantity': 1}).status_code == 200

        if edit == 'unrelated_line':
            assert undo_cart_command(db, sid, receipt.undo_token, available=available).after == 0
            expected = {other: 1}
        else:
            with pytest.raises(CartCommandError, match='^undo_stale$'):
                undo_cart_command(db, sid, receipt.undo_token, available=available)
            expected = {asin: 2 if edit == 'patch_same_line' else 1}
    assert {item['parent_asin']: item['quantity'] for item in client.get('/api/cart').json()['items']} == expected


def test_cart_patch_replay_returns_current_quantity_without_invalidating_undo(store):
    client, state = store
    asin = IDS[0]
    route = f'/api/cart/{asin}'
    action = {'delta': 1, 'action_id': '00000000-0000-0000-0000-000000000001'}
    assert client.patch(route, json=action).json()['quantity'] == 1
    sid = client.cookies['fretline']
    with closing(sqlite3.connect(state)) as db:
        db.execute('PRAGMA foreign_keys=ON')
        available = {asin}.__contains__
        receipt = execute_cart_command(db, sid, CartCommand('adjust', asin, 'agent', 'seed', 1),
                                       available=available)
        assert client.patch(route, json=action).json()['quantity'] == 2
        assert undo_cart_command(db, sid, receipt.undo_token, available=available).after == 1


def test_cart_patch_preserves_legacy_retries_and_over_cap_decrement_after_startup(tmp_path):
    if not CATALOG.is_file():
        pytest.skip('Prepare the local P1 catalog to run cart integration tests')
    state = tmp_path / 'legacy-cart.sqlite'
    sid, asin = 'legacy-shopper-session-0123456789', IDS[0]
    route = f'/api/cart/{asin}'
    legacy = {'delta': 1, 'action_id': '00000000-0000-0000-0000-000000000001'}
    newer = {'delta': -1, 'action_id': '00000000-0000-0000-0000-000000000002'}
    last_used = int(time.time()) - 60
    with closing(sqlite3.connect(state)) as db:
        db.executescript(STATE)
        with db:
            db.execute('INSERT INTO sessions(id,created,last_used) VALUES (?,?,?)', (sid, last_used, last_used))
            db.execute('INSERT INTO cart_items VALUES (?,?,13)', (sid, asin))
            db.execute('INSERT INTO cart_actions VALUES (?,?,?,1)', (sid, legacy['action_id'], asin))
        with TestClient(create_app(CATALOG, state), cookies={'fretline': sid}) as client:
            capped = client.patch(route, json=newer | {'delta': 1})
            assert capped.status_code == 409
            assert capped.json() == {'detail': 'The demo cart allows up to 10 of each item'}
            assert capped.headers.get_list('set-cookie') == []
            assert db.execute('SELECT last_used FROM sessions WHERE id=?', (sid,)).fetchone() == (last_used,)
            assert client.patch(route, json=legacy).json()['quantity'] == 13
            conflict = client.patch(route, json=legacy | {'delta': -1})
            assert conflict.status_code == 409
            assert conflict.json() == {'detail': 'Cart action ID already used'}
            assert client.patch(route, json=newer).json()['quantity'] == 12
            assert client.patch(route, json=legacy).json()['quantity'] == 12
            assert client.patch(route, json=newer).json()['quantity'] == 12
        with TestClient(create_app(CATALOG, state), cookies={'fretline': sid}) as client:
            assert client.patch(route, json=legacy).json()['quantity'] == 12
            assert client.patch(route, json=newer).json()['quantity'] == 12
        assert db.execute('SELECT action_id FROM cart_actions').fetchall() == [(legacy['action_id'],)]


def test_cart_put_can_remove_stale_line_but_missing_listing_does_not_create_session(store):
    client, state = store
    asin = 'ZZZZZZZZZZ'
    route = f'/api/cart/{asin}'
    with closing(sqlite3.connect(state)) as db:
        unknown = client.put(route, json={'quantity': 0})
        assert unknown.status_code == 404
        assert unknown.json() == {'detail': 'Listing not in the catalog'}
        assert unknown.headers.get_list('set-cookie') == []
        assert db.execute('SELECT count(*) FROM sessions').fetchone() == (0,)
        assert client.put(f'/api/cart/{IDS[0]}', json={'quantity': 1}).status_code == 200
        sid = client.cookies['fretline']
        with db:
            db.execute('INSERT INTO cart_items VALUES (?,?,1)', (sid, asin))
        assert client.patch(route, json={
            'delta': -1, 'action_id': '00000000-0000-0000-0000-000000000001',
        }).status_code == 404
        assert client.put(route, json={'quantity': 1}).status_code == 404
        assert client.put(route, json={'quantity': 0}).json() == {'quantity': 0}
        assert client.put(route, json={'quantity': 0}).status_code == 404
    assert [item['parent_asin'] for item in client.get('/api/cart').json()['items']] == [IDS[0]]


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


def test_archive_search_uses_at_most_eight_words():
    from backend.archive_catalog import MAX_SEARCH_WORDS, archive_filter
    clauses, args = archive_filter(' '.join(f'w{i}' for i in range(60)), '')
    assert MAX_SEARCH_WORDS == 8 and len([a for a in args if str(a).startswith('w')]) == 8


PICKS = CATALOG.parent / 'home-picks-v1.json'
ARCHIVE = CATALOG.parent / 'catalog-musical-instruments-v2.sqlite'


def picks_client(tmp_path, picks=PICKS, **extra):
    if not CATALOG.is_file() or not ARCHIVE.is_file() or not PICKS.is_file():
        pytest.skip('Prepare the local catalogs and home picks to run account tests')
    return TestClient(create_app(CATALOG, tmp_path / 'account.sqlite', archive=ARCHIVE, home_picks=picks, **extra))


def test_demo_shopper_signs_in_per_session_and_sees_store_wide_picks(tmp_path):
    picks = json.loads(PICKS.read_text()) if PICKS.is_file() else None
    with picks_client(tmp_path) as client, TestClient(client.app) as other:
        assert [item['id'] for item in client.get('/api/home-picks').json()['popular']] == picks['popular']['items']
        assert client.get('/api/account').json() == {'signedIn': False}
        assert client.post('/api/account/sign-in').json() == {'signedIn': True}
        account = client.get('/api/account').json()
        dates = [item['date'] for item in account['history']]
        assert len(dates) == len(picks['shopper']['history']) and dates == sorted(dates, reverse=True)
        assert {'title', 'rating', 'date', 'photo'} <= account['history'][0].keys()
        assert [item['id'] for item in account['recommended']] == picks['shopper']['recommended']
        owned = {item['parent_asin'] for item in picks['shopper']['history']}
        assert len(account['recommended']) == 8 and not owned & {item['id'] for item in account['recommended']}
        assert {item['category'] for item in account['recommended']} - {'Guitars'}
        assert account['label'] == 'Demo shopper' and 'note' not in account
        assert other.get('/api/account').json() == {'signedIn': False}
        assert client.post('/api/account/sign-out').json() == {'signedIn': False}
        assert client.get('/api/account').json() == {'signedIn': False}


def test_home_picks_absent_without_file_and_unknown_listing_fails_startup(tmp_path):
    with picks_client(tmp_path, None) as client:
        assert client.get('/api/account').json() == {'available': False}
        assert client.post('/api/account/sign-in').status_code == 404
        assert client.get('/api/home-picks').json() == {'popular': []}
    for section, key in (('shopper', 'recommended'), ('popular', 'items')):
        bad = json.loads(PICKS.read_text())
        bad[section][key][0] = 'B000000000'
        bad_file = tmp_path / 'bad.json'
        bad_file.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match='not in the archive'):
            picks_client(tmp_path, bad_file)


def test_history_photos_are_served_from_local_files_only(tmp_path):
    if not PICKS.is_file():
        pytest.skip('Prepare the home picks to run account tests')
    owned = json.loads(PICKS.read_text())['shopper']['history'][0]['parent_asin']
    media = tmp_path / 'photos'
    media.mkdir()
    (media / f'{owned}.jpg').write_bytes(b'jpeg')
    (media / 'B000000000.jpg').write_bytes(b'jpeg')
    with picks_client(tmp_path, photos=media) as client:
        assert client.get(f'/api/photos/{owned}').status_code == 200
        assert client.get('/api/photos/B000000000').status_code == 404
        assert client.get('/api/photos/..%2F..%2Fx').status_code == 404
