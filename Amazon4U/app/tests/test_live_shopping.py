import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.agent.live import mount_live_shopping
from backend.agent.loop import FinalAnswer, ModelRequest, ToolBatch
from backend.agent.model import ModelError
from backend.agent.tools import ToolCall
from backend.operator_oauth import DEMO_ORIGIN, OPERATOR_COOKIE
from backend.store_api import create_app


class Archive:
    def search_for_agent(self, q, category, minimum, maximum):
        assert maximum == 50000
        return [{'id': 'Z000000001', 'title': 'Example Guitar', 'category': 'Guitars',
                 'price': 42000, 'review_count': 0, 'description': 'Must not be sent'}]

    def detail(self, product_id):
        return {'id': product_id, 'title': 'Example Guitar', 'category': 'Guitars', 'price': 42000,
                'description': [], 'features': [], 'specs': {}, 'histogram': {}}

    def reviews_for_agent(self, product_id, keyword):
        return []

    def listings(self, ids):
        return [{'id': product_id, 'title': 'Example Guitar', 'category': 'Guitars',
                 'price': 42000, 'photo': None} for product_id in ids]

    def page_ids(self, q, category, page):
        return ['Z000000001']


class Provider:
    def __init__(self):
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        assert type(request) is ModelRequest
        assert {tool.name for tool in request.tools} == {
            'search_products', 'get_product_details', 'get_reviews', 'show_products', 'get_page', 'open_compare'
        }
        if not request.tool_batches:
            return ToolBatch((ToolCall('search', 'search_products', {'q': 'guitar', 'maximum': 50000}),))
        result = request.tool_batches[0].results[0].content
        assert 'Must not be sent' not in result
        assert 'Example Guitar' in json.dumps(json.loads(result))
        return FinalAnswer('The archived Example Guitar is listed at $420.')


def test_live_shopping_requires_sign_in_and_only_searches_listings():
    app = FastAPI()
    provider = Provider()
    proof = 'p' * 43
    mount_live_shopping(app, provider, Archive(), proof)
    client = TestClient(app, base_url=DEMO_ORIGIN)
    path = '/api/live-shopping-chat'
    headers = {'origin': DEMO_ORIGIN}
    assert client.post(path, headers=headers, json={'text': 'Guitar under $500'}).status_code == 403
    client.cookies.set(OPERATOR_COOKIE, proof, path='/api/chatgpt-check')
    assert client.post(path, headers=headers, json={'text': 'Guitar under $500'}).status_code == 403
    client.cookies.set(OPERATOR_COOKIE, proof, path=path)
    response = client.post(path, headers=headers, json={'text': 'Guitar under $500'})
    assert response.status_code == 200, response.text
    assert '$420' in response.json()['text']
    assert len(provider.requests) == 2


def test_live_shopping_carries_recent_provider_context_per_turn():
    class ConversationalProvider:
        def __init__(self):
            self.requests = []

        def complete(self, request):
            self.requests.append(request)
            if len(self.requests) == 1:
                context = json.loads(request.question)
                assert context['recent_conversation'] == []
                return ToolBatch((ToolCall('search', 'search_products', {'q': 'guitar', 'maximum': 50000}),))
            if len(self.requests) == 2:
                return FinalAnswer('The archive lists an Example Guitar.')
            if len(self.requests) == 3:
                context = json.loads(request.question)
                assert context['shopper_message'] == 'What should I know about that one?'
                assert context['recent_conversation'] == [{
                    'question': 'Find an acoustic guitar',
                    'answer': 'The archive lists an Example Guitar.',
                }]
                assert 'Example Guitar' in json.dumps(context['retained_catalog_evidence'])
                return FinalAnswer('The retained listing evidence identifies the Example Guitar.')
            raise AssertionError('unexpected provider call')

    app = FastAPI()
    provider = ConversationalProvider()
    mount_live_shopping(app, provider, Archive(), PROOF)
    with operator_browser(app) as client:
        first = {'text': 'Find an acoustic guitar'}
        response = client.post(CHAT, headers=ORIGIN, json=first)
        assert response.status_code == 200, response.text
        second = {'text': 'What should I know about that one?'}
        response = client.post(CHAT, headers=ORIGIN, json=second)
        assert response.status_code == 200, response.text
        assert 'retained listing evidence' in response.json()['text']
    assert len(provider.requests) == 3


def test_live_shopping_explains_provider_http_failure_without_echoing_the_question():

    class RejectedProvider:
        def complete(self, request):
            raise ModelError('http_error', status=400)

    app = FastAPI()
    proof = 'p' * 43
    mount_live_shopping(app, RejectedProvider(), Archive(), proof)
    with TestClient(app, base_url=DEMO_ORIGIN) as client:
        client.cookies.set(OPERATOR_COOKIE, proof, path='/api/live-shopping-chat')
        response = client.post('/api/live-shopping-chat', headers={'origin': DEMO_ORIGIN},
                               json={'text': 'Private text'})
    assert response.status_code == 502
    assert response.json()['detail'] == 'ChatGPT returned HTTP 400. Fretline could not complete the question.'


FIRST = 'Z000000003'
SECOND = 'Z000000002'
THIRD = 'Z000000001'
CHAT = '/api/live-shopping-chat'
CONFIRM = f'{CHAT}/cart/confirm'
UNDO = f'{CHAT}/cart/undo'
ORIGIN = {'origin': DEMO_ORIGIN}
PROOF = 'p' * 43


@pytest.fixture
def live_store(tmp_path):
    catalog, archive, picks = (tmp_path / name for name in ('catalog.sqlite', 'archive.sqlite', 'picks.json'))
    from backend import store_rules
    with closing(sqlite3.connect(catalog)) as db, db:
        db.executescript('''
            CREATE TABLE metadata(name TEXT, value TEXT);
            CREATE TABLE rank_inputs(parent_asin, popularity_count, eligible, setup_total, hand, brand, amp, cable);
        ''')
        rules = hashlib.sha256(Path(store_rules.__file__).read_bytes()).hexdigest()
        db.execute('INSERT INTO metadata VALUES (?, ?)', ('rulesVersion', json.dumps(rules)))
    with closing(sqlite3.connect(archive)) as db, db:
        db.executescript('''
            CREATE TABLE products(parent_asin TEXT PRIMARY KEY, title TEXT, archived_price_cents INTEGER,
                                  categories_json TEXT, description_json TEXT, features_json TEXT, specs_json TEXT);
            CREATE TABLE reviews(parent_asin TEXT, stars INT);
        ''')
        db.executemany('INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)', [
            (FIRST, 'Private page guitar', 43000, '["Musical Instruments", "Guitars"]', '["Private page detail"]', '[]', '{}'),
            (SECOND, 'Saved studio guitar', 48000, '["Musical Instruments", "Guitars"]', '[]', '[]', '{}'),
            (THIRD, 'Example Guitar', 42000, '["Musical Instruments", "Guitars"]', '[]', '[]', '{}'),
        ])
    picks.write_text(json.dumps({
        'popular': {'items': [THIRD]},
        'shopper': {'label': 'Private Demo Shopper', 'recommended': [SECOND, FIRST],
                    'history': [{'parent_asin': THIRD, 'title': 'Private Purchase', 'date': '2023-09-04'}],
                    'model': {'run': 1}, 'scoredProducts': 3},
    }))

    def make_store(*, with_picks=True):
        provider = Provider()
        app = create_app(catalog, tmp_path / 'state.sqlite', archive=archive,
                         home_picks=picks if with_picks else None, live_model=provider, operator_proof=PROOF)
        return app, provider

    return make_store


def operator_browser(app):
    client = TestClient(app, base_url=DEMO_ORIGIN)
    client.cookies.set(OPERATOR_COOKIE, PROOF, path=CHAT)
    return client


def ask_local(client, text, **address):
    result = client.post(CHAT, headers=ORIGIN, json={'text': text, **address})
    assert result.status_code == 200, result.text
    assert result.headers['cache-control'] == 'no-store'
    return result.json()


def test_live_page_shopper_and_saved_picks_are_local_and_session_bound(live_store):
    app, provider = live_store()
    with operator_browser(app) as buyer, operator_browser(app) as guest:
        assert 'Private page guitar' in ask_local(buyer, 'What product am I looking at?', view='listing', product=FIRST)['text']
        assert 'Private page guitar' in ask_local(buyer, 'What product am I looking at?', view='product', product=FIRST)['text']
        assert 'cannot identify' in ask_local(buyer, 'What product am I looking at?', view='listing', product='Z999999999')['text']
        assert 'signed out' in ask_local(buyer, 'Who am I?')['text']
        assert 'signed out' in ask_local(buyer, 'Recommend something for me')['text']
        assert buyer.post('/api/account/sign-in').status_code == 200
        assert 'Private Demo Shopper' in ask_local(buyer, 'Who am I?')['text']
        assert 'Private Demo Shopper' in ask_local(buyer, 'Who am I logged in as?')['text']
        picks = ask_local(buyer, 'Recommend something for me')
        assert ask_local(buyer, 'Show my recommendations') == picks
        assert [card['id'] for card in picks['cards']] == [SECOND, FIRST]
        assert picks['text'] == 'Here are your recommendations.'
        assert 'Private Purchase' not in json.dumps(picks)
        assert 'signed out' in ask_local(guest, 'Who am I?')['text']
        assert not ask_local(guest, 'Recommend something for me')['cards']
        assert buyer.post('/api/account/sign-out').status_code == 200
        assert 'signed out' in ask_local(buyer, 'Who am I?')['text']
    assert provider.requests == []


def test_live_shopper_availability_does_not_require_a_provider_call(live_store):
    app, provider = live_store(with_picks=False)
    with operator_browser(app) as client:
        assert 'No Fretline demo shopper' in ask_local(client, 'Who am I?')['text']
        assert 'No Fretline demo shopper' in ask_local(client, 'Recommend something for me')['text']
    assert provider.requests == []


def test_live_compare_uses_the_current_browse_order_or_exact_selection(live_store):
    app, provider = live_store()
    with operator_browser(app) as client:
        reply = ask_local(client, 'Compare the first two', view='browse', q='guitar', category='Guitars', ids=[THIRD, FIRST])
        assert reply['compare'] == [FIRST, SECOND]
        assert ask_local(client, 'Compare the first two', view='browse', q='studio')['compare'] is None
        assert ask_local(client, 'Compare the first two', view='other', ids=[SECOND, FIRST])['compare'] is None
        selected = ask_local(client, 'Compare my selection', view='browse', ids=[THIRD, FIRST])['compare']
        assert selected == [THIRD, FIRST]
        result = client.post('/api/compare', json={'ids': selected})
        assert [item['id'] for item in result.json()['items']] == [THIRD, FIRST]
        assert ask_local(client, 'Compare my selection', ids=[FIRST, FIRST])['compare'] is None
        assert ask_local(client, 'Compare my selection', ids=[FIRST, 'Z999999999'])['compare'] is None
    assert provider.requests == []


@pytest.mark.parametrize('signed_in', [False, True])
def test_live_cart_changes_require_exact_session_bound_confirmation_and_offer_undo(live_store, signed_in):
    app, provider = live_store()
    with operator_browser(app) as buyer, operator_browser(app) as other:
        if signed_in:
            assert buyer.post('/api/account/sign-in').status_code == 200
        assert not buyer.get('/api/cart').json()['items']
        listing = {'view': 'listing', 'product': FIRST}
        assert 'cartProposal' not in ask_local(buyer, 'Put two of these in my basket', view='browse', ids=[FIRST, SECOND])
        assert 'cartProposal' not in ask_local(buyer, f'Add {SECOND} to my cart', **listing)
        assert 'cartProposal' not in ask_local(buyer, 'Put two of these in my basket?', **listing)
        assert 'cartProposal' not in ask_local(buyer, 'Put two of these in my basket and three more', **listing)
        proposal = ask_local(buyer, 'Put two of these in my basket', **listing)['cartProposal']
        assert (proposal['title'], proposal['before'], proposal['after']) == ('Private page guitar', 0, 2)
        token = {'token': proposal['token']}
        assert not buyer.get('/api/cart').json()['items']
        assert other.post(CONFIRM, headers=ORIGIN, json=token).status_code == 404
        assert buyer.post(CONFIRM, headers={'origin': 'https://elsewhere.invalid'}, json=token).status_code == 403
        assert buyer.post(CONFIRM, headers=ORIGIN, json=token | {'quantity': 3}).status_code == 422
        receipt = buyer.post(CONFIRM, headers=ORIGIN, json=token)
        assert receipt.status_code == 200
        assert buyer.post(CONFIRM, headers=ORIGIN, json=token).json() == receipt.json()
        [(item_id, amount)] = [(item['parent_asin'], item['quantity']) for item in buyer.get('/api/cart').json()['items']]
        assert (item_id, amount) == (FIRST, 2)
        undo = {'token': receipt.json()['undoToken']}
        assert other.post(UNDO, headers=ORIGIN, json=undo).status_code == 404
        assert buyer.post(UNDO, headers=ORIGIN, json=undo).json() == {'quantity': 0}
        assert not buyer.get('/api/cart').json()['items']

        old = ask_local(buyer, 'Put two of these in my basket', **listing)['cartProposal']
        current = ask_local(buyer, 'Put one in my basket', **listing)['cartProposal']
        assert buyer.post(CONFIRM, headers=ORIGIN, json={'token': old['token']}).status_code == 404
        assert buyer.put(f'/api/cart/{FIRST}', json={'quantity': 3}).status_code == 200
        assert buyer.post(CONFIRM, headers=ORIGIN, json={'token': current['token']}).status_code == 409
        assert buyer.get('/api/cart').json()['items'][0]['quantity'] == 3
        assert buyer.put(f'/api/cart/{FIRST}', json={'quantity': 9}).status_code == 200
        assert 'cartIssue' in ask_local(buyer, 'Put two of these in my basket', **listing)
        assert buyer.get('/api/cart').json()['items'][0]['quantity'] == 9
    assert provider.requests == []


@pytest.mark.parametrize('command', ['Add this product to cart', 'Add a product to cart',
                                     'Add product to my cart', 'Add this item to cart'])
def test_live_add_current_product_to_cart_stages_exact_listing(live_store, command):
    app, provider = live_store()
    with operator_browser(app) as client:
        reply = ask_local(client, command, view='product', product=FIRST)
        assert reply['cartProposal']['title'] == 'Private page guitar'
        assert (reply['cartProposal']['before'], reply['cartProposal']['after']) == (0, 1)
        assert not client.get('/api/cart').json()['items']
        receipt = client.post(CONFIRM, headers=ORIGIN, json={'token': reply['cartProposal']['token']})
        assert receipt.status_code == 200
        assert client.get('/api/cart').json()['items'][0]['quantity'] == 1
        assert provider.requests == []


def test_live_general_search_sends_page_context_but_not_account_or_cart_data(live_store):
    app, provider = live_store()
    with operator_browser(app) as client:
        assert client.post('/api/account/sign-in').status_code == 200
        ask_local(client, 'Recommend something for me')
        ask_local(client, 'Who am I?')
        assert client.put(f'/api/cart/{FIRST}', json={'quantity': 3}).status_code == 200
        question = {'text': 'Guitar under $500', 'view': 'listing', 'product': FIRST,
                    'ids': [SECOND, FIRST], 'q': 'Private browse query'}
        response = client.post(CHAT, headers=ORIGIN, json=question)
        assert response.status_code == 200, response.text
        assert "$420" in response.json()['text']
        assert not response.json()['compare'] and not response.json()['cards']
        assert 'cartProposal' not in response.json()
        request = provider.requests[0]
        assert type(request) is ModelRequest
        context = json.loads(request.question)
        assert context['shopper_message'] == question['text']
        assert context['recent_conversation'] == []
        assert context['current_page']['product_id'] == FIRST
        serialized = json.dumps(context)
        assert 'Private Demo Shopper' not in serialized
        assert 'Saved studio guitar' not in serialized
        assert 'Private Purchase' not in serialized
        assert 'quantity' not in serialized
        assert not request.tool_batches
        for private in (SECOND, 'Private Demo Shopper', 'Private browse query', client.cookies['fretline']):
            assert private not in repr(request)
        assert 'Private page detail' not in repr(provider.requests)
        assert 'Private Purchase' not in repr(provider.requests)


def test_live_listing_provider_cannot_initiate_a_cart_tool():
    class CartCallingProvider:
        def complete(self, request):
            return ToolBatch((ToolCall('add', 'add_to_cart', {'id': FIRST, 'amount': 2}),))

    app = FastAPI()
    mount_live_shopping(app, CartCallingProvider(), Archive(), PROOF)
    with operator_browser(app) as client:
        result = client.post(CHAT, headers=ORIGIN, json={'text': 'Guitar under $500'})
    assert result.status_code == 502
    assert 'cartProposal' not in result.json()


def test_opted_in_live_turn_exports_only_submitted_message_and_final_reply():
    from backend.agent.observability import LangfuseTraceSink

    class Observation:
        def __init__(self, kwargs):
            self.kwargs = kwargs
            self.id = str(len(client.observations) + 1)
            self.updates = []
            self.ended = False

        def update(self, **kwargs):
            self.updates.append(kwargs)

        def end(self):
            self.ended = True

    class Client:
        def __init__(self):
            self.observations = []

        def start_observation(self, **kwargs):
            observation = Observation(kwargs)
            self.observations.append(observation)
            return observation

        def shutdown(self):
            pass

    class ReplyProvider:
        def __init__(self):
            self.requests = []

        def complete(self, request):
            self.requests.append(request)
            return FinalAnswer('The final assistant reply.')

    client = Client()
    sink = LangfuseTraceSink(client, content_enabled=True)
    provider = ReplyProvider()
    app = FastAPI()
    mount_live_shopping(app, provider, Archive(), PROOF, trace_sink=sink)
    with operator_browser(app) as browser:
        response = browser.post(CHAT, headers=ORIGIN, json={'text': 'Find my exact guitar'})
    assert response.status_code == 200
    assert response.json()['text'] == 'The final assistant reply.'
    assert len(provider.requests) == 1
    assert 'Find my exact guitar' in provider.requests[0].question
    root = next(item for item in client.observations if item.kwargs['name'] == 'fretline.assistant_turn')
    assert root.updates[0]['input'] == 'Find my exact guitar'
    assert root.updates[0]['output'] == 'The final assistant reply.'
    children = [item for item in client.observations if item is not root]
    assert children
    assert all('input' not in child.kwargs and 'output' not in child.kwargs for child in children)
    assert all(item.ended for item in client.observations)


def test_live_capture_is_input_only_for_model_error_and_excludes_invalid_answer():
    from backend.agent.observability import LangfuseTraceSink

    class Observation:
        def __init__(self, client, kwargs):
            self.client = client
            self.kwargs = kwargs
            self.id = str(len(client.observations) + 1)
            self.updates = []

        def update(self, **kwargs):
            self.updates.append(kwargs)

        def end(self):
            pass

    class Client:
        def __init__(self):
            self.observations = []

        def start_observation(self, **kwargs):
            item = Observation(self, kwargs)
            self.observations.append(item)
            return item

        def shutdown(self):
            pass

    class BrokenProvider:
        def complete(self, request):
            raise ModelError('transport_error')

    client = Client()
    app = FastAPI()
    mount_live_shopping(app, BrokenProvider(), Archive(), PROOF,
                        trace_sink=LangfuseTraceSink(client, content_enabled=True))
    with operator_browser(app) as browser:
        response = browser.post(CHAT, headers=ORIGIN, json={'text': 'Private shopper message'})
    assert response.status_code == 502
    assert response.json()['detail'] == 'Could not reach ChatGPT.'
    root = next(item for item in client.observations if item.kwargs['name'] == 'fretline.assistant_turn')
    update = root.updates[0]
    assert update['input'] == 'Private shopper message'
    assert 'output' not in update

    class InvalidProvider:
        def complete(self, request):
            return FinalAnswer('')

    other = Client()
    app = FastAPI()
    mount_live_shopping(app, InvalidProvider(), Archive(), PROOF,
                        trace_sink=LangfuseTraceSink(other, content_enabled=True))
    with operator_browser(app) as browser:
        response = browser.post(CHAT, headers=ORIGIN, json={'text': 'Do not capture this failure'})
    assert response.status_code == 502
    assert response.json()['detail'] == 'ChatGPT could not complete the shopping conversation.'
    root = next(item for item in other.observations if item.kwargs['name'] == 'fretline.assistant_turn')
    assert all('input' not in update and 'output' not in update for update in root.updates)


def test_langfuse_exporter_errors_do_not_change_live_http_response():
    class BrokenExporter:
        def start_observation(self, **kwargs):
            raise RuntimeError('exporter unavailable')

    class ReplyProvider:
        def complete(self, request):
            return FinalAnswer('The shopper receives this reply.')

    from backend.agent.observability import LangfuseTraceSink
    app = FastAPI()
    mount_live_shopping(app, ReplyProvider(), Archive(), PROOF,
                        trace_sink=LangfuseTraceSink(BrokenExporter(), content_enabled=True))
    with operator_browser(app) as browser:
        response = browser.post(CHAT, headers=ORIGIN, json={'text': 'Keep HTTP stable'})
    assert response.status_code == 200
    assert response.json()['text'] == 'The shopper receives this reply.'
