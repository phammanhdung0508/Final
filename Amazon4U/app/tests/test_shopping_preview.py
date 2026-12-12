from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.agent.loop import FinalAnswer, ToolBatch
from backend.agent.preview import mount_shopping_preview
from backend.agent.tools import ToolCall
from backend.archive_catalog import Archive
from backend.store_api import create_app


def test_preview_keeps_memory_per_session_and_cannot_dispatch_cart_calls():
    requests = []
    asin = 'B000000001'

    class FakeModel:
        def complete(self, request):
            requests.append(request)
            assert not {'add_to_cart', 'update_cart', 'remove_from_cart'} & {tool.name for tool in request.tools}
            if request.question.startswith('Add') and not request.tool_batches:
                return ToolBatch((ToolCall('no-write', 'add_to_cart', {'id': asin, 'amount': 1}),))
            return FinalAnswer('I can read the catalog but cannot change the cart.')

    api = FastAPI()
    shelf = Archive(lambda _: False, lambda _: None, lambda _: [], lambda *_: [], lambda *_: [], lambda *_: [])
    mount_shopping_preview(api, FakeModel(), shelf, lambda sid, _: sid or 'first-session')
    with TestClient(api, base_url='http://127.0.0.1') as buyer:
        route = '/api/shopping-chat'
        assert buyer.post(route, json={'text': 'Search'}, headers={'Origin': 'https://example.invalid'}).status_code == 403
        assert requests == []
        assert buyer.post(route, json={'text': 'Search'}).status_code == 200
        assert buyer.post(route, json={'text': f'Add {asin} to my cart'}).json() == {
            'text': 'I can read the catalog but cannot change the cart.', 'cards': [], 'sources': [], 'compare': None,
        }
        assert len(requests[-1].history) == 1
        assert 'unknown_tool' in requests[-1].tool_batches[0].results[0].content
    with TestClient(api, base_url='http://127.0.0.1', cookies={'fretline': 'other-session'}) as other:
        assert other.post(route, json={'text': 'What did we discuss?'}).status_code == 200
        assert requests[-1].history == ()


def test_cart_proposal_requires_confirmation_and_undo_respects_newer_edits(tmp_path):
    data = Path(__file__).resolve().parents[1] / 'data'
    catalog, archive = data / 'fretline-p1-v6.sqlite', data / 'catalog-musical-instruments-v2.sqlite'
    if not catalog.is_file() or not archive.is_file():
        pytest.skip('Prepare both catalogs to test browser cart changes')
    asin = 'B0B89ZSYS7'

    class FakeModel:
        def complete(self, request):
            rounds = request.tool_batches
            if not rounds:
                return ToolBatch((ToolCall('page', 'get_page', {}),))
            if len(rounds) == 1:
                return ToolBatch((ToolCall('add', 'add_to_cart', {'id': asin, 'amount': 2}),))
            assert 'requires_confirmation' in rounds[-1].results[0].content
            return FinalAnswer('Confirm the exact change below.')

    app = create_app(catalog, tmp_path / 'state.sqlite', archive=archive, shopping_model=FakeModel())
    base = 'http://127.0.0.1'
    headers = {'Origin': base}
    with TestClient(app, base_url=base) as buyer, TestClient(app, base_url=base) as other:
        def propose():
            response = buyer.post('/api/shopping-chat', json={'text': 'Put two of these in my basket',
                                                              'view': 'listing', 'product': asin})
            assert response.status_code == 200
            return response.json()['cartProposal']

        confirm = '/api/shopping-chat/cart/confirm'
        undo = '/api/shopping-chat/cart/undo'
        first = propose()
        assert (first['before'], first['after']) == (0, 2)
        assert 'Shure SM7B' in first['title']
        assert buyer.get('/api/cart').json()['items'] == []
        assert other.post(confirm, json={'token': first['token']}, headers=headers).status_code == 404
        assert buyer.post(confirm, json={'token': first['token']}).status_code == 403
        assert buyer.post(confirm, json={'token': first['token'], 'amount': 9}, headers=headers).status_code == 422
        receipt = buyer.post(confirm, json={'token': first['token']}, headers=headers).json()
        assert receipt['after'] == 2 and receipt['undoToken']
        assert buyer.post(confirm, json={'token': first['token']}, headers=headers).json() == receipt
        assert buyer.get('/api/cart').json()['items'][0]['quantity'] == 2
        assert other.post(undo, json={'token': receipt['undoToken']}, headers=headers).status_code == 404
        assert buyer.post(undo, json={'token': receipt['undoToken']}, headers=headers).json() == {'quantity': 0}

        second = propose()
        assert buyer.put(f'/api/cart/{asin}', json={'quantity': 1}).status_code == 200
        assert buyer.post(confirm, json={'token': second['token']}, headers=headers).status_code == 409
        third = propose()
        third_receipt = buyer.post(confirm, json={'token': third['token']}, headers=headers).json()
        assert third_receipt['after'] == 3
        assert buyer.put(f'/api/cart/{asin}', json={'quantity': 3}).status_code == 200
        assert buyer.post(undo, json={'token': third_receipt['undoToken']}, headers=headers).status_code == 409
        assert buyer.get('/api/cart').json()['items'][0]['quantity'] == 3
