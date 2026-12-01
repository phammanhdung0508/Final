import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import frontier_assistant
from backend.frontier_assistant import ChatGPTPlanProvider
from backend.shop_assistant import Decision
from backend.store_api import create_app


class FakeResponse(io.BytesIO):
    status = 200


def event(kind, **fields):
    return b'data: ' + json.dumps({'type':kind, **fields}).encode() + b'\n\n'


def install_fake(monkeypatch, body, status=200):
    calls = []
    response = FakeResponse(body)
    response.status = status

    class FakeConnection:
        def __init__(self, host, timeout):
            self.host = host

        def request(self, method, path, body, headers):
            calls.append((self.host, method, path, json.loads(body), headers))

        def getresponse(self):
            return response

        def close(self):
            pass

    monkeypatch.setattr(frontier_assistant, 'HTTPSConnection', FakeConnection)
    return calls


def test_plan_request_sends_only_current_message_and_uses_local_ordinal(monkeypatch):
    calls = install_fake(monkeypatch,
        event('response.output_text.delta', delta='{"intent":"evidence",')
        + event('response.output_text.delta', delta='"topic":"pickups"}') + event('response.completed'))
    provider = ChatGPTPlanProvider('approved-test-model', lambda: 'fake-oauth-token')
    text = 'What electronics are in the second one?'
    decision = provider.decide(text)
    assert decision == Decision('evidence', 'pickups', (1,)) and decision.interpretation == 'chatgpt'
    host, method, path, body, headers = calls[0]
    assert (host, method, path) == ('api.openai.com', 'POST', '/v1/responses')
    assert set(body) == {'model','instructions','input','stream','store'}
    assert body['input'] == [{'role':'user','content':text}]
    assert body['model'] == 'approved-test-model' and body['stream'] is True and body['store'] is False
    assert headers['Authorization'] == 'Bearer fake-oauth-token'
    assert provider.decide('Compare the first two guitars') == Decision('compare', positions=(0,1))
    assert provider.decide('Is it currently in stock?') == Decision('unknown')
    assert len(calls) == 1


@pytest.mark.parametrize(('status','body'), [
    (302, event('response.completed')),
    (429, b''),
    (200, event('response.output_text.delta', delta='{"intent":"evidence","topic":"price"}')),
    (200, event('response.output_text.delta', delta='{"intent":"evidence","topic":"price"}') + event('response.failed')),
    (200, event('response.output_text.delta', delta='{"intent":"cart"}') + event('response.completed')),
    (200, event(['unexpected'])),
    (200, event('response.output_text.delta', delta='x' * 1025) + event('response.completed')),
    (200, event('response.output_text.delta', delta='{"intent":"evidence","topic":"price","positions":[0]}') + event('response.completed')),
])
def test_invalid_or_incomplete_inference_does_not_create_an_action(monkeypatch, status, body):
    calls = install_fake(monkeypatch, body, status)
    decision = ChatGPTPlanProvider('approved-test-model', lambda: 'fake-token').decide('Can you narrow this down?')
    assert decision == Decision('unknown') and decision.interpretation == 'chatgpt_unavailable'
    assert len(calls) == 1


def test_store_answers_from_its_catalog_not_from_the_plan_provider(monkeypatch, tmp_path):
    catalog = Path(__file__).resolve().parents[1] / 'data/fretline-p1-v6.sqlite'
    if not catalog.is_file():
        pytest.skip('Prepare the local guitar catalog to run the assistant integration test')
    calls = install_fake(monkeypatch,
        event('response.output_text.delta', delta='{"intent":"evidence","topic":"price"}') + event('response.completed'))
    provider = ChatGPTPlanProvider('approved-test-model', lambda: 'fake-token')
    app = create_app(catalog, tmp_path / 'state.sqlite', assistant_enabled=True, assistant_provider=provider)
    with TestClient(app) as client:
        text = 'What would I pay for this one?'
        response = client.post('/api/chat', json={'text':text, 'filters':{}, 'view':'product', 'product_id':'B0C4CJND96'})
        assert response.status_code == 200
        turn = response.json()
        assert turn['action'] is None and turn['interpretation'] == 'chatgpt'
        assert turn['evidence'][0]['parent_asin'] == 'B0C4CJND96'
        assert '99.99' in turn['answer'] and '210.97' in turn['answer']
        assert calls[0][3]['input'] == [{'role':'user','content':text}]
        assert client.get('/api/cart').json()['items'] == []
        assert len(calls) == 1


def test_missing_session_does_not_contact_openai(monkeypatch):
    calls = install_fake(monkeypatch, b'')
    assert ChatGPTPlanProvider('approved-test-model', lambda: None).decide('Can you narrow this down?') == Decision('unknown')
    assert calls == []
