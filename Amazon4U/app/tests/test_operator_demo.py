import hashlib
import io
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest
from fastapi.testclient import TestClient

from backend import operator_demo, operator_oauth as oauth
from backend.store_api import create_app


@pytest.fixture
def identity(tmp_path):
    private = tmp_path / 'test-key.pem'
    subprocess.run(['openssl', 'genpkey', '-algorithm', 'RSA', '-pkeyopt', 'rsa_keygen_bits:2048', '-out', str(private)],
                   check=True, capture_output=True)
    modulus = subprocess.check_output(['openssl', 'rsa', '-in', str(private), '-noout', '-modulus']).decode().strip()
    jwks = {'keys':[{'alg':'RS256','kty':'RSA','use':'sig','kid':'test', 'e':'AQAB',
                     'n':oauth._b64(bytes.fromhex(modulus.split('=')[1]))}]}

    def token(**claims):
        head = oauth._b64(b'{"alg":"RS256","kid":"test"}')
        body = oauth._b64(json.dumps(dict(iss=oauth.ISSUER, aud='oaiapp_test', sub='owner', nonce='nonce',
                                          exp=4_000_000_000) | claims).encode())
        signed = f'{head}.{body}'
        signature = subprocess.run(['openssl','dgst','-sha256','-sign',str(private)], input=signed.encode(),
                                   check=True, capture_output=True).stdout
        return signed + '.' + oauth._b64(signature)

    return jwks, token


def test_identity_checks_signature_issuer_audience_nonce_and_expiry(identity):
    jwks, token = identity
    valid = token()
    assert oauth.validate_id_token(valid, 'oaiapp_test', 'nonce', jwks, now=1) == 'owner'
    for other in (token(iss='https://elsewhere.example'), token(aud='different'), token(nonce='different'), token(exp=1)):
        with pytest.raises(ValueError, match='claims'):
            oauth.validate_id_token(other, 'oaiapp_test', 'nonce', jwks, now=1)
    head, body, signature = valid.split('.')
    changed = oauth._b64(oauth._decode(body).replace(b'owner', b'other'))
    with pytest.raises(ValueError, match='signature'):
        oauth.validate_id_token(f'{head}.{changed}.{signature}', 'oaiapp_test', 'nonce', jwks, now=1)


@pytest.mark.parametrize('keys', [{'keys':['not-a-key']}, {'keys':None}, {'keys':{'kid':'test'}}, {}])
def test_malformed_identity_key_list_fails_as_a_sign_in_error(identity, keys):
    _, token = identity
    with pytest.raises(ValueError, match='identity key'):
        oauth.validate_id_token(token(), 'oaiapp_test', 'nonce', keys, now=1)


def test_private_launch_authenticates_the_browser_and_saves_no_tokens(identity, monkeypatch, tmp_path):
    jwks, token = identity
    calls = []
    issued_params = []

    def visit(url, params):
        connection = HTTPConnection(url.hostname, url.port, timeout=8)
        try:
            connection.request('GET', url.path + '?' + urlencode(params))
            with connection.getresponse() as response:
                return response.status, response.getheader('Set-Cookie'), response.read()
        finally:
            connection.close()

    def oauth_response(host, path, **kwargs):
        calls.append((host, path, kwargs))
        if path.endswith('oauth/token'):
            params = issued_params[-1]
            form = kwargs['form']
            assert oauth._b64(hashlib.sha256(form['code_verifier'].encode()).digest()) == params['code_challenge'][0]
            assert form['redirect_uri'] == params['redirect_uri'][0] and form['client_id'] == 'oaiapp_test'
            return {'scope':oauth.SCOPES, 'access_token':'test-access', 'refresh_token':'not-saved',
                    'expires_in':3600, 'token_type':'Bearer', 'id_token':token(nonce=params['nonce'][0])}
        assert (host, path) == ('auth.openai.com', '/.well-known/jwks.json')
        return jwks

    def browser(url):
        params = parse_qs(urlsplit(url).query)
        issued_params.append(params)
        callback_url = urlsplit(params['redirect_uri'][0])

        def complete():
            invalid = visit(callback_url, {'state':'wrong', 'code':'bad', 'client_id':'oaiapp_test'})
            assert invalid[:2] == (400, None)
            return visit(callback_url, {'state':params['state'][0], 'code':'test-code', 'client_id':'oaiapp_test'})

        futures.append(pool.submit(complete))
        return True

    registration = tmp_path / 'private/registration.json'
    futures = []
    monkeypatch.setattr(oauth, '_json_request', oauth_response)
    monkeypatch.setattr(oauth.webbrowser, 'open', browser)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = oauth.sign_in(registration)
        return_url = 'http://127.0.0.1:8765/?view=voc-login'
        second = oauth.sign_in(registration, return_url=return_url, cookie_path=None)
        for index, (session, future) in enumerate(zip((first, second), futures)):
            status, cookie, body = future.result(timeout=10)
            assert status == 200
            if index == 1:
                assert return_url in body.decode()
            if index == 0:
                assert f'{oauth.OPERATOR_COOKIE}={session.browser_proof}' in cookie
                assert 'HttpOnly' in cookie and 'SameSite=Strict' in cookie and 'Path=/api/live-shopping-chat' in cookie
            else:
                assert cookie is None
    assert len(calls) == 4
    assert issued_params[0]['client_id'] == ['dynamic_agent_client']
    assert issued_params[1]['client_id'] == ['oaiapp_test']
    assert issued_params[0]['ext_agent_host_id'] == issued_params[1]['ext_agent_host_id']
    assert issued_params[0]['state'] != issued_params[1]['state']
    assert set(json.loads(registration.read_text())) == {'client_id','host_id','subject'}
    assert registration.stat().st_mode & 0o777 == 0o600
    assert first.token() == 'test-access'


def test_sign_in_rejects_nonlocal_return_urls(tmp_path):
    with pytest.raises(ValueError, match='local Fretline page'):
        oauth.sign_in(tmp_path / 'registration.json', return_url='https://attacker.invalid/')


@pytest.mark.parametrize('size', [300 * 1024, 8 * 1024 * 1024])
def test_model_list_can_exceed_sign_in_response_limit_but_remains_bounded(monkeypatch, size):
    models = json.dumps({'models':[{'slug':'test-model','display_name':'Test model','visibility':'list',
                                    'details':'x' * size}]}).encode()

    class Response(io.BytesIO):
        status = 200

    class Connection:
        def __init__(self, host, timeout):
            assert host == 'api.openai.com'

        def request(self, method, path, body, headers):
            assert (method, path) == ('GET', '/v1/models')

        def getresponse(self):
            return Response(models)

        def close(self):
            pass

    monkeypatch.setattr(oauth, 'HTTPSConnection', Connection)
    session = oauth.OperatorSession('fake-token', 4_000_000_000, 'fake-proof')
    if size < 8 * 1024 * 1024:
        assert oauth.eligible_models(session) == [('test-model', 'Test model')]
    else:
        with pytest.raises(ValueError, match='too large'):
            oauth.eligible_models(session)


def test_synthetic_launcher_declined_consent_starts_no_sign_in(monkeypatch):
    monkeypatch.setattr('builtins.input', lambda _: 'n')
    monkeypatch.setattr(operator_demo, 'sign_in', lambda *_: pytest.fail('Declined sign-in must not start'))
    with pytest.raises(SystemExit, match='No sign-in started'):
        operator_demo.main()


def test_chatgpt_launcher_serves_live_shopping_without_running_the_check(monkeypatch):
    from contextlib import nullcontext

    proof = 'p' * 43
    session = oauth.OperatorSession('fake-token', 4_000_000_000, proof)
    monkeypatch.setattr('builtins.input', lambda _: 'y')
    monkeypatch.delenv('FRETLINE_CHATGPT_MODEL', raising=False)
    monkeypatch.setattr(operator_demo.socket, 'create_server', lambda *_: nullcontext())
    monkeypatch.setattr(operator_demo, 'sign_in', lambda _: session)
    monkeypatch.setattr(operator_demo, 'eligible_models', lambda _: [('test-model', 'Test model'), ('gpt-5.6-luna', 'Luna')])
    monkeypatch.setattr(operator_demo, 'synthetic_check', lambda _: pytest.fail('Check must wait for a browser request'))
    launched = []
    app = object()

    def create(**options):
        assert options['operator_proof'] == proof
        assert isinstance(options['live_model'], operator_demo.ChatGPTPlanModel)
        assert options['live_model']._model == 'gpt-5.6-luna'
        assert options['live_model']._reasoning_effort == 'medium'
        assert 'operator_check' not in options
        return app

    monkeypatch.setattr(operator_demo, 'demo', create)
    monkeypatch.setattr(operator_demo.uvicorn, 'run', lambda *args, **kwargs: launched.append((args, kwargs)))
    operator_demo.main()
    assert launched == [((app,), {'host': '127.0.0.1', 'port': 8766})]


def test_launcher_reports_store_startup_errors_as_local_errors(monkeypatch):
    from contextlib import nullcontext

    monkeypatch.delenv('FRETLINE_CHATGPT_MODEL', raising=False)
    proof = 'p' * 43
    session = oauth.OperatorSession('fake-token', 4_000_000_000, proof)
    monkeypatch.setattr('builtins.input', lambda _: 'y')
    monkeypatch.setattr(operator_demo.socket, 'create_server', lambda *_: nullcontext())
    monkeypatch.setattr(operator_demo, 'sign_in', lambda _: session)
    monkeypatch.setattr(operator_demo, 'eligible_models', lambda _: [('gpt-5.6-luna', 'Luna')])

    def unavailable_store(**_):
        raise FileNotFoundError('Prepare the KG-only browse order first: /local/order.sqlite')

    monkeypatch.setattr(operator_demo, 'demo', unavailable_store)
    with pytest.raises(SystemExit, match='Prepare the KG-only browse order first'):
        operator_demo.main()


def test_browser_check_requires_operator_cookie_and_is_one_shot(tmp_path):
    catalog = Path(__file__).resolve().parents[1] / 'data/fretline-p1-v6.sqlite'
    if not catalog.is_file():
        pytest.skip('Prepare the local P1 catalog to run store integration tests')
    proof = 'p' * 43
    received = []

    def check():
        received.append(True)
        return True

    app = create_app(catalog, tmp_path / 'state.sqlite', operator_proof=proof, operator_check=check)
    with TestClient(app, base_url=oauth.DEMO_ORIGIN) as client:
        path = '/api/chatgpt-check'
        headers = {'Origin': oauth.DEMO_ORIGIN, 'Sec-Fetch-Site': 'same-origin'}
        assert client.get('/api/catalog?summary=true').json()['chatgptCheck'] is True
        assert client.post(path, headers=headers).status_code == 403
        client.cookies.set(oauth.OPERATOR_COOKIE, proof, path=path)
        assert client.post(path).status_code == 403
        assert client.post(path, headers=headers | {'Origin': 'http://elsewhere.invalid'}).status_code == 403
        assert received == []
        assert client.post(path, headers=headers).json() == {'passed': True}
        assert client.post(path, headers=headers).status_code == 409
        assert received == [True]
        assert client.post('/api/shopping-chat', json={'text': 'Find a guitar'}).status_code == 404


def test_synthetic_check_uses_one_catalog_search_and_no_tools_on_final_request():
    from backend.agent.loop import FinalAnswer, ToolBatch
    from backend.agent.tools import ToolCall
    from test_shopping_model import ScriptedConnections, ScriptedResponse, call, completed, message

    first = call(arguments='{"q":"guitar","maximum":50000}')
    replay = ScriptedConnections(ScriptedResponse(completed(first)),
                                 ScriptedResponse(completed(message('The Example Cedar Guitar is $420.00.'))))
    assert operator_demo.synthetic_check(replay.client())
    initial, final = [request[2] for request in replay.requests]
    assert initial['input'][1] == {'role': 'user', 'content': operator_demo.QUESTION}
    [tool] = initial['input'][0]['tools'][0]['tools']
    assert tool['name'] == 'search_products'
    assert all(item.get('type') != 'additional_tools' for item in final['input'])
    output = json.loads(final['input'][-1]['output'])
    assert len(output['items']) == 1 and output['items'][0]['id'] == operator_demo.FIXTURE['id']

    class ExtraTool:
        calls = 0

        def complete(self, request):
            self.calls += 1
            if self.calls == 1:
                return ToolBatch((ToolCall('search', 'search_products', {'maximum': 50000}),))
            if request.tools:
                return FinalAnswer('The Example Cedar Guitar is $420.00.')
            return ToolBatch((ToolCall('retry', 'search_products', {'maximum': 50000}),))

    model = ExtraTool()
    assert not operator_demo.synthetic_check(model)
    assert model.calls == 2
