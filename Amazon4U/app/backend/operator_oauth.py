"""Single-operator Sign in with ChatGPT for the localhost demo."""
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess
import tempfile
import time
import uuid
import webbrowser
from contextlib import closing
from dataclasses import dataclass
from http.client import HTTPException, HTTPSConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit


ISSUER = 'https://auth.openai.com'
RESOURCE = 'https://api.openai.com/v1'
PLAN_SCOPE = 'chatgpt.tokens.use.direct'
SCOPES = f'openid profile email offline_access resource.invoke {PLAN_SCOPE}'
CALLBACK = '/auth/callback'
OPERATOR_COOKIE = 'fretline_operator'
DEMO_ORIGIN = 'http://127.0.0.1:8766'
DEFAULT_REGISTRATION = Path(__file__).resolve().parents[1] / 'data/.chatgpt-operator/registration.json'
ISSUED_CLIENT = re.compile(r'oaiapp_[A-Za-z0-9_-]{1,200}')
AUTH_RESPONSE_LIMIT = 256 * 1024
MODEL_LIST_LIMIT = 8 * 1024 * 1024


@dataclass(frozen=True, repr=False)
class OperatorSession:
    access_token: str
    expires_at: float
    browser_proof: str

    def token(self) -> str | None:
        return self.access_token if time.time() < self.expires_at else None


def _json_request(host, path, *, form=None, token=None, limit=AUTH_RESPONSE_LIMIT):
    headers = {'Accept': 'application/json'}
    body = None
    if form is not None:
        headers['Content-Type'] = 'application/x-www-form-urlencoded'
        body = urlencode(form)
    if token is not None:
        headers['Authorization'] = f'Bearer {token}'
    with closing(HTTPSConnection(host, timeout=10)) as connection:
        connection.request('POST' if body is not None else 'GET', path, body, headers)
        with closing(connection.getresponse()) as response:
            if response.status != 200:
                raise ValueError(f'OpenAI returned HTTP {response.status}')
            data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError('OpenAI response was too large')
    parsed = json.loads(data)
    if not isinstance(parsed, dict):
        raise ValueError('Invalid OpenAI response')
    return parsed


def _decode(value):
    return base64.b64decode(value + '=' * (-len(value) % 4), altchars=b'-_', validate=True)


def _b64(value):
    return base64.urlsafe_b64encode(value).rstrip(b'=').decode('ascii')


def _der(tag, payload):
    size = len(payload)
    length = bytes([size]) if size < 128 else size.to_bytes((size.bit_length() + 7) // 8, 'big')
    return bytes([tag]) + (length if size < 128 else bytes([128 + len(length)]) + length) + payload


def _rsa_public_key(jwk):
    def integer(value):
        data = _decode(value).lstrip(b'\0')
        if not data:
            raise ValueError('Invalid RSA public key')
        return _der(2, (b'\0' if data[0] & 0x80 else b'') + data)

    rsa = _der(48, integer(jwk['n']) + integer(jwk['e']))
    algorithm = bytes.fromhex('300d06092a864886f70d0101010500')
    return _der(48, algorithm + _der(3, b'\0' + rsa))


def validate_id_token(token, client_id, nonce, jwks, now=None):
    if not isinstance(token, str) or len(token) > 16_384:
        raise ValueError('Invalid identity token')
    header, payload, signature = token.split('.')
    metadata = json.loads(_decode(header))
    if not isinstance(metadata, dict) or metadata.get('alg') != 'RS256' or not isinstance(metadata.get('kid'), str):
        raise ValueError('Unsupported identity signature')
    keys = jwks.get('keys', [])
    if not isinstance(keys, list):
        raise ValueError('Invalid identity key list')
    key = next((entry for entry in keys if isinstance(entry, dict) and entry.get('kid') == metadata['kid']
                and entry.get('alg') == 'RS256' and entry.get('kty') == 'RSA' and entry.get('use') == 'sig'), None)
    if key is None:
        raise ValueError('No matching identity key')
    with tempfile.TemporaryDirectory(prefix='fretline-jwks-') as folder:
        public, signed = Path(folder) / 'public.der', Path(folder) / 'signature.bin'
        public.write_bytes(_rsa_public_key(key))
        signed.write_bytes(_decode(signature))
        result = subprocess.run(['openssl', 'dgst', '-sha256', '-keyform', 'DER', '-verify', str(public),
                                 '-signature', str(signed)], input=f'{header}.{payload}'.encode('ascii'),
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5, check=False)
    if result.returncode:
        raise ValueError('Identity signature did not verify')
    claims = json.loads(_decode(payload))
    if not isinstance(claims, dict):
        raise ValueError('Invalid identity claims')
    now = time.time() if now is None else now
    audience = claims.get('aud')
    matches_audience = audience == client_id or (isinstance(audience, list) and client_id in audience
                        and (len(audience) == 1 or claims.get('azp') == client_id))
    if (claims.get('iss') != ISSUER or not matches_audience or claims.get('azp', client_id) != client_id
            or claims.get('nonce') != nonce
            or type(claims.get('exp')) is not int or claims['exp'] <= now
            or not isinstance(claims.get('sub'), str) or not claims['sub']):
        raise ValueError('Identity claims did not match this sign-in')
    return claims['sub']


def _write_registration(path, record):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', prefix='.registration-', delete=False) as handle:
        staged = Path(handle.name)
        try:
            json.dump(record, handle)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)


def _registration(path):
    path.parent.mkdir(mode=0o700, exist_ok=True)
    if path.parent.is_symlink() or path.parent.stat().st_uid != os.getuid() or path.parent.stat().st_mode & 0o077:
        raise ValueError('Operator sign-in directory must be private')
    if path.is_symlink():
        raise ValueError('Operator registration may not be a symlink')
    if not path.exists():
        record = {'host_id': f'urn:uuid:{uuid.uuid4()}'}
        _write_registration(path, record)
        return record
    if not path.is_file() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise ValueError('Operator registration must be private')
    record = json.loads(path.read_text())
    if not isinstance(record, dict) or not str(record.get('host_id', '')).startswith('urn:uuid:'):
        raise ValueError('Invalid operator registration')
    if 'client_id' in record and (not isinstance(record['client_id'], str) or not ISSUED_CLIENT.fullmatch(record['client_id'])
                                  or not isinstance(record.get('subject'), str) or not record['subject']):
        raise ValueError('Invalid operator account registration')
    return record


def sign_in(registration_file, *, return_url=DEMO_ORIGIN, cookie_path='/api/live-shopping-chat'):
    destination = urlsplit(return_url) if isinstance(return_url, str) else None
    try:
        valid_destination = (destination is not None and destination.scheme == 'http'
            and destination.hostname == '127.0.0.1' and destination.port is not None
            and destination.path in ('', '/') and destination.query in ('', 'view=voc-login')
            and not destination.username and not destination.password and not destination.fragment)
    except ValueError:
        valid_destination = False
    if not valid_destination:
        raise ValueError('Sign-in return URL must be a local Fretline page.')
    if cookie_path is not None and (type(cookie_path) is not str
            or not re.fullmatch(r'/[A-Za-z0-9/_-]{1,128}', cookie_path)):
        raise ValueError('Invalid operator cookie path.')
    record = _registration(registration_file)
    client_id = record.get('client_id')
    state, nonce, verifier, browser_proof = (secrets.token_urlsafe(32) for _ in range(4))
    result = None
    failed = False

    class Handler(BaseHTTPRequestHandler):
        timeout = 5

        def log_message(self, *_):
            pass

        def reply(self, status, text, authorized=False):
            data = text.encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'text/plain; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Referrer-Policy', 'no-referrer')
            if authorized and cookie_path is not None:
                self.send_header('Set-Cookie', f'{OPERATOR_COOKIE}={browser_proof}; HttpOnly; SameSite=Strict; Path={cookie_path}')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            nonlocal result, failed
            if self.headers.get('Host') != callback_host or urlsplit(self.path).path != CALLBACK:
                return self.reply(404, 'Not found')
            try:
                params = parse_qs(urlsplit(self.path).query, max_num_fields=16, keep_blank_values=True)
            except ValueError:
                return self.reply(400, 'Invalid authorization response')
            if any(len(values) != 1 for values in params.values()) or not hmac.compare_digest(
                    params.get('state', [''])[0].encode(), state.encode()):
                return self.reply(400, 'Invalid authorization response')
            returned = params.get('client_id', [client_id or ''])[0]
            code = params.get('code', [''])[0]
            if ('error' in params or not code or not ISSUED_CLIENT.fullmatch(returned)
                    or (client_id is not None and returned != client_id)):
                failed = True
                return self.reply(400, 'Authorization not completed. Return to the terminal.')
            try:
                tokens = _json_request('auth.openai.com', '/api/accounts/oauth/token', form={
                    'grant_type':'authorization_code', 'client_id':returned, 'code':code,
                    'code_verifier':verifier, 'redirect_uri':redirect_uri, 'resource':RESOURCE,
                })
                granted = tokens.get('scope', '')
                access = tokens.get('access_token')
                expires_in = tokens.get('expires_in')
                if (str(tokens.get('token_type', '')).casefold() != 'bearer'
                        or not isinstance(granted, str) or not {PLAN_SCOPE, 'resource.invoke'}.issubset(granted.split())
                        or not isinstance(access, str) or not re.fullmatch(r'[A-Za-z0-9._~+/=-]{1,16384}', access)
                        or type(expires_in) is not int or expires_in <= 0):
                    raise ValueError('ChatGPT plan usage was not granted')
                expiry = time.time() + expires_in
                keys = _json_request('auth.openai.com', '/.well-known/jwks.json')
                subject = validate_id_token(tokens.get('id_token'), returned, nonce, keys)
                if client_id is not None and not hmac.compare_digest(subject.encode(), record['subject'].encode()):
                    raise ValueError('Sign in to the previously registered account')
                _write_registration(registration_file, {'host_id':record['host_id'], 'client_id':returned, 'subject':subject})
                result = OperatorSession(access, expiry, browser_proof)
            except (OSError, HTTPException, ValueError, KeyError, subprocess.TimeoutExpired):
                failed = True
                return self.reply(400, 'Sign-in failed or plan permission was not granted. Return to the terminal.')
            self.reply(200, f'Signed in. After choosing a model in the terminal, open {return_url} in this browser.', True)

    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        callback_host = f'127.0.0.1:{server.server_port}'
        redirect_uri = f'http://{callback_host}{CALLBACK}'
        params = {'client_id':client_id or 'dynamic_agent_client', 'ext_agent_host_id':record['host_id'],
                  'response_type':'code', 'redirect_uri':redirect_uri, 'scope':SCOPES, 'resource':RESOURCE,
                  'state':state, 'nonce':nonce, 'code_challenge_method':'S256',
                  'code_challenge':_b64(hashlib.sha256(verifier.encode()).digest())}
        if client_id is None:
            params['agent_name_hint'] = 'Fretline'
        url = ISSUER + '/api/accounts/authorize?' + urlencode(params)
        server.timeout = 1
        if not webbrowser.open(url):
            print(f'Open this link in your local browser to authorize Fretline:\n{url}', flush=True)
        deadline = time.monotonic() + 180
        while result is None and not failed and time.monotonic() < deadline:
            server.handle_request()
    if result is None:
        raise ValueError('Sign-in was not completed. Check your account and plan permission, then try again.')
    return result


def eligible_models(session):
    token = session.token()
    if token is None:
        raise ValueError('Operator session expired')
    models = _json_request('api.openai.com', '/v1/models', token=token, limit=MODEL_LIST_LIMIT).get('models', [])
    if not isinstance(models, list):
        raise ValueError('Invalid account model list')
    return [(model['slug'], model['display_name']) for model in models if isinstance(model, dict)
            and model.get('visibility') == 'list' and isinstance(model.get('slug'), str)
            and isinstance(model.get('display_name'), str)]
