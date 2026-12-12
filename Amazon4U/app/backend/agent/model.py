import json
import re
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, suppress
from http.client import HTTPException, HTTPResponse, HTTPSConnection
from socket import SHUT_RDWR
from threading import Timer
from time import monotonic

from .loop import MAX_CALLS_PER_BATCH, MAX_TOOL_BATCHES, FinalAnswer, ModelRequest, ToolBatch
from .tools import ToolCall, ToolCapability

_NAMESPACE = 'fretline'
_IO_TIMEOUT_SECONDS = 10
_REQUEST_TIMEOUT_SECONDS = 25
_MAX_STREAM_BYTES = 1024 * 1024
_MAX_REQUEST_BYTES = 1024 * 1024
_MAX_REPLAY_BYTES = 128 * 1024
_MAX_RESULT_BYTES = 16_384
_MAX_ARGUMENT_BYTES = 8192
_MAX_OUTPUT_ITEMS = MAX_CALLS_PER_BATCH + 4
_MAX_ANSWER_CHARS = 2000
_MAX_TEXT_PARTS = 16
_CALL_ID = re.compile(r'[A-Za-z0-9_-]{1,64}')
_ITEM_ID = re.compile(r'[A-Za-z0-9_-]{1,128}')
_BEARER = re.compile(r'[a-zA-Z0-9._~+/-]+=*')
_LINE_END = re.compile(rb'\r\n?|\n')


class ModelError(Exception):
    def __init__(self, code: str, *, status: int | None = None, diagnostics: tuple[str, ...] = ()):
        super().__init__(code)
        self.code = code
        self.status = status
        self.diagnostics = diagnostics


class ChatGPTPlanModel:
    def __init__(self, model: str, access_token: Callable[[], str | None], *,
                 connection_factory: Callable[..., HTTPSConnection] = HTTPSConnection,
                 reasoning_effort: str | None = None, stream: bool = True):
        self._model = model
        self._access_token = access_token
        self._connect = connection_factory
        self._reasoning_effort = reasoning_effort
        self._stream = stream

    def complete(self, request: ModelRequest) -> ToolBatch | FinalAnswer:
        if type(request) is not ModelRequest:
            raise ModelError('unsupported_context')
        try:
            token = self._access_token()
        except Exception:
            raise ModelError('authorization_unavailable') from None
        if token is None or token == '':
            raise ModelError('missing_authorization')
        if type(token) is not str or len(token) > 16_384 or not _BEARER.fullmatch(token):
            raise ModelError('invalid_authorization')

        used_calls: set[str] = set()
        used_items: set[str] = set()
        body = _request_body(self._model, request, used_calls, used_items,
                             reasoning_effort=self._reasoning_effort, stream=self._stream)
        headers = {'Authorization': f'Bearer {token}', 'Content-Type': 'application/json',
                   'Accept': 'text/event-stream' if self._stream else 'application/json'}
        deadline = monotonic() + _REQUEST_TIMEOUT_SECONDS
        try:
            with closing(self._connect('api.openai.com', timeout=_IO_TIMEOUT_SECONDS)) as connection:
                connection.connect()
                _check_deadline(deadline)
                with _socket_deadline(connection, deadline):
                    connection.request('POST', '/v1/responses', body=body, headers=headers)
                    with closing(connection.getresponse()) as response:
                        output = _completed_output(response, deadline, stream=self._stream)
        except TimeoutError:
            raise ModelError('timeout') from None
        except (OSError, HTTPException):
            if monotonic() >= deadline:
                raise ModelError('timeout') from None
            raise ModelError('transport_error') from None

        allowed = {tool.name for tool in request.tools}
        items = _output_items(output, used_items, 'invalid_output')
        if any(item['type'] == 'function_call' for item in items):
            if not allowed:
                raise ModelError('unexpected_tool_call')
            calls, replay_items = _parse_tool_batch(items, allowed, used_calls, 'invalid_tool_call')
            replay = _encode(replay_items, 'invalid_output')
            if len(replay) > _MAX_REPLAY_BYTES:
                raise ModelError('replay_too_large')
            return ToolBatch(calls, replay)
        return FinalAnswer(_answer(items))


def _request_body(model: str, request: ModelRequest, used_calls: set[str], used_items: set[str], *,
                  reasoning_effort: str | None = None, stream: bool = True) -> bytes:
    if len(request.tool_batches) > MAX_TOOL_BATCHES:
        raise ModelError('invalid_replay')
    items = []
    if request.tools:
        items.append(_additional_tools(request.tools))
    items.append({'role': 'user', 'content': request.question})
    for round_ in request.tool_batches:
        if not 1 <= len(round_.calls) <= MAX_CALLS_PER_BATCH or len(round_.calls) != len(round_.results):
            raise ModelError('invalid_replay')
        replay = round_._replay
        if type(replay) is not bytes or len(replay) > _MAX_REPLAY_BYTES:
            raise ModelError('invalid_replay')
        if replay:
            output = _decode(replay, 'invalid_replay')
        else:
            output = [{'type': 'function_call', 'name': call.name, 'namespace': _NAMESPACE,
                       'call_id': call.call_id, 'arguments': _encode(call.arguments, 'invalid_replay').decode('utf-8')}
                      for call in round_.calls]
        output = _output_items(output, used_items, 'invalid_replay')
        calls, replay_items = _parse_tool_batch(output, {call.name for call in round_.calls}, used_calls,
                                               'invalid_replay')
        if calls != round_.calls:
            raise ModelError('invalid_replay')
        results = {result.call_id: result for result in round_.results}
        if results.keys() != {call.call_id for call in calls}:
            raise ModelError('invalid_replay')
        items.extend(replay_items)
        for call in calls:
            result = results[call.call_id]
            if result.name != call.name or not _bounded_text(result.content, _MAX_RESULT_BYTES):
                raise ModelError('invalid_replay')
            items.append({'type': 'function_call_output', 'call_id': call.call_id, 'output': result.content})

    payload = {'model': model, 'instructions': request.instructions, 'input': items, 'store': False, 'stream': stream}
    if request.tools:
        allows_clarification = any(tool.name == 'recommend_products' for tool in request.tools)
        payload['tool_choice'] = 'auto' if request.tool_batches or allows_clarification else 'required'
    if not stream or reasoning_effort is not None:
        payload['include'] = ['reasoning.encrypted_content']
    if reasoning_effort is not None:
        payload['reasoning'] = {'effort': reasoning_effort}
    body = _encode(payload, 'invalid_request')
    if len(body) > _MAX_REQUEST_BYTES:
        raise ModelError('request_too_large')
    return body


def _additional_tools(tools: tuple[ToolCapability, ...]) -> dict:
    return {'type': 'additional_tools', 'role': 'developer', 'tools': [{
        'type': 'namespace', 'name': _NAMESPACE, 'description': 'Read and show Fretline archive listings and reviews.',
        'tools': [{'type': 'function', 'name': tool.name, 'description': tool.description,
                   'parameters': tool.input_schema, 'strict': False} for tool in tools],
    }]}


def _check_deadline(deadline: float) -> None:
    if monotonic() >= deadline:
        raise ModelError('timeout')


@contextmanager
def _socket_deadline(connection: HTTPSConnection, deadline: float) -> Iterator[None]:
    sock = connection.sock
    if sock is None:
        yield
        return

    def expire() -> None:
        with suppress(OSError):
            sock.shutdown(SHUT_RDWR)

    # An idle socket timeout does not stop a peer that sends headers or chunk delimiters in small pieces.
    timer = Timer(max(0, deadline - monotonic()), expire)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()


def _sse_lines(response: HTTPResponse, deadline: float) -> Iterator[bytes]:
    remaining = _MAX_STREAM_BYTES
    line = bytearray()
    skip_lf = False
    while True:
        _check_deadline(deadline)
        chunk = response.read1(min(8192, remaining + 1))
        _check_deadline(deadline)
        if not chunk:
            return
        remaining -= len(chunk)
        if remaining < 0:
            raise ModelError('stream_too_large')
        start = int(skip_lf and chunk.startswith(b'\n'))
        skip_lf = chunk.endswith(b'\r')
        for end in _LINE_END.finditer(chunk, start):
            line.extend(chunk[start:end.start()])
            yield bytes(line)
            line.clear()
            start = end.end()
        line.extend(chunk[start:])


def _bad_request_diagnostics(response: HTTPResponse, deadline: float) -> tuple[str, ...]:
    if response.getheader('Content-Type', '').partition(';')[0].strip().lower() != 'application/json':
        return ()
    body = bytearray()
    while True:
        _check_deadline(deadline)
        try:
            chunk = response.read1(4097 - len(body))
        except (OSError, HTTPException):
            return ()
        if not chunk:
            break
        body.extend(chunk)
        if len(body) > 4096:
            return ()
    _check_deadline(deadline)
    try:
        payload = _decode(bytes(body), 'invalid_error_response')
    except ModelError:
        return ()
    if type(payload) is not dict or type(payload.get('error')) is not dict:
        return ()
    error = payload['error']
    codes = {'invalid_request_error', 'invalid_value', 'unsupported_value', 'unsupported_parameter',
             'invalid_parameter', 'unknown_parameter', 'missing_required_parameter', 'model_not_found',
             'model_not_supported', 'context_length_exceeded', 'invalid_type'}
    fields = {'model', 'reasoning', 'reasoning.effort', 'stream', 'store', 'include', 'input',
              'instructions', 'tools', 'tool_choice', 'parallel_tool_calls', 'max_output_tokens'}
    values = []
    for label, value, allowed in (('code', error.get('code') or error.get('type'), codes),
                                  ('field', error.get('param'), fields)):
        if isinstance(value, str) and value in allowed:
            values.append(f'{label}: {value}')
    return tuple(values)


def _completed_output(response: HTTPResponse, deadline: float, *, stream: bool = True) -> object:
    _check_deadline(deadline)
    if response.status in (401, 403):
        raise ModelError('authorization_failed')
    if response.status == 429:
        raise ModelError('rate_limited')
    if response.status != 200:
        diagnostics = _bad_request_diagnostics(response, deadline) if response.status == 400 else ()
        raise ModelError('http_error', status=response.status, diagnostics=diagnostics)
    content_type = response.getheader('Content-Type', '').partition(';')[0].strip().lower()
    if not stream and content_type == 'application/json':
        body = bytearray()
        while True:
            _check_deadline(deadline)
            chunk = response.read1(min(8192, _MAX_STREAM_BYTES - len(body) + 1))
            _check_deadline(deadline)
            if not chunk:
                break
            body.extend(chunk)
            if len(body) > _MAX_STREAM_BYTES:
                raise ModelError('response_too_large')
        completed = _decode(bytes(body), 'invalid_json_response')
        if type(completed) is not dict or completed.get('status') != 'completed':
            raise ModelError('response_not_completed')
        if completed.get('error') is not None or completed.get('incomplete_details') is not None:
            raise ModelError('response_not_completed')
        return completed.get('output')
    if not stream:
        raise ModelError('expected_json_response')
    known_non_stream = {'application/json': 'JSON', 'text/html': 'HTML'}
    if content_type in known_non_stream:
        raise ModelError('invalid_stream', diagnostics=(f'expected a stream, received {known_non_stream[content_type]}',))
    unlabelled = content_type != 'text/event-stream'

    data: list[bytes] = []
    event_name = b''
    for index, line in enumerate(_sse_lines(response, deadline)):
        if index == 0:
            line = line.removeprefix(b'\xef\xbb\xbf')
        if line:
            field, _, value = line.partition(b':')
            value = value.removeprefix(b' ')
            if field == b'data':
                data.append(value)
            elif field == b'event':
                event_name = value
            continue
        if not data:
            event_name = b''
            continue
        payload = b'\n'.join(data)
        data.clear()
        if payload == b'[DONE]':
            break
        try:
            event = _decode(payload, 'invalid_stream')
        except ModelError:
            raise ModelError('invalid_stream', diagnostics=('a stream event was not valid JSON',)) from None
        kind = event.get('type') if type(event) is dict else None
        if not _bounded_text(kind, 128):
            raise ModelError('invalid_stream', diagnostics=('a stream event had no valid type',))
        if event_name not in (b'', b'message', kind.encode('utf-8')):
            raise ModelError('invalid_stream', diagnostics=('the stream event name did not match its type',))
        event_name = b''
        if kind in ('error', 'response.failed', 'response.incomplete', 'response.cancelled'):
            raise ModelError('response_failed')
        if kind == 'response.completed':
            completed = event.get('response')
            if type(completed) is not dict or completed.get('status') != 'completed':
                raise ModelError('invalid_stream', diagnostics=('the completion event had no completed response',))
            if completed.get('error') is not None or completed.get('incomplete_details') is not None:
                raise ModelError('invalid_stream', diagnostics=('the completion event reported an error or an incomplete response',))
            _check_deadline(deadline)
            return completed.get('output')
    diagnostics = ('the reply was not labelled as a stream and contained no completion event',) if unlabelled else ()
    raise ModelError('incomplete_stream', diagnostics=diagnostics)


def _output_items(output: object, used_items: set[str], code: str) -> list[dict]:
    if type(output) is not list or not 1 <= len(output) <= _MAX_OUTPUT_ITEMS:
        raise ModelError(code)
    for item in output:
        if type(item) is not dict or item.get('status', 'completed') != 'completed':
            raise ModelError(code)
        if item.get('type') not in ('message', 'reasoning', 'function_call'):
            raise ModelError(code)
        if 'id' in item:
            item_id = item['id']
            if type(item_id) is not str or not _ITEM_ID.fullmatch(item_id) or item_id in used_items:
                raise ModelError(code)
            used_items.add(item_id)
    return output


def _parse_tool_batch(items: list[dict], allowed: set[str], used_calls: set[str],
                      code: str) -> tuple[tuple[ToolCall, ...], list[dict]]:
    calls = []
    replay_items = items.copy()
    for index, item in enumerate(items):
        if item['type'] == 'reasoning':
            _reasoning(item, require_encrypted=True, code=code)
            continue
        if item['type'] == 'message' and item.get('phase') == 'commentary':
            _message_text(item, code)
            continue
        if item['type'] != 'function_call' or len(calls) >= MAX_CALLS_PER_BATCH:
            raise ModelError(code)
        call_id, name, raw = item.get('call_id'), item.get('name'), item.get('arguments')
        if (type(call_id) is not str or not _CALL_ID.fullmatch(call_id) or call_id in used_calls
                or type(name) is not str or name not in allowed or item.get('namespace') != _NAMESPACE
                or item.get('async', False) is not False or item.get('caller') not in (None, {'type': 'direct'})
                or not _bounded_text(raw, _MAX_ARGUMENT_BYTES)):
            raise ModelError(code)
        arguments = _decode(raw, code)
        if type(arguments) is not dict:
            raise ModelError(code)
        _encode(arguments, code)
        used_calls.add(call_id)
        calls.append(ToolCall(call_id, name, arguments))
        replay_items[index] = {key: item[key] for key in (
            'type', 'id', 'status', 'call_id', 'name', 'namespace', 'arguments', 'async', 'caller',
        ) if key in item}
    if not calls:
        raise ModelError(code)
    return tuple(calls), replay_items


def _reasoning(item: dict, *, require_encrypted: bool, code: str) -> None:
    encrypted = item.get('encrypted_content')
    if ('id' not in item or item.keys() - {'type', 'id', 'status', 'summary', 'content', 'encrypted_content'}
            or item.get('summary') != [] or item.get('content', []) != []
            or ((require_encrypted or encrypted is not None) and not _bounded_text(encrypted, _MAX_REPLAY_BYTES))):
        raise ModelError(code)


def _answer(items: list[dict]) -> str:
    answer = None
    for item in items:
        if item['type'] == 'reasoning':
            _reasoning(item, require_encrypted=False, code='invalid_output')
        elif item.get('phase') == 'commentary':
            _message_text(item, 'invalid_output')
        elif answer is None and item.get('phase') in (None, 'final_answer'):
            answer = _message_text(item, 'invalid_output')
        else:
            raise ModelError('invalid_output')
    if answer is None:
        raise ModelError('invalid_output')
    return answer


def _message_text(message: dict, code: str) -> str:
    if message.get('role') != 'assistant':
        raise ModelError(code)
    content = message.get('content')
    if type(content) is not list or not 1 <= len(content) <= _MAX_TEXT_PARTS:
        raise ModelError(code)
    chunks = []
    for part in content:
        if (type(part) is not dict or part.get('type') != 'output_text' or part.get('annotations', []) != []
                or not _bounded_text(part.get('text'), 4 * _MAX_ANSWER_CHARS, allow_empty=True)):
            raise ModelError(code)
        chunks.append(part['text'])
    text = ''.join(chunks)
    if not text.strip() or len(text) > _MAX_ANSWER_CHARS:
        raise ModelError(code)
    return text


def _bounded_text(value: object, limit: int, *, allow_empty: bool = False) -> bool:
    if type(value) is not str or len(value) > limit or not (value or allow_empty):
        return False
    try:
        return len(value.encode('utf-8')) <= limit
    except UnicodeEncodeError:
        return False


def _json_object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _invalid_json_constant(_: str) -> None:
    raise ValueError


def _decode(value: bytes | str, code: str) -> object:
    try:
        if type(value) is bytes:
            value = value.decode('utf-8')
        return json.loads(value, object_pairs_hook=_json_object, parse_constant=_invalid_json_constant)
    except (ValueError, RecursionError):
        raise ModelError(code) from None


def _encode(value: object, code: str) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
    except (TypeError, ValueError, RecursionError):
        raise ModelError(code) from None
