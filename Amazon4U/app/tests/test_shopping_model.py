import io
import json
from dataclasses import replace
from http.client import RemoteDisconnected
from socket import SHUT_RDWR
from threading import Event

import pytest

from backend.agent import model
from backend.agent.loop import CompletedTurn, FinalAnswer, ModelRequest, ToolRound, TurnFailure, run_turn
from backend.agent.model import ChatGPTPlanModel, ModelError
from backend.agent.tools import ArchiveReads, ToolCall, ToolResult, tool_capabilities


QUESTION = 'Which archived guitar fits my budget?'
REQUEST = ModelRequest('Use the archive.', QUESTION, tool_capabilities(), ())
ANSWER = 'The archive has no matching listing.'


class ScriptedResponse(io.BytesIO):
    def __init__(self, body, *, status=200, content_type='text/event-stream; charset=utf-8', chunk_size=8192):
        super().__init__(body)
        self.status = status
        self.content_type = content_type
        self.chunk_size = chunk_size

    def getheader(self, name, default=None):
        return self.content_type if name.lower() == 'content-type' else default

    def read1(self, size):
        return super().read1(min(size, self.chunk_size))


class ScriptedConnections:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []
        self.opened = []
        self.closed = []

    def __call__(self, host, *, timeout):
        transport = self
        self.opened.append((host, timeout))
        response = next(self.responses, None)
        if response is None:
            pytest.fail('Unexpected model request beyond the scripted responses')

        class Connection:
            sock = None

            def connect(self):
                pass

            def request(self, method, path, *, body, headers):
                transport.requests.append((method, path, json.loads(body), headers))

            def getresponse(self):
                return response

            def close(self):
                transport.closed.append(response)

        return Connection()

    def client(self, token=lambda: 'mock-oauth-token'):
        return ChatGPTPlanModel('test-model', token, connection_factory=self)


def event(kind, **data):
    return b'event: ' + kind.encode() + b'\ndata: ' + json.dumps({'type': kind, **data}).encode() + b'\n\n'


def completed(*items, status='completed', **fields):
    return event('response.completed', response={'status': status, 'output': items, **fields})


def message(text=ANSWER, **fields):
    return {'type': 'message', 'id': 'msg_done', 'status': 'completed', 'role': 'assistant',
            'content': [{'type': 'output_text', 'text': text, 'annotations': []}], **fields}


def call(call_id='call_one', **fields):
    return {'type': 'function_call', 'id': 'fc_' + call_id, 'status': 'completed', 'namespace': 'fretline',
            'name': 'search_products', 'call_id': call_id, 'arguments': '{ "maximum": 50000 }', **fields}


def reasoning(**fields):
    return {'type': 'reasoning', 'id': 'rs_one', 'summary': [], 'encrypted_content': 'mock-encrypted-state', **fields}


def search_archive(search):
    def not_called(*_):
        pytest.fail('Unexpected archive callback')

    return ArchiveReads(search, not_called, not_called, not_called)


def test_run_turn_sends_documented_namespaced_tools_and_replays_ordered_calls_and_reasoning():
    calls_seen = []

    def search(*args):
        calls_seen.append(args)
        return []

    first = call('call_one')
    second = call('call_two', arguments='{ "q": "classical" }')
    replay = (first, reasoning(), second)
    draft = event('response.output_item.added', item=call('abandoned', arguments=''))
    draft += event('response.output_item.done', item=first) * 2
    draft += event('response.output_text.delta', delta='Unfinished text that must not reach the shopper.')
    response1 = ScriptedResponse(draft + completed(*replay), chunk_size=47)
    response2 = ScriptedResponse(event('response.output_text.delta', delta='Wrong partial text')
                                + completed(message(), reasoning(id='rs_final')))
    transport = ScriptedConnections(response1, response2)
    tokens = iter(('mock-first-token', 'mock-second-token'))
    result = run_turn(QUESTION, transport.client(lambda: next(tokens)), search_archive(search))

    assert result == CompletedTurn(ANSWER, (), (), ('search_products', 'search_products'))
    assert calls_seen == [('', '', None, 50000), ('classical', '', None, None)]
    assert len(transport.requests) == 2
    assert transport.opened == [('api.openai.com', 10), ('api.openai.com', 10)]
    for index, (method, path, payload, headers) in enumerate(transport.requests):
        assert (method, path) == ('POST', '/v1/responses')
        assert set(payload) == {'model', 'instructions', 'stream', 'store', 'input', 'tool_choice'}
        assert payload['tool_choice'] == ('required' if index == 0 else 'auto')
        assert payload['model'] == 'test-model'
        assert payload['stream'] is True and payload['store'] is False
        assert payload['instructions'].startswith('You help shoppers')
        assert headers['Content-Type'] == 'application/json'
        assert headers['Accept'] == 'text/event-stream'
    assert [r[3]['Authorization'] for r in transport.requests] == ['Bearer mock-first-token', 'Bearer mock-second-token']
    tools, user = transport.requests[0][2]['input']
    assert set(tools) == {'type', 'role', 'tools'}
    assert (tools['type'], tools['role']) == ('additional_tools', 'developer')
    [namespace] = tools['tools']
    assert (namespace['type'], namespace['name']) == ('namespace', 'fretline')
    assert namespace['tools'] == [
        {'type': 'function', 'name': capability.name, 'description': capability.description,
         'parameters': capability.input_schema, 'strict': False}
        for capability in tool_capabilities()
    ]
    assert user == {'role': 'user', 'content': QUESTION}
    assert transport.requests[1][2]['input'] == [
        tools, user, *replay,
        {'type': 'function_call_output', 'call_id': 'call_one', 'output': '{"items":[]}'},
        {'type': 'function_call_output', 'call_id': 'call_two', 'output': '{"items":[]}'},
    ]
    assert transport.closed == [response1, response2] and response1.closed and response2.closed
    assert 'mock-encrypted-state' not in repr(result)


def test_run_turn_drops_additive_function_call_metadata_from_replay():
    lookup = call(caller={'type': 'direct'}, **{'async': False})
    annotated = {**lookup, 'provider_metadata': {
        'name': 'add_to_cart', 'call_id': 'call_other', 'arguments': '{"maximum": 1}', 'async': True,
    }}
    transport = ScriptedConnections(ScriptedResponse(completed(annotated)), ScriptedResponse(completed(message())))
    searches = []

    def search(*args):
        searches.append(args)
        return []

    result = run_turn(QUESTION, transport.client(), search_archive(search))

    assert result == CompletedTurn(ANSWER, (), (), ('search_products',))
    assert searches == [('', '', None, 50000)]
    assert len(transport.requests) == 2
    assert transport.requests[1][2]['input'][2:] == [
        lookup, {'type': 'function_call_output', 'call_id': 'call_one', 'output': '{"items":[]}'},
    ]


def test_tool_round_replays_commentary_without_returning_it_as_the_answer():
    preamble = message('I’ll check the archive.', id='msg_preamble', phase='commentary')
    lookup = call()
    transport = ScriptedConnections(ScriptedResponse(completed(preamble, lookup)),
                                    ScriptedResponse(completed(message(phase='final_answer'))))
    searches = []

    def search(*args):
        searches.append(args)
        return []

    result = run_turn(QUESTION, transport.client(), search_archive(search))

    assert result == CompletedTurn(ANSWER, (), (), ('search_products',))
    assert searches == [('', '', None, 50000)]
    assert transport.requests[1][2]['input'][2:] == [
        preamble, lookup,
        {'type': 'function_call_output', 'call_id': 'call_one', 'output': '{"items":[]}'},
    ]


def test_configured_model_sends_medium_reasoning():
    transport = ScriptedConnections(ScriptedResponse(completed(message(phase='final_answer'))))
    model = ChatGPTPlanModel('gpt-5.6-luna', lambda: 'mock-oauth-token',
                             connection_factory=transport, reasoning_effort='medium')

    assert model.complete(REQUEST) == FinalAnswer(ANSWER)
    payload = transport.requests[0][2]
    assert payload['model'] == 'gpt-5.6-luna'
    assert payload['reasoning'] == {'effort': 'medium'}


@pytest.mark.parametrize('status', ['completed', 'incomplete'])
def test_non_streaming_model_reads_only_completed_json(status):
    response = {'status': status, 'output': [message(phase='final_answer')]}
    transport = ScriptedConnections(ScriptedResponse(json.dumps(response).encode(), content_type='application/json', chunk_size=11))
    client = ChatGPTPlanModel('test-model', lambda: 'mock-oauth-token', connection_factory=transport, stream=False)
    if status == 'completed':
        assert client.complete(REQUEST) == FinalAnswer(ANSWER)
    else:
        with pytest.raises(ModelError, match='response_not_completed'):
            client.complete(REQUEST)
    _, _, payload, headers = transport.requests[0]
    assert payload['stream'] is False
    assert payload['include'] == ['reasoning.encrypted_content']
    assert headers['Accept'] == 'application/json'
    assert len(transport.requests) == 1


def test_completed_answer_omits_commentary():
    preamble = message('I’ll check the archive.', id='msg_preamble', phase='commentary')
    transport = ScriptedConnections(ScriptedResponse(completed(preamble, message(phase='final_answer'))))

    assert transport.client().complete(REQUEST) == FinalAnswer(ANSWER)


@pytest.mark.parametrize('forced_calls', [False, True])
@pytest.mark.parametrize(('arguments', 'expected_searches'), [('{"maximum": 50000}', 6), ('{"maximum": true}', 0)])
def test_final_round_advertises_no_tools_and_cannot_execute_calls(forced_calls, arguments, expected_searches):
    responses = [ScriptedResponse(completed(call(f'call_{index}', arguments=arguments))) for index in range(6)]
    final = call('call_stray') if forced_calls else message()
    transport = ScriptedConnections(*responses, ScriptedResponse(completed(final)))
    searches = []

    def search(*args):
        searches.append(args)
        return []

    result = run_turn(QUESTION, transport.client(), search_archive(search))
    assert len(searches) == expected_searches and len(transport.requests) == 7
    payload = transport.requests[-1][2]
    assert 'tools' not in payload
    assert 'tool_choice' not in payload
    items = payload['input']
    assert items[0] == {'role': 'user', 'content': QUESTION}
    assert [item['type'] for item in items[1:]] == ['function_call', 'function_call_output'] * 6
    assert [item['call_id'] for item in items[1:]] == [f'call_{i}' for i in range(6) for _ in range(2)]
    if not expected_searches:
        assert [json.loads(item['output'])['error']['code'] for item in items[2::2]] == ['invalid_tool'] * 6
    if forced_calls:
        assert isinstance(result, TurnFailure) and result.code == 'model_error'
    else:
        assert result == CompletedTurn(ANSWER, (), (), ('search_products',) * expected_searches)


def test_no_tool_request_rejects_completed_call():
    transport = ScriptedConnections(ScriptedResponse(completed(call())))
    with pytest.raises(ModelError, match='^unexpected_tool_call$'):
        transport.client().complete(replace(REQUEST, tools=()))


@pytest.mark.parametrize('separator', [b'\r\n', b'\r', b'\n'])
def test_sse_dispatches_multiline_data_only_on_frame_boundary(separator):
    output = json.dumps([message('Archive text with Unicode: électro.')]).encode()
    lines = [b'\xef\xbb\xbf: heartbeat', b'id: ignored', b'event: response.completed',
             b'data: {"type":"response.completed",', b'data: "response":{"status":"completed","output":' + output + b'}}',
             b'', b'']
    transport = ScriptedConnections(ScriptedResponse(separator.join(lines), chunk_size=1))
    assert transport.client().complete(REQUEST) == FinalAnswer('Archive text with Unicode: électro.')


@pytest.mark.parametrize(('body', 'code'), [
    (b'', 'incomplete_stream'),
    (b'data: [DONE]\n\n', 'incomplete_stream'),
    (completed(message())[:-1], 'incomplete_stream'),
    (event('response.output_text.delta', delta=ANSWER), 'incomplete_stream'),
    (event('response.output_item.done', item=call()), 'incomplete_stream'),
    (event('error', message='sensitive') + completed(message()), 'response_failed'),
    (event('response.failed', response={'status': 'failed'}) + completed(message()), 'response_failed'),
    (event('response.incomplete', response={'status': 'incomplete'}), 'response_failed'),
    (completed(message(), status='in_progress'), 'invalid_stream'),
    (completed(message(), error={'message': 'sensitive'}), 'invalid_stream'),
    (completed(message(), incomplete_details={'reason': 'max_output_tokens'}), 'invalid_stream'),
    (event('response.completed'), 'invalid_stream'),
    (b'event: response.created\n' + completed(message()).split(b'\n', 1)[1], 'invalid_stream'),
    (b'data: {\n\n', 'invalid_stream'),
    (b'data: \xff\n\n', 'invalid_stream'),
    (b'data: {"type":"response.created","type":"response.completed"}\n\n', 'invalid_stream'),
    (b'data: {"type":"ignored","nested":{"key":1,"key":2}}\n\n', 'invalid_stream'),
    (b':' + b'x' * (1024 * 1024) + b'\n\n', 'stream_too_large'),
])
def test_invalid_failed_truncated_and_oversized_sse_never_completes(body, code):
    response = ScriptedResponse(body)
    transport = ScriptedConnections(response)
    with pytest.raises(ModelError, match=f'^{code}$'):
        transport.client().complete(REQUEST)
    assert response.closed and transport.closed == [response]


@pytest.mark.parametrize(('items', 'code'), [
    ((), 'invalid_output'),
    (({'type': 'web_search_call', 'id': 'ws_one'},), 'invalid_output'),
    (({'type': 'message', 'content': []},), 'invalid_output'),
    ((message(role='user'),), 'invalid_output'),
    ((message(status='incomplete'),), 'invalid_output'),
    ((message(phase='commentary'),), 'invalid_output'),
    ((message('  '),), 'invalid_output'),
    ((message('\ud800'),), 'invalid_output'),
    ((message('x' * 2001),), 'invalid_output'),
    ((message(content=[{'type': 'refusal', 'refusal': 'No'}]),), 'invalid_output'),
    ((message(), message(id='msg_two')), 'invalid_output'),
    ((call(), message()), 'invalid_tool_call'),
    ((call(), message(phase='final_answer')), 'invalid_tool_call'),
    ((call(), message(phase='commentary', role='developer')), 'invalid_tool_call'),
    ((call(name='add_to_cart'),), 'invalid_tool_call'),
    ((call(name='fretline.search_products'),), 'invalid_tool_call'),
    ((call(namespace='other'),), 'invalid_tool_call'),
    ((call(namespace=None),), 'invalid_tool_call'),
    ((call('call\nline', id='fc_valid'),), 'invalid_tool_call'),
    ((call('c' * 65),), 'invalid_tool_call'),
    ((call(id='bad id'),), 'invalid_output'),
    ((call(), call('call_other', id='fc_call_one')), 'invalid_output'),
    ((call(), call(id='fc_other')), 'invalid_tool_call'),
    ((call(arguments='{"limit": 1, "limit": 2}'),), 'invalid_tool_call'),
    ((call(arguments='{"picks": [{"id": "x", "id": "y"}]}'),), 'invalid_tool_call'),
    ((call(arguments='{"limit": NaN}'),), 'invalid_tool_call'),
    ((call(arguments='{"maximum": 1e999}'),), 'invalid_tool_call'),
    ((call(arguments='{"q": "\\ud800"}'),), 'invalid_tool_call'),
    ((call(arguments='{"q":'),), 'invalid_tool_call'),
    ((call(arguments={}),), 'invalid_tool_call'),
    ((call(arguments='[1]'),), 'invalid_tool_call'),
    ((call(arguments=' ' * 8192 + '{}'),), 'invalid_tool_call'),
    ((call(caller={'type': 'program', 'caller_id': 'call_pc'}),), 'invalid_tool_call'),
    ((call(**{'async': True}),), 'invalid_tool_call'),
    ((call(status='in_progress'),), 'invalid_output'),
    (tuple(call(f'call_{index}') for index in range(5)), 'invalid_tool_call'),
    (tuple(reasoning(id=f'rs_{index}') for index in range(9)), 'invalid_output'),
    ((reasoning(encrypted_content=None), call()), 'invalid_tool_call'),
    ((reasoning(summary=[{'type': 'summary_text', 'text': 'Not requested'}]), call()), 'invalid_tool_call'),
    ((reasoning(encrypted_content='e' * (128 * 1024)), call()), 'replay_too_large'),
])
def test_completed_output_validates_shape_limits_and_call_correlation(items, code):
    response = ScriptedResponse(completed(*items))
    transport = ScriptedConnections(response)
    with pytest.raises(ModelError, match=f'^{code}$'):
        transport.client().complete(REQUEST)


@pytest.mark.parametrize('bad_call', [call('call_bad', arguments='{"q":1,"q":2}'),
                                      call('call_bad', name='unknown', provider_metadata={'name': 'search_products'})])
def test_wire_invalid_batch_stops_without_dispatch_or_follow_up(bad_call):
    def no_search(*_):
        pytest.fail('Invalid batch dispatched a tool')

    transport = ScriptedConnections(ScriptedResponse(completed(call(), bad_call)))
    result = run_turn(QUESTION, transport.client(), search_archive(no_search))
    assert isinstance(result, TurnFailure) and result.code == 'model_error'
    assert len(transport.opened) == len(transport.requests) == 1


def test_run_turn_replays_schema_rejections_then_dispatches_only_the_corrected_call():
    skipped = call('call_skipped', arguments='{ "maximum": 1 }')
    invalid = call('call_invalid', arguments='{ "maximum": true }')
    corrected = call('call_corrected', arguments='{ "maximum": 25000 }')
    transport = ScriptedConnections(ScriptedResponse(completed(skipped, invalid)),
                                    ScriptedResponse(completed(corrected)),
                                    ScriptedResponse(completed(message())))
    searches = []

    def search(*args):
        searches.append(args)
        return []

    result = run_turn(QUESTION, transport.client(), search_archive(search))

    assert result == CompletedTurn(ANSWER, (), (), ('search_products',))
    assert searches == [('', '', None, 25000)]
    assert len(transport.requests) == 3
    replay = transport.requests[1][2]['input'][2:]
    assert replay[:2] == [skipped, invalid]
    assert [(item['type'], item['call_id'], json.loads(item['output'])['error']['code']) for item in replay[2:]] == [
        ('function_call_output', 'call_skipped', 'batch_skipped'),
        ('function_call_output', 'call_invalid', 'invalid_tool'),
    ]
    assert transport.requests[2][2]['input'][2:] == [
        *replay, corrected,
        {'type': 'function_call_output', 'call_id': 'call_corrected', 'output': '{"items":[]}'},
    ]


@pytest.mark.parametrize('results', [
    (),
    (ToolResult('fc_call_one', 'search_products', '{}'),),
    (ToolResult('call_one', 'get_reviews', '{}'),),
    (ToolResult('call_one', 'search_products', 'x' * 16_385),),
    (ToolResult('call_one', 'search_products', '{}'), ToolResult('call_one', 'search_products', '{}')),
])
def test_replay_refuses_invalid_result_matches_before_connecting(results):
    round_ = ToolRound((ToolCall('call_one', 'search_products', {}),), results)
    transport = ScriptedConnections()
    with pytest.raises(ModelError, match='^invalid_replay$'):
        transport.client().complete(replace(REQUEST, tool_batches=(round_,)))
    assert transport.opened == []


def test_replay_matches_results_by_call_id_without_reordering_calls():
    calls = (ToolCall('call_one', 'search_products', {'q': 'first'}), ToolCall('call_two', 'search_products', {}))
    results = (ToolResult('call_two', 'search_products', '{"hit":2}'),
               ToolResult('call_one', 'search_products', '{"hit":1}'))
    transport = ScriptedConnections(ScriptedResponse(completed(message())))
    assert transport.client().complete(replace(REQUEST, tool_batches=(ToolRound(calls, results),))) == FinalAnswer(ANSWER)
    items = transport.requests[0][2]['input'][2:]
    assert items == [
        {'type': 'function_call', 'name': 'search_products', 'namespace': 'fretline', 'call_id': 'call_one',
         'arguments': '{"q":"first"}'},
        {'type': 'function_call', 'name': 'search_products', 'namespace': 'fretline', 'call_id': 'call_two',
         'arguments': '{}'},
        {'type': 'function_call_output', 'call_id': 'call_one', 'output': '{"hit":1}'},
        {'type': 'function_call_output', 'call_id': 'call_two', 'output': '{"hit":2}'},
    ]


def test_aggregate_replay_limit_is_checked_before_connecting():
    rounds = []
    for round_number in range(6):
        calls = tuple(ToolCall(f'call_{round_number}_{i}', 'search_products', {'q': '\\' * 3000}) for i in range(4))
        results = tuple(ToolResult(call.call_id, call.name, '\\' * 16_384) for call in calls)
        rounds.append(ToolRound(calls, results))
    transport = ScriptedConnections()
    with pytest.raises(ModelError, match='^request_too_large$'):
        transport.client().complete(replace(REQUEST, tool_batches=tuple(rounds)))
    assert transport.opened == []


@pytest.mark.parametrize('later_call', [call(id='fc_new'), call('call_new', id='fc_call_one')])
def test_completed_call_cannot_reuse_prior_call_or_item_id(later_call):
    transport = ScriptedConnections(ScriptedResponse(completed(call())), ScriptedResponse(completed(later_call)))
    calls_seen = []

    def search(*args):
        calls_seen.append(args)
        return []

    result = run_turn(QUESTION, transport.client(), search_archive(search))
    assert isinstance(result, TurnFailure) and result.code == 'model_error'
    assert len(calls_seen) == 1


@pytest.mark.parametrize(('status', 'code'), [(401, 'authorization_failed'), (403, 'authorization_failed'),
                                             (429, 'rate_limited'), (302, 'http_error'), (503, 'http_error')])
def test_http_errors_do_not_read_response_body(status, code):
    class UnreadableResponse(ScriptedResponse):
        def read1(self, _):
            pytest.fail('Read an HTTP error body')

    response = UnreadableResponse(b'private failure detail', status=status)
    transport = ScriptedConnections(response)
    with pytest.raises(ModelError, match=f'^{code}$'):
        transport.client().complete(REQUEST)
    assert response.closed and transport.closed == [response]


def test_provider_bad_request_keeps_only_safe_error_fields():
    body = json.dumps({'error': {'code': 'unsupported_value', 'param': 'reasoning.effort',
                                 'message': 'Private text that must not be shown'}}).encode()
    transport = ScriptedConnections(ScriptedResponse(body, status=400, content_type='application/json', chunk_size=7))
    with pytest.raises(ModelError) as failure:
        transport.client().complete(REQUEST)
    assert failure.value.status == 400
    assert failure.value.diagnostics == ('code: unsupported_value', 'field: reasoning.effort')
    assert len(transport.requests) == 1


@pytest.mark.parametrize('content_type', ['', 'application/octet-stream'])
def test_unlabelled_reply_requires_a_valid_completion_event(content_type):
    transport = ScriptedConnections(
        ScriptedResponse(completed(message()), content_type=content_type),
        ScriptedResponse(b'not a stream\n\n', content_type=content_type),
    )
    assert transport.client().complete(REQUEST) == FinalAnswer(ANSWER)
    with pytest.raises(ModelError, match='^incomplete_stream$') as failure:
        transport.client().complete(REQUEST)
    assert 'contained no completion event' in failure.value.diagnostics[0]
    assert len(transport.requests) == 2


def test_wrong_content_type_fails_before_parsing_sse():
    transport = ScriptedConnections(ScriptedResponse(completed(message()), content_type='application/json'))
    with pytest.raises(ModelError, match='^invalid_stream$'):
        transport.client().complete(REQUEST)


@pytest.mark.parametrize(('token', 'code'), [(None, 'missing_authorization'), ('', 'missing_authorization'),
                                            ('token\r\nInjected: header', 'invalid_authorization')])
def test_missing_or_invalid_authorization_does_not_connect(token, code):
    transport = ScriptedConnections()
    with pytest.raises(ModelError, match=f'^{code}$'):
        transport.client(lambda: token).complete(REQUEST)
    assert transport.opened == []


def test_token_callback_error_is_not_exposed_and_does_not_connect():
    transport = ScriptedConnections()

    def access_token():
        raise RuntimeError('private authorization detail')

    with pytest.raises(ModelError, match='^authorization_unavailable$'):
        transport.client(access_token).complete(REQUEST)
    assert transport.opened == []


def test_io_timeout_closes_connection_and_hides_raw_error():
    class TimedOutResponse(ScriptedResponse):
        def read1(self, _):
            raise TimeoutError('private transport details')

    response = TimedOutResponse(b'')
    transport = ScriptedConnections(response)
    with pytest.raises(ModelError, match='^timeout$'):
        transport.client().complete(REQUEST)
    assert response.closed and transport.closed == [response]


def test_trickling_stream_cannot_extend_deadline(monkeypatch):
    now = 0
    monkeypatch.setattr(model, 'monotonic', lambda: now)

    class TricklingResponse(ScriptedResponse):
        def read1(self, size):
            nonlocal now
            now += 9
            return super().read1(size)

    response = TricklingResponse(completed(message()), chunk_size=1)
    transport = ScriptedConnections(response)
    with pytest.raises(ModelError, match='^timeout$'):
        transport.client().complete(REQUEST)
    assert response.closed and transport.closed == [response]


def test_request_deadline_interrupts_a_connection_waiting_for_headers(monkeypatch):
    monkeypatch.setattr(model, '_REQUEST_TIMEOUT_SECONDS', 0.05)
    interrupted = Event()
    shutdowns = []

    class Socket:
        def shutdown(self, how):
            shutdowns.append(how)
            interrupted.set()

    class Connection:
        sock = Socket()
        closed = False

        def connect(self):
            pass

        def request(self, *args, **kwargs):
            pass

        def getresponse(self):
            assert interrupted.wait(2), 'Deadline did not interrupt the blocked header read'
            raise RemoteDisconnected('private transport detail')

        def close(self):
            self.closed = True

    connection = Connection()
    client = ChatGPTPlanModel('test-model', lambda: 'mock-token', connection_factory=lambda *a, **k: connection)
    with pytest.raises(ModelError, match='^timeout$'):
        client.complete(REQUEST)
    assert shutdowns == [SHUT_RDWR] and connection.closed
