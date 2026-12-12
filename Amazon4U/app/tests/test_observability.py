from dataclasses import dataclass

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.agent.live import mount_live_shopping
from backend.agent.loop import FinalAnswer
from backend.agent.observability import LangfuseTraceSink, NoopTraceSink, TurnRecorder, TurnTrace, build_trace_sink
from backend.agent.preview import mount_shopping_preview
from backend.archive_catalog import Archive
from backend.operator_oauth import DEMO_ORIGIN, OPERATOR_COOKIE


@dataclass
class FakeSink:
    events: list[TurnTrace]

    def record(self, event: TurnTrace) -> None:
        self.events.append(event)


class AnswerModel:
    def complete(self, request):
        return FinalAnswer('Archive answer without shopper data.')


def archive():
    return Archive(lambda _: False, lambda *_: None, lambda *_: [], lambda *_: [],
                   lambda *_: [], lambda *_: [])


def test_preview_records_turn_without_content_or_behavior_change():
    sink = FakeSink([])
    app = FastAPI()
    mount_shopping_preview(app, AnswerModel(), archive(), lambda sid, response: sid or 'session', trace_sink=sink)

    response = TestClient(app, base_url='http://127.0.0.1').post(
        '/api/shopping-chat', json={'text': 'Find a guitar', 'view': 'browse'})

    assert response.status_code == 200
    assert response.json()['text'] == 'Archive answer without shopper data.'
    assert any(event.event == 'provider_generation' for event in sink.events)
    turn = next(event for event in sink.events if event.event == 'turn')
    assert turn.route == 'provider'
    assert turn.trace_id
    assert turn.provider_model_call_count == 1
    assert turn.tool_batch_count == 0
    assert turn.content is None


def test_live_local_action_records_event_without_provider_call():
    sink = FakeSink([])
    app = FastAPI()

    class Provider:
        def complete(self, request):
            raise AssertionError('local action must not call provider')

    proof = 'p' * 43
    mount_live_shopping(app, Provider(), archive(), proof, trace_sink=sink)
    with TestClient(app, base_url=DEMO_ORIGIN) as client:
        client.cookies.set(OPERATOR_COOKIE, proof, path='/api/live-shopping-chat')
        response = client.post('/api/live-shopping-chat', headers={'origin': DEMO_ORIGIN},
                                json={'text': 'Who am I?'})

    assert response.status_code == 200
    assert any(event.event == 'local_action' for event in sink.events)
    turn = next(event for event in sink.events if event.event == 'turn')
    assert turn.route == 'local_action'
    assert turn.intent == 'account'
    assert turn.provider_model_call_count == 0
    assert all(event.content is None for event in sink.events)


def test_missing_langfuse_keys_use_noop_sink_without_initializing_client(monkeypatch):
    monkeypatch.delenv('LANGFUSE_PUBLIC_KEY', raising=False)
    monkeypatch.delenv('LANGFUSE_SECRET_KEY', raising=False)
    original_import = __import__

    def forbid_langfuse(name, *args, **kwargs):
        if name == 'langfuse':
            raise AssertionError('Langfuse import should be skipped')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr('builtins.__import__', forbid_langfuse)
    assert isinstance(build_trace_sink(), NoopTraceSink)


def test_langfuse_import_failure_falls_back_to_noop(monkeypatch):
    monkeypatch.setenv('LANGFUSE_PUBLIC_KEY', 'pk-test')
    monkeypatch.setenv('LANGFUSE_SECRET_KEY', 'sk-test')
    original_import = __import__

    def fail_langfuse(name, *args, **kwargs):
        if name == 'langfuse':
            raise ImportError('optional SDK unavailable')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr('builtins.__import__', fail_langfuse)
    assert isinstance(build_trace_sink(), NoopTraceSink)


def test_langfuse_configuration_and_capture_are_exact_and_fail_closed(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace
    from opentelemetry.sdk.trace import TracerProvider

    received = []
    env_module = ModuleType('langfuse._client.environment_variables')
    env_module.LANGFUSE_MEDIA_UPLOAD_ENABLED = 'LANGFUSE_MEDIA_UPLOAD_ENABLED'
    monkeypatch.setitem(sys.modules, 'langfuse._client.environment_variables', env_module)

    class Client:
        def __init__(self, **kwargs):
            received.append(kwargs)
            provider = kwargs.get('tracer_provider')
            manager = SimpleNamespace(_media_upload_enabled=(
                __import__('os').environ.get('LANGFUSE_MEDIA_UPLOAD_ENABLED') != 'false'))
            self._resources = SimpleNamespace(tracer_provider=provider, **{'resource_manager': manager})

        def shutdown(self):
            pass

    monkeypatch.setitem(sys.modules, 'langfuse', SimpleNamespace(Langfuse=Client))
    monkeypatch.setenv('LANGFUSE_PUBLIC_KEY', '"pk-example"')
    monkeypatch.setenv('LANGFUSE_SECRET_KEY', '"sk-example"')
    monkeypatch.setenv('LANGFUSE_BASE_URL', '"https://example.invalid"')
    monkeypatch.setenv('LANGFUSE_MEDIA_UPLOAD_ENABLED', 'prior-value')

    for value in (None, '0', ' 1', '1 ', 'true'):
        if value is None:
            monkeypatch.delenv('LANGFUSE_CAPTURE_CONTENT', raising=False)
        else:
            monkeypatch.setenv('LANGFUSE_CAPTURE_CONTENT', value)
        sink = build_trace_sink()
        assert isinstance(sink, LangfuseTraceSink)
        assert sink.content_enabled is False
        assert received[-1]['public_key'] == 'pk-example'
        assert received[-1]['secret_key'] == 'sk-example'
        assert received[-1]['base_url'] == 'https://example.invalid'
        assert 'tracer_provider' not in received[-1]
        sink.close()
        assert __import__('os').environ['LANGFUSE_MEDIA_UPLOAD_ENABLED'] == 'prior-value'

    monkeypatch.setenv('LANGFUSE_CAPTURE_CONTENT', '1')
    sink = build_trace_sink()
    assert sink.content_enabled is True
    assert isinstance(received[-1]['tracer_provider'], TracerProvider)
    assert received[-1]['tracer_provider'] is sink._tracer_provider
    sink.close()


def test_content_capture_requires_langfuse_sink_and_exact_enablement(monkeypatch):
    monkeypatch.setenv('LANGFUSE_CAPTURE_CONTENT', '1')
    generic = FakeSink([])
    recorder = TurnRecorder.for_live_provider(generic, submitted_message='Find guitar')
    recorder.finish(result_status='completed', answer='I found one.')
    assert all(event.content is None for event in generic.events)

    client = FakeLangfuse()
    sink = LangfuseTraceSink(client, content_enabled=True)
    recorder = TurnRecorder.for_live_provider(sink, submitted_message='Find guitar')
    recorder.finish(result_status='completed', answer='I found one.')
    update = client.observations[0].updates[0]
    assert update['input'] == 'Find guitar'
    assert update['output'] == 'I found one.'

    for value in ('', '0', ' 1', '1 ', 'true'):
        monkeypatch.setenv('LANGFUSE_CAPTURE_CONTENT', value)
        disabled = LangfuseTraceSink(FakeLangfuse(), content_enabled=False)
        recorder = TurnRecorder.for_live_provider(disabled, submitted_message='Private')
        recorder.finish(result_status='completed', answer='Private reply')
        event = disabled._client.observations[0]
        assert 'input' not in event.updates[0] and 'output' not in event.updates[0]
        assert recorder._capture_prompt is None


class FakeObservation:
    def __init__(self, client, kwargs):
        self.client = client
        self.kwargs = kwargs
        self.id = f'{len(client.observations) + 1:016x}'
        self.ended = False
        self.updates = []

    def update(self, **kwargs):
        self.updates.append(kwargs)

    def end(self):
        self.ended = True


class FakeLangfuse:
    def __init__(self):
        self.observations = []
        self.flushes = 0

    def start_observation(self, **kwargs):
        observation = FakeObservation(self, kwargs)
        self.observations.append(observation)
        return observation

    def flush(self):
        self.flushes += 1

    def shutdown(self):
        pass


def test_langfuse_tree_groups_each_turn_and_excludes_content(monkeypatch):
    from backend.agent.observability import LangfuseTraceSink, TracingModel
    from backend.agent.loop import ModelRequest
    monkeypatch.setenv('LANGFUSE_CAPTURE_CONTENT', '1')
    client = FakeLangfuse()
    sink = LangfuseTraceSink(client)
    first = TurnRecorder(sink, route='provider', intent='browse', model='model')
    second = TurnRecorder(sink, route='local_action', intent='cart')
    TracingModel(AnswerModel(), first).complete(ModelRequest('', 'private secret', (), ()))
    first.tool_call('search_products', 12, 'completed')
    first.finish(result_status='completed', prompt='private secret', answer='private answer')
    second.finish(result_status='completed', prompt='account', answer='cart')
    root1, root2, generation, tool, local = client.observations
    assert root1.kwargs['trace_context'] == {'trace_id': first.trace_id}
    assert root2.kwargs['trace_context'] == {'trace_id': second.trace_id}
    assert first.trace_id != second.trace_id
    for child, parent, trace in [(generation, root1, first.trace_id), (tool, root1, first.trace_id), (local, root2, second.trace_id)]:
        assert child.kwargs['trace_context'] == {'trace_id': trace, 'parent_span_id': parent.id}
    assert generation.kwargs['as_type'] == 'generation'
    assert tool.kwargs['as_type'] == 'tool'
    assert all(o.ended for o in client.observations)
    assert client.flushes == 0
    exported = repr([(o.kwargs, o.updates) for o in client.observations])
    assert 'private secret' not in exported and 'private answer' not in exported


def test_langfuse_export_failure_does_not_break_model():
    from backend.agent.observability import LangfuseTraceSink, TracingModel
    from backend.agent.loop import ModelRequest
    class BrokenClient:
        def start_observation(self, **kwargs):
            raise RuntimeError('exporter unavailable')
    recorder = TurnRecorder(LangfuseTraceSink(BrokenClient()), route='provider', intent='browse')
    result = TracingModel(AnswerModel(), recorder).complete(ModelRequest('', 'question', (), ()))
    recorder.finish(result_status='completed')
    assert result.text == 'Archive answer without shopper data.'


def test_provider_error_is_recorded_without_error_text():
    from backend.agent.observability import LangfuseTraceSink, TracingModel
    from backend.agent.loop import ModelRequest
    import pytest
    class BrokenModel:
        def complete(self, request):
            raise ValueError('private error')
    client = FakeLangfuse()
    recorder = TurnRecorder(LangfuseTraceSink(client), route='provider', intent='browse')
    with pytest.raises(ValueError):
        TracingModel(BrokenModel(), recorder).complete(ModelRequest('', 'private', (), ()))
    recorder.finish(result_status='failure:model_error')
    generation = client.observations[1]
    assert generation.kwargs['level'] == 'ERROR'
    assert generation.kwargs['metadata']['latency_ms'] >= 0
    assert 'private error' not in repr(generation.kwargs)


def test_installed_langfuse_sdk_exports_parented_spans_without_content():
    from langfuse import Langfuse
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from backend.agent.observability import LangfuseTraceSink, TracingModel
    from backend.agent.loop import ModelRequest

    exporter = InMemorySpanExporter()
    client = Langfuse(public_key='pk-v4-offline-test', secret_key='sk-offline-test',
                      base_url='https://example.invalid', span_exporter=exporter)
    recorder = TurnRecorder(LangfuseTraceSink(client), route='provider', intent='browse', model='test-model')
    TracingModel(AnswerModel(), recorder).complete(ModelRequest('', 'private question', (), ()))
    recorder.tool_call('search_products', 1.0, 'completed')
    recorder.finish(result_status='completed', answer='private answer')
    client.flush()
    spans = exporter.get_finished_spans()
    root = next(span for span in spans if span.name == 'fretline.assistant_turn')
    generation = next(span for span in spans if span.name == 'fretline.provider_generation')
    tool = next(span for span in spans if span.name == 'fretline.tool')
    assert f'{root.context.trace_id:032x}' == recorder.trace_id
    assert generation.parent.span_id == root.context.span_id
    assert tool.parent.span_id == root.context.span_id
    assert generation.attributes['langfuse.observation.type'] == 'generation'
    assert tool.attributes['langfuse.observation.type'] == 'tool'
    assert 'private question' not in repr(spans)
    assert 'private answer' not in repr(spans)
    client.shutdown()


def test_preview_tool_execution_is_child_of_turn():
    from backend.agent.loop import ToolBatch
    from backend.agent.tools import ToolCall
    from backend.agent.observability import LangfuseTraceSink
    class ToolModel:
        def __init__(self):
            self.calls = 0
        def complete(self, request):
            self.calls += 1
            if self.calls == 1:
                return ToolBatch((ToolCall('call1', 'search_products', {'q': 'guitar'}),))
            return FinalAnswer('Done.')
    client = FakeLangfuse()
    app = FastAPI()
    mount_shopping_preview(app, ToolModel(), archive(), lambda sid, response: sid or 'session',
                           trace_sink=LangfuseTraceSink(client))
    response = TestClient(app, base_url='http://127.0.0.1').post(
        '/api/shopping-chat', json={'text': 'Find guitar', 'view': 'browse'})
    assert response.status_code == 200
    root, generation, tool, final_generation = client.observations
    assert [generation.kwargs['as_type'], tool.kwargs['as_type'], final_generation.kwargs['as_type']] == ['generation', 'tool', 'generation']
    assert tool.kwargs['trace_context'] == {'trace_id': root.kwargs['trace_context']['trace_id'], 'parent_span_id': root.id}
    assert tool.kwargs['metadata']['latency_ms'] >= 0


def test_installed_langfuse_preserves_data_uri_content_without_media_upload(monkeypatch):
    import httpx
    from langfuse import Langfuse
    from langfuse._client.resource_manager import LangfuseResourceManager
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    monkeypatch.setenv('LANGFUSE_MEDIA_UPLOAD_ENABLED', 'false')
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={'data': []}, request=request))
    http_client = httpx.Client(transport=transport)
    client = Langfuse(public_key='pk-data-uri-offline-test', secret_key='sk-offline-test',
                      base_url='https://example.invalid', tracer_provider=provider,
                      span_exporter=exporter, httpx_client=http_client)
    assert client._resources.tracer_provider is provider
    sink = LangfuseTraceSink(client, content_enabled=True, tracer_provider=provider)
    prompt = 'data:text/plain;base64,c2hvcHBlciBtZXNzYWdl'
    answer = 'data:text/plain;base64,YW5zd2Vy'
    recorder = TurnRecorder.for_live_provider(sink, submitted_message=prompt)
    recorder.finish(result_status='completed', answer=answer)
    client.flush()

    root = next(span for span in exporter.get_finished_spans()
                if span.name == 'fretline.assistant_turn')
    assert prompt in root.attributes.values()
    assert answer in root.attributes.values()
    assert LangfuseResourceManager._instances['pk-data-uri-offline-test']._media_upload_queue.qsize() == 0
    sink.close()


def test_opted_in_preview_and_local_action_routes_remain_content_free(monkeypatch):
    monkeypatch.setenv('LANGFUSE_CAPTURE_CONTENT', '1')

    preview_client = FakeLangfuse()
    preview = FastAPI()
    mount_shopping_preview(preview, AnswerModel(), archive(), lambda sid, response: sid or 'session',
                           trace_sink=LangfuseTraceSink(preview_client, content_enabled=True))
    response = TestClient(preview, base_url='http://127.0.0.1').post(
        '/api/shopping-chat', json={'text': 'Private preview prompt', 'view': 'browse'})
    assert response.status_code == 200
    preview_root = next(item for item in preview_client.observations
                        if item.kwargs['name'] == 'fretline.assistant_turn')
    assert all('input' not in update and 'output' not in update for update in preview_root.updates)

    local_client = FakeLangfuse()
    local = FastAPI()

    class Provider:
        def complete(self, request):
            raise AssertionError('local actions must not call the provider')

    mount_live_shopping(local, Provider(), archive(), 'p' * 43,
                        trace_sink=LangfuseTraceSink(local_client, content_enabled=True))
    with TestClient(local, base_url=DEMO_ORIGIN) as browser:
        browser.cookies.set(OPERATOR_COOKIE, 'p' * 43, path='/api/live-shopping-chat')
        response = browser.post('/api/live-shopping-chat', headers={'origin': DEMO_ORIGIN},
                                json={'text': 'Who am I?'})
    assert response.status_code == 200
    local_root = next(item for item in local_client.observations
                      if item.kwargs['name'] == 'fretline.assistant_turn')
    assert all('input' not in update and 'output' not in update for update in local_root.updates)


def test_only_completed_and_model_error_terminal_turns_get_content():
    for status in ('failure:archive_error', 'failure:invalid_answer',
                   'failure:context_limit', 'failure:other'):
        client = FakeLangfuse()
        recorder = TurnRecorder.for_live_provider(
            LangfuseTraceSink(client, content_enabled=True), submitted_message='Private message')
        recorder.finish(result_status=status, answer='Private answer')
        update = client.observations[0].updates[0]
        assert 'input' not in update and 'output' not in update


def test_root_ends_even_when_content_update_fails():
    class BrokenRoot(FakeObservation):
        def update(self, **kwargs):
            raise RuntimeError('update failed')

    class Client(FakeLangfuse):
        def start_observation(self, **kwargs):
            observation = BrokenRoot(self, kwargs)
            self.observations.append(observation)
            return observation

    client = Client()
    sink = LangfuseTraceSink(client, content_enabled=True)
    recorder = TurnRecorder.for_live_provider(sink, submitted_message='Shopper message')
    recorder.finish(result_status='completed', answer='Assistant reply')
    assert client.observations[0].ended


def test_content_capture_fails_closed_when_langfuse_ignores_requested_settings(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    env_module = ModuleType('langfuse._client.environment_variables')
    env_module.LANGFUSE_MEDIA_UPLOAD_ENABLED = 'LANGFUSE_MEDIA_UPLOAD_ENABLED'
    monkeypatch.setitem(sys.modules, 'langfuse._client.environment_variables', env_module)

    class Client:
        def __init__(self, **kwargs):
            self._resources = SimpleNamespace(
                tracer_provider=None,
                resource_manager=SimpleNamespace(_media_upload_enabled=True))

        def shutdown(self):
            pass

    monkeypatch.setitem(sys.modules, 'langfuse', SimpleNamespace(Langfuse=Client))
    monkeypatch.setenv('LANGFUSE_PUBLIC_KEY', 'pk-settings-ignored')
    monkeypatch.setenv('LANGFUSE_SECRET_KEY', 'sk-settings-ignored')
    monkeypatch.setenv('LANGFUSE_CAPTURE_CONTENT', '1')
    sink = build_trace_sink()
    assert isinstance(sink, LangfuseTraceSink)
    assert sink.content_enabled is False
    sink.close()
