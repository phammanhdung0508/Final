from __future__ import annotations

import atexit
import os
from dataclasses import dataclass
from time import monotonic
from typing import Any, Literal, Protocol
from uuid import uuid4

TraceEvent = Literal['turn_start', 'tool', 'turn', 'provider_generation', 'local_action', 'cart_confirmation', 'cart_undo']
TraceRoute = Literal['local_action', 'provider']


@dataclass(frozen=True)
class TraceContent:
    prompt: str | None = None
    answer: str | None = None


@dataclass(frozen=True)
class TurnTrace:
    trace_id: str
    event: TraceEvent
    route: TraceRoute
    intent: str
    provider_model_call_count: int = 0
    tool_batch_count: int = 0
    tool_names: tuple[str, ...] = ()
    result_status: str = 'completed'
    cards_outcome: str = 'none'
    compare_outcome: str = 'none'
    cart_outcome: str = 'none'
    latency_ms: float = 0.0
    model: str | None = None
    content: TraceContent | None = None


class TraceSink(Protocol):
    def record(self, event: TurnTrace) -> None: ...


class NoopTraceSink:
    def record(self, event: TurnTrace) -> None:
        return None


class TurnRecorder:
    def __init__(self, sink: TraceSink | None, *, route: TraceRoute, intent: str,
                 model: str | None = None, _capture_prompt: str | None = None):
        self.sink = sink or NoopTraceSink()
        self._capture_prompt = _capture_prompt
        self.trace_id = new_trace_id()
        self.route = route
        self.intent = intent
        self.model = model
        self.started = monotonic()
        self.provider_model_call_count = 0
        self.tool_batch_count = 0
        self.tool_names: list[str] = []
        self._record(TurnTrace(trace_id=self.trace_id, event='turn_start', route=route, intent=intent))

    def _record(self, event: TurnTrace) -> None:
        try:
            self.sink.record(event)
        except Exception:
            pass

    def tool_call(self, name: str, latency_ms: float, status: str) -> None:
        self._record(TurnTrace(trace_id=self.trace_id, event='tool', route=self.route,
                               intent=self.intent, tool_names=(name,), latency_ms=latency_ms,
                               result_status=status))

    def provider_call(self, *, result: Any, latency_ms: float, status: str) -> None:
        self.provider_model_call_count += 1
        from .tools import tool_capabilities
        allowed = {tool.name for tool in tool_capabilities(contextual=True, allow_cart=True,
                                                          recommendations=True)}
        names = tuple(name if isinstance(name, str) and name in allowed else 'unknown'
                      for name in (getattr(call, 'name', None) for call in getattr(result, 'calls', ())))
        self.tool_batch_count += bool(names)
        self.tool_names.extend(names)
        self._record(TurnTrace(
            trace_id=self.trace_id,
            event='provider_generation',
            route=self.route,
            intent=self.intent,
            provider_model_call_count=self.provider_model_call_count,
            tool_batch_count=self.tool_batch_count,
            tool_names=tuple(self.tool_names),
            result_status=status,
            latency_ms=latency_ms,
            model=self.model,
        ))

    @classmethod
    def for_live_provider(cls, sink: TraceSink | None, *, submitted_message: str,
                          model: str | None = None) -> TurnRecorder:
        capture_prompt = (submitted_message if isinstance(sink, LangfuseTraceSink)
                          and sink.content_enabled else None)
        return cls(sink, route='provider', intent='provider', model=model,
                   _capture_prompt=capture_prompt)

    def finish(self, *, result_status: str, cards_outcome: str = 'none',
               compare_outcome: str = 'none', cart_outcome: str = 'none',
               prompt: str | None = None, answer: str | None = None) -> None:
        common = dict(
            trace_id=self.trace_id,
            route=self.route,
            intent=self.intent,
            provider_model_call_count=self.provider_model_call_count,
            tool_batch_count=self.tool_batch_count,
            tool_names=tuple(self.tool_names),
            result_status=result_status,
            cards_outcome=cards_outcome,
            compare_outcome=compare_outcome,
            cart_outcome=cart_outcome,
            latency_ms=(monotonic() - self.started) * 1000,
            model=self.model,
        )
        if self.route == 'local_action':
            self._record(TurnTrace(event='local_action', **common))
        content = (_content(self._capture_prompt, answer, result_status)
                   if self._capture_prompt is not None and self.route == 'provider' else None)
        self._record(TurnTrace(event='turn', content=content, **common))


class TracingModel:
    def __init__(self, model: Any, recorder: TurnRecorder):
        self._model = model
        self._recorder = recorder

    def complete(self, request: Any) -> Any:
        started = monotonic()
        try:
            result = self._model.complete(request)
        except Exception:
            try:
                self._recorder.provider_call(result=(), latency_ms=(monotonic() - started) * 1000, status='error')
            except Exception:
                pass
            raise
        try:
            self._recorder.provider_call(
                result=result,
                latency_ms=(monotonic() - started) * 1000,
                status='tool_batch' if hasattr(result, 'calls') else 'answer',
            )
        except Exception:
            pass
        return result


class LangfuseTraceSink:
    def __init__(self, client: Any, *, content_enabled: bool = False,
                 tracer_provider: Any = None):
        self._client = client
        self.content_enabled = content_enabled
        self._tracer_provider = tracer_provider
        self._roots: dict[str, Any] = {}
        from threading import Lock
        self._lock = Lock()

    def record(self, event: TurnTrace) -> None:
        try:
            metadata = {
                'event': event.event, 'route': event.route, 'intent': event.intent,
                'provider_model_call_count': event.provider_model_call_count,
                'tool_batch_count': event.tool_batch_count, 'tool_names': event.tool_names,
                'result_status': event.result_status, 'cards_outcome': event.cards_outcome,
                'compare_outcome': event.compare_outcome, 'cart_outcome': event.cart_outcome,
                'latency_ms': event.latency_ms,
            }
            if event.event == 'turn_start':
                root = self._client.start_observation(
                    trace_context={'trace_id': event.trace_id},
                    name='fretline.assistant_turn', as_type='agent', metadata=metadata)
                with self._lock:
                    self._roots[event.trace_id] = root
                return
            with self._lock:
                root = self._roots.get(event.trace_id)
                if event.event == 'turn':
                    self._roots.pop(event.trace_id, None)
            if event.event == 'turn' and root is not None:
                update = {'metadata': metadata,
                          'level': 'ERROR' if event.result_status.startswith('failure:') else 'DEFAULT'}
                if self.content_enabled and event.content is not None:
                    if event.content.prompt is not None:
                        update['input'] = event.content.prompt
                    if event.content.answer is not None:
                        update['output'] = event.content.answer
                try:
                    root.update(**update)
                finally:
                    root.end()
            elif root is not None:
                observation = self._client.start_observation(
                    trace_context={'trace_id': event.trace_id, 'parent_span_id': root.id},
                    name=f'fretline.{event.event}',
                    as_type={'provider_generation': 'generation', 'tool': 'tool'}.get(event.event, 'span'),
                    metadata=metadata, model=event.model if event.event == 'provider_generation' else None,
                    level='ERROR' if event.result_status == 'error' else 'DEFAULT')
                observation.end()
            elif event.event in ('cart_confirmation', 'cart_undo'):
                observation = self._client.start_observation(
                    trace_context={'trace_id': event.trace_id}, name=f'fretline.{event.event}',
                    as_type='span', metadata=metadata)
                observation.end()
        except Exception:
            return None

    def close(self) -> None:
        try:
            self._client.shutdown()
        except Exception:
            pass
        finally:
            if self._tracer_provider is not None:
                try:
                    self._tracer_provider.shutdown()
                except Exception:
                    pass

def new_trace_id() -> str:
    return uuid4().hex


def intent_category(intent: object) -> str:
    if isinstance(intent, str):
        return intent
    return 'compare_first' if intent is not None else 'provider'


def _content(prompt: str, answer: str | None, result_status: str) -> TraceContent | None:
    if result_status == 'completed':
        return TraceContent(prompt=prompt, answer=answer)
    if result_status == 'failure:model_error':
        return TraceContent(prompt=prompt)
    return None

def build_trace_sink() -> TraceSink:
    public_key = os.environ.get('LANGFUSE_PUBLIC_KEY')
    secret_key = os.environ.get('LANGFUSE_SECRET_KEY')
    if not public_key or not secret_key:
        return NoopTraceSink()
    try:
        from langfuse import Langfuse
        from langfuse._client.environment_variables import LANGFUSE_MEDIA_UPLOAD_ENABLED
        from opentelemetry.sdk.trace import TracerProvider
        def clean(name: str, default: str | None = None) -> str | None:
            value = os.environ.get(name, default)
            if value is None:
                return None
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in '\"\'':
                return value[1:-1]
            return value

        public_key = clean('LANGFUSE_PUBLIC_KEY')
        secret_key = clean('LANGFUSE_SECRET_KEY')
        if not public_key or not secret_key:
            return NoopTraceSink()
        content_requested = os.environ.get('LANGFUSE_CAPTURE_CONTENT') == '1'
        tracer_provider = TracerProvider() if content_requested else None
        previous_media_setting = os.environ.get(LANGFUSE_MEDIA_UPLOAD_ENABLED)
        try:
            if content_requested:
                os.environ[LANGFUSE_MEDIA_UPLOAD_ENABLED] = 'false'
            client = Langfuse(public_key=public_key, secret_key=secret_key,
                              base_url=clean('LANGFUSE_BASE_URL') or clean('LANGFUSE_HOST') or 'https://cloud.langfuse.com',
                              release=clean('FRETLINE_RELEASE'),
                              **({'tracer_provider': tracer_provider} if content_requested else {}))
        finally:
            if previous_media_setting is None:
                os.environ.pop(LANGFUSE_MEDIA_UPLOAD_ENABLED, None)
            else:
                os.environ[LANGFUSE_MEDIA_UPLOAD_ENABLED] = previous_media_setting
        content_enabled = False
        if content_requested:
            resources = getattr(client, '_resources', None)
            manager = getattr(resources, 'resource_manager', None) or getattr(resources, '_resource_manager', None)
            if manager is None and hasattr(resources, 'tracer_provider'):
                manager = resources
            if manager is None:
                manager = getattr(client, '_resource_manager', None)
            client_provider = getattr(resources, 'tracer_provider', None)
            if client_provider is None and manager is not None:
                client_provider = getattr(manager, 'tracer_provider', None)
            content_enabled = (client_provider is tracer_provider
                               and getattr(manager, '_media_upload_enabled', None) is False)
        sink = LangfuseTraceSink(client, content_enabled=content_enabled,
                                 tracer_provider=tracer_provider)
        atexit.register(sink.close)
        return sink
    except Exception:
        return NoopTraceSink()
