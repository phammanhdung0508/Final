"""Interpret unresolved shopping requests through an authorized ChatGPT-plan session."""
import json
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from http.client import HTTPException, HTTPSConnection

from .shop_assistant import Decision, LocalDemoProvider, SPEC_TOPICS, UNVERIFIED_TOPICS, buyer_positions


TOPICS = ('pickups', 'price', 'setup', 'tuning', 'beginner', 'reviews', 'overview', *SPEC_TOPICS)
INSTRUCTIONS = (
    'Classify this single shopping message. Return only a JSON object with no markdown. '
    'For product listing or review questions, return {"intent":"evidence","topic":"..."} '
    f'using one of these topics: {", ".join(TOPICS)}. '
    'For an explicit request to change shopping filters, return {"intent":"filters"}. '
    'For anything else return {"intent":"unknown"}. '
    'Do not answer the question, infer compatibility or stock, choose products or positions, or emit actions.'
)
MAX_STREAM_BYTES = 64 * 1024
MAX_TEXT_CHARS = 1024
IO_TIMEOUT_SECONDS = 10
STREAM_SECONDS = 25


def _output_text(response) -> str:
    if response.status != 200:
        raise ValueError('ChatGPT plan request failed')
    remaining = MAX_STREAM_BYTES
    deadline = time.monotonic() + STREAM_SECONDS
    chunks = []
    length = 0
    while remaining and time.monotonic() < deadline:
        line = response.readline(remaining + 1)
        remaining -= len(line)
        if not line or remaining < 0:
            break
        if not line.startswith(b'data:'):
            continue
        data = line[5:].strip()
        if data == b'[DONE]':
            break
        event = json.loads(data)
        if not isinstance(event, dict):
            raise ValueError('Invalid stream event')
        kind = event.get('type')
        if not isinstance(kind, str):
            raise ValueError('Invalid stream event type')
        if kind == 'response.output_text.delta':
            delta = event.get('delta')
            if not isinstance(delta, str) or length + len(delta) > MAX_TEXT_CHARS:
                raise ValueError('Invalid intent output')
            chunks.append(delta)
            length += len(delta)
        elif kind == 'response.completed':
            return ''.join(chunks)
        elif kind in {'error', 'response.failed', 'response.incomplete', 'response.refusal.delta'}:
            break
    raise ValueError('ChatGPT plan stream did not complete')


def _interpret(output: str, text: str) -> Decision:
    output = output.strip()
    if output.startswith('```json\n') and output.endswith('```'):
        output = output[8:-3].strip()
    result = json.loads(output)
    if result == {'intent': 'filters'}:
        return Decision('filters')
    if (isinstance(result, dict) and set(result) == {'intent', 'topic'}
            and result['intent'] == 'evidence' and result['topic'] in TOPICS):
        return Decision('evidence', result['topic'], buyer_positions(text))
    if result == {'intent': 'unknown'}:
        return Decision('unknown')
    raise ValueError('Unexpected ChatGPT intent output')


class ChatGPTPlanProvider:
    def __init__(self, model: str, access_token: Callable[[], str | None]):
        self.model = model
        self.access_token = access_token
        self.local = LocalDemoProvider()

    def decide(self, text: str) -> Decision:
        fallback = self.local.decide(text)
        if fallback.intent != 'unknown' or UNVERIFIED_TOPICS.search(text) or not self.model:
            return fallback
        try:
            token = self.access_token()
            if not token:
                return replace(fallback, interpretation='chatgpt_unavailable')
            body = json.dumps({'model':self.model, 'instructions':INSTRUCTIONS,
                               'input':[{'role':'user','content':text}], 'stream':True, 'store':False})
            headers = {'Authorization':f'Bearer {token}', 'Content-Type':'application/json',
                       'Accept':'text/event-stream'}
            with closing(HTTPSConnection('api.openai.com', timeout=IO_TIMEOUT_SECONDS)) as connection:
                connection.request('POST', '/v1/responses', body, headers)
                with closing(connection.getresponse()) as response:
                    return replace(_interpret(_output_text(response), text), interpretation='chatgpt')
        except (OSError, HTTPException, ValueError):
            return replace(fallback, interpretation='chatgpt_unavailable')
