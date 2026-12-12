from dataclasses import replace
from http.client import HTTPException
import os
import socket

import uvicorn

from .agent.loop import CompletedTurn, ToolBatch, run_turn
from .agent.model import ChatGPTPlanModel, ModelError
from .agent.tools import ArchiveReads
from .operator_oauth import DEFAULT_REGISTRATION as REGISTRATION, DEMO_ORIGIN, eligible_models, sign_in
from .store_api import demo


QUESTION = 'Use the search_products tool to find a made-up guitar under $500, then name the result and its listed price.'
FIXTURE = {'id': 'Z000000001', 'title': 'Example Cedar Guitar', 'category': 'Guitars', 'price': 42000,
           'review_count': 0}


def synthetic_check(model):
    calls = 0
    matches = []

    class BoundedModel:
        def complete(self, request):
            nonlocal calls
            if calls == 0:
                tools = tuple(tool for tool in request.tools if tool.name == 'search_products')
                calls += 1
                reply = model.complete(replace(request, tools=tools))
                if type(reply) is not ToolBatch or len(reply.calls) != 1:
                    raise ModelError('expected_one_search')
                return reply
            if calls == 1 and matches:
                calls += 1
                return model.complete(replace(request, tools=()))
            raise ModelError('synthetic_check_limit')

    def search(_query, category, minimum, maximum):
        if (category in ('', FIXTURE['category']) and (minimum is None or minimum <= FIXTURE['price'])
                and maximum is not None and FIXTURE['price'] <= maximum <= 50000):
            matches.append(True)
            return [dict(FIXTURE)]
        return []

    def unsupported(*_):
        raise ValueError('The synthetic catalog only supports search')

    result = run_turn(QUESTION, BoundedModel(), ArchiveReads(search, unsupported, unsupported, unsupported))
    return (isinstance(result, CompletedTurn) and result.tool_status == ('search_products',)
            and FIXTURE['title'].casefold() in result.text.casefold() and '420' in result.text)


def main():
    print('Sign in to open the Fretline shopping assistant with ChatGPT listing search.', flush=True)
    print('General questions share your text and matching archived listing details with ChatGPT. Store actions stay local.', flush=True)
    try:
        if input('Open ChatGPT sign-in? [y/N] ').strip().lower() != 'y':
            raise SystemExit('No sign-in started. Use make demo-shopping-preview for scripted chat.')
        try:
            with socket.create_server(('127.0.0.1', 8766)):
                pass
        except OSError:
            raise SystemExit('Port 8766 is in use. Stop the running store before starting this mode.') from None
        try:
            session = sign_in(REGISTRATION)
            models = eligible_models(session)
        except (OSError, HTTPException):
            raise SystemExit('Could not connect to ChatGPT') from None
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        requested = os.environ.get('FRETLINE_CHATGPT_MODEL', 'gpt-5.6-luna')
        slug = next((slug for slug, _ in models if slug == requested), None)
        if slug is None:
            available = ', '.join(slug for slug, _ in models[:12]) or 'none'
            raise SystemExit(f'ChatGPT sign-in did not list {requested}. Available models: {available}. '
                             'Set FRETLINE_CHATGPT_MODEL to an eligible model and restart.')
        model = ChatGPTPlanModel(slug, session.token, reasoning_effort='medium')
        print(f'ChatGPT model: {slug} (requested reasoning effort: medium)', flush=True)
        try:
            app = demo(operator_proof=session.browser_proof, live_model=model)
        except (ValueError, OSError, HTTPException) as exc:
            raise SystemExit(str(exc)) from None
    except EOFError:
        raise SystemExit('Start the check from an interactive terminal.') from None
    print(f'Open {DEMO_ORIGIN}/ in the browser you used to sign in.', flush=True)
    uvicorn.run(app, host='127.0.0.1', port=8766)


if __name__ == '__main__':
    main()
