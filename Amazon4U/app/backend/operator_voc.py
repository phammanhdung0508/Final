from http.client import HTTPException
import os
import socket

import uvicorn

from .agent.model import ChatGPTPlanModel
from .operator_oauth import DEFAULT_REGISTRATION, eligible_models, sign_in
from .store_api import demo


DEFAULT_PORT = 8765


def _port() -> int:
    raw = os.environ.get('FRETLINE_VOC_PORT', str(DEFAULT_PORT))
    try:
        value = int(raw)
    except ValueError:
        raise SystemExit('FRETLINE_VOC_PORT must be a local TCP port.') from None
    if not 1024 <= value <= 65535:
        raise SystemExit('FRETLINE_VOC_PORT must be between 1024 and 65535.')
    return value


def main():
    port = _port()
    start_page = os.environ.get('FRETLINE_VOC_START_PAGE', 'login')
    if start_page not in {'login', 'preferences', 'shoppers'}:
        raise SystemExit('FRETLINE_VOC_START_PAGE must be login, preferences, or shoppers.')
    return_page = f'&voc_return_page={start_page}' if start_page in {'preferences', 'shoppers'} else ''
    return_url = f'http://127.0.0.1:{port}/?view=voc-login{return_page}'
    print('Ask VOC is read-only. Staff questions, dashboard context, retrieved review excerpts, metrics, and graph facts are sent to ChatGPT.', flush=True)
    try:
        if input('Sign in and start Ask VOC? [y/N] ').strip().lower() != 'y':
            app = demo()
            print('Starting the local dashboard without Ask VOC.', flush=True)
            print(f'Open {return_url} in your browser.', flush=True)
            uvicorn.run(app, host='127.0.0.1', port=port)
            return
        try:
            with socket.create_server(('127.0.0.1', port)):
                pass
        except OSError:
            raise SystemExit(f'Port {port} is in use. Stop the running app before starting Ask VOC.') from None
        try:
            session = sign_in(DEFAULT_REGISTRATION, return_url=return_url, cookie_path=None)
            models = eligible_models(session)
        except (OSError, HTTPException):
            raise SystemExit('Could not connect to ChatGPT.') from None
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        requested = os.environ.get('FRETLINE_CHATGPT_MODEL') or 'gpt-5.6-luna'
        slug = next((slug for slug, _ in models if slug == requested), None)
        if slug is None:
            available = ', '.join(slug for slug, _ in models[:12]) or 'none'
            raise SystemExit(f'ChatGPT sign-in did not list {requested}. Available models: {available}. '
                             'Set FRETLINE_CHATGPT_MODEL to an eligible model and restart.')
        model = ChatGPTPlanModel(slug, session.token, reasoning_effort='medium')
        print(f'ChatGPT model: {slug} (requested reasoning effort: medium)', flush=True)
        try:
            app = demo(voc_model=model)
        except (ValueError, OSError, HTTPException) as exc:
            raise SystemExit(str(exc)) from None
    except EOFError:
        raise SystemExit('Start Ask VOC from an interactive terminal.') from None
    print(f'Open {return_url} in the browser you used to sign in.', flush=True)
    uvicorn.run(app, host='127.0.0.1', port=port)


if __name__ == '__main__':
    main()
