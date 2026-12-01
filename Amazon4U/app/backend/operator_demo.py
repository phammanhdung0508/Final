"""Run Fretline locally using the demo operator's authorized ChatGPT plan."""
import os
import socket
from http.client import HTTPException
from pathlib import Path

import uvicorn

from .frontier_assistant import ChatGPTPlanProvider
from .operator_oauth import eligible_models, sign_in
from .store_api import demo


REGISTRATION = Path(__file__).resolve().parents[1] / 'data/.chatgpt-operator/registration.json'


def choose_model(models, requested=None):
    if not models:
        raise ValueError('No eligible models were listed for this account')
    if requested:
        if requested not in {slug for slug, _ in models}:
            raise ValueError('FRETLINE_CHATGPT_MODEL is not in the account model list')
        return requested
    for number, (_, name) in enumerate(models, start=1):
        safe_name = ''.join(char for char in name if char.isprintable())
        print(f'{number}. {safe_name}')
    choice = input('Model number: ').strip()
    if not choice.isascii() or not choice.isdecimal() or not 1 <= int(choice) <= len(models):
        raise ValueError('Choose a model from the list')
    return models[int(choice) - 1][0]


def main():
    try:
        with socket.create_server(('127.0.0.1', 8766)):
            pass
    except OSError:
        raise SystemExit('Port 8766 is in use. Stop the running Fretline demo and try again.') from None

    print('This mode is for you alone, playing the buyer. Use the same browser you sign in with.')
    print('Only your current message can be sent to OpenAI, and only when the local assistant cannot classify it.')
    try:
        consent = input('Use your ChatGPT plan for this run? [y/N] ').strip().lower()
        if consent != 'y':
            raise SystemExit('No sign-in started. Run make demo-assistant to use the local assistant.')
        print('Opening OpenAI sign-in. Return here after you authorize the demo.', flush=True)
        session = sign_in(REGISTRATION)
        model = choose_model(eligible_models(session), os.environ.get('FRETLINE_CHATGPT_MODEL'))
        if session.token() is None:
            raise ValueError('Your ChatGPT session expired before the demo started')
    except EOFError:
        raise SystemExit('Run make demo-chatgpt from an interactive terminal.') from None
    except (ValueError, OSError, HTTPException) as exc:
        detail = str(exc) if isinstance(exc, ValueError) else 'Could not complete the connection to OpenAI'
        raise SystemExit(f'{detail}. Run make demo-assistant to use the local assistant.') from None
    app = demo(assistant_provider=ChatGPTPlanProvider(model, session.token), operator_proof=session.browser_proof)
    print('Open http://127.0.0.1:8766/ in the browser you used to sign in. The session ends when this process stops.', flush=True)
    uvicorn.run(app, host='127.0.0.1', port=8766)


if __name__ == '__main__':
    main()
