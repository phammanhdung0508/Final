from contextlib import nullcontext

import pytest

from backend import operator_voc
from backend.operator_oauth import OperatorSession


def test_voc_launcher_can_run_local_dashboard_without_chatgpt(monkeypatch):
    monkeypatch.delenv('FRETLINE_VOC_PORT', raising=False)
    monkeypatch.delenv('FRETLINE_VOC_START_PAGE', raising=False)
    monkeypatch.setattr('builtins.input', lambda _: 'n')
    monkeypatch.setattr(operator_voc, 'sign_in', lambda *_args, **_kwargs: pytest.fail('No sign-in after decline'))
    offline_app = object()
    launched = []
    monkeypatch.setattr(operator_voc, 'demo', lambda **kwargs: offline_app if not kwargs else pytest.fail('Offline mode must not configure a model'))
    monkeypatch.setattr(operator_voc.uvicorn, 'run', lambda *args, **kwargs: launched.append((args, kwargs)))

    operator_voc.main()

    assert launched == [((offline_app,), {'host': '127.0.0.1', 'port': 8765})]


@pytest.mark.parametrize('start_page', ['preferences', 'shoppers'])
def test_voc_launcher_uses_existing_chatgpt_model_without_shopping_agent(monkeypatch, start_page):
    proof = 'p' * 43
    session = OperatorSession('fake-token', 4_000_000_000, proof)
    monkeypatch.setattr('builtins.input', lambda _: 'y')
    monkeypatch.delenv('FRETLINE_VOC_PORT', raising=False)
    monkeypatch.setenv('FRETLINE_CHATGPT_MODEL', '')
    monkeypatch.setenv('FRETLINE_VOC_START_PAGE', start_page)
    monkeypatch.setattr(operator_voc.socket, 'create_server', lambda *_: nullcontext())

    def sign_in(registration, **kwargs):
        assert registration == operator_voc.DEFAULT_REGISTRATION
        assert kwargs == {'return_url': f'http://127.0.0.1:8765/?view=voc-login&voc_return_page={start_page}',
                          'cookie_path': None}
        return session

    monkeypatch.setattr(operator_voc, 'sign_in', sign_in)
    monkeypatch.setattr(operator_voc, 'eligible_models', lambda _: [('gpt-5.6-luna', 'Luna')])
    app = object()

    def create(**kwargs):
        assert set(kwargs) == {'voc_model'}
        assert kwargs['voc_model']._model == 'gpt-5.6-luna'
        assert kwargs['voc_model']._reasoning_effort == 'medium'
        return app

    monkeypatch.setattr(operator_voc, 'demo', create)
    launched = []
    monkeypatch.setattr(operator_voc.uvicorn, 'run', lambda *args, **kwargs: launched.append((args, kwargs)))

    operator_voc.main()

    assert launched == [((app,), {'host': '127.0.0.1', 'port': 8765})]
