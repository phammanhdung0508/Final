import re
from collections import OrderedDict
from collections.abc import Callable
from threading import Lock

from fastapi import Cookie, FastAPI, HTTPException, Request, Response

from ..archive_catalog import Archive
from .cart_authority import ProposedCartCommand
from .cart_proposals import CartProposals, OpenState
from .context import ConversationJournal
from .loop import ContextualCompletedTurn, ModelPort, run_turn
from .observability import TraceSink, TracingModel, TurnRecorder
from .shopping import ShoppingQuestion, resolve_page, shopping_reply
from .tools import ArchiveReads


def local_request(request: Request, *, cart_write: bool = False) -> None:
    host = request.headers.get('host', '')
    origins = (f'http://{host}',) if cart_write else (None, f'http://{host}')
    if (not re.fullmatch(r'(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?', host)
            or request.headers.get('origin') not in origins
            or request.headers.get('sec-fetch-site') not in (None, 'same-origin')):
        raise HTTPException(403, 'Shopping preview is local only')


def mount_shopping_preview(api: FastAPI, model: ModelPort, shelf: Archive,
                           session: Callable[[str | None, Response], str], *,
                           open_state: OpenState | None = None,
                           trace_sink: TraceSink | None = None) -> None:
    chat_path = '/api/shopping-chat'
    reads = ArchiveReads(shelf.search_for_agent, shelf.detail, shelf.reviews_for_agent, shelf.listings)
    sessions: OrderedDict[str, ConversationJournal] = OrderedDict()
    lock = Lock()
    carts = (CartProposals(shelf, open_state, trace_sink=trace_sink)
             if open_state is not None else None)
    if carts is not None:
        carts.mount(api, chat_path, lambda request: local_request(request, cart_write=True))

    @api.post(chat_path)
    def ask(payload: ShoppingQuestion, request: Request, response: Response, fretline: str | None = Cookie(None)):
        local_request(request)
        if not payload.text.strip():
            raise HTTPException(422, 'Enter a shopping question')
        sid = session(fretline, response)
        with lock:
            prior = sessions.get(sid)
        recorder = TurnRecorder(trace_sink, route='provider', intent=payload.view or 'provider',
                                model=getattr(model, '_model', None))
        turn = run_turn(payload.text, TracingModel(model, recorder), reads,
                        context=prior or ConversationJournal(), page=resolve_page(payload, shelf, storefront_order=True),
                        cart_mode='confirm' if carts else 'off', trace_tools=recorder.tool_call)
        if not isinstance(turn, ContextualCompletedTurn):
            recorder.finish(result_status=f'failure:{turn.code}', prompt=payload.text)
            raise HTTPException(502, 'The shopping assistant could not answer')
        proposed = turn.cart_command if isinstance(turn.cart_command, ProposedCartCommand) else None
        with lock:
            if sessions.get(sid) is not prior:
                recorder.finish(result_status='conflict', prompt=payload.text, answer=turn.text)
                raise HTTPException(409, 'Chat changed. Send the question again.')
            result = shopping_reply(turn, turn.compare)
            if carts is not None:
                result.update(carts.publish(sid, proposed, trace_id=recorder.trace_id))
            sessions[sid] = turn.context
            sessions.move_to_end(sid)
            if len(sessions) > 16:
                evicted, _ = sessions.popitem(last=False)
                if carts is not None:
                    carts.publish(evicted, None)
        cart_outcome = ('proposal' if result.get('cartProposal') else
                        'unavailable' if result.get('cartIssue') else
                        'none')
        recorder.finish(result_status='completed', cards_outcome=f'{len(turn.cards)}_cards',
                        compare_outcome='staged' if turn.compare is not None else 'none',
                        cart_outcome=cart_outcome, prompt=payload.text, answer=turn.text)
        return result
