import json
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict
from hmac import compare_digest
from threading import Lock

from fastapi import Cookie, FastAPI, HTTPException, Request, Response

from ..archive_catalog import Archive
from ..operator_oauth import DEMO_ORIGIN, OPERATOR_COOKIE
from .cart_proposals import CartProposals, OpenState
from .context import ConversationJournal, PageSelection, ProductPage
from .local_shopping import DemoShopper, answer_local, local_intent
from .loop import ContextualCompletedTurn, ModelPort, ModelRequest, run_turn
from .model import ModelError
from .observability import TraceSink, TracingModel, TurnRecorder, intent_category
from .recommendations import RecommendationCatalog
from .shopping import ShoppingQuestion, resolve_page, shopping_reply
from .tools import ArchiveReads


class ContextualModel:
    def __init__(self, provider: ModelPort):
        self.provider = provider
        self.error: ModelError | None = None

    def complete(self, request):
        page = request.page
        if isinstance(page, ProductPage):
            page_context = {'view': 'product', 'product_id': page.product_id,
                            'title': page.fenced_title}
        elif isinstance(page, PageSelection):
            page_context = {'view': page.view, 'product_ids': page.product_ids}
        else:
            page_context = None
        question = json.dumps({
            'recent_conversation': [asdict(turn) for turn in request.history],
            'retained_catalog_evidence': [asdict(item) for item in request.evidence],
            'current_page': page_context,
            'shopper_message': request.question,
        }, ensure_ascii=False, separators=(',', ':'))
        instructions = request.instructions + (
            '\nFretline has no verified product-relationship graph. Do not infer compatibility, included '
            'accessories, or suitability from product similarity, categories, recommendation order, or titles. '
            'Use only explicit listing or review evidence. If the archive does not establish a relationship, '
            'say so and ask what the shopper wants to check next.'
        )
        try:
            return self.provider.complete(ModelRequest(instructions, question, request.tools, request.tool_batches))
        except ModelError as error:
            self.error = error
            raise


def mount_live_shopping(api: FastAPI, provider: ModelPort, shelf: Archive, proof: str, *,
                        shopper: DemoShopper | None = None,
                        signed_in: Callable[[str | None, Response], bool] | None = None,
                        session: Callable[[str | None, Response], str] | None = None,
                        open_state: OpenState | None = None,
                        trace_sink: TraceSink | None = None,
                        recommendations: RecommendationCatalog | None = None) -> None:
    chat_path = '/api/live-shopping-chat'
    reads = ArchiveReads(shelf.search_for_agent, shelf.detail, shelf.reviews_for_agent, shelf.listings)
    sessions: OrderedDict[str, ConversationJournal] = OrderedDict()
    lock = Lock()
    carts = CartProposals(shelf, open_state, trace_sink=trace_sink) if open_state is not None else None
    if carts is not None:
        carts.mount(api, chat_path, lambda request: operator_request(request))

    def operator_request(request: Request) -> None:
        if (request.headers.get('host') != '127.0.0.1:8766'
                or request.headers.get('origin') != DEMO_ORIGIN
                or request.headers.get('sec-fetch-site') not in (None, 'same-origin')
                or not compare_digest(request.cookies.get(OPERATOR_COOKIE, '').encode(), proof.encode())):
            raise HTTPException(403, 'Open the store in the browser you used to sign in.')

    @api.post(chat_path)
    def ask(payload: ShoppingQuestion, request: Request, response: Response,
            fretline: str | None = Cookie(None)):
        operator_request(request)
        if not payload.text.strip():
            raise HTTPException(400, 'Enter a shopping question.')
        sid = session(fretline, response) if session is not None else request.cookies.get(OPERATOR_COOKIE, '')
        if not sid:
            raise HTTPException(403, 'Open the store in the browser you used to sign in.')
        response.headers['Cache-Control'] = 'no-store'
        intent = local_intent(payload.text)
        if intent is not None:
            recorder = TurnRecorder(trace_sink, route='local_action', intent=intent_category(intent))
            on = (intent in ('account', 'recommendations') and shopper is not None
                  and signed_in is not None and signed_in(fretline, response))
            page = resolve_page(payload, shelf, storefront_order=True) if intent not in ('account', 'recommendations', 'unsupported') else None
            turn = answer_local(intent, payload.text, page, tuple(payload.ids), shelf, shopper, on)
            reply = shopping_reply(turn, turn.compare)
            if intent == 'product':
                reply['pageBound'] = True
            if turn.proposal is not None and (carts is None or session is None):
                reply['cartIssue'] = 'Cart changes are unavailable in this demo.'
            elif carts is not None:
                reply.update(carts.publish(sid, turn.proposal, trace_id=recorder.trace_id))
            recorder.finish(result_status='completed', cards_outcome=f'{len(turn.cards)}_cards',
                            compare_outcome='staged' if turn.compare is not None else 'none',
                            cart_outcome='proposal' if reply.get('cartProposal') else 'none')
            return reply

        if not lock.acquire(blocking=False):
            raise HTTPException(429, 'Wait for the current ChatGPT answer before sending another question.')
        recorder = TurnRecorder.for_live_provider(
            trace_sink, submitted_message=payload.text, model=getattr(provider, '_model', None))
        model = ContextualModel(provider)
        trusted_shopper = (recommendations if shopper is not None and recommendations is not None
                           and signed_in is not None and signed_in(fretline, response) else None)
        try:
            prior = sessions.get(sid, ConversationJournal())
            result = run_turn(payload.text, TracingModel(model, recorder), reads,
                              context=prior, page=resolve_page(payload, shelf), cart_mode='off',
                              trace_tools=recorder.tool_call, recommendations=trusted_shopper)
            if isinstance(result, ContextualCompletedTurn):
                sessions[sid] = result.context
                sessions.move_to_end(sid)
                while len(sessions) > 64:
                    sessions.popitem(last=False)
        finally:
            lock.release()
        if not isinstance(result, ContextualCompletedTurn):
            recorder.finish(result_status=f'failure:{result.code}')
            messages = {
                'missing_authorization': 'Your ChatGPT sign-in expired. Restart make demo to sign in again.',
                'authorization_unavailable': 'ChatGPT sign-in is unavailable. Restart make demo to sign in again.',
                'timeout': 'ChatGPT did not respond in time.',
                'transport_error': 'Could not reach ChatGPT.',
                'authorization_failed': 'ChatGPT rejected this account or model. Restart make demo to sign in again.',
                'rate_limited': 'ChatGPT is limiting requests. Wait before trying again.',
            }
            error = model.error
            code = error.code if error else result.code
            detail = messages.get(code, 'ChatGPT could not complete the shopping conversation.')
            if error and error.status is not None:
                detail = f'ChatGPT returned HTTP {error.status}.'
                if error.diagnostics:
                    detail += ' ' + '; '.join(error.diagnostics) + '.'
                else:
                    detail += ' Fretline could not complete the question.'
            raise HTTPException(502, detail)
        if carts is not None:
            carts.publish(sid, None)
        recorder.finish(result_status='completed', cards_outcome=f'{len(result.cards)}_cards',
                        compare_outcome='staged' if result.compare is not None else 'none',
                        answer=result.text)
        return shopping_reply(result, result.compare)
