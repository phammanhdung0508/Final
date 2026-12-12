import re
from time import monotonic
from dataclasses import dataclass, field
from typing import Callable, Literal, Protocol

from .cart_authority import AuthorizedCartCommand, ConversationFocus, ProposedCartCommand
from .context import (CommittedTurn, CompareNavigation, CompletedExchange, ConversationJournal,
                      JournalEntryTooLarge, PageContext, PageSelection, ProductPage, ReadObservation)
from .prompt import CONFIRM_CART_SHOPPING_PROMPT, CONTEXTUAL_SHOPPING_PROMPT, READ_ONLY_SHOPPING_PROMPT, SHOPPING_PROMPT
from .recommendations import RecommendationCatalog
from .tools import (ArchiveReads, ProductCard, SourceRecord, ToolCall, ToolCapability,
                    ToolRejected, ToolResult, TurnTools, tool_capabilities)


MAX_TOOL_BATCHES = 6
MAX_CALLS_PER_BATCH = 4
_CALL_ID = re.compile(r'[A-Za-z0-9_-]{1,64}')
_FAILURE_MESSAGES = {
    'invalid_question': 'Enter a short shopping question.',
    'model_error': 'The shopping assistant could not answer.',
    'invalid_answer': 'The shopping assistant returned an invalid answer.',
    'invalid_batch': 'The shopping assistant returned invalid tool calls.',
    'round_limit': 'The shopping assistant did not finish within the tool limit.',
    'invalid_tool': 'The shopping assistant requested an unavailable tool or invalid arguments.',
    'archive_error': 'The shopping assistant could not read the archive.',
    'context_limit': 'The shopping assistant could not keep this conversation turn.',
    'invalid_page': 'The shopping assistant could not read the page context.',
}


@dataclass(frozen=True)
class ToolBatch:
    calls: tuple[ToolCall, ...]
    _replay: bytes = field(default=b'', repr=False, compare=False)


@dataclass(frozen=True)
class FinalAnswer:
    text: str


@dataclass(frozen=True)
class ToolRound:
    calls: tuple[ToolCall, ...]
    results: tuple[ToolResult, ...]
    _replay: bytes = field(default=b'', repr=False, compare=False)


@dataclass(frozen=True)
class ModelRequest:
    instructions: str
    question: str
    tools: tuple[ToolCapability, ...]
    tool_batches: tuple[ToolRound, ...]


@dataclass(frozen=True)
class ContextualModelRequest(ModelRequest):
    history: tuple[CompletedExchange, ...]
    evidence: tuple[ReadObservation, ...]
    page: PageContext | None


class ModelPort(Protocol):
    def complete(self, request: ModelRequest) -> ToolBatch | FinalAnswer: ...


@dataclass(frozen=True)
class CompletedTurn:
    text: str
    cards: tuple[ProductCard, ...]
    sources: tuple[SourceRecord, ...]
    tool_status: tuple[str, ...]


@dataclass(frozen=True)
class ContextualCompletedTurn(CompletedTurn):
    context: ConversationJournal
    compare: CompareNavigation | None = None
    cart_command: AuthorizedCartCommand | ProposedCartCommand | None = None


@dataclass(frozen=True)
class TurnFailure:
    code: str
    message: str


def _failure(code: str) -> TurnFailure:
    return TurnFailure(code, _FAILURE_MESSAGES[code])


def _valid_text(text: str, limit: int) -> bool:
    if type(text) is not str or not 0 < len(text) <= limit or not text.strip():
        return False
    try:
        text.encode('utf-8')
    except UnicodeEncodeError:
        return False
    return True


def _batch_ids(batch: ToolBatch, used_ids: set[str]) -> set[str]:
    if type(batch.calls) is not tuple or not 1 <= len(batch.calls) <= MAX_CALLS_PER_BATCH:
        raise ToolRejected('invalid_batch')
    ids: set[str] = set()
    for call in batch.calls:
        if (type(call) is not ToolCall or type(call.name) is not str or not 1 <= len(call.name) <= 64
                or type(call.call_id) is not str or not _CALL_ID.fullmatch(call.call_id)
                or call.call_id in ids or call.call_id in used_ids):
            raise ToolRejected('invalid_batch')
        ids.add(call.call_id)
    return ids


def run_turn(question: str, model: ModelPort, archive: ArchiveReads, *, context: ConversationJournal | None = None,
             page: PageContext | None = None, focus: ConversationFocus | None = None,
             cart_mode: Literal['off', 'direct', 'confirm'] = 'direct',
             trace_tools: Callable[[str, float, str], None] | None = None,
             recommendations: RecommendationCatalog | None = None) -> CompletedTurn | TurnFailure:
    """Accept journal, page and focus only from the trusted caller, never from shopper or model input."""
    if not _valid_text(question, 2000):
        return _failure('invalid_question')
    if page is not None and type(page) not in (ProductPage, PageSelection):
        return _failure('invalid_page')
    journal = ConversationJournal() if context is None and page is not None else context
    prior_turns = journal.turns if journal is not None else ()
    history = tuple(turn.exchange for turn in prior_turns)
    evidence = tuple(observation for turn in prior_turns for observation in turn.observations)
    compare_only = isinstance(page, PageSelection) and page.view == 'compare'
    recommendation_tool = recommendations if not compare_only else None
    tools = TurnTools(archive, evidence if journal is not None else None, question=question, page=page,
                      focus=focus, cart_mode=cart_mode, recommendations=recommendation_tool,
                      excluded_recommendations=journal.shown_recommendation_ids if journal is not None else (),
                      compare_only=compare_only)
    contextual_prompt = {'direct': CONTEXTUAL_SHOPPING_PROMPT, 'confirm': CONFIRM_CART_SHOPPING_PROMPT,
                         'off': READ_ONLY_SHOPPING_PROMPT}[cart_mode]
    if compare_only:
        contextual_prompt += (
            '\nThe shopper is on Compare. For a request to choose or recommend the best fit, use only the products '
            'on this Compare page. Call get_page, then inspect details for each compared product and reviews only '
            'when they answer the shopper’s needs. Never search for, show, or recommend products outside this page. '
            'Use needs from recent conversation, choose only when returned evidence supports the choice, and otherwise '
            'say what is missing or ask one short clarifying question.'
        )
    elif recommendation_tool is not None:
        contextual_prompt += (
            '\nFor a clear recommendation request, call recommend_products. If the product type or a key choice is '
            'unclear (for example, “I need a drum” could mean a full kit or a single drum), ask one concise question '
            'before calling any tool. Carry forward needs from recent conversation; keep requirements that were not '
            'corrected, and replace only what the shopper changes. Put explicit must-have features in include_terms and '
            'explicit exclusions in exclude_terms. Put a specifically requested brand in brand, and a model or product '
            'title in query. Apply category and price filters only when explicit or unambiguous; price bounds are integer hundredths '
            '(for example, $500.00 is 50000). Leave query empty for general needs. Do not invent needs. Fretline sends '
            'resulting cards directly to the browser and never sends product IDs, scores, card facts, or tool results '
            'back to you. Do not expect tool results or make another tool call; Fretline will request a separate '
            'natural final response using only a sanitized outcome.'
        )
    tool_history: list[ToolRound] = []
    used_ids: set[str] = set()
    for round_number in range(MAX_TOOL_BATCHES + 1):
        offered = tool_capabilities(contextual=journal is not None, allow_cart=cart_mode != 'off',
                                    recommendations=recommendation_tool is not None,
                                    compare_only=compare_only) if round_number < MAX_TOOL_BATCHES else ()
        if journal is None:
            request = ModelRequest(SHOPPING_PROMPT, question, offered, tuple(tool_history))
        else:
            request = ContextualModelRequest(contextual_prompt, question, offered, tuple(tool_history), history, evidence, page)
        try:
            step = model.complete(request)
        except Exception:
            return _failure('model_error')

        if type(step) is FinalAnswer:
            if not _valid_text(step.text, 2000):
                return _failure('invalid_answer')
            result = (step.text, tuple(tools.cards), tools.cited_sources, tuple(tools.tool_status))
            if journal is None:
                return CompletedTurn(*result)
            try:
                replacement = journal.append(CommittedTurn(CompletedExchange(question, step.text),
                                                           tuple(tools.observations)))
            except JournalEntryTooLarge:
                return _failure('context_limit')
            return ContextualCompletedTurn(*result, replacement, compare=tools.compare, cart_command=tools.cart_command)
        if type(step) is not ToolBatch:
            return _failure('invalid_answer')
        if round_number == MAX_TOOL_BATCHES:
            return _failure('round_limit')
        try:
            used_ids.update(_batch_ids(step, used_ids))
            started = monotonic()
            status = 'completed'
            try:
                results = tools.run_batch(step.calls)
            except Exception:
                status = 'error'
                raise
            finally:
                if trace_tools is not None:
                    allowed = {tool.name for tool in offered}
                    for call in step.calls:
                        trace_tools(call.name if call.name in allowed else 'unknown',
                                    (monotonic() - started) * 1000, status)
            if tools.recommendation_terminal:
                if tools.recommendation_card_count == 0:
                    outcome = 'none'
                elif tools.recommendation_title_relaxed:
                    outcome = 'broader_alternatives'
                else:
                    outcome = 'matches'
                final_instructions = contextual_prompt + (
                    '\nThe local recommendation selection is complete. Its private outcome is ' + outcome + '. '
                    'Cards are rendered separately in the browser and are not present in this request. Do not mention '
                    'tools, catalogs, ranking methods, or models. Do not name or describe products, prices, specs, or '
                    'features that are not in the shopper\'s message. Respond naturally and concisely, not with a fixed '
                    'template. For matches, acknowledge the request and say the options are below. For a broad item '
                    'request such as "I need a drum", ask one short question about the key distinction, while making '
                    'clear the cards are general options and do not assume they fit unstated needs. For alternatives, '
                    'be clear these are alternatives rather than claiming an exact match. For none, naturally explain '
                    'that no new options fit the updated needs. Do not repeat cards already shown. A short suggestion '
                    'to broaden the product type, required features, or price will be appended after your response. '
                    'Do not claim the whole archive is empty.'
                )
                final_request = ContextualModelRequest(final_instructions, question, (), (), history, evidence, page)
                try:
                    final_step = model.complete(final_request)
                except Exception:
                    final_step = None
                if type(final_step) is FinalAnswer and _valid_text(final_step.text, 2000):
                    answer = final_step.text.rstrip()
                    if outcome == 'none':
                        guidance = "If you'd like, I can broaden the product type, features, or price range."
                        answer = answer[:1999 - len(guidance)].rstrip() + ' ' + guidance
                elif outcome == 'none':
                    answer = "I couldn't find a new option that fits. Would you adjust the product type, needed features, or price range?"
                elif outcome == 'broader_alternatives':
                    answer = "I couldn't find an exact match, but I've included some alternatives below."
                else:
                    answer = 'I found a few options for you below.'
                try:
                    replacement = journal.append(CommittedTurn(CompletedExchange(question, answer), ()))
                except JournalEntryTooLarge:
                    return _failure('context_limit')
                if tools.recommendation_terminal and tools.cards:
                    replacement = replacement.remember_recommendations(tuple(card.id for card in tools.cards))
                return ContextualCompletedTurn(answer, tuple(tools.cards), (), tuple(tools.tool_status), replacement)
            tool_history.append(ToolRound(step.calls, results, step._replay))
        except ToolRejected as error:
            code = error.code
            return _failure(code if type(code) is str and code in _FAILURE_MESSAGES else 'archive_error')
        except Exception:
            return _failure('archive_error')
    return _failure('round_limit')
