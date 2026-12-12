import json
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.agent.live import mount_live_shopping
from backend.agent.loop import FinalAnswer, ToolBatch
from backend.agent.local_shopping import DemoShopper
from backend.agent.recommendations import RecommendationCatalog, RecommendationQuery
from backend.agent.tools import ToolCall
from backend.operator_oauth import DEMO_ORIGIN, OPERATOR_COOKIE


class Archive:
    def __init__(self):
        self.searches = 0
        self.selected = []

    def search_for_agent(self, *_):
        self.searches += 1
        return []

    def detail(self, _):
        return None

    def reviews_for_agent(self, *_):
        return []

    def listings(self, ids):
        return [{'id': asin, 'title': 'Archive title', 'category': 'Guitars',
                 'price': 10000, 'photo': None} for asin in ids]

    def page_ids(self, *_):
        return []


class Provider:
    def __init__(self):
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        if (any(tool.name == 'recommend_products' for tool in request.tools)
                and 'under 100 dollars' in request.question):
            return ToolBatch((ToolCall('recommend', 'recommend_products',
                                       {'query': 'guitar', 'minimum': 10000, 'maximum': 10000}),),
                             b'B000000001:0.987654321:Archive title')
        return FinalAnswer('A regular answer.')


def test_signed_recommendation_is_terminal_and_never_enters_provider_context():
    archive = Archive()
    signed = {'value': False}
    asin = 'B000000001'

    def select(ids, query):
        archive.selected.append((ids, query))
        return [{'id': asin, 'title': 'Archive title', 'category': 'Guitars',
                 'price': 10000, 'photo': None}]

    catalog = RecommendationCatalog((asin, 'B000000002'), select)
    provider = Provider()
    proof = 'p' * 43
    app = FastAPI()
    mount_live_shopping(app, provider, archive, proof, shopper=DemoShopper('Shopper', ()),
                        signed_in=lambda *_: signed['value'], session=lambda *_: 'session',
                        recommendations=catalog)
    client = TestClient(app, base_url=DEMO_ORIGIN)
    client.cookies.set(OPERATOR_COOKIE, proof, path='/api/live-shopping-chat')
    headers = {'origin': DEMO_ORIGIN}

    denied = client.post('/api/live-shopping-chat', headers=headers,
                         json={'text': 'recommend a guitar under 100 dollars'})
    assert denied.status_code == 200
    assert all(tool.name != 'recommend_products' for tool in provider.requests[0].tools)

    signed['value'] = True
    response = client.post('/api/live-shopping-chat', headers=headers,
                           json={'text': 'recommend a guitar under 100 dollars'})
    body = response.json()
    assert response.status_code == 200
    assert [card['id'] for card in body['cards']] == [asin]
    assert body['text'] == 'A regular answer.'
    assert body['cards'][0]['source_id'] is None
    assert body['cards'][0]['label'] == 'Recommended for you'
    assert len(provider.requests) == 3
    request = provider.requests[1]
    assert any(tool.name == 'recommend_products' for tool in request.tools)
    assert request.tool_batches == ()
    assert json.loads(request.question)['shopper_message'] == 'recommend a guitar under 100 dollars'
    outbound = json.dumps({'question': request.question, 'tools': [tool.name for tool in request.tools],
                           'batches': request.tool_batches}, default=str)
    assert all(ranked_id not in outbound for ranked_id in catalog.ranked_ids)
    assert '0.987654321' not in outbound and '10000' not in outbound and 'Archive title' not in outbound
    assert archive.selected[0][0] == catalog.ranked_ids
    assert archive.selected[0][1].minimum == archive.selected[0][1].maximum == 10000
    final_request = provider.requests[2]
    assert final_request.tools == () and final_request.tool_batches == ()
    assert 'I need a drum' in final_request.instructions
    final_question = json.loads(final_request.question)
    assert final_question['shopper_message'] == 'recommend a guitar under 100 dollars'
    final_payload = json.dumps({'question': final_request.question, 'instructions': final_request.instructions})
    assert all(ranked_id not in final_payload for ranked_id in catalog.ranked_ids)
    assert '0.987654321' not in final_payload and 'Archive title' not in final_payload

    next_turn = client.post('/api/live-shopping-chat', headers=headers,
                            json={'text': 'What about another one?'})
    assert next_turn.status_code == 200
    history_request = provider.requests[-1]
    history = json.loads(history_request.question)['recent_conversation']
    assert history[-1] == {'question': 'recommend a guitar under 100 dollars',
                           'answer': 'A regular answer.'}
    serialized = json.dumps({'question': history_request.question,
                             'tools': [tool.name for tool in history_request.tools],
                             'batches': history_request.tool_batches}, default=str)
    assert all(ranked_id not in serialized for ranked_id in catalog.ranked_ids)
    assert '0.987654321' not in serialized
    assert '10000' not in serialized
    assert 'Archive title' not in serialized


def test_recommendation_mixed_batch_has_no_sibling_effects():
    archive = Archive()
    catalog = RecommendationCatalog(('B000000001',), lambda *_: [])

    class MixedProvider:
        def complete(self, request):
            return ToolBatch((ToolCall('search', 'search_products', {'q': 'guitar'}),
                              ToolCall('recommend', 'recommend_products', {})))

    app = FastAPI()
    proof = 'p' * 43
    mount_live_shopping(app, MixedProvider(), archive, proof,
                        shopper=DemoShopper('Shopper', ()), signed_in=lambda *_: True,
                        session=lambda *_: 'session', recommendations=catalog)
    client = TestClient(app, base_url=DEMO_ORIGIN)
    client.cookies.set(OPERATOR_COOKIE, proof, path='/api/live-shopping-chat')
    response = client.post('/api/live-shopping-chat', headers={'origin': DEMO_ORIGIN},
                           json={'text': 'recommend a guitar'})
    assert response.status_code == 502
    assert archive.searches == 0
    assert archive.selected == []


def test_recommendation_requires_an_offered_contextual_capability():
    from backend.agent.loop import run_turn
    from backend.agent.tools import ArchiveReads

    selected = []
    catalog = RecommendationCatalog(('B000000001',), lambda *args: selected.append(args) or [])

    class Provider:
        def __init__(self):
            self.requests = []

        def complete(self, request):
            self.requests.append(request)
            if not request.tool_batches:
                return ToolBatch((ToolCall('recommend', 'recommend_products', {}),))
            return FinalAnswer('No recommendation tool is available.')

    provider = Provider()
    reads = ArchiveReads(lambda *_: [], lambda *_: None, lambda *_: [], lambda *_: [])
    result = run_turn('recommend a guitar', provider, reads, recommendations=catalog)
    assert result.cards == ()
    assert all(tool.name != 'recommend_products' for tool in provider.requests[0].tools)
    assert json.loads(provider.requests[1].tool_batches[0].results[0].content)['error']['code'] == 'unknown_tool'
    assert selected == []


def test_empty_local_recommendation_returns_no_match_text_and_no_cards():
    from backend.agent.context import ConversationJournal
    from backend.agent.loop import ContextualCompletedTurn, run_turn
    from backend.agent.tools import ArchiveReads

    class Provider:
        def __init__(self):
            self.requests = []

        def complete(self, request):
            self.requests.append(request)
            if request.tools:
                return ToolBatch((ToolCall('recommend', 'recommend_products', {}),))
            return FinalAnswer("I couldn't find a close match for what you have in mind.")

    provider = Provider()
    reads = ArchiveReads(lambda *_: [], lambda *_: None, lambda *_: [], lambda *_: [])
    catalog = RecommendationCatalog(('B000000001',), lambda *_: [])
    result = run_turn('recommend a guitar', provider, reads, context=ConversationJournal(),
                      recommendations=catalog)
    assert isinstance(result, ContextualCompletedTurn)
    assert result.text == "I couldn't find a close match for what you have in mind. If you'd like, I can broaden the product type, features, or price range."
    assert result.cards == ()
    assert result.context.turns[-1].observations == ()
    assert len(provider.requests) == 2
    assert provider.requests[-1].tools == () and provider.requests[-1].tool_batches == ()


def test_recommendation_fallback_relaxes_only_title_and_preserves_hard_filters():
    primary = ('B000000001',)
    kg_only = ('B000000002',)
    popularity = ('B000000003',)
    seen = []

    def select(ids, query):
        seen.append((ids, query))
        if ids == kg_only and not query.query:
            return [{'id': ids[0], 'title': 'Fallback guitar', 'price': 25000, 'category': 'Guitars', 'photo': None}]
        return []

    catalog = RecommendationCatalog(primary, select, kg_only, popularity)
    query = RecommendationQuery(query='nonexistent beginner', category='Guitars', minimum=20000, maximum=40000)
    result = catalog.choose(query)
    assert result.source == 'kg_only' and result.relaxed_title
    assert [card['id'] for card in result.cards] == [kg_only[0]]
    assert [ids for ids, _ in seen] == [primary, kg_only, popularity, kg_only]
    assert seen[-1][1].query == ''
    assert (seen[-1][1].category, seen[-1][1].minimum, seen[-1][1].maximum) == ('Guitars', 20000, 40000)


def test_full_archive_search_covers_products_outside_all_three_rankings():
    primary, kg_only, popularity = ('B000000001',), ('B000000002',), ('B000000003',)
    query = RecommendationQuery(query='Yamaha FG800', category='Guitars', maximum=50000)
    calls = []

    def select(ids, filters):
        calls.append(('ranked', ids, filters.query))
        return []

    def archive_search(filters, excluded):
        calls.append(('archive', filters.query, filters.category, filters.maximum, excluded))
        return [{'id': 'B000000004', 'title': 'Yamaha FG800', 'price': 39900,
                 'category': 'Guitars', 'photo': None}]

    result = RecommendationCatalog(primary, select, kg_only, popularity, archive_search).choose(query)
    assert result.source == 'archive_search' and not result.relaxed_title
    assert [card['id'] for card in result.cards] == ['B000000004']
    assert [call[0] for call in calls] == ['ranked', 'ranked', 'ranked', 'archive']
    assert calls[-1] == ('archive', 'Yamaha FG800', 'Guitars', 50000, ())


def test_popularity_is_used_when_kg_has_no_items_in_the_requested_category():
    primary, kg_only, popularity = ('B000000001',), ('B000000002',), ('B000000003',)

    def select(ids, query):
        if ids == popularity and query.category == 'Instrument Accessories':
            return [{'id': ids[0], 'title': 'Popular accessory', 'price': 5000,
                     'category': 'Instrument Accessories', 'photo': None}]
        return []

    result = RecommendationCatalog(primary, select, kg_only, popularity).choose(
        RecommendationQuery(category='Instrument Accessories'))
    assert result.source == 'popularity' and not result.relaxed_title
    assert [card['id'] for card in result.cards] == [popularity[0]]


def test_recommendation_filters_reject_invalid_bounds_and_limit():
    from backend.archive_catalog import CATEGORIES, OTHER

    schema = RecommendationQuery.model_json_schema()['properties']
    category_schema = schema['category']
    assert category_schema['enum'] == ['', *CATEGORIES, OTHER]
    assert 'title hint' in schema['query']['description']
    assert 'catalog brand' in schema['brand']['description']
    assert 'Explicit wanted product features' in schema['include_terms']['description']
    assert 'ruled out' in schema['exclude_terms']['description']
    assert '$500.00 is 50000' in schema['maximum']['description']
    assert RecommendationQuery.model_validate({'minimum': 0, 'maximum': 0, 'limit': 1}).minimum == 0
    for args in ({'minimum': 20, 'maximum': 10}, {'limit': 7}, {'category': 'not a category'},
                 {'include_terms': ['acoustic'], 'exclude_terms': ['Acoustic']},
                 {'include_terms': ['  ']}, {'exclude_terms': ['electronic'] * 7},
                 {'brand': ' Yamaha '}):
        try:
            RecommendationQuery.model_validate(args)
        except ValueError:
            continue
        raise AssertionError(f'accepted invalid filters {args}')


def test_followup_recommendations_carry_needs_and_exclude_previously_shown_cards():
    from backend.agent.context import ConversationJournal
    from backend.agent.loop import ContextualCompletedTurn, run_turn
    from backend.agent.tools import ArchiveReads

    ids = ('B000000001', 'B000000002')
    selected = []

    def select(ranked_ids, query):
        selected.append((ranked_ids, query))
        if query.include_terms != ['acoustic']:
            return []
        return [{'id': asin, 'title': f'Acoustic drum {asin[-1]}', 'price': 20000,
                 'category': 'Drums & Percussion', 'photo': None} for asin in ranked_ids[:query.limit]]

    catalog = RecommendationCatalog(ids, select)
    reads = ArchiveReads(lambda *_: [], lambda *_: None, lambda *_: [], lambda *_: [])

    class Provider:
        def __init__(self):
            self.requests = []

        def complete(self, request):
            self.requests.append(request)
            if any(tool.name == 'recommend_products' for tool in request.tools):
                return ToolBatch((ToolCall('recommend', 'recommend_products', {
                    'category': 'Drums & Percussion', 'include_terms': ['acoustic'], 'limit': 1,
                }),))
            if 'private outcome is none' in request.instructions:
                return FinalAnswer('I could not find any new options that fit those needs.')
            return FinalAnswer('I found another option below.')

    first_provider = Provider()
    first = run_turn('I need an acoustic drum kit', first_provider, reads,
                     context=ConversationJournal(), recommendations=catalog)
    assert isinstance(first, ContextualCompletedTurn)
    assert [card.id for card in first.cards] == [ids[0]]
    assert first.context.shown_recommendation_ids == (ids[0],)

    second_provider = Provider()
    second = run_turn('Not that one; I need an acoustic drum kit', second_provider, reads,
                      context=first.context, recommendations=catalog)
    assert isinstance(second, ContextualCompletedTurn)
    assert [card.id for card in second.cards] == [ids[1]]
    assert second.context.shown_recommendation_ids == ids
    assert selected[-1][0] == (ids[1],)
    assert selected[-1][1].include_terms == ['acoustic']
    serialized = json.dumps({'history': second_provider.requests[0].history,
                             'question': second_provider.requests[0].question}, default=str)
    assert all(asin not in serialized for asin in ids)

    third_provider = Provider()
    third = run_turn('Still not right; show me another acoustic drum kit', third_provider, reads,
                     context=second.context, recommendations=catalog)
    assert isinstance(third, ContextualCompletedTurn)
    assert third.cards == ()
    assert third.context.shown_recommendation_ids == ids
    assert 'new options' in third.text.lower()


def test_broad_recommendation_can_ask_before_selecting_cards():
    from backend.agent.context import ConversationJournal
    from backend.agent.loop import ContextualCompletedTurn, run_turn
    from backend.agent.tools import ArchiveReads

    selected = []
    catalog = RecommendationCatalog(('B000000001',), lambda *args: selected.append(args) or [])
    reads = ArchiveReads(lambda *_: [], lambda *_: None, lambda *_: [], lambda *_: [])

    class Provider:
        def __init__(self):
            self.requests = []

        def complete(self, request):
            self.requests.append(request)
            return FinalAnswer('Are you looking for a full kit or a single drum?')

    provider = Provider()
    result = run_turn('I need a drum', provider, reads, context=ConversationJournal(), recommendations=catalog)
    assert isinstance(result, ContextualCompletedTurn)
    assert result.cards == ()
    assert result.text == 'Are you looking for a full kit or a single drum?'
    assert len(provider.requests) == 1
    assert any(tool.name == 'recommend_products' for tool in provider.requests[0].tools)
    assert selected == []


def test_compare_page_recommendation_is_limited_to_compared_products():
    from backend.agent.context import ConversationJournal, PageSelection
    from backend.agent.loop import ContextualCompletedTurn, run_turn
    from backend.agent.tools import ArchiveReads

    compared = ('B000000001', 'B000000002')
    catalog_calls = []
    catalog = RecommendationCatalog(('B000000003',), lambda *args: catalog_calls.append(args) or [])
    listings = lambda ids: [{'id': asin, 'title': f'Drum listing {asin[-1]}', 'price': 10000,
                             'category': 'Drums & Percussion', 'photo': None} for asin in ids]
    details = lambda asin: {'id': asin, 'title': f'Drum listing {asin[-1]}', 'price': 10000,
                            'category': 'Drums & Percussion', 'description': [], 'features': [],
                            'specs': {}, 'histogram': {star: 0 for star in range(1, 6)}}
    reads = ArchiveReads(lambda *_: [], details, lambda *_: [], listings)

    class Provider:
        def __init__(self):
            self.requests = []

        def complete(self, request):
            self.requests.append(request)
            names = {tool.name for tool in request.tools}
            assert 'recommend_products' not in names and 'search_products' not in names
            assert 'show_products' not in names and 'get_page' in names
            if not request.tool_batches:
                return ToolBatch((ToolCall('page', 'get_page', {}),))
            if not any(result.name == 'get_product_details'
                       for round_ in request.tool_batches for result in round_.results):
                return ToolBatch(tuple(ToolCall(f'detail{index}', 'get_product_details', {'id': asin})
                                       for index, asin in enumerate(compared)))
            return FinalAnswer('Of the compared drums, the first best fits the acoustic request based on the details.')

    provider = Provider()
    result = run_turn('Which of these drums best fits my acoustic needs?', provider, reads,
                      context=ConversationJournal(), page=PageSelection('compare', compared),
                      recommendations=catalog)
    assert isinstance(result, ContextualCompletedTurn)
    assert result.cards == ()
    assert catalog_calls == []
    assert [tool.name for tool in provider.requests[0].tools] == [
        'get_page', 'get_product_details', 'get_reviews']
    assert all(asin not in json.dumps(provider.requests[0].tools, default=str) for asin in ('B000000003',))
    assert json.loads(provider.requests[1].tool_batches[-1].results[0].content)['view'] == 'compare'
    assert result.text.startswith('Of the compared drums')
