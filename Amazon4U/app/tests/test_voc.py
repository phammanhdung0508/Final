import gzip
import hashlib
import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from backend.store_api import create_app
from backend.store_rules import RANK_COLUMNS
from backend.voc.analytics import DateWindow, TopicCounts, compare_share, previous_window, rank_issues
from backend.voc.ingest import ingest_reviews


STAFF_KEY = 'voc-test-staff-key-with-at-least-32-characters'
CURRENT_DAYS = ('2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05', '2024-01-06', '2024-01-07')
PREVIOUS_DAYS = ('2023-12-22', '2023-12-23', '2023-12-24', '2023-12-25', '2023-12-26', '2023-12-27')


def timestamp(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp() * 1000)


def source_records():
    rows = []
    current_ratings = (2, 2, 4, 4, 5, 1)
    previous_ratings = (1, 4, 4, 5, 5, 5)
    for index, (day, rating) in enumerate(zip(CURRENT_DAYS, current_ratings)):
        rows.append({
            'user_id': f'user-{index}', 'parent_asin': 'A000000001', 'rating': rating,
            'title': f'Current setup review {index}',
            'text': 'The setup instructions were unclear and the manual was hard to follow.',
            'timestamp': timestamp(day), 'verified_purchase': index % 2 == 0, 'helpful_vote': index,
        })
    for index, (day, rating) in enumerate(zip(PREVIOUS_DAYS, previous_ratings)):
        rows.append({
            'user_id': f'old-{index}', 'parent_asin': 'A000000001', 'rating': rating,
            'title': f'Previous setup review {index}', 'text': 'Setup instructions were easy to follow.',
            'timestamp': timestamp(day), 'verified_purchase': True, 'helpful_vote': 10 - index,
        })
    rows.extend([
        {'user_id': 'sound', 'parent_asin': 'B000000002', 'rating': 5, 'title': 'Good sound',
         'text': 'The sound quality is clear.', 'timestamp': timestamp('2024-01-08'),
         'verified_purchase': True, 'helpful_vote': 3},
        {'user_id': 'parts', 'parent_asin': 'B000000002', 'rating': 1, 'title': 'Missing parts',
         'text': 'The package arrived with missing parts.', 'timestamp': timestamp('2024-01-09'),
         'verified_purchase': False, 'helpful_vote': 8},
    ])
    return rows


def seed_voc(tmp_path, *, limit=None):
    source = tmp_path / 'reviews'
    source.mkdir()
    review_path = source / 'reviews.jsonl.gz'
    rows = source_records()
    with gzip.open(review_path, 'wt', encoding='utf-8') as output:
        for row in rows:
            output.write(json.dumps(row) + '\n')
    (source / 'manifest.json').write_text(json.dumps({'source_revision': 'fixture-v1'}), encoding='utf-8')
    (source / 'products.json').write_text(json.dumps({
        'A000000001': 'electric_guitars', 'B000000002': 'electric_guitars',
    }), encoding='utf-8')
    metadata = tmp_path / 'metadata.parquet'
    pq.write_table(pa.Table.from_pylist([
        {'parent_asin': 'A000000001', 'title': 'Alder Electric Guitar'},
        {'parent_asin': 'B000000002', 'title': 'Birch Practice Amp'},
    ]), metadata)
    database = tmp_path / 'voc.sqlite'
    result = ingest_reviews(source, [metadata], database, limit=limit)
    return database, result, len(rows)


def fake_catalog(tmp_path):
    path = tmp_path / 'catalog.sqlite'
    rules = Path(__file__).resolve().parents[1] / 'backend' / 'store_rules.py'
    rules_hash = hashlib.sha256(rules.read_bytes()).hexdigest()
    definitions = {
        'parent_asin': 'TEXT', 'popularity_count': 'INTEGER', 'eligible': 'INTEGER', 'setup_total': 'INTEGER',
        'hand': 'TEXT', 'brand': 'TEXT', 'amp': 'INTEGER', 'cable': 'INTEGER',
    }
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE metadata (name TEXT, value TEXT)')
        db.execute('INSERT INTO metadata VALUES (?, ?)', ('rulesVersion', json.dumps(rules_hash)))
        db.execute(f"CREATE TABLE rank_inputs ({', '.join(f'{name} {definitions[name]}' for name in RANK_COLUMNS)})")
        db.execute('INSERT INTO rank_inputs VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                   ('A000000001', 0, 1, 100, 'right', 'Fretline', 0, 0))
    return path


def staffed_client(tmp_path, database, *, preferences_artifact=None):
    app = create_app(fake_catalog(tmp_path), tmp_path / 'state.sqlite',
                     voc_database=database, voc_staff_key=STAFF_KEY,
                     voc_preferences_artifact=preferences_artifact)
    client = TestClient(app)
    assert client.post('/api/voc/login', json={'password': STAFF_KEY}).status_code == 200
    return client


def preference_artifact():
    return {
        'schema_version': 1,
        'generated_at_utc': '2026-12-11T03:00:00Z',
        'prediction_timestamp_ms': 1700000000000,
        'disclaimer': 'Estimate only; not an observed rating or future forecast.',
        'recommendation_provenance': {
            'source_name': 'Fretline saved recommendations (home-picks v3)',
            'source_sha256': 'a' * 64, 'run19_report_sha256': 'b' * 64,
            'run_id': 'run-19', 'model_id': 'KG+GNN', 'model_sha256': 'c' * 64,
        },
        'rating_model_provenance': {
            'model_id': 'rating_lstm', 'training_run_id': 'kaggle-20261211T031742Z-c77f6c6f',
            'loss': 'MSE', 'checkpoint_sha256': 'd' * 64, 'seed': 3407, 'epoch': 1,
            'selection_metric': 'validation_rmse', 'selection_value': 1.017102420290848,
        },
        'history_provenance': {
            'source_name': 'Musical Instruments training split', 'source_sha256': 'e' * 64,
            'history_sha256': 'f' * 64, 'model_context_sha256': '1' * 64,
            'event_count': 286, 'events_used': 50, 'latest_history_timestamp_ms': 1500000000000,
        },
        'supported_product_count': 7,
        'unsupported_product_count': 1,
        'predictions': [
            {'rank': 1, 'product_id': 'A000000001', 'product_title': 'Alder Electric Guitar',
             'status': 'available', 'estimated_rating': 4.25},
            {'rank': 2, 'product_id': 'B000000002', 'product_title': 'Birch Practice Amp',
             'status': 'unavailable', 'estimated_rating': None, 'unavailable_reason': 'unsupported_product'},
            *[{'rank': rank, 'product_id': f'{letter}00000000{rank}', 'product_title': f'Instrument {rank}',
               'status': 'available', 'estimated_rating': 3.5}
              for rank, letter in enumerate('CDEFGH', start=3)],
        ],
    }


def test_voc_database_cannot_alias_catalog_or_shopper_state(tmp_path):
    catalog = fake_catalog(tmp_path)
    state = tmp_path / 'state.sqlite'
    for shared_path in (catalog, state):
        with pytest.raises(ValueError, match='separate SQLite database'):
            create_app(catalog, state, voc_database=shared_path)


def test_previous_period_has_equal_inclusive_length():
    current = DateWindow(date(2024, 1, 1), date(2024, 1, 10))
    assert previous_window(current) == DateWindow(date(2023, 12, 22), date(2023, 12, 31))


def test_low_rating_share_has_no_change_without_samples_in_either_period():
    current_empty = compare_share(0, 0.2, 0, 0, 2, 10)
    previous_empty = compare_share(0.2, 0, 10, 2, 0, 0)
    assert current_empty['value'] is None and current_empty['delta_percentage_points'] is None
    assert previous_empty['previous'] is None and previous_empty['delta_percentage_points'] is None


def test_issue_rank_uses_low_rating_share_and_hides_small_topics():
    current = [
        TopicCounts('setup', 'Setup instructions', 10, 4),
        TopicCounts('sound', 'Sound quality', 4, 3),
        TopicCounts('value', 'Price and value', 8, 4),
    ]
    previous = [
        TopicCounts('setup', 'Setup instructions', 10, 1),
        TopicCounts('sound', 'Sound quality', 10, 1),
        TopicCounts('value', 'Price and value', 10, 5),
    ]
    issues = rank_issues(current, previous, minimum_count=5)
    assert [issue.topic_id for issue in issues] == ['setup']
    assert issues[0].current.low_share == 0.4
    assert issues[0].previous.low_share == 0.1
    assert issues[0].delta_percentage_points == 30.0


def test_ingestion_is_repeatable_and_keeps_keyword_evidence(tmp_path):
    database, first, expected_total = seed_voc(tmp_path, limit=3)
    assert first.records_processed == 3
    assert first.database_rows == 3
    _, second, _ = seed_voc_again(tmp_path, database, limit=3)
    assert second.records_processed == 3
    assert second.database_rows == first.database_rows
    with sqlite3.connect(database) as db:
        feedback = db.execute('SELECT source, product_id, product_title, rating, title, text, verified, helpful_votes '
                              'FROM voc_feedback ORDER BY created_at_ms LIMIT 1').fetchone()
        matches = db.execute('SELECT topic_id, rule_id, matched_term FROM voc_topic_matches '
                             'WHERE feedback_id=(SELECT id FROM voc_feedback ORDER BY created_at_ms LIMIT 1) '
                             'ORDER BY matched_term').fetchall()
        total = db.execute('SELECT count(*) FROM voc_feedback').fetchone()[0]
    assert feedback[0:4] == ('amazon_review', 'A000000001', 'Alder Electric Guitar', 2)
    assert feedback[4] == 'Current setup review 0' and 'instructions' in feedback[5]
    assert feedback[6:] == (1, 0)
    assert matches == [('setup_instructions', 'setup_or_assembly', 'instructions'),
                       ('setup_instructions', 'setup_or_assembly', 'manual'),
                       ('setup_instructions', 'setup_or_assembly', 'setup')]
    assert total == 3 < expected_total


def seed_voc_again(tmp_path, database, *, limit=None):
    source = tmp_path / 'reviews'
    metadata = tmp_path / 'metadata.parquet'
    result = ingest_reviews(source, [metadata], database, limit=limit)
    return database, result, len(source_records())


def test_staff_api_filters_and_paginates_the_same_records(tmp_path):
    database, _, _ = seed_voc(tmp_path)
    client = TestClient(create_app(fake_catalog(tmp_path), tmp_path / 'state.sqlite',
                                   voc_database=database, voc_staff_key=STAFF_KEY))
    assert client.get('/api/voc/session').json() == {'is_staff': False}
    for endpoint in ('overview', 'trend', 'topic-summary', 'issues', 'products', 'feedback', 'options'):
        assert client.get(f'/api/voc/{endpoint}').status_code == 403
    assert client.get('/api/voc/products/A000000001/investigation').status_code == 403
    assert client.post('/api/voc/login', json={'password': 'wrong'}).status_code == 403
    login = client.post('/api/voc/login', json={'password': STAFF_KEY})
    assert login.status_code == 200
    assert login.cookies.get('fretline_voc_staff')
    assert 'httponly' in login.headers['set-cookie'].lower()
    assert client.get('/api/voc/session').json() == {'is_staff': True}
    filters = {
        'date_from': '2024-01-01', 'date_to': '2024-01-10', 'source': 'amazon_review',
        'topic': 'setup_instructions', 'product_id': 'A000000001', 'rating': [2],
        'verified': 'true', 'q': 'instructions',
    }
    overview = client.get('/api/voc/overview', params=filters)
    assert overview.status_code == 200
    assert overview.json()['metrics']['volume']['value'] == 1
    assert overview.json()['metrics']['volume']['sample_size'] == 1
    feedback = client.get('/api/voc/feedback', params=filters | {'page': 1, 'page_size': 1})
    assert feedback.status_code == 200
    result = feedback.json()
    assert result['total'] == 1 and result['page'] == 1 and result['pages'] == 1
    assert result['items'][0]['product_title'] == 'Alder Electric Guitar'
    assert result['items'][0]['created_at'].endswith('+00:00')
    assert result['items'][0]['matched_topics'][0]['rule_id'] == 'setup_or_assembly'
    assert {'instructions', 'manual', 'setup'} <= {m['matched_term'] for m in result['items'][0]['matched_topics']}
    assert client.get('/api/voc/feedback', params={'rating': 6}).status_code == 422
    assert client.get('/api/voc/overview', params={'date_from': '2024-01-10', 'date_to': '2024-01-01'}).status_code == 422


def test_recommendation_preferences_are_staff_only_read_only_and_filter_independent(tmp_path):
    database, _, _ = seed_voc(tmp_path)
    artifact_path = tmp_path / 'recommendation-preferences-v1.json'
    artifact_path.write_text(json.dumps(preference_artifact()), encoding='utf-8')
    app = create_app(fake_catalog(tmp_path), tmp_path / 'state.sqlite', voc_database=database,
                     voc_staff_key=STAFF_KEY, voc_preferences_artifact=artifact_path)
    client = TestClient(app)
    endpoint = '/api/voc/recommendation-preferences'
    unauthorized = client.get(endpoint)
    assert unauthorized.status_code == 403
    assert unauthorized.headers['cache-control'] == 'no-store'
    assert client.post('/api/voc/login', json={'password': STAFF_KEY}).status_code == 200

    with sqlite3.connect(database) as db:
        before = tuple(db.execute('SELECT (SELECT count(*) FROM voc_feedback), '
                                  '(SELECT count(*) FROM voc_topic_matches)').fetchone())
    filters = {'date_from': '2024-01-01', 'date_to': '2024-01-10', 'source': 'amazon_review',
               'topic': 'setup_instructions', 'rating': [2], 'verified': 'true', 'q': 'manual'}
    first = client.get(endpoint, params=filters)
    second = client.get(endpoint)
    assert first.status_code == second.status_code == 200
    assert first.headers['cache-control'] == 'no-store'
    assert first.json() == second.json()
    payload = first.json()
    assert [item['rank'] for item in payload['predictions']] == list(range(1, 9))
    assert payload['supported_product_count'] == 7 and payload['unsupported_product_count'] == 1
    assert payload['predictions'][0]['voc_coverage'] == 'covered'
    assert payload['predictions'][1]['voc_coverage'] == 'covered'
    assert payload['predictions'][2]['voc_coverage'] == 'no_coverage'
    assert payload['predictions'][1]['estimated_rating'] is None
    serialized = json.dumps(payload).lower()
    assert 'user_id' not in serialized and 'fretline-voc' not in serialized
    assert 'history' not in payload and all('parent_asin' not in item for item in payload['predictions'])
    assert set(payload['history_provenance']) == {
        'source_name', 'source_sha256', 'history_sha256', 'model_context_sha256',
        'event_count', 'events_used', 'latest_history_timestamp_ms',
    }
    with sqlite3.connect(database) as db:
        after = tuple(db.execute('SELECT (SELECT count(*) FROM voc_feedback), '
                                 '(SELECT count(*) FROM voc_topic_matches)').fetchone())
    assert after == before


def test_recommendation_preferences_missing_or_invalid_artifact_fails_safely(tmp_path):
    database, _, _ = seed_voc(tmp_path)
    artifact_path = tmp_path / 'missing-preferences.json'
    client = staffed_client(tmp_path, database, preferences_artifact=artifact_path)
    missing = client.get('/api/voc/recommendation-preferences')
    assert missing.status_code == 503
    assert missing.headers['cache-control'] == 'no-store'
    assert 'missing-preferences' not in missing.text
    assert client.get('/api/voc/overview').status_code == 200

    artifact_path.write_text(json.dumps({'schema_version': 1, 'user_id': 'must-not-escape'}), encoding='utf-8')
    invalid = client.get('/api/voc/recommendation-preferences')
    assert invalid.status_code == 503
    assert invalid.headers['cache-control'] == 'no-store'
    assert 'must-not-escape' not in invalid.text
    assert client.get('/api/voc/overview').status_code == 200


def test_customer_directory_is_staff_only_paginated_anonymous_and_read_only(tmp_path):
    database, _, _ = seed_voc(tmp_path)
    artifact_path = tmp_path / 'customer-profiles-v1.json'
    artifact_path.write_text(json.dumps({
        'schema_version': 1,
        'generated_at_utc': '2026-12-11T03:00:00Z',
        'provenance': {
            'training_source_name': 'Musical Instruments 5-core last_out training split',
            'training_source_sha256': 'a' * 64,
            'test_population_source_name': 'Musical Instruments 5-core last_out test profile membership',
            'test_population_sha256': 'b' * 64,
            'test_profile_count': 2,
        },
        'profiles': [
            {'profile_ref': 'a' * 16, 'recorded_rating_events': 2, 'latest_history_timestamp_ms': 200,
             'rating_counts': {'1': 0, '2': 1, '3': 0, '4': 0, '5': 1}, 'recommendations_available': False},
            {'profile_ref': 'b' * 16, 'recorded_rating_events': 3, 'latest_history_timestamp_ms': 300,
             'rating_counts': {'1': 0, '2': 0, '3': 1, '4': 1, '5': 1}, 'recommendations_available': True},
        ],
    }), encoding='utf-8')
    app = create_app(fake_catalog(tmp_path), tmp_path / 'state.sqlite', voc_database=database,
                     voc_staff_key=STAFF_KEY, voc_customer_profiles_artifact=artifact_path)
    client = TestClient(app)
    endpoint = '/api/voc/customers'
    denied = client.get(endpoint)
    assert denied.status_code == 403 and denied.headers['cache-control'] == 'no-store'
    history_denied = client.get(endpoint + '/' + 'a' * 16 + '/rating-history')
    assert history_denied.status_code == 403 and history_denied.headers['cache-control'] == 'no-store'
    assert client.post('/api/voc/login', json={'password': STAFF_KEY}).status_code == 200

    first = client.get(endpoint, params={'page': 1, 'page_size': 1})
    assert first.status_code == 200 and first.headers['cache-control'] == 'no-store'
    first_payload = first.json()
    assert first_payload['total'] == first_payload['population_total'] == 2
    assert first_payload['page'] == 1 and first_payload['pages'] == 2
    first_profile = first_payload['items'][0]
    second = client.get(endpoint, params={'page': 2, 'page_size': 1}).json()
    assert first_profile['profile_ref'] != second['items'][0]['profile_ref']
    assert client.get(endpoint, params={'page_size': 101}).status_code == 422
    assert client.get(endpoint, params={'search': 'not-a-reference'}).status_code == 422
    search = client.get(endpoint, params={'search': first_profile['profile_ref'][:5].upper()})
    assert search.status_code == 200 and search.json()['total'] == 1
    assert search.json()['items'][0]['profile_ref'] == first_profile['profile_ref']

    detail = client.get(f"{endpoint}/{first_profile['profile_ref']}")
    assert detail.status_code == 200 and detail.headers['cache-control'] == 'no-store'
    assert detail.json() == first_profile
    supported = client.get(f'{endpoint}/recommendation-supported')
    assert supported.status_code == 200 and supported.json()['recommendations_available'] is True
    assert supported.json()['profile_ref'] == second['items'][0]['profile_ref']
    assert client.get(f'{endpoint}/' + '0' * 16).status_code == 404
    body = json.dumps(first_payload).lower()
    assert 'user_id' not in body and 'parent_asin' not in body and 'rating"' not in body


def test_clicked_customer_uses_private_user_map_to_generate_estimates(tmp_path):
    from backend.voc.recommendation_preferences import RecommendationPreferencesArtifact

    database, _, _ = seed_voc(tmp_path)
    profile_path = tmp_path / 'customer-profiles.json'
    profile_path.write_text(json.dumps({
        'schema_version': 1,
        'generated_at_utc': '2026-12-11T03:00:00Z',
        'provenance': {
            'training_source_name': 'Musical Instruments 5-core last_out training split',
            'training_source_sha256': 'a' * 64,
            'test_population_source_name': 'Musical Instruments 5-core last_out test profile membership',
            'test_population_sha256': 'b' * 64,
            'test_profile_count': 2,
        },
        'profiles': [
            {'profile_ref': 'a' * 16, 'recorded_rating_events': 2, 'latest_history_timestamp_ms': 200,
             'rating_counts': {'1': 0, '2': 1, '3': 0, '4': 0, '5': 1}, 'recommendations_available': False},
            {'profile_ref': 'b' * 16, 'recorded_rating_events': 3, 'latest_history_timestamp_ms': 300,
             'rating_counts': {'1': 0, '2': 0, '3': 1, '4': 1, '5': 1}, 'recommendations_available': True},
        ],
    }), encoding='utf-8')
    user_map_path = tmp_path / 'customer-profile-users.json'
    user_map_path.write_text(json.dumps({
        'schema_version': 1,
        'training_source_sha256': 'a' * 64,
        'test_population_sha256': 'b' * 64,
        'profile_to_user_id': {'a' * 16: 'private-source-user-id', 'b' * 16: 'another-private-user-id'},
    }), encoding='utf-8')
    user_map_path.chmod(0o600)
    calls = []

    class StubScorer:
        def generate(self, profile_ref, user_id):
            calls.append((profile_ref, user_id))
            return RecommendationPreferencesArtifact.model_validate(preference_artifact())

        def rating_history(self, profile_ref, user_id):
            calls.append((profile_ref, user_id, 'history'))
            return [
                {'product_id': 'B000000002', 'product_title': 'Birch Practice Amp',
                 'rating': 5, 'timestamp_ms': 200},
                {'product_id': 'A000000001', 'product_title': 'Alder Electric Guitar',
                 'rating': 2, 'timestamp_ms': 100},
            ]

    app = create_app(
        fake_catalog(tmp_path), tmp_path / 'generated-state.sqlite', voc_database=database,
        voc_staff_key=STAFF_KEY, voc_customer_profiles_artifact=profile_path,
        voc_customer_profile_user_map_artifact=user_map_path,
        voc_customer_recommendation_scorer=StubScorer(),
    )
    client = TestClient(app)
    assert client.post('/api/voc/login', json={'password': STAFF_KEY}).status_code == 200
    response = client.get('/api/voc/customers/' + 'a' * 16 + '/recommendation-preferences')
    assert response.status_code == 200 and response.headers['cache-control'] == 'no-store'
    assert calls == [('a' * 16, 'private-source-user-id')]
    assert response.json()['recommendation_provenance']['model_id'] == 'KG+GNN'
    assert response.json()['rating_model_provenance']['model_id'] == 'rating_lstm'
    assert 'private-source-user-id' not in response.text
    assert 'another-private-user-id' not in response.text
    history = client.get('/api/voc/customers/' + 'a' * 16 + '/rating-history?page=1&page_size=1')
    assert history.status_code == 200 and history.headers['cache-control'] == 'no-store'
    assert history.json()['total'] == 2 and history.json()['pages'] == 2
    assert history.json()['items'] == [{
        'product_id': 'B000000002', 'product_title': 'Birch Practice Amp',
        'rating': 5, 'timestamp_ms': 200,
    }]
    assert ('a' * 16, 'private-source-user-id', 'history') in calls
    assert 'private-source-user-id' not in history.text


def test_customer_directory_missing_or_invalid_artifact_fails_safely(tmp_path):
    database, _, _ = seed_voc(tmp_path)
    artifact_path = tmp_path / 'customer-profiles-v1.json'
    client = TestClient(create_app(fake_catalog(tmp_path), tmp_path / 'state.sqlite', voc_database=database,
                                   voc_staff_key=STAFF_KEY, voc_customer_profiles_artifact=artifact_path))
    assert client.post('/api/voc/login', json={'password': STAFF_KEY}).status_code == 200
    missing = client.get('/api/voc/customers')
    assert missing.status_code == 503 and missing.headers['cache-control'] == 'no-store'
    assert str(artifact_path) not in missing.text
    artifact_path.write_text(json.dumps({'schema_version': 1, 'user_id': 'must-not-escape'}), encoding='utf-8')
    invalid = client.get('/api/voc/customers')
    assert invalid.status_code == 503 and invalid.headers['cache-control'] == 'no-store'
    assert 'must-not-escape' not in invalid.text



def test_feedback_supports_newest_and_most_helpful_sorting(tmp_path):
    database, _, _ = seed_voc(tmp_path)
    client = staffed_client(tmp_path, database)
    filters = {
        'product_id': 'A000000001', 'date_from': '2023-12-22', 'date_to': '2024-01-07',
        'page': 1, 'page_size': 1,
    }
    newest = client.get('/api/voc/feedback', params=filters | {'sort': 'date'}).json()
    helpful = client.get('/api/voc/feedback', params=filters | {'sort': 'helpfulness'}).json()
    assert newest['items'][0]['title'] == 'Current setup review 5'
    assert helpful['items'][0]['title'] == 'Previous setup review 0'


def test_overview_compares_equal_periods_and_reports_both_sample_sizes(tmp_path):
    database, _, _ = seed_voc(tmp_path)
    client = staffed_client(tmp_path, database)
    response = client.get('/api/voc/overview', params={
        'date_from': '2024-01-01', 'date_to': '2024-01-10',
    })
    assert response.status_code == 200
    metrics = response.json()['metrics']
    assert response.json()['period'] == {
        'current': {'date_from': '2024-01-01', 'date_to': '2024-01-10'},
        'previous': {'date_from': '2023-12-22', 'date_to': '2023-12-31'},
    }
    assert metrics['volume']['value'] == 8 and metrics['volume']['previous'] == 6
    assert metrics['volume']['sample_size'] == 8 and metrics['volume']['change_percent'] == 33.33
    assert metrics['average_rating']['value'] == 3 and metrics['average_rating']['previous'] == 4
    assert metrics['average_rating']['sample_size'] == 8
    assert metrics['average_rating']['previous_sample_size'] == 6
    assert metrics['low_rating_share']['value'] == 50
    assert metrics['low_rating_share']['previous'] == 16.67
    assert metrics['low_rating_share']['delta_percentage_points'] == 33.33
    assert metrics['low_rating_share']['previous_sample_size'] == 6
    rating_distribution = response.json()['rating_distribution']
    assert [item['rating'] for item in rating_distribution] == [1, 2, 3, 4, 5]
    assert sum(item['count'] for item in rating_distribution) == metrics['volume']['sample_size']


def test_topic_summary_returns_period_counts_without_treating_topics_as_exclusive(tmp_path):
    database, _, _ = seed_voc(tmp_path)
    client = staffed_client(tmp_path, database)
    response = client.get('/api/voc/topic-summary', params={
        'date_from': '2024-01-01', 'date_to': '2024-01-10',
    })
    assert response.status_code == 200
    summary = response.json()
    assert summary['period'] == {
        'current': {'date_from': '2024-01-01', 'date_to': '2024-01-10'},
        'previous': {'date_from': '2023-12-22', 'date_to': '2023-12-31'},
    }
    assert summary['current_sample_size'] == 8
    assert summary['previous_sample_size'] == 6
    setup = next(item for item in summary['items'] if item['topic_id'] == 'setup_instructions')
    assert setup == {'topic_id': 'setup_instructions', 'label': 'Setup instructions unclear',
                     'current_count': 6, 'previous_count': 6}
    assert sum(item['current_count'] for item in summary['items']) > summary['current_sample_size']
    filtered = client.get('/api/voc/topic-summary', params={
        'date_from': '2024-01-01', 'date_to': '2024-01-10', 'topic': 'setup_instructions',
    })
    assert [item['topic_id'] for item in filtered.json()['items']] == ['setup_instructions']


def test_issue_and_product_api_returns_period_counts_and_evidence(tmp_path):
    database, _, _ = seed_voc(tmp_path)
    client = staffed_client(tmp_path, database)
    params = {'date_from': '2024-01-01', 'date_to': '2024-01-10', 'page_size': 10}
    issues = client.get('/api/voc/issues', params=params).json()['items']
    setup = next(row for row in issues if row['topic_id'] == 'setup_instructions')
    assert setup['current']['volume'] == 6 and setup['current']['low_rated'] == 3
    assert setup['previous']['volume'] == 6 and setup['previous']['low_rated'] == 1
    assert setup['delta_percentage_points'] == 33.33
    assert setup['top_products'][0]['product_id'] == 'A000000001'
    products = client.get('/api/voc/products', params=params).json()
    guitar = next(row for row in products['items'] if row['product_id'] == 'A000000001')
    assert guitar['volume'] == 6 and guitar['previous_volume'] == 6
    assert 'Setup instructions unclear' in [topic['label'] for topic in guitar['top_topics']]


def test_product_investigation_summary_ignores_comment_filters_and_counts_reviews_once(tmp_path):
    database, _, _ = seed_voc(tmp_path)
    with sqlite3.connect(database) as db:
        db.execute("UPDATE voc_topic_matches SET topic_label='Legacy setup label' WHERE topic_id='setup_instructions'")
    client = staffed_client(tmp_path, database)
    scope = {'date_from': '2024-01-01', 'date_to': '2024-01-10', 'source': 'amazon_review'}
    response = client.get('/api/voc/products/A000000001/investigation', params=scope)
    assert response.status_code == 200
    summary = response.json()
    assert summary['product_id'] == 'A000000001'
    assert summary['product_title'] == 'Alder Electric Guitar'
    assert summary['period'] == {'date_from': '2024-01-01', 'date_to': '2024-01-10'}
    assert summary['volume'] == 6
    assert summary['rating_counts'] == [
        {'rating': 1, 'count': 1}, {'rating': 2, 'count': 2}, {'rating': 3, 'count': 0},
        {'rating': 4, 'count': 2}, {'rating': 5, 'count': 1},
    ]
    assert summary['topic_counts'] == [{
        'topic_id': 'setup_instructions', 'label': 'Setup instructions unclear', 'volume': 6,
    }]
    filtered = client.get('/api/voc/products/A000000001/investigation', params=scope | {
        'rating': [1], 'topic': 'missing_parts', 'verified': 'false', 'q': 'not present',
        'page': 9, 'page_size': 1, 'sort': 'helpfulness',
    })
    assert filtered.status_code == 200
    assert filtered.json() == summary


def test_product_investigation_distinguishes_unknown_from_empty_period(tmp_path):
    database, _, _ = seed_voc(tmp_path)
    client = staffed_client(tmp_path, database)
    empty = client.get('/api/voc/products/A000000001/investigation', params={
        'date_from': '2025-01-01', 'date_to': '2025-01-31',
    })
    assert empty.status_code == 200
    assert empty.json()['volume'] == 0
    assert empty.json()['rating_counts'] == [{'rating': rating, 'count': 0} for rating in range(1, 6)]
    assert empty.json()['topic_counts'] == []
    assert empty.json()['period'] == {'date_from': '2025-01-01', 'date_to': '2025-01-31'}
    assert client.get('/api/voc/products/C000000003/investigation').status_code == 404
    assert client.get('/api/voc/products/not-an-asin/investigation').status_code == 422
    assert client.get('/api/voc/products/A000000001/investigation', params={
        'date_from': '2025-01-31', 'date_to': '2025-01-01',
    }).status_code == 422


def test_trend_buckets_are_clickable_periods_and_keep_sample_counts(tmp_path):
    database, _, _ = seed_voc(tmp_path)
    client = staffed_client(tmp_path, database)
    response = client.get('/api/voc/trend', params={
        'date_from': '2024-01-01', 'date_to': '2024-01-10', 'interval': 'week',
    })
    assert response.status_code == 200
    points = response.json()['items']
    assert response.json()['sample_size'] == 8
    assert sum(point['sample_size'] for point in points) == 8
    assert all(point['volume'] == point['sample_size'] for point in points)
    assert client.get('/api/voc/trend', params={'interval': 'year'}).status_code == 422


def test_feedback_helpfulness_sort_and_literal_search(tmp_path):
    database, _, _ = seed_voc(tmp_path)
    client = staffed_client(tmp_path, database)
    response = client.get('/api/voc/feedback', params={
        'date_from': '2024-01-01', 'date_to': '2024-01-10', 'sort': 'helpfulness', 'page_size': 2,
    }).json()
    assert response['items'][0]['helpful_votes'] >= response['items'][1]['helpful_votes']
    assert response['items'][0]['created_at'].endswith('+00:00')
    assert client.get('/api/voc/feedback', params={'q': '%'}).json()['total'] == 0
