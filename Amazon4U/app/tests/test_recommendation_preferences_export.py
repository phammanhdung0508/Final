import csv
import importlib.util
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.export_recommendation_preferences import (
    CHECKPOINT_SHA256,
    CHECKPOINT_RUN_ID,
    EXPECTED_SELECTION,
    HISTORY_LIMIT,
    HOME_PICKS_SHA256,
    PROJECT_ROOT,
    RUN19_MODEL_SHA256,
    RUN19_REPORT_SHA256,
    TRAINING_SHA256,
    RatingHistoryEvent,
    build_artifact,
    resolve_demo_history,
    _is_linked_worktree,
    score_recommendations,
    sha256_file,
    write_artifact_once,
)
from backend.voc.recommendation_preferences import RecommendationPreferencesArtifact
from pydantic import ValidationError


def find_main_root():
    for candidate in Path(__file__).resolve().parents:
        if ((candidate / 'data/reports/fretline-demo-shopper-v4/demo-shopper.json').is_file()
                and (candidate / 'app/data/home-picks-v3.json').is_file()):
            return candidate
    return Path(__file__).resolve().parents[2]


MAIN_ROOT = find_main_root()


class RecordingPredictor:
    _max_history = HISTORY_LIMIT

    def __init__(self, *, unsupported_product=None, unsupported_user=False):
        self.calls = []
        self.unsupported_product = unsupported_product
        self.unsupported_user = unsupported_user

    def predict(self, user_id, product_id, *, as_of_timestamp, history):
        self.calls.append((user_id, product_id, as_of_timestamp, list(history)))
        if self.unsupported_user:
            raise ValueError('Unknown user_id; this checkpoint only supports warm-start users')
        if product_id == self.unsupported_product:
            raise ValueError('Unknown parent_asin; this checkpoint only supports warm-start items')
        return 4.125


def write_training_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['user_id', 'parent_asin', 'rating', 'timestamp'])
        writer.writeheader()
        writer.writerows(rows)


def make_artifact():
    now = datetime.now(timezone.utc)
    return RecommendationPreferencesArtifact.model_validate({
        'schema_version': 1,
        'generated_at_utc': now,
        'prediction_timestamp_ms': int(now.timestamp() * 1000),
        'disclaimer': 'Estimate only; not a review, probability, or forecast.',
        'recommendation_provenance': {
            'source_name': 'Saved picks v3', 'source_sha256': 'a' * 64,
            'run19_report_sha256': 'b' * 64, 'run_id': 'run-19',
            'model_id': 'KG+GNN', 'model_sha256': 'c' * 64,
        },
        'rating_model_provenance': {
            'model_id': 'rating_lstm', 'training_run_id': CHECKPOINT_RUN_ID, 'loss': 'MSE',
            'checkpoint_sha256': 'd' * 64, 'seed': 3407, 'epoch': 1,
            'selection_metric': 'validation_rmse', 'selection_value': 1.017102420290848,
        },
        'history_provenance': {
            'source_name': 'Training split', 'source_sha256': 'e' * 64,
            'history_sha256': 'f' * 64, 'model_context_sha256': '1' * 64,
            'event_count': 286, 'events_used': 50,
            'latest_history_timestamp_ms': int(now.timestamp() * 1000) - 1000,
        },
        'supported_product_count': 8, 'unsupported_product_count': 0,
        'predictions': [
            {'rank': rank, 'product_id': f'A{rank:09d}', 'product_title': f'Product {rank}',
             'status': 'available', 'estimated_rating': 4.0}
            for rank in range(1, 9)
        ],
    })


def test_exporter_requires_a_linked_worktree_for_output():
    if PROJECT_ROOT == MAIN_ROOT:
        assert not _is_linked_worktree(PROJECT_ROOT)
    else:
        assert _is_linked_worktree(PROJECT_ROOT)
    assert not _is_linked_worktree(MAIN_ROOT)


def test_score_uses_only_strictly_earlier_last_50_events_and_keeps_unsupported_rank():
    predictor = RecordingPredictor(unsupported_product='B000000002')
    history = [RatingHistoryEvent('A000000001', index % 5 + 1, index) for index in range(1, 71)]
    history.extend([RatingHistoryEvent('A000000001', 1, 100), RatingHistoryEvent('A000000001', 2, 101)])
    titles = {'A000000001': 'First product', 'B000000002': 'Second product'}
    predictions = score_recommendations(predictor, 'private-shopper-id',
                                        ['A000000001', 'B000000002'], titles, history, 100)

    assert len(predictor.calls) == 2
    for user_id, _, as_of_timestamp, context in predictor.calls:
        assert user_id == 'private-shopper-id'
        assert as_of_timestamp == 100
        assert len(context) == 50
        assert [event.timestamp for event in context] == list(range(21, 71))
        assert all(event.timestamp < as_of_timestamp for event in context)
    assert predictions[0]['rank'] == 1 and predictions[0]['status'] == 'available'
    assert predictions[0]['estimated_rating'] == 4.125
    assert predictions[1] == {
        'rank': 2, 'product_id': 'B000000002', 'product_title': 'Second product',
        'status': 'unavailable', 'estimated_rating': None, 'unavailable_reason': 'unsupported_product',
    }


def test_unsupported_shopper_keeps_every_product_as_explicitly_unavailable():
    predictor = RecordingPredictor(unsupported_user=True)
    history = [RatingHistoryEvent('A000000001', 4, index) for index in range(1, 52)]
    predictions = score_recommendations(
        predictor, 'private-shopper-id', ['A000000001', 'B000000002'],
        {'A000000001': 'First product', 'B000000002': 'Second product'}, history, 100,
    )
    assert [item['status'] for item in predictions] == ['unavailable', 'unavailable']
    assert [item['unavailable_reason'] for item in predictions] == ['unsupported_shopper'] * 2
    assert [item['rank'] for item in predictions] == [1, 2]


def test_demo_history_match_is_unique_and_enforces_most_interactions_tie_rule(tmp_path):
    training = tmp_path / 'training.csv'
    rows = [
        {'user_id': 'demo', 'parent_asin': 'A000000001', 'rating': 5, 'timestamp': 100},
        {'user_id': 'demo', 'parent_asin': 'B000000002', 'rating': 4, 'timestamp': 200},
        {'user_id': 'other', 'parent_asin': 'C000000003', 'rating': 3, 'timestamp': 300},
    ]
    write_training_csv(training, rows)
    events = [('A000000001', 100), ('B000000002', 200)]
    history, shopper_id = resolve_demo_history(events, Counter(events), training)
    assert shopper_id == 'demo'
    assert [(event.parent_asin, event.rating, event.timestamp) for event in history] == [
        ('A000000001', 5, 100), ('B000000002', 4, 200),
    ]

    tied = tmp_path / 'tied-training.csv'
    write_training_csv(tied, [
        {'user_id': 'a-tie', 'parent_asin': 'C000000003', 'rating': 3, 'timestamp': 300},
        {'user_id': 'a-tie', 'parent_asin': 'D000000004', 'rating': 3, 'timestamp': 400},
        {'user_id': 'z-demo', 'parent_asin': 'A000000001', 'rating': 5, 'timestamp': 100},
        {'user_id': 'z-demo', 'parent_asin': 'B000000002', 'rating': 4, 'timestamp': 200},
    ])
    with pytest.raises(ValueError, match='unique match'):
        resolve_demo_history(events, Counter(events), tied)


def test_schema_rejects_a_prediction_timestamp_after_generation():
    payload = make_artifact().model_dump(mode='python')
    payload['prediction_timestamp_ms'] = int(payload['generated_at_utc'].timestamp() * 1000) + 1
    with pytest.raises(ValidationError, match='later than artifact generation'):
        RecommendationPreferencesArtifact.model_validate(payload)


def test_atomic_artifact_write_is_private_non_overwriting_and_cleans_failure(tmp_path):
    artifact = make_artifact()
    output = tmp_path / 'recommendation-preferences-v1.json'
    output_hash = write_artifact_once(output, artifact)
    original = output.read_bytes()
    assert sha256_file(output) == output_hash
    assert output.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError, match='Refusing to overwrite'):
        write_artifact_once(output, artifact)
    assert output.read_bytes() == original

    failed_output = tmp_path / 'failed-preferences-v1.json'
    with patch('backend.export_recommendation_preferences.os.link', side_effect=OSError('injected')):
        with pytest.raises(OSError, match='injected'):
            write_artifact_once(failed_output, artifact)
    assert not failed_output.exists()
    assert not list(tmp_path.glob('.recommendation-preferences-v1.json.*.tmp'))


def test_pinned_real_sources_build_eight_estimates_without_serializing_private_history():
    if importlib.util.find_spec('torch') is None:
        pytest.skip('PyTorch is needed only for offline checkpoint inference')
    required = [
        MAIN_ROOT / 'data/reports/fretline-demo-shopper-v4/demo-shopper.json',
        MAIN_ROOT / 'app/data/home-picks-v3.json',
        MAIN_ROOT / 'data/raw/benchmark/5core/last_out/Musical_Instruments.train.csv',
        MAIN_ROOT / 'app/data/catalog-musical-instruments-v2.sqlite',
        MAIN_ROOT / 'rating_lstm/results/runs' / CHECKPOINT_RUN_ID / 'rating_lstm.pt',
    ]
    if not all(path.is_file() for path in required):
        pytest.skip('Pinned local Musical Instruments artifacts are not available')

    artifact = build_artifact(MAIN_ROOT)
    payload = artifact.model_dump(mode='json')
    report = json.loads(required[0].read_text(encoding='utf-8'))
    picks = json.loads(required[1].read_text(encoding='utf-8'))
    assert [item['product_id'] for item in payload['predictions']] == picks['shopper']['recommended']
    assert [item['product_id'] for item in payload['predictions']] == [
        item['parent_asin'] for item in report['kgGnnTop']
    ]
    assert payload['recommendation_provenance']['source_sha256'] == HOME_PICKS_SHA256
    assert payload['recommendation_provenance']['run19_report_sha256'] == RUN19_REPORT_SHA256
    assert payload['recommendation_provenance']['model_sha256'] == RUN19_MODEL_SHA256
    assert payload['rating_model_provenance']['checkpoint_sha256'] == CHECKPOINT_SHA256
    assert payload['rating_model_provenance']['training_run_id'] == CHECKPOINT_RUN_ID
    assert payload['rating_model_provenance']['seed'] == EXPECTED_SELECTION['seed']
    assert payload['rating_model_provenance']['epoch'] == EXPECTED_SELECTION['epoch']
    assert payload['history_provenance']['source_sha256'] == TRAINING_SHA256
    assert payload['history_provenance']['event_count'] == 286
    assert payload['history_provenance']['events_used'] == 50
    assert payload['history_provenance']['latest_history_timestamp_ms'] < payload['prediction_timestamp_ms']
    assert payload['supported_product_count'] + payload['unsupported_product_count'] == 8
    assert len(payload['predictions']) == 8
    assert all(item['status'] == 'unavailable' or 1 <= item['estimated_rating'] <= 5
               for item in payload['predictions'])
    assert 'user_id' not in json.dumps(payload).lower()
    assert 'parent_asin' not in json.dumps(payload).lower()
    assert 'private-shopper-id' not in json.dumps(payload).lower()
