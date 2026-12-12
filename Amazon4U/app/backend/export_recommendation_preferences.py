"""Export the staff-only run-19 rating estimates without changing recommendations."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import tempfile
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from rating_lstm.checkpoint import RatingPredictor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from .voc.recommendation_preferences import RecommendationPreferencesArtifact


OUTPUT_NAME = 'recommendation-preferences-v1.json'
CHECKPOINT_RUN_ID = 'kaggle-20261211T031742Z-c77f6c6f'
CHECKPOINT_SHA256 = 'f1259ebab45cefe970ca06affc6294b9a0b9be196c73078e7608a57638f98c41'
RUN19_MODEL_SHA256 = '1fa9171d2ebaae51b350f30d2048f635c40a9d0f58b46f9f86465d5473321058'
RUN19_REPORT_SHA256 = '980ca2d0575be159a4f84fd800fe981b28ff32b5587c5713bfdc5a8eca7ab995'
HOME_PICKS_SHA256 = 'bb33acc993f7da7e94b51a0cb98b5ce095c43fac54d8623f4267a01622afea81'
TRAINING_SHA256 = '57011953cb95406af0656fc273b948e03f72301ff987d75774bcf813b7ebc76c'
EXPECTED_SELECTION = {
    'seed': 3407,
    'epoch': 1,
    'validation_rmse': 1.017102420290848,
    'validation_warm_start': {
        'considered_rows': 57439,
        'eligible_rows': 57377,
        'excluded_rows': 62,
        'empty_history_rows': 0,
    },
}
RUN19_SPEC = {
    'graph': 'kg_v3',
    'condition': 'all_ratings',
    'seed': 42,
    'design': 'buyers_full_weight',
    'loss': 'softmax_dot',
}
DEMO_RULE = 'Most training interactions, ties by user_id'
ASIN = re.compile(r'^[A-Z0-9]{10}$')
HISTORY_LIMIT = 50


@dataclass(frozen=True, slots=True)
class RatingHistoryEvent:
    parent_asin: str
    rating: int
    timestamp: int


class ExportInputs:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.report = self.root / 'data/reports/fretline-demo-shopper-v4/demo-shopper.json'
        self.home_picks = self.root / 'app/data/home-picks-v3.json'
        self.training_csv = self.root / 'data/raw/benchmark/5core/last_out/Musical_Instruments.train.csv'
        self.archive = self.root / 'app/data/catalog-musical-instruments-v2.sqlite'
        self.checkpoint = self.root / 'rating_lstm/results/runs' / CHECKPOINT_RUN_ID / 'rating_lstm.pt'


def _is_linked_worktree(project_root: Path) -> bool:
    marker = project_root.parent / '.git'
    return marker.is_file() and not marker.is_symlink()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _require_hash(path: Path, expected: str, label: str) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'{label} source is missing or not a regular file')
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f'{label} SHA-256 does not match the approved artifact')
    return actual


def _read_json(path: Path, label: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f'{label} is unavailable or invalid JSON') from error
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be a JSON object')
    return value


def _positive_int(value: object, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f'{label} must be a positive integer')
    return value


def _history_from_report(report: dict) -> tuple[list[tuple[str, int]], Counter]:
    values = report.get('history')
    if not isinstance(values, list) or len(values) != 286:
        raise ValueError('Run-19 report must contain the verified 286-event demo history')
    events = []
    for value in values:
        if not isinstance(value, dict):
            raise ValueError('Run-19 history event is invalid')
        asin = value.get('parent_asin')
        timestamp = value.get('timestamp_ms')
        if type(asin) is not str or not ASIN.fullmatch(asin):
            raise ValueError('Run-19 history contains an invalid product ID')
        events.append((asin, _positive_int(timestamp, 'Run-19 history timestamp')))
    expected = Counter(events)
    if len(expected) == 0:
        raise ValueError('Run-19 history must not be empty')
    return events, expected


def _parse_training_row(row: dict[str, str]) -> tuple[str, str, int, int]:
    user_id = row.get('user_id')
    asin = row.get('parent_asin')
    rating_text = row.get('rating')
    timestamp_text = row.get('timestamp')
    if not user_id or type(asin) is not str or not ASIN.fullmatch(asin):
        raise ValueError('Training CSV has an invalid user or product row')
    try:
        rating_value = float(rating_text)
        timestamp = int(timestamp_text)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('Training CSV has an invalid rating or timestamp') from error
    if (not math.isfinite(rating_value) or rating_value not in (1, 2, 3, 4, 5)
            or str(timestamp) != str(timestamp_text).strip() or timestamp <= 0):
        raise ValueError('Training CSV has an invalid rating or timestamp')
    return user_id, asin, int(rating_value), timestamp


def resolve_demo_history(report_events: list[tuple[str, int]], expected: Counter,
                         training_csv: Path) -> tuple[list[RatingHistoryEvent], str]:
    first_event = report_events[0]
    user_counts: Counter[str] = Counter()
    candidates: set[str] = set()
    with training_csv.open('r', newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['user_id', 'parent_asin', 'rating', 'timestamp']:
            raise ValueError('Training CSV columns do not match the pinned training split')
        for row in reader:
            user_id, asin, _, timestamp = _parse_training_row(row)
            user_counts[user_id] += 1
            if (asin, timestamp) == first_event:
                candidates.add(user_id)
    if not user_counts or not candidates:
        raise ValueError('Run-19 shopper history does not occur in the training split')

    largest_history = max(user_counts.values())
    selected_by_rule = min(user_id for user_id, count in user_counts.items() if count == largest_history)
    candidate_events: dict[str, list[RatingHistoryEvent]] = {user_id: [] for user_id in candidates}
    with training_csv.open('r', newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            user_id = row['user_id']
            if user_id in candidate_events:
                _, asin, rating, timestamp = _parse_training_row(row)
                candidate_events[user_id].append(RatingHistoryEvent(asin, rating, timestamp))

    matches = [user_id for user_id, events in candidate_events.items()
               if Counter((event.parent_asin, event.timestamp) for event in events) == expected]
    if len(matches) != 1 or matches[0] != selected_by_rule:
        raise ValueError('Run-19 history is not a unique match for the most-interactions shopper')
    resolved = candidate_events[matches[0]]
    if len(resolved) != len(report_events):
        raise ValueError('Resolved training history count does not match run-19')
    return resolved, matches[0]


def _validate_sources(inputs: ExportInputs) -> tuple[dict, dict, list[RatingHistoryEvent], str, dict[str, str], dict[str, str]]:
    hashes = {
        'run19_report_sha256': _require_hash(inputs.report, RUN19_REPORT_SHA256, 'Run-19 report'),
        'home_picks_sha256': _require_hash(inputs.home_picks, HOME_PICKS_SHA256, 'Home-picks artifact'),
        'training_source_sha256': _require_hash(inputs.training_csv, TRAINING_SHA256, 'Training CSV'),
        'rating_checkpoint_sha256': _require_hash(inputs.checkpoint, CHECKPOINT_SHA256, 'Rating checkpoint'),
    }
    report = _read_json(inputs.report, 'Run-19 report')
    home_picks = _read_json(inputs.home_picks, 'Home-picks artifact')
    model = report.get('model')
    if (not isinstance(model, dict) or model.get('run') != 19 or model.get('spec') != RUN19_SPEC
            or model.get('sha256') != RUN19_MODEL_SHA256 or model.get('checkpointEpoch') != 15
            or report.get('pool') != {'scoredProducts': 24556} or report.get('rule') != DEMO_RULE):
        raise ValueError('Run-19 report identity or demo-shopper rule does not match the approved source')
    ranked = report.get('rankedProductIds')
    top_eight_rows = report.get('kgGnnTop')
    if (not isinstance(ranked, list) or len(ranked) != 24270 or len(set(ranked)) != len(ranked)
            or not isinstance(top_eight_rows, list) or len(top_eight_rows) != 8
            or [item.get('parent_asin') for item in top_eight_rows if isinstance(item, dict)] != ranked[:8]
            or any(type(asin) is not str or not ASIN.fullmatch(asin) for asin in ranked)):
        raise ValueError('Run-19 ordered recommendation pool is invalid')

    shopper = home_picks.get('shopper')
    if (home_picks.get('version') != 3 or not isinstance(shopper, dict)
            or shopper.get('model') != model or shopper.get('rule') != DEMO_RULE
            or shopper.get('scoredProducts') != 24556 or shopper.get('rankedProductIds') != ranked
            or shopper.get('recommended') != ranked[:8]):
        raise ValueError('Saved home-picks recommendations do not match run-19')

    report_events, expected = _history_from_report(report)
    history, shopper_id = resolve_demo_history(report_events, expected, inputs.training_csv)
    home_history = shopper.get('history')
    if not isinstance(home_history, list) or len(home_history) != len(history):
        raise ValueError('Saved home-picks history count does not match the demo shopper')

    all_ids = {event.parent_asin for event in history} | set(ranked[:8])
    if not inputs.archive.is_file() or not inputs.archive.resolve().is_file():
        raise ValueError('Archive catalog is missing or not a regular file')
    try:
        with closing(sqlite3.connect(inputs.archive.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA query_only=ON')
            placeholders = ','.join('?' for _ in all_ids)
            rows = db.execute(f'SELECT parent_asin, title FROM products WHERE parent_asin IN ({placeholders})',
                              tuple(sorted(all_ids))).fetchall()
    except sqlite3.Error as error:
        raise ValueError('Archive catalog cannot provide product titles') from error
    titles = {row['parent_asin']: row['title'] for row in rows}
    if (set(titles) != all_ids or any(type(title) is not str or not title.strip() for title in titles.values())):
        raise ValueError('Archive catalog is missing a demo-history or recommended product title')

    expected_home_history = Counter(
        (event.parent_asin, event.rating,
         dt.datetime.fromtimestamp(event.timestamp / 1000, tz=dt.timezone.utc).date().isoformat(),
         titles[event.parent_asin])
        for event in history
    )
    try:
        saved_home_history = Counter(
            (item['parent_asin'], item['rating'], item['date'], item['title']) for item in home_history
        )
    except (KeyError, TypeError) as error:
        raise ValueError('Saved home-picks history is invalid') from error
    if saved_home_history != expected_home_history:
        raise ValueError('Saved home-picks ratings, dates or titles do not match timestamped training history')

    hashes_after = {
        'run19_report_sha256': sha256_file(inputs.report),
        'home_picks_sha256': sha256_file(inputs.home_picks),
        'training_source_sha256': sha256_file(inputs.training_csv),
        'rating_checkpoint_sha256': sha256_file(inputs.checkpoint),
    }
    if hashes_after != hashes:
        raise ValueError('An input artifact changed during export')
    return report, home_picks, history, shopper_id, titles, hashes


def _canonical_history_sha256(events: list[RatingHistoryEvent]) -> str:
    payload = [
        {'parent_asin': event.parent_asin, 'rating': event.rating, 'timestamp_ms': event.timestamp}
        for event in events
    ]
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def score_recommendations(predictor, shopper_id: str, product_ids: list[str], titles: dict[str, str],
                          history: list[RatingHistoryEvent], prediction_timestamp_ms: int) -> list[dict]:
    history_limit = getattr(predictor, '_max_history', None)
    if type(history_limit) is not int or history_limit != HISTORY_LIMIT:
        raise ValueError('The approved rating checkpoint must use a 50-event history limit')
    earlier = sorted((event for event in history if event.timestamp < prediction_timestamp_ms),
                     key=lambda event: event.timestamp)
    if not earlier:
        raise ValueError('Demo shopper has no history strictly before the prediction timestamp')
    context = earlier[-history_limit:]
    output = []
    for rank, product_id in enumerate(product_ids, start=1):
        try:
            estimate = predictor.predict(
                shopper_id,
                product_id,
                as_of_timestamp=prediction_timestamp_ms,
                history=context,
            )
        except ValueError as error:
            message = str(error)
            if message.startswith('Unknown user_id;'):
                output.append({
                    'rank': rank,
                    'product_id': product_id,
                    'product_title': titles[product_id],
                    'status': 'unavailable',
                    'estimated_rating': None,
                    'unavailable_reason': 'unsupported_shopper',
                })
                continue
            if message.startswith('Unknown parent_asin;'):
                output.append({
                    'rank': rank,
                    'product_id': product_id,
                    'product_title': titles[product_id],
                    'status': 'unavailable',
                    'estimated_rating': None,
                    'unavailable_reason': 'unsupported_product',
                })
                continue
            raise
        if type(estimate) is not float or not math.isfinite(estimate) or not 1 <= estimate <= 5:
            raise ValueError('Rating checkpoint returned an invalid estimate')
        output.append({
            'rank': rank,
            'product_id': product_id,
            'product_title': titles[product_id],
            'status': 'available',
            'estimated_rating': estimate,
        })
    return output


def _load_rating_predictor(checkpoint_path: Path):
    from rating_lstm.checkpoint import RatingPredictor

    return RatingPredictor(checkpoint_path)


def build_artifact(source_root: Path, *, prediction_timestamp_ms: int | None = None,
                   predictor_factory: Callable[[Path], RatingPredictor] | None = None) -> RecommendationPreferencesArtifact:
    inputs = ExportInputs(source_root)
    report, _, history, shopper_id, titles, hashes = _validate_sources(inputs)
    predictor = (predictor_factory or _load_rating_predictor)(inputs.checkpoint)
    if predictor.selection != EXPECTED_SELECTION:
        raise ValueError('Rating checkpoint selection metadata does not match the approved MSE run')
    if getattr(predictor, '_max_history', None) != HISTORY_LIMIT:
        raise ValueError('Rating checkpoint history limit does not match the approved 50-event context')

    generated_at = dt.datetime.now(dt.timezone.utc)
    prediction_time = (int(generated_at.timestamp() * 1000) if prediction_timestamp_ms is None
                       else prediction_timestamp_ms)
    if type(prediction_time) is not int or prediction_time <= 0:
        raise ValueError('Prediction timestamp must be a positive integer in milliseconds')
    if max(event.timestamp for event in history) >= prediction_time:
        raise ValueError('Prediction timestamp must be strictly later than the exact demo training history')

    product_ids = [item['parent_asin'] for item in report['kgGnnTop']]
    predictions = score_recommendations(predictor, shopper_id, product_ids, titles, history, prediction_time)
    used_history = sorted(history, key=lambda event: event.timestamp)[-HISTORY_LIMIT:]
    supported = sum(item['status'] == 'available' for item in predictions)
    latest_history_timestamp = max(event.timestamp for event in history)
    payload = {
        'schema_version': 1,
        'generated_at_utc': generated_at,
        'prediction_timestamp_ms': prediction_time,
        'disclaimer': ('Estimated rating from the demo shopper’s recorded training history. '
                       'Not an observed review rating, probability, or forecast for a future date.'),
        'recommendation_provenance': {
            'source_name': 'Fretline saved recommendations (home-picks v3)',
            'source_sha256': hashes['home_picks_sha256'],
            'run19_report_sha256': hashes['run19_report_sha256'],
            'run_id': 'run-19',
            'model_id': 'KG+GNN',
            'model_sha256': RUN19_MODEL_SHA256,
        },
        'rating_model_provenance': {
            'model_id': 'rating_lstm',
            'training_run_id': CHECKPOINT_RUN_ID,
            'loss': 'MSE',
            'checkpoint_sha256': hashes['rating_checkpoint_sha256'],
            'seed': 3407,
            'epoch': 1,
            'selection_metric': 'validation_rmse',
            'selection_value': 1.017102420290848,
        },
        'history_provenance': {
            'source_name': 'Musical Instruments 5-core last_out training split',
            'source_sha256': hashes['training_source_sha256'],
            'history_sha256': _canonical_history_sha256(history),
            'model_context_sha256': _canonical_history_sha256(used_history),
            'event_count': len(history),
            'events_used': len(used_history),
            'latest_history_timestamp_ms': latest_history_timestamp,
        },
        'supported_product_count': supported,
        'unsupported_product_count': len(predictions) - supported,
        'predictions': predictions,
    }
    artifact = RecommendationPreferencesArtifact.model_validate(payload)
    for path, expected in (
        (inputs.report, RUN19_REPORT_SHA256),
        (inputs.home_picks, HOME_PICKS_SHA256),
        (inputs.training_csv, TRAINING_SHA256),
        (inputs.checkpoint, CHECKPOINT_SHA256),
    ):
        if sha256_file(path) != expected:
            raise ValueError('An input artifact changed during export')
    return artifact


def write_artifact_once(output: Path, artifact: RecommendationPreferencesArtifact) -> str:
    if output.exists() or output.is_symlink():
        raise FileExistsError('Refusing to overwrite an existing preference artifact')
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = artifact.model_dump(mode='json')
    descriptor, temp_name = tempfile.mkstemp(prefix=f'.{OUTPUT_NAME}.', suffix='.tmp', dir=output.parent)
    temp_path = Path(temp_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, 'w', encoding='utf-8', newline='\n') as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp_path, output)
        directory = os.open(output.parent, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return sha256_file(output)
    finally:
        temp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True,
                        help='Read-only main Amazon4U checkout containing the pinned input artifacts')
    parser.add_argument('--output', type=Path, required=True,
                        help='Fresh worktree app/data/recommendation-preferences-v1.json path')
    args = parser.parse_args()
    if not _is_linked_worktree(PROJECT_ROOT):
        parser.error('Generation is restricted to an isolated linked worktree; the main checkout is read-only')
    expected_output = Path(__file__).resolve().parents[1] / 'data' / OUTPUT_NAME
    if (expected_output.parent.is_symlink()
            or args.output.absolute() != expected_output.absolute()):
        parser.error('Output must be the versioned artifact inside this worktree app/data directory')
    if args.output.exists() or args.output.is_symlink():
        parser.error('Output already exists; use a fresh worktree/output path')
    try:
        artifact = build_artifact(args.source_root)
        output_hash = write_artifact_once(args.output, artifact)
    except (OSError, ValueError, sqlite3.Error, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps({
        'output': str(args.output.resolve()),
        'sha256': output_hash,
        'prediction_count': len(artifact.predictions),
        'supported_product_count': artifact.supported_product_count,
        'unsupported_product_count': artifact.unsupported_product_count,
    }, indent=2))


if __name__ == '__main__':
    main()
