from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import sqlite3
import sys
from collections import OrderedDict
from contextlib import closing
from pathlib import Path
from threading import Lock

from ..export_recommendation_preferences import (
    CHECKPOINT_SHA256, RUN19_MODEL_SHA256, RUN19_REPORT_SHA256,
)
from .recommendation_preferences import RecommendationPreferencesArtifact


DATASET_MANIFEST_SHA256 = '1066146b398cad130f1f27c420f705495cb3a6f3213a4ad708b447e92163a7bc'


class CustomerInferenceUnavailable(ValueError):
    pass


class CustomerRecommendationScorer:
    def __init__(self, model_data_root: Path, rating_checkpoint: Path, archive: Path,
                 training_source_sha256: str):
        self.model_data_root = model_data_root.resolve()
        self.rating_checkpoint = rating_checkpoint
        self.archive = archive
        self.training_source_sha256 = training_source_sha256
        self.code_root = Path(__file__).resolve().parents[3]
        self._lock = Lock()
        self._engine = None
        self._training_rows = None
        self._history_by_user = None
        self._history_cache: OrderedDict[str, list[dict]] = OrderedDict()
        self._cache: OrderedDict[str, RecommendationPreferencesArtifact] = OrderedDict()

    def generate(self, profile_ref: str, user_id: str) -> RecommendationPreferencesArtifact:
        with self._lock:
            cached = self._cache.get(profile_ref)
            if cached is not None:
                self._cache.move_to_end(profile_ref)
                return cached
            try:
                if self._engine is None:
                    self._engine = self._load_engine()
                artifact = self._engine(profile_ref, user_id)
            except CustomerInferenceUnavailable:
                raise
            except Exception:
                raise CustomerInferenceUnavailable('Personalized estimates are unavailable') from None
            self._cache[profile_ref] = artifact
            if len(self._cache) > 128:
                self._cache.popitem(last=False)
            return artifact

    def rating_history(self, profile_ref: str, user_id: str) -> list[dict]:
        with self._lock:
            cached = self._history_cache.get(profile_ref)
            if cached is not None:
                self._history_cache.move_to_end(profile_ref)
                return [dict(item) for item in cached]
            try:
                events = self._get_training_history_by_user().get(user_id)
                if not events:
                    raise CustomerInferenceUnavailable('Rating history is unavailable')
                ordered = sorted(events, key=lambda event: event[2], reverse=True)
                product_ids = tuple(dict.fromkeys(event[0] for event in ordered))
                titles = self._load_titles(product_ids, require_all=False)
                items = [{
                    'product_id': asin,
                    'product_title': titles.get(asin) or f'Product {asin}',
                    'rating': rating,
                    'timestamp_ms': timestamp,
                } for asin, rating, timestamp in ordered]
            except CustomerInferenceUnavailable:
                raise
            except Exception:
                raise CustomerInferenceUnavailable('Rating history is unavailable') from None
            self._history_cache[profile_ref] = items
            if len(self._history_cache) > 128:
                self._history_cache.popitem(last=False)
            return [dict(item) for item in items]

    def _prepare_code_root(self):
        code_root = str(self.code_root)
        if code_root in sys.path:
            sys.path.remove(code_root)
        sys.path.insert(0, code_root)

    def _get_training_rows(self):
        if self._training_rows is not None:
            return self._training_rows
        self._prepare_code_root()
        from scripts.training_only_data import load_training_rows, sha256_file

        data_root = self.model_data_root / 'data'
        dataset = data_root / 'reports/profiling-mi-v1/dataset-flat'
        training_csv = data_root / 'raw/benchmark/5core/last_out/Musical_Instruments.train.csv'
        try:
            if sha256_file(training_csv) != self.training_source_sha256:
                raise CustomerInferenceUnavailable('Training history is unavailable')
            training_rows = load_training_rows(dataset, DATASET_MANIFEST_SHA256)
            if sha256_file(training_csv) != self.training_source_sha256:
                raise CustomerInferenceUnavailable('Training history is unavailable')
        except CustomerInferenceUnavailable:
            raise
        except Exception:
            raise CustomerInferenceUnavailable('Training history is unavailable') from None
        self._training_rows = training_rows
        return training_rows

    def _get_training_history_by_user(self):
        if self._history_by_user is None:
            histories = {}
            for user_id, asin, rating, timestamp in self._get_training_rows():
                histories.setdefault(user_id, []).append((asin, int(rating), int(timestamp)))
            self._history_by_user = histories
        return self._history_by_user

    def _load_engine(self):
        self._prepare_code_root()

        import torch
        from rating_lstm.checkpoint import HistoryRating, RatingPredictor
        from scripts.export_fretline_ranking import RUN19_SHA256, RUN19_SPEC, _sha256
        from scripts.graph_check_run import LOSSES, load_model, variant_graph
        from scripts.graph_variants import ALL_DESIGNS, SchemaHeteroGNN
        from scripts.training_only_data import TrainingOnlyData

        data_root = self.model_data_root / 'data'
        run_directory = data_root / 'reports/kg-gnn-v3-hillclimb-v1/runs/run-19'
        record_path = run_directory / 'record.json'
        kg_checkpoint = run_directory / 'best_model.pt'
        graph_directory = data_root / 'processed/kg-v3-graph-mi-v8'
        training_csv = data_root / 'raw/benchmark/5core/last_out/Musical_Instruments.train.csv'
        run19_report = data_root / 'reports/fretline-demo-shopper-v4/demo-shopper.json'
        try:
            with record_path.open(encoding='utf-8') as stream:
                record = json.load(stream)
            spec = record['spec']
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError):
            raise CustomerInferenceUnavailable('Personalized estimates are unavailable') from None
        if (record.get('run') != 19 or record.get('selected_epoch') != 15 or not isinstance(spec, dict)
                or any(spec.get(key) != value for key, value in RUN19_SPEC.items())
                or spec.get('dataset_manifest_sha256') != '1066146b398cad130f1f27c420f705495cb3a6f3213a4ad708b447e92163a7bc'
                or spec.get('graph_facts_manifest_sha256') != 'c572f637ac83ada524b48bcae7127fa7893ce3ab4e386d0231b5cf7627266e7c'):
            raise CustomerInferenceUnavailable('Personalized estimates are unavailable')
        if (_sha256(training_csv) != self.training_source_sha256
                or _sha256(run19_report) != RUN19_REPORT_SHA256
                or _sha256(kg_checkpoint) != RUN19_SHA256
                or _sha256(self.rating_checkpoint) != CHECKPOINT_SHA256):
            raise CustomerInferenceUnavailable('Personalized estimates are unavailable')

        training_rows = self._get_training_rows()
        if spec['dataset_manifest_sha256'] != DATASET_MANIFEST_SHA256:
            raise CustomerInferenceUnavailable('Personalized estimates are unavailable')
        data = TrainingOnlyData(training_rows)
        graph = variant_graph(
            data, spec['graph'], spec['condition'], graph_directory,
            spec['graph_facts_manifest_sha256'], manifest_sha256=spec['dataset_manifest_sha256'],
        )
        design = ALL_DESIGNS[spec['design']]
        model = SchemaHeteroGNN(
            graph, spec['seed'], torch.device('cpu'), design, loss=LOSSES[spec['loss']],
        ).eval()
        saved = load_model(kg_checkpoint, RUN19_SHA256)
        if saved.get('epoch') != record.get('selected_epoch'):
            raise CustomerInferenceUnavailable('Personalized estimates are unavailable')
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                parameter.copy_(saved['parameters'][name])
            user_vectors, product_vectors = model.representations()
        predictor = RatingPredictor(self.rating_checkpoint)
        users = {user_id: index for index, user_id in enumerate(graph.users)}
        products = tuple(graph.products)
        if len(products) != 24556:
            raise CustomerInferenceUnavailable('Personalized estimates are unavailable')
        histories = {
            user_id: [HistoryRating(asin, rating, timestamp) for asin, rating, timestamp in events]
            for user_id, events in self._get_training_history_by_user().items()
        }
        return lambda profile_ref, user_id: self._score_user(
            profile_ref, user_id, users, products, user_vectors, product_vectors, histories, predictor,
        )

    def _score_user(self, profile_ref, user_id, users, products, user_vectors, product_vectors, histories, predictor):
        user_index = users.get(user_id)
        history = histories.get(user_id)
        if user_index is None or not history:
            raise CustomerInferenceUnavailable('Personalized estimates are unavailable')
        owned = {event.parent_asin for event in history}
        scores = (user_vectors[user_index] @ product_vectors.T).tolist()
        if len(scores) != len(products) or not all(math.isfinite(score) for score in scores):
            raise CustomerInferenceUnavailable('Personalized estimates are unavailable')
        ranked_indices = sorted(
            (index for index, asin in enumerate(products) if asin not in owned),
            key=lambda index: (-scores[index], products[index]),
        )[:8]
        if len(ranked_indices) != 8:
            raise CustomerInferenceUnavailable('Personalized estimates are unavailable')
        ranked = [products[index] for index in ranked_indices]
        generated_at = dt.datetime.now(dt.timezone.utc)
        prediction_time = int(generated_at.timestamp() * 1000)
        context = sorted(history, key=lambda event: event.timestamp)[-50:]
        predictions = []
        for rank, asin in enumerate(ranked, start=1):
            try:
                rating = predictor.predict(
                    user_id, asin, as_of_timestamp=prediction_time, history=context,
                )
            except ValueError as error:
                message = str(error)
                unavailable_reason = (
                    'unsupported_shopper' if message.startswith('Unknown user_id;')
                    else 'unsupported_product' if message.startswith('Unknown parent_asin;')
                    else None
                )
                if unavailable_reason is None:
                    raise
                predictions.append({
                    'rank': rank, 'product_id': asin, 'product_title': '',
                    'status': 'unavailable', 'estimated_rating': None,
                    'unavailable_reason': unavailable_reason,
                })
                continue
            if type(rating) is not float or not math.isfinite(rating) or not 1 <= rating <= 5:
                raise CustomerInferenceUnavailable('Personalized estimates are unavailable')
            predictions.append({
                'rank': rank, 'product_id': asin, 'product_title': '',
                'status': 'available', 'estimated_rating': rating,
            })
        titles = self._load_titles(ranked)
        for prediction in predictions:
            prediction['product_title'] = titles[prediction['product_id']]
        history_hash = self._history_sha256(history)
        context_hash = self._history_sha256(context)
        ranking_hash = hashlib.sha256(json.dumps(
            {'profile_ref': profile_ref, 'products': ranked}, separators=(',', ':'), ensure_ascii=True,
        ).encode('utf-8')).hexdigest()
        supported = sum(prediction['status'] == 'available' for prediction in predictions)
        payload = {
            'schema_version': 1,
            'generated_at_utc': generated_at,
            'prediction_timestamp_ms': prediction_time,
            'disclaimer': (
                'The KG+GNN model ranked products for this user, and the MSE rating-LSTM estimated ratings '
                'from training history. Test-split ratings are not used.'
            ),
            'recommendation_provenance': {
                'source_name': 'On-demand KG+GNN ranking (run-19 checkpoint)',
                'source_sha256': ranking_hash,
                'run19_report_sha256': '980ca2d0575be159a4f84fd800fe981b28ff32b5587c5713bfdc5a8eca7ab995',
                'run_id': 'run-19',
                'model_id': 'KG+GNN',
                'model_sha256': RUN19_MODEL_SHA256,
            },
            'rating_model_provenance': {
                'model_id': 'rating_lstm',
                'training_run_id': 'kaggle-20261211T031742Z-c77f6c6f',
                'loss': 'MSE',
                'checkpoint_sha256': CHECKPOINT_SHA256,
                'seed': 3407,
                'epoch': 1,
                'selection_metric': 'validation_rmse',
                'selection_value': 1.017102420290848,
            },
            'history_provenance': {
                'source_name': 'Musical Instruments 5-core last_out training split',
                'source_sha256': self.training_source_sha256,
                'history_sha256': history_hash,
                'model_context_sha256': context_hash,
                'event_count': len(history),
                'events_used': len(context),
                'latest_history_timestamp_ms': max(event.timestamp for event in history),
            },
            'supported_product_count': supported,
            'unsupported_product_count': len(predictions) - supported,
            'predictions': predictions,
        }
        try:
            return RecommendationPreferencesArtifact.model_validate(payload)
        except (TypeError, ValueError):
            raise CustomerInferenceUnavailable('Personalized estimates are unavailable') from None

    @staticmethod
    def _history_sha256(history):
        payload = [
            {'parent_asin': event.parent_asin, 'rating': event.rating, 'timestamp_ms': event.timestamp}
            for event in history
        ]
        encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('utf-8')
        return hashlib.sha256(encoded).hexdigest()

    def _load_titles(self, product_ids, *, require_all=True):
        try:
            archive = self.archive.resolve(strict=True)
            if not archive.is_file():
                raise CustomerInferenceUnavailable('Personalized estimates are unavailable')
            uri = archive.as_uri() + '?mode=ro'
            with closing(sqlite3.connect(uri, uri=True)) as database:
                database.execute('PRAGMA query_only=ON')
                placeholders = ','.join('?' for _ in product_ids)
                rows = database.execute(
                    f'SELECT parent_asin, title FROM products WHERE parent_asin IN ({placeholders})',
                    tuple(product_ids),
                ).fetchall()
        except (OSError, sqlite3.Error):
            raise CustomerInferenceUnavailable('Personalized estimates are unavailable') from None
        titles = {asin: title for asin, title in rows if isinstance(title, str) and title.strip()}
        if require_all and set(titles) != set(product_ids):
            raise CustomerInferenceUnavailable('Personalized estimates are unavailable')
        return titles
