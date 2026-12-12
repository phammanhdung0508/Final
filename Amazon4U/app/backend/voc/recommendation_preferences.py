import json
import os
import stat
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictFloat, StrictInt, StrictStr, ValidationError, model_validator


SHA256_PATTERN = r'^[a-f0-9]{64}$'
ASIN_PATTERN = r'^[A-Z0-9]{10}$'
MAX_HISTORY_EVENTS = 50
MAX_ARTIFACT_BYTES = 256_000


class ArtifactModel(BaseModel):
    model_config = ConfigDict(extra='forbid')


class RecommendationProvenance(ArtifactModel):
    source_name: StrictStr = Field(min_length=1, max_length=120)
    source_sha256: StrictStr = Field(pattern=SHA256_PATTERN)
    run19_report_sha256: StrictStr = Field(pattern=SHA256_PATTERN)
    run_id: Literal['run-19']
    model_id: Literal['KG+GNN']
    model_sha256: StrictStr = Field(pattern=SHA256_PATTERN)


class RatingModelProvenance(ArtifactModel):
    model_id: Literal['rating_lstm']
    training_run_id: Literal['kaggle-20261211T031742Z-c77f6c6f']
    loss: Literal['MSE']
    checkpoint_sha256: StrictStr = Field(pattern=SHA256_PATTERN)
    seed: StrictInt = Field(ge=0)
    epoch: StrictInt = Field(ge=1)
    selection_metric: Literal['validation_rmse']
    selection_value: StrictFloat = Field(gt=0, allow_inf_nan=False)


class HistoryProvenance(ArtifactModel):
    source_name: StrictStr = Field(min_length=1, max_length=120)
    source_sha256: StrictStr = Field(pattern=SHA256_PATTERN)
    history_sha256: StrictStr = Field(pattern=SHA256_PATTERN)
    model_context_sha256: StrictStr = Field(pattern=SHA256_PATTERN)
    event_count: StrictInt = Field(ge=0)
    events_used: StrictInt = Field(ge=0, le=MAX_HISTORY_EVENTS)
    latest_history_timestamp_ms: StrictInt = Field(gt=0)


class PredictionBase(ArtifactModel):
    rank: StrictInt = Field(ge=1, le=8)
    product_id: StrictStr = Field(pattern=ASIN_PATTERN)
    product_title: StrictStr = Field(min_length=1, max_length=500)


class AvailablePrediction(PredictionBase):
    status: Literal['available']
    estimated_rating: StrictFloat = Field(ge=1.0, le=5.0, allow_inf_nan=False)


class UnavailablePrediction(PredictionBase):
    status: Literal['unavailable']
    estimated_rating: None = None
    unavailable_reason: Literal['unsupported_shopper', 'unsupported_product']


PreferencePrediction = Annotated[
    AvailablePrediction | UnavailablePrediction,
    Field(discriminator='status'),
]


class RecommendationPreferencesArtifact(ArtifactModel):
    schema_version: Literal[1]
    generated_at_utc: AwareDatetime
    prediction_timestamp_ms: StrictInt = Field(gt=0)
    disclaimer: StrictStr = Field(min_length=1, max_length=500)
    recommendation_provenance: RecommendationProvenance
    rating_model_provenance: RatingModelProvenance
    history_provenance: HistoryProvenance
    supported_product_count: StrictInt = Field(ge=0, le=8)
    unsupported_product_count: StrictInt = Field(ge=0, le=8)
    predictions: list[PreferencePrediction] = Field(min_length=8, max_length=8)

    @model_validator(mode='after')
    def validate_consistency(self):
        ranks = [prediction.rank for prediction in self.predictions]
        product_ids = [prediction.product_id for prediction in self.predictions]
        supported = sum(prediction.status == 'available' for prediction in self.predictions)
        if ranks != list(range(1, 9)) or len(set(product_ids)) != 8:
            raise ValueError('Predictions must preserve eight unique ranks from 1 through 8')
        if (supported != self.supported_product_count
                or 8 - supported != self.unsupported_product_count):
            raise ValueError('Supported and unsupported counts do not match predictions')
        if self.history_provenance.events_used > self.history_provenance.event_count:
            raise ValueError('History context cannot exceed the exact source history')
        if self.history_provenance.latest_history_timestamp_ms >= self.prediction_timestamp_ms:
            raise ValueError('History must be strictly earlier than the prediction timestamp')
        if self.prediction_timestamp_ms > int(self.generated_at_utc.timestamp() * 1000):
            raise ValueError('Prediction timestamp cannot be later than artifact generation')
        return self


class PreferenceArtifactUnavailable(ValueError):
    pass


def load_preference_artifact(path: Path) -> RecommendationPreferencesArtifact:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
        with os.fdopen(descriptor, 'rb') as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_ARTIFACT_BYTES:
                raise PreferenceArtifactUnavailable('Preference estimates are unavailable')
            content = stream.read(MAX_ARTIFACT_BYTES + 1)
        if len(content) > MAX_ARTIFACT_BYTES:
            raise PreferenceArtifactUnavailable('Preference estimates are unavailable')
        payload = json.loads(content.decode('utf-8'))
        return RecommendationPreferencesArtifact.model_validate(payload)
    except PreferenceArtifactUnavailable:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError, TypeError, ValueError):
        raise PreferenceArtifactUnavailable('Preference estimates are unavailable') from None
