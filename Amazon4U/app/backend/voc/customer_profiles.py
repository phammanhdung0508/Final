import hashlib
import json
import os
import re
import stat
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr, ValidationError, model_validator


SHA256_PATTERN = r'^[a-f0-9]{64}$'
PROFILE_REF_PATTERN = r'^[a-f0-9]{16}$'
MAX_PROFILES = 100_000
MAX_ARTIFACT_BYTES = 16_000_000
MAX_USER_MAP_BYTES = 16_000_000
RatingKey = Literal['1', '2', '3', '4', '5']
RatingCount = Annotated[StrictInt, Field(ge=0)]


class ArtifactModel(BaseModel):
    model_config = ConfigDict(extra='forbid')


class CustomerProfileSummary(ArtifactModel):
    profile_ref: StrictStr = Field(pattern=PROFILE_REF_PATTERN)
    recorded_rating_events: StrictInt = Field(ge=1)
    latest_history_timestamp_ms: StrictInt = Field(gt=0)
    rating_counts: dict[RatingKey, RatingCount] = Field(min_length=5, max_length=5)
    recommendations_available: StrictBool

    @model_validator(mode='after')
    def validate_rating_counts(self):
        if set(self.rating_counts) != {'1', '2', '3', '4', '5'}:
            raise ValueError('Rating counts must include each star value from 1 through 5')
        if sum(self.rating_counts.values()) != self.recorded_rating_events:
            raise ValueError('Rating counts must sum to the recorded event count')
        return self


class CustomerProfileProvenance(ArtifactModel):
    training_source_name: Literal['Musical Instruments 5-core last_out training split']
    training_source_sha256: StrictStr = Field(pattern=SHA256_PATTERN)
    test_population_source_name: Literal['Musical Instruments 5-core last_out test profile membership']
    test_population_sha256: StrictStr = Field(pattern=SHA256_PATTERN)
    test_profile_count: StrictInt = Field(ge=1, le=MAX_PROFILES)


class CustomerProfileDirectoryArtifact(ArtifactModel):
    schema_version: Literal[1]
    generated_at_utc: AwareDatetime
    provenance: CustomerProfileProvenance
    profiles: list[CustomerProfileSummary] = Field(min_length=1, max_length=MAX_PROFILES)

    @model_validator(mode='after')
    def validate_profiles(self):
        refs = [profile.profile_ref for profile in self.profiles]
        if len(refs) != len(set(refs)):
            raise ValueError('Profile references must be unique')
        if len(self.profiles) != self.provenance.test_profile_count:
            raise ValueError('Directory profile count must match the test population count')
        if sum(profile.recommendations_available for profile in self.profiles) > 1:
            raise ValueError('At most one existing saved estimate profile is supported')
        return self


class CustomerProfileUserMap(ArtifactModel):
    schema_version: Literal[1]
    training_source_sha256: StrictStr = Field(pattern=SHA256_PATTERN)
    test_population_sha256: StrictStr = Field(pattern=SHA256_PATTERN)
    profile_to_user_id: dict[StrictStr, StrictStr] = Field(min_length=1, max_length=MAX_PROFILES)

    @model_validator(mode='after')
    def validate_mapping(self):
        refs = self.profile_to_user_id.keys()
        user_ids = self.profile_to_user_id.values()
        if (any(not re.fullmatch(PROFILE_REF_PATTERN, ref) for ref in refs)
                or any(not user_id or len(user_id) > 256 for user_id in user_ids)
                or len(user_ids) != len(set(user_ids))):
            raise ValueError('Profile user map is invalid')
        return self


class CustomerDirectoryUnavailable(ValueError):
    pass


def _load_artifact(path_text: str, expected: tuple[int, int, int, int]) -> CustomerProfileDirectoryArtifact:
    descriptor = -1
    try:
        descriptor = os.open(path_text, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
        with os.fdopen(descriptor, 'rb') as stream:
            descriptor = -1
            info = os.fstat(stream.fileno())
            signature = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)
            if (not stat.S_ISREG(info.st_mode) or signature != expected
                    or info.st_size > MAX_ARTIFACT_BYTES):
                raise CustomerDirectoryUnavailable('Customer profiles are unavailable')
            content = stream.read(MAX_ARTIFACT_BYTES + 1)
        if len(content) > MAX_ARTIFACT_BYTES:
            raise CustomerDirectoryUnavailable('Customer profiles are unavailable')
        payload = json.loads(content.decode('utf-8'))
        return CustomerProfileDirectoryArtifact.model_validate(payload)
    except CustomerDirectoryUnavailable:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError, TypeError, ValueError):
        raise CustomerDirectoryUnavailable('Customer profiles are unavailable') from None
    finally:
        if descriptor >= 0:
            os.close(descriptor)


@lru_cache(maxsize=4)
def _cached_artifact(path_text: str, expected: tuple[int, int, int, int]) -> CustomerProfileDirectoryArtifact:
    return _load_artifact(path_text, expected)


def load_customer_profile_artifact(path: Path) -> CustomerProfileDirectoryArtifact:
    try:
        path_text = str(path.absolute())
        info = os.stat(path_text, follow_symlinks=False)
        signature = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_ARTIFACT_BYTES:
            raise CustomerDirectoryUnavailable('Customer profiles are unavailable')
        return _cached_artifact(path_text, signature)
    except CustomerDirectoryUnavailable:
        raise
    except OSError:
        raise CustomerDirectoryUnavailable('Customer profiles are unavailable') from None


def _load_user_map(path_text: str, expected: tuple[int, int, int, int]) -> CustomerProfileUserMap:
    descriptor = -1
    try:
        descriptor = os.open(path_text, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
        with os.fdopen(descriptor, 'rb') as stream:
            descriptor = -1
            info = os.fstat(stream.fileno())
            signature = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)
            if (not stat.S_ISREG(info.st_mode) or signature != expected
                    or info.st_size > MAX_USER_MAP_BYTES or info.st_mode & 0o077):
                raise CustomerDirectoryUnavailable('Customer profile model data are unavailable')
            content = stream.read(MAX_USER_MAP_BYTES + 1)
        if len(content) > MAX_USER_MAP_BYTES:
            raise CustomerDirectoryUnavailable('Customer profile model data are unavailable')
        payload = json.loads(content.decode('utf-8'))
        return CustomerProfileUserMap.model_validate(payload)
    except CustomerDirectoryUnavailable:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError, TypeError, ValueError):
        raise CustomerDirectoryUnavailable('Customer profile model data are unavailable') from None
    finally:
        if descriptor >= 0:
            os.close(descriptor)


@lru_cache(maxsize=2)
def _cached_user_map(path_text: str, expected: tuple[int, int, int, int]) -> CustomerProfileUserMap:
    return _load_user_map(path_text, expected)


def load_customer_profile_user_map(path: Path, expected_training_sha256: str,
                                   expected_test_sha256: str) -> CustomerProfileUserMap:
    try:
        path_text = str(path.absolute())
        info = os.stat(path_text, follow_symlinks=False)
        signature = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)
        if (not stat.S_ISREG(info.st_mode) or info.st_size > MAX_USER_MAP_BYTES
                or info.st_mode & 0o077):
            raise CustomerDirectoryUnavailable('Customer profile model data are unavailable')
        user_map = _cached_user_map(path_text, signature)
        if (user_map.training_source_sha256 != expected_training_sha256
                or user_map.test_population_sha256 != expected_test_sha256):
            raise CustomerDirectoryUnavailable('Customer profile model data are unavailable')
        return user_map
    except CustomerDirectoryUnavailable:
        raise
    except OSError:
        raise CustomerDirectoryUnavailable('Customer profile model data are unavailable') from None
