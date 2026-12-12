"""Build the staff-only anonymous test-cohort directory from training history."""

from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from .voc.customer_profiles import (
    MAX_ARTIFACT_BYTES,
    MAX_USER_MAP_BYTES,
    CustomerProfileDirectoryArtifact,
    CustomerProfileUserMap,
)
from .voc.recommendation_preferences import load_preference_artifact


OUTPUT_NAME = 'customer-profiles-v2.json'
USER_MAP_OUTPUT_NAME = 'customer-profile-users-v1.json'
TRAINING_SHA256 = '57011953cb95406af0656fc273b948e03f72301ff987d75774bcf813b7ebc76c'
TEST_SHA256 = 'f6a47056a50746e30c48ecb4f12dc8569f5857dd3edffb6bf3ea4c8e8395ef3e'
EXPECTED_TEST_PROFILE_COUNT = 57_439
CSV_FIELDS = ['user_id', 'parent_asin', 'rating', 'timestamp']
ASIN = re.compile(r'^[A-Z0-9]{10}$')
PROFILE_REF_BYTES = 8


@dataclass(slots=True)
class ProfileAccumulator:
    recorded_rating_events: int = 0
    latest_history_timestamp_ms: int = 0
    rating_counts: list[int] = field(default_factory=lambda: [0, 0, 0, 0, 0])
    history_digest: object = field(default_factory=hashlib.sha256)

    def add(self, parent_asin: str, rating: int, timestamp_ms: int) -> None:
        if self.recorded_rating_events == 0:
            self.history_digest.update(b'[')
        else:
            self.history_digest.update(b',')
        event = {'parent_asin': parent_asin, 'rating': rating, 'timestamp_ms': timestamp_ms}
        encoded = json.dumps(event, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('utf-8')
        self.history_digest.update(encoded)
        self.recorded_rating_events += 1
        self.rating_counts[rating - 1] += 1
        self.latest_history_timestamp_ms = max(self.latest_history_timestamp_ms, timestamp_ms)

    def history_sha256(self) -> str:
        if self.recorded_rating_events == 0:
            raise ValueError('A test profile has no training history')
        digest = self.history_digest.copy()
        digest.update(b']')
        return digest.hexdigest()


def _is_linked_worktree(project_root: Path) -> bool:
    marker = project_root.parent / '.git'
    return marker.is_file() and not marker.is_symlink()


def sha256_file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError('A required customer-profile source is missing or not a regular file')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _read_test_profile_ids(test_csv: Path) -> set[str]:
    profile_ids: set[str] = set()
    with test_csv.open('r', newline='', encoding='utf-8') as stream:
        reader = csv.reader(stream)
        if next(reader, None) != CSV_FIELDS:
            raise ValueError('Test CSV columns do not match the pinned Musical Instruments split')
        for row in reader:
            if len(row) != len(CSV_FIELDS) or not row[0]:
                raise ValueError('Test CSV has an invalid profile-membership row')
            profile_ids.add(row[0])
    if not profile_ids:
        raise ValueError('Test profile membership is empty')
    return profile_ids


def _training_event(row: list[str]) -> tuple[str, str, int, int]:
    if len(row) != len(CSV_FIELDS):
        raise ValueError('Training CSV has an invalid row')
    user_id, parent_asin, rating_text, timestamp_text = row
    if not user_id or not ASIN.fullmatch(parent_asin):
        raise ValueError('Training CSV has an invalid profile or product row')
    try:
        rating_value = float(rating_text)
        timestamp_ms = int(timestamp_text)
    except (ValueError, OverflowError) as error:
        raise ValueError('Training CSV has an invalid rating or timestamp') from error
    if (not math.isfinite(rating_value) or rating_value not in (1, 2, 3, 4, 5)
            or str(timestamp_ms) != timestamp_text.strip() or timestamp_ms <= 0):
        raise ValueError('Training CSV has an invalid rating or timestamp')
    return user_id, parent_asin, int(rating_value), timestamp_ms


def _new_profile_ref(used: set[str]) -> str:
    reference = base64.b16encode(os.urandom(PROFILE_REF_BYTES)).decode('ascii').lower()
    while reference in used:
        reference = base64.b16encode(os.urandom(PROFILE_REF_BYTES)).decode('ascii').lower()
    used.add(reference)
    return reference


def build_artifacts(training_csv: Path, test_csv: Path, preferences_artifact: Path, *,
                    expected_training_sha256: str | None = None,
                    expected_test_sha256: str | None = None,
                    expected_profile_count: int | None = None) -> tuple[CustomerProfileDirectoryArtifact, CustomerProfileUserMap]:
    training_sha256 = sha256_file(training_csv)
    test_sha256 = sha256_file(test_csv)
    if expected_training_sha256 is not None and training_sha256 != expected_training_sha256:
        raise ValueError('Training CSV SHA-256 does not match the approved source')
    if expected_test_sha256 is not None and test_sha256 != expected_test_sha256:
        raise ValueError('Test CSV SHA-256 does not match the approved profile-membership source')

    try:
        supported_history_sha256 = load_preference_artifact(preferences_artifact).history_provenance.history_sha256
    except ValueError as error:
        raise ValueError('The existing recommendation-estimate artifact is unavailable') from error

    test_profile_ids = _read_test_profile_ids(test_csv)
    if expected_profile_count is not None and len(test_profile_ids) != expected_profile_count:
        raise ValueError('Distinct test-profile count does not match the approved cohort')

    accumulators: dict[str, ProfileAccumulator] = {}
    with training_csv.open('r', newline='', encoding='utf-8') as stream:
        reader = csv.reader(stream)
        if next(reader, None) != CSV_FIELDS:
            raise ValueError('Training CSV columns do not match the pinned Musical Instruments split')
        for row in reader:
            if not row or row[0] not in test_profile_ids:
                continue
            user_id, parent_asin, rating, timestamp_ms = _training_event(row)
            accumulators.setdefault(user_id, ProfileAccumulator()).add(parent_asin, rating, timestamp_ms)

    missing_profiles = test_profile_ids.difference(accumulators)
    if missing_profiles:
        raise ValueError(f'{len(missing_profiles)} test profiles have no training history')

    supported_ids = [user_id for user_id, accumulator in accumulators.items()
                     if accumulator.history_sha256() == supported_history_sha256]
    if len(supported_ids) != 1:
        raise ValueError('The existing estimate profile does not uniquely match a test-cohort training history')
    supported_user_id = supported_ids[0]
    used_refs: set[str] = set()
    profile_to_user_id: dict[str, str] = {}
    profiles = []
    for user_id, accumulator in accumulators.items():
        profile_ref = _new_profile_ref(used_refs)
        profile_to_user_id[profile_ref] = user_id
        profiles.append({
            'profile_ref': profile_ref,
            'recorded_rating_events': accumulator.recorded_rating_events,
            'latest_history_timestamp_ms': accumulator.latest_history_timestamp_ms,
            'rating_counts': {str(rating): accumulator.rating_counts[rating - 1] for rating in range(1, 6)},
            'recommendations_available': user_id == supported_user_id,
        })
    profiles.sort(key=lambda profile: (-profile['recorded_rating_events'],
                                       -profile['latest_history_timestamp_ms'], profile['profile_ref']))

    artifact = CustomerProfileDirectoryArtifact.model_validate({
        'schema_version': 1,
        'generated_at_utc': dt.datetime.now(dt.timezone.utc),
        'provenance': {
            'training_source_name': 'Musical Instruments 5-core last_out training split',
            'training_source_sha256': training_sha256,
            'test_population_source_name': 'Musical Instruments 5-core last_out test profile membership',
            'test_population_sha256': test_sha256,
            'test_profile_count': len(test_profile_ids),
        },
        'profiles': profiles,
    })
    if (sha256_file(training_csv) != training_sha256
            or sha256_file(test_csv) != test_sha256):
        raise ValueError('A customer-profile source changed during export')
    user_map = CustomerProfileUserMap.model_validate({
        'schema_version': 1,
        'training_source_sha256': training_sha256,
        'test_population_sha256': test_sha256,
        'profile_to_user_id': profile_to_user_id,
    })
    return artifact, user_map


def build_artifact(training_csv: Path, test_csv: Path, preferences_artifact: Path, *,
                   expected_training_sha256: str | None = None,
                   expected_test_sha256: str | None = None,
                   expected_profile_count: int | None = None) -> CustomerProfileDirectoryArtifact:
    return build_artifacts(
        training_csv, test_csv, preferences_artifact,
        expected_training_sha256=expected_training_sha256,
        expected_test_sha256=expected_test_sha256,
        expected_profile_count=expected_profile_count,
    )[0]


def write_artifact_once(output: Path, artifact: CustomerProfileDirectoryArtifact) -> str:
    if output.exists() or output.is_symlink():
        raise FileExistsError('Refusing to overwrite an existing customer-profile artifact')
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(artifact.model_dump(mode='json'), ensure_ascii=True,
                        allow_nan=False, separators=(',', ':')).encode('utf-8') + b'\n'
    from .voc.customer_profiles import MAX_ARTIFACT_BYTES

    if len(payload) > MAX_ARTIFACT_BYTES:
        raise ValueError('Customer-profile artifact exceeds its maximum size')
    descriptor, temp_name = tempfile.mkstemp(prefix=f'.{OUTPUT_NAME}.', suffix='.tmp', dir=output.parent)
    temp_path = Path(temp_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp_path, output)
        directory = os.open(output.parent, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return hashlib.sha256(payload).hexdigest()
    finally:
        temp_path.unlink(missing_ok=True)


def write_profile_artifacts_once(output: Path, artifact: CustomerProfileDirectoryArtifact,
                                 user_map_output: Path, user_map: CustomerProfileUserMap) -> tuple[str, str]:
    if output.absolute() == user_map_output.absolute() or output.parent.absolute() != user_map_output.parent.absolute():
        raise ValueError('Customer profile and private model-map outputs must be distinct files in app/data')
    if any(path.exists() or path.is_symlink() for path in (output, user_map_output)):
        raise FileExistsError('Refusing to overwrite an existing customer-profile artifact')
    payloads = (
        (output, json.dumps(artifact.model_dump(mode='json'), ensure_ascii=True,
                            allow_nan=False, separators=(',', ':')).encode('utf-8') + b'\n', MAX_ARTIFACT_BYTES),
        (user_map_output, json.dumps(user_map.model_dump(mode='json'), ensure_ascii=True,
                                     allow_nan=False, separators=(',', ':')).encode('utf-8') + b'\n',
         MAX_USER_MAP_BYTES),
    )
    if any(len(payload) > limit for _, payload, limit in payloads):
        raise ValueError('Customer profile artifacts exceed their maximum size')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: list[Path] = []
    created: list[Path] = []
    try:
        for path, payload, _ in payloads:
            descriptor, temp_name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
            temp_path = Path(temp_name)
            temporary.append(temp_path)
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, 'wb') as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        for temp_path, (path, _, _) in zip(temporary, payloads, strict=True):
            os.link(temp_path, path)
            created.append(path)
        directory = os.open(output.parent, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return tuple(hashlib.sha256(payload).hexdigest() for _, payload, _ in payloads)
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True,
                        help='Read-only main Amazon4U checkout with the pinned train and test CSVs')
    parser.add_argument('--preferences-artifact', type=Path,
                        default=PROJECT_ROOT / 'app/data/recommendation-preferences-v1.json',
                        help='Existing local estimate artifact used only to mark its supported profile')
    parser.add_argument('--output', type=Path, required=True,
                        help='Fresh worktree app/data/customer-profiles-v2.json path')
    parser.add_argument('--user-map-output', type=Path, required=True,
                        help='Private app/data/customer-profile-users-v1.json model lookup path')
    args = parser.parse_args()
    if not _is_linked_worktree(PROJECT_ROOT):
        parser.error('Generation is restricted to an isolated linked worktree; the main checkout is read-only')
    if _is_linked_worktree(args.source_root.resolve()):
        parser.error('The source root must be the read-only main checkout, not another worktree')
    expected_output = PROJECT_ROOT / 'app' / 'data' / OUTPUT_NAME
    expected_user_map = PROJECT_ROOT / 'app' / 'data' / USER_MAP_OUTPUT_NAME
    if (args.output.absolute() != expected_output.absolute()
            or args.user_map_output.absolute() != expected_user_map.absolute()
            or expected_output.parent.is_symlink()):
        parser.error('Outputs must be the versioned customer artifacts inside this worktree app/data directory')
    if any(path.exists() or path.is_symlink() for path in (args.output, args.user_map_output)):
        parser.error('An output already exists; use a fresh worktree/output path')
    dataset = args.source_root.resolve() / 'data/raw/benchmark/5core/last_out'
    training_csv = dataset / 'Musical_Instruments.train.csv'
    test_csv = dataset / 'Musical_Instruments.test.csv'
    try:
        artifact, user_map = build_artifacts(
            training_csv, test_csv, args.preferences_artifact,
            expected_training_sha256=TRAINING_SHA256,
            expected_test_sha256=TEST_SHA256,
            expected_profile_count=EXPECTED_TEST_PROFILE_COUNT,
        )
        output_sha256, user_map_sha256 = write_profile_artifacts_once(
            args.output, artifact, args.user_map_output, user_map)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps({
        'output': str(args.output.resolve()),
        'sha256': output_sha256,
        'private_user_map_output': str(args.user_map_output.resolve()),
        'private_user_map_sha256': user_map_sha256,
        'profile_count': len(artifact.profiles),
        'profiles_with_saved_estimates': sum(profile.recommendations_available for profile in artifact.profiles),
        'test_population_sha256': artifact.provenance.test_population_sha256,
        'training_source_sha256': artifact.provenance.training_source_sha256,
    }, indent=2))


if __name__ == '__main__':
    main()
