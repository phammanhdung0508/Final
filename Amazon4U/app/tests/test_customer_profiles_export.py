import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from backend.export_customer_profiles import (
    EXPECTED_TEST_PROFILE_COUNT,
    TEST_SHA256,
    TRAINING_SHA256,
    build_artifact,
    build_artifacts,
    sha256_file,
    write_artifact_once,
    write_profile_artifacts_once,
)
from backend.voc.customer_profiles import CustomerProfileDirectoryArtifact
from pydantic import ValidationError


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['user_id', 'parent_asin', 'rating', 'timestamp'])
        writer.writeheader()
        writer.writerows(rows)


def history_sha256(rows):
    payload = [
        {'parent_asin': row['parent_asin'], 'rating': int(row['rating']), 'timestamp_ms': int(row['timestamp'])}
        for row in rows
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def training_rows():
    return [
        {'user_id': 'private-user-a', 'parent_asin': 'A000000001', 'rating': 5, 'timestamp': 100},
        {'user_id': 'private-user-b', 'parent_asin': 'B000000002', 'rating': 2, 'timestamp': 200},
        {'user_id': 'private-user-a', 'parent_asin': 'C000000003', 'rating': 3, 'timestamp': 300},
        {'user_id': 'private-user-a', 'parent_asin': 'D000000004', 'rating': 4, 'timestamp': 400},
        {'user_id': 'private-user-b', 'parent_asin': 'E000000005', 'rating': 1, 'timestamp': 500},
    ]


def test_export_uses_test_profile_membership_but_only_training_values(tmp_path):
    training = tmp_path / 'training.csv'
    test = tmp_path / 'test.csv'
    rows = training_rows()
    write_csv(training, rows)
    write_csv(test, [
        {'user_id': 'private-user-a', 'parent_asin': 'TESTLEAK001', 'rating': 'not-a-rating', 'timestamp': 'not-a-time'},
        {'user_id': 'private-user-b', 'parent_asin': 'TESTLEAK002', 'rating': '5.0', 'timestamp': '999999'},
    ])
    supported_sha256 = history_sha256([row for row in rows if row['user_id'] == 'private-user-a'])
    with patch('backend.export_customer_profiles.load_preference_artifact', return_value=SimpleNamespace(
            history_provenance=SimpleNamespace(history_sha256=supported_sha256))):
        artifact = build_artifact(training, test, tmp_path / 'preferences.json')

    profiles = artifact.profiles
    assert len(profiles) == artifact.provenance.test_profile_count == 2
    assert len({profile.profile_ref for profile in profiles}) == 2
    supported = [profile for profile in profiles if profile.recommendations_available]
    assert len(supported) == 1
    by_count = {profile.recorded_rating_events: profile for profile in profiles}
    assert by_count[3].rating_counts == {'1': 0, '2': 0, '3': 1, '4': 1, '5': 1}
    assert by_count[3].latest_history_timestamp_ms == 400
    assert by_count[2].rating_counts == {'1': 1, '2': 1, '3': 0, '4': 0, '5': 0}
    serialized = json.dumps(artifact.model_dump(mode='json'))
    for secret in ('private-user-a', 'private-user-b', 'TESTLEAK001', 'TESTLEAK002',
                   'not-a-rating', 'not-a-time', '999999'):
        assert secret not in serialized
    assert 'parent_asin' not in serialized and 'user_id' not in serialized


def test_export_builds_private_user_map_and_writes_both_artifacts_once(tmp_path):
    training = tmp_path / 'training.csv'
    test = tmp_path / 'test.csv'
    rows = training_rows()
    write_csv(training, rows)
    write_csv(test, [
        {'user_id': 'private-user-a', 'parent_asin': 'TESTLEAK001', 'rating': 'ignored', 'timestamp': 'ignored'},
        {'user_id': 'private-user-b', 'parent_asin': 'TESTLEAK002', 'rating': 'ignored', 'timestamp': 'ignored'},
    ])
    supported_sha256 = history_sha256([row for row in rows if row['user_id'] == 'private-user-a'])
    with patch('backend.export_customer_profiles.load_preference_artifact', return_value=SimpleNamespace(
            history_provenance=SimpleNamespace(history_sha256=supported_sha256))):
        artifact, user_map = build_artifacts(training, test, tmp_path / 'preferences.json')
    assert set(user_map.profile_to_user_id.values()) == {'private-user-a', 'private-user-b'}
    assert set(user_map.profile_to_user_id) == {profile.profile_ref for profile in artifact.profiles}
    assert 'private-user-a' not in json.dumps(artifact.model_dump(mode='json'))
    directory_path = tmp_path / 'customer-profiles-v2.json'
    map_path = tmp_path / 'customer-profile-users-v1.json'
    directory_sha256, map_sha256 = write_profile_artifacts_once(directory_path, artifact, map_path, user_map)
    assert sha256_file(directory_path) == directory_sha256
    assert sha256_file(map_path) == map_sha256
    assert directory_path.stat().st_mode & 0o777 == 0o600
    assert map_path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError, match='Refusing to overwrite'):
        write_profile_artifacts_once(directory_path, artifact, map_path, user_map)


def test_export_rejects_a_test_profile_without_training_history(tmp_path):
    training = tmp_path / 'training.csv'
    test = tmp_path / 'test.csv'
    rows = training_rows()[:1]
    write_csv(training, rows)
    write_csv(test, [
        {'user_id': 'private-user-a', 'parent_asin': 'TESTLEAK001', 'rating': 'hidden', 'timestamp': 'hidden'},
        {'user_id': 'missing-private-user', 'parent_asin': 'TESTLEAK002', 'rating': 'hidden', 'timestamp': 'hidden'},
    ])
    supported_sha256 = history_sha256(rows)
    with patch('backend.export_customer_profiles.load_preference_artifact', return_value=SimpleNamespace(
            history_provenance=SimpleNamespace(history_sha256=supported_sha256))):
        with pytest.raises(ValueError, match='1 test profiles have no training history') as error:
            build_artifact(training, test, tmp_path / 'preferences.json')
    assert 'missing-private-user' not in str(error.value)


def test_customer_profile_artifact_rejects_duplicate_refs_and_inconsistent_counts():
    now = datetime.now(timezone.utc)
    profile = {
        'profile_ref': 'a' * 16, 'recorded_rating_events': 1, 'latest_history_timestamp_ms': 100,
        'rating_counts': {'1': 0, '2': 0, '3': 0, '4': 0, '5': 1},
        'recommendations_available': False,
    }
    payload = {
        'schema_version': 1, 'generated_at_utc': now,
        'provenance': {
            'training_source_name': 'Musical Instruments 5-core last_out training split',
            'training_source_sha256': 'a' * 64,
            'test_population_source_name': 'Musical Instruments 5-core last_out test profile membership',
            'test_population_sha256': 'b' * 64, 'test_profile_count': 2,
        },
        'profiles': [profile, profile],
    }
    with pytest.raises(ValidationError, match='unique'):
        CustomerProfileDirectoryArtifact.model_validate(payload)
    payload['profiles'] = [{**profile, 'profile_ref': 'b' * 16, 'rating_counts': {'1': 0}}]
    payload['provenance']['test_profile_count'] = 1
    with pytest.raises(ValidationError):
        CustomerProfileDirectoryArtifact.model_validate(payload)


def test_profile_artifact_write_is_private_and_refuses_overwrite(tmp_path):
    now = datetime.now(timezone.utc)
    artifact = CustomerProfileDirectoryArtifact.model_validate({
        'schema_version': 1, 'generated_at_utc': now,
        'provenance': {
            'training_source_name': 'Musical Instruments 5-core last_out training split',
            'training_source_sha256': 'a' * 64,
            'test_population_source_name': 'Musical Instruments 5-core last_out test profile membership',
            'test_population_sha256': 'b' * 64, 'test_profile_count': 1,
        },
        'profiles': [{
            'profile_ref': 'a' * 16, 'recorded_rating_events': 1, 'latest_history_timestamp_ms': 100,
            'rating_counts': {'1': 0, '2': 0, '3': 0, '4': 0, '5': 1},
            'recommendations_available': False,
        }],
    })
    output = tmp_path / 'customer-profiles-v1.json'
    expected_hash = write_artifact_once(output, artifact)
    original = output.read_bytes()
    assert hashlib.sha256(original).hexdigest() == expected_hash == sha256_file(output)
    assert output.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError, match='Refusing to overwrite'):
        write_artifact_once(output, artifact)
    assert output.read_bytes() == original


def find_main_root():
    for candidate in Path(__file__).resolve().parents:
        if (candidate / 'data/raw/benchmark/5core/last_out/Musical_Instruments.train.csv').is_file():
            return candidate
    return Path(__file__).resolve().parents[2]


MAIN_ROOT = find_main_root()


def test_pinned_real_cohort_contains_every_test_profile_and_no_held_out_fields():
    training = MAIN_ROOT / 'data/raw/benchmark/5core/last_out/Musical_Instruments.train.csv'
    test = MAIN_ROOT / 'data/raw/benchmark/5core/last_out/Musical_Instruments.test.csv'
    preferences = Path(__file__).resolve().parents[1] / 'data/recommendation-preferences-v1.json'
    if not all(path.is_file() for path in (training, test, preferences)):
        pytest.skip('Pinned local split and estimate artifacts are not available')
    artifact = build_artifact(
        training, test, preferences, expected_training_sha256=TRAINING_SHA256,
        expected_test_sha256=TEST_SHA256, expected_profile_count=EXPECTED_TEST_PROFILE_COUNT,
    )
    payload = json.dumps(artifact.model_dump(mode='json'))
    assert len(artifact.profiles) == 57_439
    assert artifact.provenance.test_profile_count == 57_439
    assert sum(profile.recommendations_available for profile in artifact.profiles) == 1
    assert min(profile.recorded_rating_events for profile in artifact.profiles) == 3
    assert max(profile.recorded_rating_events for profile in artifact.profiles) == 286
    assert sum(profile.recorded_rating_events for profile in artifact.profiles) == 396_958
    assert 'user_id' not in payload and 'parent_asin' not in payload
    assert 'rating"' not in payload and 'timestamp"' not in payload
    assert all(len(profile.profile_ref) == 16 for profile in artifact.profiles)
