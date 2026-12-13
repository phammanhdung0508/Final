import csv
import hashlib
import json
from pathlib import Path

from scripts.recommendation_evaluation import TrainingContext


TRAINING_HEADER = ['user_id', 'parent_asin', 'rating', 'timestamp']


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def load_training_rows(dataset: Path, manifest_sha256: str):
    manifest_path = dataset / 'profiling-data-manifest.json'
    if sha256_file(manifest_path) != manifest_sha256:
        raise ValueError('Training dataset manifest differs from the pinned manifest')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('category') != 'Musical_Instruments':
        raise ValueError('Training dataset category is not Musical Instruments')
    name = f"{manifest['category']}.train.csv"
    record = manifest.get('files', {}).get(name)
    if not isinstance(record, dict):
        raise ValueError('Training split is missing from the pinned dataset manifest')
    path = dataset / name
    if path.stat().st_size != record.get('bytes') or sha256_file(path) != record.get('sha256'):
        raise ValueError('Training split differs from the pinned dataset manifest')
    rows = []
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != TRAINING_HEADER:
            raise ValueError('Unexpected training split header')
        for row in reader:
            rows.append((row['user_id'], row['parent_asin'], float(row['rating']), int(row['timestamp'])))
    return rows


class TrainingOnlyData:
    def __init__(self, train):
        self.train = train

    def context(self, condition):
        return TrainingContext(self.train, condition=condition)
