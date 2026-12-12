import argparse
import gzip
import hashlib
import json
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import duckdb

from .models import FeedbackRecord
from .store import initialize_store, set_metadata, upsert_feedback
from .topics import load_topic_config, match_topics


DEFAULT_TOPICS = Path(__file__).with_name('topics.json')
BATCH_SIZE = 500


@dataclass(frozen=True)
class IngestResult:
    records_processed: int
    database_rows: int
    products_loaded: int


def _file_sha256(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def _product_titles(review_dir: Path, metadata_paths: Iterable[Path]) -> dict[str, str]:
    product_types = json.loads((review_dir / 'products.json').read_text(encoding='utf-8'))
    product_ids = sorted(product_types)
    if not product_ids:
        raise ValueError('Review extract has no product IDs')
    paths = [str(path.resolve()) for path in metadata_paths]
    if not paths or any(not Path(path).is_file() for path in paths):
        raise FileNotFoundError('At least one product metadata Parquet file is required')
    with closing(duckdb.connect(config={'memory_limit': '512MB', 'threads': '1', 'temp_directory': ''})) as source:
        rows = source.execute('''SELECT parent_asin, min(title) AS title FROM read_parquet(?)
            WHERE parent_asin IN (SELECT unnest(?)) GROUP BY parent_asin''', [paths, product_ids]).fetchall()
    titles = {asin: title.strip() for asin, title in rows if isinstance(title, str) and title.strip()}
    missing = sorted(set(product_ids) - titles.keys())
    if missing:
        raise ValueError(f'Missing product titles for {len(missing)} review products')
    return titles


def _record(raw: dict, source_id: str, titles: dict[str, str]) -> FeedbackRecord:
    product_id = raw.get('parent_asin')
    rating = raw.get('rating')
    timestamp = raw.get('timestamp')
    verified = raw.get('verified_purchase')
    helpful = raw.get('helpful_vote')
    if not isinstance(product_id, str) or product_id not in titles:
        raise ValueError('Review product ID has no matching item metadata')
    if type(rating) not in (int, float) or rating not in (1, 2, 3, 4, 5):
        raise ValueError(f'Invalid rating for review of {product_id}')
    if type(timestamp) is not int or timestamp <= 0:
        raise ValueError(f'Invalid timestamp for review of {product_id}')
    if type(verified) is not bool:
        raise ValueError(f'Invalid verified_purchase value for review of {product_id}')
    if helpful is None:
        helpful = 0
    if type(helpful) is not int or helpful < 0:
        raise ValueError(f'Invalid helpful_vote value for review of {product_id}')
    title, text = raw.get('title'), raw.get('text')
    if title is not None and not isinstance(title, str) or text is not None and not isinstance(text, str):
        raise ValueError(f'Invalid review text for {product_id}')
    return FeedbackRecord(
        id=source_id, source='amazon_review', product_id=product_id, product_title=titles[product_id],
        rating=int(rating), title=title or '', text=text or '', created_at_ms=timestamp,
        verified=verified, helpful_votes=helpful,
    )


def ingest_reviews(review_dir: Path, metadata_paths: Iterable[Path], output: Path,
                   *, limit: int | None = None, topics_path: Path = DEFAULT_TOPICS) -> IngestResult:
    review_dir = review_dir.resolve()
    review_path = review_dir / 'reviews.jsonl.gz'
    manifest_path = review_dir / 'manifest.json'
    if not review_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError('Expected reviews.jsonl.gz and manifest.json in the review extract')
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('Limit must be a positive integer')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    source_revision = manifest.get('source_revision')
    if not isinstance(source_revision, str) or not source_revision:
        raise ValueError('Review manifest has no source revision')
    review_sha = _file_sha256(review_path)
    titles = _product_titles(review_dir, metadata_paths)
    topic_config = load_topic_config(topics_path)
    topic_sha = _file_sha256(topics_path)
    initialize_store(output)
    with closing(sqlite3.connect(output, timeout=30)) as db:
        db.execute('PRAGMA foreign_keys=ON')
        existing = dict(db.execute('SELECT key, value FROM voc_metadata'))
        for key, value in (('source_revision', source_revision), ('reviews_sha256', review_sha),
                           ('topic_config_sha256', topic_sha)):
            previous = existing.get(key)
            if previous is not None and previous != value:
                raise ValueError(f'{key} changed; ingest into a new VOC database to keep one source version')
        with db:
            set_metadata(db, {'source_revision': source_revision, 'reviews_sha256': review_sha,
                              'topic_config_sha256': topic_sha})
        processed = 0
        batch = []
        with gzip.open(review_path, 'rt', encoding='utf-8') as source:
            for line_number, line in enumerate(source, start=1):
                if limit is not None and processed >= limit:
                    break
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError(f'Invalid review record at line {line_number}')
                source_id = hashlib.sha256(
                    f'{source_revision}:{review_sha}:{line_number}'.encode('utf-8')).hexdigest()
                record = _record(raw, source_id, titles)
                matches = match_topics(record.title, record.text, topic_config.rules)
                batch.append((record, matches))
                processed += 1
                if len(batch) >= BATCH_SIZE:
                    with db:
                        for saved, matched in batch:
                            upsert_feedback(db, saved, matched)
                    batch.clear()
        if batch:
            with db:
                for saved, matched in batch:
                    upsert_feedback(db, saved, matched)
        database_rows = db.execute('SELECT count(*) FROM voc_feedback').fetchone()[0]
    return IngestResult(processed, database_rows, len(titles))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Load the local Musical Instruments review extract into the VOC store')
    parser.add_argument('--reviews', type=Path, required=True, help='Directory containing reviews.jsonl.gz, products.json, and manifest.json')
    parser.add_argument('--metadata', type=Path, nargs='+', required=True, help='Musical Instruments item metadata Parquet files')
    parser.add_argument('--output', type=Path, required=True, help='Separate SQLite VOC database')
    parser.add_argument('--topics', type=Path, default=DEFAULT_TOPICS)
    parser.add_argument('--limit', type=int, help='Import at most this many source rows for development')
    args = parser.parse_args(argv)
    result = ingest_reviews(args.reviews, args.metadata, args.output, limit=args.limit, topics_path=args.topics)
    print(f'{args.output}: processed {result.records_processed} reviews, '
          f'{result.database_rows} total rows, {result.products_loaded} product titles')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
