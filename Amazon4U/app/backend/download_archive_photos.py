"""Prepare and resume one local photo per archived listing. No network at app runtime."""
import argparse
import fcntl
import json
import re
import shutil
import signal
import sqlite3
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event, Lock

from .photo_sources import AMAZON_JPEG


APP = Path(__file__).resolve().parents[1]
DB_NAME = 'archive-photo-queue.sqlite'
ASIN = re.compile(r'[A-Z0-9]{10}')
MIN_FREE_BYTES = 20 * 1024**3
MAX_IMAGE_BYTES = 5_000_000
BATCH = 24
SCHEMA = '''
CREATE TABLE IF NOT EXISTS inputs (id INTEGER PRIMARY KEY CHECK (id=1), signature TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS queue (
    asin TEXT PRIMARY KEY, urls TEXT NOT NULL, status TEXT NOT NULL,
    bytes INTEGER NOT NULL DEFAULT 0, source TEXT, detail TEXT
);
CREATE INDEX IF NOT EXISTS queue_pending ON queue(asin DESC) WHERE status IN ('pending','retry');
'''


def fingerprint(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


def listing_urls(images):
    # Prefer the main photo, then another photo of this listing. Skip swatches and charts.
    primary = [image for image in images if image.get('variant') == 'MAIN']
    alternates = [image for image in images if re.fullmatch(r'PT\d+|BACK', image.get('variant') or '')]
    for image in primary + alternates:
        values = (image.get(key) for key in ('large', 'hi_res', 'thumb'))
        if urls := list(dict.fromkeys(value for value in values if isinstance(value, str) and AMAZON_JPEG.fullmatch(value))):
            return urls
    return []


def jpeg_size(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_IMAGE_BYTES:
        return 0
    with path.open('rb') as image:
        if image.read(3) != b'\xff\xd8\xff':
            return 0
    result = subprocess.run(['identify', '-limit', 'memory', '32MiB', '-limit', 'map', '64MiB',
                             '-limit', 'disk', '0', '-format', '%m %wx%h', f'JPEG:{path}'],
                            capture_output=True, text=True, timeout=10)
    match = re.fullmatch(r'JPEG (\d+)x(\d+)', result.stdout)
    return path.stat().st_size if result.returncode == 0 and match and all(0 < int(n) <= 5000 for n in match.groups()) else 0


def prepare_queue(db, catalog, metadata, photo_dir):
    signature = json.dumps([fingerprint(catalog), fingerprint(metadata)])
    saved = db.execute('SELECT signature FROM inputs WHERE id=1').fetchone()
    if saved:
        if saved[0] != signature:
            raise ValueError('The archive inputs changed. Keep this queue and use a separate photo directory for the new snapshot.')
        return
    with closing(sqlite3.connect(catalog.resolve().as_uri() + '?mode=ro', uri=True)) as local:
        ids = {row[0] for row in local.execute('SELECT parent_asin FROM products')}
    if not ids or any(not ASIN.fullmatch(asin) for asin in ids):
        raise ValueError('Archive contains missing or invalid listing IDs')
    found = {}
    with metadata.open(encoding='utf-8') as rows:
        for line in rows:
            row = json.loads(line)
            asin = row.get('parent_asin')
            if asin in ids and asin not in found and (urls := listing_urls(row.get('images') or [])):
                found[asin] = urls
    if signature != json.dumps([fingerprint(catalog), fingerprint(metadata)]):
        raise ValueError('The source files changed while preparing the queue')

    def entries():
        for asin in sorted(ids):
            path = photo_dir / f'{asin}.jpg'
            urls = found.get(asin, [])
            if path.is_file() or path.is_symlink():
                size = jpeg_size(path)
                status = 'existing' if size else 'invalid_existing'
            else:
                size, status = 0, 'pending' if urls else 'no_source'
            yield asin, json.dumps(urls), status, size

    with db:
        db.executemany('INSERT INTO queue(asin,urls,status,bytes) VALUES (?,?,?,?)', entries())
        db.execute('INSERT INTO inputs VALUES (1, ?)', (signature,))


class RequestGate:
    def __init__(self, stop):
        self.stop = stop
        self.lock = Lock()
        self.next_at = 0.0

    def wait(self):
        with self.lock:
            if self.stop.wait(max(0, self.next_at - time.monotonic())):
                return False
            self.next_at = time.monotonic() + 1 / 6
            return True


def fetch_photo(asin, urls, photo_dir, gate):
    if not ASIN.fullmatch(asin):
        raise ValueError('Invalid listing ID in queue')
    dest = photo_dir / f'{asin}.jpg'
    if dest.exists() or dest.is_symlink():
        size = jpeg_size(dest)
        return ('existing' if size else 'invalid_existing', size, None, None)
    failures = []
    retry = False
    for url in urls:
        if not AMAZON_JPEG.fullmatch(url):
            raise ValueError('Unexpected URL in queue')
        if not gate.wait():
            return ('retry', 0, None, 'Stopped before request')
        with tempfile.NamedTemporaryFile(dir=photo_dir, suffix='.jpg') as staged:
            result = subprocess.run(['curl', '-q', '--fail', '--silent', '--show-error', '--proto', '=https',
                                     '--connect-timeout', '5', '--max-time', '12', '--max-filesize', str(MAX_IMAGE_BYTES),
                                     '--write-out', '%{http_code}', url, '-o', staged.name],
                                    capture_output=True, text=True, timeout=15)
            code = result.stdout.strip()
            if code in {'401', '403', '429', '503'}:
                gate.stop.set()
                return ('retry', 0, url, f'CDN returned HTTP {code}; stopped the batch')
            size = jpeg_size(Path(staged.name)) if result.returncode == 0 else 0
            if size:
                dest.hardlink_to(staged.name)
                return ('downloaded', size, url, None)
            failures.append(f'{code}: {result.stderr.strip() or "invalid JPEG"}')
            retry |= code not in {'200', '404', '410'}
    return ('retry' if retry else 'unavailable', 0, None, '; '.join(failures))


def summary(db):
    counts = dict(db.execute('SELECT status, count(*) FROM queue GROUP BY status'))
    size = db.execute('SELECT coalesce(sum(bytes),0) FROM queue').fetchone()[0]
    return dict(total=sum(counts.values()), counts=counts, bytes=size)


def download_queue(db, photo_dir, stop, limit=None):
    gate = RequestGate(stop)
    cursor, processed, failed_batches = '{', 0, 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        while not stop.is_set() and (limit is None or processed < limit):
            if shutil.disk_usage(photo_dir).free < MIN_FREE_BYTES:
                print('Paused with less than 20 GiB of free disk space.', flush=True)
                break
            count = min(BATCH, limit - processed) if limit is not None else BATCH
            rows = db.execute('''SELECT asin,urls FROM queue WHERE asin < ? AND status IN ('pending','retry')
                ORDER BY asin DESC LIMIT ?''', (cursor, count)).fetchall()
            if not rows:
                break
            results = list(pool.map(lambda row: (*fetch_photo(row[0], json.loads(row[1]), photo_dir, gate), row[0]), rows))
            with db:
                db.executemany('UPDATE queue SET status=?,bytes=?,source=?,detail=? WHERE asin=?', results)
            processed += len(results)
            cursor = rows[-1][0]
            retries = [result for result in results if result[0] == 'retry']
            if stop.is_set() and retries:
                print(retries[0][3], flush=True)
            failed_batches = failed_batches + 1 if len(retries) == len(results) else 0
            if failed_batches >= 2:
                print('Paused after two batches with only transient errors.', flush=True)
                break
            if processed % (BATCH * 10) == 0:
                print(json.dumps(summary(db)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=APP / 'data/catalog-musical-instruments-v2.sqlite')
    parser.add_argument('--metadata', type=Path)
    parser.add_argument('--photos', type=Path, default=APP / 'data/photos')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true', help='Build the local queue without downloading')
    mode.add_argument('--status', action='store_true', help='Read the queue without launching downloads')
    parser.add_argument('--limit', type=int, help='Maximum queued listings to process this run')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    queue = args.photos / DB_NAME
    if args.status:
        with closing(sqlite3.connect(queue.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            print(json.dumps(summary(db)))
        return
    if args.metadata is None:
        parser.error('--metadata is required unless using --status')
    args.photos.mkdir(parents=True, exist_ok=True)
    stop = Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())
    with (args.photos / '.archive-photo-download.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('A downloader is already using this photo directory')
        with closing(sqlite3.connect(queue)) as db:
            db.execute('PRAGMA journal_mode = WAL')
            db.executescript(SCHEMA)
            prepare_queue(db, args.catalog, args.metadata, args.photos)
            print(json.dumps(summary(db)), flush=True)
            if not args.prepare_only:
                download_queue(db, args.photos, stop, args.limit)
                print(json.dumps(summary(db)), flush=True)


if __name__ == '__main__':
    main()
