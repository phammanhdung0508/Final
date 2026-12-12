import json
import sqlite3
from pathlib import Path
from subprocess import CompletedProcess
from threading import Event

from backend import download_archive_photos as photos


MAIN = 'https://m.media-amazon.com/images/I/good._AC_.jpg'
ALT = 'https://m.media-amazon.com/images/I/good._AC_SL1500_.jpg'


def test_photo_selection_prefers_main_and_can_use_another_photo_of_the_same_listing():
    images = [{'variant': 'SWCH', 'large': MAIN}, {'variant': 'PT01', 'large': ALT}]
    assert photos.listing_urls(images) == [ALT]
    assert photos.listing_urls(images[:1]) == []
    assert photos.listing_urls(images + [{'variant': 'MAIN', 'large': MAIN}]) == [MAIN]


def test_queue_includes_all_catalog_ids_preserves_existing_and_resumes(tmp_path, monkeypatch):
    catalog = tmp_path / 'catalog.sqlite'
    ids = ['B000000001', 'B000000002', 'B000000003', 'B000000004']
    with sqlite3.connect(catalog) as db:
        db.execute('CREATE TABLE products(parent_asin TEXT PRIMARY KEY)')
        db.executemany('INSERT INTO products VALUES (?)', ((asin,) for asin in ids))
    metadata = tmp_path / 'meta.jsonl'
    metadata.write_text('\n'.join(json.dumps({'parent_asin': asin, 'images': images}) for asin, images in [
        (ids[0], [{'variant': 'MAIN', 'large': MAIN, 'hi_res': ALT}]),
        (ids[1], [{'variant': 'MAIN', 'large': 'https://elsewhere.example/photo.jpg'}]),
        (ids[2], [{'variant': 'MAIN', 'large': MAIN}]),
        ('B000000009', [{'variant': 'MAIN', 'large': MAIN}]),
    ]))
    image_dir = tmp_path / 'photos'
    image_dir.mkdir()
    existing = image_dir / f'{ids[2]}.jpg'
    existing.write_bytes(b'existing photo')
    monkeypatch.setattr(photos, 'jpeg_size', lambda path: path.stat().st_size)
    monkeypatch.setattr(photos, 'MIN_FREE_BYTES', 0)
    calls = []

    def fake_download(asin, urls, directory, gate):
        calls.append((asin, urls))
        (directory / f'{asin}.jpg').write_bytes(b'ready')
        return 'downloaded', 5, urls[0], None

    monkeypatch.setattr(photos, 'fetch_photo', fake_download)
    with sqlite3.connect(':memory:') as db:
        db.executescript(photos.SCHEMA)
        photos.prepare_queue(db, catalog, metadata, image_dir)
        assert photos.summary(db)['counts'] == {'existing': 1, 'no_source': 2, 'pending': 1}
        photos.download_queue(db, image_dir, Event(), limit=1)
        photos.prepare_queue(db, catalog, metadata, image_dir)
        photos.download_queue(db, image_dir, Event())
        assert photos.summary(db)['counts'] == {'downloaded': 1, 'existing': 1, 'no_source': 2}
    assert calls == [(ids[0], [MAIN, ALT])]
    assert existing.read_bytes() == b'existing photo'


def test_cdn_throttle_stops_requests_without_writing_photos(tmp_path, monkeypatch):
    calls = []

    def throttled(args, **kwargs):
        calls.append(args)
        return CompletedProcess(args, 22, stdout='429', stderr='Too Many Requests')

    monkeypatch.setattr(photos.subprocess, 'run', throttled)
    stop = Event()
    gate = photos.RequestGate(stop)
    status, size, _, reason = photos.fetch_photo('B000000001', [MAIN, ALT], tmp_path, gate)
    assert status == 'retry' and size == 0 and '429' in reason
    assert stop.is_set() and len(calls) == 1
    assert photos.fetch_photo('B000000002', [MAIN], tmp_path, gate)[0] == 'retry'
    assert len(calls) == 1 and list(tmp_path.iterdir()) == []


def test_success_requires_a_valid_image_before_publishing(tmp_path, monkeypatch):
    staged_paths = []

    def fake_curl(args, **kwargs):
        staged = Path(args[-1])
        staged_paths.append(staged)
        assert not (tmp_path / 'B000000001.jpg').exists()
        staged.write_bytes(b'bad' if args[-3] == MAIN else b'good')
        return CompletedProcess(args, 0, stdout='200', stderr='')

    monkeypatch.setattr(photos.subprocess, 'run', fake_curl)
    monkeypatch.setattr(photos, 'jpeg_size', lambda file: 4 if file.read_bytes() == b'good' else 0)
    result = photos.fetch_photo('B000000001', [MAIN, ALT], tmp_path, photos.RequestGate(Event()))
    assert result[:3] == ('downloaded', 4, ALT)
    assert all(not path.exists() for path in staged_paths)
    assert (tmp_path / 'B000000001.jpg').read_bytes() == b'good'
