"""Index archived product photo links locally without fetching media."""
import argparse
import json
import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from .photo_sources import AMAZON_JPEG


SIZES = ('large', 'hi_res', 'thumb')
PHOTO_VARIANT = re.compile(r'MAIN|PT\d+|FRNT|BACK|LEFT|RGHT|TOP|BOTT')


def photo_key(url):
    return url.rsplit('/', 1)[-1].removesuffix('.jpg').split('._', 1)[0]


def allowed_url(value):
    return isinstance(value, str) and AMAZON_JPEG.fullmatch(value) is not None


def gallery_photos(images):
    photos, seen = [], set()
    for image in sorted(images, key=lambda image: image.get('variant') != 'MAIN'):
        if not PHOTO_VARIANT.fullmatch(image.get('variant') or ''):
            continue
        links = {key: image.get(key) for key in SIZES if allowed_url(image.get(key))}
        if not links:
            continue
        keys = {photo_key(url) for url in links.values()}
        if keys.isdisjoint(seen):
            src = next(iter(links.values()))
            photos.append({'src': src, 'thumb': links.get('thumb', src)})
        seen.update(keys)
    return photos


def build_index(archive: Path, metadata: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    with closing(sqlite3.connect(archive.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        ids = {row[0] for row in db.execute('SELECT parent_asin FROM products')}

    def rows():
        with metadata.open(encoding='utf-8') as source:
            for line in source:
                listing = json.loads(line)
                asin = listing.get('parent_asin')
                if asin in ids and (photos := gallery_photos(listing.get('images') or [])):
                    yield asin, json.dumps(photos, separators=(',', ':'))

    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=f'.{output.name}.') as staged:
        with closing(sqlite3.connect(staged.name)) as db, db:
            db.execute('CREATE TABLE galleries(asin TEXT PRIMARY KEY, photos TEXT NOT NULL)')
            db.executemany('INSERT OR IGNORE INTO galleries VALUES (?,?)', rows())
            count = db.execute('SELECT count(*) FROM galleries').fetchone()[0]
        output.hardlink_to(staged.name)
    return count


def gallery_lookup(index: Path):
    uri = index.resolve().as_uri() + '?mode=ro'

    def lookup(asin: str):
        with closing(sqlite3.connect(uri, uri=True)) as db:
            row = db.execute('SELECT photos FROM galleries WHERE asin=?', (asin,)).fetchone()
        photos = json.loads(row[0]) if row else []
        return [photo for photo in photos if allowed_url(photo.get('src')) and allowed_url(photo.get('thumb'))]

    return lookup


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--metadata', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(f'{build_index(args.archive, args.metadata, args.output)} listings with gallery photos')
