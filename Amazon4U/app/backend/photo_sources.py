import json
import re
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path


AMAZON_JPEG = re.compile(r'https://m\.media-amazon\.com/images/I/[A-Za-z0-9_+.%-]+\.jpg')


def direct_photo_lookup(index: Path):
    uri = index.resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute('SELECT urls FROM queue LIMIT 0')

    @lru_cache(maxsize=4096)
    def lookup(asin: str) -> str | None:
        with closing(sqlite3.connect(uri, uri=True)) as db:
            row = db.execute('SELECT urls FROM queue WHERE asin = ?', (asin,)).fetchone()
        urls = json.loads(row[0]) if row else []
        return next((url for url in urls if isinstance(url, str) and AMAZON_JPEG.fullmatch(url)), None)

    return lookup
