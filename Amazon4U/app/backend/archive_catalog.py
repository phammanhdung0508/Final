"""Read the local Musical Instruments archive without applying guitar shopping rules."""
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Annotated, Callable

from fastapi import FastAPI, HTTPException, Query

from .listing_reviews import listing_reviews, review_histogram


PAGE_SIZE = 24
OTHER = 'Other or unclassified'
CATEGORIES = (
    'Amplifiers & Effects', 'Band & Orchestra', 'Bass Guitars', 'Drums & Percussion',
    'Electronic Music, DJ & Karaoke', 'Guitars', 'Instrument Accessories', 'Keyboards & MIDI',
    'Live Sound & Stage', 'Microphones & Accessories', 'Pro & DJ Headphones',
    'Stringed Instruments', 'Studio Recording Equipment', 'Ukuleles, Mandolins & Banjos',
    'Wind & Woodwind Instruments',
)
ROOT = 'Musical Instruments'
ID = re.compile(r'[A-Z0-9]{10}')
COLUMNS = 'parent_asin, title, archived_price_cents, categories_json'
MAX_SEARCH_WORDS = 8


def archive_category(path):
    return path[1] if len(path) >= 2 and path[0] == ROOT and path[1] in CATEGORIES else OTHER


def archive_filter(query, category):
    clauses, args = [], []
    words = tuple(dict.fromkeys(query.lower().split()))[:MAX_SEARCH_WORDS]
    if words:
        title_match = ' AND '.join('instr(lower(title), ?) > 0' for _ in words)
        if ID.fullmatch(query.upper()):
            clauses.append(f'(parent_asin = ? OR ({title_match}))')
            args.append(query.upper())
        else:
            clauses.append(f'({title_match})')
        args.extend(words)
    if category:
        root = "coalesce(json_extract(categories_json, '$[0]'), '')"
        group = "coalesce(json_extract(categories_json, '$[1]'), '')"
        if category == OTHER:
            placeholders = ','.join('?' for _ in CATEGORIES)
            clauses.append(f'({root} <> ? OR {group} NOT IN ({placeholders}))')
            args.extend((ROOT, *CATEGORIES))
        elif category in CATEGORIES:
            clauses.append(f'{root} = ? AND {group} = ?')
            args.extend((ROOT, category))
        else:
            raise HTTPException(422, 'Choose a catalog category')
    return ('WHERE ' + ' AND '.join(clauses) if clauses else ''), args


def register_archive(api: FastAPI, archive: Path, guided_ids: set[str], photo: Callable[[str], str | None], specs_for):
    archive_uri = archive.resolve().as_uri() + '?mode=ro'

    def open_archive():
        db = sqlite3.connect(archive_uri, uri=True)
        db.row_factory = sqlite3.Row
        return closing(db)

    def listing(row):
        asin = row['parent_asin']
        return {'id': asin, 'title': row['title'].strip() or 'Untitled archived listing',
                'price': row['archived_price_cents'], 'category': archive_category(json.loads(row['categories_json'])),
                'guided': asin in guided_ids, 'photo': photo(asin)}

    @api.get('/api/archive')
    def browse_archive(q: Annotated[str, Query(max_length=120)] = '',
                       category: Annotated[str, Query(max_length=80)] = '',
                       page: Annotated[int, Query(ge=1)] = 1):
        where, args = archive_filter(q.strip(), category)
        with open_archive() as db:
            total = db.execute(f'SELECT count(*) FROM products {where}', args).fetchone()[0]
            pages = (total + PAGE_SIZE - 1) // PAGE_SIZE
            page = min(page, max(1, pages))
            rows = db.execute(f'''SELECT {COLUMNS} FROM products {where}
                ORDER BY parent_asin DESC LIMIT ? OFFSET ?''', (*args, PAGE_SIZE, (page - 1) * PAGE_SIZE))
            return {'items': [listing(row) for row in rows], 'total': total, 'page': page,
                    'pages': pages, 'categories': [*CATEGORIES, OTHER]}

    def read_detail(asin: str):
        if not ID.fullmatch(asin):
            return None
        with open_archive() as db:
            row = db.execute(f'SELECT {COLUMNS}, description_json, features_json, specs_json FROM products WHERE parent_asin = ?',
                             (asin,)).fetchone()
            if row is None:
                return None
            histogram = review_histogram(db, asin)
        category_path = json.loads(row['categories_json'])
        return dict(listing(row), description=json.loads(row['description_json']), features=json.loads(row['features_json']),
                    specs={**json.loads(row['specs_json']), **specs_for(asin)}, histogram=histogram,
                    categoryPath=category_path if category_path and category_path[0] == ROOT else [])

    @api.get('/api/archive/{asin}')
    def archived_listing(asin: str):
        detail = read_detail(asin)
        if detail is None:
            raise HTTPException(404, 'Listing not in the archive')
        return detail

    def contains(asin: str) -> bool:
        with open_archive() as db:
            return db.execute('SELECT 1 FROM products WHERE parent_asin = ?', (asin,)).fetchone() is not None

    @api.get('/api/archive/{asin}/reviews')
    def archived_reviews(asin: str, stars: Annotated[int | None, Query(ge=1, le=5)] = None,
                         page: Annotated[int, Query(ge=1)] = 1):
        with open_archive() as db:
            if not ID.fullmatch(asin) or db.execute('SELECT 1 FROM products WHERE parent_asin=?', (asin,)).fetchone() is None:
                raise HTTPException(404, 'Listing not in the archive')
            return listing_reviews(db, asin, page, stars)

    return contains, read_detail
