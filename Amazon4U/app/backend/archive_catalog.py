"""Read the local Musical Instruments archive without applying guitar shopping rules."""
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Callable, NamedTuple

from fastapi import FastAPI, HTTPException, Query

from .listing_reviews import listing_reviews, review_histogram

if TYPE_CHECKING:
    from .agent.recommendations import RecommendationQuery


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

_AGENT_TITLE_SEPARATORS = '-_/.,:;()[]&+\'"!?\\\t\r\n'
_AGENT_TITLE_TRANSLATION = str.maketrans(dict.fromkeys(_AGENT_TITLE_SEPARATORS, ' '))
_GUITAR_ACCESSORIES = ('strings', 'case', 'cases', 'bag', 'bags', 'capo', 'capos',
                       'pick', 'picks', 'stand', 'stands', 'strap', 'straps')
_GUITAR_NON_INSTRUMENT_CUES = json.dumps([
    f' {cue} ' for head in _GUITAR_ACCESSORIES for cue in (f'guitar {head}', f'{head} for')
] + [' guitar gig bag ', ' guitar gig bags ', ' miniature guitar '])


def _agent_title_terms_sql() -> str:
    title = 'lower(title)'
    for separator in _AGENT_TITLE_SEPARATORS:
        title = f"replace({title}, char({ord(separator)}), ' ')"
    for _ in range(3):
        title = f"replace({title}, '  ', ' ')"
    return f"replace(' ' || trim({title}) || ' ', ' guitars ', ' guitar ')"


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


class Archive(NamedTuple):
    contains: Callable[[str], bool]
    detail: Callable[[str], dict | None]
    listings: Callable[[list[str]], list[dict]]
    page_ids: Callable[[str, str, int], list[str]]
    search_for_agent: Callable[[str, str, int | None, int | None], list[dict]]
    reviews_for_agent: Callable[[str, str], list[dict]]
    select_recommendations: Callable[[tuple[str, ...], 'RecommendationQuery'], list[dict]] | None = None
    browse_page_ids: Callable[[str, str, int], list[str]] | None = None


def register_archive(api: FastAPI, archive: Path, guided_ids: set[str], photo: Callable[[str], str | None], specs_for,
                     browse_order: Path | None = None):
    archive_uri = archive.resolve().as_uri() + '?mode=ro'
    order_uri = browse_order.resolve().as_uri() + '?mode=ro' if browse_order is not None else None

    def open_archive():
        db = sqlite3.connect(archive_uri, uri=True)
        if order_uri is not None:
            db.execute('ATTACH DATABASE ? AS browse_order', (order_uri,))
        db.row_factory = sqlite3.Row
        return closing(db)

    if browse_order is not None:
        if not browse_order.is_file():
            raise FileNotFoundError(f'Prepare the KG-only browse order first: {browse_order}')
        try:
            with open_archive() as db:
                integrity = db.execute('PRAGMA browse_order.integrity_check').fetchone()[0]
                count, first, last, distinct_positions, distinct_ids = db.execute(
                    'SELECT count(*), min(position), max(position), count(DISTINCT position), count(DISTINCT asin) '
                    'FROM browse_order.product_order').fetchone()
                missing = db.execute('''SELECT 1 FROM browse_order.product_order r
                    LEFT JOIN products p ON p.parent_asin = r.asin WHERE p.parent_asin IS NULL LIMIT 1''').fetchone()
        except sqlite3.DatabaseError as error:
            raise ValueError(f'Invalid KG-only browse order: {browse_order}') from error
        if (integrity != 'ok' or count == 0 or first != 0 or last != count - 1
                or distinct_positions != count or distinct_ids != count or missing):
            raise ValueError(f'Invalid KG-only browse order: {browse_order}')

    def listing(row):
        asin = row['parent_asin']
        return {'id': asin, 'title': row['title'].strip() or 'Untitled archived listing',
                'price': row['archived_price_cents'], 'category': archive_category(json.loads(row['categories_json'])),
                'guided': asin in guided_ids, 'photo': photo(asin)}

    def page_rows(db, q, category, page, *, use_browse_order=False):
        where, args = archive_filter(q.strip(), category)
        total = db.execute(f'SELECT count(*) FROM products {where}', args).fetchone()[0]
        pages = (total + PAGE_SIZE - 1) // PAGE_SIZE
        page = min(page, max(1, pages))
        offset = (page - 1) * PAGE_SIZE
        if order_uri is None or not use_browse_order:
            rows = db.execute(f'''SELECT {COLUMNS} FROM products {where}
                ORDER BY parent_asin DESC LIMIT ? OFFSET ?''', (*args, PAGE_SIZE, offset)).fetchall()
            return rows, total, page, pages
        ranked_total = db.execute(f'''SELECT count(*) FROM browse_order.product_order r
            JOIN products p ON p.parent_asin = r.asin {where}''', args).fetchone()[0]
        if offset < ranked_total:
            ranked_limit = min(PAGE_SIZE, ranked_total - offset)
            rows = db.execute(f'''SELECT {COLUMNS} FROM browse_order.product_order r
                JOIN products p ON p.parent_asin = r.asin {where}
                ORDER BY r.position LIMIT ? OFFSET ?''', (*args, ranked_limit, offset)).fetchall()
            remaining = PAGE_SIZE - len(rows)
            if remaining:
                cold_where = where + (' AND ' if where else 'WHERE ') + '''NOT EXISTS (
                    SELECT 1 FROM browse_order.product_order r WHERE r.asin = products.parent_asin)'''
                rows.extend(db.execute(f'''SELECT {COLUMNS} FROM products {cold_where}
                    ORDER BY parent_asin DESC LIMIT ?''', (*args, remaining)).fetchall())
        else:
            cold_where = where + (' AND ' if where else 'WHERE ') + '''NOT EXISTS (
                SELECT 1 FROM browse_order.product_order r WHERE r.asin = products.parent_asin)'''
            rows = db.execute(f'''SELECT {COLUMNS} FROM products {cold_where}
                ORDER BY parent_asin DESC LIMIT ? OFFSET ?''',
                (*args, PAGE_SIZE, offset - ranked_total)).fetchall()
        return rows, total, page, pages

    @api.get('/api/archive')
    def browse_archive(q: Annotated[str, Query(max_length=120)] = '',
                       category: Annotated[str, Query(max_length=80)] = '',
                       page: Annotated[int, Query(ge=1)] = 1):
        with open_archive() as db:
            rows, total, page, pages = page_rows(db, q, category, page, use_browse_order=True)
        return {'items': [listing(row) for row in rows], 'total': total, 'page': page,
                'pages': pages, 'categories': [*CATEGORIES, OTHER]}

    def page_ids(q: str, category: str, page: int) -> list[str]:
        with open_archive() as db:
            return [row['parent_asin'] for row in page_rows(db, q, category, page)[0]]

    def browse_page_ids(q: str, category: str, page: int) -> list[str]:
        with open_archive() as db:
            return [row['parent_asin'] for row in page_rows(db, q, category, page, use_browse_order=True)[0]]

    def search_for_agent(q: str, category: str, minimum: int | None, maximum: int | None, *, brand: str = '',
                         include_terms: tuple[str, ...] | list[str] = (),
                         exclude_terms: tuple[str, ...] | list[str] = (),
                         exclude_ids: tuple[str, ...] = (), limit: int = 12) -> list[dict]:
        if (type(limit) is not int or not 1 <= limit <= 120
                or type(exclude_ids) is not tuple or len(exclude_ids) > 48
                or any(type(asin) is not str or not ID.fullmatch(asin) for asin in exclude_ids)):
            raise ValueError('Invalid recommendation search limits.')
        if type(brand) is not str or len(brand) > 80 or brand != brand.strip():
            raise ValueError('Invalid recommendation brand.')
        for terms in (include_terms, exclude_terms):
            if (type(terms) not in (tuple, list) or len(terms) > 6
                    or any(type(term) is not str or not term or len(term) > 48 for term in terms)):
                raise ValueError('Invalid recommendation search terms.')
        where, args = archive_filter('', category)

        def add_filter(clause: str, *values) -> None:
            nonlocal where
            where += (' AND ' if where else 'WHERE ') + clause
            args.extend(values)

        for bound, operator in ((minimum, '>='), (maximum, '<=')):
            if bound is not None:
                add_filter(f'archived_price_cents {operator} ?', bound)
        if brand:
            add_filter("(instr(lower(coalesce(title, '')), lower(?)) > 0 OR EXISTS ("
                       "SELECT 1 FROM json_each(products.specs_json) AS brand_spec "
                       "WHERE lower(brand_spec.key) = 'brand' "
                       "AND lower(CAST(brand_spec.value AS TEXT)) = lower(?)))", brand, brand)
        searchable = "lower(coalesce(title, '') || ' ' || coalesce(description_json, '') || ' ' || " \
                     "coalesce(features_json, '') || ' ' || coalesce(specs_json, ''))"
        for term in include_terms:
            add_filter(f'instr({searchable}, lower(?)) > 0', term)
        for term in exclude_terms:
            add_filter(f'instr({searchable}, lower(?)) = 0', term)
        if exclude_ids:
            add_filter(f"parent_asin NOT IN ({','.join('?' for _ in exclude_ids)})", *exclude_ids)

        q = q.strip()
        words = tuple(dict.fromkeys(
            'guitar' if word == 'guitars' else word
            for word in q.lower().translate(_AGENT_TITLE_TRANSLATION).split()
            if any(char.isalnum() for char in word)
        ))[:MAX_SEARCH_WORDS]
        if q and not words:
            return []

        asin = q.upper()
        with open_archive() as db:
            if (q.isascii() and ID.fullmatch(asin)
                    and db.execute('SELECT 1 FROM products WHERE parent_asin = ?', (asin,)).fetchone()):
                where += (' AND ' if where else 'WHERE ') + 'parent_asin = ?'
                args.append(asin)
                words = ()

            guitar_intent = bool(words and words[-1] == 'guitar' and category in ('', 'Guitars')
                                 and 'miniature' not in words and not any(head in words for head in _GUITAR_ACCESSORIES))
            phrase = f" {' '.join(words)} "
            rows = db.execute(f'''
                WITH search(has_terms, terms, phrase, guitar_intent, non_instrument_cues, root, guitar_category) AS (
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ), eligible AS MATERIALIZED (
                    SELECT {COLUMNS}, CASE WHEN has_terms THEN {_agent_title_terms_sql()} ELSE '' END AS title_terms
                    FROM products CROSS JOIN search {where}
                ), matches AS (
                    SELECT eligible.*, (SELECT count(*) FROM json_each(terms) WHERE instr(title_terms, value)) AS term_hits,
                           substr(title_terms, 1, min(instr(title_terms || 'with ', ' with '),
                                                      instr(title_terms || 'includes ', ' includes '))) AS listing_head
                    FROM eligible CROSS JOIN search
                    WHERE NOT guitar_intent OR instr(title_terms, ' guitar ')
                ), review_counts AS (
                    SELECT parent_asin AS reviewed_asin, count(*) AS review_count FROM reviews GROUP BY parent_asin
                )
                SELECT {COLUMNS}, coalesce(review_count, 0) AS review_count
                FROM matches CROSS JOIN search LEFT JOIN review_counts ON parent_asin = reviewed_asin
                WHERE NOT has_terms OR term_hits > 0
                ORDER BY CASE
                    WHEN NOT guitar_intent THEN 0
                    WHEN EXISTS (SELECT 1 FROM json_each(non_instrument_cues)
                                 WHERE instr(listing_head, value) AND NOT instr(listing_head, value || 'included ')) THEN -1
                    WHEN json_extract(categories_json, '$[0]') = root
                     AND json_extract(categories_json, '$[1]') = guitar_category THEN 1
                    ELSE 0 END DESC,
                    term_hits DESC, instr(title_terms, phrase) > 0 DESC, review_count DESC, parent_asin DESC
                LIMIT ?
            ''', (bool(words), json.dumps([f' {word} ' for word in words]), phrase, guitar_intent,
                  _GUITAR_NON_INSTRUMENT_CUES, ROOT, 'Guitars', *args, limit)).fetchall()
        return [{**listing(row), 'review_count': row['review_count']} for row in rows]

    def select_recommendations(ranked_ids, query):
        if not ranked_ids:
            return []
        where, args = archive_filter(query.query.strip(), query.category)
        for bound, operator in ((query.minimum, '>='), (query.maximum, '<=')):
            if bound is not None:
                where += (' AND ' if where else ' WHERE ') + f'archived_price_cents {operator} ?'
                args.append(bound)
        if query.brand:
            where += (' AND ' if where else ' WHERE ') + (
                "(instr(lower(coalesce(p.title, '')), lower(?)) > 0 OR EXISTS ("
                "SELECT 1 FROM json_each(p.specs_json) AS brand_spec "
                "WHERE lower(brand_spec.key) = 'brand' "
                "AND lower(CAST(brand_spec.value AS TEXT)) = lower(?)))")
            args.extend((query.brand, query.brand))
        searchable = "lower(coalesce(p.title, '') || ' ' || coalesce(p.description_json, '') || ' ' || " \
                     "coalesce(p.features_json, '') || ' ' || coalesce(p.specs_json, ''))"
        for term in query.include_terms:
            where += (' AND ' if where else ' WHERE ') + f'instr({searchable}, lower(?)) > 0'
            args.append(term)
        for term in query.exclude_terms:
            where += (' AND ' if where else ' WHERE ') + f'instr({searchable}, lower(?)) = 0'
            args.append(term)
        with open_archive() as db:
            rows = db.execute(f'''WITH ranked AS (
                    SELECT value AS parent_asin, CAST(key AS INTEGER) AS position FROM json_each(?)
                ) SELECT p.parent_asin, p.title, p.archived_price_cents, p.categories_json
                FROM ranked JOIN products p USING(parent_asin)
                {where} ORDER BY ranked.position LIMIT ?''',
                (json.dumps(ranked_ids), *args, query.limit)).fetchall()
            return [{**listing(row), 'photo': photo(row['parent_asin'])} for row in rows]

    def reviews_for_agent(asin: str, keyword: str) -> list[dict]:
        with open_archive() as db:
            rows = db.execute('''SELECT id, stars, substr(title, 1, 300) AS title, substr(body, 1, 1200) AS body
                FROM reviews WHERE parent_asin = ? AND (? = '' OR instr(lower(body), lower(?)) > 0)
                ORDER BY timestamp_ms DESC, id DESC LIMIT 5''', (asin, keyword, keyword)).fetchall()
        return [dict(row) for row in rows]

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

    def listings(ids: list[str]) -> list[dict]:
        with open_archive() as db:
            rows = {row['parent_asin']: row for row in db.execute(
                f'SELECT {COLUMNS} FROM products WHERE parent_asin IN ({",".join("?" for _ in ids)})', ids)}
        missing = [asin for asin in ids if asin not in rows]
        if missing:
            raise ValueError(f'Listings not in the archive: {missing}')
        return [listing(rows[asin]) for asin in ids]

    return Archive(contains, read_detail, listings, page_ids, search_for_agent, reviews_for_agent,
                   select_recommendations, browse_page_ids)
