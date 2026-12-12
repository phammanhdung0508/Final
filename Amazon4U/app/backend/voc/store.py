import math
import sqlite3
from contextlib import closing
from pathlib import Path

from .analytics import DateWindow, window_bounds
from .models import (
    FeedbackRecord,
    ProductInvestigationScope,
    ProductInvestigationSummary,
    ProductRatingCount,
    ProductTopicCount,
    TopicMatch,
    VocFilters,
)


SCHEMA = '''
PRAGMA foreign_keys=ON;
PRAGMA user_version=1;
CREATE TABLE IF NOT EXISTS voc_feedback (
    id TEXT PRIMARY KEY NOT NULL,
    source TEXT NOT NULL CHECK(source='amazon_review'),
    product_id TEXT NOT NULL,
    product_title TEXT NOT NULL,
    rating INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5),
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL,
    verified INTEGER NOT NULL CHECK(verified IN (0,1)),
    helpful_votes INTEGER NOT NULL CHECK(helpful_votes >= 0)
);
CREATE TABLE IF NOT EXISTS voc_topic_matches (
    feedback_id TEXT NOT NULL REFERENCES voc_feedback(id) ON DELETE CASCADE,
    topic_id TEXT NOT NULL,
    topic_label TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    matched_term TEXT NOT NULL,
    PRIMARY KEY(feedback_id, topic_id, rule_id, matched_term)
);
CREATE TABLE IF NOT EXISTS voc_metadata (
    key TEXT PRIMARY KEY NOT NULL,
    value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS voc_feedback_created ON voc_feedback(created_at_ms);
CREATE INDEX IF NOT EXISTS voc_feedback_product ON voc_feedback(product_id, created_at_ms);
CREATE INDEX IF NOT EXISTS voc_feedback_rating ON voc_feedback(rating, created_at_ms);
CREATE INDEX IF NOT EXISTS voc_feedback_source ON voc_feedback(source, created_at_ms);
CREATE INDEX IF NOT EXISTS voc_topic_id_feedback ON voc_topic_matches(topic_id, feedback_id);
CREATE INDEX IF NOT EXISTS voc_topic_feedback_id ON voc_topic_matches(feedback_id, topic_id);
'''


def initialize_store(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with closing(sqlite3.connect(path)) as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        expected = {'voc_feedback', 'voc_topic_matches', 'voc_metadata'}
        if tables and not expected <= tables:
            raise ValueError(f'Refusing to mix VOC data with an unrelated SQLite database: {path}')
    with closing(sqlite3.connect(path)) as db:
        db.executescript(SCHEMA)
        db.commit()


def open_readonly(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(path)
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=5)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA query_only=ON')
    return db


def upsert_feedback(db: sqlite3.Connection, record: FeedbackRecord, matches: tuple[TopicMatch, ...]) -> None:
    db.execute('''INSERT INTO voc_feedback
        (id, source, product_id, product_title, rating, title, text, created_at_ms, verified, helpful_votes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET source=excluded.source, product_id=excluded.product_id,
        product_title=excluded.product_title, rating=excluded.rating, title=excluded.title, text=excluded.text,
        created_at_ms=excluded.created_at_ms, verified=excluded.verified, helpful_votes=excluded.helpful_votes''', (
        record.id, record.source, record.product_id, record.product_title, record.rating, record.title,
        record.text, record.created_at_ms, int(record.verified), record.helpful_votes,
    ))
    db.execute('DELETE FROM voc_topic_matches WHERE feedback_id=?', (record.id,))
    db.executemany('''INSERT INTO voc_topic_matches
        (feedback_id, topic_id, topic_label, rule_id, matched_term) VALUES (?, ?, ?, ?, ?)''',
        ((record.id, match.topic_id, match.topic_label, match.rule_id, match.matched_term) for match in matches))


def set_metadata(db: sqlite3.Connection, values: dict[str, str]) -> None:
    db.executemany('''INSERT INTO voc_metadata(key, value) VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value=excluded.value''', values.items())


def get_latest_timestamp(db: sqlite3.Connection) -> int | None:
    return db.execute('SELECT max(created_at_ms) FROM voc_feedback').fetchone()[0]


def build_where(filters: VocFilters, window: DateWindow) -> tuple[str, tuple]:
    start_ms, end_ms = window_bounds(window)
    clauses = ['f.created_at_ms >= ?', 'f.created_at_ms < ?']
    values: list[object] = [start_ms, end_ms]
    if filters.source is not None:
        clauses.append('f.source=?')
        values.append(filters.source)
    if filters.topic is not None:
        clauses.append('EXISTS (SELECT 1 FROM voc_topic_matches selected_topic '
                       'WHERE selected_topic.feedback_id=f.id AND selected_topic.topic_id=?)')
        values.append(filters.topic)
    if filters.product_id is not None:
        clauses.append('f.product_id=?')
        values.append(filters.product_id)
    if filters.ratings:
        clauses.append('f.rating IN (' + ','.join('?' for _ in filters.ratings) + ')')
        values.extend(filters.ratings)
    if filters.verified is not None:
        clauses.append('f.verified=?')
        values.append(int(filters.verified))
    if filters.q:
        escaped = filters.q.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_')
        clauses.append("lower(f.title || ' ' || f.text) LIKE ? ESCAPE '\\'")
        values.append(f'%{escaped.casefold()}%')
    return ' WHERE ' + ' AND '.join(clauses), tuple(values)


def rating_counts(db: sqlite3.Connection, filters: VocFilters, window: DateWindow) -> list[dict]:
    where, values = build_where(filters, window)
    rows = db.execute('''SELECT f.rating, count(*) FROM voc_feedback f''' + where +
                      ' GROUP BY f.rating ORDER BY f.rating', values).fetchall()
    counts = dict(rows)
    return [{'rating': rating, 'count': counts.get(rating, 0)} for rating in range(1, 6)]


def period_summary(db: sqlite3.Connection, filters: VocFilters, window: DateWindow) -> dict:
    where, values = build_where(filters, window)
    row = db.execute('''SELECT count(*), avg(f.rating), sum(CASE WHEN f.rating<=2 THEN 1 ELSE 0 END)
        FROM voc_feedback f''' + where, values).fetchone()
    volume, average, low = row
    return {'volume': volume, 'average_rating': average, 'low_rated': low or 0,
            'low_share': (low or 0) / volume if volume else 0.0, 'sample_size': volume}


def _topic_relation() -> str:
    return '''(SELECT DISTINCT feedback_id, topic_id, topic_label FROM voc_topic_matches) topic_match'''


def topic_counts(db: sqlite3.Connection, filters: VocFilters, window: DateWindow,
                 product_id: str | None = None) -> list:
    where, values = build_where(filters, window)
    if product_id is not None:
        where += ' AND f.product_id=?'
        values += (product_id,)
    if filters.topic is not None:
        where += ' AND topic_match.topic_id=?'
        values += (filters.topic,)
    rows = db.execute('''SELECT topic_match.topic_id, topic_match.topic_label, count(*),
        sum(CASE WHEN f.rating<=2 THEN 1 ELSE 0 END)
        FROM voc_feedback f JOIN ''' + _topic_relation() + ' ON topic_match.feedback_id=f.id' + where +
        ' GROUP BY topic_match.topic_id, topic_match.topic_label', values).fetchall()
    from .models import TopicCounts
    return sorted((TopicCounts(row[0], row[1], row[2], row[3] or 0) for row in rows),
                  key=lambda item: (-item.volume, item.topic_id))


def top_products_for_topic(db: sqlite3.Connection, filters: VocFilters, window: DateWindow,
                           topic_id: str, limit: int = 5) -> list[dict]:
    where, values = build_where(filters, window)
    where += ' AND topic_match.topic_id=?'
    values += (topic_id,)
    rows = db.execute('''SELECT f.product_id, f.product_title, count(*) AS volume,
        sum(CASE WHEN f.rating<=2 THEN 1 ELSE 0 END) AS low_rated
        FROM voc_feedback f JOIN ''' + _topic_relation() + ' ON topic_match.feedback_id=f.id' + where +
        ' GROUP BY f.product_id, f.product_title ORDER BY volume DESC, f.product_id LIMIT ?',
        values + (limit,)).fetchall()
    return [{'product_id': row[0], 'product_title': row[1], 'volume': row[2],
             'low_rated': row[3] or 0, 'sample_size': row[2]} for row in rows]


def product_summaries(db: sqlite3.Connection, filters: VocFilters, window: DateWindow,
                      previous: DateWindow) -> list[dict]:
    current_where, current_values = build_where(filters, window)
    previous_where, previous_values = build_where(filters, previous)
    current_rows = db.execute('''SELECT f.product_id, f.product_title, count(*), avg(f.rating),
        sum(CASE WHEN f.rating<=2 THEN 1 ELSE 0 END)
        FROM voc_feedback f''' + current_where + ' GROUP BY f.product_id, f.product_title', current_values).fetchall()
    previous_rows = db.execute('''SELECT f.product_id, count(*) FROM voc_feedback f''' + previous_where +
                               ' GROUP BY f.product_id', previous_values).fetchall()
    previous_by_id = dict(previous_rows)
    topic_where, topic_values = build_where(filters, window)
    if filters.topic is not None:
        topic_where += ' AND topic_match.topic_id=?'
        topic_values += (filters.topic,)
    topic_rows = db.execute('''SELECT f.product_id, topic_match.topic_id, topic_match.topic_label, count(*)
        FROM voc_feedback f JOIN ''' + _topic_relation() + ' ON topic_match.feedback_id=f.id' + topic_where +
        ' GROUP BY f.product_id, topic_match.topic_id, topic_match.topic_label '
        'ORDER BY f.product_id, count(*) DESC, topic_match.topic_id', topic_values).fetchall()
    topics_by_product = {}
    for product_id, topic_id, label, volume in topic_rows:
        topics_by_product.setdefault(product_id, []).append({
            'topic_id': topic_id, 'label': label, 'volume': volume, 'sample_size': volume,
        })
    current_products = []
    for row in current_rows:
        current_products.append({'product_id': row[0], 'product_title': row[1], 'volume': row[2],
            'average_rating': round(row[3], 2) if row[3] is not None else None,
            'low_rated': row[4] or 0, 'low_rating_share': round((row[4] or 0) / row[2] * 100, 2),
            'previous_volume': previous_by_id.get(row[0], 0),
            'top_topics': topics_by_product.get(row[0], [])[:3], 'sample_size': row[2]})
    current_products.sort(key=lambda item: (-item['volume'], item['product_id']))
    return current_products


def feedback_page(db: sqlite3.Connection, filters: VocFilters, window: DateWindow) -> dict:
    where, values = build_where(filters, window)
    total = db.execute('SELECT count(*) FROM voc_feedback f' + where, values).fetchone()[0]
    pages = math.ceil(total / filters.page_size)
    order = ('f.helpful_votes DESC, f.created_at_ms DESC, f.id' if filters.sort == 'helpfulness'
             else 'f.created_at_ms DESC, f.id')
    rows = db.execute('''SELECT f.id, f.source, f.product_id, f.product_title, f.rating, f.title, f.text,
        f.created_at_ms, f.verified, f.helpful_votes FROM voc_feedback f''' + where +
        f' ORDER BY {order} LIMIT ? OFFSET ?',
        values + (filters.page_size, (filters.page - 1) * filters.page_size)).fetchall()
    matches = {}
    if rows:
        placeholders = ','.join('?' for _ in rows)
        for match in db.execute('''SELECT feedback_id, topic_id, topic_label, rule_id, matched_term
            FROM voc_topic_matches WHERE feedback_id IN (''' + placeholders + ') ORDER BY topic_label, rule_id, matched_term',
            tuple(row[0] for row in rows)):
            matches.setdefault(match[0], []).append({'topic_id': match[1], 'label': match[2],
                'rule_id': match[3], 'matched_term': match[4]})
    return {'items': [{
        'id': row[0], 'source': row[1], 'product_id': row[2], 'product_title': row[3],
        'rating': row[4], 'title': row[5], 'text': row[6], 'created_at_ms': row[7],
        'verified': bool(row[8]), 'helpful_votes': row[9], 'matched_topics': matches.get(row[0], []),
    } for row in rows], 'page': filters.page, 'page_size': filters.page_size,
       'pages': pages, 'total': total}


def trend_rows(db: sqlite3.Connection, filters: VocFilters, window: DateWindow,
               interval: str, split_by_topic: bool = False) -> list[dict]:
    where, values = build_where(filters, window)
    if split_by_topic and filters.topic is not None:
        where += ' AND topic_match.topic_id=?'
        values += (filters.topic,)
    if interval == 'week':
        bucket = "date(f.created_at_ms / 1000, 'unixepoch', '-6 days', 'weekday 1')"
    else:
        bucket = "strftime('%Y-%m-01', f.created_at_ms / 1000, 'unixepoch')"
    if split_by_topic:
        sql = '''SELECT ''' + bucket + ''', topic_match.topic_id, topic_match.topic_label,
            count(*), avg(f.rating) FROM voc_feedback f JOIN ''' + _topic_relation() + \
            ' ON topic_match.feedback_id=f.id' + where + f' GROUP BY 1,2,3 ORDER BY 1,2'
    else:
        sql = '''SELECT ''' + bucket + ''', NULL, NULL, count(*), avg(f.rating)
            FROM voc_feedback f''' + where + ' GROUP BY 1 ORDER BY 1'
    rows = db.execute(sql, values).fetchall()
    return [{'date_from': row[0], 'topic_id': row[1], 'topic_label': row[2], 'volume': row[3],
             'average_rating': round(row[4], 2) if row[4] is not None else None, 'sample_size': row[3]}
            for row in rows]


def product_options(db: sqlite3.Connection) -> list[dict]:
    return [{'product_id': row[0], 'product_title': row[1]} for row in db.execute(
        'SELECT product_id, max(product_title) FROM voc_feedback GROUP BY product_id ORDER BY max(product_title), product_id')]


def product_investigation(db: sqlite3.Connection,
                          scope: ProductInvestigationScope) -> ProductInvestigationSummary | None:
    product_title = db.execute('SELECT max(product_title) FROM voc_feedback WHERE product_id=?',
                               (scope.product_id,)).fetchone()[0]
    if product_title is None:
        return None

    start_ms, end_ms = window_bounds(scope.window)
    clauses = ['f.product_id=?', 'f.created_at_ms>=?', 'f.created_at_ms<?']
    values: list[object] = [scope.product_id, start_ms, end_ms]
    if scope.source is not None:
        clauses.append('f.source=?')
        values.append(scope.source)
    where = ' WHERE ' + ' AND '.join(clauses)

    rating_rows = db.execute('''SELECT f.rating, count(*) FROM voc_feedback f''' + where +
                              ' GROUP BY f.rating', values).fetchall()
    ratings = {row[0]: row[1] for row in rating_rows}
    volume = sum(ratings.values())
    rating_counts = tuple(ProductRatingCount(rating, ratings.get(rating, 0)) for rating in range(1, 6))
    topic_rows = db.execute('''SELECT tm.topic_id, count(DISTINCT f.id) AS volume
        FROM voc_feedback f JOIN voc_topic_matches tm ON tm.feedback_id=f.id''' + where +
        ' GROUP BY tm.topic_id ORDER BY volume DESC, tm.topic_id', values).fetchall()
    topic_counts = tuple(ProductTopicCount(row[0], row[1]) for row in topic_rows)
    return ProductInvestigationSummary(scope.product_id, product_title, scope.window, volume,
                                       rating_counts, topic_counts)
