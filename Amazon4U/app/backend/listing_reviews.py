from .store_rules import review_lines


def review_histogram(db, asin):
    return dict(db.execute('SELECT stars, count(*) FROM reviews WHERE parent_asin=? GROUP BY stars', (asin,)))


def listing_reviews(db, asin, page=1, stars=None, review_id=None):
    page_size = 5
    where = 'WHERE parent_asin=? AND (? IS NULL OR stars=?) AND (? IS NULL OR id=?)'
    filters = (asin, stars, stars, review_id, review_id)
    count = db.execute(f'SELECT count(*) FROM reviews {where}', filters).fetchone()[0]
    pages = (count + page_size - 1) // page_size
    page = min(page, max(1, pages))
    rows = db.execute(f'''SELECT id,stars,title,body,timestamp_ms FROM reviews {where}
        ORDER BY timestamp_ms DESC,id DESC LIMIT ? OFFSET ?''',
        (*filters, page_size, (page - 1) * page_size)).fetchall()
    items = [dict(row, body='\n'.join(review_lines(row['body']))) for row in rows]
    return {'items':items, 'page':page, 'pages':pages}
