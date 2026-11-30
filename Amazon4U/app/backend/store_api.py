import hashlib
import json
import os
import re
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from fastapi import Cookie, FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .store_rules import (AMP, CABLE, RANK_COLUMNS, Filters, RankRow, comparison_summary, exact_model,
                          interpret, money, quote_matches, review_lines, shortlist, sound_line)


APP = Path(__file__).resolve().parents[1]
TTL = 7 * 86400
STATE = '''
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, created INTEGER NOT NULL,
    last_used INTEGER NOT NULL, words TEXT NOT NULL DEFAULT '[]');
CREATE TABLE IF NOT EXISTS cart_items (session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    parent_asin TEXT NOT NULL, quantity INTEGER NOT NULL CHECK(quantity BETWEEN 1 AND 99),
    PRIMARY KEY(session_id,parent_asin));
CREATE TABLE IF NOT EXISTS search_contexts (session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    context_id TEXT NOT NULL, words TEXT NOT NULL, PRIMARY KEY(session_id,context_id));
CREATE TABLE IF NOT EXISTS cart_actions (session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    action_id TEXT NOT NULL, parent_asin TEXT NOT NULL, delta INTEGER NOT NULL,
    PRIMARY KEY(session_id,action_id));
'''


class Search(BaseModel):
    budget: int | None = Field(default=None, ge=1, le=99999999)
    hand: Literal['right','left','any'] = 'right'
    brand: str = Field(default='', max_length=80)
    amp: bool = False
    cable: bool = False
    sound: Literal['','bright','warm'] = ''
    goal: Literal['','first guitar'] = ''
    model: str = Field(default='', max_length=150)
    context: str | None = Field(default=None, pattern=r'^[A-Za-z0-9_-]{22}$')

    def filters(self):
        return Filters(**self.model_dump(include=set(Filters.__dataclass_fields__)))


class Compare(Search):
    ids: list[str] = Field(min_length=2, max_length=4)


class Needs(BaseModel):
    text: str = Field(min_length=1, max_length=250)


class CartChange(BaseModel):
    quantity: int = Field(ge=0, le=99)


class CartAction(BaseModel):
    delta: Literal[-1, 1]
    action_id: UUID


def rows_from(db):
    result = db.execute('SELECT * FROM rank_inputs')
    if tuple(col[0] for col in result.description) != RANK_COLUMNS:
        raise RuntimeError('Invalid ranking columns')
    return [RankRow(*row) for row in result]


def pick_quote(db, asin, topics, goal):
    fallback = ('beginner','first guitar','kid') if goal else ()
    for terms in (topics, fallback):
        if not terms:
            continue
        results = db.execute('''SELECT r.id,r.stars,q.sentence FROM reviews r JOIN quote_sentences q ON q.review_id=r.id
            WHERE r.parent_asin=? AND r.stars>=4 ORDER BY r.timestamp_ms DESC,r.id DESC,q.position''', (asin,))
        for row in results:
            if quote_matches(row['sentence'], terms):
                return dict(row)
    return None


def product_card(db, asin, filters, topics=()):
    row = db.execute('SELECT * FROM listings WHERE parent_asin=? AND setup_total IS NOT NULL AND hand<>\'\'', (asin,)).fetchone()
    if row is None:
        raise HTTPException(404, 'Guitar not in the demo catalog')
    data = dict(row)
    for key in ('specs','features','description'):
        data[key] = json.loads(data.pop(key + '_json'))
    data['priceCurrencyBasis'] = 'demo convention; currency not specified by archive'
    evidence = {key: {'status':'listing' if value else 'not_listed', 'value':value or None,
                      'source':'2023 listing details'} for key,value in data['specs'].items()}
    original_brand = data['specs'].get('Brand')
    if original_brand and original_brand.casefold() != row['brand'].casefold():
        evidence['Brand'] = {'status':'conflict','value':original_brand,'source':'2023 listing details',
                             'filterValue':row['brand'],'filterSource':'2023 listing title'}
    data['specEvidence'] = evidence
    data['sound_line'] = sound_line(row['pickup'], filters.sound)
    data['setup'] = [{'part':part,'name':name,'price':price,'included':bool(included)}
                     for part, included, (_,name,price) in (('Practice amp',row['amp'],AMP),('Instrument cable',row['cable'],CABLE))]
    data['needed'] = [{'name':item['name'],'price':item['price']} for item in data['setup'] if not item['included']]
    data['quote'] = pick_quote(db, asin, topics, filters.goal)
    return data


def create_app(catalog: Path, state: Path, frontend: Path | None = None, photos: Path | None = None):
    if not catalog.is_file():
        raise FileNotFoundError(f'Prepare the P1 catalog first: {catalog}')
    if state.resolve() == catalog.resolve():
        raise ValueError('Catalog and application state must be separate databases')
    api = FastAPI(title='Fretline', docs_url=None, redoc_url=None, openapi_url=None)

    def open_catalog():
        db = sqlite3.connect(catalog.resolve().as_uri() + '?mode=ro', uri=True)
        db.row_factory = sqlite3.Row
        return closing(db)

    state.touch(mode=0o600, exist_ok=True)
    with closing(sqlite3.connect(state)) as db:
        db.executescript(STATE)
    with open_catalog() as db:
        versions = {row[0]:json.loads(row[1]) for row in db.execute('SELECT * FROM metadata')}
        ranks = rows_from(db)
        brands = sorted({row.brand for row in ranks if row.eligible and row.brand})
    eligible_ids = {row.parent_asin for row in ranks if row.eligible and row.hand}
    photo_root = photos.resolve() if photos is not None else None

    def local_photo(asin):
        if photo_root is None or asin not in eligible_ids or not re.fullmatch(r'[A-Z0-9]{10}', asin):
            return None
        path = (photo_root / f'{asin}.jpg').resolve()
        return path if path.parent == photo_root and path.is_file() else None

    def card(db, asin, filters, topics=()):
        result = product_card(db, asin, filters, topics)
        result['photo'] = f'/api/photos/{asin}' if local_photo(asin) is not None else None
        return result

    @api.get('/api/photos/{asin}')
    def photo(asin: str):
        path = local_photo(asin)
        if path is None:
            raise HTTPException(404, 'No local listing photo')
        return FileResponse(path, media_type='image/jpeg')

    def open_state():
        db = sqlite3.connect(state, timeout=5)
        db.execute('PRAGMA foreign_keys=ON')
        return closing(db)

    def renew_cookie(response, sid):
        response.set_cookie('fretline', sid, httponly=True, samesite='strict', max_age=TTL)
        response.set_cookie('fretline_seen', '1', httponly=True, samesite='strict', max_age=4 * TTL)

    def read_session(db, sid, now, response):
        if not sid or not re.fullmatch(r'[\w-]{30,55}', sid, flags=re.ASCII):
            return False
        updated = db.execute('UPDATE sessions SET last_used=? WHERE id=? AND last_used>=?', (now,sid,now-TTL))
        if updated.rowcount:
            renew_cookie(response, sid)
            return True
        return False

    def ensure_session(db, sid, response):
        now = int(time.time())
        db.execute('DELETE FROM sessions WHERE last_used<?', (now-TTL,))
        if not read_session(db,sid,now,response):
            sid = secrets.token_urlsafe(32)
            db.execute('INSERT INTO sessions(id,created,last_used) VALUES (?, ?, ?)', (sid,now,now))
            renew_cookie(response, sid)
        return sid

    def topics(sid, context_id, response):
        with open_state() as db, db:
            if not read_session(db, sid, int(time.time()), response) or context_id is None:
                return []
            row = db.execute('SELECT words FROM search_contexts WHERE session_id=? AND context_id=?', (sid,context_id)).fetchone()
            return json.loads(row[0]) if row else []

    @api.get('/api/catalog')
    def browse(response: Response, fretline: str | None = Cookie(None)):
        topics(fretline, None, response)
        with open_catalog() as db:
            ids = [r.parent_asin for r in sorted(ranks,key=lambda r:(-r.popularity_count,r.parent_asin)) if r.eligible and r.hand]
            return {'brands':brands, 'items':[card(db, asin, Filters()) for asin in ids]}

    @api.post('/api/interpret')
    def parse(payload: Needs, response: Response, fretline: str | None = Cookie(None)):
        parsed = interpret(payload.text, brands)
        context_id = secrets.token_urlsafe(16)
        with open_state() as db, db:
            sid = ensure_session(db, fretline, response)
            db.execute('INSERT INTO search_contexts VALUES (?, ?, ?)', (sid,context_id,json.dumps(parsed['youSaid'])))
        return dict(parsed, context=context_id)

    @api.post('/api/search')
    def search(payload: Search, response: Response, fretline: str | None = Cookie(None)):
        filters = payload.filters()
        words = topics(fretline, payload.context, response)
        with open_catalog() as db:
            pool = ranks
            if payload.model.strip():
                matches = {r[0] for r in db.execute('SELECT parent_asin,title,brand FROM listings') if exact_model(payload.model,r[1],r[2])}
                pool = [row for row in ranks if row.parent_asin in matches]
            result = shortlist(pool, filters)
            ids = result['eligibleIds'] if payload.model.strip() else result['ids']
            if payload.model.strip():
                ids.sort(key=lambda asin: (-next(r.popularity_count for r in pool if r.parent_asin == asin), asin))
            items = [card(db, asin, filters, words) for asin in ids]
            close = [dict(card(db, asin, filters, words), fails=reason) for asin,reason in result['close']]
        revision = hashlib.sha256(json.dumps([payload.model_dump(), versions['catalogVersion'], versions['catalogReviewVersion'],
                                              versions['rankerVersion'], versions['rulesVersion']], sort_keys=True).encode()).hexdigest()
        return {'items':items,'close':close,'fixes':result['fixes'],'matched':result['matched'],'within':result['within'],
                'youSaid':words,'revision':revision,'rulesVersion':versions['rulesVersion']}

    @api.post('/api/compare')
    def compare(payload: Compare, response: Response, fretline: str | None = Cookie(None)):
        if len(set(payload.ids)) != len(payload.ids):
            raise HTTPException(422, 'Choose distinct guitars')
        filters = payload.filters()
        words = topics(fretline, payload.context, response)
        with open_catalog() as db:
            items = [card(db, asin, filters, words) for asin in payload.ids]
        return {'items':items, 'summary':comparison_summary(items,filters)}

    @api.get('/api/products/{asin}')
    def product(asin: str, response: Response, fretline: str | None = Cookie(None)):
        topics(fretline, None, response)
        with open_catalog() as db:
            data = card(db,asin,Filters())
            data['histogram'] = dict(db.execute('SELECT stars, count(*) FROM reviews WHERE parent_asin=? GROUP BY stars', (asin,)))
            return data

    @api.get('/api/products/{asin}/reviews')
    def reviews(asin: str, response: Response, stars: Annotated[int|None, Query(ge=1,le=5)] = None,
                offset: Annotated[int, Query(ge=0)] = 0, review_id: Annotated[int|None, Query(ge=1)] = None,
                fretline: str | None = Cookie(None)):
        topics(fretline, None, response)
        with open_catalog() as db:
            card(db,asin,Filters())
            rows = db.execute('''SELECT id,stars,title,body,timestamp_ms FROM reviews WHERE parent_asin=?
                AND (? IS NULL OR stars=?) AND (? IS NULL OR id=?) ORDER BY timestamp_ms DESC,id DESC LIMIT 21 OFFSET ?''',
                (asin,stars,stars,review_id,review_id,offset)).fetchall()
            items = [dict(r, body='\n'.join(review_lines(r['body']))) for r in rows[:20]]
            return {'items':items, 'next':offset+20 if len(rows)>20 else None}

    @api.get('/api/cart')
    def cart(response: Response, fretline: str | None = Cookie(None), fretline_seen: str | None = Cookie(None)):
        with open_state() as db, db:
            active = read_session(db,fretline,int(time.time()),response)
            saved = db.execute('SELECT parent_asin,quantity FROM cart_items WHERE session_id=? ORDER BY parent_asin',(fretline,)).fetchall() if active else []
        with open_catalog() as db:
            return {'items':[dict(card(db,asin,Filters()),quantity=qty) for asin,qty in saved], 'expired':bool((fretline or fretline_seen == '1') and not active)}

    @api.put('/api/cart/{asin}')
    def change_cart(asin: str, payload: CartChange, response: Response, fretline: str | None = Cookie(None)):
        with open_catalog() as db:
            data = card(db,asin,Filters())
        with open_state() as db, db:
            sid = ensure_session(db,fretline,response)
            if payload.quantity:
                db.execute('''INSERT INTO cart_items VALUES (?, ?, ?) ON CONFLICT(session_id,parent_asin)
                    DO UPDATE SET quantity=excluded.quantity''',(sid,asin,payload.quantity))
            else:
                db.execute('DELETE FROM cart_items WHERE session_id=? AND parent_asin=?',(sid,asin))
        return {'quantity':payload.quantity,'needed':data['needed']}

    @api.patch('/api/cart/{asin}')
    def increment_cart(asin: str, payload: CartAction, response: Response, fretline: str | None = Cookie(None)):
        with open_catalog() as db:
            data = card(db,asin,Filters())
        with open_state() as db, db:
            sid = ensure_session(db,fretline,response)
            action_id = str(payload.action_id)
            prior = db.execute('SELECT parent_asin,delta FROM cart_actions WHERE session_id=? AND action_id=?', (sid,action_id)).fetchone()
            if prior is not None and prior != (asin,payload.delta):
                raise HTTPException(409, 'Cart action ID already used')
            row = db.execute('SELECT quantity FROM cart_items WHERE session_id=? AND parent_asin=?', (sid,asin)).fetchone()
            quantity = row[0] if row else 0
            if prior is None:
                quantity = max(0, min(99, quantity + payload.delta))
                db.execute('INSERT INTO cart_actions VALUES (?, ?, ?, ?)', (sid,action_id,asin,payload.delta))
                if quantity:
                    db.execute('''INSERT INTO cart_items VALUES (?, ?, ?) ON CONFLICT(session_id,parent_asin)
                        DO UPDATE SET quantity=excluded.quantity''', (sid,asin,quantity))
                else:
                    db.execute('DELETE FROM cart_items WHERE session_id=? AND parent_asin=?', (sid,asin))
        return {'quantity':quantity,'needed':data['needed']}

    if frontend is not None and frontend.is_dir():
        api.mount('/',StaticFiles(directory=frontend,html=True),name='storefront')
    return api


def demo():
    return create_app(Path(os.environ.get('FRETLINE_CATALOG', APP/'data/fretline-p1-v5.sqlite')),
                      Path(os.environ.get('FRETLINE_STATE', APP/'data/session.sqlite')), APP/'frontend/dist', APP/'data/photos')
