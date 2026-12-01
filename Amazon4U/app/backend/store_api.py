import hashlib
import hmac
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

from fastapi import Cookie, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .archive_catalog import register_archive
from .archive_specs import specs_lookup
from .listing_reviews import listing_reviews, review_histogram
from .operator_oauth import DEMO_ORIGIN, OPERATOR_COOKIE
from .photo_gallery import gallery_lookup
from .photo_sources import direct_photo_lookup
from .shop_assistant import AssistantProvider, LocalDemoProvider, SPEC_TOPICS, UNVERIFIED_TOPICS, named_guitars
from .store_rules import (AMP, CABLE, RANK_COLUMNS, Filters, RankRow, comparison_summary, exact_model,
                          interpret, is_negated, money, quote_matches, sentences, shortlist, sound_line)


APP = Path(__file__).resolve().parents[1]
TTL = 7 * 86400
HISTORY_NOTE = 'Purchase history from the Amazon4U training data. Validation and test data are never shown.'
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
CREATE TABLE IF NOT EXISTS chat_turns (id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE, payload TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS chat_turns_session ON chat_turns(session_id,id);
CREATE TABLE IF NOT EXISTS signed_in (session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE);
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


class ChatRequest(BaseModel):
    text: str = Field(min_length=1, max_length=300)
    filters: Search
    view: Literal['browse','needs','shortlist','compare','product','listing','page','cart'] = 'browse'
    revision: str | None = Field(default=None, pattern=r'^[a-f0-9]{64}$')
    product_id: str | None = Field(default=None, pattern=r'^[A-Z0-9]{10}$')
    ids: list[str] = Field(default_factory=list, max_length=4)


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


def create_app(catalog: Path, state: Path, frontend: Path | None = None, photos: Path | None = None,
               *, archive: Path | None = None, archive_details: Path | None = None, photo_index: Path | None = None,
               gallery_index: Path | None = None, assistant_enabled: bool = False, assistant_provider: AssistantProvider | None = None,
               demo_shopper: Path | None = None, operator_proof: str | None = None):
    if operator_proof is not None and not re.fullmatch(r'[A-Za-z0-9_-]{43}', operator_proof):
        raise ValueError('Invalid operator browser proof')
    if not catalog.is_file():
        raise FileNotFoundError(f'Prepare the P1 catalog first: {catalog}')
    if archive is not None and not archive.is_file():
        raise FileNotFoundError(f'Prepare the Musical Instruments archive first: {archive}')
    if state.resolve() in {path.resolve() for path in (catalog, archive, archive_details, photo_index, gallery_index) if path is not None}:
        raise ValueError('Catalog and application state must be separate databases')
    if photo_index is not None and not photo_index.is_file():
        raise FileNotFoundError(f'Prepare the photo URL index first with --prepare-only: {photo_index}')
    find_direct_photo = direct_photo_lookup(photo_index) if photo_index is not None else None
    find_gallery = gallery_lookup(gallery_index) if photo_index is not None and gallery_index is not None else None
    api = FastAPI(title='Fretline', docs_url=None, redoc_url=None, openapi_url=None)

    def open_catalog():
        db = sqlite3.connect(catalog.resolve().as_uri() + '?mode=ro', uri=True)
        db.row_factory = sqlite3.Row
        return closing(db)

    with open_catalog() as db:
        versions = {row[0]:json.loads(row[1]) for row in db.execute('SELECT * FROM metadata')}
        current_rules = hashlib.sha256(Path(__file__).with_name('store_rules.py').read_bytes()).hexdigest()
        if versions.get('rulesVersion') != current_rules:
            raise ValueError(f'Catalog rules version does not match the running app: {catalog}. Rebuild the P1 catalog from the current checkout.')
        ranks = rows_from(db)
        brands = sorted({row.brand for row in ranks if row.eligible and row.brand})
    state.touch(mode=0o600, exist_ok=True)
    with closing(sqlite3.connect(state)) as db:
        db.executescript(STATE)
    eligible_ids = {row.parent_asin for row in ranks if row.eligible and row.hand}
    shopper = json.loads(demo_shopper.read_text()) if demo_shopper is not None else None
    if shopper is not None:
        unknown = [asin for asin in shopper['recommended'] if asin not in eligible_ids]
        if unknown:
            raise ValueError(f'Demo shopper recommends guitars outside the guided store: {unknown}')
        shopper['history'].sort(key=lambda item: item['date'], reverse=True)
    history_ids = {item['parent_asin'] for item in shopper['history']} if shopper is not None else set()
    photo_root = photos.resolve() if photos is not None else None

    def local_photo(asin):
        if photo_root is None or not re.fullmatch(r'[A-Z0-9]{10}', asin):
            return None
        path = (photo_root / f'{asin}.jpg').resolve()
        return path if path.parent == photo_root and path.is_file() else None

    def photo_url(asin):
        direct = find_direct_photo(asin) if find_direct_photo is not None else None
        return direct or (f'/api/photos/{asin}' if local_photo(asin) is not None else None)

    def card(db, asin, filters, topics=()):
        return dict(product_card(db, asin, filters, topics), photo=photo_url(asin))

    def archive_specs_for(asin):
        return lookup_specs(asin) if lookup_specs is not None else {}

    lookup_specs = specs_lookup(archive_details) if archive_details is not None else None
    archive_contains, archive_detail = (register_archive(api, archive, eligible_ids, photo_url, archive_specs_for)
                                        if archive is not None else (None, None))

    def has_listing(asin):
        return asin in eligible_ids or (archive_contains is not None and archive_contains(asin))

    @api.get('/api/photo-links')
    def photo_links(id: Annotated[list[str], Query(min_length=1, max_length=8)]):
        if any(not re.fullmatch(r'[A-Z0-9]{10}', asin) for asin in id):
            raise HTTPException(422, 'Invalid listing ID')
        return {asin: photo_url(asin) if has_listing(asin) else None for asin in dict.fromkeys(id)}

    @api.get('/api/photo-gallery/{asin}')
    def photo_gallery(asin: str):
        if not re.fullmatch(r'[A-Z0-9]{10}', asin) or not has_listing(asin):
            raise HTTPException(404, 'Listing not in the catalog')
        return find_gallery(asin) if find_gallery is not None else []

    @api.get('/api/photos/{asin}')
    def photo(asin: str):
        path = local_photo(asin)
        if path is None or not (has_listing(asin) or asin in history_ids):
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

    @api.post('/api/account/sign-in')
    def sign_in(response: Response, fretline: str | None = Cookie(None)):
        if shopper is None:
            raise HTTPException(404, 'No demo shopper in this demo')
        with open_state() as db, db:
            sid = ensure_session(db, fretline, response)
            db.execute('INSERT OR IGNORE INTO signed_in VALUES (?)', (sid,))
        return {'signedIn': True}

    @api.post('/api/account/sign-out')
    def sign_out(response: Response, fretline: str | None = Cookie(None)):
        with open_state() as db, db:
            if read_session(db, fretline, int(time.time()), response):
                db.execute('DELETE FROM signed_in WHERE session_id=?', (fretline,))
        return {'signedIn': False}

    @api.get('/api/account')
    def account(response: Response, fretline: str | None = Cookie(None)):
        if shopper is None:
            return {'available': False}
        with open_state() as db, db:
            active = read_session(db, fretline, int(time.time()), response)
            on = active and db.execute('SELECT 1 FROM signed_in WHERE session_id=?', (fretline,)).fetchone() is not None
        if not on:
            return {'signedIn': False}
        with open_catalog() as db:
            recommended = [card(db, asin, Filters()) for asin in shopper['recommended'][:4]]
        history = [dict(item, photo=photo_url(item['parent_asin'])) for item in shopper['history']]
        return {'signedIn': True, 'label': shopper['label'], 'history': history, 'recommended': recommended,
                'model': shopper['model'], 'note': HISTORY_NOTE}

    @api.get('/api/catalog')
    def browse(response: Response, fretline: str | None = Cookie(None), summary: bool = False):
        topics(fretline, None, response)
        if summary:
            return {'brands':brands, 'assistant':assistant_enabled}
        with open_catalog() as db:
            ids = [r.parent_asin for r in sorted(ranks,key=lambda r:(-r.popularity_count,r.parent_asin)) if r.eligible and r.hand]
            return {'brands':brands, 'items':[card(db, asin, Filters()) for asin in ids], 'assistant':assistant_enabled}

    @api.post('/api/interpret')
    def parse(payload: Needs, response: Response, fretline: str | None = Cookie(None)):
        parsed = interpret(payload.text, brands)
        context_id = secrets.token_urlsafe(16)
        with open_state() as db, db:
            sid = ensure_session(db, fretline, response)
            db.execute('INSERT INTO search_contexts VALUES (?, ?, ?)', (sid,context_id,json.dumps(parsed['youSaid'])))
        return dict(parsed, context=context_id)

    def result_revision(payload):
        return hashlib.sha256(json.dumps([payload.model_dump(), versions['catalogVersion'], versions['catalogReviewVersion'],
                                         versions['rankerVersion'], versions['rulesVersion']], sort_keys=True).encode()).hexdigest()

    def search_ids(db, payload):
        pool = ranks
        if payload.model.strip():
            matches = {r[0] for r in db.execute('SELECT parent_asin,title,brand FROM listings') if exact_model(payload.model,r[1],r[2])}
            pool = [row for row in ranks if row.parent_asin in matches]
        result = shortlist(pool, payload.filters())
        ids = result['eligibleIds'] if payload.model.strip() else result['ids']
        if payload.model.strip():
            counts = {row.parent_asin: row.popularity_count for row in pool}
            ids.sort(key=lambda asin: (-counts[asin], asin))
        return result, ids

    @api.post('/api/search')
    def search(payload: Search, response: Response, fretline: str | None = Cookie(None)):
        filters = payload.filters()
        words = topics(fretline, payload.context, response)
        with open_catalog() as db:
            result, ids = search_ids(db, payload)
            items = [card(db, asin, filters, words) for asin in ids]
            close = [dict(card(db, asin, filters, words), fails=reason) for asin,reason in result['close']]
        return {'items':items,'close':close,'fixes':result['fixes'],'matched':result['matched'],'within':result['within'],
                'youSaid':words,'revision':result_revision(payload),'rulesVersion':versions['rulesVersion']}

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
            data['histogram'] = review_histogram(db, asin)
            return data

    @api.get('/api/products/{asin}/reviews')
    def reviews(asin: str, response: Response, stars: Annotated[int|None, Query(ge=1,le=5)] = None,
                page: Annotated[int, Query(ge=1)] = 1, review_id: Annotated[int|None, Query(ge=1)] = None,
                fretline: str | None = Cookie(None)):
        topics(fretline, None, response)
        with open_catalog() as db:
            card(db,asin,Filters())
            return listing_reviews(db, asin, page, stars, review_id)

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

    if assistant_enabled:
        local = LocalDemoProvider()
        provider = assistant_provider if assistant_provider is not None else local

        def provider_for(request):
            if operator_proof is None:
                return provider
            proof = request.cookies.get(OPERATOR_COOKIE, '')
            if (request.headers.get('host') == '127.0.0.1:8766'
                    and request.headers.get('origin') in {None, DEMO_ORIGIN}
                    and request.headers.get('sec-fetch-site') in {None, 'same-origin'}
                    and hmac.compare_digest(proof.encode(), operator_proof.encode())):
                return provider
            return local

        @api.get('/api/chat/history')
        def chat_history(response: Response, fretline: str | None = Cookie(None)):
            with open_state() as db, db:
                if not read_session(db,fretline,int(time.time()),response):
                    return {'items':[]}
                rows = db.execute('''SELECT id,payload FROM chat_turns WHERE session_id=?
                    ORDER BY id DESC LIMIT 30''', (fretline,)).fetchall()
            return {'items':[dict(json.loads(saved), id=turn_id) for turn_id,saved in reversed(rows)]}

        @api.post('/api/chat')
        def chat(payload: ChatRequest, request: Request, response: Response, fretline: str | None = Cookie(None)):
            text = payload.text.strip()
            if not text:
                raise HTTPException(422, 'Enter a question')
            revision = result_revision(payload.filters)
            selected = tuple(dict.fromkeys(asin for asin in payload.ids if asin in eligible_ids))
            filters = payload.filters.filters()
            turn = {'question':text, 'revision':revision,
                    'answer': 'Try asking about the price, specs, or reviews of a product you have open.',
                    'evidence':[], 'action':None}
            with open_catalog() as db:
                if payload.view == 'shortlist':
                    if payload.revision != revision:
                        raise HTTPException(409, 'Search changed. Reopen the shortlist before asking about its positions.')
                    found, visible = search_ids(db, payload.filters)
                    if payload.filters.budget is not None and found['within'] and not payload.filters.model.strip():
                        visible = visible[:found['within']]
                elif payload.view == 'compare':
                    visible = list(selected)
                elif payload.view == 'product' and payload.product_id in eligible_ids:
                    visible = [payload.product_id]
                else:
                    visible = []
                selected_provider = provider_for(request)
                decision = selected_provider.decide(text)
                turn['interpretation'] = ('local_browser' if operator_proof is not None and selected_provider is local
                                          else decision.interpretation)
                if decision.intent == 'unknown' and UNVERIFIED_TOPICS.search(text):
                    turn['answer'] = "I can't verify compatibility or current stock from the archive."
                elif payload.view == 'listing' and decision.intent == 'evidence' and not decision.positions:
                    item = archive_detail(payload.product_id) if archive_detail is not None and payload.product_id else None
                    if item is None:
                        turn['answer'] = 'Open a product first so I know which listing to check.'
                    elif entry := archive_assistant_evidence(item, decision.topic):
                        turn.update(answer=entry['text'], evidence=[entry])
                    else:
                        turn['answer'] = "I couldn't find that information in this listing."
                elif any(index < 0 or index >= len(visible) for index in decision.positions):
                    turn['answer'] = 'That position is not on this page. Choose a guitar and ask again.'
                else:
                    if decision.positions:
                        targets = [visible[i] for i in decision.positions]
                    else:
                        names = {asin: db.execute('SELECT name FROM listings WHERE parent_asin=?',(asin,)).fetchone()[0] for asin in visible}
                        named = named_guitars(text, names)
                        chosen = list(selected) if decision.intent == 'compare' else [asin for asin in selected if asin in visible]
                        targets = named or chosen or (visible if len(visible) == 1 else [])
                    if decision.intent == 'compare':
                        if 2 <= len(targets) <= 4:
                            turn.update(answer=f'I opened Compare with these {len(targets)} guitars.', action={'kind':'compare','ids':targets})
                        else:
                            turn['answer'] = 'Select two to four guitars, or tell me which positions to compare.'
                    elif decision.intent == 'cart':
                        if len(targets) == 1:
                            item = card(db, targets[0], filters)
                            turn.update(answer=f'Add {item["name"]} to the demo cart?', action={'kind':'cart','parent_asin':targets[0]})
                        else:
                            turn['answer'] = 'Which one guitar would you like to add?'
                    elif decision.intent == 'filters':
                        parsed = interpret(text, brands)['filters']
                        patch = {key:parsed[key] for key in ('budget','sound','amp','cable','brand') if parsed[key]}
                        hand = re.search(r'\b(?:left|right)[ -]hand(?:ed)?\b',text,re.I)
                        if hand and not is_negated(text[:hand.start()]):
                            patch['hand'] = parsed['hand']
                        if patch:
                            turn.update(answer='I found these changes. Apply them to see the updated shortlist.', action={'kind':'filters','patch':patch})
                        else:
                            turn['answer'] = 'Choose a budget or another filter on Your needs to update the shortlist.'
                    elif decision.intent == 'evidence':
                        if not targets:
                            turn['answer'] = 'Open a product or tell me its position on the guitar shortlist.'
                        else:
                            evidence = [assistant_evidence(db,card(db,asin,filters),decision.topic,archive_specs_for) for asin in targets]
                            turn['evidence'] = [entry for entry in evidence if entry is not None]
                            if turn['evidence']:
                                turn['answer'] = '\n'.join(f'{entry["name"]}: {entry["text"]}' for entry in turn['evidence'])
                            else:
                                turn['answer'] = "I couldn't find that information for the selected guitar in the archive."
            with open_state() as db, db:
                sid = ensure_session(db,fretline,response)
                cursor = db.execute('INSERT INTO chat_turns(session_id,payload) VALUES (?,?)',(sid,json.dumps(turn)))
                db.execute('''DELETE FROM chat_turns WHERE session_id=? AND id IN
                    (SELECT id FROM chat_turns WHERE session_id=? ORDER BY id DESC LIMIT -1 OFFSET 30)''',(sid,sid))
                return dict(turn,id=cursor.lastrowid)

    if frontend is not None and frontend.is_dir():
        api.mount('/',StaticFiles(directory=frontend,html=True),name='storefront')
    return api


def specs_answer(specs, topic):
    if topic in SPEC_TOPICS:
        name = SPEC_TOPICS[topic][0]
        value = specs.get(name)
        return f'{name}: {value}.' if type(value) in (str, int, float) and str(value).strip() else None
    if topic == 'overview':
        facts = [f'{name}: {value}' for name, value in specs.items()
                 if type(value) in (str, int, float) and str(value).strip()]
        return '; '.join(facts[:4]) + '.' if facts else None
    return None


def archive_assistant_evidence(item, topic):
    if topic == 'price':
        text = (f'Archived listing price: {money(item["price"])}.' if item['price'] is not None
                else 'The archive does not list a price for this item.')
    elif topic == 'reviews':
        count = sum(item['histogram'].values())
        text = (f'{count:,} archived {"review" if count == 1 else "reviews"} for this listing. Open it to read them.' if count
                else 'No archived reviews for this listing.')
    else:
        text = specs_answer(item['specs'], topic)
    return {'name':item['title'], 'parent_asin':item['id'], 'kind':'listing', 'view':'listing', 'text':text} if text else None


def assistant_evidence(db, item, topic, extra_specs):
    entry = {'name':item['name'], 'parent_asin':item['parent_asin'], 'kind':'listing'}
    if topic in SPEC_TOPICS or topic == 'overview':
        text = specs_answer({**extra_specs(item['parent_asin']), **item['specs']}, topic)
        return dict(entry, text=text) if text else None
    if topic == 'pickups':
        value = item['specs'].get('Guitar Pickup Configuration')
        return dict(entry,text=f'Listing pickup configuration: {value}.' if value else 'The listing does not specify the pickups.')
    if topic == 'price':
        return dict(entry,text=f'Archived listing amount {money(item["price"])}. Setup total {money(item["setup_total"])}. USD is the demo convention.')
    if topic == 'setup':
        return dict(entry,text='; '.join(f'{part["part"]}: {"included" if part["included"] else "not confirmed included"}' for part in item['setup'])+'.')
    terms = {'tuning':('in tune','hold tuning','holds tuning','retune','tuning'),
             'beginner':('beginner','first guitar','easy to play'), 'reviews':()}.get(topic)
    if terms is None:
        return None
    matches = db.execute('SELECT id,stars,body FROM reviews WHERE parent_asin=? ORDER BY timestamp_ms DESC,id DESC', (item['parent_asin'],))
    for review in matches:
        for sentence in sentences(review['body']):
            if 20 <= len(sentence) <= 280 and (not terms or quote_matches(sentence,terms)):
                return dict(entry,kind='review',review_id=review['id'],
                            text=f'One archived {review["stars"]}-star review says: “{sentence}” Reviews may cover other variants.')
    return None


def demo(*, assistant_provider: AssistantProvider | None = None, operator_proof: str | None = None):
    archive_details = Path(os.environ.get('FRETLINE_ARCHIVE_DETAILS', APP/'data/archive-specs-v1.sqlite'))
    gallery_index = APP/'data/archive-photo-gallery-v1.sqlite'
    shopper = APP/'data/demo-shopper-v1.json'
    return create_app(Path(os.environ.get('FRETLINE_CATALOG', APP/'data/fretline-p1-v6.sqlite')),
                      Path(os.environ.get('FRETLINE_STATE', APP/'data/session.sqlite')), APP/'frontend/dist', APP/'data/photos',
                      archive=Path(os.environ.get('FRETLINE_ARCHIVE', APP/'data/catalog-musical-instruments-v2.sqlite')),
                      archive_details=archive_details if archive_details.is_file() else None,
                      photo_index=APP/'data/photos/archive-photo-queue.sqlite' if os.environ.get('FRETLINE_PHOTOS') == 'direct' else None,
                      gallery_index=gallery_index if gallery_index.is_file() else None,
                      assistant_enabled=assistant_provider is not None or os.environ.get('FRETLINE_ASSISTANT') == 'local',
                      assistant_provider=assistant_provider, operator_proof=operator_proof,
                      demo_shopper=shopper if shopper.is_file() else None)
