import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal
from uuid import UUID

from fastapi import Cookie, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent.live import mount_live_shopping
from .agent.local_shopping import DemoShopper
from .agent.loop import ModelPort
from .agent.observability import build_trace_sink
from .agent.preview import mount_shopping_preview
from .agent.recommendations import RecommendationCatalog
from .agent.tools import ProductCard
from .archive_catalog import register_archive
from .archive_specs import specs_lookup
from .cart_commands import (
    CART_LIMIT,
    SESSION_TTL as TTL,
    CartCommand,
    CartCommandError,
    cart_command_transaction,
    initialize_cart_commands,
)
from .listing_reviews import listing_reviews, review_histogram
from .operator_oauth import DEMO_ORIGIN, OPERATOR_COOKIE
from .photo_gallery import gallery_lookup
from .photo_sources import direct_photo_lookup
from .store_rules import (AMP, CABLE, RANK_COLUMNS, Filters, RankRow, exact_model,
                          interpret, money, quote_matches, shortlist, sound_line)
from .export_customer_profiles import TRAINING_SHA256
from .voc.customer_inference import CustomerRecommendationScorer
from .voc.graph import ProductGraphFacts
from .voc.router import create_router as create_voc_router
from .voc.topics import load_topic_config


APP = Path(__file__).resolve().parents[1]
_CART_LISTING_NOT_FOUND = 'Listing not in the catalog'
_CART_ERRORS = {
    'listing_unavailable': (404, _CART_LISTING_NOT_FOUND),
    'key_conflict': (409, 'Cart action ID already used'),
    'quantity_cap': (409, f'The demo cart allows up to {CART_LIMIT} of each item'),
    'session_inactive': (409, 'Cart session expired'),
}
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


ListingId = Annotated[str, Field(pattern=r'^[A-Z0-9]{10}$')]


class Compare(BaseModel):
    ids: list[ListingId] = Field(min_length=2, max_length=4)


class Needs(BaseModel):
    text: str = Field(min_length=1, max_length=250)


class CartChange(BaseModel):
    quantity: int = Field(strict=True, ge=0, le=CART_LIMIT)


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
               gallery_index: Path | None = None,
               home_picks: Path | None = None, browse_order: Path | None = None,
               operator_proof: str | None = None,
               shopping_model: ModelPort | None = None, operator_check: Callable[[], bool] | None = None,
               live_model: ModelPort | None = None, voc_database: Path | None = None,
               voc_staff_key: str | None = None, voc_model: ModelPort | None = None,
               voc_graph_facts: Path | None = None, voc_preferences_artifact: Path | None = None,
               voc_customer_profiles_artifact: Path | None = None,
               voc_customer_profile_user_map_artifact: Path | None = None,
               voc_model_data_root: Path | None = None, voc_rating_checkpoint: Path | None = None,
               voc_customer_recommendation_scorer: CustomerRecommendationScorer | None = None):
    if live_model is not None and (operator_proof is None or archive is None or shopping_model is not None or operator_check is not None):
        raise ValueError('Live shopping requires private sign-in, an archive, and no other assistant mode')
    if operator_check is not None and (operator_proof is None or shopping_model is not None):
        raise ValueError('The ChatGPT check needs private operator sign-in and cannot run alongside chat')
    if shopping_model is not None and archive is None:
        raise ValueError('Shopping preview needs the archive')
    if operator_proof is not None and not re.fullmatch(r'[A-Za-z0-9_-]{43}', operator_proof):
        raise ValueError('Invalid operator browser proof')
    if not catalog.is_file():
        raise FileNotFoundError(f'Prepare the P1 catalog first: {catalog}')
    if archive is not None and not archive.is_file():
        raise FileNotFoundError(f'Prepare the Musical Instruments archive first: {archive}')
    if browse_order is not None and not browse_order.is_file():
        raise FileNotFoundError(f'Prepare the KG-only browse order first: {browse_order}')
    if browse_order is not None and archive is None:
        raise ValueError('KG-only browse order needs the Musical Instruments archive')
    if state.resolve() in {path.resolve() for path in (catalog, archive, archive_details, photo_index, gallery_index, browse_order) if path is not None}:
        raise ValueError('Catalog and application state must be separate databases')
    if voc_database is None:
        voc_database = APP/'data/voc.sqlite'
    if voc_model is not None and (voc_staff_key is None or len(voc_staff_key) < 32):
        raise ValueError('Ask VOC requires a staff key of at least 32 characters')
    graph = (ProductGraphFacts(voc_graph_facts) if voc_model is not None and voc_graph_facts is not None
             and voc_graph_facts.is_file() else None)
    protected_databases = {path.resolve() for path in (catalog, state, archive, archive_details, photo_index,
                                                        gallery_index, browse_order) if path is not None}
    if voc_database.resolve() in protected_databases:
        raise ValueError('VOC data must use a separate SQLite database')
    if photo_index is not None and not photo_index.is_file():
        raise FileNotFoundError(f'Prepare the photo URL index first with --prepare-only: {photo_index}')
    find_direct_photo = direct_photo_lookup(photo_index) if photo_index is not None else None
    find_gallery = gallery_lookup(gallery_index) if photo_index is not None and gallery_index is not None else None
    api = FastAPI(title='Fretline', docs_url=None, redoc_url=None, openapi_url=None)
    topic_config = load_topic_config(Path(__file__).with_name('voc')/'topics.json')
    if voc_preferences_artifact is None:
        voc_preferences_artifact = APP/'data/recommendation-preferences-v1.json'
    if voc_customer_profiles_artifact is None:
        voc_customer_profiles_artifact = APP/'data/customer-profiles-v2.json'
    if voc_customer_profile_user_map_artifact is None:
        voc_customer_profile_user_map_artifact = APP/'data/customer-profile-users-v1.json'
    customer_recommendation_scorer = voc_customer_recommendation_scorer
    if (customer_recommendation_scorer is None and voc_model_data_root is not None
            and voc_rating_checkpoint is not None and archive is not None):
        customer_recommendation_scorer = CustomerRecommendationScorer(
            voc_model_data_root, voc_rating_checkpoint, archive, TRAINING_SHA256)
    api.include_router(create_voc_router(
        voc_database, voc_staff_key, topic_config, voc_preferences_artifact,
        customer_profiles_path=voc_customer_profiles_artifact,
        customer_profile_user_map_path=voc_customer_profile_user_map_artifact,
        customer_recommendation_scorer=customer_recommendation_scorer,
        assistant_model=voc_model, graph_facts=graph,
    ))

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
        initialize_cart_commands(db)
    eligible_ids = {row.parent_asin for row in ranks if row.eligible and row.hand}
    if home_picks is not None and archive is None:
        raise ValueError('Home picks need the Musical Instruments archive')
    picks = json.loads(home_picks.read_text()) if home_picks is not None else None
    shopper = picks['shopper'] if picks is not None else None
    if shopper is not None:
        shopper['history'].sort(key=lambda item: item['date'], reverse=True)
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
    shelf = register_archive(api, archive, eligible_ids, photo_url, archive_specs_for, browse_order) if archive is not None else None
    if picks is not None:
        popular = shelf.listings(picks['popular']['items'])
        recommended = shelf.listings(shopper['recommended'])
        shelf.listings([item['parent_asin'] for item in shopper['history']])

    def has_listing(asin):
        return asin in eligible_ids or (shelf is not None and shelf.contains(asin))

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
        if path is None or not has_listing(asin):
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

    def shopper_signed_in(fretline: str | None, response: Response) -> bool:
        with open_state() as db, db:
            active = read_session(db, fretline, int(time.time()), response)
            return active and db.execute('SELECT 1 FROM signed_in WHERE session_id=?', (fretline,)).fetchone() is not None

    @api.get('/api/account')
    def account(response: Response, fretline: str | None = Cookie(None)):
        if shopper is None:
            return {'available': False}
        if not shopper_signed_in(fretline, response):
            return {'signedIn': False}
        history = [dict(item, photo=photo_url(item['parent_asin'])) for item in shopper['history']]
        return {'signedIn': True, 'label': shopper['label'], 'history': history, 'recommended': recommended}

    @api.get('/api/home-picks')
    def home():
        return {'popular': popular if picks is not None else []}

    @api.get('/api/catalog')
    def browse(response: Response, fretline: str | None = Cookie(None), summary: bool = False):
        topics(fretline, None, response)
        if summary:
            return {'brands': brands, 'shoppingChat': shopping_model is not None or live_model is not None,
                    'liveShopping': live_model is not None,
                    'chatgptCheck': operator_check is not None}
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
    def compare(payload: Compare):
        if len(set(payload.ids)) != len(payload.ids):
            raise HTTPException(422, 'Choose distinct products')
        details = [shelf.detail(asin) for asin in payload.ids] if shelf is not None else [None]
        if None in details:
            raise HTTPException(404, 'Listing not in the archive')
        items = [comparison_item(detail) for detail in details]
        return {'items': items, 'rows': comparison_rows(items), 'summary': comparison_lines(items)}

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

    def cart_product(db, asin):
        if shelf is not None and shelf.contains(asin):
            item = shelf.listings([asin])[0]
            return {'parent_asin': asin, 'name': item['title'], 'price': item['price'], 'photo': item['photo']}
        if asin in eligible_ids:
            item = db.execute('SELECT name,price FROM listings WHERE parent_asin=?', (asin,)).fetchone()
            return dict(item, parent_asin=asin, photo=photo_url(asin))
        return None

    @api.get('/api/cart')
    def cart(response: Response, fretline: str | None = Cookie(None), fretline_seen: str | None = Cookie(None)):
        with open_state() as db, db:
            active = read_session(db,fretline,int(time.time()),response)
            saved = db.execute('SELECT parent_asin,quantity FROM cart_items WHERE session_id=? ORDER BY parent_asin',(fretline,)).fetchall() if active else []
        with open_catalog() as db:
            items = []
            for asin, qty in saved:
                item = cart_product(db, asin)
                if item is None:
                    item = {'parent_asin': asin, 'name': f'Listing unavailable ({asin})', 'price': None,
                            'photo': None, 'unavailable': True}
                items.append(dict(item, quantity=qty))
        return {'items': items, 'expired': bool((fretline or fretline_seen == '1') and not active)}

    def cart_quantity(db, sid, asin):
        row = db.execute('SELECT quantity FROM cart_items WHERE session_id=? AND parent_asin=?', (sid, asin)).fetchone()
        return row[0] if row else 0

    def apply_manual_cart_command(command: CartCommand, fretline: str | None, response: Response) -> int:
        with open_state() as db, cart_command_transaction(db) as execute:
            sid = ensure_session(db, fretline, response)
            if (command.operation == 'set' and command.amount == 0 and not has_listing(command.asin)
                    and not cart_quantity(db, sid, command.asin)):
                raise HTTPException(404, _CART_LISTING_NOT_FOUND)
            try:
                execute(sid, command, available=has_listing)
            except CartCommandError as error:
                if error.code != 'legacy_replay':
                    status, detail = _CART_ERRORS.get(error.code, (500, 'Cart update failed'))
                    raise HTTPException(status, detail) from None
            # PATCH retries return the current quantity, not the original receipt.
            return cart_quantity(db, sid, command.asin)

    @api.put('/api/cart/{asin}')
    def change_cart(asin: ListingId, payload: CartChange, response: Response, fretline: str | None = Cookie(None)):
        if payload.quantity and not has_listing(asin):
            raise HTTPException(404, _CART_LISTING_NOT_FOUND)
        command = CartCommand('set', asin, 'manual', f'put:{secrets.token_urlsafe(32)}', payload.quantity)
        return {'quantity': apply_manual_cart_command(command, fretline, response)}

    @api.patch('/api/cart/{asin}')
    def increment_cart(asin: ListingId, payload: CartAction, response: Response, fretline: str | None = Cookie(None)):
        with open_catalog() as db:
            item = cart_product(db, asin)
            if item is None:
                raise HTTPException(404, _CART_LISTING_NOT_FOUND)
            setup = None
            if asin in eligible_ids:
                guitar = product_card(db, asin, Filters())
                setup = {'needed': guitar['needed'], 'unsure': guitar['unsure']}
        command = CartCommand('adjust', asin, 'manual', str(payload.action_id), payload.delta)
        quantity = apply_manual_cart_command(command, fretline, response)
        return {'quantity': quantity, 'item': item, 'setup': setup}

    if operator_check is not None and operator_proof is not None:
        check_lock = Lock()
        check_started = False

        @api.post('/api/chatgpt-check')
        def chatgpt_synthetic_check(request: Request, response: Response):
            nonlocal check_started
            proof = request.cookies.get(OPERATOR_COOKIE, '')
            if (request.headers.get('host') != '127.0.0.1:8766'
                    or request.headers.get('origin') != DEMO_ORIGIN
                    or request.headers.get('sec-fetch-site') not in (None, 'same-origin')
                    or not hmac.compare_digest(proof.encode(), operator_proof.encode())):
                raise HTTPException(403, 'Use the browser you signed in with')
            with check_lock:
                if check_started:
                    raise HTTPException(409, 'The one-time check has already started')
                check_started = True
            response.headers['Cache-Control'] = 'no-store'
            return {'passed': operator_check()}

    def shopping_session(cookie: str | None, response: Response) -> str:
        with open_state() as db, db:
            return ensure_session(db, cookie, response)

    trace_sink = build_trace_sink()
    if shopping_model is not None and shelf is not None:
        mount_shopping_preview(api, shopping_model, shelf, shopping_session, open_state=open_state,
                               trace_sink=trace_sink)

    if live_model is not None and shelf is not None and operator_proof is not None:
        demo_shopper = None if shopper is None else DemoShopper(shopper['label'], tuple(
            ProductCard(id=item['id'], title=item['title'], price=item['price'], category=item['category'],
                        photo=item['photo'], reason='', source_id=None, label='Recommended for you')
            for item in recommended
        ))
        recommendation_catalog = None
        if shopper is not None and 'rankedProductIds' in shopper:
            history_ids = {item['parent_asin'] for item in shopper['history']}
            kg_only_ids = ()
            if browse_order is not None:
                order_uri = browse_order.resolve().as_uri() + '?mode=ro'
                with closing(sqlite3.connect(order_uri, uri=True)) as db:
                    kg_only_ids = tuple(row[0] for row in db.execute(
                        'SELECT asin FROM product_order ORDER BY position') if row[0] not in history_ids)
            popularity_ids = tuple(asin for asin in shopper.get('popularityProductIds', ())
                                   if asin not in history_ids)
            def archive_recommendations(query, exclude_ids):
                return shelf.search_for_agent(
                    query.query, query.category, query.minimum, query.maximum, brand=query.brand,
                    include_terms=query.include_terms, exclude_terms=query.exclude_terms,
                    exclude_ids=exclude_ids, limit=query.limit)

            recommendation_catalog = RecommendationCatalog(
                tuple(asin for asin in shopper['rankedProductIds'] if asin not in history_ids),
                shelf.select_recommendations, kg_only_ids, popularity_ids, archive_recommendations)
        mount_live_shopping(api, live_model, shelf, operator_proof, shopper=demo_shopper,
                            signed_in=shopper_signed_in, session=shopping_session, open_state=open_state,
                            trace_sink=trace_sink, recommendations=recommendation_catalog)

    if frontend is not None and frontend.is_dir():
        api.mount('/',StaticFiles(directory=frontend,html=True),name='storefront')
    return api


def short_title(title, words=6):
    parts = title.split()
    return ' '.join(parts[:words]).rstrip(' |,;:-–') + ('…' if len(parts) > words else '')


def listing_facts(specs):
    return {name: str(value).strip() for name, value in specs.items()
            if type(value) in (str, int, float) and str(value).strip()}


def comparison_item(detail):
    return {key: detail[key] for key in ('id', 'title', 'category', 'price', 'photo', 'guided')} | {
        'name': short_title(detail['title']), 'reviews': sum(detail['histogram'].values()), 'specs': listing_facts(detail['specs'])}


def comparison_rows(items):
    spelling, order = {}, {}
    for item in items:
        item['specs'] = {spelling.setdefault(name.casefold(), name): value for name, value in item['specs'].items()}
        for name in item['specs']:
            order.setdefault(name, len(order))
    return sorted(order, key=lambda name: (-sum(name in item['specs'] for item in items), order[name]))


def comparison_lines(items):
    priced = [item for item in items if item['price'] is not None]
    lines = []
    if priced:
        least = min(item['price'] for item in priced)
        lines.append(f'Lowest listed price: {", ".join(i["name"] for i in priced if i["price"] == least)} at {money(least)}.')
    if unpriced := [item['name'] for item in items if item['price'] is None]:
        lines.append(f'No price listed: {", ".join(unpriced)}.')
    categories = dict.fromkeys(item['category'] for item in items)
    lines.append(f'All in {next(iter(categories))}.' if len(categories) == 1
                 else 'Different categories: ' + '; '.join(f'{i["name"]} ({i["category"]})' for i in items) + '.')
    most = max(item['reviews'] for item in items)
    if most:
        lines.append(f'Most archived reviews: {", ".join(i["name"] for i in items if i["reviews"] == most)} ({most:,}).')
    return lines


def demo(*, shopping_model: ModelPort | None = None, operator_proof: str | None = None,
         operator_check: Callable[[], bool] | None = None, live_model: ModelPort | None = None,
         voc_model: ModelPort | None = None):
    model_root = Path(os.environ.get('FRETLINE_VOC_MODEL_ROOT') or APP.parent)
    rating_checkpoint = Path(os.environ.get('FRETLINE_VOC_RATING_CHECKPOINT') or
                             model_root/'.worktrees/rating-lstm-experiment/Amazon4U/'
                             'rating_lstm/results/runs/kaggle-20261211T031742Z-c77f6c6f/rating_lstm.pt')
    archive_details = Path(os.environ.get('FRETLINE_ARCHIVE_DETAILS', APP/'data/archive-specs-v1.sqlite'))
    photos = Path(os.environ.get('FRETLINE_PHOTO_DIR', APP/'data/photos'))
    gallery_index = Path(os.environ.get('FRETLINE_PHOTO_GALLERY', APP/'data/archive-photo-gallery-v1.sqlite'))
    picks = Path(os.environ.get('FRETLINE_HOME_PICKS') or APP/'data/home-picks-v3.json')
    browse_order = Path(os.environ.get('FRETLINE_BROWSE_ORDER') or APP/'data/browse-order-kg-only-v1.sqlite')
    if not browse_order.is_file():
        raise FileNotFoundError(f'Prepare the KG-only browse order first: {browse_order}')
    if live_model is not None and not picks.is_file():
        raise FileNotFoundError(f'Prepare the run-19 and popularity home-picks export first: {picks}')
    graph_path = Path(os.environ.get('FRETLINE_VOC_GRAPH_FACTS', APP/'data/voc-graph-mi-v8/graph-facts.parquet'))
    return create_app(Path(os.environ.get('FRETLINE_CATALOG', APP/'data/fretline-p1-v6.sqlite')),
                      Path(os.environ.get('FRETLINE_STATE', APP/'data/session.sqlite')), APP/'frontend/dist', photos,
                      archive=Path(os.environ.get('FRETLINE_ARCHIVE', APP/'data/catalog-musical-instruments-v2.sqlite')),
                      archive_details=archive_details if archive_details.is_file() else None,
                      photo_index=photos/'archive-photo-queue.sqlite' if os.environ.get('FRETLINE_PHOTOS') == 'direct' else None,
                      gallery_index=gallery_index if gallery_index.is_file() else None,
                      home_picks=picks if picks.is_file() else None, browse_order=browse_order, shopping_model=shopping_model,
                      operator_proof=operator_proof, operator_check=operator_check, live_model=live_model,
                      voc_database=Path(os.environ.get('FRETLINE_VOC_DATABASE', APP/'data/voc.sqlite')),
                      voc_staff_key=os.environ.get('FRETLINE_VOC_STAFF_KEY'), voc_model=voc_model,
                      voc_graph_facts=graph_path,
                      voc_preferences_artifact=Path(os.environ.get('FRETLINE_VOC_PREFERENCES')
                                                    or APP/'data/recommendation-preferences-v1.json'),
                      voc_customer_profiles_artifact=Path(os.environ.get('FRETLINE_VOC_CUSTOMER_PROFILES')
                                                          or APP/'data/customer-profiles-v2.json'),
                      voc_customer_profile_user_map_artifact=Path(os.environ.get('FRETLINE_VOC_CUSTOMER_USER_MAP')
                                                                  or APP/'data/customer-profile-users-v1.json'),
                      voc_model_data_root=model_root,
                      voc_rating_checkpoint=rating_checkpoint)
