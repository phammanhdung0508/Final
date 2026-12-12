import calendar
import hashlib
import hmac
import secrets
import sqlite3
import time
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path as PathParam, Query, Request, Response
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from ..agent.loop import ModelPort
from .assistant import AssistantRequest, VocAssistant
from .customer_inference import CustomerInferenceUnavailable, CustomerRecommendationScorer
from .customer_profiles import (
    CustomerDirectoryUnavailable,
    load_customer_profile_artifact,
    load_customer_profile_user_map,
)
from .graph import ProductGraphFacts

from .analytics import (
    compare_average,
    compare_share,
    compare_volume,
    effective_window,
    effective_window_for_dates,
    previous_window,
)
from .models import DateWindow, ProductInvestigationScope, VocFilters
from .recommendation_preferences import PreferenceArtifactUnavailable, load_preference_artifact
from .store import (
    feedback_page,
    get_latest_timestamp,
    open_readonly,
    period_summary,
    product_investigation as query_product_investigation,
    product_options,
    product_summaries,
    rating_counts,
    top_products_for_topic,
    topic_counts,
    trend_rows,
)
from .topics import TopicConfig
from .analytics import rank_issues


STAFF_COOKIE = 'fretline_voc_staff'
STAFF_TTL_SECONDS = 8 * 60 * 60
STAFF_KEY_MIN_LENGTH = 32
ASIN_PATTERN = r'^[A-Z0-9]{10}$'


class StaffLogin(BaseModel):
    password: str = Field(min_length=1, max_length=256)


def _staff_signature(message: str, key: str) -> str:
    return hmac.new(key.encode('utf-8'), message.encode('ascii'), hashlib.sha256).hexdigest()


def _staff_cookie(key: str, issued_at: int | None = None) -> str:
    issued = int(time.time()) if issued_at is None else issued_at
    message = f'{issued}.{secrets.token_urlsafe(24)}'
    return f'{message}.{_staff_signature(message, key)}'


def is_staff(request: Request, key: str | None, now: int | None = None) -> bool:
    if key is None or len(key) < STAFF_KEY_MIN_LENGTH:
        return False
    parts = request.cookies.get(STAFF_COOKIE, '').split('.')
    if len(parts) != 3 or not parts[0].isdigit() or not parts[1]:
        return False
    issued = int(parts[0])
    current = int(time.time()) if now is None else now
    if issued > current + 60 or current - issued > STAFF_TTL_SECONDS:
        return False
    message = '.'.join(parts[:2])
    expected = _staff_signature(message, key)
    return hmac.compare_digest(parts[2], expected)


def _filters(
    date_from: date | None = Query(default=None),
    date_to: date | None = Query(default=None),
    source: Literal['amazon_review'] | None = Query(default=None),
    topic: str | None = Query(default=None, min_length=1, max_length=64, pattern=r'^[a-z][a-z0-9_]{1,63}$'),
    product_id: str | None = Query(default=None, pattern=ASIN_PATTERN),
    rating: list[int] = Query(default=[]),
    verified: bool | None = Query(default=None),
    q: str = Query(default='', max_length=200),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    sort: Literal['date', 'helpfulness'] = Query(default='date'),
) -> VocFilters:
    if date_from is not None and date_to is not None and date_from > date_to:
        raise HTTPException(422, 'date_from must not be after date_to')
    if any(type(star) is not int or star not in (1, 2, 3, 4, 5) for star in rating):
        raise HTTPException(422, 'rating values must be between 1 and 5')
    return VocFilters(date_from, date_to, source, topic, product_id, tuple(sorted(set(rating))), verified,
                      q.strip(), page, page_size, sort)


def _period_json(current: DateWindow, previous: DateWindow) -> dict:
    def dates(window: DateWindow) -> dict:
        return {'date_from': window.start.isoformat(), 'date_to': window.end.isoformat()}
    return {'current': dates(current), 'previous': dates(previous)}


def _page(items: list, page: int, page_size: int) -> dict:
    total = len(items)
    start = (page - 1) * page_size
    return {'items': items[start:start + page_size], 'page': page, 'page_size': page_size,
            'pages': (total + page_size - 1) // page_size, 'total': total}


def _period_for(db: sqlite3.Connection, filters: VocFilters) -> tuple[DateWindow, DateWindow]:
    current = effective_window(filters, get_latest_timestamp(db))
    return current, previous_window(current)


def create_router(database: Path, staff_key: str | None, topic_config: TopicConfig,
                  recommendation_preferences_path: Path | None = None,
                  customer_profiles_path: Path | None = None,
                  customer_profile_user_map_path: Path | None = None,
                  customer_recommendation_scorer: CustomerRecommendationScorer | None = None, *,
                  assistant_model: ModelPort | None = None,
                  graph_facts: ProductGraphFacts | None = None) -> APIRouter:
    router = APIRouter(prefix='/api/voc', tags=['voc'])
    preferences_path = (recommendation_preferences_path or
                        Path(__file__).resolve().parents[2] / 'data' / 'recommendation-preferences-v1.json')
    profiles_path = (customer_profiles_path or
                     Path(__file__).resolve().parents[2] / 'data' / 'customer-profiles-v2.json')
    profile_user_map_path = (customer_profile_user_map_path or
                             Path(__file__).resolve().parents[2] / 'data' / 'customer-profile-users-v1.json')
    assistant = (VocAssistant(database, topic_config, assistant_model, graph_facts)
                 if assistant_model is not None else None)

    def require_staff(request: Request) -> None:
        if not is_staff(request, staff_key):
            raise HTTPException(403, 'Staff access required')

    def require_staff_no_store(request: Request) -> None:
        if not is_staff(request, staff_key):
            raise HTTPException(403, 'Staff access required', headers={'Cache-Control': 'no-store'})

    def open_database():
        try:
            return open_readonly(database)
        except FileNotFoundError:
            raise HTTPException(503, 'VOC data is not available. Run the VOC ingestion command first.') from None

    @router.get('/session')
    def session(request: Request, response: Response):
        response.headers['Cache-Control'] = 'no-store'
        return {'is_staff': is_staff(request, staff_key)}

    @router.post('/login')
    def login(payload: StaffLogin, request: Request, response: Response):
        if staff_key is None or len(staff_key) < STAFF_KEY_MIN_LENGTH:
            raise HTTPException(503, 'VOC staff access is not configured')
        if not hmac.compare_digest(payload.password.encode('utf-8'), staff_key.encode('utf-8')):
            raise HTTPException(403, 'Invalid staff key')
        response.set_cookie(STAFF_COOKIE, _staff_cookie(staff_key), max_age=STAFF_TTL_SECONDS,
                            httponly=True, samesite='strict', secure=request.url.scheme == 'https',
                            path='/api/voc')
        response.headers['Cache-Control'] = 'no-store'
        return {'is_staff': True}

    @router.post('/logout')
    def logout(request: Request, response: Response):
        if assistant is not None:
            assistant.clear_session(request.cookies.get(STAFF_COOKIE))
        response.delete_cookie(STAFF_COOKIE, path='/api/voc', httponly=True, samesite='strict')
        response.headers['Cache-Control'] = 'no-store'
        return {'is_staff': False}

    @router.get('/options', dependencies=[Depends(require_staff)])
    def options(response: Response):
        response.headers['Cache-Control'] = 'no-store'
        topics = {}
        for rule in topic_config.rules:
            topics[rule.topic_id] = rule.topic_label
        with closing(open_database()) as db:
            return {'sources': ['amazon_review'],
                    'topics': [{'id': topic_id, 'label': label} for topic_id, label in sorted(topics.items())],
                    'products': product_options(db), 'assistant_available': assistant is not None}

    @router.get('/overview', dependencies=[Depends(require_staff)])
    def overview(filters: Annotated[VocFilters, Depends(_filters)], response: Response):
        response.headers['Cache-Control'] = 'no-store'
        with closing(open_database()) as db:
            current, previous = _period_for(db, filters)
            now = period_summary(db, filters, current)
            before = period_summary(db, filters, previous)
            ratings = rating_counts(db, filters, current)
        return {
            'period': _period_json(current, previous),
            'rating_distribution': ratings,
            'metrics': {
                'volume': compare_volume(now['volume'], before['volume']),
                'average_rating': compare_average(now['average_rating'], before['average_rating'], now['volume'],
                                                  before['volume']),
                'low_rating_share': compare_share(now['low_share'], before['low_share'], now['volume'],
                                                  now['low_rated'], before['low_rated'], before['volume']),
            },
        }

    @router.get('/topic-summary', dependencies=[Depends(require_staff)])
    def topic_summary(filters: Annotated[VocFilters, Depends(_filters)], response: Response):
        response.headers['Cache-Control'] = 'no-store'
        with closing(open_database()) as db:
            current, previous = _period_for(db, filters)
            current_topics = {item.topic_id: item for item in topic_counts(db, filters, current)}
            previous_topics = {item.topic_id: item for item in topic_counts(db, filters, previous)}
            current_total = period_summary(db, filters, current)['volume']
            previous_total = period_summary(db, filters, previous)['volume']
        topic_ids = current_topics.keys() | previous_topics.keys()
        items = [{
            'topic_id': topic_id,
            'label': (current_topics.get(topic_id) or previous_topics[topic_id]).label,
            'current_count': current_topics[topic_id].volume if topic_id in current_topics else 0,
            'previous_count': previous_topics[topic_id].volume if topic_id in previous_topics else 0,
        } for topic_id in topic_ids]
        items.sort(key=lambda item: (-item['current_count'], item['topic_id']))
        return {'period': _period_json(current, previous),
                'current_sample_size': current_total, 'previous_sample_size': previous_total,
                'items': items}

    @router.get('/trend', dependencies=[Depends(require_staff)])
    def trend(filters: Annotated[VocFilters, Depends(_filters)], response: Response,
              interval: Literal['week', 'month'] = Query(default='week'),
              split_by: Literal['topic'] | None = Query(default=None)):
        response.headers['Cache-Control'] = 'no-store'
        with closing(open_database()) as db:
            current, previous = _period_for(db, filters)
            rows = trend_rows(db, filters, current, interval, split_by == 'topic')
            sample_size = period_summary(db, filters, current)['volume']
        items = []
        for row in rows:
            bucket = date.fromisoformat(row['date_from'])
            if interval == 'week':
                bucket_end = bucket + timedelta(days=6)
            else:
                bucket_end = date(bucket.year, bucket.month, calendar.monthrange(bucket.year, bucket.month)[1])
            items.append({**row, 'date_from': max(bucket, current.start).isoformat(),
                          'date_to': min(bucket_end, current.end).isoformat()})
        return {'interval': interval, 'split_by': split_by, 'period': _period_json(current, previous),
                'sample_size': sample_size, 'items': items}

    @router.get('/issues', dependencies=[Depends(require_staff)])
    def issues(filters: Annotated[VocFilters, Depends(_filters)], response: Response):
        response.headers['Cache-Control'] = 'no-store'
        with closing(open_database()) as db:
            current, previous = _period_for(db, filters)
            ranked = rank_issues(topic_counts(db, filters, current), topic_counts(db, filters, previous),
                                 topic_config.minimum_count)
            items = [{
                'topic_id': item.topic_id,
                'label': item.label,
                'current': {'volume': item.current.volume, 'low_rated': item.current.low_rated,
                            'low_share': round(item.current.low_share * 100, 2),
                            'sample_size': item.current.volume},
                'previous': {'volume': item.previous.volume, 'low_rated': item.previous.low_rated,
                             'low_share': round(item.previous.low_share * 100, 2),
                             'sample_size': item.previous.volume},
                'delta_percentage_points': item.delta_percentage_points,
                'top_products': top_products_for_topic(db, filters, current, item.topic_id),
            } for item in ranked]
        return {**_page(items, filters.page, filters.page_size), 'period': _period_json(current, previous),
                'minimum_count': topic_config.minimum_count}

    @router.get('/products', dependencies=[Depends(require_staff)])
    def products(filters: Annotated[VocFilters, Depends(_filters)], response: Response):
        response.headers['Cache-Control'] = 'no-store'
        with closing(open_database()) as db:
            current, previous = _period_for(db, filters)
            rows = product_summaries(db, filters, current, previous)
        items = []
        for row in rows:
            volume = compare_volume(row['volume'], row['previous_volume'])
            items.append({**row, 'delta_volume': volume['delta'], 'change_percent': volume['change_percent']})
        return {**_page(items, filters.page, filters.page_size), 'period': _period_json(current, previous)}

    @router.get('/products/{product_id}/investigation', dependencies=[Depends(require_staff)])
    def product_investigation_endpoint(
        product_id: Annotated[str, PathParam(pattern=ASIN_PATTERN)],
        response: Response,
        date_from: date | None = Query(default=None),
        date_to: date | None = Query(default=None),
        source: Literal['amazon_review'] | None = Query(default=None),
    ):
        response.headers['Cache-Control'] = 'no-store'
        if date_from is not None and date_to is not None and date_from > date_to:
            raise HTTPException(422, 'date_from must not be after date_to')
        with closing(open_database()) as db:
            window = effective_window_for_dates(date_from, date_to, get_latest_timestamp(db))
            summary = query_product_investigation(
                db, ProductInvestigationScope(product_id, window, source))
        if summary is None:
            raise HTTPException(404, 'Product not found')
        topic_labels = {rule.topic_id: rule.topic_label for rule in topic_config.rules}
        return {
            'product_id': summary.product_id,
            'product_title': summary.product_title,
            'period': {'date_from': summary.period.start.isoformat(),
                       'date_to': summary.period.end.isoformat()},
            'volume': summary.volume,
            'rating_counts': [{'rating': item.rating, 'count': item.count}
                              for item in summary.rating_counts],
            'topic_counts': [{'topic_id': item.topic_id,
                              'label': topic_labels.get(item.topic_id, item.topic_id),
                              'volume': item.volume}
                             for item in summary.topic_counts],
        }

    @router.get('/recommendation-preferences', dependencies=[Depends(require_staff_no_store)])
    def recommendation_preferences(response: Response):
        response.headers['Cache-Control'] = 'no-store'
        try:
            artifact = load_preference_artifact(preferences_path)
        except PreferenceArtifactUnavailable:
            raise HTTPException(503, 'Recommendation preference estimates are unavailable',
                                headers={'Cache-Control': 'no-store'}) from None
        try:
            with closing(open_database()) as db:
                covered_products = {item['product_id'] for item in product_options(db)}
        except HTTPException as error:
            raise HTTPException(error.status_code, error.detail,
                                headers={'Cache-Control': 'no-store'}) from None
        payload = artifact.model_dump(mode='json')
        payload['predictions'] = [{
            **prediction,
            'voc_coverage': 'covered' if prediction['product_id'] in covered_products else 'no_coverage',
        } for prediction in payload['predictions']]
        return payload

    @router.get('/customers', dependencies=[Depends(require_staff_no_store)])
    def customer_profiles(response: Response,
                          page: int = Query(default=1, ge=1),
                          page_size: int = Query(default=50, ge=1, le=100),
                          search: str = Query(default='', max_length=16, pattern=r'^[A-Fa-f0-9]*$')):
        response.headers['Cache-Control'] = 'no-store'
        try:
            artifact = load_customer_profile_artifact(profiles_path)
        except CustomerDirectoryUnavailable:
            raise HTTPException(503, 'Customer profiles are unavailable',
                                headers={'Cache-Control': 'no-store'}) from None
        normalized_search = search.lower()
        filtered = [profile for profile in artifact.profiles
                    if not normalized_search or profile.profile_ref.startswith(normalized_search)]
        total = len(filtered)
        start = (page - 1) * page_size
        return {
            'items': [profile.model_dump(mode='json') for profile in filtered[start:start + page_size]],
            'page': page,
            'page_size': page_size,
            'pages': (total + page_size - 1) // page_size,
            'total': total,
            'population_total': artifact.provenance.test_profile_count,
        }

    @router.get('/customers/recommendation-supported', dependencies=[Depends(require_staff_no_store)])
    def supported_customer_profile(response: Response):
        response.headers['Cache-Control'] = 'no-store'
        try:
            artifact = load_customer_profile_artifact(profiles_path)
        except CustomerDirectoryUnavailable:
            raise HTTPException(503, 'Customer profiles are unavailable',
                                headers={'Cache-Control': 'no-store'}) from None
        supported = [profile for profile in artifact.profiles if profile.recommendations_available]
        if len(supported) != 1:
            raise HTTPException(503, 'Saved recommendation estimates are unavailable for a customer profile',
                                headers={'Cache-Control': 'no-store'})
        return supported[0].model_dump(mode='json')

    @router.get('/customers/{profile_ref}/rating-history', dependencies=[Depends(require_staff_no_store)])
    def customer_rating_history(
        profile_ref: Annotated[str, PathParam(pattern=r'^[a-f0-9]{16}$')], response: Response,
        page: int = Query(default=1, ge=1), page_size: int = Query(default=50, ge=1, le=100),
    ):
        response.headers['Cache-Control'] = 'no-store'
        if customer_recommendation_scorer is None:
            raise HTTPException(503, 'User rating history is unavailable',
                                headers={'Cache-Control': 'no-store'})
        try:
            profiles = load_customer_profile_artifact(profiles_path)
            profile = next((item for item in profiles.profiles if item.profile_ref == profile_ref), None)
            if profile is None:
                raise HTTPException(404, 'User not found', headers={'Cache-Control': 'no-store'})
            user_map = load_customer_profile_user_map(
                profile_user_map_path, profiles.provenance.training_source_sha256,
                profiles.provenance.test_population_sha256)
            if set(user_map.profile_to_user_id) != {item.profile_ref for item in profiles.profiles}:
                raise CustomerDirectoryUnavailable('User history data are unavailable')
            user_id = user_map.profile_to_user_id.get(profile_ref)
            if user_id is None:
                raise CustomerDirectoryUnavailable('User history data are unavailable')
            history = customer_recommendation_scorer.rating_history(profile_ref, user_id)
            counts = {str(rating): sum(item['rating'] == rating for item in history) for rating in range(1, 6)}
            if (not history or len(history) != profile.recorded_rating_events
                    or max(item['timestamp_ms'] for item in history) != profile.latest_history_timestamp_ms
                    or counts != profile.rating_counts):
                raise CustomerDirectoryUnavailable('User history data are unavailable')
        except (CustomerDirectoryUnavailable, CustomerInferenceUnavailable):
            raise HTTPException(503, 'User rating history is unavailable',
                                headers={'Cache-Control': 'no-store'}) from None
        except HTTPException as error:
            raise HTTPException(error.status_code, error.detail,
                                headers={'Cache-Control': 'no-store'}) from None
        total = len(history)
        start = (page - 1) * page_size
        items = history[start:start + page_size]
        return {'items': items, 'page': page, 'page_size': page_size,
                'pages': (total + page_size - 1) // page_size, 'total': total}

    @router.get('/customers/{profile_ref}/recommendation-preferences',
                dependencies=[Depends(require_staff_no_store)])
    def generated_customer_recommendations(
        profile_ref: Annotated[str, PathParam(pattern=r'^[a-f0-9]{16}$')], response: Response,
    ):
        response.headers['Cache-Control'] = 'no-store'
        if customer_recommendation_scorer is None:
            raise HTTPException(503, 'Personalized estimates are unavailable',
                                headers={'Cache-Control': 'no-store'})
        try:
            profiles = load_customer_profile_artifact(profiles_path)
            profile = next((item for item in profiles.profiles if item.profile_ref == profile_ref), None)
            if profile is None:
                raise HTTPException(404, 'Customer profile not found', headers={'Cache-Control': 'no-store'})
            if profile.recommendations_available:
                raise HTTPException(409, 'Saved estimates already exist for this user',
                                    headers={'Cache-Control': 'no-store'})
            user_map = load_customer_profile_user_map(
                profile_user_map_path, profiles.provenance.training_source_sha256,
                profiles.provenance.test_population_sha256)
            if set(user_map.profile_to_user_id) != {item.profile_ref for item in profiles.profiles}:
                raise CustomerDirectoryUnavailable('Customer profile model data are unavailable')
            user_id = user_map.profile_to_user_id.get(profile_ref)
            if user_id is None:
                raise CustomerDirectoryUnavailable('Customer profile model data are unavailable')
            generated = customer_recommendation_scorer.generate(profile_ref, user_id)
            with closing(open_database()) as db:
                covered_products = {item['product_id'] for item in product_options(db)}
        except (CustomerDirectoryUnavailable, CustomerInferenceUnavailable):
            raise HTTPException(503, 'Personalized estimates could not be generated for this user',
                                headers={'Cache-Control': 'no-store'}) from None
        except HTTPException as error:
            raise HTTPException(error.status_code, error.detail,
                                headers={'Cache-Control': 'no-store'}) from None
        payload = generated.model_dump(mode='json')
        payload['predictions'] = [{
            **prediction,
            'voc_coverage': 'covered' if prediction['product_id'] in covered_products else 'no_coverage',
        } for prediction in payload['predictions']]
        return payload

    @router.get('/customers/{profile_ref}', dependencies=[Depends(require_staff_no_store)])
    def customer_profile(profile_ref: Annotated[str, PathParam(pattern=r'^[a-f0-9]{16}$')], response: Response):
        response.headers['Cache-Control'] = 'no-store'
        try:
            artifact = load_customer_profile_artifact(profiles_path)
        except CustomerDirectoryUnavailable:
            raise HTTPException(503, 'Customer profiles are unavailable',
                                headers={'Cache-Control': 'no-store'}) from None
        profile = next((item for item in artifact.profiles if item.profile_ref == profile_ref), None)
        if profile is None:
            raise HTTPException(404, 'Customer profile not found', headers={'Cache-Control': 'no-store'})
        return profile.model_dump(mode='json')

    @router.get('/recommendation-preferences', dependencies=[Depends(require_staff_no_store)])
    def recommendation_preferences(response: Response):
        response.headers['Cache-Control'] = 'no-store'
        try:
            artifact = load_preference_artifact(preferences_path)
        except PreferenceArtifactUnavailable:
            raise HTTPException(503, 'Recommendation preference estimates are unavailable',
                                headers={'Cache-Control': 'no-store'}) from None
        try:
            with closing(open_database()) as db:
                covered_products = {item['product_id'] for item in product_options(db)}
        except HTTPException as error:
            raise HTTPException(error.status_code, error.detail,
                                headers={'Cache-Control': 'no-store'}) from None
        payload = artifact.model_dump(mode='json')
        payload['predictions'] = [{
            **prediction,
            'voc_coverage': 'covered' if prediction['product_id'] in covered_products else 'no_coverage',
        } for prediction in payload['predictions']]
        return payload

    @router.get('/feedback', dependencies=[Depends(require_staff)])
    def feedback(filters: Annotated[VocFilters, Depends(_filters)], response: Response):
        response.headers['Cache-Control'] = 'no-store'
        with closing(open_database()) as db:
            current, previous = _period_for(db, filters)
            result = feedback_page(db, filters, current)
        for item in result['items']:
            item['created_at'] = datetime.fromtimestamp(item['created_at_ms'] / 1000, tz=timezone.utc).isoformat()
        result['period'] = _period_json(current, previous)
        return result

    @router.post('/assistant')
    async def ask_voc(request: Request, response: Response):
        require_staff(request)
        if assistant is None:
            raise HTTPException(503, 'Ask VOC is not configured for this app run.')
        content_type = request.headers.get('content-type', '').partition(';')[0].strip().lower()
        if content_type != 'application/json':
            raise HTTPException(415, 'Ask VOC expects a JSON request.')
        origin = request.headers.get('origin')
        expected_origin = f'{request.url.scheme}://{request.headers.get("host", "")}'
        if ((origin is not None and origin != expected_origin)
                or request.headers.get('sec-fetch-site') not in (None, 'same-origin')):
            raise HTTPException(403, 'Ask VOC requests must come from this dashboard.')
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > 32 * 1024:
                raise HTTPException(413, 'Ask VOC request is too large.')
        try:
            payload = AssistantRequest.model_validate_json(bytes(body))
        except ValidationError:
            raise HTTPException(422, 'The question or dashboard context is invalid.') from None
        response.headers['Cache-Control'] = 'no-store'
        return await run_in_threadpool(assistant.answer, payload, request.cookies.get(STAFF_COOKIE))

    return router
