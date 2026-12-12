from datetime import date, datetime, time, timedelta, timezone
from collections.abc import Iterable

from .models import DateWindow, IssueDelta, TopicCounts, VocFilters


DEFAULT_WINDOW_DAYS = 90
LOW_RATING_MAX = 2


def previous_window(current: DateWindow) -> DateWindow:
    days = (current.end - current.start).days + 1
    end = current.start - timedelta(days=1)
    return DateWindow(end - timedelta(days=days - 1), end)


def effective_window(filters: VocFilters, latest_timestamp_ms: int | None, today: date | None = None) -> DateWindow:
    return effective_window_for_dates(filters.date_from, filters.date_to, latest_timestamp_ms, today)


def effective_window_for_dates(date_from: date | None, date_to: date | None,
                               latest_timestamp_ms: int | None, today: date | None = None) -> DateWindow:
    latest = (datetime.fromtimestamp(latest_timestamp_ms / 1000, tz=timezone.utc).date()
              if latest_timestamp_ms is not None else (today or datetime.now(timezone.utc).date()))
    if date_from is not None and date_to is not None:
        return DateWindow(date_from, date_to)
    if date_from is not None:
        return DateWindow(date_from, max(date_from, latest))
    if date_to is not None:
        return DateWindow(date_to - timedelta(days=DEFAULT_WINDOW_DAYS - 1), date_to)
    return DateWindow(latest - timedelta(days=DEFAULT_WINDOW_DAYS - 1), latest)


def window_bounds(window: DateWindow) -> tuple[int, int]:
    start = datetime.combine(window.start, time.min, tzinfo=timezone.utc)
    end = datetime.combine(window.end + timedelta(days=1), time.min, tzinfo=timezone.utc)
    return int(start.timestamp() * 1000), int(end.timestamp() * 1000)


def rank_issues(current: Iterable[TopicCounts], previous: Iterable[TopicCounts],
                minimum_count: int) -> list[IssueDelta]:
    current_by_id = {row.topic_id: row for row in current}
    previous_by_id = {row.topic_id: row for row in previous}
    issues = []
    for topic_id in current_by_id.keys() | previous_by_id.keys():
        now = current_by_id.get(topic_id)
        before = previous_by_id.get(topic_id)
        if now is None or before is None or min(now.volume, before.volume) < minimum_count:
            continue
        delta = (now.low_share - before.low_share) * 100
        if delta <= 0:
            continue
        issues.append(IssueDelta(topic_id, now.label, now, before, round(delta, 2)))
    return sorted(issues, key=lambda item: (-item.delta_percentage_points, -item.current.volume, item.topic_id))


def compare_volume(current: int, previous: int) -> dict:
    delta = current - previous
    return {
        'value': current,
        'previous': previous,
        'delta': delta,
        'change_percent': None if previous == 0 else round(delta / previous * 100, 2),
        'sample_size': current,
    }


def compare_average(current: float | None, previous: float | None, sample_size: int,
                    previous_sample_size: int) -> dict:
    delta = None if current is None or previous is None else round(current - previous, 2)
    return {
        'value': None if current is None else round(current, 2),
        'previous': None if previous is None else round(previous, 2),
        'delta': delta,
        'sample_size': sample_size,
        'previous_sample_size': previous_sample_size,
    }


def compare_share(current: float, previous: float, sample_size: int,
                  current_low: int, previous_low: int, previous_sample_size: int) -> dict:
    return {
        'value': None if sample_size == 0 else round(current * 100, 2),
        'previous': None if previous_sample_size == 0 else round(previous * 100, 2),
        'delta_percentage_points': (None if sample_size == 0 or previous_sample_size == 0
                                    else round((current - previous) * 100, 2)),
        'low_rated': current_low,
        'previous_low_rated': previous_low,
        'sample_size': sample_size,
        'previous_sample_size': previous_sample_size,
    }
