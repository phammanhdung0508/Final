import type { CustomerProfile } from './api';

const RATINGS = ['1', '2', '3', '4', '5'] as const;

export function formatRatingDate(timestampMs: number) {
  return new Intl.DateTimeFormat(undefined, {
    year: 'numeric', month: 'short', day: 'numeric', timeZone: 'UTC',
  }).format(new Date(timestampMs));
}

export function CustomerRatingSummary({ profile }: { profile: CustomerProfile }) {
  return <dl className="voc-customer-rating-summary">
    <div><dt>Past ratings</dt><dd>{profile.recorded_rating_events.toLocaleString()}</dd></div>
    <div><dt>Rating distribution</dt><dd className="voc-rating-distribution" role="list">
      {RATINGS.map(rating => <span key={rating} role="listitem"
        aria-label={`${rating}-star ratings: ${profile.rating_counts[rating].toLocaleString()}`}>
        <span aria-hidden="true">{rating}★</span> {profile.rating_counts[rating].toLocaleString()}
      </span>)}
    </dd></div>
    <div><dt>Last rated</dt><dd><time dateTime={new Date(profile.latest_history_timestamp_ms).toISOString()}>
      {formatRatingDate(profile.latest_history_timestamp_ms)}
    </time></dd></div>
  </dl>;
}
