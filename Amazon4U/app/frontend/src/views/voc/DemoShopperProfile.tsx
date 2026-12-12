import { useEffect, useState } from 'react';
import {
  getCustomerProfile, getCustomerRatingHistory, getGeneratedCustomerRecommendations,
  getRecommendationPreferences, getSupportedCustomerProfile,
} from './api';
import type {
  AvailablePreferencePrediction, CustomerProfile, CustomerRatingHistoryPage, PreferencePrediction,
  RecommendationPreferences, UnavailablePreferencePrediction, VocFilters, VocPage,
} from './api';
import { CustomerRatingSummary, formatRatingDate } from './CustomerRatingSummary';

type Props = {
  filters: VocFilters;
  profileRef?: string;
  onNavigate: (page: VocPage, filters?: VocFilters, replace?: boolean, profileRef?: string) => void;
};

function EvidenceLink({ prediction, filters, onNavigate }: {
  prediction: PreferencePrediction;
  filters: VocFilters;
  onNavigate: Props['onNavigate'];
}) {
  if (prediction.voc_coverage === 'no_coverage') {
    return <span className="voc-preference-no-coverage">No VOC coverage in this extract</span>;
  }
  return <button className="voc-table-link" type="button"
    aria-label={`Investigate reviews for ${prediction.product_title}`}
    onClick={() => onNavigate('product', { ...filters, product_id: prediction.product_id })}>
    Investigate reviews
  </button>;
}

function Estimate({ prediction }: { prediction: PreferencePrediction }) {
  if (prediction.status === 'unavailable') {
    return <span className="voc-preference-unavailable">Estimate unavailable</span>;
  }
  return <strong className="voc-preference-rating">{prediction.estimated_rating.toFixed(1)} / 5</strong>;
}

const PREFERENCE_ORDER = ['like', 'dislike', 'unclear', 'unavailable'] as const;
type PreferenceKind = typeof PREFERENCE_ORDER[number];
type ClassifiedPrediction =
  | { kind: 'like'; prediction: AvailablePreferencePrediction }
  | { kind: 'dislike'; prediction: AvailablePreferencePrediction }
  | { kind: 'unclear'; prediction: AvailablePreferencePrediction }
  | { kind: 'unavailable'; prediction: UnavailablePreferencePrediction };

const LIKE_THRESHOLD = 4;
const DISLIKE_THRESHOLD = 2;
const PREFERENCE_LABELS: Record<PreferenceKind, string> = {
  like: 'Expected to like',
  dislike: 'Expected to dislike',
  unclear: 'No clear signal',
  unavailable: 'No estimate',
};

function classifyPrediction(prediction: PreferencePrediction): ClassifiedPrediction {
  if (prediction.status === 'unavailable') return { kind: 'unavailable', prediction };
  if (prediction.estimated_rating >= LIKE_THRESHOLD) return { kind: 'like', prediction };
  if (prediction.estimated_rating <= DISLIKE_THRESHOLD) return { kind: 'dislike', prediction };
  return { kind: 'unclear', prediction };
}

function ExpectedPreferenceRecommendations({ data, filters, onNavigate }: {
  data: RecommendationPreferences;
  filters: VocFilters;
  onNavigate: Props['onNavigate'];
}) {
  const recommendations = data.predictions.map(classifyPrediction);
  const counts = recommendations.reduce<Record<PreferenceKind, number>>((summary, row) => {
    summary[row.kind] += 1;
    return summary;
  }, { like: 0, dislike: 0, unclear: 0, unavailable: 0 });
  const firstDislike = recommendations.find(row => row.kind === 'dislike');

  return <>
    <section className="voc-panel voc-preference-disclosure" aria-label="Estimate and evidence boundaries">
      <p>Recommendations and rating estimates use this user's prior ratings in the historical dataset. Test-set ratings were not used.</p>
      <p>Estimates are not observed review ratings or forecasts. They are not probabilities and do not change recommendation order. Review evidence is separate from these estimates.</p>
    </section>
    <section className="voc-panel" aria-labelledby="voc-preferences-title">
      <div className="voc-panel-heading"><div><p className="voc-eyebrow">Recommendation order</p>
        <h2 id="voc-preferences-title">Expected preference across the top {data.predictions.length}</h2></div>
        <span className="voc-count">KG+GNN rank · Rating LSTM estimates</span></div>
      <ul className="voc-preference-summary-counts" aria-label="Expected preference counts">
        {PREFERENCE_ORDER.map(kind => <li key={kind}>
          <strong>{counts[kind].toLocaleString()}</strong><span>{PREFERENCE_LABELS[kind]}</span>
        </li>)}
      </ul>
      <p className="voc-panel-note">Ratings of {LIKE_THRESHOLD.toFixed(1)} or higher are labelled expected to like. Ratings of {DISLIKE_THRESHOLD.toFixed(1)} or lower are labelled expected to dislike. Other estimates have no clear signal. These labels are rules applied to predicted stars, not probabilities or observed feelings.</p>
      {firstDislike?.kind === 'dislike' && <p className="voc-preference-check">
        <strong>Check rank #{firstDislike.prediction.rank}.</strong> KG+GNN ranked this product #{firstDislike.prediction.rank}. The rating LSTM estimates {firstDislike.prediction.estimated_rating.toFixed(1)} / 5, which falls in the expected-to-dislike band.
      </p>}
      <div className="voc-table-scroll">
        <table className="voc-table voc-preference-table">
          <thead><tr><th scope="col">Rank</th><th scope="col">Product</th>
            <th scope="col">Expected preference</th><th scope="col">Estimated rating</th>
            <th scope="col">Archived reviews from other customers</th></tr></thead>
          <tbody>{recommendations.map(row => <tr key={row.prediction.product_id}>
            <td>{row.prediction.rank}</td>
            <td className="voc-preference-product">{row.prediction.product_title}<small>{row.prediction.product_id}</small></td>
            <td><span className={`voc-preference-band voc-preference-band-${row.kind}`}>
              {PREFERENCE_LABELS[row.kind]}
            </span></td>
            <td><Estimate prediction={row.prediction} /></td>
            <td><EvidenceLink prediction={row.prediction} filters={filters} onNavigate={onNavigate} /></td>
          </tr>)}</tbody>
        </table>
      </div>
      <p className="voc-data-note">“No VOC coverage in this extract” means these archived reviews contain no records for that product; it does not mean there were no complaints.</p>
    </section>
  </>;
}

export function DemoShopperProfile({ filters, profileRef, onNavigate }: Props) {
  const [profile, setProfile] = useState<CustomerProfile>();
  const [data, setData] = useState<RecommendationPreferences>();
  const [loading, setLoading] = useState(true);
  const [estimateLoading, setEstimateLoading] = useState(false);
  const [profileError, setProfileError] = useState('');
  const [estimateError, setEstimateError] = useState(false);
  const [requestNumber, setRequestNumber] = useState(0);
  const [history, setHistory] = useState<CustomerRatingHistoryPage>();
  const [historyPage, setHistoryPage] = useState(1);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState('');

  useEffect(() => {
    let active = true;
    setLoading(true);
    setProfile(undefined);
    setEstimateLoading(false);
    setProfileError('');
    setEstimateError(false);
    setData(undefined);
    setHistory(undefined);
    setHistoryPage(1);
    setHistoryLoading(false);
    setHistoryError('');
    const load = async () => {
      try {
        const current = profileRef ? await getCustomerProfile(profileRef) : await getSupportedCustomerProfile();
        if (!active) return;
        setProfile(current);
        setLoading(false);
        setEstimateLoading(true);
        try {
          const preferences = current.recommendations_available
            ? await getRecommendationPreferences()
            : await getGeneratedCustomerRecommendations(current.profile_ref);
          if (active) setData(preferences);
        } catch {
          if (active) setEstimateError(true);
        } finally {
          if (active) setEstimateLoading(false);
        }
      } catch (error) {
        if (active) {
          setProfileError(error instanceof Error ? error.message : 'Customer details are unavailable.');
          setLoading(false);
        }
      }
    };
    void load();
    return () => { active = false; };
  }, [profileRef, requestNumber]);

  useEffect(() => {
    if (!profile) return;
    let active = true;
    setHistory(undefined);
    setHistoryLoading(true);
    setHistoryError('');
    getCustomerRatingHistory(profile.profile_ref, historyPage).then(value => {
      if (active) setHistory(value);
    }).catch(error => {
      if (active) setHistoryError(error instanceof Error ? error.message : 'Rating history is unavailable.');
    }).finally(() => {
      if (active) setHistoryLoading(false);
    });
    return () => { active = false; };
  }, [profile?.profile_ref, historyPage]);

  return <>
    <div className="voc-page-heading">
      <div><button className="voc-table-link voc-shopper-back" type="button" aria-label="Back to user directory"
        onClick={() => onNavigate('shoppers', filters)}>← User directory</button>
        <p className="voc-eyebrow">Anonymous user</p>
        <h1>{profile ? `User ${profile.profile_ref.toUpperCase()}` : 'User details'}</h1>
        <p className="voc-muted">An anonymized historical user, not a Fretline account.</p></div>
    </div>
    {loading && <p className="voc-loading" role="status">Loading customer details…</p>}
    {profileError && <section className="voc-empty-panel" role="alert">
      <h2>User details are unavailable</h2><p>{profileError}</p>
    </section>}
    {profile && <>
      {profile && estimateLoading && <p className="voc-loading" role="status">Generating personalized recommendations and rating estimates…</p>}
      {profile && estimateError && <section className="voc-empty-panel" role="alert">
        <h2>Personalized recommendations could not be generated</h2>
        <p>The trained models or their approved data artifacts are unavailable. No test-split ratings were used.</p>
        <button className="voc-primary" type="button" onClick={() => setRequestNumber(current => current + 1)}>
          Try again
        </button>
      </section>}
      {profile && data && <ExpectedPreferenceRecommendations data={data} filters={filters} onNavigate={onNavigate} />}
      {profile && <section className="voc-panel" aria-labelledby="voc-rating-history-title">
        <div className="voc-panel-heading"><div><p className="voc-eyebrow">Past ratings</p>
          <h2 id="voc-rating-history-title">Rating history</h2></div>
          <span className="voc-count">{profile.recorded_rating_events.toLocaleString()} ratings</span>
        </div>
        <CustomerRatingSummary profile={profile} />
        <details className="voc-rating-history-details">
          <summary>View rating history</summary>
          <p className="voc-panel-note">This list shows past star ratings, not written reviews. Test-set ratings are excluded; product links open Amazon product pages.</p>
          {historyLoading && <p className="voc-loading" role="status">Loading rating history…</p>}
          {historyError && <p className="voc-alert" role="alert">{historyError}</p>}
          {history && history.items.length > 0 && <div className="voc-table-scroll">
            <table className="voc-table voc-preference-table voc-rating-history-table">
              <thead><tr><th scope="col">Date</th><th scope="col">Product</th><th scope="col">Rating</th></tr></thead>
              <tbody>{history.items.map((item, index) => <tr key={`${item.product_id}-${item.timestamp_ms}-${index}`}>
                <td><time dateTime={new Date(item.timestamp_ms).toISOString()}>{formatRatingDate(item.timestamp_ms)}</time></td>
                <td className="voc-preference-product">
                  <a href={`https://www.amazon.com/dp/${encodeURIComponent(item.product_id)}`}
                    target="_blank" rel="noopener noreferrer">{item.product_title}</a>
                  <small>{item.product_id}</small>
                </td>
                <td>{item.rating} / 5</td>
              </tr>)}</tbody>
            </table>
          </div>}
          {history && history.pages > 1 && <nav className="voc-pagination" aria-label="Rating history pages">
            <button className="voc-quiet-button" type="button" disabled={historyPage <= 1 || historyLoading}
              onClick={() => setHistoryPage(current => Math.max(1, current - 1))}>Previous</button>
            <span>Page {history.page} of {history.pages}</span>
            <button className="voc-quiet-button" type="button" disabled={historyPage >= history.pages || historyLoading}
              onClick={() => setHistoryPage(current => Math.min(history.pages, current + 1))}>Next</button>
          </nav>}
        </details>
      </section>}
    </>}
  </>;
}
