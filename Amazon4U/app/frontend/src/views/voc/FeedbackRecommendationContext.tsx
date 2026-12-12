import { useEffect, useState } from 'react';
import { getFeedback } from './api';
import type {
  PreferencePrediction, VocFilters, VocPage,
} from './api';
import { ProfileRecommendations } from './ProfileRecommendations';

type Props = {
  filters: VocFilters;
  onNavigate: (page: VocPage, filters?: VocFilters, replace?: boolean) => void;
};

type ArchiveEvidence =
  | { kind: 'no-coverage' }
  | { kind: 'outside-product-filter' }
  | { kind: 'matching-reviews'; count: number };

type RecommendationEvidenceRow = {
  prediction: PreferencePrediction;
  archive: ArchiveEvidence;
};

type ReviewEvidenceState =
  | { status: 'waiting' }
  | { status: 'loading'; filterKey: string }
  | { status: 'ready'; filterKey: string; rows: RecommendationEvidenceRow[] }
  | { status: 'error'; filterKey: string; message: string };

type ReviewEvidenceProps = {
  predictions: readonly PreferencePrediction[];
  filters: VocFilters;
  onNavigate: Props['onNavigate'];
};

function number(value: number) {
  return new Intl.NumberFormat('en-US').format(value);
}

function errorMessage(error: unknown, fallback: string) {
  return error instanceof Error ? error.message : fallback;
}

function Estimate({ prediction }: { prediction: PreferencePrediction }) {
  if (prediction.status === 'unavailable') return <span>Estimate unavailable</span>;
  return <span>{prediction.estimated_rating.toFixed(1)} / 5 stars</span>;
}

function RecommendationReviewEvidence({ predictions, filters, onNavigate }: ReviewEvidenceProps) {
  const [reviewEvidence, setReviewEvidence] = useState<ReviewEvidenceState>({ status: 'waiting' });
  const [evidenceAttempt, setEvidenceAttempt] = useState(0);
  const filtersKey = JSON.stringify(filters);

  useEffect(() => {
    if (!filters.date_from || !filters.date_to) {
      setReviewEvidence({ status: 'waiting' });
      return;
    }
    let active = true;
    const filterKey = filtersKey;
    setReviewEvidence({ status: 'loading', filterKey });
    const requests = predictions.map(async prediction => {
      if (prediction.voc_coverage === 'no_coverage') {
        return { prediction, archive: { kind: 'no-coverage' } as const };
      }
      if (filters.product_id && filters.product_id !== prediction.product_id) {
        return { prediction, archive: { kind: 'outside-product-filter' } as const };
      }
      const result = await getFeedback({ ...filters, product_id: prediction.product_id }, 1, 1);
      return { prediction, archive: { kind: 'matching-reviews', count: result.total } as const };
    });
    Promise.all(requests).then(rows => {
      if (active) setReviewEvidence({ status: 'ready', filterKey, rows });
    }).catch(error => {
      if (active) setReviewEvidence({ status: 'error', filterKey,
        message: errorMessage(error, 'Review counts are unavailable.') });
    });
    return () => { active = false; };
  }, [predictions, filtersKey, evidenceAttempt]);

  const currentEvidence = reviewEvidence.status !== 'waiting' && reviewEvidence.filterKey === filtersKey
    ? reviewEvidence : undefined;

  return <>
    <p className="voc-data-note">The recommendation order and star estimates do not use VOC filters. Review counts use the current filters. Each row supplies its own product filter.</p>
    {currentEvidence?.status === 'loading' && <p className="voc-loading" role="status">Counting matching archived reviews…</p>}
    {currentEvidence?.status === 'error' && <p className="voc-alert" role="alert">
      {/[.!?]$/.test(currentEvidence.message) ? currentEvidence.message : `${currentEvidence.message}.`} Recommendations remain available.
      <button className="voc-table-link" type="button" onClick={() => setEvidenceAttempt(value => value + 1)}>
        Retry review counts
      </button>
    </p>}
    <ol className="voc-recommendation-flow" aria-label="KG+GNN recommendations and matching review evidence">
      {(currentEvidence?.status === 'ready' ? currentEvidence.rows : predictions.map(prediction => ({
        prediction, archive: { kind: 'no-coverage' } as const,
      }))).map(({ prediction, archive }) => {
        const evidenceIsCurrent = currentEvidence?.status === 'ready';
        const visibleArchive = evidenceIsCurrent ? archive : undefined;
        return <li className="voc-recommendation-flow-row" key={prediction.product_id}>
          <div className="voc-recommendation-node voc-recommendation-rank">
            <span className="voc-recommendation-node-label">KG+GNN rank</span>
            <strong>#{prediction.rank} of {predictions.length}</strong>
          </div>
          <span className="voc-recommendation-arrow" aria-hidden="true">→</span>
          <div className="voc-recommendation-node voc-recommendation-product">
            <span className="voc-recommendation-node-label">Recommended product</span>
            <strong>{prediction.product_title}</strong><small>{prediction.product_id}</small>
            <span className="voc-recommendation-node-label">Rating LSTM estimate</span>
            <Estimate prediction={prediction} />
          </div>
          <span className="voc-recommendation-arrow" aria-hidden="true">→</span>
          <div className="voc-recommendation-node voc-recommendation-reviews">
            <span className="voc-recommendation-node-label">Archived reviews from other customers</span>
            {!evidenceIsCurrent && currentEvidence?.status === 'error'
              ? <strong>Review count unavailable</strong>
              : !evidenceIsCurrent && currentEvidence?.status === 'loading'
                ? <strong>Counting matches…</strong>
                : !evidenceIsCurrent
                  ? <strong>Loading current filter range…</strong>
                  : visibleArchive?.kind === 'no-coverage'
                    ? <strong>No archive coverage</strong>
                    : visibleArchive?.kind === 'outside-product-filter'
                      ? <strong>Outside the active product filter</strong>
                      : <>
                        <strong>{number(visibleArchive?.count || 0)} matching reviews</strong>
                        {(visibleArchive?.count || 0) > 0 && <button className="voc-table-link" type="button"
                          onClick={() => onNavigate('explorer', { ...filters, product_id: prediction.product_id })}>
                          Show reviews
                        </button>}
                      </>}
          </div>
        </li>;
      })}
    </ol>
  </>;
}

export function FeedbackRecommendationContext({ filters, onNavigate }: Props) {
  return <section className="voc-panel voc-recommendation-context" aria-labelledby="voc-recommendation-context-title">
    <div className="voc-panel-heading">
      <div><p className="voc-eyebrow">Model recommendations</p>
        <h2 id="voc-recommendation-context-title">Connect recommendations to review evidence</h2></div>
    </div>
    <p className="voc-panel-note">Choose an anonymous profile. Each row keeps KG+GNN rank, shows the Rating LSTM star estimate, and counts matching reviews from other customers. Review evidence does not explain either model output.</p>
    <ProfileRecommendations>
      {({ predictions }) => <RecommendationReviewEvidence predictions={predictions} filters={filters} onNavigate={onNavigate} />}
    </ProfileRecommendations>
  </section>;
}
