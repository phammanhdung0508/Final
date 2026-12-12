import { useEffect, useState } from 'react';
import { getRecommendationPreferences } from './api';
import type { PreferencePrediction, RecommendationPreferences, VocFilters, VocPage } from './api';

type Props = {
  filters: VocFilters;
  onNavigate: (page: VocPage, filters?: VocFilters, replace?: boolean) => void;
};

function timestamp(value: number | string) {
  return new Date(value).toISOString();
}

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

function Provenance({ data }: { data: RecommendationPreferences }) {
  const historyLatest = timestamp(data.history_provenance.latest_history_timestamp_ms);
  return <section className="voc-panel" aria-labelledby="voc-preference-provenance-title">
    <div className="voc-panel-heading"><div><p className="voc-eyebrow">Reproducibility</p>
      <h2 id="voc-preference-provenance-title">Model and history provenance</h2></div></div>
    <dl className="voc-preference-provenance">
      <div><dt>Estimate generated (UTC)</dt><dd><time dateTime={data.generated_at_utc}>{data.generated_at_utc}</time></dd></div>
      <div><dt>Prediction timestamp (UTC)</dt><dd><time dateTime={timestamp(data.prediction_timestamp_ms)}>
        {timestamp(data.prediction_timestamp_ms)}</time></dd></div>
      <div><dt>Run-19 recommendation source</dt><dd>{data.recommendation_provenance.source_name} · {data.recommendation_provenance.run_id}</dd></div>
      <div><dt>KG+GNN model SHA-256</dt><dd><code>{data.recommendation_provenance.model_sha256}</code></dd></div>
      <div><dt>Saved home-picks SHA-256</dt><dd><code>{data.recommendation_provenance.source_sha256}</code></dd></div>
      <div><dt>Run-19 report SHA-256</dt><dd><code>{data.recommendation_provenance.run19_report_sha256}</code></dd></div>
      <div><dt>Rating-model training run</dt><dd>{data.rating_model_provenance.training_run_id} · {
        data.rating_model_provenance.model_id} · {data.rating_model_provenance.loss} · seed {
        data.rating_model_provenance.seed}, epoch {data.rating_model_provenance.epoch}</dd></div>
      <div><dt>Checkpoint selection metric</dt><dd>{data.rating_model_provenance.selection_metric} · {
        data.rating_model_provenance.selection_value.toFixed(6)}</dd></div>
      <div><dt>Rating checkpoint SHA-256</dt><dd><code>{data.rating_model_provenance.checkpoint_sha256}</code></dd></div>
      <div><dt>Training-history source</dt><dd>{data.history_provenance.source_name} · {data.history_provenance.event_count} events</dd></div>
      <div><dt>Latest history event (UTC)</dt><dd><time dateTime={historyLatest}>{historyLatest}</time></dd></div>
      <div><dt>History supplied to model</dt><dd>{data.history_provenance.events_used} latest events</dd></div>
      <div><dt>Training CSV SHA-256</dt><dd><code>{data.history_provenance.source_sha256}</code></dd></div>
      <div><dt>Exact shopper-history SHA-256</dt><dd><code>{data.history_provenance.history_sha256}</code></dd></div>
      <div><dt>Model-context SHA-256</dt><dd><code>{data.history_provenance.model_context_sha256}</code></dd></div>
    </dl>
  </section>;
}

export function RecommendationPreferences({ filters, onNavigate }: Props) {
  const [data, setData] = useState<RecommendationPreferences>();
  const [loading, setLoading] = useState(true);
  const [unavailable, setUnavailable] = useState(false);

  useEffect(() => {
    let active = true;
    getRecommendationPreferences().then(value => {
      if (active) setData(value);
    }).catch(() => {
      if (active) setUnavailable(true);
    }).finally(() => {
      if (active) setLoading(false);
    });
    return () => { active = false; };
  }, []);

  return <>
    <div className="voc-page-heading">
      <div><p className="voc-eyebrow">Voice of the customer</p><h1>Recommendation preferences</h1>
        <p className="voc-muted">Rating estimates for the saved demo-shopper picks, shown in their original run-19 order.</p></div>
    </div>
    {loading && <p className="voc-loading" role="status">Loading rating estimates…</p>}
    {unavailable && <section className="voc-empty-panel" role="alert">
      <h2>Preference estimates are unavailable</h2>
      <p>The local estimate artifact is missing or invalid. Existing shopper recommendations are unchanged.</p>
    </section>}
    {data && <>
      <section className="voc-panel voc-preference-disclosure" aria-label="Estimate and evidence boundaries">
        <p>{data.disclaimer}</p>
        <p>These estimates do not change the saved order. They are not observed review ratings, probabilities, or forecasts.
          VOC topics and comments are separate observed evidence and do not explain an individual model estimate.
          Active VOC filters apply only to the linked review evidence, never to the estimate.</p>
      </section>
      <section className="voc-panel" aria-labelledby="voc-preferences-title">
        <div className="voc-panel-heading"><div><p className="voc-eyebrow">Saved order · Run 19</p>
          <h2 id="voc-preferences-title">Estimated shopper ratings</h2></div>
          <span className="voc-count">{data.supported_product_count} estimates · {data.unsupported_product_count} unavailable</span></div>
        <div className="voc-table-scroll">
          <table className="voc-table voc-preference-table">
            <thead><tr><th scope="col">Run-19 rank</th><th scope="col">Product</th>
              <th scope="col">Estimated rating</th><th scope="col">Observed VOC evidence</th></tr></thead>
            <tbody>{data.predictions.map(prediction => <tr key={prediction.product_id}>
              <td>{prediction.rank}</td>
              <td className="voc-preference-product">{prediction.product_title}<small>{prediction.product_id}</small></td>
              <td><Estimate prediction={prediction} /></td>
              <td><EvidenceLink prediction={prediction} filters={filters} onNavigate={onNavigate} /></td>
            </tr>)}</tbody>
          </table>
        </div>
        <p className="voc-data-note">“No VOC coverage in this extract” means these archived reviews contain no records for that product; it does not mean there were no complaints.</p>
      </section>
      <Provenance data={data} />
    </>}
  </>;
}
