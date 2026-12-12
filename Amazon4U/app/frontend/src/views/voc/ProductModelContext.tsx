import { ProfileRecommendations } from './ProfileRecommendations';
import type { PreferencePrediction } from './api';

type Props = { productId: string };

type Match =
  | { kind: 'outside' }
  | { kind: 'ranked'; prediction: PreferencePrediction };

function matchProduct(productId: string, predictions: readonly PreferencePrediction[]): Match {
  const prediction = predictions.find(candidate => candidate.product_id === productId);
  return prediction ? { kind: 'ranked', prediction } : { kind: 'outside' };
}

export function ProductModelContext({ productId }: Props) {
  return <section className="voc-panel voc-product-model-context" aria-labelledby="voc-product-model-context-title">
    <div className="voc-panel-heading">
      <div><p className="voc-eyebrow">Model recommendation</p>
        <h2 id="voc-product-model-context-title">Is this product in the profile’s top eight?</h2></div>
    </div>
    <p className="voc-panel-note">Product ASIN <strong>{productId}</strong>. Review filters do not affect model results. Archived reviews below are separate evidence; they do not explain the rank or estimate or indicate how a profile feels about this product.</p>
    <ProfileRecommendations>
      {({ predictions, source }) => {
        const match = matchProduct(productId, predictions);
        return <div className="voc-product-model-result" role="status">
          <p className="voc-product-model-source">{source === 'saved' ? 'Saved model output' : 'On-demand model output'}</p>
          {match.kind === 'outside'
            ? <p className="voc-product-model-membership"><strong>This product is outside this profile’s KG+GNN top eight.</strong></p>
            : <dl className="voc-product-model-facts">
              <div><dt>KG+GNN top-eight membership</dt><dd>In this profile’s top eight</dd></div>
              <div><dt>KG+GNN rank</dt><dd>#{match.prediction.rank} of 8</dd></div>
              <div><dt>Rating LSTM estimate</dt><dd>{match.prediction.status === 'unavailable'
                ? 'Estimate unavailable' : `${match.prediction.estimated_rating.toFixed(1)} / 5 stars`}</dd></div>
            </dl>}
        </div>;
      }}
    </ProfileRecommendations>
  </section>;
}
