import type { Store } from '../api';
import { GuitarCard } from '../components/GuitarCard';

export function RecommendedRow({ store }: { store: Store }) {
  const data = store.account.data;
  if (!data) return null;
  return <section aria-labelledby="recommended-for-you">
    <h2 className="section-title" id="recommended-for-you">Recommended for you</h2>
    <p className="small">Recommended for you · KG + GNN model (step 4, run {data.model.run}), scored offline from this shopper's training history</p>
    <div className="grid grid-four">{data.recommended.map(item => <GuitarCard key={item.parent_asin} item={item} store={store} variant="tile" />)}</div>
  </section>;
}
