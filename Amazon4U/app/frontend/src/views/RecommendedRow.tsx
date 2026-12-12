import type { Store } from '../api';
import { ListingCard } from '../components/ListingCard';

export function RecommendedRow({ store }: { store: Store }) {
  const data = store.account.data;
  if (!data) return null;
  return <section aria-labelledby="recommended-for-you">
    <h2 className="section-title" id="recommended-for-you">Recommended for you</h2>
    <div className="grid grid-four">{data.recommended.map(item => <ListingCard key={item.id} item={item} store={store} />)}</div>
  </section>;
}
