import { money } from '../api';
import type { ArchiveItem, Store } from '../api';
import { AddToCart, CompareToggle, Photo } from './parts';

export function ListingCard({ item, store }: { item: ArchiveItem; store: Store }) {
  return <article className="card tile archive-card" data-asin={item.id}>
    <Photo item={{ name: item.title, photo: item.photo }} size="medium" />
    <p className="small archive-category">{item.category}</p>
    <h3><button className="link" onClick={() => store.go(item.guided ? 'product' : 'listing', { product: item.id })}>
      {item.title}
    </button></h3>
    {item.price === null ? <p className="small listing-price">Price not listed</p> : <p className="price listing-price">{money(item.price)}</p>}
    <div className="actions"><CompareToggle id={item.id} store={store} /><AddToCart id={item.id} store={store} /></div>
  </article>;
}
