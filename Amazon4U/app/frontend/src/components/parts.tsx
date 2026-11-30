import { useState } from 'react';
import type { Guitar, Store } from '../api';

export function CartIcon() {
  return <svg className="icon" viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" fill="none"
    stroke="currentColor" strokeWidth="2">
    <path d="M2 3h3l2.7 12.4h10.6L21 7H6.2" /><circle cx="9" cy="20" r="1.4" /><circle cx="17" cy="20" r="1.4" />
  </svg>;
}

export function Photo({ item, size }: { item: Pick<Guitar, 'name' | 'photo'>; size: 'large' | 'medium' | 'small' }) {
  const [failed, setFailed] = useState<string>();
  if (!item.photo || item.photo === failed) return <div className={`photo photo-${size}`}>No photo</div>;
  return <figure className={`listing-photo photo-${size}`}>
    <img src={item.photo} alt={item.name} loading="lazy" referrerPolicy="no-referrer" onError={() => setFailed(item.photo ?? undefined)} />
  </figure>;
}

export function SpecValue({ item, name }: { item: Guitar; name: string }) {
  const fact = item.specEvidence[name];
  if (!fact || fact.status === 'not_listed') return <>Not listed</>;
  return <>{String(fact.value)}
    {fact.status === 'conflict' && <small className="warning">
      {' '}Conflicting brand: {fact.filterValue} ({fact.filterSource}). Filters use {fact.filterValue}.</small>}</>;
}

export function Quote({ item, store }: { item: Guitar; store: Store }) {
  const quote = item.quote;
  if (!quote) return null;
  return <blockquote>{quote.sentence}<br />
    <button className="link" onClick={() => store.productPage(item, quote.id)}>Read archived review · {quote.stars} stars</button>
  </blockquote>;
}

export function AddToCart({ item, store }: { item: Guitar; store: Store }) {
  return <button className="brick" onClick={() => store.add(item)}><CartIcon />Add to cart</button>;
}

export function CompareToggle({ item, store }: { item: Guitar; store: Store }) {
  const { ids } = store.state;
  const on = ids.includes(item.parent_asin);
  return <label className={`toggle${on ? ' on' : ''}`}>
    <input type="checkbox" checked={on} disabled={ids.length === 4 && !on} onChange={() => store.select(item.parent_asin)} />
    {on ? 'In compare' : 'Compare'}
  </label>;
}
