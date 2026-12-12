import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { emptyFilters } from './api';
import type { VocAddress, VocFilters, VocOptions, VocPage } from './api';

type Props = {
  address: VocAddress;
  options: VocOptions;
  onNavigate: (page: VocPage, filters?: VocFilters, replace?: boolean) => void;
};

export function VocFilters({ address, options, onNavigate }: Props) {
  const [draft, setDraft] = useState(address.filters);
  const [dateError, setDateError] = useState('');
  useEffect(() => {
    setDraft(address.filters);
    setDateError('');
  }, [address.filters]);
  function submit(event: FormEvent) {
    event.preventDefault();
    if (draft.date_from && draft.date_to && draft.date_from > draft.date_to) {
      setDateError('Start date must be on or before end date.');
      return;
    }
    setDateError('');
    onNavigate(address.page, { ...draft, q: draft.q.trim() });
  }
  function update(patch: Partial<VocFilters>) {
    setDateError('');
    setDraft(current => ({ ...current, ...patch }));
  }
  function reset() {
    const filters = address.page === 'product'
      ? { ...emptyFilters, product_id: address.filters.product_id } : emptyFilters;
    setDateError('');
    setDraft(filters);
    onNavigate(address.page === 'product' ? 'product' : 'overview', filters);
  }
  function ratingChange(value: number, checked: boolean) {
    update({ rating: checked ? [...new Set([...draft.rating, value])].sort()
      : draft.rating.filter(rating => rating !== value) });
  }
  return <form className="voc-filters" onSubmit={submit} aria-label="Feedback filters">
    <div className="voc-filter-heading">
      <div><span className="voc-eyebrow">Filter feedback</span>
        <h2>{address.page === 'product' ? 'Filter comments' : 'Explore the signal'}</h2></div>
      <div className="voc-filter-actions">
        <button type="button" className="voc-quiet-button" onClick={reset}>Reset</button>
        <button className="voc-primary" type="submit">Apply filters</button>
      </div>
    </div>
    {dateError && <p className="voc-alert" role="alert">{dateError}</p>}
    <div className="voc-filter-grid">
      <label>Date from<input type="date" value={draft.date_from} onChange={event => update({ date_from: event.target.value })} /></label>
      <label>Date to<input type="date" value={draft.date_to} onChange={event => update({ date_to: event.target.value })} /></label>
      <label>Source<select value={draft.source} onChange={event => update({ source: event.target.value as VocFilters['source'] })}>
        <option value="">All sources</option>
        {options.sources.map(source => <option key={source} value={source}>Amazon review</option>)}
      </select></label>
      {address.page !== 'product' && <label>Topic<select value={draft.topic} onChange={event => update({ topic: event.target.value })}>
        <option value="">All topics</option>
        {options.topics.map(topic => <option key={topic.id} value={topic.id}>{topic.label}</option>)}
      </select></label>}
      {address.page !== 'product' && <label>Product<select value={draft.product_id} onChange={event => update({ product_id: event.target.value })}>
        <option value="">All products</option>
        {options.products.map(product => <option key={product.product_id} value={product.product_id}>
          {product.product_title} · {product.product_id}
        </option>)}
      </select></label>}
      <label>Verified purchase<select value={draft.verified === null ? '' : String(draft.verified)}
        onChange={event => update({ verified: event.target.value === '' ? null : event.target.value === 'true' })}>
        <option value="">All reviews</option><option value="true">Verified</option><option value="false">Not verified</option>
      </select></label>
      <label className="voc-search-filter">Search comments<input type="search" maxLength={200} value={draft.q}
        placeholder="Words in a review" onChange={event => update({ q: event.target.value })} /></label>
    </div>
    {address.page !== 'product' && <fieldset className="voc-rating-filter"><legend>Rating</legend>
      {[5, 4, 3, 2, 1].map(rating => <label key={rating}>
        <input type="checkbox" checked={draft.rating.includes(rating)} onChange={event => ratingChange(rating, event.target.checked)} />
        <span>{rating}★</span>
      </label>)}
      <span className="voc-field-help">Star rating only. Not a sentiment label.</span>
    </fieldset>}
  </form>;
}
