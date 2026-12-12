import { useEffect, useState } from 'react';
import { getFeedback } from './api';
import type { Feedback, MatchedTopic, VocFilters, VocOptions, VocPage, VocQueryResult } from './api';
import { VocFilters as FilterBar } from './VocFilters';
import { FeedbackRecommendationContext } from './FeedbackRecommendationContext';

type Props = {
  filters: VocFilters; options: VocOptions;
  onNavigate: (page: VocPage, filters?: VocFilters, replace?: boolean) => void;
  page?: 'explorer' | 'product';
};

function escapeRegex(value: string) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function HighlightedText({ text, matches }: { text: string; matches: MatchedTopic[] }) {
  const terms = [...new Set(matches.map(match => match.matched_term))].sort((a, b) => b.length - a.length);
  if (!terms.length || !text) return <>{text}</>;
  const alternatives = terms.map(escapeRegex).join('|');
  const expression = new RegExp(`\\b(${alternatives})\\b`, 'gi');
  const isMatch = new RegExp(`^(?:${alternatives})$`, 'i');
  const segments = text.split(expression);
  return <>{segments.map((segment, index) => isMatch.test(segment)
    ? <mark key={index}>{segment}</mark> : <span key={index}>{segment}</span>)}</>;
}

function EvidenceCard({ item, onProduct, interactiveProduct }: {
  item: Feedback; onProduct: (id: string) => void; interactiveProduct: boolean;
}) {
  const date = new Date(item.created_at_ms).toLocaleDateString('en-US', {
    year: 'numeric', month: 'short', day: 'numeric', timeZone: 'UTC',
  });
  return <article className="voc-feedback-card">
    <div className="voc-feedback-topline">
      <span className="voc-rating">{item.rating}★ rating</span>
      <time dateTime={item.created_at}>{date}</time>
      <span>{item.verified ? 'Verified purchase' : 'Not verified'}</span>
      <span>{number(item.helpful_votes)} helpful votes</span>
    </div>
    {interactiveProduct
      ? <button className="voc-feedback-product" onClick={() => onProduct(item.product_id)}>
        {item.product_title}<small>{item.product_id}</small>
      </button>
      : <span className="voc-feedback-product">{item.product_title}<small>{item.product_id}</small></span>}
    <h3><HighlightedText text={item.title || 'Customer review'} matches={item.matched_topics} /></h3>
    <p className="voc-feedback-text"><HighlightedText text={item.text} matches={item.matched_topics} /></p>
    {item.matched_topics.length > 0 && <div className="voc-match-list" aria-label="Matched topic rules">
      {item.matched_topics.map((match, index) => <span className="voc-match-chip" key={`${match.topic_id}-${match.rule_id}-${match.matched_term}-${index}`}>
        {match.label}<small>{match.rule_id} · {match.matched_term}</small>
      </span>)}
    </div>}
  </article>;
}

function number(value: number) {
  return new Intl.NumberFormat('en-US').format(value);
}

function queryHash(value: string) {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) hash = Math.imul(hash ^ value.charCodeAt(index), 16777619);
  return (hash >>> 0).toString(16);
}

function savedPagination(view: 'explorer' | 'product') {
  try {
    const value = JSON.parse(sessionStorage.getItem(`voc-explorer-page:${view}`) || 'null');
    if (value && typeof value.queryKey === 'string' && Number.isSafeInteger(value.page) && value.page >= 1) return value;
  } catch { /* Ignore an invalid saved view. */ }
  return { queryKey: '', page: 1 };
}

export function FeedbackExplorer({ filters, options, onNavigate, page = 'explorer' }: Props) {
  const [pagination, setPagination] = useState<{ queryKey: string; page: number }>(() => savedPagination(page));
  const [sort, setSort] = useState<'date' | 'helpfulness'>(() =>
    sessionStorage.getItem(`voc-explorer-sort:${page}`) === 'helpfulness' ? 'helpfulness' : 'date');
  const [results, setResults] = useState<VocQueryResult<Feedback>>();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const filterKey = JSON.stringify(filters);
  const queryKey = queryHash(`${filterKey}:${sort}`);
  const pageNumber = pagination.queryKey === queryKey ? pagination.page : 1;
  useEffect(() => {
    if (pagination.queryKey !== queryKey) setPagination({ queryKey, page: 1 });
  }, [queryKey, pagination.queryKey]);
  useEffect(() => { sessionStorage.setItem(`voc-explorer-page:${page}`, JSON.stringify(pagination)); }, [pagination, page]);
  useEffect(() => { sessionStorage.setItem(`voc-explorer-sort:${page}`, sort); }, [sort, page]);
  useEffect(() => {
    let active = true;
    setLoading(true);
    setError('');
    getFeedback(filters, pageNumber, 20, sort).then(value => {
      if (!active) return;
      setResults(value);
      if (!filters.date_from || !filters.date_to) {
        onNavigate(page, { ...filters, date_from: value.period.current.date_from,
          date_to: value.period.current.date_to }, true);
      }
    }).catch(cause => {
      if (active) setError(cause instanceof Error ? cause.message : 'Could not load customer comments.');
    }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [filterKey, pageNumber, sort, page]);
  function openProduct(id: string) {
    onNavigate('product', { ...filters, product_id: id });
  }
  return <>
    {page === 'explorer' && <>
      <div className="voc-page-heading">
        <div><p className="voc-eyebrow">Source evidence</p><h1>Feedback Explorer</h1>
          <p className="voc-muted">Read the original review text and see which keyword rules matched.</p></div>
        {results && <div className="voc-date-range"><span>Matching reviews</span><strong>n = {number(results.total)}</strong></div>}
      </div>
      <FilterBar address={{ page, filters }} options={options} onNavigate={onNavigate} />
      <FeedbackRecommendationContext filters={filters} onNavigate={onNavigate} />
    </>}
    <div className="voc-explorer-toolbar">
      <p>{results ? `${number(results.total)} reviews match these filters` : 'Reviews matching the selected filters'}</p>
      <label>Sort by<select value={sort} onChange={event => setSort(event.target.value as 'date' | 'helpfulness')}>
        <option value="date">Newest first</option><option value="helpfulness">Most helpful</option>
      </select></label>
    </div>
    {error && <p className="voc-alert" role="alert">{error}</p>}
    {loading && <p className="voc-loading" role="status">Loading customer comments…</p>}
    {!loading && !error && results?.items.length === 0 && <section className="voc-empty-panel">
      <p className="voc-eyebrow">No matching reviews</p><h2>Try broadening the filters</h2>
      <p>Clear a rating or topic filter to see more original comments.</p>
    </section>}
    {!loading && !error && results && results.items.length > 0 && <>
      <div className="voc-feedback-list">
        {results.items.map(item => <EvidenceCard key={item.id} item={item} onProduct={openProduct}
          interactiveProduct={page === 'explorer'} />)}
      </div>
      <nav className="voc-pagination" aria-label={page === 'product' ? 'Product review pages' : 'Feedback pages'}>
        <button className="voc-quiet-button" disabled={pageNumber <= 1}
          onClick={() => setPagination({ queryKey, page: pageNumber - 1 })}>Previous</button>
        <span>Page {pageNumber} of {Math.max(1, results.pages)}</span>
        <button className="voc-quiet-button" disabled={pageNumber >= results.pages}
          onClick={() => setPagination({ queryKey, page: pageNumber + 1 })}>Next</button>
      </nav>
    </>}
  </>;
}
