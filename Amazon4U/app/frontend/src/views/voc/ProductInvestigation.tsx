import { useEffect, useRef, useState } from 'react';
import { getProductInvestigation, getProductPhotoLink } from './api';
import type { ProductInvestigationSummary, VocFilters, VocOptions, VocPage } from './api';
import { ProductGallery } from '../../components/ProductGallery';
import { FeedbackExplorer } from './FeedbackExplorer';
import { ProductFinder } from './ProductFinder';
import { ProductModelContext } from './ProductModelContext';
import { VocFilters as FilterBar } from './VocFilters';

type Props = {
  filters: VocFilters;
  options: VocOptions;
  onNavigate: (page: VocPage, filters?: VocFilters, replace?: boolean) => void;
};

function number(value: number) {
  return new Intl.NumberFormat('en-US').format(value);
}

export function ProductInvestigation({ filters, options, onNavigate }: Props) {
  const productId = filters.product_id;
  const [summary, setSummary] = useState<ProductInvestigationSummary>();
  const [photo, setPhoto] = useState<string | null>(null);
  const [loading, setLoading] = useState(Boolean(productId));
  const [error, setError] = useState('');
  const scopeKey = JSON.stringify([productId, filters.date_from, filters.date_to, filters.source]);
  const currentFilters = useRef(filters);
  currentFilters.current = filters;
  const canonicalizedScope = useRef<string | undefined>(undefined);
  const selectedProduct = options.products.find(product => product.product_id === productId);

  useEffect(() => {
    if (!productId) {
      setPhoto(null);
      return;
    }
    let active = true;
    setPhoto(null);
    getProductPhotoLink(productId).then(links => {
      if (active) setPhoto(links[productId] ?? null);
    }).catch(() => { if (active) setPhoto(null); });
    return () => { active = false; };
  }, [productId]);

  useEffect(() => {
    if (!productId) {
      canonicalizedScope.current = undefined;
      setSummary(undefined);
      setLoading(false);
      setError('');
      return;
    }
    if (canonicalizedScope.current === scopeKey) {
      canonicalizedScope.current = undefined;
      setLoading(false);
      return;
    }
    canonicalizedScope.current = undefined;
    let active = true;
    setLoading(true);
    setError('');
    getProductInvestigation(productId, filters).then(value => {
      if (!active) return;
      setSummary(value);
      const activeFilters = currentFilters.current;
      if (!activeFilters.date_from || !activeFilters.date_to) {
        canonicalizedScope.current = JSON.stringify([
          productId, value.period.date_from, value.period.date_to, activeFilters.source,
        ]);
        onNavigate('product', {
          ...activeFilters, date_from: value.period.date_from, date_to: value.period.date_to,
        }, true);
      }
    }).catch(cause => {
      if (active) {
        setSummary(undefined);
        setError(cause instanceof Error ? cause.message : 'Could not load this product summary.');
      }
    }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [scopeKey]);

  function selectRating(rating: number) {
    const ratings = filters.rating.includes(rating)
      ? filters.rating.filter(value => value !== rating)
      : [...new Set([...filters.rating, rating])].sort((left, right) => left - right);
    onNavigate('product', { ...filters, rating: ratings });
  }

  function selectTopic(topicId: string) {
    onNavigate('product', { ...filters, topic: filters.topic === topicId ? '' : topicId });
  }

  const title = summary?.product_title || selectedProduct?.product_title || productId;
  return <>
    <div className="voc-breadcrumbs">
      <button className="voc-back-button" onClick={() => onNavigate('overview', filters)}>← Overview</button>
      <span>Product investigation</span>
    </div>
    <div className={`voc-page-heading${productId ? ' voc-product-page-heading' : ''}`}>
      {productId && <ProductGallery key={productId} id={productId} name={title} photo={photo} />}
      <div className={productId ? 'voc-product-heading-copy' : undefined}>
        <p className="voc-eyebrow">Product investigation</p><h1>{productId ? title : 'Find a product'}</h1>
        {productId && <p className="voc-muted">ASIN {productId}. Review ratings show star scores, not sentiment.</p>}
      </div>
    </div>
    <ProductFinder filters={filters} options={options} onNavigate={onNavigate} />
    {!productId && <p className="voc-empty-panel">Search by product name or ASIN to see its review evidence.</p>}
    {productId && <>
      <ProductModelContext productId={productId} />
      {error && <p className="voc-alert" role="alert">{error}</p>}
      {loading && <p className="voc-loading" role="status">Loading product summary…</p>}
      <FilterBar address={{ page: 'product', filters }} options={options} onNavigate={onNavigate} />
      {!loading && summary && <section className="voc-product-summary" aria-label="Product review summary">
        <section className="voc-panel voc-product-volume" aria-labelledby="voc-product-volume-title">
          <p className="voc-eyebrow">Selected product and period</p>
          <h2 id="voc-product-volume-title">Review count</h2>
          <strong className="voc-product-volume-count">{number(summary.volume)}</strong>
          <p>{summary.period.date_from} to {summary.period.date_to}</p>
          <small>All ratings and topic matches for this product and period.</small>
        </section>
        <section className="voc-panel" aria-labelledby="voc-rating-breakdown-title">
          <div className="voc-panel-heading"><div><p className="voc-eyebrow">Star ratings</p>
            <h2 id="voc-rating-breakdown-title">Rating breakdown</h2></div>
            <span className="voc-count">n = {number(summary.volume)} reviews</span></div>
          <p className="voc-panel-note">Select a star rating to filter the original comments below.</p>
          <div className="voc-product-ratings">
            {summary.rating_counts.map(item => <button key={item.rating} type="button"
              className={filters.rating.includes(item.rating) ? 'selected' : ''}
              aria-pressed={filters.rating.includes(item.rating)}
              aria-label={`Filter comments to ${item.rating}-star reviews, ${number(item.count)} reviews`}
              onClick={() => selectRating(item.rating)}>
              <span>{item.rating}★</span><strong>{number(item.count)}</strong>
            </button>)}
          </div>
        </section>
        <section className="voc-panel voc-product-topics" aria-labelledby="voc-product-topics-title">
          <div className="voc-panel-heading"><div><p className="voc-eyebrow">Keyword matches</p>
            <h2 id="voc-product-topics-title">Most-mentioned topics</h2></div></div>
          <p className="voc-panel-note">Counts are reviews matched by keyword rules, not sentiment scores.</p>
          {summary.topic_counts.length === 0 ? <p className="voc-empty">No configured topic matched reviews in this period.</p> :
            <ul className="voc-product-topic-list">
              {summary.topic_counts.map(topic => <li key={topic.topic_id}>
                <button type="button" className={filters.topic === topic.topic_id ? 'selected' : ''}
                  aria-pressed={filters.topic === topic.topic_id}
                  aria-label={`Filter comments to ${topic.label}, ${number(topic.volume)} reviews`}
                  onClick={() => selectTopic(topic.topic_id)}>
                  <span>{topic.label}</span><strong>{number(topic.volume)}</strong>
                </button>
              </li>)}
            </ul>}
        </section>
      </section>}
      {!loading && summary && <FeedbackExplorer filters={filters} options={options} onNavigate={onNavigate} page="product" />}
    </>}
  </>;
}
