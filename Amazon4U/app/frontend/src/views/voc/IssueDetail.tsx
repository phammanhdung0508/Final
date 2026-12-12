import { useEffect, useState } from 'react';
import { getFeedback, getIssues, getProducts } from './api';
import type { Feedback, Issue, Period, ProductSummary, VocFilters, VocPage } from './api';
import { lowRatingFilters } from './api';

type Props = {
  filters: VocFilters;
  onNavigate: (page: VocPage, filters?: VocFilters, replace?: boolean) => void;
  onBack: () => void;
};

function Quote({ feedback }: { feedback: Feedback }) {
  return <article className="voc-quote-card">
    <div className="voc-quote-meta"><span className="voc-rating">{feedback.rating}★ rating</span>
      <span>{feedback.created_at}</span><span>{feedback.verified ? 'Verified purchase' : 'Not verified'}</span></div>
    <h3>{feedback.title || 'Customer review'}</h3>
    <p>{feedback.text}</p>
    <div className="voc-quote-footer">
      <span>{feedback.product_title}</span>
      <span>{feedback.helpful_votes} helpful votes</span>
    </div>
  </article>;
}

export function IssueDetail({ filters, onNavigate, onBack }: Props) {
  const [issue, setIssue] = useState<Issue>();
  const [period, setPeriod] = useState<Period>();
  const [products, setProducts] = useState<ProductSummary[]>([]);
  const [quotes, setQuotes] = useState<Feedback[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const filterKey = JSON.stringify(filters);
  useEffect(() => {
    let active = true;
    setLoading(true);
    setError('');
    const lowRatings = lowRatingFilters(filters);
    const feedbackRequest = lowRatings.length
      ? getFeedback({ ...filters, rating: lowRatings }, 1, 3, 'helpfulness')
      : Promise.resolve({ items: [] as Feedback[] });
    Promise.all([getIssues(filters, 100), getProducts(filters, 1, 10), feedbackRequest])
      .then(([issuePage, productPage, feedbackPage]) => {
        if (!active) return;
        setIssue(issuePage.items.find(item => item.topic_id === filters.topic));
        setPeriod(issuePage.period);
        setProducts(productPage.items);
        setQuotes(feedbackPage.items);
        if (!filters.date_from || !filters.date_to) {
          onNavigate('issue', { ...filters, date_from: issuePage.period.current.date_from,
            date_to: issuePage.period.current.date_to }, true);
        }
      }).catch(cause => {
        if (active) setError(cause instanceof Error ? cause.message : 'Could not load this issue.');
      }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [filterKey]);

  function openProduct(product: ProductSummary) {
    onNavigate('product', { ...filters, product_id: product.product_id });
  }
  function openReviews(window: 'current' | 'previous') {
    const dates = period?.[window];
    const ratings = lowRatingFilters(filters);
    if (!dates || !ratings.length) return;
    onNavigate('explorer', { ...filters, ...dates, topic: filters.topic, rating: ratings });
  }
  return <>
    <div className="voc-breadcrumbs"><button className="voc-back-button" onClick={onBack}>← Rising issues</button>
      <span>Issue detail</span></div>
    {error && <p className="voc-alert" role="alert">{error}</p>}
    {loading && <p className="voc-loading" role="status">Loading issue evidence…</p>}
    {!loading && !error && !issue && <section className="voc-empty-panel">
      <p className="voc-eyebrow">Issue detail</p><h1>This topic is not currently rising</h1>
      <p>It may not meet the minimum sample count or its 1–2★ share may not have increased in this period.</p>
      <button className="voc-primary" onClick={() => onNavigate('explorer', filters)}>Review matching comments</button>
    </section>}
    {!loading && !error && issue && <>
      <div className="voc-page-heading voc-issue-heading">
        <div><p className="voc-eyebrow">What changed</p><h1>{issue.label}</h1>
          <p className="voc-muted">1–2★ share among reviews tagged with this topic. Dates are inclusive.</p></div>
        <div className="voc-issue-change"><span>Change in low-rating share</span>
          <strong>+{issue.delta_percentage_points.toFixed(1)} pp</strong>
          <small>{issue.current.low_rated} low ratings from n = {issue.current.volume}</small></div>
      </div>
      <section className="voc-issue-periods" aria-label="Current and previous period comparison">
        <article><span>Current period · {period?.current.date_from} – {period?.current.date_to}</span><strong>{issue.current.low_share.toFixed(1)}%</strong>
          <small>{issue.current.low_rated} of {issue.current.volume} reviews were rated 1–2★ · n = {issue.current.sample_size}</small>
          <button className="voc-table-link" disabled={!period || !lowRatingFilters(filters).length || issue.current.low_rated === 0}
            onClick={() => openReviews('current')}>Read {issue.current.low_rated} current low-star reviews</button></article>
        <article><span>Previous period · {period?.previous.date_from} – {period?.previous.date_to}</span><strong>{issue.previous.low_share.toFixed(1)}%</strong>
          <small>{issue.previous.low_rated} of {issue.previous.volume} reviews were rated 1–2★ · n = {issue.previous.sample_size}</small>
          <button className="voc-table-link" disabled={!period || !lowRatingFilters(filters).length || issue.previous.low_rated === 0}
            onClick={() => openReviews('previous')}>Read {issue.previous.low_rated} previous low-star reviews</button></article>
        <article><span>Period comparison</span><strong>+{issue.delta_percentage_points.toFixed(1)} pp</strong>
          <small>Current share minus previous share</small></article>
      </section>
      <section className="voc-panel" aria-labelledby="voc-affected-products">
        <div className="voc-panel-heading"><div><p className="voc-eyebrow">Where it appears</p>
          <h2 id="voc-affected-products">Affected products</h2></div>
          <button className="voc-quiet-button" onClick={() => onNavigate('explorer', filters)}>Open all comments</button></div>
        {!products.length ? <p className="voc-empty">No products match the current issue filters.</p> :
          <div className="voc-table-scroll"><table className="voc-table">
            <thead><tr><th>Product</th><th>Reviews in topic</th><th>Average rating</th><th>1–2★ share</th><th>Sample</th></tr></thead>
            <tbody>{products.map(product => <tr key={product.product_id}>
              <td><button className="voc-table-link voc-product-title" onClick={() => openProduct(product)}>
                {product.product_title}<small>{product.product_id}</small></button></td>
              <td>{product.volume}</td><td>{product.average_rating?.toFixed(1) ?? '—'} / 5</td>
              <td>{product.low_rating_share.toFixed(1)}%</td><td>n = {product.sample_size}</td>
            </tr>)}</tbody>
          </table></div>}
      </section>
      <section className="voc-panel" aria-labelledby="voc-quotes-title">
        <div className="voc-panel-heading"><div><p className="voc-eyebrow">Customer evidence</p>
          <h2 id="voc-quotes-title">Most helpful low-star comments</h2></div>
          <span className="voc-count">{quotes.length} shown</span></div>
        <p className="voc-panel-note">Sampled from 1–2★ reviews in the current period, sorted by helpful votes. Rule matches appear in the Feedback Explorer.</p>
        {!quotes.length ? <p className="voc-empty">No comments match these filters.</p> :
          <div className="voc-quote-list">{quotes.map(feedback => <Quote key={feedback.id} feedback={feedback} />)}</div>}
        <button className="voc-primary" onClick={() => onNavigate('explorer', { ...filters, rating: lowRatingFilters(filters) })}>Open current low-star reviews</button>
        <button className="voc-quiet-button" onClick={() => onNavigate('explorer', filters)}>Open Feedback Explorer</button>
      </section>
    </>}
  </>;
}
