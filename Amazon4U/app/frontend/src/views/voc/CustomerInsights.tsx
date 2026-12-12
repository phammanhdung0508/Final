import { useEffect, useState } from 'react';
import { getIssues, getOverview, getProducts, getTopicSummary, getTrend } from './api';
import type { AssistantChartContext, Issue, Overview, Period, ProductSummary, TopicPeriodSummary, TopicSummary, TrendPoint, VocFilters, VocOptions, VocPage } from './api';
import { lowRatingFilters } from './api';
import { ProductFinder } from './ProductFinder';
import { ProductThumbnail } from './ProductThumbnail';
import { VocFilters as FilterBar } from './VocFilters';

type Props = {
  filters: VocFilters;
  options: VocOptions;
  onNavigate: (page: VocPage, filters?: VocFilters, replace?: boolean) => void;
  onChartContext: (context: AssistantChartContext) => void;
  onSelectIssue: (filters: VocFilters) => void;
};
type TrendMetric = 'volume' | 'rating';
type InsightChartView = 'topic-frequency' | 'topic-change' | 'rating-distribution' | 'topic-products';

const INSIGHT_CHARTS: { id: Exclude<InsightChartView, 'topic-products'>; label: string }[] = [
  { id: 'topic-frequency', label: 'Topic frequency' },
  { id: 'topic-change', label: 'Topic change' },
  { id: 'rating-distribution', label: 'Rating distribution' },
];

function number(value: number) {
  return new Intl.NumberFormat('en-US').format(value);
}

function signed(value: number, fraction = 0) {
  const formatted = Math.abs(value).toFixed(fraction);
  return `${value > 0 ? '+' : value < 0 ? '−' : ''}${formatted}`;
}

function savedChoice<T extends string>(key: string, choices: readonly T[], fallback: T): T {
  const value = sessionStorage.getItem(key);
  return choices.includes(value as T) ? value as T : fallback;
}

function MetricCard({ label, metric, format, change }: {
  label: string; metric: Overview['metrics']['volume']; format: (value: number | null) => string; change: string;
}) {
  return <article className="voc-metric-card">
    <div className="voc-metric-top"><span>{label}</span><span className="voc-metric-dot" aria-hidden="true" /></div>
    <strong className="voc-metric-value">{format(metric.value)}</strong>
    <div className="voc-metric-foot"><span>{change}</span><span>n = {number(metric.sample_size)}</span></div>
  </article>;
}

function TrendChart({ points, metric, sampleSize, onSelect }: {
  points: TrendPoint[]; metric: TrendMetric; sampleSize: number;
  onSelect: (point: TrendPoint) => void;
}) {
  if (!points.length) return <div className="voc-empty-chart">No review activity in this period.</div>;
  const width = 720;
  const height = 232;
  const left = 46;
  const right = 18;
  const top = 18;
  const bottom = 38;
  const drawableWidth = width - left - right;
  const drawableHeight = height - top - bottom;
  const values = points.map(point => metric === 'volume' ? point.volume : point.average_rating ?? 0);
  const maxValue = metric === 'volume' ? Math.max(1, ...values) : 5;
  const minValue = metric === 'volume' ? 0 : 1;
  const series = new Map<string, TrendPoint[]>();
  for (const point of points) {
    const key = point.topic_id || 'all';
    series.set(key, [...(series.get(key) || []), point]);
  }
  const colors = ['#bb6a22', '#315b74', '#58744a', '#895d84', '#a04336', '#557e80', '#7b6a35'];
  const y = (value: number) => top + drawableHeight - ((value - minValue) / Math.max(1, maxValue - minValue)) * drawableHeight;
  const orderedPoints = [...points].sort((a, b) => a.date_from.localeCompare(b.date_from));
  const first = orderedPoints[0].date_from;
  const last = orderedPoints[orderedPoints.length - 1].date_from;
  const firstTime = Date.parse(`${first}T00:00:00Z`);
  const lastTime = Date.parse(`${last}T00:00:00Z`);
  const x = (point: TrendPoint) => left + (lastTime === firstTime ? drawableWidth / 2
    : (Date.parse(`${point.date_from}T00:00:00Z`) - firstTime) / (lastTime - firstTime) * drawableWidth);
  const gridValues = metric === 'rating' ? [5, 4, 3, 2, 1] : [maxValue, maxValue * 2 / 3, maxValue / 3, 0];
  const nextBucket = (point: TrendPoint) => {
    const date = new Date(`${point.date_to}T00:00:00Z`);
    date.setUTCDate(date.getUTCDate() + 1);
    return date.toISOString().slice(0, 10);
  };
  const seriesEntries = [...series.entries()];
  return <div className="voc-chart-frame">
    <div className="voc-chart-caption"><span>{metric === 'volume' ? 'Reviews per period' : 'Average rating per period'}</span>
      <span>n = {number(sampleSize)} reviews</span></div>
    <div className="voc-chart-scroll">
      <svg viewBox={`0 0 ${width} ${height}`} role="group" aria-label={`${metric === 'volume' ? 'Review volume' : 'Average rating'} over time`}>
        {gridValues.map((value, index) => {
          const lineY = y(value);
          return <g key={index} className="voc-chart-grid">
            <line x1={left} x2={width - right} y1={lineY} y2={lineY} />
            <text x={left - 9} y={lineY + 4} textAnchor="end">{metric === 'rating' ? value : Math.round(value)}</text>
          </g>;
        })}
        {seriesEntries.map(([key, items], seriesIndex) => {
          const color = colors[seriesIndex % colors.length];
          const ordered = [...items].sort((a, b) => a.date_from.localeCompare(b.date_from));
          const segments: TrendPoint[][] = [];
          for (const point of ordered) {
            const previous = segments[segments.length - 1]?.at(-1);
            if (!previous || nextBucket(previous) !== point.date_from) segments.push([point]);
            else segments[segments.length - 1].push(point);
          }
          return <g key={key}>
            {segments.filter(segment => segment.length > 1).map((segment, index) => <polyline key={index}
              className="voc-chart-line" points={segment.map(point =>
                `${x(point)},${y(metric === 'volume' ? point.volume : point.average_rating ?? 0)}`).join(' ')}
              fill="none" stroke={color} />)}
            {ordered.map(point => {
              const value = metric === 'volume' ? point.volume : point.average_rating ?? 0;
              const label = `${point.date_from} to ${point.date_to}, ${metric === 'volume' ? `${point.volume} reviews` : `rating ${point.average_rating ?? 'not available'}`}, sample size ${point.sample_size}${point.topic_label ? `, ${point.topic_label}` : ''}`;
              return <g key={`${point.date_from}-${key}`} className="voc-chart-point" role="button" tabIndex={0}
                aria-label={label} onClick={() => onSelect(point)}
                onKeyDown={event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onSelect(point); } }}>
                <circle cx={x(point)} cy={y(value)} r="7" fill={color} />
                <circle className="voc-chart-hit" cx={x(point)} cy={y(value)} r="16" />
              </g>;
            })}
          </g>;
        })}
        <text className="voc-chart-date" x={left} y={height - 10}>{first}</text>
        {last !== first && <text className="voc-chart-date" x={width - right} y={height - 10} textAnchor="end">{last}</text>}
      </svg>
    </div>
    <div className="voc-chart-legend">
      {seriesEntries.map(([key, items], index) => <span key={key}>
        <i style={{ backgroundColor: colors[index % colors.length] }} />{items[0].topic_label || 'All feedback'}
      </span>)}
    </div>
    <p className="voc-chart-help">Select a point to inspect the matching reviews.</p>
  </div>;
}

function OverviewCharts({ view, topics, ratings, products, productsLoading, hasSelectedTopic, onViewChange, onTopic, onTopicPeriod, onProduct }: {
  view: InsightChartView; topics: TopicSummary; ratings: Overview['rating_distribution'];
  products: ProductSummary[]; productsLoading: boolean; hasSelectedTopic: boolean;
  onViewChange: (view: InsightChartView) => void;
  onTopic: (topic: TopicPeriodSummary) => void;
  onTopicPeriod: (topic: TopicPeriodSummary, window: 'current' | 'previous') => void;
  onProduct: (product: ProductSummary) => void;
}) {
  const chartOptions = [...INSIGHT_CHARTS, ...(hasSelectedTopic ? [{ id: 'topic-products' as const, label: 'Products for selected topic' }] : [])];
  const maximumTopicCount = Math.max(1, ...topics.items.map(item => item.current_count));
  const maximumPeriodCount = Math.max(1, ...topics.items.flatMap(item => [item.current_count, item.previous_count]));
  const maximumRatingCount = Math.max(1, ...ratings.map(item => item.count));
  const maximumProductCount = Math.max(1, ...products.map(item => item.volume));
  const visibleTopics = view === 'topic-change'
    ? [...topics.items].sort((a, b) => Math.abs(b.current_count - b.previous_count)
      - Math.abs(a.current_count - a.previous_count) || a.topic_id.localeCompare(b.topic_id))
    : topics.items;
  const selectedTitle = chartOptions.find(option => option.id === view)?.label ?? 'Topic frequency';
  return <section className="voc-panel voc-insight-chart" aria-labelledby="voc-insight-chart-title">
    <div className="voc-panel-heading"><div><p className="voc-eyebrow">Explore feedback</p>
      <h2 id="voc-insight-chart-title">{selectedTitle}</h2></div></div>
    <div className="voc-chart-choices" role="group" aria-label="Overview chart">
      {chartOptions.map(option => <button key={option.id} type="button"
        className={view === option.id ? 'selected' : ''} aria-pressed={view === option.id}
        onClick={() => onViewChange(option.id)}>{option.label}</button>)}
    </div>
    {view === 'topic-frequency' && <>
      <p className="voc-panel-note">Reviews mentioning each keyword-tagged topic in the current period. A review can count under more than one topic. Total reviews: n = {number(topics.current_sample_size)}.</p>
      {topics.items.length === 0 ? <p className="voc-empty-chart">No topic matches in this period.</p> :
        <ol className="voc-bar-list">{visibleTopics.map(topic => <li key={topic.topic_id}>
          <button className="voc-bar-label" onClick={() => onTopic(topic)}>{topic.label}</button>
          <span className="voc-bar-track" aria-hidden="true"><span style={{ width: `${topic.current_count / maximumTopicCount * 100}%` }} /></span>
          <strong>{number(topic.current_count)}</strong>
        </li>)}</ol>}
    </>}
    {view === 'topic-change' && <>
      <p className="voc-panel-note">Review counts mentioning each keyword-tagged topic. Reviews can match multiple topics, so topic counts may exceed the period total.</p>
      <div className="voc-period-legend"><span><i className="voc-period-current" />{topics.period.current.date_from} – {topics.period.current.date_to} (n = {number(topics.current_sample_size)})</span>
        <span><i className="voc-period-previous" />{topics.period.previous.date_from} – {topics.period.previous.date_to} (n = {number(topics.previous_sample_size)})</span></div>
      {topics.items.length === 0 ? <p className="voc-empty-chart">No topic matches in either period.</p> :
        <ol className="voc-bar-list voc-paired-bars">{visibleTopics.map(topic => <li key={topic.topic_id}>
          <button className="voc-bar-label" onClick={() => onTopic(topic)}>{topic.label}</button>
          <div className="voc-paired-tracks" aria-label={`${topic.label}: ${number(topic.current_count)} current, ${number(topic.previous_count)} previous`}>
            <span className="voc-bar-track" aria-hidden="true"><span style={{ width: `${topic.current_count / maximumPeriodCount * 100}%` }} /></span>
            <span className="voc-bar-track voc-bar-previous" aria-hidden="true"><span style={{ width: `${topic.previous_count / maximumPeriodCount * 100}%` }} /></span>
          </div>
          <span className="voc-topic-period-counts">
            <button className="voc-table-link" disabled={topic.current_count === 0}
              aria-label={`Read ${number(topic.current_count)} current-period ${topic.label} reviews`}
              onClick={() => onTopicPeriod(topic, 'current')}>{number(topic.current_count)}</button>
            {' / '}
            <button className="voc-table-link" disabled={topic.previous_count === 0}
              aria-label={`Read ${number(topic.previous_count)} previous-period ${topic.label} reviews`}
              onClick={() => onTopicPeriod(topic, 'previous')}>{number(topic.previous_count)}</button>
          </span>
        </li>)}</ol>}
      <p className="voc-chart-help">Select a topic to read its matching reviews.</p>
    </>}
    {view === 'rating-distribution' && <>
      <p className="voc-panel-note">Star ratings in the current filtered period. Ratings are review scores, not sentiment labels. n = {number(ratings.reduce((sum, item) => sum + item.count, 0))}.</p>
      <ol className="voc-bar-list voc-rating-bars">{ratings.map(item => <li key={item.rating}>
        <span className="voc-bar-label">{item.rating} star{item.rating === 1 ? '' : 's'}</span>
        <span className="voc-bar-track" aria-hidden="true"><span style={{ width: `${item.count / maximumRatingCount * 100}%` }} /></span>
        <strong>{number(item.count)}</strong>
      </li>)}</ol>
    </>}
    {view === 'topic-products' && <>
      <p className="voc-panel-note">Reviews tagged with the selected topic, ranked by product. Current-period total: n = {number(topics.current_sample_size)}. Select a product for its investigation.</p>
      {productsLoading ? <p className="voc-loading" role="status">Loading products for this topic…</p>
        : products.length === 0 ? <p className="voc-empty-chart">No products match this topic and period.</p> :
        <ol className="voc-bar-list voc-product-bars">{products.slice(0, 6).map(product => <li key={product.product_id}>
          <div className="voc-product-bar-item"><ProductThumbnail productId={product.product_id} />
            <button className="voc-bar-label" onClick={() => onProduct(product)}>{product.product_title}<small>{product.product_id}</small></button>
          </div>
          <span className="voc-bar-track" aria-hidden="true"><span style={{ width: `${product.volume / maximumProductCount * 100}%` }} /></span>
          <strong>{number(product.volume)}</strong>
        </li>)}</ol>}
    </>}
  </section>;
}

function RisingIssues({ issues, minimumCount, period, filters, onSelect, onOpenReviews }: {
  issues: Issue[]; minimumCount: number; period?: Period; filters: VocFilters;
  onSelect: (issue: Issue) => void;
  onOpenReviews: (issue: Issue, window: 'current' | 'previous') => void;
}) {
  const [sort, setSort] = useState<'increase' | 'count'>(() =>
    savedChoice('voc-issues-sort', ['increase', 'count'], 'increase'));
  useEffect(() => { sessionStorage.setItem('voc-issues-sort', sort); }, [sort]);
  function changeSort(value: 'increase' | 'count') {
    sessionStorage.setItem('voc-issues-sort', value);
    setSort(value);
  }
  const ordered = [...issues].sort((a, b) => sort === 'increase'
    ? b.delta_percentage_points - a.delta_percentage_points || b.current.low_rated - a.current.low_rated
    : b.current.low_rated - a.current.low_rated || b.delta_percentage_points - a.delta_percentage_points);
  return <section className="voc-panel" aria-labelledby="voc-rising-title">
    <div className="voc-panel-heading"><div><p className="voc-eyebrow">What got worse?</p><h2 id="voc-rising-title">Rising issues</h2></div>
      <label className="voc-issue-sort">Prioritize by<select aria-label="Prioritize issues by" value={sort}
        onChange={event => changeSort(event.target.value as 'increase' | 'count')}>
        <option value="increase">Biggest increase</option><option value="count">Most 1–2★ reviews</option>
      </select></label>
      <span className="voc-count">{number(issues.length)} topics</span></div>
    <p className="voc-panel-note">Comparing {period?.current.date_from} – {period?.current.date_to} with {period?.previous.date_from} – {period?.previous.date_to}. Topics need at least {minimumCount} reviews in each period. Open either count to inspect the reviews behind it.</p>
    {issues.length === 0 ? <p className="voc-empty">No topic is rising above the minimum sample size in this period.</p> :
      <div className="voc-table-scroll"><table className="voc-table">
        <thead><tr><th>Topic</th><th>Current 1–2★</th><th>Previous 1–2★</th><th>Change</th><th>Sample</th><th>Check reviews</th></tr></thead>
        <tbody>{ordered.map(issue => <tr key={issue.topic_id}>
          <td><button className="voc-table-link" onClick={() => onSelect(issue)}>{issue.label}</button></td>
          <td>{issue.current.low_rated} / {issue.current.volume}<small>{issue.current.low_share.toFixed(1)}% of tagged reviews</small></td>
          <td>{issue.previous.low_rated} / {issue.previous.volume}<small>{issue.previous.low_share.toFixed(1)}% of tagged reviews</small></td>
          <td><span className="voc-rise">{signed(issue.delta_percentage_points, 1)} pp</span></td>
          <td>n = {number(issue.current.sample_size)}</td>
          <td><button className="voc-table-link" disabled={!period || !lowRatingFilters(filters).length || issue.current.low_rated === 0}
              onClick={() => onOpenReviews(issue, 'current')}>Current</button>{' · '}
            <button className="voc-table-link" disabled={!period || !lowRatingFilters(filters).length || issue.previous.low_rated === 0}
              onClick={() => onOpenReviews(issue, 'previous')}>Previous</button></td>
        </tr>)}</tbody>
      </table></div>}
  </section>;
}

function ProductTriage({ products, total, onSelect }: {
  products: ProductSummary[]; total: number; onSelect: (product: ProductSummary) => void;
}) {
  return <section className="voc-panel" aria-labelledby="voc-products-title">
    <div className="voc-panel-heading"><div><p className="voc-eyebrow">Product follow-up</p><h2 id="voc-products-title">Product triage</h2></div>
      <span className="voc-count">Top {number(Math.min(products.length, 6))} of {number(total)} products</span></div>
    <p className="voc-panel-note">Volume and rating are calculated from the selected reviews. This is not an Amazon score.</p>
    {products.length === 0 ? <p className="voc-empty">No products match these filters.</p> :
      <div className="voc-table-scroll"><table className="voc-table">
        <thead><tr><th>Product</th><th>Reviews</th><th>Rating</th><th>1–2★</th><th>Top topics</th><th>Volume change</th></tr></thead>
        <tbody>{products.slice(0, 6).map(product => <tr key={product.product_id}>
          <td><div className="voc-product-triage-item"><ProductThumbnail productId={product.product_id} />
            <button className="voc-table-link voc-product-title" onClick={() => onSelect(product)}>
              {product.product_title}<small>{product.product_id}</small></button></div></td>
          <td>{number(product.volume)}<small>n = {number(product.sample_size)}</small></td>
          <td>{product.average_rating?.toFixed(1) ?? '—'} / 5</td>
          <td>{product.low_rating_share.toFixed(1)}%</td>
          <td>{product.top_topics.slice(0, 2).map(topic => <span className="voc-topic-chip" key={topic.topic_id}>{topic.label}</span>)}</td>
          <td>{product.delta_volume > 0 ? '+' : ''}{product.delta_volume} reviews</td>
        </tr>)}</tbody>
      </table></div>}
  </section>;
}

export function CustomerInsights({ filters, options, onNavigate, onChartContext, onSelectIssue }: Props) {
  const [overview, setOverview] = useState<Overview>();
  const [topicSummary, setTopicSummary] = useState<TopicSummary>();
  const [issues, setIssues] = useState<Issue[]>([]);
  const [issuePeriod, setIssuePeriod] = useState<Period>();
  const [minimumCount, setMinimumCount] = useState(5);
  const [topicProducts, setTopicProducts] = useState<ProductSummary[]>([]);
  const [topicProductsLoading, setTopicProductsLoading] = useState(false);
  const [chartView, setChartView] = useState<InsightChartView>(() =>
    savedChoice('voc-overview-chart', ['topic-frequency', 'topic-change', 'rating-distribution', 'topic-products'], 'topic-frequency'));
  const [chartError, setChartError] = useState('');
  const [products, setProducts] = useState<ProductSummary[]>([]);
  const [productTotal, setProductTotal] = useState(0);
  const [points, setPoints] = useState<TrendPoint[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [metric, setMetric] = useState<TrendMetric>(() => savedChoice('voc-overview-metric', ['volume', 'rating'], 'volume'));
  const [interval, setInterval] = useState<'week' | 'month'>(() => savedChoice('voc-overview-interval', ['week', 'month'], 'week'));
  const [split, setSplit] = useState(() => sessionStorage.getItem('voc-overview-split') === 'true');
  const filterKey = JSON.stringify(filters);
  useEffect(() => {
    sessionStorage.setItem('voc-overview-chart', chartView);
    sessionStorage.setItem('voc-overview-metric', metric);
    sessionStorage.setItem('voc-overview-interval', interval);
    sessionStorage.setItem('voc-overview-split', String(split));
    onChartContext({ metric, interval, split_by_topic: split, insight_view: chartView });
  }, [metric, interval, split, chartView, onChartContext]);
  useEffect(() => {
    let active = true;
    setLoading(true);
    setError('');
    Promise.all([
      getOverview(filters), getTrend(filters, interval, split), getTopicSummary(filters),
      getIssues(filters, 25), getProducts(filters, 1, 25),
    ]).then(([nextOverview, trend, nextTopics, issuePage, productPage]) => {
      if (!active) return;
      setOverview(nextOverview);
      setPoints(trend.items);
      setTopicSummary(nextTopics);
      setIssues(issuePage.items);
      setIssuePeriod(issuePage.period);
      setMinimumCount(issuePage.minimum_count);
      setProducts(productPage.items);
      setProductTotal(productPage.total);
      if (!filters.date_from || !filters.date_to) {
        onNavigate('overview', { ...filters, date_from: nextOverview.period.current.date_from,
          date_to: nextOverview.period.current.date_to }, true);
      }
    }).catch(cause => {
      if (active) setError(cause instanceof Error ? cause.message : 'Could not load customer insight data.');
    }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [filterKey, interval, split]);
  useEffect(() => {
    if (chartView !== 'topic-products') return;
    if (!filters.topic) {
      setChartView('topic-frequency');
      setTopicProducts([]);
      setTopicProductsLoading(false);
      return;
    }
    let active = true;
    setChartError('');
    setTopicProducts([]);
    setTopicProductsLoading(true);
    getProducts(filters, 1, 6).then(result => {
      if (active) setTopicProducts(result.items);
    }).catch(cause => {
      if (active) setChartError(cause instanceof Error ? cause.message : 'Could not load products for this topic.');
    }).finally(() => {
      if (active) setTopicProductsLoading(false);
    });
    return () => { active = false; };
  }, [chartView, filterKey]);
  function openIssue(issue: Issue) {
    onSelectIssue({ ...filters, topic: issue.topic_id });
  }
  function openIssueReviews(issue: Issue, window: 'current' | 'previous') {
    const ratings = lowRatingFilters(filters);
    const dates = issuePeriod?.[window];
    if (!dates || !ratings.length || issue[window].low_rated === 0) return;
    onNavigate('explorer', {
      ...filters, ...dates, topic: issue.topic_id, rating: ratings,
    });
  }
  function openProduct(product: ProductSummary) {
    onNavigate('product', { ...filters, product_id: product.product_id });
  }
  function openPoint(point: TrendPoint) {
    onNavigate('explorer', { ...filters, date_from: point.date_from, date_to: point.date_to,
      topic: point.topic_id || filters.topic });
  }
  function openTopicPeriod(topic: TopicPeriodSummary, window: 'current' | 'previous') {
    const dates = topicSummary?.period[window];
    if (!dates || topic[`${window}_count`] === 0) return;
    onNavigate('explorer', { ...filters, ...dates, topic: topic.topic_id });
  }
  return <>
    <div className="voc-page-heading">
      <div><p className="voc-eyebrow">Voice of the customer</p><h1>Customer insights</h1>
        <p className="voc-muted">Find the issues behind the reviews, then open the comments that support each signal.</p></div>
      {overview && <div className="voc-date-range"><span>Current period</span>
        <strong>{overview.period.current.date_from} – {overview.period.current.date_to}</strong></div>}
    </div>
    <FilterBar address={{ page: 'overview', filters }} options={options} onNavigate={onNavigate} />
    {error && <p className="voc-alert" role="alert">{error}</p>}
    {loading && <p className="voc-loading" role="status">Loading customer feedback…</p>}
    {!loading && !error && issuePeriod && <RisingIssues issues={issues} minimumCount={minimumCount} period={issuePeriod}
      filters={filters} onSelect={openIssue} onOpenReviews={openIssueReviews} />}
    {!loading && !error && overview && <>
      <section className="voc-metrics" aria-label="Feedback summary">
        <MetricCard label="Feedback volume" metric={overview.metrics.volume} format={value => number(value || 0)}
          change={typeof overview.metrics.volume.change_percent !== 'number' ? 'No previous-period baseline'
            : `${signed(overview.metrics.volume.change_percent, 1)}% vs previous period`} />
        <MetricCard label="Average rating" metric={overview.metrics.average_rating}
          format={value => value === null ? '—' : `${value.toFixed(2)} / 5`}
          change={typeof overview.metrics.average_rating.delta !== 'number' ? 'No previous-period baseline'
            : `${signed(overview.metrics.average_rating.delta, 2)} rating points vs previous period`} />
        <MetricCard label="1–2★ rating share" metric={overview.metrics.low_rating_share}
          format={value => value === null ? '—' : `${value.toFixed(1)}%`}
          change={typeof overview.metrics.low_rating_share.delta_percentage_points !== 'number'
            ? 'No previous-period baseline'
            : `${signed(overview.metrics.low_rating_share.delta_percentage_points, 1)} pp vs previous period`} />
      </section>
      <div className="voc-overview-actions">
        <button className="voc-primary" onClick={() => onNavigate('explorer', filters)}>Read matching reviews</button>
      </div>
      <section className="voc-panel voc-trend-panel" aria-labelledby="voc-trend-title">
        <div className="voc-panel-heading"><div><p className="voc-eyebrow">Feedback over time</p><h2 id="voc-trend-title">Review trend</h2></div>
          <span className="voc-count">n = {number(overview.metrics.volume.sample_size)} reviews</span></div>
        <div className="voc-chart-controls" role="group" aria-label="Trend settings">
          <div><button className={metric === 'volume' ? 'selected' : ''} onClick={() => setMetric('volume')}>Volume</button>
            <button className={metric === 'rating' ? 'selected' : ''} onClick={() => setMetric('rating')}>Average rating</button></div>
          <div><label>Interval<select value={interval} onChange={event => setInterval(event.target.value as 'week' | 'month')}>
            <option value="week">Weekly</option><option value="month">Monthly</option></select></label>
            <label className="voc-split-toggle"><input type="checkbox" checked={split} onChange={event => setSplit(event.target.checked)} />Break down by topic</label>
          </div>
        </div>
        <TrendChart points={points} metric={metric} sampleSize={overview.metrics.volume.sample_size} onSelect={openPoint} />
      </section>
      {topicSummary && <>
        <OverviewCharts view={chartView} topics={topicSummary} ratings={overview.rating_distribution}
          products={topicProducts} productsLoading={topicProductsLoading}
          hasSelectedTopic={Boolean(filters.topic)} onViewChange={setChartView}
          onTopic={topic => onNavigate('explorer', { ...filters, topic: topic.topic_id })}
      onTopicPeriod={openTopicPeriod} onProduct={openProduct} />
        {chartError && <p className="voc-alert" role="alert">{chartError}</p>}
      </>}
      <ProductTriage products={products} total={productTotal} onSelect={openProduct} />
      <ProductFinder filters={filters} options={options} onNavigate={onNavigate} />
      <p className="voc-data-note">Ratings show the review star score. Topic tags use transparent keyword rules. No sentiment model or AI summary is used.</p>
    </>}
  </>;
}
