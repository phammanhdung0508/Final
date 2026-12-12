export type VocPage = 'login' | 'overview' | 'issue' | 'explorer' | 'product' | 'preferences' | 'shoppers' | 'shopper';
export type VocFilters = {
  date_from: string;
  date_to: string;
  source: '' | 'amazon_review';
  topic: string;
  product_id: string;
  rating: number[];
  verified: boolean | null;
  q: string;
};
export type VocAddress = {
  page: VocPage; filters: VocFilters; returnPage?: Exclude<VocPage, 'login'>; profileRef?: string;
  returnTopic?: string;
};

export type Metric = {
  value: number | null;
  previous: number | null;
  delta?: number | null;
  change_percent?: number | null;
  delta_percentage_points?: number | null;
  low_rated?: number;
  previous_low_rated?: number;
  sample_size: number;
  previous_sample_size?: number;
};
export type Period = {
  current: { date_from: string; date_to: string };
  previous: { date_from: string; date_to: string };
};
export type Overview = { period: Period; metrics: {
  volume: Metric; average_rating: Metric; low_rating_share: Metric;
}; rating_distribution: { rating: number; count: number }[] };
export type TopicPeriodSummary = {
  topic_id: string; label: string; current_count: number; previous_count: number;
};
export type TopicSummary = {
  period: Period; current_sample_size: number; previous_sample_size: number;
  items: TopicPeriodSummary[];
};
export type TrendPoint = {
  date_from: string; date_to: string; topic_id: string | null; topic_label: string | null;
  volume: number; average_rating: number | null; sample_size: number;
};
export type Issue = {
  topic_id: string; label: string;
  current: { volume: number; low_rated: number; low_share: number; sample_size: number };
  previous: { volume: number; low_rated: number; low_share: number; sample_size: number };
  delta_percentage_points: number;
  top_products: { product_id: string; product_title: string; volume: number; low_rated: number; sample_size: number }[];
};
export type ProductTopicSummary = { topic_id: string; label: string; volume: number; sample_size: number };
export type ProductSummary = {
  product_id: string; product_title: string; volume: number; previous_volume: number;
  delta_volume: number; change_percent: number | null; average_rating: number | null;
  low_rated: number; low_rating_share: number; top_topics: ProductTopicSummary[]; sample_size: number;
};
export type ProductGalleryPhoto = { src: string; thumb: string };
export type MatchedTopic = { topic_id: string; label: string; rule_id: string; matched_term: string };
export type Feedback = {
  id: string; source: string; product_id: string; product_title: string; rating: number;
  title: string; text: string; created_at_ms: number; created_at: string; verified: boolean;
  helpful_votes: number; matched_topics: MatchedTopic[];
};
export type Page<T> = { items: T[]; page: number; page_size: number; pages: number; total: number };
export type CustomerProfile = {
  profile_ref: string; recorded_rating_events: number; latest_history_timestamp_ms: number;
  rating_counts: Record<'1' | '2' | '3' | '4' | '5', number>; recommendations_available: boolean;
};
export type CustomerProfilePage = Page<CustomerProfile> & { population_total: number };
export type CustomerRatingHistoryItem = {
  product_id: string; product_title: string; rating: number; timestamp_ms: number;
};
export type CustomerRatingHistoryPage = Page<CustomerRatingHistoryItem>;
export type VocOptions = {
  sources: string[]; topics: { id: string; label: string }[];
  products: { product_id: string; product_title: string }[]; assistant_available: boolean;
};
export type AssistantChartContext = {
  metric: 'volume' | 'rating'; interval: 'week' | 'month'; split_by_topic: boolean;
  insight_view: 'topic-frequency' | 'topic-change' | 'rating-distribution' | 'topic-products';
};
export type AssistantScreen = {
  page: Exclude<VocPage, 'login'>;
  filters: {
    date_from: string | null; date_to: string | null; source: 'amazon_review' | null;
    topic: string | null; product_id: string | null; rating: number[]; verified: boolean | null; q: string;
  };
  chart?: AssistantChartContext | null;
};
export type AssistantCitation = {
  id: string; kind: 'analytics' | 'review' | 'product' | 'graph'; label: string; source: string;
  product_id?: string; product_title?: string; review_ref?: string; rating?: number; date?: string;
  verified?: boolean; helpful_votes?: number; title?: string; excerpt?: string; truncated?: boolean;
  sample_size?: number; period?: { date_from: string; date_to: string }; details?: Record<string, unknown>;
};
export type AssistantNavigation = {
  page: Exclude<VocPage, 'login'>; product_id?: string; topic_id?: string; rating?: number;
};
export type AssistantChart = {
  title: string; script: string; data: Record<string, unknown>; evidence_id: string;
};
export type AssistantReply = {
  answer: string; answer_kind: 'answer' | 'clarification' | 'cannot_answer';
  citations: AssistantCitation[]; navigation: AssistantNavigation | null;
  date_filter: { date_from: string; date_to: string } | null; chart: AssistantChart | null;
};
export type VocQueryResult<T> = Page<T> & { period: Period };
export type IssuePage = VocQueryResult<Issue> & { minimum_count: number };
export type ProductRatingCount = { rating: number; count: number };
export type ProductTopicCount = { topic_id: string; label: string; volume: number };
export type ProductInvestigationSummary = {
  product_id: string; product_title: string; period: { date_from: string; date_to: string };
  volume: number; rating_counts: ProductRatingCount[]; topic_counts: ProductTopicCount[];
};
export type PreferenceRecommendationProvenance = {
  source_name: string; source_sha256: string; run19_report_sha256: string;
  run_id: 'run-19'; model_id: 'KG+GNN'; model_sha256: string;
};
export type PreferenceRatingModelProvenance = {
  model_id: 'rating_lstm'; training_run_id: string; loss: 'MSE'; checkpoint_sha256: string;
  seed: number; epoch: number; selection_metric: 'validation_rmse'; selection_value: number;
};
export type PreferenceHistoryProvenance = {
  source_name: string; source_sha256: string; history_sha256: string; model_context_sha256: string;
  event_count: number; events_used: number; latest_history_timestamp_ms: number;
};
type PreferencePredictionBase = {
  rank: number; product_id: string; product_title: string; voc_coverage: 'covered' | 'no_coverage';
};
export type AvailablePreferencePrediction = PreferencePredictionBase & {
  status: 'available'; estimated_rating: number;
};
export type UnavailablePreferencePrediction = PreferencePredictionBase & {
  status: 'unavailable'; estimated_rating: null;
  unavailable_reason: 'unsupported_shopper' | 'unsupported_product';
};
export type PreferencePrediction = AvailablePreferencePrediction | UnavailablePreferencePrediction;
export type RecommendationPreferences = {
  schema_version: 1; generated_at_utc: string; prediction_timestamp_ms: number; disclaimer: string;
  recommendation_provenance: PreferenceRecommendationProvenance;
  rating_model_provenance: PreferenceRatingModelProvenance;
  history_provenance: PreferenceHistoryProvenance;
  supported_product_count: number; unsupported_product_count: number;
  predictions: PreferencePrediction[];
};

export function lowRatingFilters(filters: VocFilters): number[] {
  return filters.rating.length ? filters.rating.filter(rating => rating <= 2) : [1, 2];
}

export const emptyFilters: VocFilters = {
  date_from: '', date_to: '', source: '', topic: '', product_id: '', rating: [], verified: null, q: '',
};

export function readVocAddress(search = location.search): VocAddress {
  const params = new URLSearchParams(search);
  const view = params.get('view');
  const pageValue = params.get('voc_page');
  const page: VocPage = view === 'voc-login' ? 'login'
    : pageValue === 'preferences' || pageValue === 'shoppers' ? 'shoppers'
      : pageValue === 'shopper' ? 'shopper'
        : pageValue === 'issue' || pageValue === 'explorer' || pageValue === 'product'
          ? pageValue : 'overview';
  const returnValue = params.get('voc_return_page');
  const returnPage = returnValue === 'preferences' ? 'shoppers'
    : returnValue === 'issue' || returnValue === 'explorer' || returnValue === 'overview'
      || returnValue === 'product' || returnValue === 'shoppers' || returnValue === 'shopper'
      ? returnValue : undefined;
  const returnTopic = params.get('voc_return_topic');
  const profileValue = params.get('voc_profile');
  const profileRef = profileValue && /^[a-f0-9]{16}$/i.test(profileValue)
    && (page === 'shopper' || (page === 'login' && returnPage === 'shopper'))
    ? profileValue.toLowerCase() : undefined;
  return {
    page,
    ...(page === 'login' && returnPage ? { returnPage } : {}),
    ...(profileRef ? { profileRef } : {}),
    ...(page === 'issue' && returnTopic !== null ? { returnTopic } : {}),
    filters: {
      date_from: params.get('date_from') || '', date_to: params.get('date_to') || '',
      source: params.get('source') === 'amazon_review' ? 'amazon_review' : '',
      topic: params.get('topic') || '', product_id: params.get('product_id') || '',
      rating: [...new Set(params.getAll('rating').map(Number).filter(value => Number.isInteger(value) && value >= 1 && value <= 5))].sort(),
      verified: params.get('verified') === 'true' ? true : params.get('verified') === 'false' ? false : null,
      q: params.get('voc_q') || '',
    },
  };
}

export function writeVocAddress(page: VocPage, filters: VocFilters, replace = false,
                                returnPage?: Exclude<VocPage, 'login'>, profileRef?: string,
                                returnTopic?: string) {
  const params = new URLSearchParams();
  params.set('view', page === 'login' ? 'voc-login' : 'voc');
  if (page !== 'login') params.set('voc_page', page);
  if (page === 'issue' && returnTopic !== undefined) params.set('voc_return_topic', returnTopic);
  else if (returnPage) params.set('voc_return_page', returnPage);
  if (profileRef && /^[a-f0-9]{16}$/i.test(profileRef)
      && (page === 'shopper' || (page === 'login' && returnPage === 'shopper'))) {
    params.set('voc_profile', profileRef.toLowerCase());
  }
  if (page !== 'login' || returnPage) {
    if (filters.date_from) params.set('date_from', filters.date_from);
    if (filters.date_to) params.set('date_to', filters.date_to);
    if (filters.source) params.set('source', filters.source);
    if (filters.topic) params.set('topic', filters.topic);
    if (filters.product_id) params.set('product_id', filters.product_id);
    for (const rating of filters.rating) params.append('rating', String(rating));
    if (filters.verified !== null) params.set('verified', String(filters.verified));
    if (filters.q.trim()) params.set('voc_q', filters.q.trim());
  }
  const address = `${location.pathname}?${params.toString()}`;
  if (replace) history.replaceState(null, '', address);
  else history.pushState(null, '', address);
  window.dispatchEvent(new PopStateEvent('popstate'));
}

export function vocQuery(filters: VocFilters, options: Record<string, string | number | undefined> = {}) {
  const params = new URLSearchParams();
  if (filters.date_from) params.set('date_from', filters.date_from);
  if (filters.date_to) params.set('date_to', filters.date_to);
  if (filters.source) params.set('source', filters.source);
  if (filters.topic) params.set('topic', filters.topic);
  if (filters.product_id) params.set('product_id', filters.product_id);
  for (const rating of filters.rating) params.append('rating', String(rating));
  if (filters.verified !== null) params.set('verified', String(filters.verified));
  if (filters.q.trim()) params.set('q', filters.q.trim());
  for (const [key, value] of Object.entries(options)) {
    if (value !== undefined) params.set(key, String(value));
  }
  return params.toString();
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, { credentials: 'same-origin', ...options });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = typeof payload?.detail === 'string' ? payload.detail : `VOC request failed (${response.status}).`;
    throw new Error(detail);
  }
  return payload as T;
}

export function getVocSession() {
  return request<{ is_staff: boolean }>('/api/voc/session', { cache: 'no-store' });
}

export function loginVoc(password: string) {
  return request<{ is_staff: boolean }>('/api/voc/login', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ password }),
  });
}

export function logoutVoc() {
  return request<{ is_staff: boolean }>('/api/voc/logout', { method: 'POST' });
}

export function getVocOptions() {
  return request<VocOptions>('/api/voc/options', { cache: 'no-store' });
}

export function askVoc(question: string, screen: AssistantScreen) {
  return request<AssistantReply>('/api/voc/assistant', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, screen }), cache: 'no-store',
  });
}

export function getOverview(filters: VocFilters) {
  return request<Overview>(`/api/voc/overview?${vocQuery(filters)}`, { cache: 'no-store' });
}

export function getTopicSummary(filters: VocFilters) {
  return request<TopicSummary>(`/api/voc/topic-summary?${vocQuery(filters)}`, { cache: 'no-store' });
}

export function getTrend(filters: VocFilters, interval: 'week' | 'month', split: boolean) {
  return request<{ interval: string; split_by: string | null; sample_size: number; period: Period; items: TrendPoint[] }>(
    `/api/voc/trend?${vocQuery(filters, { interval, split_by: split ? 'topic' : undefined })}`,
    { cache: 'no-store' },
  );
}

export function getIssues(filters: VocFilters, pageSize = 25) {
  return request<IssuePage>(`/api/voc/issues?${vocQuery(filters, { page_size: pageSize })}`, { cache: 'no-store' });
}

export function getProducts(filters: VocFilters, page = 1, pageSize = 25) {
  return request<VocQueryResult<ProductSummary>>(
    `/api/voc/products?${vocQuery(filters, { page, page_size: pageSize })}`, { cache: 'no-store' },
  );
}

export function getProductGallery(productId: string) {
  return request<ProductGalleryPhoto[]>(`/api/photo-gallery/${encodeURIComponent(productId)}`, { cache: 'no-store' });
}

export function getProductPhotoLink(productId: string) {
  const params = new URLSearchParams([['id', productId]]);
  return request<Record<string, string | null>>(`/api/photo-links?${params}`, { cache: 'no-store' });
}

export function getRecommendationPreferences() {
  return request<RecommendationPreferences>('/api/voc/recommendation-preferences', { cache: 'no-store' });
}

export function getCustomerProfiles(page = 1, pageSize = 50, search = '') {
  const params = new URLSearchParams({ page: String(page), page_size: String(pageSize) });
  if (search.trim()) params.set('search', search.trim());
  return request<CustomerProfilePage>(`/api/voc/customers?${params}`, { cache: 'no-store' });
}

export function getCustomerProfile(profileRef: string) {
  return request<CustomerProfile>(`/api/voc/customers/${encodeURIComponent(profileRef)}`, { cache: 'no-store' });
}

export function getCustomerRatingHistory(profileRef: string, page = 1, pageSize = 50) {
  const params = new URLSearchParams({ page: String(page), page_size: String(pageSize) });
  return request<CustomerRatingHistoryPage>(
    `/api/voc/customers/${encodeURIComponent(profileRef)}/rating-history?${params}`, { cache: 'no-store' },
  );
}

export function getSupportedCustomerProfile() {
  return request<CustomerProfile>('/api/voc/customers/recommendation-supported', { cache: 'no-store' });
}

export function getGeneratedCustomerRecommendations(profileRef: string) {
  return request<RecommendationPreferences>(
    `/api/voc/customers/${encodeURIComponent(profileRef)}/recommendation-preferences`, { cache: 'no-store' },
  );
}

export function getProductInvestigation(productId: string, filters: VocFilters) {
  const params = new URLSearchParams();
  if (filters.date_from) params.set('date_from', filters.date_from);
  if (filters.date_to) params.set('date_to', filters.date_to);
  if (filters.source) params.set('source', filters.source);
  const query = params.toString();
  const suffix = query ? `?${query}` : '';
  return request<ProductInvestigationSummary>(
    `/api/voc/products/${encodeURIComponent(productId)}/investigation${suffix}`, { cache: 'no-store' },
  );
}

export function getFeedback(filters: VocFilters, page = 1, pageSize = 25, sort: 'date' | 'helpfulness' = 'date') {
  return request<VocQueryResult<Feedback>>(
    `/api/voc/feedback?${vocQuery(filters, { page, page_size: pageSize, sort })}`, { cache: 'no-store' },
  );
}
