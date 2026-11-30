import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { address, blank, money, navigate, request } from './api';
import type { Address, Cart as CartData, Compare as CompareData, Guitar, Interpreted, Results, ReviewPage, Store } from './api';
import { CartIcon } from './components/parts';
import { Browse } from './views/Browse';
import { Cart } from './views/Cart';
import { Compare } from './views/Compare';
import { Needs } from './views/Needs';
import { Product } from './views/Product';
import { Shortlist } from './views/Shortlist';

const budgetText = (budget: number | null) => (budget === null ? '' : String(budget / 100));
const steps: [string, string][] = [['needs', 'Your needs'], ['shortlist', 'Shortlist'], ['compare', 'Compare']];

export function App() {
  const [state, setState] = useState(address);
  const [draft, setDraft] = useState(state.filters);
  const [text, setText] = useState('');
  const [query, setQuery] = useState('');
  const [budgetInput, setBudgetInput] = useState(budgetText(state.filters.budget));
  const [catalog, setCatalog] = useState<{ items: Guitar[]; brands: string[] }>({ items: [], brands: [] });
  const [result, setResult] = useState<Results>();
  const [comparison, setComparison] = useState<CompareData>();
  const [product, setProduct] = useState<Guitar>();
  const [reviews, setReviews] = useState<ReviewPage & { key: string }>();
  const [stars, setStars] = useState('');
  const [cart, setCart] = useState<CartData>({ items: [], expired: false });
  const [added, setAdded] = useState<Guitar>();
  const [choices, setChoices] = useState<number[]>([]);
  const [unmatched, setUnmatched] = useState<string[]>([]);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [onlyDifferences, setOnlyDifferences] = useState(false);
  const [offline, setOffline] = useState(false);
  const refreshCart = () => request<CartData>('/api/cart').then(setCart);
  useEffect(() => {
    const onPop = () => {
      const next = address(); setState(next); setDraft(next.filters); setBudgetInput(budgetText(next.filters.budget));
    };
    window.addEventListener('popstate', onPop);
    request<typeof catalog>('/api/catalog').then(setCatalog).catch(e => setError(e.message));
    refreshCart().catch(e => setError(e.message));
    return () => window.removeEventListener('popstate', onPop);
  }, []);
  useEffect(() => {
    let current = true;
    setError('');
    const f = state.filters;
    let pending: Promise<unknown> | undefined;
    if (state.view === 'shortlist') {
      setResult(undefined);
      pending = request<Results>('/api/search', f).then(value => { if (current) { setResult(value); setUnmatched(value.youSaid); } });
    }
    if (state.view === 'compare' && state.ids.length >= 2) {
      setComparison(undefined);
      pending = request<CompareData>('/api/compare', { ...f, ids: state.ids }).then(value => { if (current) setComparison(value); });
    }
    if (state.view === 'product' && state.product) {
      setProduct(undefined);
      pending = request<Guitar>(`/api/products/${encodeURIComponent(state.product)}`).then(value => { if (current) setProduct(value); });
    }
    setLoading(Boolean(pending));
    pending?.catch(e => { if (current) setError(e.message); }).finally(() => { if (current) setLoading(false); });
    return () => { current = false; };
  }, [state]);
  const reviewPath = (offset: number) => `/api/products/${encodeURIComponent(state.product || '')}/reviews?${new URLSearchParams({
    offset: String(offset), ...(stars ? { stars } : state.review ? { review_id: state.review } : {}) })}`;
  const reviewKey = reviewPath(0);
  const visibleReviews = reviews?.key === reviewKey ? reviews : undefined;
  useEffect(() => {
    let current = true;
    if (state.view === 'product' && state.product) {
      request<ReviewPage>(reviewKey).then(value => { if (current) setReviews({ ...value, key: reviewKey }); })
        .catch(e => { if (current) setError(e.message); });
    }
    return () => { current = false; };
  }, [state.view, state.product, reviewKey]);
  function moreReviews() {
    const offset = visibleReviews?.next;
    if (offset == null) return;
    request<ReviewPage>(reviewPath(offset)).then(value => setReviews(previous => previous?.key === reviewKey && previous.next === offset
      ? { key: reviewKey, items: [...previous.items, ...value.items], next: value.next } : previous)).catch(() => {});
  }
  function go(view: string, patch: Partial<Address> = {}) { navigate({ ...state, view, product: null, review: null, ...patch }); }
  function select(asin: string) {
    go(state.view, { ids: state.ids.includes(asin) ? state.ids.filter(id => id !== asin) : [...state.ids, asin].slice(0, 4) });
  }
  function productPage(item: Guitar, review?: number) {
    setStars('');
    go('product', { product: item.parent_asin, review: review ? String(review) : null });
  }
  function submitFilters(event: FormEvent) {
    event.preventDefault();
    go('shortlist', { filters: { ...draft, budget: budgetInput ? Math.round(Number(budgetInput) * 100) : null }, ids: [] });
  }
  function submitSearch(event: FormEvent) {
    event.preventDefault();
    go('shortlist', { filters: { ...blank, hand: 'any', model: query.trim() }, ids: [] });
  }
  async function submitText(event: FormEvent) {
    event.preventDefault(); setError(''); setLoading(true);
    try {
      const parsed = await request<Interpreted>('/api/interpret', { text });
      const filters = { ...parsed.filters, model: '', context: parsed.context };
      setChoices(parsed.budgetChoices); setUnmatched(parsed.youSaid); setDraft(filters); setBudgetInput(budgetText(filters.budget || null));
      if (!parsed.budgetChoices.length) go('shortlist', { filters, ids: [] });
    } catch (e) { setError(String(e)); } finally { setLoading(false); }
  }
  async function quantity(item: Guitar, delta: -1 | 0 | 1, announce = false) {
    try {
      const route = `/api/cart/${item.parent_asin}`;
      if (delta === 0) await request(route, { quantity: 0 }, 'PUT');
      else await request(route, { delta, action_id: crypto.randomUUID() }, 'PATCH');
      await refreshCart();
      if (announce) setAdded(item);
    } catch (e) { setError(String(e)); }
  }
  function chooseBudget(amount: number) {
    setChoices([]);
    go('shortlist', { filters: { ...draft, budget: amount }, ids: [] });
  }
  const store: Store = { state, go, select, productPage, add: item => quantity(item, 1, true) };
  const step = steps.findIndex(([view]) => view === state.view);
  const cartCount = cart.items.reduce((n, i) => n + (i.quantity || 0), 0);
  const compareBar = <div className="compare-bar"><span>{state.ids.length} selected</span>
    <button className="brick" disabled={state.ids.length < 2} onClick={() => go('compare')}>Compare {state.ids.length} guitars</button>
    {state.ids.length < 2 && <span>Pick at least 2 guitars</span>}</div>;
  const showBar = state.ids.length > 0 && ['browse', 'shortlist', 'product'].includes(state.view);
  return <>
    <header className="top">
      <button className="logo" onClick={() => go('browse')}>Fretline</button>
      <form className="search" onSubmit={submitSearch}>
        <label htmlFor="model-search" className="sr-only">Search by brand or model</label>
        <input id="model-search" required value={query} onChange={e => setQuery(e.target.value)} placeholder="Search by brand or model" />
        <button>Search</button>
      </form>
      <nav><button onClick={() => go('browse')}>Browse</button><button onClick={() => go('needs')}>Help me choose</button>
        <button onClick={() => go('cart')}><CartIcon />Cart ({cartCount})</button></nav>
    </header>
    {step >= 0 && <div className="steps"><div className="steps-inner">
      <span className="steps-name">Help me choose</span><span className="steps-note">Electric guitars · Not sponsored</span>
      <ol>{steps.map(([view, name], index) => <li key={view}>{index < step
        ? <button className="link" onClick={() => go(view)}>✓ {name}</button>
        : <span aria-current={index === step ? 'step' : undefined} className={index === step ? 'current' : ''}>{name}</span>}</li>)}</ol>
      <button className="link" onClick={() => go('browse')}>Exit Help me choose</button></div></div>}
    <main>
      {state.view !== 'browse' && <button className="link back" onClick={() => history.back()}>← Back</button>}
      {error && <p role="alert">{error}</p>}
      {loading && <p role="status">Loading…</p>}
      <p className="small">Archived amounts are shown as USD for this demo. The archive does not specify currency.</p>
      {state.view === 'needs' && <Needs store={store} draft={draft} setDraft={setDraft} text={text} setText={setText}
        budgetInput={budgetInput} setBudgetInput={setBudgetInput} brands={catalog.brands} loading={loading} choices={choices}
        submitText={submitText} submitFilters={submitFilters} chooseBudget={chooseBudget} />}
      {state.view === 'shortlist' && <div className="in-flow">{compareBar}</div>}
      {state.view === 'shortlist' && <Shortlist store={store} result={result} loading={loading} youSaid={unmatched} />}
      {state.view === 'compare' && <><h1 className="big">Compare guitars</h1>{state.ids.length < 2 ? <p>Pick at least 2 guitars</p>
        : comparison && !loading && <Compare store={store} value={comparison}
          onlyDifferences={onlyDifferences} setOnlyDifferences={setOnlyDifferences} />}</>}
      {state.view === 'product' && product && product.parent_asin === state.product && !loading
        && <Product store={store} product={product} reviews={visibleReviews} stars={stars} setStars={setStars} moreReviews={moreReviews} />}
      {state.view === 'cart' && <Cart cart={cart} quantity={quantity} />}
      {!['needs', 'shortlist', 'compare', 'product', 'cart'].includes(state.view) && <Browse store={store} items={catalog.items} />}
    </main>
    <div className="dock">
      {showBar && state.view !== 'shortlist' && compareBar}
      <div className="assistant">{offline && <span role="status">Assistant offline. You can still search, compare, and shop.</span>}
        <button className="brick pill-btn" onClick={() => setOffline(!offline)}>Ask the assistant</button></div>
    </div>
    {added && <div className="overlay"><section role="dialog" aria-modal="true" aria-label="Added to demo cart" className="dialog">
      <h2>Added to demo cart</h2><p>{added.name} · {money(added.price)}</p>
      <h3>What else you need to play</h3>
      {added.needed.map(i => <p key={i.name}>{i.name} · {money(i.price)}</p>)}
      {!added.needed.length && <p>This listing includes the amp and cable.</p>}
      {added.unsure === 1 && <p>The listing may include a cable. Check before buying.</p>}
      <div className="dialog-actions"><button className="link" onClick={() => setAdded(undefined)}>Keep shopping</button>
        <button className="brick" onClick={() => { setAdded(undefined); go('cart'); }}>View cart</button></div>
    </section></div>}
  </>;
}
