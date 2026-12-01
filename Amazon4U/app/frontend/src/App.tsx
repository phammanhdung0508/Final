import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { address, money, navigate, request } from './api';
import type { Address, Cart as CartData, Compare as CompareData, Guitar, Interpreted, Results, Store } from './api';
import { useAccount } from './account';
import { AccountMenu } from './components/AccountMenu';
import { CartIcon } from './components/parts';
import { Assistant } from './components/Assistant';
import { Account } from './views/Account';
import { ArchivedListing, Browse } from './views/Browse';
import { Cart } from './views/Cart';
import { Compare } from './views/Compare';
import { Needs } from './views/Needs';
import { Product } from './views/Product';
import { Shortlist } from './views/Shortlist';
import { StorefrontHome } from './views/StorefrontHome';

const budgetText = (budget: number | null) => (budget === null ? '' : String(budget / 100));
const steps: [string, string][] = [['needs', 'Your needs'], ['shortlist', 'Shortlist'], ['compare', 'Compare']];

export function App() {
  const [state, setState] = useState(address);
  const [draft, setDraft] = useState(state.filters);
  const [text, setText] = useState('');
  const [query, setQuery] = useState(state.q);
  const [budgetInput, setBudgetInput] = useState(budgetText(state.filters.budget));
  const [catalog, setCatalog] = useState<{ brands: string[]; assistant: boolean }>({ brands: [], assistant: false });
  const [result, setResult] = useState<Results>();
  const [comparison, setComparison] = useState<CompareData>();
  const [product, setProduct] = useState<Guitar>();
  const [cart, setCart] = useState<CartData>({ items: [], expired: false });
  const [added, setAdded] = useState<Guitar>();
  const [choices, setChoices] = useState<number[]>([]);
  const [unmatched, setUnmatched] = useState<string[]>([]);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [onlyDifferences, setOnlyDifferences] = useState(false);
  const [assistantOpen, setAssistantOpen] = useState(false);
  const assistantLauncher = useRef<HTMLButtonElement>(null);
  const assistantVisible = assistantOpen && catalog.assistant;
  useEffect(() => {
    if (assistantVisible) document.getElementById('assistant-heading')?.focus();
  }, [assistantVisible]);
  const [beforeCompare, setBeforeCompare] = useState<Address>();
  const account = useAccount();
  const refreshCart = () => request<CartData>('/api/cart').then(setCart);
  useEffect(() => {
    const onPop = () => {
      const next = address(); setState(next); setDraft(next.filters); setBudgetInput(budgetText(next.filters.budget)); setQuery(next.q);
    };
    window.addEventListener('popstate', onPop);
    request<typeof catalog>('/api/catalog?summary=true').then(setCatalog).catch(e => setError(e.message));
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
  function go(view: string, patch: Partial<Address> = {}) { navigate({ ...state, view, product: null, review: null, ...patch }); }
  function select(asin: string) {
    go(state.view, { ids: state.ids.includes(asin) ? state.ids.filter(id => id !== asin) : [...state.ids, asin].slice(0, 4) });
  }
  function productPage(item: Guitar, review?: number) {
    go('product', { product: item.parent_asin, review: review ? String(review) : null });
  }
  function submitFilters(event: FormEvent) {
    event.preventDefault();
    go('shortlist', { filters: { ...draft, budget: budgetInput ? Math.round(Number(budgetInput) * 100) : null }, ids: [] });
  }
  function submitSearch(event: FormEvent) {
    event.preventDefault();
    go('browse', { q: query.trim(), category: '', catalogPage: 1 });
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
      return true;
    } catch (e) { setError(String(e)); return false; }
  }
  function chooseBudget(amount: number) {
    setChoices([]);
    go('shortlist', { filters: { ...draft, budget: amount }, ids: [] });
  }
  const store: Store = { state, account, go, select, productPage, add: item => quantity(item, 1, true) };
  const step = steps.findIndex(([view]) => view === state.view);
  const cartCount = cart.items.reduce((n, i) => n + (i.quantity || 0), 0);
  const compareBar = <div className={`compare-bar${state.ids.length < 2 ? ' compare-bar-waiting' : ''}`}>
    <span>{state.ids.length === 0 ? 'Pick at least 2 guitars' : state.ids.length === 1 ? '1 selected. Pick one more.' : `${state.ids.length} selected`}</span>
    <button className="brick" disabled={state.ids.length < 2} onClick={() => go('compare')}>Compare {state.ids.length} guitars</button>
  </div>;
  const showBar = state.ids.length > 0 && ['browse', 'shortlist', 'product'].includes(state.view);
  const showStorefrontHome = state.view === 'browse' && !state.q && !state.category && state.catalogPage === 1;
  return <>
    {showStorefrontHome && <a className="sr-only storefront-skip" href="#shop-main">Skip to content</a>}
    <header className="top">
      <button className="logo" onClick={() => go('browse')}>Fretline</button>
      <form className="search" onSubmit={submitSearch}>
        <label htmlFor="catalog-search" className="sr-only">Search the catalog</label>
        <input id="catalog-search" type="search" maxLength={120} value={query} onChange={e => setQuery(e.target.value)}
          placeholder={showStorefrontHome ? 'Search instruments' : 'Search instruments, brands, or models'} />
        <button>Search</button>
      </form>
      <nav aria-label="Store">
        <button aria-current={state.view === 'browse' ? 'page' : undefined} onClick={() => go('browse')}>Browse</button>
        <button aria-current={step >= 0 ? 'page' : undefined} onClick={() => go('needs')}>Help me choose</button>
        <button aria-current={state.view === 'cart' ? 'page' : undefined} onClick={() => go('cart')}><CartIcon />Cart ({cartCount})</button>
        <button ref={assistantLauncher} className="assistant-launcher" aria-expanded={assistantOpen}
          aria-controls={assistantOpen ? 'shopping-assistant' : undefined}
          onClick={() => setAssistantOpen(open => !open)}>Ask the assistant</button>
        <AccountMenu account={account} active={state.view === 'account'} open={() => go('account')} />
      </nav>
    </header>
    {step >= 0 && <div className="steps"><div className="steps-inner">
      <span className="steps-name">Help me choose</span><span className="steps-note">Electric guitars · Not sponsored</span>
      <ol>{steps.map(([view, name], index) => <li key={view}>{index < step
        ? <button className="link" onClick={() => go(view)}>✓ {name}</button>
        : <span aria-current={index === step ? 'step' : undefined} className={index === step ? 'current' : ''}>{name}</span>}</li>)}</ol>
      <button className="link" onClick={() => go('browse')}>Exit Help me choose</button></div></div>}
    {assistantOpen && !catalog.assistant && <p id="shopping-assistant" className="assistant-offline" role="status">Assistant offline. Search and compare still work.</p>}
    <div className={assistantVisible ? 'shop-workspace shop-with-assistant' : 'shop-workspace'}>
      {assistantVisible && <Assistant state={state} revision={state.view === 'shortlist' && !loading ? result?.revision : undefined}
        close={() => { setAssistantOpen(false); assistantLauncher.current?.focus(); }} compare={ids => { setBeforeCompare(state); go('compare', {ids}); }}
        undo={() => { if (beforeCompare) navigate(beforeCompare); setBeforeCompare(undefined); }}
        openEvidence={item => go(item.view ?? 'product', {product:item.parent_asin,review:item.review_id ? String(item.review_id) : null})}
        applyFilters={patch => go('shortlist', {filters:{...state.filters,...patch},ids:[]})}
        add={async asin => {
          try { return await quantity(await request<Guitar>(`/api/products/${encodeURIComponent(asin)}`), 1, true); }
          catch { return false; }
        }} />}
    <main id="shop-main" tabIndex={-1} className={showStorefrontHome ? 'storefront-main' : undefined}>
      {showStorefrontHome && <StorefrontHome store={store} />}
      {state.view !== 'browse' && <button className="link back" onClick={() => history.back()}>← Back</button>}
      {error && <p role="alert">{error}</p>}
      {loading && <p role="status">Loading…</p>}
      {state.view === 'needs' && <Needs store={store} draft={draft} setDraft={setDraft} text={text} setText={setText}
        budgetInput={budgetInput} setBudgetInput={setBudgetInput} brands={catalog.brands} loading={loading} choices={choices}
        submitText={submitText} submitFilters={submitFilters} chooseBudget={chooseBudget} />}
      {state.view === 'shortlist' && <Shortlist store={store} result={result} loading={loading} youSaid={unmatched} compareBar={compareBar} />}
      {state.view === 'compare' && <><h1 className="big">Compare guitars</h1>{state.ids.length < 2 ? <p>Pick at least 2 guitars</p>
        : comparison && !loading && <Compare store={store} value={comparison}
          onlyDifferences={onlyDifferences} setOnlyDifferences={setOnlyDifferences} />}</>}
      {state.view === 'product' && product && product.parent_asin === state.product && !loading
        && <Product store={store} product={product} />}
      {state.view === 'account' && <Account store={store} />}
      {state.view === 'cart' && <Cart cart={cart} quantity={quantity} />}
      {state.view === 'listing' && (state.product ? <ArchivedListing store={store} id={state.product} /> : <p>No listing selected.</p>)}
      {!['needs', 'shortlist', 'compare', 'product', 'listing', 'cart', 'account'].includes(state.view)
        && <Browse store={store} showIntro={!showStorefrontHome} />}
      <details className="catalog-notes">
        <summary>About this catalog</summary>
        <p>Photos, prices, and specs come from the 2023 listings. Prices use USD for the demo because the source doesn't specify a currency.</p>
      </details>
    </main>
    </div>
    {showBar && state.view !== 'shortlist' && <div className="dock">{compareBar}</div>}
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
