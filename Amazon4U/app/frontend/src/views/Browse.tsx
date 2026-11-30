import { useEffect, useState } from 'react';
import { blank, money, request } from '../api';
import type { ArchiveDetail, ArchiveItem, ArchivePage, Store } from '../api';
import { Photo } from '../components/parts';
import { ProductGallery } from '../components/ProductGallery';
import { ProductReviews } from './ProductReviews';

function useArchiveRequest<T>(path: string) {
  const [response, setResponse] = useState<{ path: string; data?: T }>();
  useEffect(() => {
    let active = true;
    request<T>(path).then(data => { if (active) setResponse({ path, data }); })
      .catch(() => { if (active) setResponse({ path }); });
    return () => { active = false; };
  }, [path]);
  const current = response?.path === path ? response : undefined;
  return { data: current?.data, loading: !current, error: Boolean(current && !current.data), lastData: response?.data };
}

function ListingPrice({ item }: { item: ArchiveItem }) {
  return item.price === null ? <p className="small">Price not listed</p>
    : <p className="price">{money(item.price)}</p>;
}

export function Browse({ store, showIntro }: { store: Store; showIntro: boolean }) {
  const { q, category, catalogPage } = store.state;
  const params = new URLSearchParams({ q, category, page: String(catalogPage) });
  const { data, lastData, loading, error } = useArchiveRequest<ArchivePage>(`/api/archive?${params}`);
  const categories = lastData?.categories ?? [];
  const formatter = new Intl.NumberFormat('en-US');

  function choosePage(page: number) {
    store.go('browse', { catalogPage: page });
    requestAnimationFrame(() => {
      const results = document.getElementById('catalog-results');
      results?.focus({ preventScroll: true });
      results?.scrollIntoView({ block: 'start' });
    });
  }

  return <>
    {showIntro && <div className="browse-intro">
      <h1>Musical instruments</h1>
      <section className="banner">
        <div><h2>Choosing an electric guitar?</h2><p>Set a budget for the guitar, amp, and cable.</p></div>
        <button className="brick" onClick={() => store.go('needs', { filters: blank, ids: [] })}>Help me choose</button>
      </section>
    </div>}
    <section aria-labelledby="catalog-results">
      <div className="catalog-controls">
        <div>
          <h2 id="catalog-results" tabIndex={-1}>{q ? `Search results for "${q}"` : 'Browse listings · not ranked, sorted by listing ID'}</h2>
          {data && <p className="small" role="status">{formatter.format(data.total)} {data.total === 1 ? 'listing' : 'listings'}</p>}
        </div>
        <div className="catalog-category">
          <label htmlFor="catalog-category">Category</label>
          <select id="catalog-category" value={category} onChange={e => store.go('browse', { category: e.target.value, catalogPage: 1 })}>
            <option value="">All categories</option>
            {categories.map(option => <option key={option}>{option}</option>)}
          </select>
        </div>
        {(q || category) && <button className="link" onClick={() => store.go('browse', { q: '', category: '', catalogPage: 1 })}>Clear search and filters</button>}
      </div>
      {loading && <p role="status">Loading listings…</p>}
      {error && <p role="alert">Couldn't load the catalog. Check that the demo is running and try again.</p>}
      {data?.total === 0 && <p>No listings match. Try different search words or another category.</p>}
      {data && <div className="grid">{data.items.map(item =>
        <article className="card tile archive-card" key={item.id} data-asin={item.id}>
          <Photo item={{name:item.title, photo:item.photo}} size="medium" />
          <p className="small archive-category">{item.category}</p>
          <h3><button className="link" onClick={() => store.go(item.guided ? 'product' : 'listing', { product: item.id })}>
            {item.title}
          </button></h3>
          <ListingPrice item={item} />
        </article>)}</div>}
      {data && data.pages > 1 && <nav className="catalog-pages" aria-label="Catalog pages">
        <button disabled={data.page === 1} onClick={() => choosePage(data.page - 1)}>Previous page</button>
        <span>Page {formatter.format(data.page)} of {formatter.format(data.pages)}</span>
        <button disabled={data.page === data.pages} onClick={() => choosePage(data.page + 1)}>Next page</button>
      </nav>}
    </section>
  </>;
}

export function ArchivedListing({ store, id }: { store: Store; id: string }) {
  const { data, error } = useArchiveRequest<ArchiveDetail>(`/api/archive/${encodeURIComponent(id)}`);
  if (error) return <p role="alert">Couldn't open this archived listing.</p>;
  if (!data) return <p role="status">Loading listing…</p>;
  const specs = Object.entries(data.specs).filter(([, value]) =>
    (typeof value === 'string' && value.trim()) || typeof value === 'number');
  return <>
    <div className="product-top">
      <ProductGallery key={data.id} id={data.id} name={data.title} photo={data.photo} />
      <div className="product-summary"><p className="small">{data.categoryPath.slice(1).join(' › ') || data.category}</p>
        <h1>{data.title}</h1><ListingPrice item={data} /></div>
      <div className="note-tag"><p>Only guitars in the guitar guide can go in the demo cart.</p></div>
    </div>
    <section aria-labelledby="archive-specs">
      <h2 className="section-title" id="archive-specs">Specs</h2>
      {specs.length > 0 ? <table className="specs"><tbody>{specs.map(([name, value]) =>
        <tr key={name}><th scope="row">{name}</th><td>{String(value)}</td></tr>)}</tbody></table>
        : <p>No specs listed.</p>}
    </section>
    {data.description.length > 0 && <section className="prose">
      <h2 className="section-title">Description</h2>
      {data.description.map((text, index) => <p key={index}>{text}</p>)}
    </section>}
    {data.features.length > 0 && <section className="prose">
      <h2 className="section-title">Features</h2>
      <ul>{data.features.map((text, index) => <li key={index}>{text}</li>)}</ul>
    </section>}
    <ProductReviews key={data.id} listingId={data.id} histogram={data.histogram} source="archive" />
  </>;
}
