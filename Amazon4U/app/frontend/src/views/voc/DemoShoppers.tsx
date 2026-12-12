import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { getCustomerProfiles } from './api';
import type { CustomerProfilePage, VocFilters, VocPage } from './api';
import { CustomerRatingSummary } from './CustomerRatingSummary';

type Props = {
  filters: VocFilters;
  onNavigate: (page: VocPage, filters?: VocFilters, replace?: boolean, profileRef?: string) => void;
};

const PAGE_SIZE = 50;

export function DemoShoppers({ filters, onNavigate }: Props) {
  const [data, setData] = useState<CustomerProfilePage>();
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState('');
  const [appliedSearch, setAppliedSearch] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError('');
    getCustomerProfiles(page, PAGE_SIZE, appliedSearch).then(value => {
      if (active) setData(value);
    }).catch(reason => {
      if (active) setError(reason instanceof Error ? reason.message : 'The user directory is unavailable.');
    }).finally(() => {
      if (active) setLoading(false);
    });
    return () => { active = false; };
  }, [page, appliedSearch]);

  function submitSearch(event: FormEvent) {
    event.preventDefault();
    setPage(1);
    setAppliedSearch(search.trim());
  }

  function clearSearch() {
    setSearch('');
    setAppliedSearch('');
    setPage(1);
  }

  return <>
    <div className="voc-page-heading">
      <div><p className="voc-eyebrow">Staff-only directory</p><h1>Customer list</h1>
        <p className="voc-muted">{data ? `${data.population_total.toLocaleString()} anonymous users` : 'Anonymous users'} represented in the Musical Instruments test cohort. These are historical benchmark users, not Fretline accounts or purchase records.</p></div>
      <button className="voc-primary" type="button" onClick={() => onNavigate('shopper', filters)}>
        Open example profile
      </button>
    </div>
    <section className="voc-panel" aria-label="Anonymous user directory">
      <div className="voc-panel-heading"><div><p className="voc-eyebrow">User directory</p>
        <h2>Anonymous users</h2></div>
        {data && <span className="voc-count">{data.total.toLocaleString()} matching users</span>}
      </div>
      <p className="voc-panel-note">The test split determines which anonymous users appear. Rating summaries and on-demand estimates use training history only; test ratings are not shown or used as model inputs.</p>
      <form className="voc-profile-search" role="search" onSubmit={submitSearch}>
        <label htmlFor="voc-profile-search">Anonymous user reference</label>
        <div><input id="voc-profile-search" type="search" inputMode="text" maxLength={16}
          autoComplete="off" spellCheck={false} pattern="[A-Fa-f0-9]{0,16}" aria-describedby="voc-profile-search-help"
          placeholder="Enter a generated reference" value={search} onChange={event => setSearch(event.target.value)} />
          <button className="voc-primary" type="submit">Search</button>
          {appliedSearch && <button className="voc-quiet-button" type="button" onClick={clearSearch}>Clear</button>}</div>
        <small id="voc-profile-search-help">References are generated for this directory and do not reveal source shopper IDs.</small>
      </form>
      {loading && <p className="voc-loading" role="status">Loading users…</p>}
      {error && <section className="voc-empty-panel" role="alert">
        <h2>User directory is unavailable</h2><p>{error}</p>
      </section>}
      {data && !error && data.items.length === 0 && <p className="voc-empty">No users match this reference.</p>}
      {data && !error && data.items.length > 0 && <div className="voc-profile-list">
        {data.items.map(profile => {
          return <article className="voc-profile-card" key={profile.profile_ref}>
            <div className="voc-profile-card-main">
              <div><p className="voc-eyebrow">Anonymous user</p>
                <h3>User {profile.profile_ref.toUpperCase()}</h3></div>
            </div>
            <p className="voc-profile-estimate-status">{profile.recommendations_available
              ? 'Saved estimates available' : 'Estimates generated when opened'}</p>
            <CustomerRatingSummary profile={profile} />
            <button className="voc-table-link" type="button"
              aria-label={`View customer details for user ${profile.profile_ref.toUpperCase()}`}
              onClick={() => onNavigate('shopper', filters, false, profile.profile_ref)}>
              View customer details
            </button>
          </article>;
        })}
      </div>}
      {data && data.pages > 1 && <nav className="voc-pagination" aria-label="User directory pages">
        <button className="voc-quiet-button" type="button" disabled={page <= 1 || loading}
          onClick={() => setPage(current => Math.max(1, current - 1))}>Previous</button>
        <span>Page {page} of {data.pages}</span>
        <button className="voc-quiet-button" type="button" disabled={page >= data.pages || loading}
          onClick={() => setPage(current => Math.min(data.pages, current + 1))}>Next</button>
      </nav>}
    </section>
  </>;
}
