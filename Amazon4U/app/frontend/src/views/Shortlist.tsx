import type { ReactNode } from 'react';
import { label, money } from '../api';
import type { Filters, Guitar, Results, Store } from '../api';
import { GuitarCard } from '../components/GuitarCard';

type Props = { store: Store; result?: Results; loading: boolean; youSaid: string[]; compareBar: ReactNode };

const fix = (filters: Filters, key: string) => ({ ...filters, [key]: key === 'hand' ? 'any' : key === 'brand' ? '' : false });

function Tags({ store }: { store: Store }) {
  const { filters: f } = store.state;
  const without = (patch: Partial<Filters>) => store.go('shortlist', { filters: { ...f, ...patch } });
  return <p className="tags">
    {f.model && <button className="tag" aria-label="Remove model filter" onClick={() => without({ model: '' })}>
      Model: {f.model} ×</button>}
    {f.budget !== null && <span>{money(f.budget)} total</span>}
    <span>Hand: {f.hand}</span>
    {f.brand && <span>{f.brand}</span>}
    {f.sound && <span>{f.sound} preferred</span>}
    {f.goal && <button className="tag" aria-label="Remove goal tag" onClick={() => without({ goal: '' })}>{f.goal} ×</button>}
    {f.amp && <span>Amp included</span>}
    {f.cable && <span>Cable included</span>}
    <button className="link" onClick={() => store.go('needs')}>Edit filters</button>
  </p>;
}

function List({ items, store, ranked }: { items: Guitar[]; store: Store; ranked: boolean }) {
  return <div className="rows">{items.map((item, index) => <GuitarCard key={item.parent_asin} item={item} store={store} showBudget
    variant={ranked && index === 0 ? 'feature' : 'row'} rank={ranked ? index + 1 : undefined} />)}</div>;
}

export function Shortlist({ store, result, loading, youSaid, compareBar }: Props) {
  const { filters: f } = store.state;
  const budget = f.budget;
  const ranked = result?.items.filter(i => budget === null || i.setup_total <= budget || f.model) ?? [];
  const over = result?.items.filter(i => budget !== null && i.setup_total > budget) ?? [];
  const order = f.model ? 'Exact model matches, ranked by review count in the training data.'
    : budget === null ? 'Ranked by review count in the training data.'
    : 'Within-budget setups are ranked by review count in the training data.';
  return <>
    <h1 className="big">{f.model ? 'Model search' : 'Your shortlist'}</h1>
    <Tags store={store} />
    {youSaid.length > 0 && !f.model && <div className="said"><p><strong>You said:</strong> {youSaid.join(' · ')}</p></div>}
    {result && !loading && (result.matched === 0
      ? <section className="panel"><h2>No matching guitars</h2><p>Try changing a filter.</p>
        <div className="fixes">{result.fixes.map(([key, count], index) =>
          <button key={key} className={index === 0 ? 'brick' : ''} onClick={() => store.go('shortlist', { filters: fix(f, key), ids: [] })}>
            {key === 'hand' ? 'Any hand' : `Remove ${label[key]}`} · {count} guitars</button>)}</div>
        {store.state.ids.length > 0 && <div className="results-header">{compareBar}</div>}
      </section>
      : <>
        <div className="results-header">
          <div>
            {budget !== null && <h2 className="headline">
              {result.within ? `${result.within} setups fit ${money(budget)}` : `No setup fits ${money(budget)}`}</h2>}
            <p className="small">{order}</p>
          </div>
          {compareBar}
        </div>
        <List items={ranked} store={store} ranked />
        {!f.model && budget !== null && over.length > 0 && <><h2 className="section-title">Closest over {money(budget)}</h2>
          <List items={over} store={store} ranked={false} /></>}
      </>)}
    {result && !loading && result.close.length > 0 && <><h2 className="section-title">Close matches</h2>
      <List items={result.close} store={store} ranked={false} /></>}
    <p className="small">Setup totals add a demo amp or cable if the listing doesn't confirm one is included.</p>
  </>;
}
