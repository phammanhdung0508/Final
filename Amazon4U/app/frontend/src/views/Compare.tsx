import type { ReactNode } from 'react';
import { money, pickups, specs, withinBudget } from '../api';
import type { Compare as CompareData, Store } from '../api';
import { AddToCart, Photo, Quote, SpecValue } from '../components/parts';

type Props = { store: Store; value: CompareData; onlyDifferences: boolean; setOnlyDifferences: (value: boolean) => void };

export function Compare({ store, value, onlyDifferences, setOnlyDifferences }: Props) {
  const budget = store.state.filters.budget;
  const cells = (render: (item: CompareData['items'][number], index: number) => ReactNode) =>
    value.items.map((item, index) => <td key={item.parent_asin}>{render(item, index)}</td>);
  const shown = specs.filter(([spec]) => !onlyDifferences || new Set(value.items.map(i => String(i.specs[spec] ?? 'Not listed'))).size > 1);
  return <>
    <section className="in-short"><h2>In short</h2>{value.summary.map(line => <p key={line}>{line}</p>)}</section>
    <label className="switch"><input type="checkbox" checked={onlyDifferences} onChange={e => setOnlyDifferences(e.target.checked)} />
      <span className="track" aria-hidden="true" /> Show only differences</label>
    <div className="table" role="region" aria-label="Guitar comparison table" tabIndex={0}><table><thead><tr><th><span className="sr-only">Guitar</span></th>
      {value.items.map(item => <th key={item.parent_asin}>
        <button className="link" onClick={() => store.productPage(item)}>{item.name}</button>
        <Photo item={item} size="small" /></th>)}</tr></thead>
    <tbody>
      <tr><th>Review excerpt</th>{cells(item => item.quote ? <Quote item={item} store={store} /> : 'No matching excerpt')}</tr>
      <tr><th>Sound</th>{cells(item => item.sound_line)}</tr>
      <tr className="rule"><th>Guitar price</th>{cells(item => money(item.price))}</tr>
      {value.items[0].setup.map((part, index) => <tr key={part.part}><th>{part.part}</th>
        {cells(item => {
          const entry = item.setup[index];
          return entry.included ? 'Included with the guitar' : `${entry.name} · ${money(entry.price)}`;
        })}</tr>)}
      <tr className="total"><th>Setup total</th>{cells(item => <><strong>{money(item.setup_total)}</strong>
        {budget !== null && <><br />{withinBudget(item, budget)
          ? `Within ${money(budget)}` : `Over by ${money(item.setup_total - budget)}`}</>}</>)}</tr>
      <tr><th>Pickups</th>{cells(item => pickups[item.pickup])}</tr>
      {shown.map(([spec, plain]) => <tr key={spec}><th>{plain}</th>{cells(item => <SpecValue item={item} name={spec} />)}</tr>)}
      <tr><th><span className="sr-only">Demo cart</span></th>{cells(item => <AddToCart item={item} store={store} />)}</tr>
    </tbody></table></div>
  </>;
}
