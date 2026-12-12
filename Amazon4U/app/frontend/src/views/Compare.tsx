import { money } from '../api';
import type { Compare as CompareData, Store } from '../api';
import { Photo } from '../components/parts';

type Props = { store: Store; value: CompareData; onlyDifferences: boolean; setOnlyDifferences: (value: boolean) => void };

const NOT_LISTED = 'Not listed';

export function Compare({ store, value, onlyDifferences, setOnlyDifferences }: Props) {
  const { items } = value;
  const shown = value.rows.filter(row => !onlyDifferences || new Set(items.map(item => item.specs[row] ?? NOT_LISTED)).size > 1);
  return <>
    <section className="in-short"><h2>In short</h2>{value.summary.map(line => <p key={line}>{line}</p>)}</section>
    <label className="switch"><input type="checkbox" checked={onlyDifferences} onChange={e => setOnlyDifferences(e.target.checked)} />
      <span className="track" aria-hidden="true" /> Show only differences</label>
    <div className="table" role="region" aria-label="Product comparison table" tabIndex={0}><table><thead><tr>
      <th><span className="sr-only">Product</span></th>
      {items.map(item => <th key={item.id}>
        <button className="link" onClick={() => store.go(item.guided ? 'product' : 'listing', { product: item.id })}>{item.name}</button>
        <Photo item={{ name: item.title, photo: item.photo }} size="small" /></th>)}</tr></thead>
    <tbody>
      <tr><th>Category</th>{items.map(item => <td key={item.id}>{item.category}</td>)}</tr>
      <tr className="rule"><th>Listed price</th>{items.map(item => <td key={item.id}>{item.price === null ? NOT_LISTED : money(item.price)}</td>)}</tr>
      <tr><th>Archived reviews</th>{items.map(item => <td key={item.id}>{item.reviews.toLocaleString('en-US')}</td>)}</tr>
      {shown.map(row => <tr key={row}><th>{row}</th>{items.map(item => <td key={item.id}>{item.specs[row] ?? NOT_LISTED}</td>)}</tr>)}
      <tr><th><span className="sr-only">Remove</span></th>{items.map(item => <td key={item.id}>
        <button className="link" onClick={() => store.select(item.id)}>Remove from compare</button></td>)}</tr>
    </tbody></table></div>
  </>;
}
