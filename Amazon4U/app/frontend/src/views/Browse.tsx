import { blank } from '../api';
import type { Guitar, Store } from '../api';
import { GuitarCard } from '../components/GuitarCard';

export function Browse({ store, items }: { store: Store; items: Guitar[] }) {
  return <>
    <h1>Electric guitars</h1>
    <section className="banner">
      <div><h2>Not sure which guitar fits you?</h2><p>Tell us what you need. Skip anything you are unsure about.</p></div>
      <button className="dark" onClick={() => store.go('needs', { filters: blank, ids: [] })}>Help me choose</button>
    </section>
    <h2 className="section-title">Browse guitars</h2>
    <div className="grid">{items.map(item => <GuitarCard key={item.parent_asin} item={item} store={store} variant="tile" />)}</div>
  </>;
}
