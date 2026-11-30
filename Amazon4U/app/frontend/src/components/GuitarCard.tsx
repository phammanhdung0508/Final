import { money, withinBudget, label } from '../api';
import type { Guitar, Store } from '../api';
import { AddToCart, CompareToggle, Photo, Quote } from './parts';

export type Variant = 'tile' | 'feature' | 'row';

function Facts({ item, store, showBudget }: { item: Guitar; store: Store; showBudget: boolean }) {
  const budget = store.state.filters.budget;
  return <>
    {item.fails && <p className="warning">Does not match: {label[item.fails]}</p>}
    <p className="total"><strong>Total to start playing: {money(item.setup_total)}</strong>
      {showBudget && budget !== null && <span className={withinBudget(item, budget) ? 'ok' : 'warning'}>
        {' · '}{withinBudget(item, budget) ? `Within ${money(budget)}` : `Over by ${money(item.setup_total - budget)}`}</span>}</p>
    <p>Sound: {item.sound_line}</p>
    {item.unsure === 1 && <p>The listing may include a cable. Check before buying.</p>}
    <Quote item={item} store={store} />
  </>;
}

export function GuitarCard({ item, store, variant, rank, showBudget = false }:
  { item: Guitar; store: Store; variant: Variant; rank?: number; showBudget?: boolean }) {
  const name = <h3><button className="link" onClick={() => store.productPage(item)}>{item.name}</button></h3>;
  const price = <p className="price">{money(item.price)}<small> 2023 listing price</small></p>;
  const actions = <div className="actions"><CompareToggle item={item} store={store} /><AddToCart item={item} store={store} /></div>;
  if (variant === 'tile') {
    return <article className="card tile" data-asin={item.parent_asin}>
      <Photo item={item} size="medium" />{name}{price}
      <p>Sound: {item.sound_line}</p>{actions}
    </article>;
  }
  if (variant === 'feature') {
    return <article className="card feature" data-asin={item.parent_asin}>
      <Photo item={item} size="large" />
      <div className="body">
        <span className="rank">{rank}</span>{name}{price}{actions}
      </div>
      <div className="note-tag"><h4>Fit at a glance</h4>
        <Facts item={item} store={store} showBudget={showBudget} />
      </div>
    </article>;
  }
  return <article className="card row" data-asin={item.parent_asin}>
    <span className="rank">{rank}</span>
    <Photo item={item} size="small" />
    <div className="body">{name}<Facts item={item} store={store} showBudget={showBudget} /></div>
    <div className="side">{price}{actions}</div>
  </article>;
}
