import { money, pickups, specs } from '../api';
import type { Guitar, ReviewPage, Store } from '../api';
import { AddToCart, Photo, SpecValue } from '../components/parts';

type SetStars = (stars: string) => void;
type Props = { store: Store; product: Guitar; reviews?: ReviewPage; stars: string; setStars: SetStars; moreReviews: () => void };

function Histogram({ histogram, stars, setStars }: { histogram: Record<string, number>; stars: string; setStars: SetStars }) {
  const total = [5, 4, 3, 2, 1].reduce((sum, n) => sum + (histogram[n] || 0), 0);
  return <div className="histogram" role="group" aria-label="Filter reviews by stars">
    {[5, 4, 3, 2, 1].map(n => {
      const count = histogram[n] || 0;
      const percent = total ? (count / total) * 100 : 0;
      const on = stars === String(n);
      return <button key={n} className="bar-row" aria-pressed={on} onClick={() => setStars(on ? '' : String(n))}>
        <span>{n} {n === 1 ? 'star' : 'stars'}</span>
        <span className="bar" aria-hidden="true"><span style={{ width: `${percent}%` }} /></span>
        <span>{percent.toFixed(1)}% ({count})</span>
      </button>;
    })}
  </div>;
}

export function Product({ store, product, reviews, stars, setStars, moreReviews }: Props) {
  return <>
    <div className="product-top">
      <Photo item={product} size="large" />
      <div>
        <h1 className="big">{product.name}</h1>
        <p className="price big-price">{money(product.price)}<small> 2023 listing price</small></p>
        <p>{product.sound_line}</p>
        <div className="actions"><AddToCart item={product} store={store} /></div>
      </div>
      <div className="note-tag"><h4>Why it fits you</h4>
        <p><strong>Total to start playing: {money(product.setup_total)}</strong></p><p>{product.sound_line}</p></div>
    </div>
    {product.description.length > 0 && <h2 className="section-title">About this guitar</h2>}
    {product.description.map((part, i) => <p key={i} className="prose">{part}</p>)}
    <h2 className="section-title">Video</h2>
    <p className="no-video">No video for this guitar</p>
    <h2 className="section-title">Specs</h2>
    <table className="specs"><tbody>
      {specs.map(([spec, plain]) => <tr key={spec}><th>{plain}</th><td><SpecValue item={product} name={spec} /></td></tr>)}
      <tr><th>Pickups</th><td>{pickups[product.pickup]}</td></tr>
    </tbody></table>
    <h2 className="section-title">Buyer reviews</h2>
    <p className="small">Archived written reviews. Reviews may cover other variants.</p>
    {product.histogram && <Histogram histogram={product.histogram} stars={stars} setStars={setStars} />}
    {stars && <button className="link" onClick={() => setStars('')}>Show all ratings</button>}
    {reviews?.items.map(r => <article className="review" key={r.id}><strong>{r.stars} stars · {r.title}</strong><p>{r.body}</p></article>)}
    {reviews?.next != null && <button onClick={moreReviews}>More reviews</button>}
  </>;
}
