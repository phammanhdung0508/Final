import { money, pickups, specs } from '../api';
import type { Guitar, Store } from '../api';
import { AddToCart, SpecValue } from '../components/parts';
import { ProductGallery } from '../components/ProductGallery';
import { ProductReviews } from './ProductReviews';

export function Product({ store, product }: { store: Store; product: Guitar }) {
  return <>
    <div className="product-top">
      <ProductGallery key={product.parent_asin} id={product.parent_asin} name={product.name} photo={product.photo} />
      <div className="product-summary">
        <h1 className="big">{product.name}</h1>
        <p className="price big-price">{money(product.price)}</p>
        <p>{product.sound_line}</p>
        <div className="actions"><AddToCart id={product.parent_asin} store={store} /></div>
      </div>
      <div className="note-tag"><h4>Setup total</h4>
        <p><strong>{money(product.setup_total)}</strong></p>
        <p>If the listing doesn't say an amp or cable is included, the total adds its demo price.</p></div>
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
    <ProductReviews key={`${product.parent_asin}:${store.state.review ?? ''}`} listingId={product.parent_asin}
      histogram={product.histogram} reviewId={store.state.review} />
  </>;
}
