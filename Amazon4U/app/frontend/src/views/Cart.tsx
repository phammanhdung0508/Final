import { CART_LIMIT, money } from '../api';
import type { Cart as CartData } from '../api';
import { Photo } from '../components/parts';

type Props = { cart: CartData; quantity: (id: string, delta: -1 | 0 | 1) => void };

export function Cart({ cart, quantity }: Props) {
  return <>
    <h1 className="big">Demo cart</h1>
    {cart.expired && <p role="status">We couldn't restore your previous cart.</p>}
    <div className="cart-layout">
      <div className="cart-items">
        {!cart.items.length && <p className="cart-empty">Your demo cart is empty.</p>}
        {cart.items.map(item => <article className="cart-line" key={item.parent_asin}>
          <Photo item={item} size="small" />
          <h2>{item.name}</h2><p>{item.price === null ? 'Price not listed' : money(item.price)} · Quantity {item.quantity}</p>
          <div className="actions">
            <button disabled={item.unavailable || item.quantity >= CART_LIMIT} onClick={() => quantity(item.parent_asin, 1)}>Increase quantity</button>
            <button disabled={item.unavailable} onClick={() => quantity(item.parent_asin, -1)}>Decrease quantity</button>
            <button className="link" onClick={() => quantity(item.parent_asin, 0)}>Remove</button>
          </div>
        </article>)}
      </div>
      <p className="note-tag">This cart doesn't place orders or take payments.</p>
    </div>
  </>;
}
