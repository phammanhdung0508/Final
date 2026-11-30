import { money } from '../api';
import type { Cart as CartData, Guitar } from '../api';

type Props = { cart: CartData; quantity: (item: Guitar, delta: -1 | 0 | 1) => void };

export function Cart({ cart, quantity }: Props) {
  return <>
    <h1 className="big">Demo cart</h1>
    {cart.expired && <p role="status">We couldn't restore your previous cart.</p>}
    <div className="cart-layout">
      <div className="cart-items">
        {!cart.items.length && <p className="cart-empty">Your demo cart is empty.</p>}
        {cart.items.map(item => <article className="cart-line" key={item.parent_asin}>
          <h2>{item.name}</h2><p>{money(item.price)} · Quantity {item.quantity}</p>
          <div className="actions">
            <button onClick={() => quantity(item, 1)}>Increase quantity</button>
            <button onClick={() => quantity(item, -1)}>Decrease quantity</button>
            <button className="link" onClick={() => quantity(item, 0)}>Remove</button>
          </div>
        </article>)}
      </div>
      <p className="note-tag">This cart doesn't place orders or take payments.</p>
    </div>
  </>;
}
