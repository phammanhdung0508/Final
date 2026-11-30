import { money } from '../api';
import type { Cart as CartData, Guitar } from '../api';

type Props = { cart: CartData; quantity: (item: Guitar, delta: -1 | 0 | 1) => void };

export function Cart({ cart, quantity }: Props) {
  return <>
    <h1 className="big">Demo cart</h1>
    {cart.expired && <p role="status">Your previous cart could not be restored. You can still browse, search, and compare.</p>}
    {!cart.items.length && <p>Your demo cart is empty.</p>}
    {cart.items.map(item => <article className="panel" key={item.parent_asin}>
      <h2>{item.name}</h2><p>{money(item.price)} · Quantity {item.quantity}</p>
      <button onClick={() => quantity(item, 1)}>Increase quantity</button>
      <button onClick={() => quantity(item, -1)}>Decrease quantity</button>
      <button onClick={() => quantity(item, 0)}>Remove</button>
    </article>)}
    <p>No payment or order will be placed.</p>
  </>;
}
