import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { money, navigate, request, RequestError } from '../api';
import type { Address, Store } from '../api';
import { Photo } from './parts';

type Card = { id: string; title: string; price: number | null; category: string; photo: string | null;
  reason: string; source_id: string | null; label: string };
type Source = { source_id: string; product_id: string; kind: 'listing' | 'review'; excerpt: string; review_id: number | null };
type CartProposal = { token: string; title: string; before: number; after: number };
type Reply = { text: string; cards: Card[]; sources: Source[]; compare: string[] | null;
  cartProposal?: CartProposal; cartIssue?: string; pageBound?: boolean };

function CartNotice({ proposal, current, refreshCart, chatPath }: {
  proposal: CartProposal; current: boolean; refreshCart: () => Promise<unknown>; chatPath: string;
}) {
  const [receipt, setReceipt] = useState<{ after: number; undoToken: string | null }>();
  const [undone, setUndone] = useState<number>();
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const working = useRef(false);
  async function submit(action: 'confirm' | 'undo', token: string) {
    if (working.current) return;
    working.current = true;
    setBusy(true);
    setError('');
    try {
      if (action === 'confirm') {
        setReceipt(await request<{ after: number; undoToken: string | null }>(`${chatPath}/cart/confirm`, { token }));
      } else {
        const result = await request<{ quantity: number }>(`${chatPath}/cart/undo`, { token });
        setUndone(result.quantity);
      }
      await refreshCart().catch(() => setError('The cart changed, but the cart count could not refresh.'));
    } catch (error) {
      if (error instanceof RequestError && error.status === 409) {
        setError(action === 'undo' ? 'The cart changed. Undo did not replace the newer edit.'
          : 'The cart changed. Ask for a new proposal.');
      } else if (error instanceof RequestError && error.status === 404) {
        setError('This cart request is no longer available.');
      } else {
        setError('Could not get the cart result. You can retry without applying it twice.');
      }
    } finally {
      working.current = false;
      setBusy(false);
    }
  }

  return <div className="chat-cart-note">
    {undone !== undefined ? <p role="status">Undone: {proposal.title}. Quantity {undone}.</p> : receipt ? <>
      <p role="status">Cart updated: {proposal.title}. Quantity {receipt.after}.</p>
      {receipt.undoToken && <button disabled={busy} onClick={() => void submit('undo', receipt.undoToken!)}>Undo cart change</button>}
    </> : current && <>
      <p><span className="chat-cart-title">{proposal.title}.</span>{' '}
        <strong>Change quantity from {proposal.before} to {proposal.after}?</strong></p>
      <button className="brick" disabled={busy} onClick={() => void submit('confirm', proposal.token)}>Confirm cart change</button>
    </>}
    {error && <p role="alert">{error}</p>}
  </div>;
}

export function ShoppingChat({ store, refreshCart, live }: {
  store: Store; refreshCart: () => Promise<unknown>; live: boolean;
}) {
  const [draft, setDraft] = useState('');
  const [turns, setTurns] = useState<{ question: string; reply: Reply; sentOn: number }[]>([]);
  const [busy, setBusy] = useState(false);
  const sending = useRef(false);
  const navigation = useRef(0);
  const [pageRevision, setPageRevision] = useState(0);
  const [error, setError] = useState('');
  const [undo, setUndo] = useState<{ before: Address; after: number }>();
  const chatPath = live ? '/api/live-shopping-chat' : '/api/shopping-chat';

  useEffect(() => {
    const pageChanged = () => { setPageRevision(++navigation.current); };
    window.addEventListener('popstate', pageChanged);
    return () => window.removeEventListener('popstate', pageChanged);
  }, []);

  async function ask(event: FormEvent) {
    event.preventDefault();
    const question = draft.trim();
    if (!question || sending.current) return;
    sending.current = true;
    setBusy(true);
    setError('');
    const { state } = store;
    const sentOn = navigation.current;
    const view = ['browse', 'listing', 'product', 'compare'].includes(state.view) ? state.view : 'other';
    try {
      const reply = await request<Reply>(chatPath, {
        text: question, view, product: state.product, ids: state.ids,
        q: state.q, category: state.category, page: state.catalogPage,
      });
      if (sentOn !== navigation.current && (reply.compare || reply.cartProposal || reply.pageBound)) {
        const pending = reply.pageBound ? 'answer' : 'action';
        reply.text = `The page changed before the ${pending} was ready. Ask again on the current page.`;
        reply.compare = null;
        delete reply.cartProposal;
      }
      setTurns(items => [...items.slice(-15), { question, reply, sentOn }]);
      setDraft('');
      if (reply.compare) {
        store.go('compare', { ids: reply.compare });
        setUndo({ before: state, after: navigation.current });
      }
    } catch (error) {
      setError(live && error instanceof RequestError && error.status === 403
          ? 'Open http://127.0.0.1:8766 in the browser you used to sign in. If you already did, restart make demo and sign in again.'
          : error instanceof Error ? error.message : 'The assistant could not answer.');
    } finally {
      sending.current = false;
      setBusy(false);
    }
  }

  return <aside className="chat-panel" id="shopping-assistant" aria-labelledby="assistant-heading">
    <header><div><h2 id="assistant-heading">Shopping assistant</h2></div></header>
    <div className="chat-turns" aria-live="polite">
      {turns.map(({ question, reply, sentOn }, index) => <article className="chat-turn" key={reply.cartProposal?.token ?? `${index}:${question}`}>
        <p>{question}</p><p>{reply.text}</p>
        {reply.cartIssue && <p role="status">{reply.cartIssue}</p>}
        {reply.cartProposal && <CartNotice proposal={reply.cartProposal}
          current={index === turns.length - 1 && sentOn === pageRevision} chatPath={chatPath}
          refreshCart={refreshCart} />}
        {reply.cards.map(card => <div className="chat-product" key={card.id}>
          <Photo item={{ name: card.title, photo: card.photo }} size="small" />
          <button className="link" onClick={() => store.go('listing', { product: card.id })}>{card.title}</button>
          <p className="chat-product-meta">{card.label} · {card.category} · {card.price === null ? 'Price not listed' : money(card.price)}</p>
          {card.reason && <p>{card.reason}</p>}
          {reply.sources.filter(source => source.source_id === card.source_id).map(source => <details key={source.source_id}>
            <summary>{source.kind === 'review' ? 'Cited review' : 'Listing evidence'}</summary><p>{source.excerpt}</p>
          </details>)}
        </div>)}
      </article>)}
    </div>
    {undo && pageRevision === undo.after && <button className="chat-undo" onClick={() => { navigate(undo.before); setUndo(undefined); }}>Undo Compare</button>}
    {error && <p role="alert">{error}</p>}
    <form onSubmit={ask}>
      <label htmlFor="shopping-question">Ask a shopping question</label>
      <textarea id="shopping-question" value={draft} onChange={event => setDraft(event.target.value)} maxLength={2000} disabled={busy} />
      <button className="brick" disabled={busy || !draft.trim()}>{busy ? 'Looking up…' : 'Send question'}</button>
    </form>
  </aside>;
}
