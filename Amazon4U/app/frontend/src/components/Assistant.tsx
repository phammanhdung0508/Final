import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { money, request } from '../api';
import type { Address, Filters } from '../api';

type Action = { kind: 'compare'; ids: string[] } | { kind: 'cart'; parent_asin: string }
  | { kind: 'filters'; patch: Partial<Pick<Filters,'budget'|'hand'|'sound'|'amp'|'cable'|'brand'>> };
type Evidence = { kind: 'listing' | 'review'; parent_asin: string; name: string; text: string; review_id?: number; view?: 'listing' };
type Turn = { id: number; question: string; answer: string; revision: string; evidence: Evidence[]; action: Action | null;
  interpretation?: 'local' | 'chatgpt' | 'chatgpt_unavailable' | 'local_browser' };
type Props = { state: Address; revision?: string; close: () => void;
  compare: (ids: string[]) => void; undo: () => void; openEvidence: (evidence: Evidence) => void;
  applyFilters: (patch: Partial<Filters>) => void; add: (asin: string) => Promise<boolean> };

export function Assistant({state, revision, close, compare, undo, openEvidence, applyFilters, add}: Props) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [text, setText] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [proposal, setProposal] = useState<{id:number;address:string}>();
  const [comparison, setComparison] = useState<number>();
  const mounted = useRef(false);
  const sending = useRef(false);
  useEffect(() => {
    mounted.current = true;
    let current = true;
    request<{items:Turn[]}>('/api/chat/history').then(data => {
      if (current) setTurns(previous => [...data.items.filter(item => !previous.some(turn => turn.id === item.id)), ...previous]);
    }).catch(() => { if (current) setError("Couldn't load previous messages."); });
    return () => { current = false; mounted.current = false; };
  }, []);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!text.trim() || sending.current) return;
    setError('');
    if (state.view === 'shortlist' && !revision) { setError('Wait for the shortlist to finish loading.'); return; }
    const previousAddress = location.search;
    sending.current = true; setBusy(true); setProposal(undefined);
    try {
      const turn = await request<Turn>('/api/chat', {text, filters:state.filters, view:state.view,
        revision:state.view === 'shortlist' ? revision : null, ids:state.ids, product_id:state.product});
      if (!mounted.current) return;
      setTurns(previous => [...previous.filter(stored => stored.id !== turn.id), turn]);
      setText('');
      if (previousAddress === location.search && turn.action) {
        if (turn.action.kind === 'compare') { compare(turn.action.ids); setComparison(turn.id); }
        else setProposal({id:turn.id, address:previousAddress});
      }
    } catch {
      if (mounted.current) setError("Couldn't get an answer. Try again.");
    } finally {
      sending.current = false;
      if (mounted.current) setBusy(false);
    }
  }

  return <aside className="chat-panel" id="shopping-assistant" aria-labelledby="assistant-heading">
    <header><div><h2 id="assistant-heading" tabIndex={-1}>Shopping assistant</h2><small>Uses the local catalog and reviews.</small></div>
      <button className="link" onClick={close}>Close assistant</button></header>
    <div className="chat-turns" aria-live="polite">
      {!turns.length && <p>{state.view === 'shortlist' ? 'Try asking, "What pickups does the first guitar have?"'
        : 'Open a product, then try asking, "How much is this?"'}</p>}
      {turns.map(turn => {
        const current = proposal?.id === turn.id && proposal.address === location.search;
        const action = turn.action;
        return <article key={turn.id} className="chat-turn">
          <p><strong>You:</strong> {turn.question}</p>
          {revision && turn.revision !== revision && <small>From an earlier search</small>}
          {turn.interpretation === 'chatgpt_unavailable' && <small>ChatGPT was unavailable for this question. Using the local assistant.</small>}
          {turn.interpretation === 'local_browser' && <small>Using the local assistant in this browser.</small>}
          <p>{turn.answer}</p>
          {turn.evidence.map(e=> <button className="link" key={`${e.parent_asin}:${e.review_id ?? 'listing'}`} onClick={()=>openEvidence(e)}>
            {e.kind === 'review' ? 'Read archived review' : 'View listing details'} · {e.name}</button>)}
          {comparison === turn.id && state.view === 'compare' && action?.kind === 'compare' && state.ids.join() === action.ids.join() && <button onClick={() => { undo(); setComparison(undefined); }}>Undo Compare</button>}
          {current && action?.kind === 'cart' && <button className="brick" onClick={async () => {
            setProposal(undefined);
            if (!(await add(action.parent_asin))) setError("Couldn't add the guitar. Try Add to cart on the product page.");
          }}>Yes, add it</button>}
          {current && action?.kind === 'filters' && <>
            <ul>{Object.entries(action.patch).map(([name,value])=><li key={name}>{name === 'budget' && typeof value === 'number'
              ? `Budget: ${money(value)} total` : `${name}: ${value === true ? 'required' : value}`}</li>)}</ul>
            <button className="brick" onClick={() => { applyFilters(action.patch); setProposal(undefined); }}>Apply filter changes</button>
          </>}
        </article>;
      })}
    </div>
    {error && <p role="alert">{error}</p>}
    <form onSubmit={submit}>
      <label htmlFor="assistant-question">Ask a shopping question</label>
      <textarea id="assistant-question" value={text} maxLength={300} required onChange={event=>setText(event.target.value)} />
      <button className="brick" disabled={busy || !text.trim()}>{busy ? 'Looking up…' : 'Send question'}</button>
    </form>
    <a className="chat-continue" href="#shop-main" onClick={event => {
      event.preventDefault();
      const main = document.getElementById('shop-main');
      main?.focus({ preventScroll: true });
      main?.scrollIntoView({ block: 'start' });
    }}>Continue shopping</a>
  </aside>;
}
