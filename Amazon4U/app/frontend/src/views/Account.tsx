import { useState } from 'react';
import type { Store } from '../api';
import { Photo } from '../components/parts';
import { RecommendedRow } from './RecommendedRow';

const when = new Intl.DateTimeFormat('en-US', { dateStyle: 'medium', timeZone: 'UTC' });
const FIRST = 24;

export function Account({ store }: { store: Store }) {
  const { data } = store.account;
  const [all, setAll] = useState(false);
  if (!data) return <p>Sign in as the demo shopper to see this page.</p>;
  return <>
    <h1 className="big">Account</h1>
    <RecommendedRow store={store} />
    <section aria-labelledby="purchase-history">
      <h2 className="section-title" id="purchase-history">Past purchases ({data.history.length})</h2>
      <div className="history-list">{(all ? data.history : data.history.slice(0, FIRST)).map(item => <article className="history-item" key={`${item.parent_asin}${item.date}`}>
        <Photo item={{ name: item.title, photo: item.photo }} size="small" />
        <div className="body"><h3>{item.title}</h3>
          <p>{item.rating} of 5 stars · <time dateTime={item.date}>{when.format(new Date(item.date))}</time></p></div>
      </article>)}</div>
      {!all && data.history.length > FIRST && <button className="link" onClick={() => setAll(true)}>
        Show all {data.history.length} purchases</button>}
    </section>
  </>;
}
