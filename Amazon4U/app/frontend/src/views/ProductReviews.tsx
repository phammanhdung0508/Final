import { Fragment, useEffect, useRef, useState } from 'react';
import { request } from '../api';
import type { ReviewPage } from '../api';

type Props = { listingId: string; histogram?: Record<string, number>; reviewId?: string | null; source?: 'guitar' | 'archive' };

function Histogram({ histogram, stars, setStars }: {
  histogram: Record<string, number>; stars: string; setStars: (stars: string) => void;
}) {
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

function ReviewPagination({ page, pages, go }: { page: number; pages: number; go: (page: number) => void }) {
  if (pages < 2) return null;
  const start = Math.max(1, Math.min(page - 1, pages - 2));
  const visible = [...new Set([1, start, start + 1, start + 2, pages])];
  return <nav aria-label="Review pages" className="review-pages">
    {visible.map((number, index) => <Fragment key={number}>
      {index > 0 && number > visible[index - 1] + 1 && <span aria-hidden="true">…</span>}
      <button type="button" aria-label={`Page ${number}`} aria-current={page === number ? 'page' : undefined}
        onClick={() => go(number)}>{number}</button>
    </Fragment>)}
  </nav>;
}

export function ProductReviews({ listingId, histogram, reviewId, source = 'guitar' }: Props) {
  const heading = useRef<HTMLHeadingElement>(null);
  const [stars, setStars] = useState('');
  const [page, setPage] = useState(1);
  const [retry, setRetry] = useState(0);
  const [result, setResult] = useState<(ReviewPage & { filter: string; requestKey: string })>();
  const [failed, setFailed] = useState<string>();
  const filter = new URLSearchParams(stars ? { stars } : reviewId ? { review_id: reviewId } : {}).toString();
  const query = new URLSearchParams(filter);
  query.set('page', String(page));
  const noArchivedReviews = source === 'archive' && Object.keys(histogram ?? {}).length === 0;
  const path = `/api/${source === 'archive' ? 'archive' : 'products'}/${encodeURIComponent(listingId)}/reviews?${query}`;
  const requestKey = `${path}:${retry}`;
  const current = result?.requestKey === requestKey ? result : undefined;
  const pageCount = result?.filter === filter ? result.pages : 0;

  useEffect(() => {
    if (noArchivedReviews) return;
    let current = true;
    setFailed(undefined);
    request<ReviewPage>(path)
      .then(value => { if (current) setResult({ ...value, filter, requestKey }); })
      .catch(() => { if (current) setFailed(requestKey); });
    return () => { current = false; };
  }, [path, filter, requestKey, noArchivedReviews]);

  function chooseStars(value: string) {
    setStars(value);
    setPage(1);
  }

  function choosePage(value: number) {
    if (value === page) return;
    setPage(value);
    heading.current?.focus({ preventScroll: true });
    heading.current?.scrollIntoView({ block: 'start' });
  }

  return <section className="product-reviews" aria-labelledby="buyer-reviews">
    <h2 className="section-title" id="buyer-reviews" ref={heading} tabIndex={-1}>Buyer reviews</h2>
    {noArchivedReviews ? <p>No archived reviews for this listing.</p> : <>
    <p className="small">Reviews may cover other versions of this {source === 'archive' ? 'product' : 'guitar'}.</p>
    {histogram && <Histogram histogram={histogram} stars={stars} setStars={chooseStars} />}
    {stars && <button className="link" onClick={() => chooseStars('')}>Show all ratings</button>}
    {current ? <>
      {current.items.length === 0 && <p>No reviews match.</p>}
      {current.items.map(review => <article className="review" key={review.id}>
        <strong>{review.stars} stars · {review.title}</strong><p>{review.body}</p>
      </article>)}
    </> : failed === requestKey ? <p role="alert">Couldn't load reviews. <button onClick={() => setRetry(n => n + 1)}>Try again</button></p>
      : <p role="status">Loading reviews…</p>}
    <ReviewPagination page={current?.page ?? page} pages={pageCount} go={choosePage} />
    </>}
  </section>;
}
