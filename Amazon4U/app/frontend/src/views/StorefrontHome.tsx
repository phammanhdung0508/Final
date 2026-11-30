import { useEffect, useState } from 'react';
import { blank, request } from '../api';
import type { Guitar, Store } from '../api';
import { GuitarCard } from '../components/GuitarCard';
import { RecommendedRow } from './RecommendedRow';

type HomeCategory = Readonly<{ label: string; category: string; photoId: string; alt: string }>;

const homeCategories: readonly HomeCategory[] = [
  { label: 'Guitars', category: 'Guitars', photoId: 'B07J9JR6VP', alt: 'Sunburst Squier Stratocaster electric guitar' },
  { label: 'Keys & MIDI', category: 'Keyboards & MIDI', photoId: 'B0CJJT5HJR', alt: '61-key keyboard with a microphone and power adapter' },
  { label: 'Drums & percussion', category: 'Drums & Percussion', photoId: 'B0CKG5PNPD', alt: 'Pair of hand-held cymbals' },
  { label: 'Microphones', category: 'Microphones & Accessories', photoId: 'B0CKHSKKVZ', alt: 'Two wireless clip-on microphones with windshields' },
];

const featuredPhotoId = 'B0CJZL8TB8';
const photoQuery = new URLSearchParams([featuredPhotoId, ...homeCategories.map(item => item.photoId)].map(id => ['id', id]));

function StorefrontPhoto({ src, alt, featuredTitle }: { src?: string | null; alt: string; featuredTitle?: string }) {
  const [failed, setFailed] = useState<string>();
  const shown = Boolean(src && src !== failed);
  return <figure className="storefront-photo">
    <div className="storefront-photo-frame">
      {shown ? <img src={src ?? undefined} alt={alt} referrerPolicy="no-referrer"
        loading={featuredTitle ? 'eager' : 'lazy'} onError={() => setFailed(src ?? undefined)} />
        : src !== undefined && <span>No photo available</span>}
    </div>
    {featuredTitle && <figcaption>{featuredTitle}</figcaption>}
  </figure>;
}

export function StorefrontHome({ store }: { store: Store }) {
  const [photos, setPhotos] = useState<Record<string, string | null>>();
  useEffect(() => {
    let active = true;
    request<Record<string, string | null>>(`/api/photo-links?${photoQuery}`)
      .then(links => { if (active) setPhotos(links); })
      .catch(() => { if (active) setPhotos({}); });
    return () => { active = false; };
  }, []);
  const [popular, setPopular] = useState<Guitar[]>();
  useEffect(() => {
    let active = true;
    request<{ items: Guitar[] }>('/api/catalog')
      .then(value => { if (active) setPopular(value.items.slice(0, 4)); })
      .catch(() => { if (active) setPopular([]); });
    return () => { active = false; };
  }, []);
  const photo = (id: string) => photos ? photos[id] ?? null : undefined;
  function browseCategory(category: HomeCategory['category']) {
    store.go('browse', { q: '', category, catalogPage: 1 });
    requestAnimationFrame(() => document.getElementById('catalog-results')?.focus());
  }

  function openGuide() {
    store.go('needs', { filters: blank, ids: [] });
    requestAnimationFrame(() => {
      document.getElementById('shop-main')?.focus({ preventScroll: true });
      window.scrollTo(0, 0);
    });
  }

  return <div className="storefront-home">
    <section className="storefront-hero-shell" aria-labelledby="storefront-title">
      <div className="storefront-wrap">
        <div className="storefront-hero">
          <div className="storefront-intro">
            <p className="storefront-eyebrow">The Fretline catalog</p>
            <h1 id="storefront-title">Musical <br />instruments</h1>
            <p className="storefront-lede">Guitars, keys, drums, and recording gear.</p>
            <a className="storefront-action" href="#storefront-categories">Shop by category <span aria-hidden="true">↓</span></a>
          </div>
          <StorefrontPhoto src={photo(featuredPhotoId)} alt="Natural-finish Epiphone Masterbilt Texan acoustic guitar"
            featuredTitle="Epiphone Masterbilt Texan" />
          <nav className="storefront-rail" aria-label="Categories">
            {homeCategories.map(({ label, photoId }, index) => <a key={photoId} href={`#storefront-category-${photoId}`}>
              {label} <span aria-hidden="true">0{index + 1} ↓</span>
            </a>)}
          </nav>
        </div>
      </div>
    </section>
    <div className="storefront-wrap storefront-picks">
      <RecommendedRow store={store} />
      {popular && popular.length > 0 && <section aria-labelledby="storefront-popular">
        <h2 className="section-title" id="storefront-popular">Most popular electric guitars</h2>
        <p className="small">Recommended: the Popularity order, the same for every shopper.</p>
        <div className="grid grid-four">{popular.map(item => <GuitarCard key={item.parent_asin} item={item} store={store} variant="tile" />)}</div>
      </section>}
    </div>
    <section className="storefront-wrap storefront-categories" aria-labelledby="storefront-categories">
      <h2 id="storefront-categories" tabIndex={-1}>Shop by category</h2>
      <div className="storefront-shelf">
        {homeCategories.map(({ label, category, photoId, alt }) => <article className="storefront-tile" key={photoId}>
          <StorefrontPhoto src={photo(photoId)} alt={alt} />
          <button id={`storefront-category-${photoId}`} type="button" onClick={() => browseCategory(category)}>
            {label} <span aria-hidden="true">↗</span>
          </button>
        </article>)}
      </div>
    </section>
    <section className="storefront-guide" aria-labelledby="storefront-guide-title">
      <div className="storefront-wrap storefront-guide-grid">
        <div>
          <h2 id="storefront-guide-title">Choose an electric guitar</h2>
          <p>Compare the guitar price with what the full setup costs.</p>
          <button className="storefront-action" type="button" onClick={openGuide}>
            Open the guitar guide <span aria-hidden="true">↗</span>
          </button>
        </div>
        <div className="storefront-faq">
          <details open>
            <summary>What does the setup total include?</summary>
            <p>The guitar, plus a practice amp or cable if the listing doesn't confirm they're included.</p>
          </details>
          <details>
            <summary>Can I filter for a left-handed guitar?</summary>
            <p>Yes. Choose left-handed in the guide to see qualifying guitars.</p>
          </details>
          <details>
            <summary>Can I buy from the catalog?</summary>
            <p>No. The demo cart doesn't place orders or take payments.</p>
          </details>
        </div>
      </div>
    </section>
  </div>;
}
