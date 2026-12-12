import { useMemo, useState } from 'react';
import type { FormEvent } from 'react';
import type { VocFilters, VocOptions, VocPage } from './api';
import { ProductThumbnail } from './ProductThumbnail';

type Props = {
  filters: VocFilters;
  options: VocOptions;
  onNavigate: (page: VocPage, filters?: VocFilters, replace?: boolean) => void;
};

export function ProductFinder({ filters, options, onNavigate }: Props) {
  const [query, setQuery] = useState('');
  const normalizedQuery = query.trim().toLowerCase();
  const matches = useMemo(() => {
    if (!normalizedQuery) return [];
    return options.products.filter(product =>
      product.product_id.toLowerCase().includes(normalizedQuery)
      || product.product_title.toLowerCase().includes(normalizedQuery))
      .sort((left, right) => {
        const rank = (product: VocOptions['products'][number]) => {
          const id = product.product_id.toLowerCase();
          const title = product.product_title.toLowerCase();
          if (id === normalizedQuery) return 0;
          if (title === normalizedQuery) return 1;
          if (id.startsWith(normalizedQuery) || title.startsWith(normalizedQuery)) return 2;
          return 3;
        };
        return rank(left) - rank(right)
          || left.product_title.localeCompare(right.product_title)
          || left.product_id.localeCompare(right.product_id);
      });
  }, [normalizedQuery, options.products]);
  const suggestions = matches.slice(0, 8);

  function choose(productId: string) {
    setQuery('');
    onNavigate('product', { ...filters, product_id: productId });
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (suggestions[0]) choose(suggestions[0].product_id);
  }

  const status = !normalizedQuery ? 'Search by product name or ASIN.'
    : matches.length === 0 ? 'No products match that name or ASIN.'
      : `${suggestions.length} of ${matches.length} matching products shown. Choose a product to inspect its reviews.`;

  return <section className="voc-product-finder" aria-labelledby="voc-product-finder-title">
    <div>
      <p className="voc-eyebrow">Product investigation</p>
      <h2 id="voc-product-finder-title">Find a product</h2>
    </div>
    <form className="voc-product-finder-form" onSubmit={submit}>
      <label htmlFor="voc-product-search">Product name or ASIN</label>
      <div className="voc-product-search-controls">
        <input id="voc-product-search" type="search" maxLength={200} autoComplete="off" value={query}
          aria-describedby="voc-product-search-status" onChange={event => setQuery(event.target.value)} />
        <button className="voc-primary" type="submit" disabled={suggestions.length === 0}>Find product</button>
      </div>
      <p id="voc-product-search-status" className="voc-product-search-status" role="status" aria-live="polite">{status}</p>
      {suggestions.length > 0 && <ul className="voc-product-suggestions" aria-label="Matching products">
        {suggestions.map(product => <li key={product.product_id}>
          <button type="button" onClick={() => choose(product.product_id)}>
            <ProductThumbnail productId={product.product_id} />
            <span className="voc-product-suggestion-copy"><span>{product.product_title}</span><small>{product.product_id}</small></span>
          </button>
        </li>)}
      </ul>}
    </form>
  </section>;
}
