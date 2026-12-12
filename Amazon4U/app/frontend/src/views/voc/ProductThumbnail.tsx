import { useEffect, useState } from 'react';
import { getProductGallery, getProductPhotoLink } from './api';

const thumbnailCache = new Map<string, Promise<string | null>>();

async function loadThumbnail(productId: string) {
  const links = await getProductPhotoLink(productId).catch((): Record<string, string | null> => ({}));
  if (links[productId]) return links[productId];
  const photos = await getProductGallery(productId).catch(() => []);
  return photos[0]?.thumb || photos[0]?.src || null;
}

function cachedThumbnail(productId: string) {
  let request = thumbnailCache.get(productId);
  if (!request) {
    request = loadThumbnail(productId);
    thumbnailCache.set(productId, request);
    if (thumbnailCache.size > 128) {
      const oldest = thumbnailCache.keys().next().value as string | undefined;
      if (oldest !== undefined) thumbnailCache.delete(oldest);
    }
  }
  return request;
}

export function ProductThumbnail({ productId }: { productId: string }) {
  const [source, setSource] = useState<string | null>();
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let active = true;
    setSource(undefined);
    setFailed(false);
    cachedThumbnail(productId).then(value => { if (active) setSource(value); });
    return () => { active = false; };
  }, [productId]);

  const available = Boolean(source && !failed);
  return <span className={`voc-product-thumbnail${available ? '' : ' is-empty'}`} aria-hidden="true">
    {available ? <img src={source ?? undefined} alt="" loading="lazy" referrerPolicy="no-referrer"
      onError={() => setFailed(true)} />
      : <span>{source === undefined ? 'Loading…' : 'No image'}</span>}
  </span>;
}
