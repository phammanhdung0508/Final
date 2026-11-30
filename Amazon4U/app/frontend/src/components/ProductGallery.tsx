import { useEffect, useState } from 'react';
import { request } from '../api';
import { Photo } from './parts';

type GalleryPhoto = { src: string; thumb: string };

function Thumbnail({ src, number }: { src: string; number: number }) {
  const [failed, setFailed] = useState(false);
  if (failed) return <span aria-hidden="true">{number}</span>;
  return <img src={src} alt="" loading="lazy" referrerPolicy="no-referrer" onError={() => setFailed(true)} />;
}

export function ProductGallery({ id, name, photo }: { id: string; name: string; photo: string | null }) {
  const [photos, setPhotos] = useState<GalleryPhoto[]>([]);
  const [selected, setSelected] = useState(0);
  useEffect(() => {
    let active = true;
    request<GalleryPhoto[]>(`/api/photo-gallery/${encodeURIComponent(id)}`)
      .then(items => { if (active) setPhotos(items); })
      .catch(() => {});
    return () => { active = false; };
  }, [id]);

  const current = photos[selected];
  return <section className="product-gallery" aria-label="Product photos">
    <Photo item={{name: selected ? `${name}, photo ${selected + 1}` : name, photo: current?.src ?? photo}} size="large" />
    {photos.length > 1 && <>
      <p className="small gallery-status" role="status">Photo {selected + 1} of {photos.length}</p>
      <div className="gallery-thumbs" role="group" aria-label="Choose a product photo">
        {photos.map((item, index) => <button key={item.src} type="button" aria-label={`Show photo ${index + 1}`}
          aria-pressed={selected === index} onClick={() => setSelected(index)}>
          <Thumbnail src={item.thumb} number={index + 1} />
        </button>)}
      </div>
    </>}
  </section>;
}
