import { useAuthedImage } from "../hooks/useAuthedImage";

export function ScreeningThumb({ imageUrl, alt }) {
  const { src, error } = useAuthedImage(imageUrl);
  if (error) return <div className="grid h-16 w-16 place-items-center rounded bg-stone-100 text-[10px]">No image</div>;
  if (!src) return <div className="h-16 w-16 animate-pulse rounded bg-stone-200" />;
  return <img src={src} alt={alt} className="h-16 w-16 rounded object-cover" />;
}
