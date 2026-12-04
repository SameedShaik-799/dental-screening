import { useEffect, useState } from "react";
import { fetchImageBlob } from "../services/api";

export function useAuthedImage(path) {
  const [src, setSrc] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    if (!path) {
      setSrc("");
      return undefined;
    }
    let objectUrl = "";
    let cancelled = false;
    setError("");
    fetchImageBlob(path)
      .then((blob) => {
        if (cancelled) return;
        objectUrl = URL.createObjectURL(blob);
        setSrc(objectUrl);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message);
      });
    return () => {
      cancelled = true;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [path]);

  return { src, error };
}
