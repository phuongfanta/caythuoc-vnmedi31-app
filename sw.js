const CACHE_NAME = "caythuoc-vnmedi31-v1";
const ASSETS = [
  "index.html",
  "styles.css",
  "app.js",
  "manifest.json",
  "icons/icon-192.png",
  "icons/icon-512.png",
  "lib/ort.wasm.min.js",
  "lib/ort.wasm.min.mjs",
  "lib/ort-wasm-simd-threaded.mjs",
  "lib/ort-wasm-simd-threaded.wasm",
  "model/lhan_caythuoc.onnx",
  "model/model_config.json",
  "model/head_weights.bin",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    (async () => {
      const cache = await caches.open(CACHE_NAME);
      for (const url of ASSETS) {
        try {
          await cache.add(url);
        } catch (err) {
          console.error("[sw] failed to cache", url, err);
        }
      }
      await self.skipWaiting();
    })()
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;

  const isNavigation = event.request.mode === "navigate";
  const url = new URL(event.request.url);
  const lookupKey = isNavigation || url.pathname.endsWith("/")
    ? new Request(new URL("index.html", event.request.url), { headers: event.request.headers })
    : event.request;

  event.respondWith(
    caches.match(lookupKey).then((cached) => {
      if (cached) return cached;
      return fetch(event.request).then((resp) => {
        const copy = resp.clone();
        caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy));
        return resp;
      }).catch(() => cached);
    })
  );
});
