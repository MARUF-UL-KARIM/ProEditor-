// Offcut service worker — makes the editor itself available offline.
// Only same-origin GET requests are touched; nothing here ever sees your media.
const CACHE = 'offcut-shell-__OFFCUT_BUILD__';
const HEAVY = /^\/(assets|ort|mediapipe|models|sample)\//;

self.addEventListener('install', (e) => {
  self.skipWaiting();
  e.waitUntil(
    (async () => {
      const cache = await caches.open(CACHE);
      let shell = ['/', '/favicon.svg', '/manifest.webmanifest'];
      try {
        const list = await (await fetch('/precache.json', { cache: 'no-store' })).json();
        if (Array.isArray(list.shell)) shell = list.shell;
      } catch {
        /* fall back to the minimal shell */
      }
      // best effort: one failed file must not block installation
      await Promise.all(shell.map((u) => cache.add(new Request(u, { cache: 'reload' })).catch(() => undefined)));
    })(),
  );
});

self.addEventListener('activate', (e) => {
  e.waitUntil(
    (async () => {
      for (const k of await caches.keys()) if (k.startsWith('offcut-shell-') && k !== CACHE) await caches.delete(k);
      await self.clients.claim();
    })(),
  );
});

self.addEventListener('message', (e) => {
  if (e.data?.type === 'SKIP_WAITING') void self.skipWaiting();
});

const ORT_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0-dev.20250409-89f8206ba4/dist/';
const MP_WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm/';

function withIsolation(res, defaultMime) {
  if (!res || res.status !== 200) return res;
  if (res.type !== 'basic' && res.type !== 'cors') return res;
  const headers = new Headers(res.headers);
  const alreadyIsolated =
    res.type === 'basic' &&
    headers.get('Cross-Origin-Opener-Policy') === 'same-origin' &&
    headers.get('Cross-Origin-Embedder-Policy') === 'credentialless';
  if (alreadyIsolated) return res;
  // Removing content-encoding and content-length prevents mismatches when re-wrapping decoded fetch streams.
  headers.delete('content-encoding');
  headers.delete('content-length');
  if (defaultMime && (!headers.has('content-type') || headers.get('content-type') === 'application/octet-stream')) {
    headers.set('content-type', defaultMime);
  }
  headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
}

function runtimeFallbackUrl(pathname) {
  if (pathname.startsWith('/ort/')) return ORT_CDN + pathname.slice('/ort/'.length);
  if (pathname.startsWith('/mediapipe/wasm/')) return MP_WASM_CDN + pathname.slice('/mediapipe/wasm/'.length);
  return null;
}

function defaultMimeFor(pathname) {
  if (pathname.endsWith('.wasm')) return 'application/wasm';
  if (pathname.endsWith('.mjs') || pathname.endsWith('.js')) return 'text/javascript; charset=utf-8';
  return undefined;
}

self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (req.headers.has('range')) return;
  if (url.pathname === '/sw.js') return;

  if (req.mode === 'navigate') {
    e.respondWith(
      (async () => {
        const cache = await caches.open(CACHE);
        try {
          const res = await fetch(req, { cache: 'no-store' });
          const out = withIsolation(res);
          if (out.ok && out.status === 200) void cache.put('/', out.clone()).catch(() => undefined);
          return out;
        } catch {
          const hit = await cache.match('/');
          return hit ? withIsolation(hit) : Response.error();
        }
      })(),
    );
    return;
  }

  if (HEAVY.test(url.pathname)) {
    e.respondWith(
      (async () => {
        const cache = await caches.open(CACHE);
        const hit = await cache.match(req);
        if (hit && !(hit.headers.get('content-type') ?? '').includes('text/html')) {
          return withIsolation(hit, defaultMimeFor(url.pathname));
        }
        try {
          let res = await fetch(req);
          let ct = res.headers.get('content-type') ?? '';
          if ((!res.ok || ct.includes('text/html')) && runtimeFallbackUrl(url.pathname)) {
            try {
              const fb = await fetch(runtimeFallbackUrl(url.pathname), { mode: 'cors', credentials: 'omit' });
              const fbCt = fb.headers.get('content-type') ?? '';
              if (fb.ok && !fbCt.includes('text/html')) {
                res = fb;
                ct = fbCt;
              }
            } catch {
              /* keep original response */
            }
          }
          const out = withIsolation(res, defaultMimeFor(url.pathname));
          if (out.ok && out.status === 200 && !ct.includes('text/html')) void cache.put(req, out.clone()).catch(() => undefined);
          return out;
        } catch {
          const fallback = runtimeFallbackUrl(url.pathname);
          if (fallback) {
            try {
              const fb = await fetch(fallback, { mode: 'cors', credentials: 'omit' });
              const fbCt = fb.headers.get('content-type') ?? '';
              if (fb.ok && !fbCt.includes('text/html')) {
                const out = withIsolation(fb, defaultMimeFor(url.pathname));
                void cache.put(req, out.clone()).catch(() => undefined);
                return out;
              }
            } catch {
              /* ignore */
            }
          }
          return Response.error();
        }
      })(),
    );
    return;
  }

  e.respondWith(
    (async () => {
      const cache = await caches.open(CACHE);
      try {
        const res = await fetch(req, { cache: 'no-store' });
        const out = withIsolation(res);
        if (out.ok && out.status === 200) void cache.put(req, out.clone()).catch(() => undefined);
        return out;
      } catch {
        const hit = await cache.match(req);
        return hit ? withIsolation(hit) : Response.error();
      }
    })(),
  );
});
