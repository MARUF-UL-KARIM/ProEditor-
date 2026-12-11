// Model files are bundled with the app (public/), but large binaries are sometimes missing from a fresh checkout.
// Resolve to the local copy when it is really there, otherwise to the publisher's CDN.
const cache = new Map<string, Promise<string>>();

async function probeLocal(local: string): Promise<boolean> {
  try {
    const res = await fetch(local, { method: 'HEAD', cache: 'no-cache' });
    const type = res.headers.get('content-type') ?? '';
    const size = Number(res.headers.get('content-length') ?? '0');
    // a dev server / SPA fallback answers 200 with index.html for files that do not exist
    if (res.ok && !type.includes('text/html') && (size === 0 || size > 50_000)) return true;
  } catch {
    /* HEAD unsupported or rejected (e.g. Capacitor WebViewLocalServer): try lightweight GET below */
  }
  const ac = typeof AbortController !== 'undefined' ? new AbortController() : null;
  try {
    const res = await fetch(local, {
      method: 'GET',
      cache: 'no-cache',
      headers: { Range: 'bytes=0-0' },
      signal: ac?.signal,
    });
    const type = res.headers.get('content-type') ?? '';
    const cr = res.headers.get('content-range') ?? '';
    const crTotal = Number((cr.match(/\/(\d+)$/) ?? [])[1] ?? '0');
    const size = crTotal || Number(res.headers.get('content-length') ?? '0');
    void res.body?.cancel().catch(() => undefined);
    ac?.abort();
    if ((res.status === 200 || res.status === 206) && !type.includes('text/html') && (size === 0 || size > 50_000)) return true;
  } catch {
    /* offline or missing */
  }
  return false;
}

export function resolveModelUrl(local: string, remote: string): Promise<string> {
  let p = cache.get(local);
  if (!p) {
    p = (async () => ((await probeLocal(local)) ? local : remote))();
    cache.set(local, p);
  }
  return p;
}

export async function resolveWasmBase(localBase: string, probeFile: string, remoteBase: string): Promise<string> {
  const probePath = `${localBase.replace(/\/+$/, '')}/${probeFile.replace(/^\/+/, '')}`;
  let p = cache.get(probePath);
  if (!p) {
    p = (async () => ((await probeLocal(probePath)) ? localBase : remoteBase))();
    cache.set(probePath, p);
  }
  return p;
}
