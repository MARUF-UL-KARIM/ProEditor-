import type { Project } from '../types';
import { idbGet, idbSet } from './db';
import { initCustomFonts } from './fonts';
import { restoreMedia } from './media';
import { makeClip, useStore } from './store';

export function sanitizeProject(p: Project): Project {
  const rawTracks = p.tracks ?? [];
  const videoTracks = rawTracks.filter((t) => t.kind === 'video');
  const tracks =
    videoTracks.length === 1
      ? (() => {
          const next = [...rawTracks];
          const idx = next.findIndex((t) => t.kind === 'video');
          next.splice(idx >= 0 ? idx : 0, 0, { id: 't_overlay_default', kind: 'video', name: 'Overlay 1', muted: false, hidden: false, locked: false });
          return next;
        })()
      : rawTracks;
  return {
    ...p,
    version: 1,
    fps: p.fps || 30,
    background: p.background || '#000000',
    bgMode: p.bgMode ?? 'solid',
    bgColor2: p.bgColor2 ?? '#1a1b24',
    bgAngle: p.bgAngle ?? 135,
    bgBlur: p.bgBlur ?? 45,
    markers: Array.isArray(p.markers) ? p.markers : [],
    tracks,
    assets: p.assets ?? [],
    clips: (p.clips ?? []).map((c) => {
      const def = makeClip({ type: c.type, trackId: c.trackId });
      const legacyBakedLook = c.look && c.look !== 'none' && c.look !== 'custom' && c.lookIntensity === undefined;
      return {
        ...def,
        ...c,
        lookIntensity: c.lookIntensity ?? 100,
        filters: legacyBakedLook ? { ...def.filters } : { ...def.filters, ...(c.filters ?? {}) },
        style: { ...def.style, ...(c.style ?? {}) },
        crop: { ...def.crop!, ...(c.crop ?? {}) },
        shapeMask: { ...def.shapeMask!, ...(c.shapeMask ?? {}) },
        effect: { ...def.effect!, ...(c.effect ?? {}) },
        border: { ...def.border!, ...(c.border ?? {}) },
        shadow: { ...def.shadow!, ...(c.shadow ?? {}) },
      };
    }),
  };
}

let timer: ReturnType<typeof setTimeout> | null = null;
let dirty = false;

export async function flushPersistence(): Promise<void> {
  if (timer) {
    clearTimeout(timer);
    timer = null;
  }
  if (!dirty) return;
  dirty = false;
  try {
    await idbSet('kv', 'project', useStore.getState().project);
    useStore.setState({ savedAt: Date.now() });
  } catch (e) {
    console.warn('autosave flush failed', e);
  }
}

/** Load the autosaved project from IndexedDB and keep it saved from now on. */
export async function initPersistence() {
  void initCustomFonts();
  try {
    const saved = await idbGet<Project>('kv', 'project');
    if (saved && saved.tracks?.length) {
      const project = sanitizeProject(saved);
      useStore.setState({ project });
      void restoreMedia(project, true);
    }
  } catch (e) {
    console.warn('Could not load saved project', e);
  }
  useStore.setState({ loaded: true, savedAt: Date.now() });
  useStore.subscribe((s, prev) => {
    if (s.project === prev.project) return;
    dirty = true;
    if (timer) clearTimeout(timer);
    timer = setTimeout(() => {
      timer = null;
      dirty = false;
      idbSet('kv', 'project', useStore.getState().project)
        .then(() => useStore.setState({ savedAt: Date.now() }))
        .catch((e) => console.warn('autosave failed', e));
    }, 500);
  });
  // ask the browser not to evict our local data
  navigator.storage?.persist?.().catch(() => undefined);
}
