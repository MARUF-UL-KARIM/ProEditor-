import { useSyncExternalStore } from 'react';
import { idbGet, idbSet } from './db';
import { FONTS, type FontEntry } from './defaults';
import { clearTextCache } from './textRender';
import { uid } from './util';

const KV_KEY = 'custom_fonts_v1';
const FONT_EXT = /\.(ttf|otf|woff2?)$/i;

export interface StoredCustomFont {
  id: string;
  family: string;
  label: string;
  fileName: string;
  data: ArrayBuffer;
}

export interface CustomFontMeta extends FontEntry {
  id: string;
  fileName: string;
  custom: true;
}

let customFonts: CustomFontMeta[] = [];
const loadedFaces = new Map<string, FontFace>();
const listeners = new Set<() => void>();
let initialized = false;

function emit() {
  for (const l of listeners) l();
}

function cleanLabel(name: string): string {
  return (
    name
      .replace(FONT_EXT, '')
      .replace(/["\\]/g, '')
      .replace(/[_-]+/g, ' ')
      .replace(/\s+/g, ' ')
      .trim() || 'Custom Font'
  );
}

async function registerFace(item: StoredCustomFont): Promise<boolean> {
  if (typeof FontFace === 'undefined' || !document.fonts) return false;
  try {
    const face = new FontFace(item.family, item.data.slice(0));
    await face.load();
    const prev = loadedFaces.get(item.id);
    if (prev) document.fonts.delete(prev);
    document.fonts.add(face);
    loadedFaces.set(item.id, face);
    return true;
  } catch (e) {
    console.warn('Failed to load custom font', item.fileName, e);
    return false;
  }
}

export async function initCustomFonts(): Promise<void> {
  if (initialized) return;
  initialized = true;
  try {
    const saved = (await idbGet<StoredCustomFont[]>('kv', KV_KEY)) ?? [];
    const next: CustomFontMeta[] = [];
    for (const item of saved) {
      if (!item?.data) continue;
      const ok = await registerFace(item);
      if (ok) next.push({ id: item.id, family: item.family, label: item.label, fileName: item.fileName, weights: [400], group: 'custom', custom: true });
    }
    customFonts = next;
    clearTextCache();
    emit();
  } catch (e) {
    console.warn('Could not load saved custom fonts', e);
  }
}

export async function uploadCustomFonts(files: Iterable<File>): Promise<CustomFontMeta[]> {
  const list = [...files];
  if (!list.length) return [];
  const saved = ((await idbGet<StoredCustomFont[]>('kv', KV_KEY).catch(() => [])) ?? []).slice();
  const added: CustomFontMeta[] = [];
  for (const file of list) {
    if (!FONT_EXT.test(file.name)) continue;
    const data = await file.arrayBuffer();
    const label = cleanLabel(file.name);
    const id = uid('f_');
    const family = `${label}__${id.slice(-4)}`.replace(/["\\]/g, '');
    const item: StoredCustomFont = { id, family, label, fileName: file.name, data };
    const ok = await registerFace(item);
    if (!ok) continue;
    saved.push(item);
    const meta: CustomFontMeta = { id, family, label, fileName: file.name, weights: [400], group: 'custom', custom: true };
    added.push(meta);
  }
  if (added.length) {
    await idbSet('kv', KV_KEY, saved).catch(() => undefined);
    customFonts = [...customFonts, ...added];
    clearTextCache();
    emit();
  }
  return added;
}

export async function removeCustomFont(id: string): Promise<void> {
  const face = loadedFaces.get(id);
  if (face && document.fonts) {
    document.fonts.delete(face);
    loadedFaces.delete(id);
  }
  customFonts = customFonts.filter((f) => f.id !== id);
  try {
    const saved = (await idbGet<StoredCustomFont[]>('kv', KV_KEY)) ?? [];
    await idbSet('kv', KV_KEY, saved.filter((f) => f.id !== id));
  } catch {
    /* ignore */
  }
  clearTextCache();
  emit();
}

export function getCustomFonts(): CustomFontMeta[] {
  return customFonts;
}

export function findFontEntry(family: string): FontEntry | CustomFontMeta | undefined {
  return customFonts.find((f) => f.family === family) ?? FONTS.find((f) => f.family === family);
}

export function useCustomFonts(): CustomFontMeta[] {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    () => customFonts,
    () => customFonts,
  );
}
