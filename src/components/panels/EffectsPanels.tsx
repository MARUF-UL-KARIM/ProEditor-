import { BookmarkPlus, Check, Eye, Layers, RotateCcw, Search, Star, Trash2, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { applyEffectToTargets, applyLook, applyTransition, resetLook, setLookIntensity, visualOrAdjTargets } from '../../lib/actions';
import { Compositor } from '../../lib/compositor';
import {
  ADJUST_FIELDS,
  DEFAULT_FILTERS,
  deleteCustomLook,
  FILTER_CATEGORIES,
  findLookPreset,
  getCustomLooks,
  LOOKS,
  resolveClipGrade,
  saveCustomLook,
  TRANSITIONS,
  type FilterCategory,
  type LookPreset,
} from '../../lib/defaults';
import { engine } from '../../lib/engine';
import { getState, useStore } from '../../lib/store';
import type { Chroma, Filters } from '../../types';
import { Btn, cx, PanelHeader, Segmented, Slider } from '../ui';
import { EffectControls, TransitionPicker, VideoEffectPicker } from '../VisualPickers';

const THUMB_SIZE = 104;
const DEFAULT_CHROMA: Chroma = { enabled: false, color: '#00d639', similarity: 0.22, smoothness: 0.1 };
const FAV_LOOKS_KEY = 'offcut.favLooks.v1';

function loadFavLooks(): string[] {
  try {
    const raw = localStorage.getItem(FAV_LOOKS_KEY);
    const parsed = raw ? (JSON.parse(raw) as string[]) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveFavLooks(ids: string[]) {
  try {
    localStorage.setItem(FAV_LOOKS_KEY, JSON.stringify(ids));
  } catch {
    /* ignore */
  }
}

let thumbComp: Compositor | null = null;
let thumbCompFailed = false;
let fallbackSampleCanvas: HTMLCanvasElement | null = null;
const thumbResultCache = new Map<string, string>();
const loadedThumbImages = new Map<string, HTMLImageElement>();

function getThumbCompositor(): Compositor | null {
  if (thumbCompFailed) return null;
  if (thumbComp && thumbComp.ok) return thumbComp;
  try {
    const c = document.createElement('canvas');
    c.width = THUMB_SIZE;
    c.height = THUMB_SIZE;
    thumbComp = new Compositor(c, { preserveDrawingBuffer: true });
    return thumbComp;
  } catch {
    thumbCompFailed = true;
    return null;
  }
}

function getFallbackSampleCanvas(): HTMLCanvasElement {
  if (fallbackSampleCanvas) return fallbackSampleCanvas;
  const c = document.createElement('canvas');
  c.width = THUMB_SIZE;
  c.height = THUMB_SIZE;
  const ctx = c.getContext('2d')!;

  // Rich reference scene (warm sky horizon, teal sea, deep foliage greens, warm skin portrait orb, crisp highlights)
  const sky = ctx.createLinearGradient(0, 0, 0, THUMB_SIZE * 0.62);
  sky.addColorStop(0, '#1e4b7a');
  sky.addColorStop(0.55, '#6aa6c8');
  sky.addColorStop(1, '#f4b078');
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, THUMB_SIZE, THUMB_SIZE * 0.62);

  const sea = ctx.createLinearGradient(0, THUMB_SIZE * 0.62, 0, THUMB_SIZE);
  sea.addColorStop(0, '#1e5b63');
  sea.addColorStop(1, '#10231b');
  ctx.fillStyle = sea;
  ctx.fillRect(0, THUMB_SIZE * 0.62, THUMB_SIZE, THUMB_SIZE * 0.38);

  // Warm sun glow
  const sun = ctx.createRadialGradient(THUMB_SIZE * 0.25, THUMB_SIZE * 0.48, 2, THUMB_SIZE * 0.25, THUMB_SIZE * 0.48, THUMB_SIZE * 0.32);
  sun.addColorStop(0, '#fff7dc');
  sun.addColorStop(0.35, 'rgba(255, 198, 120, 0.75)');
  sun.addColorStop(1, 'rgba(255, 198, 120, 0)');
  ctx.fillStyle = sun;
  ctx.fillRect(0, 0, THUMB_SIZE, THUMB_SIZE);

  // Greenery / foliage silhouette on right
  ctx.fillStyle = '#2d6a3e';
  ctx.beginPath();
  ctx.arc(THUMB_SIZE * 0.88, THUMB_SIZE * 0.72, 26, 0, Math.PI * 2);
  ctx.arc(THUMB_SIZE * 0.74, THUMB_SIZE * 0.85, 22, 0, Math.PI * 2);
  ctx.fill();

  // Warm skin-tone foreground subject so Portrait / Koi / Creamy / Black Gold read immediately
  const skin = ctx.createRadialGradient(THUMB_SIZE * 0.56, THUMB_SIZE * 0.48, 3, THUMB_SIZE * 0.58, THUMB_SIZE * 0.52, 21);
  skin.addColorStop(0, '#f5cbb0');
  skin.addColorStop(0.65, '#d18d6d');
  skin.addColorStop(1, '#6c3c2c');
  ctx.fillStyle = skin;
  ctx.beginPath();
  ctx.arc(THUMB_SIZE * 0.58, THUMB_SIZE * 0.52, 20, 0, Math.PI * 2);
  ctx.fill();

  fallbackSampleCanvas = c;
  return c;
}

function texSourceSize(src: TexImageSource): [number, number] {
  if (typeof HTMLVideoElement !== 'undefined' && src instanceof HTMLVideoElement) return [src.videoWidth, src.videoHeight];
  if (typeof VideoFrame !== 'undefined' && src instanceof VideoFrame) return [src.displayWidth, src.displayHeight];
  if (typeof HTMLImageElement !== 'undefined' && src instanceof HTMLImageElement) return [src.naturalWidth || src.width, src.naturalHeight || src.height];
  const s = src as { width: number; height: number };
  return [s.width, s.height];
}

function captureSquareSourceCanvas(src: TexImageSource): HTMLCanvasElement | null {
  const [sw, sh] = texSourceSize(src);
  if (!sw || !sh) return null;
  const c = document.createElement('canvas');
  c.width = THUMB_SIZE;
  c.height = THUMB_SIZE;
  const ctx = c.getContext('2d');
  if (!ctx) return null;
  const side = Math.min(sw, sh);
  const sx = (sw - side) * 0.5;
  const sy = (sh - side) * 0.5;
  try {
    ctx.drawImage(src as CanvasImageSource, sx, sy, side, side, 0, 0, THUMB_SIZE, THUMB_SIZE);
    return c;
  } catch {
    return null;
  }
}

function renderLookThumbGpu(preset: LookPreset, srcCanvas: HTMLCanvasElement, srcVersion: string, manualOverlay?: Filters): string | null {
  const comp = getThumbCompositor();
  if (!comp) return null;
  try {
    comp.resize(THUMB_SIZE, THUMB_SIZE);
    const grade = resolveClipGrade(preset.id, 100, manualOverlay ?? DEFAULT_FILTERS);
    comp.render(
      [
        {
          key: 'filter-thumb-src',
          source: srcCanvas,
          dynamic: false,
          version: srcVersion,
          w: THUMB_SIZE,
          h: THUMB_SIZE,
          cx: THUMB_SIZE * 0.5,
          cy: THUMB_SIZE * 0.5,
          scale: 1,
          rotation: 0,
          opacity: 1,
          flipH: false,
          filters: grade.filters,
          grade,
          blurAdd: 0,
          chroma: DEFAULT_CHROMA,
          mask: null,
          wipe: null,
          fade: [0, 0, 0, 0],
          radius: 0,
          blend: 'normal',
        },
      ],
      THUMB_SIZE,
      THUMB_SIZE,
      '#111210',
      0.5,
    );
    return (comp.canvas as HTMLCanvasElement).toDataURL('image/jpeg', 0.82);
  } catch {
    return null;
  }
}

function cssFallbackFilter(f: Partial<Filters>, intensity = 1): string {
  const s = intensity;
  const parts = [
    `brightness(${1 + (((f.brightness ?? 0) + (f.exposure ?? 0) * 0.6 + (f.brilliance ?? 0) * 0.2) * s) / 220})`,
    `contrast(${1 + (((f.contrast ?? 0) + (f.clarity ?? 0) * 0.25) * s) / 100 - ((f.fade ?? 0) * s) / 300})`,
    `saturate(${Math.max(0, 1 + (((f.saturation ?? 0) + (f.vibrance ?? 0) * 0.35) * s) / 100)})`,
    `hue-rotate(${((f.hue ?? 0) - (f.temperature ?? 0) * 0.12) * s}deg)`,
  ];
  if ((f.temperature ?? 0) > 0) parts.push(`sepia(${((f.temperature ?? 0) * s) / 160})`);
  if (f.blur) parts.push(`blur(${(f.blur * s) / 14}px)`);
  return parts.join(' ');
}

type LooksTabCat = 'All' | 'Saved' | 'Favorites' | FilterCategory;

export function LooksPanel() {
  const project = useStore((s) => s.project);
  const selection = useStore((s) => s.selection);
  const time = useStore((s) => s.time);
  const playing = useStore((s) => s.playing);
  const mediaTick = useStore((s) => s.mediaTick);
  const compareOriginal = useStore((s) => s.compareOriginal);

  const [mode, setMode] = useState<'filters' | 'adjust'>('filters');
  const [adjGroup, setAdjGroup] = useState<'all' | 'light' | 'color' | 'detail'>('all');
  const [cat, setCat] = useState<LooksTabCat>('Popular');
  const [query, setQuery] = useState('');
  const [favIds, setFavIds] = useState<string[]>(loadFavLooks);
  const [customLooks, setCustomLooks] = useState<LookPreset[]>(getCustomLooks);
  const [savingOpen, setSavingOpen] = useState(false);
  const [saveName, setSaveName] = useState('');
  const [thumbTick, setThumbTick] = useState(0);
  const [settledTimeBucket, setSettledTimeBucket] = useState(0);
  const compareDownAt = useRef(0);
  const compareWasOn = useRef(false);

  const targets = visualOrAdjTargets();
  const target = project.clips.find((c) => c.id === targets[0]);
  const asset = project.assets.find((a) => a.id === target?.assetId);
  const visuals = project.clips.filter((c) => c.type === 'video' || c.type === 'image');

  const activePreset = findLookPreset(target?.look);
  const activeIntensity = target?.lookIntensity ?? 100;

  // Clean up Compare Original if panel unmounts
  useEffect(() => () => getState().setCompareOriginal(false), []);

  // Debounce scrub time updates while paused so filter thumbnails track playhead smoothly without hurting playback
  useEffect(() => {
    if (playing) return;
    const bucket = Math.round(time * 2);
    const id = window.setTimeout(() => setSettledTimeBucket(bucket), 140);
    return () => window.clearTimeout(id);
  }, [time, playing]);

  // Preload asset.thumb HTMLImageElement when needed
  useEffect(() => {
    const thumbUrl = asset?.thumb;
    if (!thumbUrl || loadedThumbImages.has(thumbUrl)) return;
    const img = new Image();
    img.onload = () => {
      loadedThumbImages.set(thumbUrl, img);
      setThumbTick((t) => t + 1);
    };
    img.src = thumbUrl;
  }, [asset?.thumb]);

  const allPresets = useMemo(() => {
    const customMarked = customLooks.map((l) => ({ ...l, isCustom: true as const }));
    return [...customMarked, ...LOOKS];
  }, [customLooks]);

  const filteredLooks = useMemo(() => {
    const q = query.trim().toLowerCase();
    const favSet = new Set(favIds);
    return allPresets.filter((l) => {
      const isCustom = l.id.startsWith('cust_');
      if (q) {
        return l.name.toLowerCase().includes(q) || l.category.toLowerCase().includes(q) || l.tags?.some((t) => t.includes(q));
      }
      if (cat === 'All') return true;
      if (cat === 'Saved') return isCustom;
      if (cat === 'Favorites') return l.id === 'none' || favSet.has(l.id);
      if (cat === 'Popular') return !isCustom && !!l.popular;
      return !isCustom && (l.id === 'none' || l.category === cat);
    });
  }, [allPresets, cat, favIds, query]);

  // Snapshot the live preview frame or asset thumbnail into a single 104x104 source canvas
  const sourceSnap = useMemo(() => {
    const live = target ? engine.previewSourceFor(target.id, target.assetId) : null;
    if (live) {
      const snap = captureSquareSourceCanvas(live);
      if (snap) {
        return {
          canvas: snap,
          key: `live:${target?.id ?? 'none'}:${target?.assetId ?? 'none'}:${settledTimeBucket}:${mediaTick}`,
        };
      }
    }
    if (asset?.thumb) {
      const img = loadedThumbImages.get(asset.thumb);
      if (img) {
        const snap = captureSquareSourceCanvas(img);
        if (snap) {
          return {
            canvas: snap,
            key: `img:${asset.id}:${thumbTick}`,
          };
        }
      }
    }
    return {
      canvas: getFallbackSampleCanvas(),
      key: 'sample-v1',
    };
  }, [asset?.id, asset?.thumb, mediaTick, settledTimeBucket, target, thumbTick]);

  // Incrementally render GPU-accurate thumbnails for visible cards via requestAnimationFrame
  const [, setRenderedVer] = useState(0);
  useEffect(() => {
    if (mode !== 'filters') return;
    const missing = filteredLooks.filter((l) => !thumbResultCache.has(`${sourceSnap.key}|${l.id}`));
    if (!missing.length) return;

    let cancelled = false;
    let idx = 0;
    let raf = 0;

    const step = () => {
      if (cancelled) return;
      const batchEnd = Math.min(missing.length, idx + 8);
      let wrote = false;
      for (; idx < batchEnd; idx++) {
        const l = missing[idx];
        const k = `${sourceSnap.key}|${l.id}`;
        if (!thumbResultCache.has(k)) {
          const url = renderLookThumbGpu(l, sourceSnap.canvas, sourceSnap.key);
          if (url) {
            if (thumbResultCache.size > 360) {
              const firstKey = thumbResultCache.keys().next().value;
              if (firstKey) thumbResultCache.delete(firstKey);
            }
            thumbResultCache.set(k, url);
            wrote = true;
          }
        }
      }
      if (wrote) setRenderedVer((v) => v + 1);
      if (idx < missing.length) raf = requestAnimationFrame(step);
    };

    raf = requestAnimationFrame(step);
    return () => {
      cancelled = true;
      if (raf) cancelAnimationFrame(raf);
    };
  }, [filteredLooks, mode, sourceSnap]);

  const toggleFav = (id: string) => {
    setFavIds((prev) => {
      const has = prev.includes(id);
      const next = has ? prev.filter((x) => x !== id) : [id, ...prev];
      saveFavLooks(next);
      return next;
    });
  };

  const handleSaveCustom = () => {
    if (!target) return;
    const name = saveName.trim() || `${activePreset?.name ?? 'Custom'} Mix`;
    const resolved = resolveClipGrade(target.look, target.lookIntensity, target.filters);
    const created = saveCustomLook(name, resolved.filters, target.look);
    setCustomLooks(getCustomLooks());
    setSaveName('');
    setSavingOpen(false);
    setCat('Saved');
    setQuery('');
    getState().toast(`Saved “${created.name}” to Saved filters`, 'ok');
  };

  const hasManualAdjust = !!target && ADJUST_FIELDS.some((a) => Math.abs(target.filters[a.key] ?? 0) > 1e-4);

  const visibleAdjustFields = useMemo(() => {
    if (adjGroup === 'all') return ADJUST_FIELDS;
    return ADJUST_FIELDS.filter((a) => a.group === adjGroup);
  }, [adjGroup]);

  return (
    <div className="flex h-full min-h-0 flex-col">
      <PanelHeader
        title="CapCut Filters"
        sub={target ? `Editing ${selection.length > 1 ? `${targets.length} clips` : `“${target.name}”`} · stacks non-destructively.` : 'Select a clip, or add a Filter Layer.'}
        right={
          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={!target}
              title="Hold to peek Original, or tap to toggle Before / After"
              onPointerDown={() => {
                compareDownAt.current = performance.now();
                compareWasOn.current = compareOriginal;
                getState().setCompareOriginal(true);
              }}
              onPointerUp={() => {
                const held = performance.now() - compareDownAt.current > 220;
                getState().setCompareOriginal(held ? false : !compareWasOn.current);
              }}
              onPointerLeave={() => {
                if (performance.now() - compareDownAt.current > 220) getState().setCompareOriginal(false);
              }}
              onPointerCancel={() => getState().setCompareOriginal(false)}
              className={cx(
                'inline-flex h-7 items-center gap-1 rounded-lg px-2 text-[11.5px] font-medium transition-colors disabled:opacity-40',
                compareOriginal ? 'bg-accent text-accent-ink' : 'bg-raised text-muted shadow-[inset_0_0_0_1px_var(--color-line)] hover:text-fg',
              )}
            >
              <Eye size={12} /> {compareOriginal ? 'Original' : 'Compare'}
            </button>
            <Btn
              size="sm"
              onClick={() => {
                const id = getState().addAdjustmentClip({ name: 'Filter Layer', look: 'black_gold', lookIntensity: 100 });
                if (id) getState().toast('Filter layer added', 'ok');
              }}
            >
              <Layers size={12} /> + Layer
            </Btn>
          </div>
        }
      />

      <div className="shrink-0 space-y-2 px-3 pb-2">
        <Segmented
          value={mode}
          onChange={setMode}
          options={[
            { value: 'filters', label: `Filters (${LOOKS.length - 1 + customLooks.length})` },
            { value: 'adjust', label: hasManualAdjust ? 'Adjust •' : 'Adjust (21)' },
          ]}
        />

        {mode === 'filters' ? (
          <>
            <div className="relative">
              <Search size={13} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-faint" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search CapCut filters (Black Gold, Koi, Clear…)"
                className="h-8 w-full rounded-lg border border-line bg-ink pl-8 pr-7 text-[12px] text-fg placeholder:text-faint focus:border-accent focus:outline-none"
              />
              {query && (
                <button type="button" aria-label="Clear filter search" onClick={() => setQuery('')} className="absolute right-2 top-1/2 -translate-y-1/2 text-faint hover:text-fg">
                  <X size={13} />
                </button>
              )}
            </div>

            <div className="scroll-thin -mx-1 flex gap-1 overflow-x-auto px-1 pb-0.5">
              {(['Popular', 'All', 'Saved', 'Favorites', ...FILTER_CATEGORIES.filter((c) => c !== 'Popular' && c !== 'All')] as LooksTabCat[]).map((c) => {
                const active = !query && cat === c;
                const badge = c === 'Saved' && customLooks.length > 0 ? ` (${customLooks.length})` : c === 'Favorites' && favIds.length > 0 ? ` (${favIds.length})` : '';
                return (
                  <button
                    key={c}
                    type="button"
                    onClick={() => {
                      setQuery('');
                      setCat(c);
                    }}
                    className={cx(
                      'shrink-0 rounded-lg px-2.5 py-1 text-[11px] font-medium transition-colors',
                      active ? 'bg-accent text-accent-ink' : 'bg-raised text-muted hover:text-fg',
                    )}
                  >
                    {c}
                    {badge}
                  </button>
                );
              })}
            </div>

            {target && activePreset && (
              <div className="space-y-1.5 rounded-xl bg-raised p-2.5 shadow-[inset_0_0_0_1px_var(--color-line)]">
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate text-[11.5px] font-medium text-fg">
                    Filter: <span className="text-accent">{activePreset.name}</span>
                  </span>
                  <div className="flex shrink-0 items-center gap-2">
                    <button
                      type="button"
                      title={favIds.includes(activePreset.id) ? 'Remove from favorites' : 'Save to favorites'}
                      onClick={() => toggleFav(activePreset.id)}
                      className={cx('text-[11px]', favIds.includes(activePreset.id) ? 'text-accent' : 'text-faint hover:text-fg')}
                    >
                      <Star size={12} fill={favIds.includes(activePreset.id) ? 'currentColor' : 'none'} />
                    </button>
                    <button type="button" onClick={() => resetLook(targets)} className="inline-flex items-center gap-1 text-[11px] text-faint hover:text-fg">
                      <RotateCcw size={11} /> Clear
                    </button>
                  </div>
                </div>
                <Slider
                  label="Intensity"
                  value={activeIntensity}
                  min={0}
                  max={100}
                  def={100}
                  format={(v) => `${Math.round(v)}%`}
                  onChange={(v) => setLookIntensity(v, targets)}
                />
              </div>
            )}
          </>
        ) : (
          <div className="flex items-center justify-between gap-2">
            <div className="flex gap-1">
              {(['all', 'light', 'color', 'detail'] as const).map((g) => (
                <button
                  key={g}
                  type="button"
                  onClick={() => setAdjGroup(g)}
                  className={cx(
                    'rounded-lg px-2 py-1 text-[11px] font-medium capitalize transition-colors',
                    adjGroup === g ? 'bg-accent text-accent-ink' : 'bg-raised text-muted hover:text-fg',
                  )}
                >
                  {g}
                </button>
              ))}
            </div>
            {target && hasManualAdjust && (
              <button
                type="button"
                onClick={() => getState().updateClips(targets, () => ({ filters: { ...DEFAULT_FILTERS } }))}
                className="inline-flex items-center gap-1 text-[11px] text-faint hover:text-fg"
              >
                <RotateCcw size={11} /> Reset
              </button>
            )}
          </div>
        )}
      </div>

      {mode === 'filters' ? (
        <div className="scroll-thin min-h-0 flex-1 overflow-y-auto overscroll-contain px-3 pb-4">
          {filteredLooks.length === 0 ? (
            <p className="py-8 text-center text-[12px] text-muted">
              {query ? `No filters match “${query}”.` : cat === 'Saved' ? 'No custom presets yet. Dial a look or Adjust and save it below.' : 'No favorite filters yet. Tap ★ on any filter.'}
            </p>
          ) : (
            <div className="grid grid-cols-3 gap-2">
              {filteredLooks.map((l) => {
                const on = !!target && (target.look === l.id || (l.id === 'none' && (!target.look || target.look === 'none')));
                const isCustom = l.id.startsWith('cust_');
                const isFav = favIds.includes(l.id);
                const gpuThumb = thumbResultCache.get(`${sourceSnap.key}|${l.id}`);
                const isMono = (l.tone?.monoStrength ?? 0) > 0.5;
                return (
                  <div key={l.id} className="group relative">
                    <button type="button" disabled={!target} onClick={() => applyLook(l.id, targets)} className="w-full text-left disabled:opacity-40">
                      <span className={cx('relative block aspect-square overflow-hidden rounded-xl bg-ink', on ? 'shadow-[0_0_0_2px_var(--color-accent)]' : 'shadow-[inset_0_0_0_1px_var(--color-line)]')}>
                        {gpuThumb ? (
                          <img src={gpuThumb} alt="" draggable={false} className="block h-full w-full object-cover" />
                        ) : (
                          <span
                            className="block h-full w-full bg-cover bg-center"
                            style={{
                              backgroundImage: asset?.thumb ? `url(${asset.thumb})` : 'linear-gradient(135deg,#e8b27a 0%,#c4566b 35%,#3d6e8c 70%,#1f3b2f 100%)',
                              filter: `${cssFallbackFilter(l.f, 1)}${isMono ? ' grayscale(1)' : ''}`,
                            }}
                          />
                        )}
                        {on && (
                          <span className="absolute right-1 top-1 flex h-4 w-4 items-center justify-center rounded-full bg-accent text-accent-ink">
                            <Check size={11} strokeWidth={3} />
                          </span>
                        )}
                        {l.popular && l.id !== 'none' && !on && !isCustom && (
                          <span className="pointer-events-none absolute bottom-1 left-1 rounded bg-ink/75 px-1 py-0.5 text-[8.5px] font-semibold uppercase tracking-wide text-accent">
                            Hot
                          </span>
                        )}
                        {isCustom && !on && (
                          <span className="pointer-events-none absolute bottom-1 left-1 rounded bg-ink/75 px-1 py-0.5 text-[8.5px] font-semibold uppercase tracking-wide text-fg">
                            Mine
                          </span>
                        )}
                      </span>
                      <span className={cx('mt-1 block truncate text-center text-[11px]', on ? 'font-medium text-fg' : 'text-muted group-hover:text-fg')}>{l.name}</span>
                    </button>
                    {l.id !== 'none' && (
                      <button
                        type="button"
                        aria-label={isFav ? `Unfavorite ${l.name}` : `Favorite ${l.name}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          toggleFav(l.id);
                        }}
                        className={cx(
                          'absolute left-1 top-1 flex h-5 w-5 items-center justify-center rounded-md bg-black/55 transition-opacity',
                          isFav ? 'text-accent opacity-100' : 'text-white/80 opacity-0 group-hover:opacity-100',
                        )}
                      >
                        <Star size={10} fill={isFav ? 'currentColor' : 'none'} />
                      </button>
                    )}
                    {isCustom && (
                      <button
                        type="button"
                        aria-label={`Delete ${l.name}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          deleteCustomLook(l.id);
                          setCustomLooks(getCustomLooks());
                        }}
                        className="absolute right-1 top-1 flex h-5 w-5 items-center justify-center rounded-md bg-black/65 text-white/80 opacity-0 transition-opacity hover:text-danger group-hover:opacity-100"
                      >
                        <Trash2 size={10} />
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          )}

          {target && (
            <div className="mt-3 space-y-2">
              {savingOpen ? (
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    handleSaveCustom();
                  }}
                  className="flex items-center gap-1.5 rounded-xl bg-raised p-2 shadow-[inset_0_0_0_1px_var(--color-line)]"
                >
                  <input
                    type="text"
                    autoFocus
                    value={saveName}
                    onChange={(e) => setSaveName(e.target.value)}
                    placeholder="Preset name…"
                    className="h-7 min-w-0 flex-1 rounded-md border border-line bg-ink px-2 text-[11.5px] text-fg focus:border-accent focus:outline-none"
                  />
                  <Btn size="sm" variant="primary" type="submit">
                    Save
                  </Btn>
                  <Btn size="sm" variant="ghost" onClick={() => setSavingOpen(false)}>
                    Cancel
                  </Btn>
                </form>
              ) : (
                <Btn size="sm" className="w-full" onClick={() => setSavingOpen(true)}>
                  <BookmarkPlus size={12} /> Save Current Grade as Preset
                </Btn>
              )}

              {visuals.length > 1 && (
                <Btn
                  className="w-full"
                  onClick={() => {
                    getState().updateClips(
                      visuals.map((c) => c.id),
                      () => ({ look: target.look, lookIntensity: target.lookIntensity ?? 100 }),
                    );
                    getState().toast(`Filter applied to all ${visuals.length} clips`, 'ok');
                  }}
                >
                  Apply filter to all {visuals.length} clips
                </Btn>
              )}
            </div>
          )}
        </div>
      ) : (
        <div className="scroll-thin min-h-0 flex-1 space-y-2.5 overflow-y-auto overscroll-contain px-3 pb-4">
          {!target ? (
            <p className="py-8 text-center text-[12px] text-muted">Select a clip or Filter Layer to customize Adjust sliders.</p>
          ) : (
            <>
              {activePreset && (
                <div className="rounded-xl bg-raised p-2.5 shadow-[inset_0_0_0_1px_var(--color-line)]">
                  <div className="mb-1 flex items-center justify-between text-[11px]">
                    <span className="text-muted">
                      Active filter: <span className="font-medium text-accent">{activePreset.name}</span>
                    </span>
                    <span className="text-faint">Stacked below</span>
                  </div>
                  <Slider
                    label="Filter intensity"
                    value={activeIntensity}
                    min={0}
                    max={100}
                    def={100}
                    format={(v) => `${Math.round(v)}%`}
                    onChange={(v) => setLookIntensity(v, targets)}
                  />
                </div>
              )}

              <div className="space-y-2.5">
                {visibleAdjustFields.map((a) => (
                  <Slider
                    key={a.key}
                    label={a.label}
                    value={target.filters[a.key] ?? 0}
                    min={a.min}
                    max={a.max}
                    def={0}
                    onChange={(v) =>
                      getState().updateClips(
                        targets,
                        (c) => ({ filters: { ...c.filters, [a.key]: v } }),
                        { coalesce: `f:${a.key}:${targets.join(',')}` },
                      )
                    }
                  />
                ))}
              </div>

              <div className="space-y-2 pt-1">
                {savingOpen ? (
                  <form
                    onSubmit={(e) => {
                      e.preventDefault();
                      handleSaveCustom();
                    }}
                    className="flex items-center gap-1.5 rounded-xl bg-raised p-2 shadow-[inset_0_0_0_1px_var(--color-line)]"
                  >
                    <input
                      type="text"
                      autoFocus
                      value={saveName}
                      onChange={(e) => setSaveName(e.target.value)}
                      placeholder="Preset name…"
                      className="h-7 min-w-0 flex-1 rounded-md border border-line bg-ink px-2 text-[11.5px] text-fg focus:border-accent focus:outline-none"
                    />
                    <Btn size="sm" variant="primary" type="submit">
                      Save
                    </Btn>
                    <Btn size="sm" variant="ghost" onClick={() => setSavingOpen(false)}>
                      Cancel
                    </Btn>
                  </form>
                ) : (
                  <Btn size="sm" className="w-full" onClick={() => setSavingOpen(true)}>
                    <BookmarkPlus size={12} /> Save Look Preset
                  </Btn>
                )}

                {visuals.length > 1 && (
                  <Btn
                    className="w-full"
                    onClick={() => {
                      const f = { ...target.filters };
                      getState().updateClips(
                        visuals.map((c) => c.id),
                        () => ({ look: target.look, lookIntensity: target.lookIntensity ?? 100, filters: { ...f } }),
                      );
                      getState().toast(`Filter & Adjust applied to all ${visuals.length} clips`, 'ok');
                    }}
                  >
                    Apply filter & adjust to all {visuals.length} clips
                  </Btn>
                )}
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}

export function EffectsPanel({ embedded }: { embedded?: boolean } = {}) {
  const project = useStore((s) => s.project);
  const selection = useStore((s) => s.selection);
  const time = useStore((s) => s.time);
  void time;
  const targets = visualOrAdjTargets();
  const target = project.clips.find((c) => c.id === targets[0]);
  const cur = target?.effect ?? { type: 'none', intensity: 60, speed: 50 };
  return (
    <div className="flex h-full min-h-0 flex-col">
      {!embedded && (
        <PanelHeader
          title="Effects"
          sub={target ? `Applying to ${selection.length > 1 ? `${targets.length} selected clips` : `“${target.name}”`}.` : 'Select a clip or park playhead over one — or add an Adjustment Layer.'}
          right={
            <Btn
              size="sm"
              onClick={() => {
                const id = getState().addAdjustmentClip();
                if (id) getState().toast('Adjustment layer added', 'ok');
              }}
            >
              <Layers size={12} /> + Adj
            </Btn>
          }
        />
      )}
      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto overscroll-contain px-3 pb-4">
        {target && cur.type !== 'none' && (
          <EffectControls
            effect={cur}
            onChange={(patch, key) =>
              getState().updateClips(
                targets,
                (c) => ({ effect: { ...(c.effect ?? cur), ...patch } }),
                key ? { coalesce: `${key}:${targets.join(',')}` } : undefined,
              )
            }
          />
        )}
        <VideoEffectPicker
          value={cur.type}
          disabled={!target}
          onSelect={(ef) => applyEffectToTargets(ef, cur.intensity || 60, cur.speed || 50, targets)}
        />
      </div>
    </div>
  );
}

export function TransitionsPanel({ embedded }: { embedded?: boolean } = {}) {
  const project = useStore((s) => s.project);
  const selection = useStore((s) => s.selection);
  const [duration, setDuration] = useState(0.5);
  const sel = project.clips.find((c) => selection.length === 1 && c.id === selection[0] && c.type !== 'audio' && c.type !== 'text' && c.type !== 'adjustment');
  const current = sel?.transitionIn?.type ?? null;
  const count = project.clips.filter((c) => c.transitionIn).length;
  return (
    <div className="flex h-full min-h-0 flex-col">
      {!embedded && <PanelHeader title="Transitions" sub={sel ? `Plays at the start of “${sel.name}”, blending from the clip before it.` : 'Tap one to add it at the cut nearest the playhead — or select a clip first.'} />}
      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto overscroll-contain px-3 pb-4">
        <Slider
          label="Length"
          value={duration}
          min={0.1}
          max={2}
          step={0.05}
          def={0.5}
          format={(v) => `${v.toFixed(2)}s`}
          onChange={(v) => {
            setDuration(v);
            if (sel?.transitionIn) getState().updateClip(sel.id, { transitionIn: { ...sel.transitionIn, duration: v } }, { coalesce: 'trpanel' });
          }}
        />
        <div className="mt-2">
          <TransitionPicker
            value={current}
            onSelect={(t) => {
              if (!t) return;
              const n = applyTransition(t, duration);
              const name = TRANSITIONS.find((x) => x.id === t)?.name ?? t;
              if (n) getState().toast(`${name} added`, 'ok');
            }}
          />
        </div>
        <div className="mt-3 grid grid-cols-2 gap-2">
          <Btn
            size="sm"
            onClick={() => {
              const n = applyTransition(current ?? 'shake', duration, true);
              if (n) getState().toast(`Added to ${n} cut${n > 1 ? 's' : ''}`, 'ok');
            }}
          >
            Apply to all cuts
          </Btn>
          <Btn
            size="sm"
            variant="ghost"
            disabled={!count}
            onClick={() =>
              getState().updateClips(
                sel?.transitionIn ? [sel.id] : project.clips.filter((c) => c.transitionIn).map((c) => c.id),
                () => ({ transitionIn: null }),
              )
            }
          >
            {sel?.transitionIn ? 'Remove this one' : `Remove all (${count})`}
          </Btn>
        </div>
      </div>
    </div>
  );
}
