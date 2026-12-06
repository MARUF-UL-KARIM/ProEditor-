import {
  AlignStartHorizontal,
  ArrowDown,
  ArrowLeftFromLine,
  ArrowLeftToLine,
  ArrowRightFromLine,
  ArrowRightToLine,
  ArrowUp,
  AudioLines,
  Bookmark,
  ChevronFirst,
  ChevronLast,
  ChevronLeft,
  ChevronRight,
  ChevronsLeft,
  ChevronsRight,
  Copy,
  Eye,
  EyeOff,
  Film,
  Image as ImageIcon,
  Layers,
  Lock,
  LockOpen,
  Magnet,
  Maximize2,
  Minus,
  Music,
  Plus,
  Scissors,
  Sparkles,
  Trash2,
  Type,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type PointerEvent as RPointerEvent } from 'react';
import { applyTransition } from '../lib/actions';
import { transitionDuration } from '../lib/anim';
import { TRANSITIONS } from '../lib/defaults';
import { engine } from '../lib/engine';
import { importFiles } from '../lib/media';
import { PEAKS_PER_SEC, runtime } from '../lib/runtime';
import { clipEnd, getState, projectDuration, useStore } from '../lib/store';
import { clamp, formatClock } from '../lib/util';
import type { AnimProp, Asset, Clip, Track, TrackKind } from '../types';
import { Btn, cx, IconBtn, Slider } from './ui';
import { TransitionPicker } from './VisualPickers';

const ROW_H: Record<TrackKind, number> = { video: 60, text: 32, audio: 46 };
const RULER_H = 28;
const STEPS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800];

const Wave = memo(function Wave({ assetId, from, span, width, height, color, bottom }: { assetId: string; from: number; span: number; width: number; height: number; color: string; bottom?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const tick = useStore((s) => s.mediaTick);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const w = Math.max(1, Math.min(Math.ceil(width), 2600));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    c.width = w * dpr;
    c.height = height * dpr;
    const ctx = c.getContext('2d')!;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, height);
    const peaks = runtime.get(assetId)?.peaks;
    if (!peaks) return;
    ctx.fillStyle = color;
    for (let x = 0; x < w; x++) {
      const i0 = Math.floor((from + (x / w) * span) * PEAKS_PER_SEC);
      const i1 = Math.max(i0 + 1, Math.floor((from + ((x + 1) / w) * span) * PEAKS_PER_SEC));
      let m = 0;
      for (let i = i0; i < i1 && i < peaks.length; i++) if (peaks[i] > m) m = peaks[i];
      const h = Math.max(1, Math.pow(m, 0.75) * height);
      ctx.fillRect(x, bottom ? height - h : (height - h) / 2, 1, h);
    }
  }, [assetId, from, span, width, height, color, bottom, tick]);
  return <canvas ref={ref} className="pointer-events-none absolute inset-x-0 bottom-0 block w-full" style={{ height }} />;
});

const Filmstrip = memo(function Filmstrip({ clip, asset, width, height, zoom }: { clip: Clip; asset: Asset; width: number; height: number; zoom: number }) {
  useStore((s) => s.mediaTick);
  const strip = runtime.get(asset.id)?.strip;
  if (clip.type === 'image' || !strip) {
    return asset.thumb ? <div className="absolute inset-0 opacity-90" style={{ backgroundImage: `url(${asset.thumb})`, backgroundSize: 'auto 100%', backgroundRepeat: 'repeat-x' }} /> : null;
  }
  let tileW = (height * strip.tw) / strip.th;
  let count = Math.ceil(width / tileW);
  if (count > 70) {
    count = 70;
    tileW = width / count;
  }
  const tiles = [];
  for (let i = 0; i < count; i++) {
    const src = clip.inPoint + (((i + 0.5) * tileW) / zoom) * clip.speed;
    const idx = clamp(Math.floor((src / Math.max(0.01, asset.duration)) * strip.n), 0, strip.n - 1);
    tiles.push(<div key={i} className="absolute inset-y-0" style={{ left: i * tileW, width: tileW + 0.5, backgroundImage: `url(${strip.url})`, backgroundSize: `${strip.n * 100}% 100%`, backgroundPosition: `${strip.n > 1 ? (idx / (strip.n - 1)) * 100 : 0}% 0` }} />);
  }
  return <div className="absolute inset-0 opacity-90">{tiles}</div>;
});

type DragMode = 'move' | 'l' | 'r';
interface ClipViewProps {
  clip: Clip;
  asset?: Asset;
  zoom: number;
  leadW: number;
  rowH: number;
  selected: boolean;
  locked: boolean;
  missing: boolean;
  fps: number;
  prevDur?: number;
  onDown: (e: RPointerEvent, clip: Clip, mode: DragMode) => void;
  onMove: (e: RPointerEvent) => void;
  onUp: (e: RPointerEvent) => void;
  onCancel: (e: RPointerEvent) => void;
  onEdgeTap: (clip: Clip, edge: 'l' | 'r') => void;
}

const CLIP_BG: Record<string, string> = {
  video: 'bg-clip-video',
  image: 'bg-clip-image',
  audio: 'bg-clip-audio',
  text: 'bg-clip-text',
  caption: 'bg-clip-caption',
  adjustment: 'bg-clip-adjustment',
};

const ClipView = memo(function ClipView({ clip, asset, zoom, leadW, rowH, selected, locked, missing, onDown, onMove, onUp, onCancel, onEdgeTap }: ClipViewProps) {
  const left = leadW + clip.start * zoom;
  const width = Math.max(3, clip.duration * zoom);
  const h = rowH - 6;
  const kind = clip.type === 'text' && clip.caption ? 'caption' : clip.type;
  const kfTimes = useMemo(() => {
    const set = new Set<number>();
    for (const k of Object.keys(clip.keyframes) as AnimProp[]) for (const f of clip.keyframes[k] ?? []) if (f.t >= -1e-3 && f.t <= clip.duration + 1e-3) set.add(Math.round(f.t * 1000) / 1000);
    return [...set];
  }, [clip.keyframes, clip.duration]);
  const hasAudio = clip.type === 'video' && asset?.hasAudio && !clip.muted && clip.volume > 0;
  const trW = clip.transitionIn ? Math.min(width, transitionDuration(clip) * zoom) : 0;
  return (
    <div
      data-clip={clip.id}
      onPointerDown={(e) => onDown(e, clip, 'move')}
      onPointerMove={onMove}
      onPointerUp={onUp}
      onPointerCancel={onCancel}
      className={cx(
        'group/clip absolute top-[3px] rounded-md text-white',
        CLIP_BG[kind] ?? 'bg-clip-video',
        selected ? 'z-10 shadow-[0_0_0_2px_var(--color-fg)]' : 'shadow-[inset_0_0_0_1px_rgba(255,255,255,0.14)] hover:shadow-[inset_0_0_0_1px_rgba(255,255,255,0.4)]',
        locked ? 'cursor-not-allowed opacity-60' : 'cursor-grab active:cursor-grabbing',
      )}
      style={{ left, width, height: h, touchAction: selected && !locked ? 'none' : 'pan-x pan-y' }}
    >
      <div className="pointer-events-none absolute inset-0 overflow-hidden rounded-md">
        {(clip.type === 'video' || clip.type === 'image') && asset && width > 14 && <Filmstrip clip={clip} asset={asset} width={width} height={h} zoom={zoom} />}
        {clip.type === 'adjustment' && <div className="pointer-events-none absolute inset-0 bg-[repeating-linear-gradient(135deg,rgba(255,255,255,0.12)_0_6px,transparent_6px_12px)]" />}
        {clip.type === 'audio' && asset && <Wave assetId={asset.id} from={clip.inPoint} span={clip.duration * clip.speed} width={width} height={h - 14} color="rgba(255,255,255,0.75)" />}
        {hasAudio && asset && width > 20 && (
          <div className="absolute inset-x-0 bottom-0 h-[15px] bg-black/55">
            <Wave assetId={asset.id} from={clip.inPoint} span={clip.duration * clip.speed} width={width} height={15} color="rgba(140,230,215,0.9)" bottom />
          </div>
        )}
        {trW > 0 && (
          <div className="pointer-events-none absolute inset-y-0 left-0 border-r border-white/50 bg-[repeating-linear-gradient(135deg,rgba(255,255,255,0.4)_0_3px,rgba(0,0,0,0.25)_3px_6px)]" style={{ width: trW }} title="Transition" />
        )}
        {width > 34 && (
          <div className={cx('pointer-events-none absolute top-0 flex max-w-full items-center gap-1.5 px-1.5 text-[10.5px] font-medium leading-[17px]', selected && !locked ? 'left-3.5 [@media(pointer:coarse)]:left-5' : 'left-0', clip.type !== 'text' && 'rounded-br-md bg-black/55')} style={clip.type === 'text' ? { lineHeight: `${h}px` } : undefined}>
            {clip.type === 'text' && <Type size={11} className="shrink-0 opacity-80" />}
            {clip.type === 'adjustment' && <Sparkles size={10} className="shrink-0 opacity-90" />}
            <span className="truncate">{clip.type === 'text' ? clip.text.replace(/\n/g, ' ') || 'Text' : clip.name || 'Adjustment'}</span>
            {missing && <span className="shrink-0 font-semibold text-red-300">Offline</span>}
            {(() => {
              const tags: string[] = [];
              if (clip.speed !== 1) tags.push(`${clip.speed.toFixed(2).replace(/0$/, '')}×`);
              if (clip.reversed) tags.push('Rev');
              if (clip.speedRamp && clip.speedRamp !== 'none') tags.push('Ramp');
              if (clip.effect && clip.effect.type !== 'none') tags.push('FX');
              if (clip.shapeMask && clip.shapeMask.shape !== 'none') tags.push('Mask');
              if (clip.removeBg) tags.push('Cutout');
              if (clip.tracking?.segments.length) tags.push('Tracked');
              if (clip.attach) tags.push('Pinned');
              return tags.length ? <span className="shrink-0 truncate font-mono text-[9.5px] font-normal tabular-nums text-white/75">{tags.join(' · ')}</span> : null;
            })()}
          </div>
        )}
        {clip.tracking?.segments.map((s) => {
          const x0 = Math.max(0, ((s.t[0] - clip.inPoint) / clip.speed) * zoom);
          const x1 = Math.min(width, ((s.t[s.t.length - 1] - clip.inPoint) / clip.speed) * zoom);
          return x1 > x0 ? <span key={s.id} className="pointer-events-none absolute top-0 h-[3px] bg-ok" style={{ left: x0, width: Math.max(2, x1 - x0) }} title="Tracked motion" /> : null;
        })}
        {kfTimes.map((t) => (
          <span key={t} className="kf-diamond pointer-events-none absolute bottom-[3px] bg-white shadow-[0_0_0_1px_rgba(0,0,0,0.6)]" style={{ left: Math.max(2, Math.min(width - 10, t * zoom - 4)) }} />
        ))}
      </div>
      {selected && !locked && (
        <>
          <button
            type="button"
            aria-label="Clip start options or drag to trim"
            onPointerDown={(e) => onDown(e, clip, 'l')}
            onClick={(e) => {
              e.stopPropagation();
              onEdgeTap(clip, 'l');
            }}
            className={cx(
              'absolute inset-y-0 left-0 z-20 flex cursor-ew-resize items-center justify-center rounded-l-md bg-fg p-0 before:absolute before:-inset-y-1 before:-left-2.5 before:-right-0.5 before:content-[""]',
              width < 42 ? 'w-3' : 'w-3.5 [@media(pointer:coarse)]:w-5',
            )}
            style={{ touchAction: 'none' }}
          >
            <ChevronLeft size={13} strokeWidth={2.75} className="pointer-events-none text-ink" />
          </button>
          <button
            type="button"
            aria-label="Clip end options or drag to trim"
            onPointerDown={(e) => onDown(e, clip, 'r')}
            onClick={(e) => {
              e.stopPropagation();
              onEdgeTap(clip, 'r');
            }}
            className={cx(
              'absolute inset-y-0 right-0 z-20 flex cursor-ew-resize items-center justify-center rounded-r-md bg-fg p-0 before:absolute before:-inset-y-1 before:-left-0.5 before:-right-2.5 before:content-[""]',
              width < 42 ? 'w-3' : 'w-3.5 [@media(pointer:coarse)]:w-5',
            )}
            style={{ touchAction: 'none' }}
          >
            <ChevronRight size={13} strokeWidth={2.75} className="pointer-events-none text-ink" />
          </button>
        </>
      )}
    </div>
  );
});

function Playhead({ left }: { left: number }) {
  return (
    <div className="pointer-events-none absolute bottom-0 top-0 z-[32] w-0" style={{ left }}>
      <div className="absolute bottom-0 top-0 -ml-px w-[2px] bg-accent" />
      <div className="absolute -left-[6px] top-0 h-[14px] w-[12px] rounded-b-[5px] rounded-t-[2px] bg-accent" />
    </div>
  );
}

function TrackHeader({
  track,
  isMainVideo,
  compact,
  width,
  height,
  canUp,
  canDown,
  onQuickAdd,
}: {
  track: Track;
  isMainVideo: boolean;
  compact: boolean;
  width: number;
  height: number;
  canUp: boolean;
  canDown: boolean;
  onQuickAdd: (track: Track, isMainVideo: boolean) => void;
}) {
  const patch = useStore((s) => s.patchTrack);
  const move = useStore((s) => s.moveTrack);
  const remove = useStore((s) => s.removeTrack);
  const Icon = track.kind === 'audio' ? Music : track.kind === 'text' ? Type : isMainVideo ? Film : Layers;
  const quickTitle =
    track.kind === 'audio'
      ? 'Add audio to this track'
      : track.kind === 'text'
        ? 'Add text overlay at playhead'
        : isMainVideo
          ? 'Add main video or photo'
          : 'Add video or image overlay at playhead';
  const small = '!h-5 !w-5 rounded-md';
  return (
    <div className="group/th sticky left-0 z-[36] flex shrink-0 items-center gap-1 border-r border-line bg-panel px-1" style={{ width, height }}>
      <button
        type="button"
        disabled={track.locked}
        onClick={() => onQuickAdd(track, isMainVideo)}
        title={quickTitle}
        aria-label={quickTitle}
        className={cx(
          'relative flex shrink-0 items-center justify-center rounded-md text-muted transition-colors hover:bg-hover hover:text-fg active:scale-95 disabled:opacity-40',
          compact ? 'h-6 w-7' : 'h-6 w-6 bg-raised/70',
        )}
      >
        <Icon size={compact ? 14 : 13} />
        <span className="absolute -bottom-0.5 -right-0.5 flex h-3 w-3 items-center justify-center rounded-full bg-fg text-[9px] font-bold leading-none text-ink shadow">
          +
        </span>
      </button>
      {!compact && (
        <button type="button" onDoubleClick={() => remove(track.id)} title={`${track.name} — double-click to delete track`} className="flex min-w-0 flex-1 items-center gap-1 pl-0.5 text-left text-[11px] text-muted">
          <span className="truncate">{track.name}</span>
        </button>
      )}
      <div className={cx('flex items-center gap-0.5', compact && 'ml-auto flex-col justify-center')}>
        {!compact && canUp && (
          <IconBtn label="Move track up" className={small} onClick={() => move(track.id, -1)}>
            <ArrowUp size={11} />
          </IconBtn>
        )}
        {!compact && canDown && (
          <IconBtn label="Move track down" className={small} onClick={() => move(track.id, 1)}>
            <ArrowDown size={11} />
          </IconBtn>
        )}
        {!compact && (track.kind === 'audio' || track.kind === 'video') && (
          <button
            type="button"
            title={track.solo ? 'Unsolo track' : 'Solo track'}
            aria-label="Solo track"
            onClick={() => patch(track.id, { solo: !track.solo })}
            className={cx('flex h-5 w-5 shrink-0 items-center justify-center rounded-md font-mono text-[10px] font-bold transition-colors', track.solo ? 'bg-warn text-black' : 'text-faint hover:bg-hover hover:text-fg')}
          >
            S
          </button>
        )}
        {track.kind !== 'audio' && !compact && (
          <IconBtn label={track.hidden ? 'Show track' : 'Hide track'} className={small} active={track.hidden} onClick={() => patch(track.id, { hidden: !track.hidden })}>
            {track.hidden ? <EyeOff size={12} /> : <Eye size={12} />}
          </IconBtn>
        )}
        {track.kind === 'video' && compact && (
          <IconBtn label={track.hidden ? 'Show track' : 'Hide track'} className="!h-4 !w-4 rounded" active={track.hidden} onClick={() => patch(track.id, { hidden: !track.hidden })}>
            {track.hidden ? <EyeOff size={10} /> : <Eye size={10} />}
          </IconBtn>
        )}
        {track.kind !== 'text' && (!compact || track.kind === 'audio') && (
          <IconBtn label={track.muted ? 'Unmute track' : 'Mute track'} className={compact ? '!h-4 !w-4 rounded' : small} active={track.muted} onClick={() => patch(track.id, { muted: !track.muted })}>
            {track.muted ? <VolumeX size={compact ? 10 : 12} /> : <Volume2 size={compact ? 10 : 12} />}
          </IconBtn>
        )}
        {!compact && (
          <IconBtn label={track.locked ? 'Unlock track' : 'Lock track'} className={small} active={track.locked} onClick={() => patch(track.id, { locked: !track.locked })}>
            {track.locked ? <Lock size={11} /> : <LockOpen size={11} />}
          </IconBtn>
        )}
      </div>
    </div>
  );
}

interface DragState {
  mode: DragMode;
  clip: Clip;
  x0: number;
  y0: number;
  scroll0: number;
  moved: boolean;
  origs: Clip[];
  wasSelected: boolean;
  captured: boolean;
  pointerType: string;
}

export function Timeline({
  compact,
  onImport,
  onQuickImport,
}: {
  compact: boolean;
  onImport: () => void;
  onQuickImport?: (target: { mode: 'media' | 'overlay' | 'video' | 'audio'; trackId?: string }) => void;
}) {
  const tracks = useStore((s) => s.project.tracks);
  const clips = useStore((s) => s.project.clips);
  const assets = useStore((s) => s.project.assets);
  const markers = useStore((s) => s.project.markers ?? []);
  const fps = useStore((s) => s.project.fps);
  const zoom = useStore((s) => s.zoom);
  const selection = useStore((s) => s.selection);
  const snapping = useStore((s) => s.snapping);
  const mediaTick = useStore((s) => s.mediaTick);
  const scrollRef = useRef<HTMLDivElement>(null);
  const lanes = useRef(new Map<string, HTMLDivElement>());
  const drag = useRef<DragState | null>(null);
  const lastEdgeAt = useRef(0);
  const justDraggedAt = useRef(0);
  const [viewW, setViewW] = useState(900);
  const [snapLine, setSnapLine] = useState<number | null>(null);
  const [trackMenu, setTrackMenu] = useState(false);
  const [dropping, setDropping] = useState(false);
  const [edgeMenu, setEdgeMenu] = useState<{ clipId: string; edge: 'l' | 'r'; scrollLeft: number; scrollTop: number } | null>(null);
  const [cutMenu, setCutMenu] = useState<{ clipId: string; ax: number; ay: number } | null>(null);
  const headerW = compact ? 48 : 194;
  const trackViewW = Math.max(0, viewW - headerW);
  const leadW = Math.floor(trackViewW / 2);
  const duration = useMemo(() => clips.reduce((m, c) => Math.max(m, clipEnd(c)), 0), [clips]);
  const timelineSpan = Math.ceil(duration * zoom);
  const contentW = trackViewW + timelineSpan;
  const assetMap = useMemo(() => new Map(assets.map((a) => [a.id, a])), [assets]);

  const progActual = useRef<number | null>(null);
  const progUntil = useRef(0);
  const userScrollUntil = useRef(0);
  const scrollScrubbing = useRef(false);

  const syncScrollToTime = useCallback((t: number, z: number) => {
    const el = scrollRef.current;
    if (!el) return;
    const maxScroll = Math.max(0, el.scrollWidth - el.clientWidth);
    const target = clamp(t * z, 0, maxScroll);
    if (Math.abs(el.scrollLeft - target) < 0.75) return;
    el.scrollLeft = target;
    progActual.current = el.scrollLeft;
    progUntil.current = performance.now() + 180;
  }, []);

  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setViewW(el.clientWidth));
    ro.observe(el);
    setViewW(el.clientWidth);
    return () => ro.disconnect();
  }, []);

  useLayoutEffect(() => {
    const st = getState();
    syncScrollToTime(st.time, st.zoom);
  }, [zoom, leadW, timelineSpan, syncScrollToTime]);

  useEffect(() => {
    return useStore.subscribe((st, prev) => {
      if (st.time === prev.time && st.zoom === prev.zoom) return;
      if (scrollScrubbing.current) {
        scrollScrubbing.current = false;
        return;
      }
      syncScrollToTime(st.time, st.zoom);
    });
  }, [syncScrollToTime]);

  const timeAt = useCallback(
    (clientX: number) => {
      const el = scrollRef.current!;
      const r = el.getBoundingClientRect();
      return Math.max(0, (clientX - r.left - headerW + el.scrollLeft - leadW) / getState().zoom);
    },
    [headerW, leadW],
  );
  const trackAtY = useCallback((clientY: number) => {
    for (const [id, el] of lanes.current) {
      const r = el.getBoundingClientRect();
      if (clientY >= r.top && clientY <= r.bottom) return id;
    }
    return undefined;
  }, []);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      if (!(e.ctrlKey || e.metaKey)) {
        userScrollUntil.current = performance.now() + 600;
        return;
      }
      e.preventDefault();
      const st = getState();
      const nz = clamp(st.zoom * Math.exp(-e.deltaY * 0.004), 4, 600);
      st.setZoom(nz);
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, []);

  const setZoomCentered = (nz: number) => {
    getState().setZoom(nz);
  };
  const fit = () => {
    const d = Math.max(1, projectDuration(getState().project));
    getState().setZoom((viewW - headerW - 48) / d);
  };

  const snap = useCallback((edges: number[], ignore: string[]): { diff: number; at: number } | null => {
    const st = getState();
    if (!st.snapping) return null;
    const thr = 9 / st.zoom;
    const targets = [0, st.time, ...(st.project.markers ?? [])];
    for (const c of st.project.clips) if (!ignore.includes(c.id)) targets.push(c.start, clipEnd(c));
    let best: { diff: number; at: number } | null = null;
    for (const e of edges)
      for (const t of targets) {
        const diff = t - e;
        if (Math.abs(diff) < thr && (!best || Math.abs(diff) < Math.abs(best.diff))) best = { diff, at: t };
      }
    return best;
  }, []);

  const toggleEdgeMenu = useCallback((clip: Clip, edge: 'l' | 'r') => {
    const el = scrollRef.current;
    const sl = el?.scrollLeft ?? 0;
    const st = el?.scrollTop ?? 0;
    lastEdgeAt.current = performance.now();
    setCutMenu(null);
    setEdgeMenu((cur) => (cur?.clipId === clip.id && cur.edge === edge ? null : { clipId: clip.id, edge, scrollLeft: sl, scrollTop: st }));
  }, []);

  const onEdgeTap = useCallback(
    (clip: Clip, edge: 'l' | 'r') => {
      const now = performance.now();
      if (now - justDraggedAt.current < 260) return;
      if (now - lastEdgeAt.current < 260) return;
      toggleEdgeMenu(clip, edge);
    },
    [toggleEdgeMenu],
  );

  const onDown = useCallback((e: RPointerEvent, clip: Clip, mode: DragMode) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    e.stopPropagation();
    const st = getState();
    const track = st.project.tracks.find((t) => t.id === clip.trackId);
    const was = st.selection.includes(clip.id);
    if (e.shiftKey || e.metaKey || e.ctrlKey) {
      st.select([clip.id], true);
      return;
    }
    if (!was) st.select([clip.id]);
    if (track?.locked) return;
    if (e.pointerType === 'touch' && !was && mode === 'move') return;
    const root = (e.currentTarget as HTMLElement).closest('[data-clip]') as HTMLElement;
    let captured = false;
    if (mode === 'move') {
      root.setPointerCapture(e.pointerId);
      captured = true;
    }
    const ids = was && mode === 'move' ? st.selection : [clip.id];
    drag.current = {
      mode,
      clip,
      x0: e.clientX,
      y0: e.clientY,
      scroll0: scrollRef.current!.scrollLeft,
      moved: false,
      origs: st.project.clips.filter((c) => ids.includes(c.id)),
      wasSelected: was,
      captured,
      pointerType: e.pointerType,
    };
  }, []);

  const onMove = useCallback(
    (e: RPointerEvent) => {
      const d = drag.current;
      if (!d) return;
      const dxPx = e.clientX - d.x0 + (scrollRef.current!.scrollLeft - d.scroll0);
      if (!d.moved) {
        const isEdge = d.mode === 'l' || d.mode === 'r';
        const thrX = d.pointerType === 'touch' ? (isEdge ? 10 : 6) : 4;
        const thrY = d.pointerType === 'touch' ? 14 : 8;
        if (Math.abs(dxPx) < thrX && Math.abs(e.clientY - d.y0) < thrY) return;
        d.moved = true;
        if (!d.captured) {
          const root = (e.currentTarget as HTMLElement).closest('[data-clip]') as HTMLElement | null;
          if (root) {
            try {
              root.setPointerCapture(e.pointerId);
              d.captured = true;
            } catch {
              /* ignore */
            }
          }
        }
        setEdgeMenu(null);
        engine.pause();
        getState().beginGesture();
      }
      const st = getState();
      const dt = dxPx / st.zoom;
      const ids = d.origs.map((c) => c.id);
      if (d.mode === 'move') {
        let delta = Math.max(dt, -Math.min(...d.origs.map((c) => c.start)));
        const s = snap([d.clip.start + delta, clipEnd(d.clip) + delta], ids);
        if (s && d.clip.start + delta + s.diff >= 0) {
          delta += s.diff;
          setSnapLine(s.at);
        } else setSnapLine(null);
        let trackId: string | undefined;
        if (d.origs.length === 1) {
          const tid = trackAtY(e.clientY);
          const tr = st.project.tracks.find((t) => t.id === tid);
          const isAudioClip = d.clip.type === 'audio';
          if (tr && !tr.locked && (isAudioClip ? tr.kind === 'audio' : tr.kind !== 'audio')) trackId = tr.id;
        }
        st.commit(
          (p) => ({
            ...p,
            clips: p.clips.map((c) => {
              const o = d.origs.find((x) => x.id === c.id);
              return o ? { ...c, start: Math.max(0, o.start + delta), trackId: trackId ?? c.trackId } : c;
            }),
          }),
          { history: false },
        );
      } else {
        let edge = d.mode === 'l' ? d.clip.start + dt : clipEnd(d.clip) + dt;
        const s = snap([edge], ids);
        if (s) {
          edge += s.diff;
          setSnapLine(s.at);
        } else setSnapLine(null);
        st.trimEdge(d.clip, d.mode, edge);
        const now = getState().project.clips.find((c) => c.id === d.clip.id);
        if (now) engine.seek(d.mode === 'l' ? now.start : Math.max(now.start, clipEnd(now) - 1 / getState().project.fps));
      }
    },
    [snap, trackAtY],
  );

  const onUp = useCallback(
    (e: RPointerEvent) => {
      const d = drag.current;
      drag.current = null;
      setSnapLine(null);
      if (!d) return;
      if (d.captured) {
        try {
          (e.currentTarget as HTMLElement).releasePointerCapture(e.pointerId);
        } catch {
          /* already released */
        }
      }
      if (d.moved) {
        justDraggedAt.current = performance.now();
        if (d.mode === 'move') getState().endGesture(d.origs.map((c) => c.id));
      } else if (d.mode === 'l' || d.mode === 'r') {
        toggleEdgeMenu(d.clip, d.mode);
      } else if (d.mode === 'move' && d.wasSelected && getState().selection.length > 1) {
        getState().select([d.clip.id]);
        setEdgeMenu(null);
      } else {
        setEdgeMenu(null);
      }
    },
    [toggleEdgeMenu],
  );

  const onCancel = useCallback((e: RPointerEvent) => {
    const d = drag.current;
    drag.current = null;
    setSnapLine(null);
    if (!d) return;
    if (d.captured) {
      try {
        (e.currentTarget as HTMLElement).releasePointerCapture(e.pointerId);
      } catch {
        /* already released */
      }
    }
    if (d.moved && d.mode === 'move') getState().endGesture(d.origs.map((c) => c.id));
  }, []);

  const rulerDrag = useRef<{ x0: number; scroll0: number; moved: boolean } | null>(null);
  const onRulerDown = (e: RPointerEvent) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    const el = scrollRef.current;
    if (!el) return;
    rulerDrag.current = { x0: e.clientX, scroll0: el.scrollLeft, moved: false };
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
  };
  const onRulerMove = (e: RPointerEvent) => {
    const rd = rulerDrag.current;
    const el = scrollRef.current;
    if (!rd || !el) return;
    const dx = e.clientX - rd.x0;
    if (!rd.moved && Math.abs(dx) < 3) return;
    rd.moved = true;
    userScrollUntil.current = performance.now() + 600;
    el.scrollLeft = Math.max(0, rd.scroll0 - dx);
  };
  const onRulerUp = (e: RPointerEvent) => {
    const rd = rulerDrag.current;
    rulerDrag.current = null;
    try {
      (e.currentTarget as HTMLElement).releasePointerCapture(e.pointerId);
    } catch {
      /* already released */
    }
    if (rd && !rd.moved) engine.seek(timeAt(e.clientX));
  };

  const onTimelineScroll = useCallback(() => {
    const el = scrollRef.current;
    if (!el || drag.current?.moved) return;
    const now = performance.now();
    const userActive = now < userScrollUntil.current;
    const st = getState();
    if (!userActive) {
      if (st.playing) return;
      if (progActual.current !== null && now < progUntil.current && Math.abs(el.scrollLeft - progActual.current) <= 2) return;
    } else {
      setEdgeMenu((c) => (c ? null : c));
      setCutMenu((c) => (c ? null : c));
    }
    const maxT = Math.max(projectDuration(st.project), 0);
    if (maxT <= 0) return;
    const t = clamp(el.scrollLeft / st.zoom, 0, maxT);
    if (Math.abs(t - st.time) < 1e-4) return;
    if (st.playing) engine.pause();
    scrollScrubbing.current = true;
    engine.seek(t);
    queueMicrotask(() => {
      scrollScrubbing.current = false;
    });
  }, []);

  const onDrop = async (e: React.DragEvent) => {
    e.preventDefault();
    setDropping(false);
    const at = timeAt(e.clientX);
    const trackId = trackAtY(e.clientY);
    const id = e.dataTransfer.getData('application/x-offcut-asset');
    if (id) {
      getState().addClipFromAsset(id, { at, trackId });
      return;
    }
    if (e.dataTransfer.files.length) {
      e.stopPropagation();
      let t = at;
      for (const a of await importFiles(e.dataTransfer.files)) {
        getState().addClipFromAsset(a.id, { at: t, trackId });
        t += a.kind === 'image' ? 4 : a.duration;
      }
    }
  };

  const step = STEPS.find((s) => s * zoom >= 68) ?? 3600;
  const labels = useMemo(() => {
    const out: number[] = [];
    const span = Math.max(0, contentW - leadW);
    const n = Math.min(600, Math.ceil(span / (step * zoom)));
    for (let i = 0; i <= n; i++) out.push(i * step);
    return out;
  }, [contentW, leadW, step, zoom]);

  const s = useStore.getState;
  const hasSel = selection.length > 0;
  const selClip = hasSel ? clips.find((c) => c.id === selection[0]) : undefined;
  const videoTracks = tracks.filter((t) => t.kind === 'video');
  const mainVideoTrackId = (videoTracks.find((t) => t.name === 'Main') ?? videoTracks[videoTracks.length - 1])?.id;
  const targetTrackId = selClip?.trackId ?? mainVideoTrackId ?? tracks[0]?.id;
  const zl = Math.log(zoom);

  const handleQuickAdd = useCallback(
    (track: Track, isMainVideo: boolean) => {
      setEdgeMenu(null);
      setCutMenu(null);
      if (track.kind === 'text') {
        s().addTextClip({ trackId: track.id });
        s().toast('Added text overlay at playhead', 'ok');
        return;
      }
      if (!onQuickImport) {
        onImport();
        return;
      }
      if (track.kind === 'audio') onQuickImport({ mode: 'audio', trackId: track.id });
      else if (isMainVideo) onQuickImport({ mode: 'video', trackId: track.id });
      else onQuickImport({ mode: 'overlay', trackId: track.id });
    },
    [onImport, onQuickImport, s],
  );

  const edgeMenuClip = edgeMenu && selection.includes(edgeMenu.clipId) ? clips.find((c) => c.id === edgeMenu.clipId) : undefined;
  const edgeMenuPos = useMemo(() => {
    if (!edgeMenu || !edgeMenuClip) return null;
    const ti = tracks.findIndex((t) => t.id === edgeMenuClip.trackId);
    if (ti < 0) return null;
    const popupW = Math.min(316, Math.max(240, viewW - 12));
    const trackTop = RULER_H + tracks.slice(0, ti).reduce((m, t) => m + ROW_H[t.kind], 0) - edgeMenu.scrollTop;
    const edgeT = edgeMenu.edge === 'l' ? edgeMenuClip.start : clipEnd(edgeMenuClip);
    const clipEdgeX = headerW + leadW + edgeT * zoom - edgeMenu.scrollLeft;
    const left = clamp(clipEdgeX - (edgeMenu.edge === 'l' ? popupW * 0.35 : popupW * 0.65), 6, Math.max(6, viewW - popupW - 6));
    const placeAbove = trackTop > 64;
    const top = placeAbove ? trackTop - 58 : trackTop + ROW_H[tracks[ti].kind] + 4;
    return { left, top, width: popupW };
  }, [edgeMenu, edgeMenuClip, headerW, leadW, tracks, viewW, zoom]);

  const cutMenuClip = cutMenu ? clips.find((c) => c.id === cutMenu.clipId) : undefined;
  const cutMenuPos = useMemo(() => {
    if (!cutMenu || !cutMenuClip) return null;
    const vw = typeof window !== 'undefined' ? window.innerWidth : 1024;
    const vh = typeof window !== 'undefined' ? window.innerHeight : 768;
    const width = Math.min(340, vw - 16);
    const estH = 385;
    const left = clamp(cutMenu.ax - width * 0.5, 8, Math.max(8, vw - width - 8));
    const top = cutMenu.ay - estH - 12 >= 8 ? cutMenu.ay - estH - 12 : clamp(cutMenu.ay + 18, 8, Math.max(8, vh - estH - 8));
    return { left, top, width };
  }, [cutMenu, cutMenuClip]);

  return (
    <div className="flex h-full min-h-0 flex-col bg-panel">
      {/* toolbar */}
      <div className="scroll-thin flex h-10 shrink-0 items-center gap-0.5 overflow-x-auto border-b border-line px-1.5">
        <IconBtn label="Split at playhead (S)" onClick={() => s().splitAtPlayhead()}>
          <Scissors size={16} />
        </IconBtn>
        <IconBtn label="Trim start to playhead (Q)" onClick={() => s().trimToPlayhead('start')}>
          <span className="font-mono text-[13px] font-semibold leading-none">[←</span>
        </IconBtn>
        <IconBtn label="Trim end to playhead (W)" onClick={() => s().trimToPlayhead('end')}>
          <span className="font-mono text-[13px] font-semibold leading-none">→]</span>
        </IconBtn>
        <IconBtn label="Duplicate (Ctrl+D)" disabled={!hasSel} onClick={() => s().duplicateSelected()}>
          <Copy size={15} />
        </IconBtn>
        <IconBtn label="Delete (Del) · Shift+Del closes the gap" disabled={!hasSel} onClick={(e) => s().removeClips(s().selection, e.shiftKey)}>
          <Trash2 size={15} />
        </IconBtn>
        {selClip && (
          <>
            <span className="mx-0.5 h-4 w-px shrink-0 bg-line" />
            <IconBtn label="Move layer up (render above)" onClick={() => s().moveClipLayer(selClip.id, -1)}>
              <ArrowUp size={14} />
            </IconBtn>
            <IconBtn label="Move layer down (render below)" onClick={() => s().moveClipLayer(selClip.id, 1)}>
              <ArrowDown size={14} />
            </IconBtn>
          </>
        )}
        <span className="mx-1 h-4 w-px shrink-0 bg-line" />
        <IconBtn label={snapping ? 'Snapping on' : 'Snapping off'} active={snapping} onClick={() => useStore.setState({ snapping: !snapping })}>
          <Magnet size={15} />
        </IconBtn>
        <IconBtn label="Toggle marker at playhead (Shift+Click clears all)" onClick={(e) => (e.shiftKey ? s().clearMarkers() : s().toggleMarker())}>
          <Bookmark size={14} />
        </IconBtn>
        <IconBtn
          label="Close gaps on active track"
          disabled={!targetTrackId}
          onClick={() => {
            if (targetTrackId) {
              s().closeTrackGaps(targetTrackId);
              s().toast('Closed track gaps', 'ok');
            }
          }}
        >
          <AlignStartHorizontal size={14} />
        </IconBtn>
        <div className="relative">
          <button type="button" onClick={() => setTrackMenu(!trackMenu)} className="flex h-8 shrink-0 items-center gap-1 rounded-lg px-2 text-[12px] text-muted hover:bg-hover hover:text-fg">
            <Plus size={14} /> {compact ? '' : 'Track'}
          </button>
          {trackMenu && (
            <>
              <div className="fixed inset-0 z-40" onClick={() => setTrackMenu(false)} />
              <div className="fixed z-50 mt-1 w-40 overflow-hidden rounded-xl border border-line-strong bg-raised py-1 shadow-2xl" style={{ transform: 'translateY(0)' }}>
                {(
                  [
                    ['video', 'Overlay track', Film],
                    ['text', 'Text track', Type],
                    ['audio', 'Audio track', AudioLines],
                  ] as const
                ).map(([k, label, Icon]) => (
                  <button
                    key={k}
                    type="button"
                    className="flex w-full items-center gap-2 px-3 py-2 text-left text-[12.5px] hover:bg-hover"
                    onClick={() => {
                      s().addTrack(k);
                      setTrackMenu(false);
                    }}
                  >
                    <Icon size={14} className="text-muted" /> {label}
                  </button>
                ))}
              </div>
            </>
          )}
        </div>
        <div className="flex-1" />
        {!compact && <span className="mr-2 shrink-0 whitespace-nowrap font-mono text-[11px] tabular-nums text-faint">{clips.length} {clips.length === 1 ? 'clip' : 'clips'} · {formatClock(duration)}</span>}
        <IconBtn label="Zoom out (−)" onClick={() => setZoomCentered(zoom / 1.4)}>
          <Minus size={15} />
        </IconBtn>
        {!compact && (
          <input
            type="range"
            aria-label="Timeline zoom"
            className="oc-range !w-28 shrink-0"
            min={Math.log(4)}
            max={Math.log(600)}
            step={0.01}
            value={zl}
            style={{ '--p': `${((zl - Math.log(4)) / (Math.log(600) - Math.log(4))) * 100}%` } as React.CSSProperties}
            onChange={(e) => setZoomCentered(Math.exp(Number(e.target.value)))}
          />
        )}
        <IconBtn label="Zoom in (+)" onClick={() => setZoomCentered(zoom * 1.4)}>
          <Plus size={15} />
        </IconBtn>
        <IconBtn label="Fit timeline (Shift+Z)" onClick={fit}>
          <Maximize2 size={14} />
        </IconBtn>
      </div>

      {/* tracks */}
      <div className="relative min-h-0 flex-1">
        <div
          ref={scrollRef}
          className={cx('scroll-thin relative h-full overflow-auto overscroll-contain', dropping && 'bg-accent/5')}
          onScroll={onTimelineScroll}
          onPointerDown={(e) => {
            if (e.target === e.currentTarget) userScrollUntil.current = performance.now() + 600;
          }}
          onTouchMove={() => {
            userScrollUntil.current = performance.now() + 600;
          }}
          onDragOver={(e) => {
            if (e.dataTransfer.types.includes('application/x-offcut-asset') || e.dataTransfer.types.includes('Files')) {
              e.preventDefault();
              e.dataTransfer.dropEffect = 'copy';
              if (!dropping) setDropping(true);
            }
          }}
          onDragLeave={() => setDropping(false)}
          onDrop={onDrop}
        >
          <div className="relative min-h-full" style={{ width: headerW + contentW }}>
            <div className="sticky top-0 z-30 flex border-b border-line bg-panel" style={{ height: RULER_H }}>
              <div className="sticky left-0 z-40 shrink-0 border-r border-line bg-panel" style={{ width: headerW }} />
              <div
                className="relative flex-1 cursor-col-resize"
                style={{ touchAction: 'none' }}
                onPointerDown={onRulerDown}
                onPointerMove={onRulerMove}
                onPointerUp={onRulerUp}
                onPointerCancel={onRulerUp}
              >
                <div className="ruler-ticks pointer-events-none absolute bottom-0 right-0 top-0" style={{ left: leadW, backgroundSize: `${(step * zoom) / 5}px 5px` }}>
                  {labels.map((t) => (
                    <span key={t} className="absolute top-0 h-full border-l border-line-strong pl-1 pt-0.5 font-mono text-[10px] text-faint" style={{ left: t * zoom }}>
                      {step < 1 ? `${t.toFixed(1)}s` : formatClock(t).replace(/\.0s$/, 's')}
                    </span>
                  ))}
                </div>
                {markers.map((mt) => (
                  <button
                    key={mt}
                    type="button"
                    title={`Marker ${formatClock(mt)} · Click to seek, double-click to remove`}
                    onClick={(e) => {
                      e.stopPropagation();
                      engine.seek(mt);
                    }}
                    onDoubleClick={(e) => {
                      e.stopPropagation();
                      s().toggleMarker(mt);
                    }}
                    className="kf-diamond absolute bottom-[3px] z-10 -ml-1 bg-warn shadow-[0_0_0_1px_rgba(0,0,0,0.8)]"
                    style={{ left: leadW + mt * zoom }}
                  />
                ))}
              </div>
            </div>

            {tracks.map((track, ti) => {
              const h = ROW_H[track.kind];
              const list = clips.filter((c) => c.trackId === track.id);
              const isMainVideo = track.kind === 'video' && track.id === mainVideoTrackId;
              const mainTrackEnd = isMainVideo ? list.reduce((m, c) => Math.max(m, clipEnd(c)), 0) : 0;
              const canUp = ti > 0 && (track.kind === 'audio' ? tracks[ti - 1].kind === 'audio' : tracks[ti - 1].kind !== 'audio');
              const canDown = ti < tracks.length - 1 && (track.kind === 'audio' ? tracks[ti + 1].kind === 'audio' : tracks[ti + 1].kind !== 'audio');
              const cutSeams =
                track.kind === 'video' && !track.locked
                  ? (() => {
                      const sorted = list
                        .filter((c) => c.type === 'video' || c.type === 'image')
                        .sort((a, b) => a.start - b.start);
                      const seams: { clip: Clip; x: number; hasTr: boolean; label: string; glyph: string }[] = [];
                      const tol = 1.5 / fps;
                      for (let i = 1; i < sorted.length; i++) {
                        const prev = sorted[i - 1];
                        const next = sorted[i];
                        if (Math.abs(clipEnd(prev) - next.start) <= tol && prev.duration * zoom >= 16 && next.duration * zoom >= 16) {
                          const trDef = next.transitionIn ? TRANSITIONS.find((t) => t.id === next.transitionIn!.type) : undefined;
                          seams.push({
                            clip: next,
                            x: leadW + next.start * zoom,
                            hasTr: !!next.transitionIn,
                            label: trDef ? `Transition: ${trDef.name} (click to edit)` : 'Add transition between clips',
                            glyph: trDef?.glyph ?? '⇄',
                          });
                        }
                      }
                      return seams;
                    })()
                  : [];
              return (
                <div key={track.id} className={cx('flex border-b border-line/70', track.kind === 'video' && 'bg-white/[0.012]')} style={{ height: h }}>
                  <TrackHeader track={track} isMainVideo={isMainVideo} compact={compact} width={headerW} height={h} canUp={canUp} canDown={canDown} onQuickAdd={handleQuickAdd} />
                  <div
                    ref={(el) => {
                      if (el) lanes.current.set(track.id, el);
                      else lanes.current.delete(track.id);
                    }}
                    className={cx('relative flex-1', track.hidden && 'opacity-40')}
                    onClick={(e) => {
                      if (e.target !== e.currentTarget) return;
                      setEdgeMenu(null);
                      setCutMenu(null);
                      engine.seek(timeAt(e.clientX));
                      getState().select([]);
                    }}
                  >
                    {list.map((clip) => (
                      <ClipView
                        key={clip.id}
                        clip={clip}
                        asset={clip.assetId ? assetMap.get(clip.assetId) : undefined}
                        zoom={zoom}
                        leadW={leadW}
                        rowH={h}
                        fps={fps}
                        selected={selection.includes(clip.id)}
                        locked={track.locked}
                        missing={!!clip.assetId && mediaTick >= 0 && !runtime.has(clip.assetId)}
                        onDown={onDown}
                        onMove={onMove}
                        onUp={onUp}
                        onCancel={onCancel}
                        onEdgeTap={onEdgeTap}
                      />
                    ))}
                    {cutSeams.map((seam) => {
                      const active = cutMenu?.clipId === seam.clip.id;
                      return (
                        <button
                          key={`cut:${seam.clip.id}`}
                          type="button"
                          title={seam.label}
                          aria-label={seam.label}
                          onPointerDown={(e) => e.stopPropagation()}
                          onClick={(e) => {
                            e.stopPropagation();
                            setEdgeMenu(null);
                            const r = e.currentTarget.getBoundingClientRect();
                            setCutMenu((cur) => (cur?.clipId === seam.clip.id ? null : { clipId: seam.clip.id, ax: r.left + r.width * 0.5, ay: r.top }));
                          }}
                          className={cx(
                            'absolute z-[24] flex h-[22px] w-[22px] -translate-x-1/2 items-center justify-center rounded-md text-[11px] font-bold shadow-md transition-transform hover:scale-110 active:scale-95',
                            seam.hasTr || active
                              ? 'border border-white/40 bg-accent text-accent-ink'
                              : 'border border-line-strong bg-panel/95 text-fg hover:border-accent hover:bg-accent hover:text-accent-ink',
                          )}
                          style={{ left: seam.x, top: (h - 22) * 0.5 }}
                        >
                          {seam.hasTr ? <span className="leading-none">{seam.glyph}</span> : <Plus size={12} strokeWidth={2.75} />}
                        </button>
                      );
                    })}
                    {isMainVideo && clips.length > 0 && !track.locked && (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          handleQuickAdd(track, true);
                        }}
                        title="Append video or image to Main track"
                        aria-label="Append video or image to Main track"
                        className="absolute top-[11px] flex h-[38px] w-[38px] items-center justify-center rounded-lg border border-line-strong bg-raised/90 text-fg shadow transition-colors hover:border-accent hover:bg-hover active:scale-95"
                        style={{ left: leadW + mainTrackEnd * zoom + 8 }}
                      >
                        <Plus size={18} strokeWidth={2.2} />
                      </button>
                    )}
                  </div>
                </div>
              );
            })}

            {clips.length === 0 && (
              <button type="button" onClick={onImport} className="absolute flex flex-col items-center justify-center gap-1 rounded-xl border border-dashed border-line-strong text-muted transition-colors hover:border-accent hover:text-fg" style={{ left: headerW + 12, top: RULER_H + 10, width: Math.min(viewW - headerW - 24, 520), height: 88 }}>
                <span className="flex items-center gap-2 text-[13px] font-medium text-fg">
                  <ImageIcon size={15} className="text-accent" /> Drop video, audio or images here
                </span>
                <span className="text-[11.5px]">or tap to import — files stay on this device</span>
              </button>
            )}

            {snapLine !== null && <div className="pointer-events-none absolute bottom-0 top-0 z-[14] w-px bg-fg/80" style={{ left: headerW + leadW + snapLine * zoom }} />}
          </div>
        </div>
        {edgeMenu && edgeMenuClip && edgeMenuPos && (
          <>
            <div className="fixed inset-0 z-[45]" onClick={() => setEdgeMenu(null)} />
            <div
              className="absolute z-[46] grid grid-cols-4 overflow-hidden rounded-xl border border-white/15 bg-[#0d6b63] text-white shadow-2xl"
              style={{ left: edgeMenuPos.left, top: edgeMenuPos.top, width: edgeMenuPos.width }}
            >
              {(edgeMenu.edge === 'l'
                ? ([
                    ['extendClipStart', 'Extend to Clip Start', ArrowLeftToLine],
                    ['extendTimelineStart', 'Extend to Timeline Start', ArrowLeftFromLine],
                    ['moveClipStart', 'Move to Clip Start', ChevronFirst],
                    ['moveTimelineStart', 'Move to Timeline Start', ChevronsLeft],
                  ] as const)
                : ([
                    ['extendClipEnd', 'Extend to Clip End', ArrowRightToLine],
                    ['extendTimelineEnd', 'Extend to Timeline End', ArrowRightFromLine],
                    ['moveClipEnd', 'Move to Clip End', ChevronLast],
                    ['moveTimelineEnd', 'Move to Timeline End', ChevronsRight],
                  ] as const)
              ).map(([action, label, Icon], idx) => (
                <button
                  key={action}
                  type="button"
                  onClick={() => {
                    s().clipEdgeAction(edgeMenuClip.id, action);
                    setEdgeMenu(null);
                  }}
                  className={cx(
                    'flex flex-col items-center justify-center gap-0.5 px-1.5 py-2 text-center text-[9.5px] font-medium leading-[1.15] hover:bg-white/15 active:bg-white/25',
                    idx > 0 && 'border-l border-white/15',
                  )}
                >
                  <Icon size={15} strokeWidth={2.2} />
                  <span>{label}</span>
                </button>
              ))}
            </div>
          </>
        )}
        {cutMenu && cutMenuClip && cutMenuPos && (
          <>
            <div className="fixed inset-0 z-[58]" onClick={() => setCutMenu(null)} />
            <div
              className="fixed z-[59] flex max-h-[min(395px,calc(100vh-16px))] flex-col overflow-hidden rounded-xl border border-line-strong bg-panel shadow-2xl"
              style={{ left: cutMenuPos.left, top: cutMenuPos.top, width: cutMenuPos.width }}
              onClick={(e) => e.stopPropagation()}
            >
              <div className="flex shrink-0 items-center justify-between border-b border-line px-3 py-2">
                <div className="min-w-0">
                  <div className="truncate text-[12px] font-semibold text-fg">Transition at Cut</div>
                  <div className="truncate text-[10.5px] text-muted">Into “{cutMenuClip.name}”</div>
                </div>
                <button type="button" aria-label="Close transition picker" onClick={() => setCutMenu(null)} className="flex h-6 w-6 items-center justify-center rounded-md text-muted hover:bg-hover hover:text-fg">
                  <X size={14} />
                </button>
              </div>
              <div className="shrink-0 space-y-2 border-b border-line bg-raised/50 px-3 py-2">
                <Slider
                  label="Duration"
                  value={cutMenuClip.transitionIn?.duration ?? 0.5}
                  min={0.1}
                  max={2}
                  step={0.05}
                  def={0.5}
                  format={(v) => `${v.toFixed(2)}s`}
                  onChange={(v) => {
                    if (cutMenuClip.transitionIn) s().updateClip(cutMenuClip.id, { transitionIn: { ...cutMenuClip.transitionIn, duration: v } }, { coalesce: 'cuttrd' });
                  }}
                />
              </div>
              <div className="scroll-thin min-h-0 flex-1 overflow-y-auto overscroll-contain p-2.5">
                <TransitionPicker
                  compact
                  allowNone
                  value={cutMenuClip.transitionIn?.type ?? null}
                  onSelect={(type) => {
                    const dur = cutMenuClip.transitionIn?.duration ?? 0.5;
                    s().updateClip(cutMenuClip.id, { transitionIn: type ? { type, duration: dur } : null });
                    if (type) {
                      const trName = TRANSITIONS.find((t) => t.id === type)?.name ?? type;
                      s().toast(`${trName} added`, 'ok');
                    }
                  }}
                />
              </div>
              <div className="grid shrink-0 grid-cols-2 gap-1.5 border-t border-line bg-panel px-2.5 py-2">
                <Btn
                  size="sm"
                  onClick={() => {
                    const tr = cutMenuClip.transitionIn ?? { type: 'shake' as const, duration: 0.5 };
                    const n = applyTransition(tr.type, tr.duration, true);
                    if (n) setCutMenu(null);
                  }}
                >
                  Apply to all cuts
                </Btn>
                <Btn
                  size="sm"
                  variant="ghost"
                  disabled={!cutMenuClip.transitionIn}
                  onClick={() => {
                    s().updateClip(cutMenuClip.id, { transitionIn: null });
                    setCutMenu(null);
                  }}
                >
                  Remove
                </Btn>
              </div>
            </div>
          </>
        )}
        <Playhead left={headerW + leadW} />
      </div>
    </div>
  );
}
