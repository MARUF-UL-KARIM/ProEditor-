import { Camera, ChevronFirst, ChevronLast, Film, Grid3x3, Maximize, Pause, Play, RotateCw, StepBack, StepForward, Upload } from 'lucide-react';
import { useEffect, useLayoutEffect, useRef, useState, type PointerEvent as RPointerEvent } from 'react';
import { create } from 'zustand';
import { saveFrameSnapshot } from '../lib/actions';
import { collectLayers } from '../lib/anim';
import { CANVAS_PRESETS } from '../lib/defaults';
import { engine } from '../lib/engine';
import { importFile } from '../lib/media';
import { fetchOrGenerateSampleClip } from '../lib/sampleClip';
import { clipValue, getState, projectDuration, useStore } from '../lib/store';
import { attachDragDelta } from '../lib/tracking/resolve';
import { useTrack } from '../lib/tracking/state';
import { formatTime } from '../lib/util';
import { TrackingOverlay } from './TrackingOverlay';
import { Btn, Color, cx, IconBtn, Segmented, Slider } from './ui';

type GuideMode = 'none' | 'grid' | 'safe';
const usePreviewUi = create<{ guide: GuideMode }>(() => ({ guide: 'none' }));

type Mode = 'move' | 'scale' | 'rotate';
interface Drag {
  mode: Mode;
  id: string;
  x0: number;
  y0: number;
  ox: number;
  oy: number;
  oscale: number;
  orot: number;
  cx: number;
  cy: number;
  d0: number;
  a0: number;
  moved: boolean;
}

function Overlay({ k }: { k: number }) {
  useStore((s) => s.project);
  useStore((s) => s.time);
  useStore((s) => s.mediaTick);
  const guide = usePreviewUi((s) => s.guide);
  const selection = useStore((s) => s.selection);
  const pw = useStore((s) => s.project.width);
  const ph = useStore((s) => s.project.height);
  const ref = useRef<HTMLDivElement>(null);
  const drag = useRef<Drag | null>(null);
  const [guides, setGuides] = useState<{ v: boolean; h: boolean }>({ v: false, h: false });
  const id = selection.length === 1 ? selection[0] : null;
  const box = id ? engine.boxOf(id) : null;
  const track = box ? box.layer.track : null;
  const trackTool = useTrack((s) => s.active && (s.tab === 'track' || s.tab === 'edit'));
  const trackBusy = useTrack((s) => s.phase !== 'idle');
  const editable = box && box.layer.clip.type !== 'audio' && box.layer.clip.type !== 'adjustment' && !track?.locked && !trackTool && !trackBusy && !box.layer.clip.attach?.cornerPin;

  const toProject = (e: { clientX: number; clientY: number }) => {
    const r = ref.current!.getBoundingClientRect();
    return { x: (e.clientX - r.left) / k, y: (e.clientY - r.top) / k };
  };

  const begin = (e: RPointerEvent, mode: Mode, clipId: string) => {
    const st = getState();
    const clip = st.project.clips.find((c) => c.id === clipId);
    const b = engine.boxOf(clipId);
    if (!clip || !b) return;
    const p = toProject(e);
    const lt = st.time - clip.start;
    (ref.current as HTMLElement).setPointerCapture(e.pointerId);
    drag.current = {
      mode,
      id: clipId,
      x0: p.x,
      y0: p.y,
      ox: clipValue(clip, 'x', lt),
      oy: clipValue(clip, 'y', lt),
      oscale: clipValue(clip, 'scale', lt),
      orot: clipValue(clip, 'rotation', lt),
      cx: b.cx,
      cy: b.cy,
      d0: Math.max(4, Math.hypot(p.x - b.cx, p.y - b.cy)),
      a0: Math.atan2(p.y - b.cy, p.x - b.cx),
      moved: false,
    };
  };

  const onStageDown = (e: RPointerEvent) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    if (trackBusy) return;
    const p = toProject(e);
    const hit = engine.hitTest(p.x, p.y);
    if (!hit) {
      getState().select([]);
      return;
    }
    if (!getState().selection.includes(hit) || getState().selection.length > 1) getState().select([hit]);
    if (trackTool) return;
    begin(e, 'move', hit);
  };

  const onMove = (e: RPointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const p = toProject(e);
    const st = getState();
    if (!d.moved) {
      if (Math.hypot(p.x - d.x0, p.y - d.y0) * k < 3) return;
      d.moved = true;
      engine.pause();
      st.beginGesture();
    }
    const o = { history: false };
    if (d.mode === 'move') {
      const clip = st.project.clips.find((c) => c.id === d.id);
      const [mx, my] = clip?.attach ? attachDragDelta(st.project, clip, st.time, p.x - d.x0, p.y - d.y0, collectLayers(st.project, st.time)) : [p.x - d.x0, p.y - d.y0];
      let nx = d.ox + mx / pw;
      let ny = d.oy + my / ph;
      const g = clip?.attach ? { v: false, h: false } : { v: Math.abs(nx) < 0.012, h: Math.abs(ny) < 0.012 };
      if (g.v) nx = 0;
      if (g.h) ny = 0;
      setGuides(g);
      st.setAnimated(d.id, 'x', nx, o);
      st.setAnimated(d.id, 'y', ny, o);
    } else if (d.mode === 'scale') {
      const dist = Math.hypot(p.x - d.cx, p.y - d.cy);
      st.setAnimated(d.id, 'scale', Math.min(10, Math.max(0.05, (d.oscale * dist) / d.d0)), o);
    } else {
      let deg = d.orot + ((Math.atan2(p.y - d.cy, p.x - d.cx) - d.a0) * 180) / Math.PI;
      deg = ((((deg + 180) % 360) + 360) % 360) - 180;
      for (const snapTo of [-180, -90, 0, 90, 180]) if (Math.abs(deg - snapTo) < 3) deg = snapTo;
      st.setAnimated(d.id, 'rotation', deg, o);
    }
  };
  const onUp = () => {
    drag.current = null;
    setGuides({ v: false, h: false });
  };

  const handle = "absolute h-3.5 w-3.5 rounded-full border-2 border-ink bg-fg shadow before:absolute before:-inset-3 before:content-['']";
  return (
    <div ref={ref} className="absolute inset-0" style={{ touchAction: 'none' }} onPointerDown={onStageDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp}>
      {guide === 'grid' && (
        <div className="pointer-events-none absolute inset-0">
          <div className="absolute inset-y-0 left-1/3 w-px bg-white/30" />
          <div className="absolute inset-y-0 left-2/3 w-px bg-white/30" />
          <div className="absolute inset-x-0 top-1/3 h-px bg-white/30" />
          <div className="absolute inset-x-0 top-2/3 h-px bg-white/30" />
        </div>
      )}
      {guide === 'safe' && (
        <div className="pointer-events-none absolute inset-0">
          <div className="absolute inset-x-0 top-0 h-[14%] bg-black/35" />
          <div className="absolute inset-x-0 bottom-0 h-[21%] bg-black/35" />
          <div className="absolute bottom-[21%] right-0 top-[14%] w-[15%] bg-black/35" />
          <div className="absolute bottom-[21%] left-[4%] right-[15%] top-[14%] rounded border border-dashed border-accent/70">
            <span className="absolute left-1.5 top-1 rounded bg-black/60 px-1 text-[9px] text-accent">Safe Zone</span>
          </div>
        </div>
      )}
      {guides.v && <div className="pointer-events-none absolute inset-y-0 left-1/2 w-px bg-accent" />}
      {guides.h && <div className="pointer-events-none absolute inset-x-0 top-1/2 h-px bg-accent" />}
      {box && editable && (
        <div
          className="pointer-events-none absolute border-[1.5px] border-fg/90"
          style={{ left: (box.cx - box.w / 2) * k, top: (box.cy - box.h / 2) * k, width: box.w * k, height: box.h * k, transform: `rotate(${box.rotation}deg)` }}
        >
          {(['-left-2 -top-2', '-right-2 -top-2', '-left-2 -bottom-2', '-right-2 -bottom-2'] as const).map((pos) => (
            <div
              key={pos}
              className={cx(handle, pos, 'pointer-events-auto cursor-nwse-resize')}
              onPointerDown={(e) => {
                e.stopPropagation();
                begin(e, 'scale', box.layer.clip.id);
              }}
            />
          ))}
          <div
            className={cx('pointer-events-auto absolute left-1/2 flex h-6 w-6 -translate-x-1/2 cursor-grab items-center justify-center rounded-full border-2 border-ink bg-fg text-ink shadow', (box.cy + box.h / 2) * k > ph * k - 26 && Math.abs(box.rotation) < 20 ? 'bottom-3' : '-bottom-9')}
            onPointerDown={(e) => {
              e.stopPropagation();
              begin(e, 'rotate', box.layer.clip.id);
            }}
          >
            <RotateCw size={11} strokeWidth={3} />
          </div>
        </div>
      )}
    </div>
  );
}

export function Preview({ onImport }: { onImport?: () => void } = {}) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const pw = useStore((s) => s.project.width);
  const ph = useStore((s) => s.project.height);
  const empty = useStore((s) => s.project.clips.length === 0);
  const compareOriginal = useStore((s) => s.compareOriginal);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [loadingSample, setLoadingSample] = useState(false);

  const loadSample = async () => {
    if (loadingSample) return;
    setLoadingSample(true);
    try {
      const file = await fetchOrGenerateSampleClip();
      const asset = await importFile(file);
      if (asset) getState().addClipFromAsset(asset.id);
    } catch {
      getState().toast('Could not generate sample clip in this browser', 'error');
    } finally {
      setLoadingSample(false);
    }
  };

  useLayoutEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const measure = () => {
      const aw = el.clientWidth - 24;
      const ah = el.clientHeight - 24;
      const s = Math.max(0.01, Math.min(aw / pw, ah / ph));
      setSize({ w: Math.floor(pw * s), h: Math.floor(ph * s) });
    };
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    measure();
    return () => ro.disconnect();
  }, [pw, ph]);

  useEffect(() => {
    if (!canvas.current) return;
    engine.attach(canvas.current);
    return () => engine.detach();
  }, []);

  useEffect(() => {
    if (!size.w) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cap = Math.min(1, 1600 / Math.max(size.w * dpr, size.h * dpr));
    engine.resize(size.w * dpr * cap, size.h * dpr * cap);
  }, [size.w, size.h]);

  return (
    <div ref={wrap} className="stage-bg relative flex min-h-0 flex-1 items-center justify-center overflow-hidden">
      <div className="relative shadow-[0_18px_60px_rgba(0,0,0,0.6),0_0_0_1px_var(--color-line)]" style={{ width: size.w, height: size.h }}>
        <canvas ref={canvas} className="block h-full w-full bg-black" />
        <Overlay k={size.w / pw} />
        <TrackingOverlay k={size.w / pw} />
        {compareOriginal && !empty && (
          <div className="pointer-events-none absolute left-2.5 top-2.5 rounded-md border border-white/15 bg-black/70 px-2 py-0.5 text-[10.5px] font-medium uppercase tracking-wider text-fg">
            Original
          </div>
        )}
        {empty && (
          <div className="pointer-events-auto absolute inset-0 z-10 flex flex-col items-center justify-center gap-3 bg-ink/55 p-4 text-center backdrop-blur-[2px]">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl border border-line bg-raised text-accent">
              <Film size={20} strokeWidth={1.75} />
            </div>
            <div className="space-y-1">
              <h2 className="font-display text-[17px] font-semibold tracking-tight text-fg">Start your edit</h2>
              <p className="mx-auto max-w-[230px] text-[11.5px] leading-relaxed text-muted">
                Import video, audio or photos — edited locally with zero uploads.
              </p>
            </div>
            <div className="flex flex-wrap items-center justify-center gap-2 pt-0.5">
              {onImport && (
                <Btn variant="primary" size="md" onClick={onImport}>
                  <Upload size={14} /> Import Media
                </Btn>
              )}
              <Btn size="md" disabled={loadingSample} onClick={() => void loadSample()}>
                {loadingSample ? 'Preparing…' : 'Try Sample'}
              </Btn>
            </div>
          </div>
        )}
        {engine.error && <div className="absolute inset-0 flex items-center justify-center bg-black/80 p-4 text-center text-[12px] text-danger">{engine.error}</div>}
      </div>
    </div>
  );
}

export function Transport({ compact }: { compact: boolean }) {
  const time = useStore((s) => s.time);
  const playing = useStore((s) => s.playing);
  const project = useStore((s) => s.project);
  const guide = usePreviewUi((s) => s.guide);
  const duration = projectDuration(project);
  const fps = project.fps;
  const [ratioOpen, setRatioOpen] = useState(false);
  const ratio = CANVAS_PRESETS.find((p) => p.w === project.width && p.h === project.height);
  const bgMode = project.bgMode ?? 'solid';
  const stepF = (n: number) => {
    engine.pause();
    engine.seek(Math.round(getState().time * fps + n) / fps);
  };
  const cycleGuide = () => {
    const next: GuideMode = guide === 'none' ? 'grid' : guide === 'grid' ? 'safe' : 'none';
    usePreviewUi.setState({ guide: next });
  };
  return (
    <div className="relative flex h-11 shrink-0 items-center gap-1 border-t border-line bg-panel px-2">
      <div className="flex min-w-0 flex-1 items-center gap-1 whitespace-nowrap">
        <span className="font-mono text-[12px] tabular-nums text-fg">{formatTime(time, fps)}</span>
        <span className="font-mono text-[11px] tabular-nums text-faint">/ {compact ? formatTime(duration, fps).slice(0, 5) : formatTime(duration, fps)}</span>
      </div>
      <div className="flex items-center gap-0.5">
        {!compact && (
          <IconBtn label="Go to start (Home)" onClick={() => engine.seek(0)}>
            <ChevronFirst size={17} />
          </IconBtn>
        )}
        <IconBtn label="Previous frame (←)" onClick={() => stepF(-1)}>
          <StepBack size={15} />
        </IconBtn>
        <button
          type="button"
          aria-label={playing ? 'Pause' : 'Play'}
          title="Play / pause (Space)"
          onClick={() => engine.toggle()}
          className="mx-1 flex h-9 w-9 items-center justify-center rounded-full bg-fg text-ink transition-transform hover:scale-105 active:scale-95"
        >
          {playing ? <Pause size={16} fill="currentColor" /> : <Play size={16} fill="currentColor" className="ml-0.5" />}
        </button>
        <IconBtn label="Next frame (→)" onClick={() => stepF(1)}>
          <StepForward size={15} />
        </IconBtn>
        {!compact && (
          <IconBtn label="Go to end (End)" onClick={() => engine.seek(duration)}>
            <ChevronLast size={17} />
          </IconBtn>
        )}
      </div>
      <div className="flex flex-1 items-center justify-end gap-0.5">
        <IconBtn label={guide === 'none' ? 'Grid & safe zone guides' : guide === 'grid' ? 'Guide: Rule of 3rds' : 'Guide: 9:16 Safe zone'} active={guide !== 'none'} onClick={cycleGuide}>
          <Grid3x3 size={14} />
        </IconBtn>
        <IconBtn label="Save current frame as PNG" onClick={() => void saveFrameSnapshot()}>
          <Camera size={14} />
        </IconBtn>
        <button type="button" onClick={() => setRatioOpen(!ratioOpen)} className="flex h-7 items-center gap-1 rounded-lg border border-line px-1.5 font-mono text-[11px] text-muted hover:border-line-strong hover:text-fg" title="Canvas size & background">
          <span className="block rounded-[2px] border border-current" style={{ width: project.width >= project.height ? 12 : 12 * (project.width / project.height), height: project.height > project.width ? 12 : 12 * (project.height / project.width) }} />
          {ratio?.label ?? `${project.width}×${project.height}`}
        </button>
        {!compact && (
          <IconBtn label="Fullscreen preview" onClick={() => document.querySelector('.stage-bg')?.requestFullscreen?.()}>
            <Maximize size={15} />
          </IconBtn>
        )}
        {ratioOpen && (
          <>
            <div className="fixed inset-0 z-40" onClick={() => setRatioOpen(false)} />
            <div className="absolute bottom-full right-2 z-50 mb-1 w-64 overflow-hidden rounded-xl border border-line-strong bg-raised py-1 shadow-2xl">
              {CANVAS_PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => {
                    getState().setCanvas(p.w, p.h);
                    setRatioOpen(false);
                  }}
                  className={cx('flex w-full items-center gap-3 px-3 py-1.5 text-left hover:bg-hover', ratio?.id === p.id && 'text-accent')}
                >
                  <span className="flex w-5 justify-center">
                    <span className="block rounded-[2px] border border-current" style={{ width: p.w >= p.h ? 15 : 15 * (p.w / p.h), height: p.h > p.w ? 15 : 15 * (p.h / p.w) }} />
                  </span>
                  <span className="font-mono text-[12px]">{p.label}</span>
                  <span className="truncate text-[11px] text-muted">{p.hint}</span>
                </button>
              ))}
              <div className="mt-1 space-y-2 border-t border-line px-3 py-2">
                <div className="flex items-center justify-between text-[11px] text-muted">
                  <span>Canvas fill</span>
                  <Color value={project.background} onChange={(v) => getState().patchProject({ background: v })} label="Canvas background colour" />
                </div>
                <Segmented
                  value={bgMode}
                  onChange={(v) => getState().patchProject({ bgMode: v })}
                  options={[
                    { value: 'solid', label: 'Solid' },
                    { value: 'gradient', label: 'Gradient' },
                    { value: 'blur', label: 'Blur Video' },
                  ]}
                />
                {bgMode === 'gradient' && (
                  <div className="space-y-1.5 pt-0.5">
                    <div className="flex items-center justify-between text-[11px] text-muted">
                      <span>Second colour</span>
                      <Color value={project.bgColor2 ?? '#1a1b24'} onChange={(v) => getState().patchProject({ bgColor2: v })} label="Gradient second colour" />
                    </div>
                    <Slider label="Angle" value={project.bgAngle ?? 135} min={0} max={360} def={135} format={(v) => `${v}°`} onChange={(v) => getState().patchProject({ bgAngle: v })} />
                  </div>
                )}
                {bgMode === 'blur' && (
                  <Slider label="Backdrop blur" value={project.bgBlur ?? 45} min={5} max={100} def={45} format={(v) => `${v}%`} onChange={(v) => getState().patchProject({ bgBlur: v })} />
                )}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
