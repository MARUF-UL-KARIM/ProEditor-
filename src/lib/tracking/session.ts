// Analysis sessions: decode the clip frame by frame from the playhead, run the chosen tracker, show live results and
// commit a tracking segment to the clip. Mirrors the reference life-cycle:
//   preparing → analyzing → (stopping) → committing → idle
//
// When Edge Track is enabled, Pass 1 runs Edge Tracking across the clip; if any segments are missed/skipped
// (init low-detail, internal searching gaps, or early loss before the clip end), Pass 2 automatically runs
// Normal Tracking on those missed sections so the entire range is tracked seamlessly.
import type { Clip, ClipTracking, TrackSegment, TrackSettings } from '../../types';
import { collectLayers } from '../anim';
import { engine } from '../engine';
import { runtime } from '../runtime';
import { ensureSegmenter, segmentStill, segmenterState } from '../segmenter';
import { getState } from '../store';
import { once } from '../util';
import {
  cancelWorkerClip,
  disposeTracker,
  initTracker,
  runClipInWorker,
  stepTracker,
  warmObjectTracker,
  type MaskPayload,
  type StepResult,
  type WorkerAlignSpec,
  type WorkerClipProgress,
} from './client';
import { sampleEdgePreview } from './edgePreview';
import { analysisSize, openFrameSource, snapshotVideoFrame, type FrameAlign, type FrameSource } from './frames';
import { quadCx, quadCy, quadSize } from './math';
import { absorbLockDraft } from './lock';
import { addSegment, DEFAULT_ADJUST, makeSegment, segEnd, segmentAt, segStart } from './motion';
import { assetAspect, attachTarget, isPointOnlyTarget, makeAttach, targetPose } from './resolve';
import { detectEntities, detectEntitiesROI, ensureLandmarker, LANDMARKS, landmarkerReady, SemanticTracker } from './semantic';
import { conformRegion, defaultRegion, dualQuad, effectiveSettings, FULL_FRAME, isSemantic, trackState, useTrack, type LiveTrack } from './state';
import { FpsMeter, demoteRepeatedLocks } from './guard';

const MESSAGES: Record<string, string> = {
  'low-detail': 'Low detail. Try a different area or adjust settings',
  'no-entity': 'The selected subject or points could not be tracked. Choose a clearer frame and select them again.',
  'no-colour': 'Tracker failed. Try a different area or adjust settings',
};

let cancel = false;

const yieldCh = typeof MessageChannel !== 'undefined' ? new MessageChannel() : null;
const yieldQueue: (() => void)[] = [];
if (yieldCh) {
  yieldCh.port1.onmessage = () => {
    const fn = yieldQueue.shift();
    fn?.();
  };
}
const uiYield = () =>
  yieldCh
    ? new Promise<void>((r) => {
        yieldQueue.push(r);
        yieldCh.port2.postMessage(null);
      })
    : new Promise<void>((r) => setTimeout(r, 0));

/** Source time (seconds into the media file) under the playhead for a clip. */
export function sourceTimeOf(clip: Clip, t: number): number {
  return clip.inPoint + Math.min(clip.duration, Math.max(0, t - clip.start)) * clip.speed;
}
export const projectTimeOf = (clip: Clip, src: number) => clip.start + (src - clip.inPoint) / clip.speed;

/** The selector for a clip as the chosen tracker wants it. */
export function regionFor(clip: Clip, aspect: number, settings: TrackSettings = trackState().settings): number[] {
  const s = effectiveSettings(settings);
  if (s.tracker === 'frame') return FULL_FRAME.slice();
  const saved = trackState().regions[clip.id];
  if (s.tracker === 'dual') {
    if (saved && saved.length === 8) {
      return dualQuad((saved[0] + saved[6]) / 2, (saved[1] + saved[7]) / 2, (saved[2] + saved[4]) / 2, (saved[3] + saved[5]) / 2, aspect);
    }
    return dualQuad(0.4, 0.5, 0.6, 0.5, aspect);
  }
  return conformRegion(saved ?? defaultRegion(aspect), s.shape, aspect);
}

export function stopTracking() {
  const ui = trackState();
  if (ui.phase === 'analyzing' || ui.phase === 'preparing') {
    cancel = true;
    cancelWorkerClip();
    ui.patch({ phase: 'stopping', status: 'Stopping…' });
  }
}

function makePreviewCanvas(w: number, h: number) {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { alpha: false });
  const imgData = ctx ? ctx.createImageData(w, h) : null;
  return {
    canvas,
    paint(buf: ArrayBuffer | undefined) {
      if (!buf || !ctx || !imgData) return;
      imgData.data.set(new Uint8ClampedArray(buf));
      ctx.putImageData(imgData, 0, 0);
    },
  };
}

function appendWorkerBatch(
  live: LiveTrack,
  batch: { t?: number[]; q?: number[]; c?: number[]; s?: (0 | 1)[]; p?: number[] },
  minT = -Infinity,
) {
  if (!batch.t?.length) return;
  const bt = batch.t;
  const bq = batch.q ?? [];
  const bc = batch.c ?? [];
  const bs = batch.s ?? [];
  const bp = batch.p ?? [];
  for (let i = 0; i < bt.length; i++) {
    if (bt[i] <= minT) continue;
    live.t.push(bt[i]);
    const qBase = i * 8;
    for (let k = 0; k < 8; k++) live.q.push(bq[qBase + k]);
    live.c.push(bc[i]);
    live.s.push(bs[i]);
    if (live.p) live.p.push(bp[i * 2] ?? 0, bp[i * 2 + 1] ?? 0);
  }
}

export interface TrackRun {
  /** stop at this source time instead of the end of the clip */
  until?: number;
  /** start here instead of at the playhead (source time) */
  from?: number;
  region?: number[];
}

/** Initialise a Normal Tracker for Pass-2 fallback, gracefully falling back to advanced Flow if Object/Features cannot init. */
async function initNormalFallback(
  preferred: TrackSettings,
  quad: number[],
  frame: ImageData,
  mask: MaskPayload | null,
): Promise<{ settings: TrackSettings; error: string | null; points: Float32Array | null }> {
  const normalPref = effectiveSettings({ ...preferred, edgeTrack: false, flowMode: 'advanced' });
  if (normalPref.tracker === 'object') {
    try {
      await warmObjectTracker();
      const res = await initTracker(normalPref, quad, frame, mask);
      if (!res.error) return { settings: normalPref, error: null, points: res.points ?? null };
    } catch {
      // Fall through to Flow on offline/low-end devices where ONNX fails
    }
  } else {
    const res = await initTracker(normalPref, quad, frame, mask);
    if (!res.error) return { settings: normalPref, error: null, points: res.points ?? null };
  }
  const flowFallback = effectiveSettings({ ...preferred, edgeTrack: false, tracker: 'flow', flowMode: 'advanced', shape: 'circle' });
  const res = await initTracker(flowFallback, quad, frame, mask);
  return { settings: flowFallback, error: res.error, points: res.points ?? null };
}

/** Track the selected region forward from the playhead. Resolves when the segment has been committed. */
export async function startTracking(clipId: string, run: TrackRun = {}): Promise<boolean> {
  const ui = trackState();
  if (ui.phase !== 'idle') return false;
  const st = getState();
  const clip = st.project.clips.find((c) => c.id === clipId);
  if (!clip || clip.type !== 'video' || !clip.assetId) {
    st.toast('Select a video clip to track', 'error');
    return false;
  }
  const asset = st.project.assets.find((a) => a.id === clip.assetId);
  if (!asset || !runtime.has(asset.id)) {
    st.toast('This clip is offline — re-import its media to track it', 'error');
    return false;
  }
  engine.pause();
  const settings = effectiveSettings(ui.settings);
  const aspect = assetAspect(st.project, clip);
  const srcEnd = Math.min(clip.inPoint + clip.duration * clip.speed, asset.duration || Infinity);
  const srcStart = run.from ?? sourceTimeOf(clip, st.time);
  const limit = Math.min(srcEnd, run.until ?? srcEnd);
  if (limit - srcStart < 2 / 30) {
    st.toast('Not enough video here. Move the playhead earlier.', 'error');
    return false;
  }
  const region = run.region ?? regionFor(clip, aspect, settings);
  const semantic = isSemantic(settings.tracker) ? settings.tracker : null;

  cancel = false;
  // Real, measured tracking speed (completed tracker steps only)
  const fps = new FpsMeter(12);
  ui.patch({ phase: 'preparing', status: 'Preparing…', progress: 0, frames: 0, speed: 0, live: null, detected: null });
  let source: FrameSource | null = null;
  let live: LiveTrack | null = null;
  let lost = false;
  let failure: string | null = null;
  let frameDuration = 1 / 30;
  let edgeInitFailed = false;
  let useMask = settings.mask !== 'none' && !semantic;

  let activeSettings = settings;
  let align: FrameAlign | undefined;
  const rt = runtime.get(asset.id);
  const { w: anaW, h: anaH } = analysisSize(asset, settings.resolution);
  try {
    if (!run.from && !clip.reversed) {
      const previewEl = engine.videoFor(clipId);
      if (previewEl) {
        if (previewEl.seeking) await once(previewEl, ['seeked', 'error'], 1200);
        if (previewEl.readyState < 2) await once(previewEl, ['loadeddata', 'canplay', 'seeked', 'error'], 800);
        const snap = snapshotVideoFrame(previewEl, anaW, anaH);
        if (snap) {
          const ct = previewEl.currentTime;
          const aroundSec = Number.isFinite(ct) && ct >= 0 && Math.abs(ct - srcStart) < 1.5 ? ct : srcStart;
          const rw = Math.max(region[0], region[2], region[4], region[6]) - Math.min(region[0], region[2], region[4], region[6]);
          const rh = Math.max(region[1], region[3], region[5], region[7]) - Math.min(region[1], region[3], region[5], region[7]);
          align = { ref: snap, aroundSec, anchorSec: srcStart, roi: [quadCx(region), quadCy(region), rw || quadSize(region, aspect), rh || quadSize(region, aspect)] };
        }
      }
    }
    let warmStrongPromise: Promise<void> | null = null;
    if (semantic) {
      ui.patch({ status: 'Loading the landmark model…' });
      await ensureLandmarker(semantic);
    } else if (activeSettings.tracker === 'object' && !activeSettings.edgeTrack) {
      ui.patch({ status: 'Loading the object tracker…' });
      try {
        await warmObjectTracker();
      } catch (e) {
        console.warn('object tracker load failed, falling back to flow', e);
        activeSettings = effectiveSettings({ ...activeSettings, tracker: 'flow', flowMode: 'advanced' });
      }
    } else if (activeSettings.edgeTrack && activeSettings.strongTracker && (useMask || typeof VideoDecoder === 'undefined')) {
      // Overlap ONNX WASM/NanoTrack warmup with mask prep + clip decode open
      warmStrongPromise = warmObjectTracker().catch(() => undefined);
    }
    if (useMask) {
      ui.patch({ status: 'Preparing the tracking mask…' });
      await ensureSegmenter();
      if (segmenterState() !== 'ready') {
        useMask = false;
        st.toast('Tracking masks are unavailable. Continuing without a mask.', 'error');
      }
    }

    let ranWorkerClip = false;
    if (!semantic && !useMask && typeof VideoDecoder !== 'undefined' && rt) {
      ui.patch({ status: 'Opening the clip…' });
      const preview = makePreviewCanvas(anaW, anaH);
      const workerAlign: WorkerAlignSpec | undefined = align
        ? {
            refData: align.ref.data.slice().buffer,
            refW: align.ref.width,
            refH: align.ref.height,
            aroundSec: align.aroundSec,
            anchorSec: align.anchorSec,
            roi: align.roi,
          }
        : undefined;
      try {
        const res = await runClipInWorker(
          {
            file: rt.file,
            w: anaW,
            h: anaH,
            srcStart,
            limit,
            settings: activeSettings,
            quad: region,
            align: workerAlign,
          },
          (msg: WorkerClipProgress) => {
            if (msg.init) {
              live = {
                clipId,
                t: [msg.t0!],
                q: region.slice(),
                c: [1],
                s: [0],
                p: [0, 0],
                roi: region.slice(),
                points: msg.points ?? null,
                state: 0,
              };
              preview.paint(msg.previewRgba);
              engine.setTrackingFrame(clipId, preview.canvas);
              engine.invalidate();
              ui.patch({ phase: 'analyzing', status: settings.edgeTrack ? 'Edge tracking' : 'Analyzing', live, tick: 1 });
              return;
            }
            if (!live) return;
            appendWorkerBatch(live, msg);
            if (msg.roi) live.roi = msg.roi;
            if (msg.points !== undefined) live.points = msg.points;
            if (msg.state !== undefined) live.state = msg.state;
            if (msg.previewRgba) {
              preview.paint(msg.previewRgba);
              engine.invalidate();
            }
            useTrack.setState((s) => ({
              tick: s.tick + 1,
              frames: live!.t.length - 1,
              progress: msg.progress ?? s.progress,
              speed: msg.fps ?? s.speed,
              status: msg.state ? 'Searching' : settings.edgeTrack ? 'Edge tracking' : 'Analyzing',
            }));
          },
        );
        const curLive = live as LiveTrack | null;
        if (res.edgeInitFailed) {
          edgeInitFailed = true;
        } else if (curLive) {
          appendWorkerBatch(curLive, res);
          curLive.roi = res.roi;
          curLive.points = res.points;
          curLive.state = res.state;
          frameDuration = res.frameDuration || frameDuration;
          lost = res.lost;
        }
        ranWorkerClip = true;
      } catch (workerErr) {
        const code = (workerErr as { code?: string })?.code;
        if (code === 'fallback-main-source' && !live) {
          engine.setTrackingFrame(clipId, null);
        } else {
          const msg = workerErr instanceof Error ? workerErr.message : String(workerErr);
          throw new Error(MESSAGES[msg] ?? msg);
        }
      }
    }

    if (!ranWorkerClip && !cancel) {
      ui.patch({ status: 'Opening the clip…' });
      source = await openFrameSource(asset, srcStart, settings.resolution, align);
      if (warmStrongPromise) await warmStrongPromise;
      const t0 = await source.next();
      if (t0 === null) throw new Error('No frames could be read from this clip');
      source.syncCanvas?.();
      engine.setTrackingFrame(clipId, source.canvas);
      frameDuration = source.frameDuration;
      const maskOf = (src: FrameSource): MaskPayload | null => {
        if (!useMask) return null;
        src.syncCanvas?.();
        return segmentStill(src.canvas);
      };

    let tracker: SemanticTracker | null = null;
    let first: StepResult | null = null;
    let initPoints: Float32Array | null = null;
    if (semantic) {
      tracker = new SemanticTracker(semantic, settings.selection, settings.landmark, aspect);
      const img0 = source.read();
      let entities = detectEntities(semantic, img0, aspect);
      if (!entities.length) entities = detectEntities(semantic, img0, aspect);
      const r = tracker.init(entities, [quadCx(region), quadCy(region)], region, img0);
      failure = r.error;
      first = r.first;
    } else {
      const initRes = await initTracker(activeSettings, region, source.read(), maskOf(source));
      if (initRes.error && activeSettings.edgeTrack) {
        // Pass 1 Edge Track could not detect initial edges: hand off directly to Pass 2 Normal Tracking
        edgeInitFailed = true;
      } else {
        failure = initRes.error;
        initPoints = initRes.points ?? null;
      }
    }
    if (failure) throw new Error(MESSAGES[failure] ?? failure);

    if (!edgeInitFailed) {
      const q0 = first ? first.quad : region;
      const marks = semantic ? LANDMARKS[semantic] : null;
      const initLm: Record<string, number[]> | undefined =
        marks && first?.points
          ? Object.fromEntries(marks.map((m, idx) => [m.id, [first.points![idx * 3] ?? quadCx(q0), first.points![idx * 3 + 1] ?? quadCy(q0)]]))
          : undefined;
      const initEq = semantic && settings.selection === 'points' && first?.entityQuad ? first.entityQuad.slice() : undefined;
      live = {
        clipId,
        t: [t0],
        q: q0.slice(),
        c: [1],
        s: [0],
        p: first?.tilt ? [first.tilt[0], first.tilt[1]] : [0, 0],
        ...(initLm ? { lm: initLm } : {}),
        ...(initEq ? { eq: initEq } : {}),
        roi: first ? first.roi : region,
        points: first?.points ?? initPoints,
        state: 0,
      };
      ui.patch({ phase: 'analyzing', status: settings.edgeTrack ? 'Edge tracking' : 'Analyzing', live, tick: 1 });

      const began = performance.now();
      let lastUi = 0;
      let n = 0;

      if (tracker) {
        let pendingNext: Promise<number | null> = source.next();
        lastUi = began;
        while (!cancel) {
          const t = await pendingNext;
          if (t === null || t > limit + 1e-4) break;
          n++;
          const preNow = performance.now();
          const wantUi = n > 1 && preNow - lastUi >= 250;
          if (wantUi) source.syncCanvas?.();
          const img = source.read();
          pendingNext = source.next();

          const crop = tracker.predictCrop(img);
          let entities = detectEntitiesROI(semantic!, img, aspect, crop);
          if (!entities.length && tracker.missCount % 3 === 1) {
            entities = detectEntities(semantic!, img, aspect);
          }
          const r = tracker.step(entities, img);
          fps.mark();
          live.t.push(t);
          for (let k = 0; k < 8; k++) live.q.push(r.quad[k]);
          live.c.push(r.conf);
          live.s.push(r.state);
          if (live.p) live.p.push(r.tilt?.[0] ?? 0, r.tilt?.[1] ?? 0);
          if (live.lm && marks) {
            for (let k = 0; k < marks.length; k++) {
              const id = marks[k].id;
              const px = r.points && k * 3 + 1 < r.points.length ? r.points[k * 3] : (live.lm[id][live.lm[id].length - 2] ?? quadCx(r.quad));
              const py = r.points && k * 3 + 1 < r.points.length ? r.points[k * 3 + 1] : (live.lm[id][live.lm[id].length - 1] ?? quadCy(r.quad));
              live.lm[id].push(px, py);
            }
          }
          if (live.eq) {
            const srcEq = r.entityQuad ?? r.quad;
            for (let k = 0; k < 8; k++) live.eq.push(srcEq[k]);
          }
          live.roi = r.roi;
          live.points = r.points;
          live.state = r.state;
          if (r.lost) {
            lost = true;
            break;
          }
          if (wantUi) {
            useTrack.setState((s) => ({
              tick: s.tick + 1,
              frames: live!.t.length - 1,
              progress: Math.min(1, (t - srcStart) / (limit - srcStart)),
              speed: fps.fps,
              status: r.state ? 'Searching' : 'Analyzing',
            }));
            engine.invalidate();
            await uiYield();
            lastUi = performance.now();
          } else if (n % 4 === 0) {
            await uiYield();
          }
        }
      } else {
        // Pipelined decode + worker tracking + overlapped HUD update
        let pendingNext: Promise<number | null> = source.next();
        lastUi = began;
        while (!cancel) {
          const t = await pendingNext;
          if (t === null || t > limit + 1e-4) break;
          n++;
          const preNow = performance.now();
          const wantUi = n > 1 && preNow - lastUi >= 260;
          if (wantUi) source.syncCanvas?.();
          const msk = useMask && n % 6 === 0 ? maskOf(source) : undefined;
          const img = source.read();
          pendingNext = source.next();
          const stepPromise = stepTracker(img, msk);
          if (wantUi) {
            const lastT = live.t[live.t.length - 1];
            const lastState = live.state;
            useTrack.setState((s) => ({
              tick: s.tick + 1,
              frames: live!.t.length - 1,
              progress: Math.min(1, (lastT - srcStart) / (limit - srcStart)),
              speed: fps.fps,
              status: lastState ? 'Searching' : settings.edgeTrack ? 'Edge tracking' : 'Analyzing',
            }));
            engine.invalidate();
            await uiYield();
            lastUi = performance.now();
          }
          const r = await stepPromise;
          fps.mark();
          live.t.push(t);
          for (let k = 0; k < 8; k++) live.q.push(r.quad[k]);
          live.c.push(r.conf);
          live.s.push(r.state);
          if (live.p) live.p.push(r.tilt?.[0] ?? 0, r.tilt?.[1] ?? 0);
          live.roi = r.roi;
          live.points = r.points;
          live.state = r.state;
          if (r.lost) {
            lost = true;
            break;
          }
          if (!wantUi && n % 4 === 0) await uiYield();
        }
      }
      frameDuration = source.frameDuration || frameDuration;
    }
    }
  } catch (e) {
    failure = e instanceof Error ? e.message : String(e);
  } finally {
    engine.setTrackingFrame(clipId, null);
    source?.dispose();
    source = null;
    disposeTracker();
  }

  // ── Pass 2 (Edge Track only): run Normal Tracking on any missed/skipped parts after Pass 1 finishes ──
  if (settings.edgeTrack && !cancel && !failure) {
    try {
      if (edgeInitFailed) {
        // Edge detection couldn't start at all on frame 0 → run Normal Tracking over the entire range
        let fbWorkerDone = false;
        if (!useMask && typeof VideoDecoder !== 'undefined' && rt) {
          const preview = makePreviewCanvas(anaW, anaH);
          let normalPref = effectiveSettings({ ...settings, edgeTrack: false, flowMode: 'advanced' });
          if (normalPref.tracker === 'object') {
            try {
              await warmObjectTracker();
            } catch {
              normalPref = effectiveSettings({ ...settings, edgeTrack: false, tracker: 'flow', flowMode: 'advanced', shape: 'circle' });
            }
          }
          const tryWorkerFb = async (fbSettings: TrackSettings) => {
            const workerAlign: WorkerAlignSpec | undefined = align
              ? {
                  refData: align.ref.data.slice().buffer,
                  refW: align.ref.width,
                  refH: align.ref.height,
                  aroundSec: align.aroundSec,
                  anchorSec: align.anchorSec,
                  roi: align.roi,
                }
              : undefined;
            const res = await runClipInWorker(
              { file: rt.file, w: anaW, h: anaH, srcStart, limit, settings: fbSettings, quad: region, align: workerAlign },
              (msg: WorkerClipProgress) => {
                if (msg.init) {
                  live = {
                    clipId,
                    t: [msg.t0!],
                    q: region.slice(),
                    c: [1],
                    s: [0],
                    p: [0, 0],
                    roi: region.slice(),
                    points: msg.points ?? null,
                    state: 0,
                  };
                  preview.paint(msg.previewRgba);
                  engine.setTrackingFrame(clipId, preview.canvas);
                  engine.invalidate();
                  ui.patch({ phase: 'analyzing', status: 'Normal tracking', live, tick: 1 });
                  return;
                }
                if (!live) return;
                appendWorkerBatch(live, msg);
                if (msg.roi) live.roi = msg.roi;
                if (msg.points !== undefined) live.points = msg.points;
                if (msg.state !== undefined) live.state = msg.state;
                if (msg.previewRgba) {
                  preview.paint(msg.previewRgba);
                  engine.invalidate();
                }
                useTrack.setState((s) => ({
                  tick: s.tick + 1,
                  frames: live!.t.length - 1,
                  progress: msg.progress ?? s.progress,
                  speed: msg.fps ?? s.speed,
                  status: msg.state ? 'Searching' : 'Normal tracking',
                }));
              },
            );
            const curLive = live as LiveTrack | null;
            if (curLive) {
              appendWorkerBatch(curLive, res);
              curLive.roi = res.roi;
              curLive.points = res.points;
              curLive.state = res.state;
              frameDuration = res.frameDuration || frameDuration;
              lost = res.lost;
            }
          };
          try {
            ui.patch({ phase: 'analyzing', status: 'Normal tracking (no edges)…', progress: 0 });
            try {
              await tryWorkerFb(normalPref);
              fbWorkerDone = true;
            } catch (err1) {
              if ((err1 as { code?: string })?.code === 'fallback-main-source' && !live) {
                throw err1;
              }
              if (!live && normalPref.tracker !== 'flow') {
                const flowFallback = effectiveSettings({ ...settings, edgeTrack: false, tracker: 'flow', flowMode: 'advanced', shape: 'circle' });
                await tryWorkerFb(flowFallback);
                fbWorkerDone = true;
              } else {
                throw err1;
              }
            }
          } catch (fbErr) {
            if ((fbErr as { code?: string })?.code === 'fallback-main-source' && !live) {
              engine.setTrackingFrame(clipId, null);
            } else {
              const msg = fbErr instanceof Error ? fbErr.message : String(fbErr);
              throw new Error(MESSAGES[msg] ?? msg);
            }
          } finally {
            engine.setTrackingFrame(clipId, null);
          }
        }
        if (!fbWorkerDone && !cancel) {
          let fbSource: FrameSource | null = null;
          try {
            ui.patch({ phase: 'analyzing', status: 'Normal tracking (no edges)…', progress: 0 });
            fbSource = await openFrameSource(asset, srcStart, settings.resolution, align);
            const t0 = await fbSource.next();
            if (t0 === null) throw new Error('No frames could be read from this clip');
            fbSource.syncCanvas?.();
            engine.setTrackingFrame(clipId, fbSource.canvas);
            const m0 = useMask ? segmentStill(fbSource.canvas) : null;
            const fb = await initNormalFallback(settings, region, fbSource.read(), m0);
            if (fb.error) throw new Error(MESSAGES[fb.error] ?? fb.error);

          live = { clipId, t: [t0], q: region.slice(), c: [1], s: [0], p: [0, 0], roi: region.slice(), points: fb.points, state: 0 };
          ui.patch({ phase: 'analyzing', status: 'Normal tracking', live, tick: 1 });
          const began = performance.now();
          let lastUi = began;
          let n = 0;
          let pendingNext: Promise<number | null> = fbSource.next();
          while (!cancel) {
            const t = await pendingNext;
            if (t === null || t > limit + 1e-4) break;
            n++;
            const preNow = performance.now();
            const wantUi = n > 1 && preNow - lastUi >= 260;
            if (wantUi) fbSource.syncCanvas?.();
            let msk: MaskPayload | undefined;
            if (useMask && n % 6 === 0) {
              fbSource.syncCanvas?.();
              msk = segmentStill(fbSource.canvas) ?? undefined;
            }
            const img = fbSource.read();
            pendingNext = fbSource.next();
            const stepPromise = stepTracker(img, msk);
            if (wantUi) {
              const lastT = live.t[live.t.length - 1];
              const lastState = live.state;
              useTrack.setState((s) => ({
                tick: s.tick + 1,
                frames: live!.t.length - 1,
                progress: Math.min(1, (lastT - srcStart) / (limit - srcStart)),
                speed: fps.fps,
                status: lastState ? 'Searching' : 'Normal tracking',
              }));
              engine.invalidate();
              await uiYield();
              lastUi = performance.now();
            }
            const r = await stepPromise;
            fps.mark();
            live.t.push(t);
            for (let k = 0; k < 8; k++) live.q.push(r.quad[k]);
            live.c.push(r.conf);
            live.s.push(r.state);
            if (live.p) live.p.push(r.tilt?.[0] ?? 0, r.tilt?.[1] ?? 0);
            live.roi = r.roi;
            live.points = r.points;
            live.state = r.state;
            if (r.lost) {
              lost = true;
              break;
            }
            if (!wantUi && n % 4 === 0) await uiYield();
          }
          } finally {
            engine.setTrackingFrame(clipId, null);
            fbSource?.dispose();
            disposeTracker();
          }
        }
      } else if (live && live.t.length >= 1) {
        // 1. Identify internal missed gaps (s[k] === 1 bounded by valid s === 0 anchors)
        const internalGaps: { anchorIdx: number; gStart: number; gEnd: number; resumeIdx: number }[] = [];
        let idx = 0;
        while (idx < live.s.length) {
          if (live.s[idx] === 1) {
            const gStart = idx;
            while (idx < live.s.length && live.s[idx] === 1) idx++;
            const gEnd = idx - 1;
            const anchorIdx = gStart - 1;
            const resumeIdx = idx < live.s.length ? idx : -1;
            if (anchorIdx >= 0 && resumeIdx >= 0) {
              internalGaps.push({ anchorIdx, gStart, gEnd, resumeIdx });
            }
          } else {
            idx++;
          }
        }

        // Fill each internal missed gap using ROI-local Flow Normal Tracking
        const gapSettings = effectiveSettings({
          ...settings,
          edgeTrack: false,
          tracker: settings.tracker === 'features' ? 'features' : 'flow',
          flowMode: 'advanced',
          shape: 'circle',
        });

        for (const gap of internalGaps) {
          if (cancel) break;
          let gapSource: FrameSource | null = null;
          try {
            ui.patch({ status: 'Normal tracking missed parts…' });
            const anchorTime = live.t[gap.anchorIdx];
            const anchorQuad = live.q.slice(gap.anchorIdx * 8, gap.anchorIdx * 8 + 8);
            const resumeQuad = live.q.slice(gap.resumeIdx * 8, gap.resumeIdx * 8 + 8);
            gapSource = await openFrameSource(asset, anchorTime, settings.resolution);

            let gt = await gapSource.next();
            while (gt !== null && gt < anchorTime - frameDuration * 0.5) {
              gt = await gapSource.next();
            }
            if (gt === null) continue;
            gapSource.syncCanvas?.();
            engine.setTrackingFrame(clipId, gapSource.canvas);

            const m0 = useMask ? segmentStill(gapSource.canvas) : null;
            const initRes = await initTracker(gapSettings, anchorQuad, gapSource.read(), m0);
            if (initRes.error) {
              // Smoothly interpolate across the gap if Normal Tracking can't init on the anchor frame
              const len = gap.resumeIdx - gap.anchorIdx;
              for (let k = gap.gStart; k <= gap.gEnd; k++) {
                const u = (k - gap.anchorIdx) / len;
                for (let c = 0; c < 8; c++) live.q[k * 8 + c] = anchorQuad[c] + (resumeQuad[c] - anchorQuad[c]) * u;
              }
              continue;
            }

            const gapCount = gap.gEnd - gap.gStart + 1;
            const predQuads: (number[] | null)[] = new Array(gapCount).fill(null);
            const predConfs = new Float64Array(gapCount);
            const predStates = new Uint8Array(gapCount).fill(1);
            let gapLost = false;
            let lastTrackedOffset = -1;

            for (let k = gap.gStart; k <= gap.gEnd && !cancel; k++) {
              const targetT = live.t[k];
              while (gt !== null && gt < targetT - 0.004) {
                gt = await gapSource.next();
              }
              if (gt === null) break;
              const gi = k - gap.gStart;
              let msk: MaskPayload | undefined;
              if (useMask && gi % 6 === 0) {
                gapSource.syncCanvas?.();
                msk = segmentStill(gapSource.canvas) ?? undefined;
              }
              const r = await stepTracker(gapSource.read(), msk);
              fps.mark();
              predQuads[gi] = r.quad;
              predConfs[gi] = r.conf;
              predStates[gi] = r.state;
              if (r.state === 0) lastTrackedOffset = gi;
              if (r.lost) {
                gapLost = true;
                break;
              }
              if (gi % 4 === 0) await uiYield();
            }

            // Step once onto resumeIdx to measure endpoint discrepancy for seamless drift-free stitching
            let endDx = 0;
            let endDy = 0;
            let canBlendEnd = false;
            if (!gapLost && !cancel && lastTrackedOffset === gapCount - 1) {
              const resumeT = live.t[gap.resumeIdx];
              while (gt !== null && gt < resumeT - 0.004) {
                gt = await gapSource.next();
              }
              if (gt !== null) {
                const rEnd = await stepTracker(gapSource.read());
                if (rEnd.state === 0) {
                  endDx = quadCx(resumeQuad) - quadCx(rEnd.quad);
                  endDy = quadCy(resumeQuad) - quadCy(rEnd.quad);
                  if (Math.hypot(endDx, endDy) < quadSize(resumeQuad) * 0.3) {
                    canBlendEnd = true;
                  }
                }
              }
            }

            const span = gap.resumeIdx - gap.anchorIdx;
            for (let k = gap.gStart; k <= gap.gEnd; k++) {
              const gi = k - gap.gStart;
              const q = predQuads[gi];
              if (q && predStates[gi] === 0) {
                const w = canBlendEnd ? (k - gap.anchorIdx) / span : 0;
                for (let c = 0; c < 8; c++) {
                  live.q[k * 8 + c] = q[c] + (c % 2 ? endDy * w : endDx * w);
                }
                live.c[k] = predConfs[gi];
                live.s[k] = 0;
              }
            }

            // Smoothly bridge any still-untracked samples inside the gap between nearest valid neighbors
            let bIdx = gap.gStart;
            while (bIdx <= gap.gEnd) {
              if (live.s[bIdx] === 1) {
                const b0 = bIdx - 1;
                while (bIdx <= gap.gEnd && live.s[bIdx] === 1) bIdx++;
                const b1 = bIdx; // <= gap.resumeIdx (where s === 0)
                const qA = live.q.slice(b0 * 8, b0 * 8 + 8);
                const qB = live.q.slice(b1 * 8, b1 * 8 + 8);
                const dLen = b1 - b0;
                for (let m = b0 + 1; m < b1; m++) {
                  const u = (m - b0) / dLen;
                  for (let c = 0; c < 8; c++) live.q[m * 8 + c] = qA[c] + (qB[c] - qA[c]) * u;
                  if (live.p) {
                    live.p[m * 2] = (live.p[b0 * 2] ?? 0) + ((live.p[b1 * 2] ?? 0) - (live.p[b0 * 2] ?? 0)) * u;
                    live.p[m * 2 + 1] = (live.p[b0 * 2 + 1] ?? 0) + ((live.p[b1 * 2 + 1] ?? 0) - (live.p[b0 * 2 + 1] ?? 0)) * u;
                  }
                }
              } else {
                bIdx++;
              }
            }
            useTrack.setState((s) => ({ tick: s.tick + 1 }));
          } finally {
            engine.setTrackingFrame(clipId, null);
            gapSource?.dispose();
            disposeTracker();
          }
        }

        // 2. Check for trailing missed frames (trailing s === 1 frames OR early Edge Track loss before `limit`)
        let lastGood = live.t.length - 1;
        while (lastGood > 0 && live.s[lastGood] === 1) lastGood--;
        const hasBadTail = lastGood < live.t.length - 1;
        const lastGoodT = live.t[lastGood];
        const stoppedEarly = lost || lastGoodT < limit - Math.max(0.05, frameDuration * 1.5);

        if ((hasBadTail || stoppedEarly) && !cancel && live.s[lastGood] === 0 && lastGoodT < limit - 1e-3) {
          // Trim trailing searching frames so Normal Tracking continues from the last solid Edge Track frame
          live.t.length = lastGood + 1;
          live.q.length = (lastGood + 1) * 8;
          live.c.length = lastGood + 1;
          live.s.length = lastGood + 1;
          if (live.p) live.p.length = (lastGood + 1) * 2;
          lost = false;

          let tailWorkerDone = false;
          const anchorQuad = live.q.slice(lastGood * 8, lastGood * 8 + 8);
          if (!useMask && typeof VideoDecoder !== 'undefined' && rt) {
            const preview = makePreviewCanvas(anaW, anaH);
            let normalPref = effectiveSettings({ ...settings, edgeTrack: false, flowMode: 'advanced' });
            if (normalPref.tracker === 'object') {
              try {
                await warmObjectTracker();
              } catch {
                normalPref = effectiveSettings({ ...settings, edgeTrack: false, tracker: 'flow', flowMode: 'advanced', shape: 'circle' });
              }
            }
            const tryTailWorker = async (tailSettings: TrackSettings) => {
              let appendedAny = false;
              const res = await runClipInWorker(
                { file: rt.file, w: anaW, h: anaH, srcStart: lastGoodT, limit, settings: tailSettings, quad: anchorQuad },
                (msg: WorkerClipProgress) => {
                  if (msg.init) {
                    preview.paint(msg.previewRgba);
                    engine.setTrackingFrame(clipId, preview.canvas);
                    engine.invalidate();
                    return;
                  }
                  const before = live!.t.length;
                  appendWorkerBatch(live!, msg, lastGoodT + 1e-4);
                  if (live!.t.length > before) appendedAny = true;
                  if (msg.roi) live!.roi = msg.roi;
                  if (msg.points !== undefined) live!.points = msg.points;
                  if (msg.state !== undefined) live!.state = msg.state;
                  if (msg.previewRgba) {
                    preview.paint(msg.previewRgba);
                    engine.invalidate();
                  }
                  useTrack.setState((s) => ({
                    tick: s.tick + 1,
                    frames: live!.t.length - 1,
                    progress: Math.min(1, ((live!.t[live!.t.length - 1] ?? lastGoodT) - srcStart) / (limit - srcStart)),
                    speed: msg.fps ?? s.speed,
                    status: msg.state ? 'Searching' : 'Normal tracking missed parts',
                  }));
                },
              );
              appendWorkerBatch(live!, res, lastGoodT + 1e-4);
              if (appendedAny || res.t.some((t) => t > lastGoodT + 1e-4)) {
                live!.roi = res.roi;
                live!.points = res.points;
                live!.state = res.state;
                lost = res.lost;
              }
            };
            try {
              ui.patch({ status: 'Normal tracking missed parts…' });
              try {
                await tryTailWorker(normalPref);
                tailWorkerDone = true;
              } catch (err1) {
                if ((err1 as { code?: string })?.code === 'fallback-main-source') throw err1;
                if (normalPref.tracker !== 'flow') {
                  const flowFallback = effectiveSettings({ ...settings, edgeTrack: false, tracker: 'flow', flowMode: 'advanced', shape: 'circle' });
                  await tryTailWorker(flowFallback);
                  tailWorkerDone = true;
                }
              }
            } catch {
              engine.setTrackingFrame(clipId, null);
            } finally {
              engine.setTrackingFrame(clipId, null);
            }
          }

          let tailSource: FrameSource | null = null;
          if (!tailWorkerDone && !cancel) {
            try {
              ui.patch({ status: 'Normal tracking missed parts…' });
              tailSource = await openFrameSource(asset, lastGoodT, settings.resolution);
              let tt = await tailSource.next();
              while (tt !== null && tt < lastGoodT - frameDuration * 0.5) {
                tt = await tailSource.next();
              }
              if (tt !== null) {
                tailSource.syncCanvas?.();
                engine.setTrackingFrame(clipId, tailSource.canvas);
              const m0 = useMask ? segmentStill(tailSource.canvas) : null;
              const fb = await initNormalFallback(settings, anchorQuad, tailSource.read(), m0);
              if (!fb.error) {
                const began = performance.now();
                let lastUi = began;
                let nTail = 0;
                let pendingNext: Promise<number | null> = tailSource.next();
                while (!cancel) {
                  const t = await pendingNext;
                  if (t === null || t > limit + 1e-4) break;
                  if (t <= lastGoodT + 1e-4) {
                    pendingNext = tailSource.next();
                    continue;
                  }
                  nTail++;
                  const preNow = performance.now();
                  const wantUi = nTail > 1 && preNow - lastUi >= 260;
                  if (wantUi) tailSource.syncCanvas?.();
                  let msk: MaskPayload | undefined;
                  if (useMask && nTail % 6 === 0) {
                    tailSource.syncCanvas?.();
                    msk = segmentStill(tailSource.canvas) ?? undefined;
                  }
                  const img = tailSource.read();
                  pendingNext = tailSource.next();
                  const stepPromise = stepTracker(img, msk);
                  if (wantUi) {
                    const lastT = live.t[live.t.length - 1];
                    const lastState = live.state;
                    useTrack.setState((s) => ({
                      tick: s.tick + 1,
                      frames: live!.t.length - 1,
                      progress: Math.min(1, (lastT - srcStart) / (limit - srcStart)),
                      speed: fps.fps,
                      status: lastState ? 'Searching' : 'Normal tracking missed parts',
                    }));
                    engine.invalidate();
                    await uiYield();
                    lastUi = performance.now();
                  }
                  const r = await stepPromise;
                  fps.mark();
                  live.t.push(t);
                  for (let k = 0; k < 8; k++) live.q.push(r.quad[k]);
                  live.c.push(r.conf);
                  live.s.push(r.state);
                  if (live.p) live.p.push(r.tilt?.[0] ?? 0, r.tilt?.[1] ?? 0);
                  live.roi = r.roi;
                  live.points = r.points;
                  live.state = r.state;
                  if (r.lost) {
                    lost = true;
                    break;
                  }
                  if (!wantUi && nTail % 4 === 0) await uiYield();
                }
              }
            }
          } finally {
            engine.setTrackingFrame(clipId, null);
            tailSource?.dispose();
            disposeTracker();
          }
          }
        }
      }
    } catch (e) {
      if (!live || live.t.length < 2) {
        failure = e instanceof Error ? e.message : String(e);
      }
    }
  }

  // ── commit ──
  trackState().patch({ phase: 'committing', status: 'Saving the track…' });
  let committed = false;
  if (live) {
    // a lock that keeps failing at the same place is the same mistake repeating: it never reaches the committed motion
    demoteRepeatedLocks(live);
    // a track never ends on frames where the target was not actually seen
    let end = live.t.length;
    while (end > 1 && live.s[end - 1] === 1) end--;
    if (end >= 2) {
      const now = getState();
      const current = now.project.clips.find((c) => c.id === clipId);
      if (current) {
        const prev = segmentAt(current.tracking, live.t[0]);
        const adjust = prev?.seg.adjust ?? current.tracking?.segments[0]?.adjust ?? DEFAULT_ADJUST;
        const trimmedLm = live.lm ? Object.fromEntries(Object.entries(live.lm).map(([k, v]) => [k, v.slice(0, end * 2)])) : undefined;
        const trimmedEq = live.eq ? live.eq.slice(0, end * 8) : undefined;
        const seg = makeSegment(
          settings,
          live.t.slice(0, end),
          live.q.slice(0, end * 8),
          live.c.slice(0, end),
          live.s.slice(0, end),
          adjust,
          live.p?.slice(0, end * 2),
          trimmedLm,
          trimmedEq,
        );
        now.updateClip(clipId, { tracking: absorbLockDraft(clipId, addSegment(current.tracking, seg)) });
        committed = true;
        const lastT = live.t[end - 1];
        // leave the selector where the target was last seen, ready to adjust and continue
        if (settings.tracker !== 'frame') trackState().setRegion(clipId, live.roi.slice());
        engine.seek(Math.min(current.start + current.duration - 0.002, projectTimeOf(current, lastT)));
        if (lost) now.toast('Object lost. Adjust the tracker and continue', 'error');
        else if (cancel) now.toast(`Tracking stopped — ${end} frames kept`, 'info');
        else now.toast(`Tracked ${end} frames`, 'ok');
      }
    } else if (lost || !failure) {
      failure = failure ?? MESSAGES['low-detail'];
    }
  }
  if (failure && !committed) getState().toast(failure.startsWith('Low') || failure.startsWith('The selected') ? failure : `Tracker failed. ${failure}`, 'error');
  trackState().patch({ phase: 'idle', status: '', live: null, progress: 0 });
  cancel = false;
  return committed;
}

/** Track the segment under the playhead again, from its first frame, with the current settings. */
export async function retrack(clipId: string): Promise<boolean> {
  const st = getState();
  const clip = st.project.clips.find((c) => c.id === clipId);
  if (!clip?.tracking) return false;
  const hit = segmentAt(clip.tracking, sourceTimeOf(clip, st.time));
  if (!hit) return false;
  const seg: TrackSegment = hit.seg;
  const next = clip.tracking.segments[hit.index + 1];
  const aspect = assetAspect(st.project, clip);
  const settings = effectiveSettings(trackState().settings);
  const first = seg.q.slice(0, 8);
  const region = settings.tracker === 'frame' ? FULL_FRAME.slice() : settings.tracker === 'dual' ? first : conformRegion(first, settings.shape, aspect);
  engine.seek(projectTimeOf(clip, segStart(seg)));
  return startTracking(clipId, { from: segStart(seg), until: next ? segStart(next) : Math.max(segEnd(seg), clip.inPoint + clip.duration * clip.speed), region });
}

let detectSeq = 0;

/** Face / hands / body: find entities in the frame under the playhead so the user can see and pick a target. */
export async function detectPreview(clipId: string): Promise<void> {
  const ui = trackState();
  const kind = ui.settings.tracker;
  if (!isSemantic(kind) || ui.phase !== 'idle') return;
  const seq = ++detectSeq;
  ui.patch({ detecting: true });
  try {
    if (!landmarkerReady(kind)) await ensureLandmarker(kind);
    for (let attempt = 0; attempt < 12; attempt++) {
      if (seq !== detectSeq) return;
      const st = getState();
      const clip = st.project.clips.find((c) => c.id === clipId);
      const el = engine.videoFor(clipId);
      if (!clip || trackState().phase !== 'idle') return;
      if (el && el.readyState >= 2 && !el.seeking && el.videoWidth > 0) {
        const aspect = assetAspect(st.project, clip);
        let entities = detectEntities(kind, el, aspect);
        if (!entities.length) entities = detectEntities(kind, el, aspect);
        if (seq === detectSeq) trackState().patch({ detected: { clipId, kind, srcTime: sourceTimeOf(clip, st.time), entities } });
        return;
      }
      await new Promise((r) => setTimeout(r, 120));
    }
  } catch (e) {
    console.warn('landmark preview failed', e);
    getState().toast('The landmark model could not be loaded', 'error');
  } finally {
    if (seq === detectSeq) trackState().patch({ detecting: false });
  }
}

let edgePreviewSeq = 0;

/** Edge Track: run the edge-detection filter inside the tracking circle on the current frame for live dot preview. */
export async function refreshEdgePreview(clipId: string): Promise<void> {
  const ui = trackState();
  const s = effectiveSettings(ui.settings);
  if (!s.edgeTrack || ui.phase !== 'idle') {
    if (ui.edgePreview) ui.patch({ edgePreview: null });
    return;
  }
  const seq = ++edgePreviewSeq;
  for (let attempt = 0; attempt < 10; attempt++) {
    if (seq !== edgePreviewSeq) return;
    const st = getState();
    const clip = st.project.clips.find((c) => c.id === clipId);
    if (!clip || trackState().phase !== 'idle') return;
    const latest = effectiveSettings(trackState().settings);
    if (!latest.edgeTrack) return;
    const el = engine.videoFor(clipId);
    const targetSrc = sourceTimeOf(clip, st.time);
    const aligned = el ? Math.abs(el.currentTime - targetSrc) < 0.08 || attempt >= 8 : false;
    if (el && el.readyState >= 2 && !el.seeking && el.videoWidth > 0 && aligned) {
      const aspect = assetAspect(st.project, clip);
      const region = regionFor(clip, aspect, latest);
      const preview = sampleEdgePreview(el, clipId, targetSrc, region, {
        resolution: latest.resolution,
        sensitivity: latest.edgeSensitivity ?? 55,
        maxDots: latest.edgeDots ?? 32,
      });
      if (seq === edgePreviewSeq) trackState().patch({ edgePreview: preview });
      return;
    }
    await new Promise((r) => setTimeout(r, 80));
  }
}

// ───────────────────────────── attachments ─────────────────────────────

/** Make `clipId` ride on the tracked motion of `targetId`, keeping it exactly where it is right now. */
export function attachClip(clipId: string, targetId: string, landmark?: string): boolean {
  const st = getState();
  const target = st.project.clips.find((c) => c.id === targetId);
  const clip = st.project.clips.find((c) => c.id === clipId);
  if (!target || !clip || clip.id === target.id || clip.type === 'audio') return false;
  const attach = makeAttach(st.project, target, st.time, collectLayers(st.project, st.time), landmark);
  if (!attach) {
    st.toast('Track this clip first, then attach layers to it');
    return false;
  }
  st.updateClip(clipId, { attach });
  return true;
}

/** Switch which semantic landmark dot (or '__default__' whole face/body) an attached layer follows without re-tracking. */
export function retargetAttach(clipId: string, landmark: string): boolean {
  const st = getState();
  const clip = st.project.clips.find((c) => c.id === clipId);
  if (!clip?.attach) return false;
  const target = attachTarget(st.project, clip.attach, st.time);
  if (!target?.tracking?.segments.length) return false;
  const layers = collectLayers(st.project, st.time);
  const newPose = targetPose(st.project, target, st.time, layers, undefined, landmark);
  if (!newPose) return false;

  const newAx = (newPose.x - st.project.width / 2) / st.project.width;
  const newAy = (newPose.y - st.project.height / 2) / st.project.height;
  const wasPinned = Math.hypot(clip.x - clip.attach.ax, clip.y - clip.attach.ay) < 1e-3;
  const pointOnly = target.tracking.segments.every((s) => isPointOnlyTarget(s, landmark));
  const hasPersp =
    !pointOnly &&
    target.tracking.segments.some(
      (s) =>
        !isPointOnlyTarget(s, landmark) &&
        (!!s.p?.length ||
          s.settings.tracker === 'face' ||
          s.settings.tracker === 'body' ||
          s.settings.tracker === 'hands'),
    );

  const curLayer = layers.find((l) => l.clip.id === clipId && !l.tail);
  const nextX = wasPinned ? newAx : curLayer ? curLayer.x : clip.x + (newAx - clip.attach.ax);
  const nextY = wasPinned ? newAy : curLayer ? curLayer.y : clip.y + (newAy - clip.attach.ay);
  st.updateClip(clipId, {
    x: nextX,
    y: nextY,
    attach: {
      ...clip.attach,
      ax: newAx,
      ay: newAy,
      k0: newPose.k,
      r0: newPose.r,
      y0: newPose.yaw,
      p0: newPose.pitch,
      scale: !pointOnly,
      rotation: !pointOnly,
      perspective: hasPersp,
      landmark,
    },
  });
  return true;
}

/** Release a layer, leaving it where it currently appears. */
export function detachClip(clipId: string) {
  const st = getState();
  const clip = st.project.clips.find((c) => c.id === clipId);
  if (!clip?.attach) return;
  const layer = collectLayers(st.project, st.time).find((l) => l.clip.id === clipId && !l.tail);
  const patch: Partial<Clip> = { attach: undefined };
  if (layer && !clip.attach.cornerPin) {
    if (!clip.keyframes.x?.length) patch.x = layer.x;
    if (!clip.keyframes.y?.length) patch.y = layer.y;
    if (!clip.keyframes.scale?.length) patch.scale = layer.scale;
    if (!clip.keyframes.rotation?.length) patch.rotation = layer.rotation;
    if (clip.attach.perspective) {
      if (!clip.keyframes.perspX?.length) patch.perspX = layer.perspX;
      if (!clip.keyframes.perspY?.length) patch.perspY = layer.perspY;
    }
  }
  st.updateClip(clipId, patch);
}

/** Replace a clip's tracking (history-aware helper for the segment tools). */
export function commitTracking(clipId: string, tracking: ClipTracking | null | undefined, coalesce?: string) {
  if (tracking === null) return;
  getState().updateClip(clipId, { tracking: tracking && tracking.segments.length ? tracking : undefined }, coalesce ? { coalesce } : undefined);
}
