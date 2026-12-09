/// <reference lib="webworker" />
// Tracking worker. Frames arrive as RGBA at analysis resolution; every tracker runs here so the editor stays
// responsive while a clip is analysed. Geometry crosses the boundary normalised to the frame (0–1).
import type { TrackSettings } from '../types';
import { EdgeTracker } from '../lib/tracking/edgeTracker';
import { NanoTracker, type OrtLike, type OrtSession } from '../lib/tracking/nano';
import { StrongEdgeTracker } from '../lib/tracking/strongTracker';
import { DualTracker, PointTracker, type MaskImage, type StepOut, type TrackerFrame } from '../lib/tracking/pointTracker';
import { buildPyramid, grayFromRGBA } from '../lib/tracking/vision';

interface FrameMsg {
  data: ArrayBuffer;
  w: number;
  h: number;
}
interface InMsg {
  id: number;
  type: 'init' | 'step' | 'dispose' | 'warm';
  settings?: TrackSettings;
  quad?: number[];
  frame?: FrameMsg;
  mask?: MaskImage | null;
  modelBase?: string;
}

type AnyTracker = {
  pyramidLevels: number;
  init(f: TrackerFrame, q: ArrayLike<number>): string | null | Promise<string | null>;
  step(f: TrackerFrame): StepOut | Promise<StepOut>;
  initialPoints?(): Float32Array;
};

let tracker: AnyTracker | null = null;
let needsColour = false;
let skipFullPyramid = false;
let lastMask: MaskImage | null = null;

let nano: Promise<{ ort: OrtLike; backbone: OrtSession; head: OrtSession }> | null = null;

function loadNano(base: string) {
  if (!nano) {
    nano = (async () => {
      const ort = await import('onnxruntime-web');
      let ortBase = self.location.origin + '/ort/';
      try {
        ortBase = new URL('../../ort/', base).href;
      } catch {
        /* fall back to origin/ort/ */
      }
      ort.env.wasm.wasmPaths = ortBase;
      const canThread = self.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined';
      const wantThreads = canThread
        ? Math.min(2, Math.max(1, (navigator.hardwareConcurrency || 2) >> 1))
        : 1;
      ort.env.wasm.numThreads = wantThreads;
      const fetchModel = async (name: string) => {
        const res = await fetch(base + name);
        if (!res.ok) throw new Error(`Could not load the tracking model (${name}: ${res.status})`);
        const type = res.headers.get('content-type') ?? '';
        if (type.includes('text/html')) throw new Error(`Invalid tracking model response (${name})`);
        return new Uint8Array(await res.arrayBuffer());
      };
      const [bb, hd] = await Promise.all([fetchModel('nanotrack_backbone_dyn.onnx'), fetchModel('nanotrack_head_sim.onnx')]);

      type ReleasableSession = OrtSession & { release?: () => Promise<void> };
      const navGpu = typeof navigator !== 'undefined' ? (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu : undefined;
      if (navGpu) {
        let gpuBb: ReleasableSession | null = null;
        let gpuHd: ReleasableSession | null = null;
        try {
          const adapter = await navGpu.requestAdapter();
          if (adapter) {
            const gpuOpts = { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' as const };
            gpuBb = (await ort.InferenceSession.create(bb, gpuOpts)) as unknown as ReleasableSession;
            gpuHd = (await ort.InferenceSession.create(hd, gpuOpts)) as unknown as ReleasableSession;
            const zDummy = new ort.Tensor('float32', new Float32Array(3 * 127 * 127), [1, 3, 127, 127]);
            const xDummy = new ort.Tensor('float32', new Float32Array(3 * 255 * 255), [1, 3, 255, 255]);
            const zFeat = (await gpuBb.run({ [gpuBb.inputNames[0]]: zDummy }))[gpuBb.outputNames[0]];
            // Warmup + time 2 passes to verify WebGPU beats WASM SIMD latency on this device
            for (let i = 0; i < 2; i++) {
              const xf = (await gpuBb.run({ [gpuBb.inputNames[0]]: xDummy }))[gpuBb.outputNames[0]];
              await gpuHd.run({ [gpuHd.inputNames[0]]: zFeat, [gpuHd.inputNames[1]]: xf });
            }
            const t0 = performance.now();
            for (let i = 0; i < 2; i++) {
              const xf = (await gpuBb.run({ [gpuBb.inputNames[0]]: xDummy }))[gpuBb.outputNames[0]];
              await gpuHd.run({ [gpuHd.inputNames[0]]: zFeat, [gpuHd.inputNames[1]]: xf });
            }
            const avgMs = (performance.now() - t0) * 0.5;
            if (avgMs < 18) {
              return { ort: ort as unknown as OrtLike, backbone: gpuBb, head: gpuHd };
            }
          }
        } catch {
          /* fall back cleanly to WASM */
        }
        await Promise.all([gpuBb?.release?.(), gpuHd?.release?.()]).catch(() => undefined);
      }

      const opts = {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all' as const,
        enableCpuMemArena: true,
        enableMemPattern: true,
      };
      let backbone: OrtSession;
      let head: OrtSession;
      try {
        backbone = (await ort.InferenceSession.create(bb, opts)) as unknown as OrtSession;
        head = (await ort.InferenceSession.create(hd, opts)) as unknown as OrtSession;
      } catch (err) {
        if (wantThreads > 1) {
          console.warn('Threaded ONNX init failed, falling back to single thread', err);
          ort.env.wasm.numThreads = 1;
          backbone = (await ort.InferenceSession.create(bb, opts)) as unknown as OrtSession;
          head = (await ort.InferenceSession.create(hd, opts)) as unknown as OrtSession;
        } else {
          throw err;
        }
      }
      return { ort: ort as unknown as OrtLike, backbone, head };
    })();
    nano.catch(() => (nano = null));
  }
  return nano;
}

function makeFrame(m: FrameMsg, levels: number): TrackerFrame {
  const rgba = new Uint8ClampedArray(m.data);
  const gray = levels > 0 ? grayFromRGBA(rgba, m.w, m.h) : new Float32Array(0);
  return { w: m.w, h: m.h, gray, pyr: levels > 0 ? buildPyramid(gray, m.w, m.h, levels) : [], rgba: needsColour ? rgba : null, mask: lastMask };
}

function normalise(r: StepOut, w: number, h: number) {
  const n = (q: number[]) => q.map((v, i) => (i % 2 ? v / h : v / w));
  let points: Float32Array | null = null;
  if (r.points) {
    points = r.points;
    for (let i = 0; i < points.length; i += 3) {
      points[i] /= w;
      points[i + 1] /= h;
    }
  }
  return r.tilt
    ? { quad: n(r.quad), roi: n(r.roi), conf: r.conf, state: r.state, lost: r.lost, points, tilt: r.tilt }
    : { quad: n(r.quad), roi: n(r.roi), conf: r.conf, state: r.state, lost: r.lost, points };
}

const post = (msg: Record<string, unknown>, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(msg, transfer);

self.onmessage = async (e: MessageEvent<InMsg>) => {
  const m = e.data;
  try {
    if (m.type === 'warm') {
      await loadNano(m.modelBase!);
      post({ id: m.id, ok: true });
      return;
    }
    if (m.type === 'dispose') {
      tracker = null;
      lastMask = null;
      skipFullPyramid = false;
      post({ id: m.id, ok: true });
      return;
    }
    if (m.mask !== undefined) lastMask = m.mask;
    if (m.type === 'init') {
      const s = m.settings!;
      const f = m.frame!;
      const edgeMode = !!s.edgeTrack && (s.tracker === 'object' || s.tracker === 'flow' || s.tracker === 'features');
      skipFullPyramid = edgeMode || s.tracker === 'object' || s.tracker === 'flow' || s.tracker === 'features' || s.tracker === 'dual';
      needsColour = skipFullPyramid;
      if (edgeMode) {
        const edgeOpts = {
          model: s.model,
          followSize: s.followSize,
          sensitivity: s.edgeSensitivity ?? 55,
          maxDots: s.edgeDots ?? 32,
          mask: s.mask,
        };
        if (s.strongTracker) {
          // Strong tracker: edge dots + dot colour + depth cue + the object tracker, with re-detection of a target
          // that left the picture or went behind something. The object tracker is optional — without it the colour
          // and depth cues still work.
          let nano: NanoTracker | null = null;
          try {
            const n = await loadNano(m.modelBase!);
            nano = new NanoTracker(n.ort, n.backbone, n.head, { followSize: s.followSize, mask: s.mask });
          } catch (err) {
            console.warn('Strong tracker: object tracker unavailable, continuing with colour + depth', err);
          }
          tracker = new StrongEdgeTracker({ ...edgeOpts, nano });
        } else {
          tracker = new EdgeTracker(edgeOpts);
        }
      } else if (s.tracker === 'object') {
        const n = await loadNano(m.modelBase!);
        tracker = new NanoTracker(n.ort, n.backbone, n.head, { followSize: s.followSize, mask: s.mask });
      } else if (s.tracker === 'dual') {
        tracker = new DualTracker(s.flowMode === 'advanced');
      } else {
        const kind = s.tracker === 'features' ? 'features' : s.tracker === 'frame' ? 'frame' : 'flow';
        tracker = new PointTracker({
          kind,
          model: s.model,
          shape: s.shape,
          followSize: s.followSize || s.cornerPin,
          followRotation: s.followRotation || s.cornerPin,
          cornerPin: s.cornerPin && s.shape === 'quad',
          advanced: s.flowMode === 'advanced',
          mask: s.mask,
        });
      }
      // Edge Track and local-ROI trackers build only a tiny local crop pyramid; frame/dual share a full-frame pyramid
      const levels = skipFullPyramid ? 0 : 4;
      const frame = makeFrame(f, levels);
      const quad = m.quad!.map((v, i) => (i % 2 ? v * f.h : v * f.w));
      const err = await tracker.init(frame, quad);
      if (err) {
        tracker = null;
        post({ id: m.id, ok: false, error: err });
        return;
      }
      let initPts: Float32Array | null = null;
      if (tracker.initialPoints) {
        initPts = tracker.initialPoints();
        for (let i = 0; i < initPts.length; i += 3) {
          initPts[i] /= f.w;
          initPts[i + 1] /= f.h;
        }
      }
      post({ id: m.id, ok: true, levels, points: initPts }, initPts ? [initPts.buffer] : []);
      return;
    }
    if (m.type === 'step') {
      if (!tracker) throw new Error('tracker not initialised');
      const f = m.frame!;
      const frame = makeFrame(f, skipFullPyramid ? 0 : 4);
      const r = normalise(await tracker.step(frame), f.w, f.h);
      post({ id: m.id, ok: true, result: r }, r.points ? [r.points.buffer] : []);
    }
  } catch (err) {
    post({ id: m.id, ok: false, error: err instanceof Error ? err.message : String(err) });
  }
};
