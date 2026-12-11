/// <reference lib="webworker" />
// Tracking worker. Runs all non-semantic trackers (`EdgeTracker`, `StrongEdgeTracker`, `NanoTracker`,
// `PointTracker`, `DualTracker`). Supports both single-frame (`init`/`step`) and full-clip worker-native
// WebCodecs decode + planar YUV luma (`runClip`) so tracking never waits on main-thread canvas/IPC per frame.
import { ALL_FORMATS, BlobSource, EncodedPacketSink, Input } from 'mediabunny';
import type { TrackSettings } from '../types';
import { resolveWasmBase } from '../lib/modelUrl';
import {
  G_H,
  G_W,
  R_H,
  R_W,
  SUPPORTED_COPY_FORMATS,
  buildGridSig,
  gridDiff,
  sampleRawToGray,
  sampleRawToRgba,
  type GridSig,
  type PlaneLayout,
} from '../lib/tracking/frames';
import { FpsMeter } from '../lib/tracking/guard';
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

export interface AlignSpecMsg {
  refData: ArrayBuffer;
  refW: number;
  refH: number;
  aroundSec: number;
  anchorSec: number;
  roi?: [number, number, number, number];
}

interface InMsg {
  id: number;
  type: 'init' | 'step' | 'dispose' | 'warm' | 'runClip' | 'cancel';
  settings?: TrackSettings;
  quad?: number[];
  frame?: FrameMsg;
  mask?: MaskImage | null;
  modelBase?: string;
  file?: Blob;
  w?: number;
  h?: number;
  srcStart?: number;
  limit?: number;
  align?: AlignSpecMsg;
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
let clipCanceled = false;
let wakeOnCancel: (() => void) | null = null;

const yieldCh = typeof MessageChannel !== 'undefined' ? new MessageChannel() : null;
const yieldQueue: (() => void)[] = [];
if (yieldCh) {
  yieldCh.port1.onmessage = () => {
    const fn = yieldQueue.shift();
    fn?.();
  };
}
const workerYield = () =>
  yieldCh
    ? new Promise<void>((r) => {
        yieldQueue.push(r);
        yieldCh.port2.postMessage(null);
      })
    : new Promise<void>((r) => setTimeout(r, 0));

const ORT_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0-dev.20250409-89f8206ba4/dist/';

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
      ortBase = await resolveWasmBase(ortBase, 'ort-wasm-simd-threaded.jsep.wasm', ORT_CDN);
      ort.env.wasm.wasmPaths = ortBase;
      let sameOriginOrt = true;
      try {
        sameOriginOrt = new URL(ortBase, self.location.href).origin === self.location.origin;
      } catch {
        sameOriginOrt = false;
      }
      const canThread = sameOriginOrt && self.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined';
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

async function createTracker(s: TrackSettings, modelBase: string): Promise<{ tracker: AnyTracker; skipFullPyramid: boolean }> {
  const edgeMode = !!s.edgeTrack && (s.tracker === 'object' || s.tracker === 'flow' || s.tracker === 'features');
  const skipPyr = edgeMode || s.tracker === 'object' || s.tracker === 'flow' || s.tracker === 'features' || s.tracker === 'dual';
  if (edgeMode) {
    const edgeOpts = {
      model: s.model,
      followSize: s.followSize,
      sensitivity: s.edgeSensitivity ?? 55,
      maxDots: s.edgeDots ?? 32,
      mask: s.mask,
    };
    if (s.strongTracker) {
      let nanoInst: NanoTracker | null = null;
      try {
        const n = await loadNano(modelBase);
        nanoInst = new NanoTracker(n.ort, n.backbone, n.head, { followSize: s.followSize, mask: s.mask });
      } catch (err) {
        console.warn('Strong tracker: object tracker unavailable, continuing with colour + depth', err);
      }
      return { tracker: new StrongEdgeTracker({ ...edgeOpts, nano: nanoInst }), skipFullPyramid: skipPyr };
    }
    return { tracker: new EdgeTracker(edgeOpts), skipFullPyramid: skipPyr };
  }
  if (s.tracker === 'object') {
    const n = await loadNano(modelBase);
    return { tracker: new NanoTracker(n.ort, n.backbone, n.head, { followSize: s.followSize, mask: s.mask }), skipFullPyramid: skipPyr };
  }
  if (s.tracker === 'dual') {
    return { tracker: new DualTracker(s.flowMode === 'advanced'), skipFullPyramid: skipPyr };
  }
  const kind = s.tracker === 'features' ? 'features' : s.tracker === 'frame' ? 'frame' : 'flow';
  return {
    tracker: new PointTracker({
      kind,
      model: s.model,
      shape: s.shape,
      followSize: s.followSize || s.cornerPin,
      followRotation: s.followRotation || s.cornerPin,
      cornerPin: s.cornerPin && s.shape === 'quad',
      advanced: s.flowMode === 'advanced',
      mask: s.mask,
    }),
    skipFullPyramid: skipPyr,
  };
}

function makeFrame(m: FrameMsg, levels: number): TrackerFrame {
  const rgba = new Uint8ClampedArray(m.data);
  const gray = grayFromRGBA(rgba, m.w, m.h);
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

function normalisePts(pts: Float32Array | null | undefined, w: number, h: number): Float32Array | null {
  if (!pts || !pts.length) return null;
  const out = new Float32Array(pts);
  for (let i = 0; i < out.length; i += 3) {
    out[i] /= w;
    out[i + 1] /= h;
  }
  return out;
}

const post = (msg: Record<string, unknown>, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(msg, transfer);

interface RawDecodedItem {
  t: number;
  raw: Uint8Array;
  layout: PlaneLayout[];
  fmt: string;
  vw: number;
  vh: number;
  vx: number;
  vy: number;
  matrix: string | null | undefined;
  fullRange: boolean;
}

async function runClipInWorker(m: InMsg) {
  if (typeof VideoDecoder === 'undefined') {
    post({ id: m.id, ok: false, code: 'fallback-main-source', error: 'no VideoDecoder' });
    return;
  }
  const settings = m.settings!;
  const w = m.w!;
  const h = m.h!;
  const srcStart = m.srcStart!;
  const limit = m.limit!;
  const normQuad = m.quad!;
  const align = m.align;
  const modelBase = m.modelBase!;
  clipCanceled = false;

  const trackerReadyPromise = createTracker(settings, modelBase);
  const input = new Input({ formats: ALL_FORMATS, source: new BlobSource(m.file!) });
  let disposed = false;
  let packetsIt: AsyncIterator<unknown> | null = null;
  let decoder: VideoDecoder | null = null;
  let heldPreFrame: VideoFrame | null = null;
  const ready: RawDecodedItem[] = [];
  const freeRawPool: Uint8Array[] = [];
  let prebuffered: RawDecodedItem[] = [];

  const allocRaw = (sz: number): Uint8Array => {
    for (let i = freeRawPool.length - 1; i >= 0; i--) {
      if (freeRawPool[i].length >= sz) {
        const b = freeRawPool[i];
        freeRawPool[i] = freeRawPool[freeRawPool.length - 1];
        freeRawPool.pop();
        return b;
      }
    }
    return new Uint8Array(sz);
  };
  const recycleRaw = (buf: Uint8Array) => {
    if (!disposed && freeRawPool.length < 28) freeRawPool.push(buf);
  };
  const disposeResources = () => {
    if (disposed) return;
    disposed = true;
    wakeOnCancel = null;
    ready.length = 0;
    prebuffered.length = 0;
    freeRawPool.length = 0;
    heldPreFrame?.close();
    heldPreFrame = null;
    if (packetsIt && typeof packetsIt.return === 'function') void packetsIt.return();
    if (decoder && decoder.state !== 'closed') {
      try {
        decoder.close();
      } catch {
        /* ignore */
      }
    }
    input.dispose();
  };

  try {
    const track = await input.getPrimaryVideoTrack();
    if (!track || !(await track.canDecode())) throw new Error('fallback-main-source');
    const rawCfg = await track.getDecoderConfig();
    if (!rawCfg) throw new Error('fallback-main-source');
    const cs = rawCfg.colorSpace;
    let decoderConfig: VideoDecoderConfig =
      cs && (!cs.matrix || !cs.primaries || !cs.transfer || cs.fullRange == null)
        ? {
            ...rawCfg,
            colorSpace: {
              primaries: cs.primaries ?? 'bt709',
              matrix: cs.matrix ?? 'bt709',
              transfer: cs.transfer ?? 'bt709',
              fullRange: cs.fullRange ?? false,
            },
          }
        : rawCfg;
    const sup = await VideoDecoder.isConfigSupported(decoderConfig);
    if (!sup.supported) {
      const swCfg: VideoDecoderConfig = { ...decoderConfig, hardwareAcceleration: 'prefer-software' };
      const swSup = await VideoDecoder.isConfigSupported(swCfg);
      if (!swSup.supported) throw new Error('fallback-main-source');
      decoderConfig = swCfg;
    }

    const [codec, rotation, flip, first] = await Promise.all([
      track.getCodec(),
      track.getRotation(),
      track.getFlip(),
      track.getFirstTimestamp(),
    ]);
    const openAt = align ? Math.max(0, Math.min(srcStart, align.aroundSec) - 0.35) : srcStart;
    const exactTs = first + openAt;
    const startTs = Math.max(first, exactTs - 1e-3);
    const packetSink = new EncodedPacketSink(track);
    const startPacket = await packetSink.getPacket(startTs, { verifyKeyPackets: true });
    const preRoll = codec === 'avc' || codec === 'hevc' ? 1 : 0;
    const keyPacket =
      (await packetSink.getKeyPacket((startPacket?.timestamp ?? startTs) - preRoll, { verifyKeyPackets: true })) ??
      (await packetSink.getFirstKeyPacket({ verifyKeyPackets: true }));
    if (!keyPacket || keyPacket.sideData?.alpha) throw new Error('fallback-main-source');

    const MAX_QUEUE = 24;
    let ended = false;
    let decodeErr: unknown = null;
    let started = false;
    let heldPreTs = 0;
    let pendingConversions = 0;
    let convertChain: Promise<void> = Promise.resolve();
    let wakeWaiter: (() => void) | null = null;
    let wakePump: (() => void) | null = null;
    const signalWaiter = () => {
      const fn = wakeWaiter;
      wakeWaiter = null;
      fn?.();
    };
    const signalPump = () => {
      const fn = wakePump;
      wakePump = null;
      fn?.();
    };
    wakeOnCancel = () => {
      signalWaiter();
      signalPump();
    };

    const convertFrame = async (vf: VideoFrame, tSec: number) => {
      try {
        if (disposed) return;
        const fmt = vf.format;
        if (!fmt || !SUPPORTED_COPY_FORMATS.has(fmt)) {
          throw new Error('fallback-main-source');
        }
        const sz = vf.allocationSize();
        const buf = allocRaw(sz);
        const layout = await vf.copyTo(buf);
        if (disposed) return;
        const rect = vf.visibleRect ?? { x: 0, y: 0, width: vf.codedWidth, height: vf.codedHeight };
        ready.push({
          t: tSec - first,
          raw: buf,
          layout,
          fmt,
          vw: rect.width,
          vh: rect.height,
          vx: rect.x,
          vy: rect.y,
          matrix: vf.colorSpace?.matrix ?? decoderConfig.colorSpace?.matrix,
          fullRange: !!(vf.colorSpace?.fullRange ?? decoderConfig.colorSpace?.fullRange),
        });
        signalWaiter();
      } catch (err) {
        if (!decodeErr) decodeErr = err instanceof Error && err.message === 'fallback-main-source' ? err : new Error('fallback-main-source');
        ended = true;
        signalWaiter();
        signalPump();
      } finally {
        vf.close();
      }
    };

    decoder = new VideoDecoder({
      output: (vf) => {
        if (disposed || clipCanceled) {
          vf.close();
          return;
        }
        const tSec = vf.timestamp / 1e6;
        if (!started) {
          if (tSec < startTs) {
            heldPreFrame?.close();
            heldPreFrame = vf;
            heldPreTs = tSec;
            signalPump();
            return;
          }
          started = true;
          const prev = heldPreFrame;
          const prevTs = heldPreTs;
          heldPreFrame = null;
          if (prev) {
            if (tSec - exactTs > 2e-3) {
              pendingConversions++;
              convertChain = convertChain
                .then(() => convertFrame(prev, prevTs))
                .finally(() => {
                  pendingConversions--;
                  signalPump();
                });
            } else {
              prev.close();
            }
          }
        }
        pendingConversions++;
        convertChain = convertChain
          .then(() => convertFrame(vf, tSec))
          .finally(() => {
            pendingConversions--;
            signalPump();
          });
      },
      error: (err) => {
        decodeErr = err;
        ended = true;
        signalWaiter();
        signalPump();
      },
    });
    decoder.addEventListener('dequeue', signalPump);
    decoder.configure(decoderConfig);

    const it = packetSink.packets(keyPacket, undefined, { verifyKeyPackets: false });
    packetsIt = it;

    // Background packet pump
    void (async () => {
      try {
        while (!disposed && !decodeErr && !clipCanceled) {
          const r = await it.next();
          if (r.done || disposed || decodeErr || clipCanceled) break;
          const pkt = r.value;
          if (pkt.sideData?.alpha) throw new Error('fallback-main-source');
          while (!disposed && !decodeErr && !clipCanceled && ready.length + pendingConversions + decoder!.decodeQueueSize >= MAX_QUEUE) {
            await new Promise<void>((resolve) => {
              wakePump = resolve;
            });
          }
          if (disposed || decodeErr || clipCanceled) break;
          decoder!.decode(pkt.toEncodedVideoChunk());
        }
        if (!disposed && !decodeErr && !clipCanceled && decoder!.state === 'configured') {
          await decoder!.flush();
          if (!started && heldPreFrame && !disposed) {
            const lastHeld = heldPreFrame;
            const lastHeldTs = heldPreTs;
            heldPreFrame = null;
            started = true;
            pendingConversions++;
            convertChain = convertChain
              .then(() => convertFrame(lastHeld, lastHeldTs))
              .finally(() => {
                pendingConversions--;
                signalPump();
              });
          }
          await convertChain;
        }
      } catch (err) {
        if (!decodeErr) decodeErr = err;
      } finally {
        (heldPreFrame as VideoFrame | null)?.close();
        heldPreFrame = null;
        ended = true;
        void it.return();
        if (decoder && decoder.state !== 'closed') {
          try {
            decoder.close();
          } catch {
            /* ignore */
          }
        }
        signalWaiter();
      }
    })();

    const popRaw = async (): Promise<RawDecodedItem | null> => {
      if (prebuffered.length > 0) return prebuffered.shift()!;
      while (ready.length === 0) {
        if (decodeErr) throw decodeErr;
        if (ended || disposed || clipCanceled) return null;
        await new Promise<void>((resolve) => {
          wakeWaiter = resolve;
        });
      }
      const item = ready.shift()!;
      signalPump();
      return item;
    };

    // Wait for first frame cleanly so unsupported copyTo/codecs fall back before any tracking starts
    const firstCheck = await popRaw();
    if (!firstCheck) throw decodeErr ?? new Error('fallback-main-source');
    prebuffered.push(firstCheck);

    let tShift = 0;
    if (align) {
      const refData = new Uint8ClampedArray(align.refData);
      const refImg = { width: align.refW, height: align.refH, data: refData };
      const gSig = buildGridSig(refImg, G_W, G_H, 0, 0, 1, 1);
      let rSig: GridSig | null = null;
      if (align.roi) {
        const [cx, cy, rw, rh] = align.roi;
        const hw = Math.max(0.08, Math.min(0.26, rw * 0.85));
        const hh = Math.max(0.08, Math.min(0.26, rh * 0.85));
        const x0 = Math.max(0, Math.min(0.84, cx - hw));
        const y0 = Math.max(0, Math.min(0.84, cy - hh));
        const x1 = Math.min(1, Math.max(x0 + 0.12, cx + hw));
        const y1 = Math.min(1, Math.max(y0 + 0.12, cy + hh));
        rSig = buildGridSig(refImg, R_W, R_H, x0, y0, x1, y1);
      }
      const minStopT = Math.max(align.aroundSec, align.anchorSec) + 0.08;
      const maxT = Math.max(align.anchorSec, align.aroundSec) + 0.38;
      const cand: { item: RawDecodedItem; err: number }[] = [];
      let bestIdx = 0;
      let bestScore = Infinity;
      const alignRgba = new Uint8ClampedArray(w * h * 4);
      const alignObj = { width: w, data: alignRgba };
      for (let i = 0; i < 96; i++) {
        const itm = await popRaw();
        if (!itm) break;
        sampleRawToRgba(itm.raw, itm.layout, itm.fmt, itm.vw, itm.vh, itm.vx, itm.vy, rotation, flip, itm.matrix, itm.fullRange, w, h, alignRgba);
        const gErr = gridDiff(alignObj, gSig);
        const err = rSig ? 0.45 * gErr + 0.55 * gridDiff(alignObj, rSig) : gErr;
        const score = err + Math.abs(itm.t - align.aroundSec) * 2.2;
        cand.push({ item: itm, err });
        if (score < bestScore) {
          bestScore = score;
          bestIdx = cand.length - 1;
        }
        if (itm.t > maxT) break;
        if (itm.t >= minStopT && cand[bestIdx].err < 3.5 && cand.length - 1 > bestIdx && err > cand[bestIdx].err * 1.8 + 2.0) break;
      }
      if (cand.length > 0) {
        const bestT = cand[bestIdx].item.t;
        tShift = Math.abs(align.anchorSec - bestT) <= 1.5 ? align.anchorSec - bestT : 0;
        for (let i = 0; i < bestIdx; i++) recycleRaw(cand[i].item.raw);
        prebuffered = cand.slice(bestIdx).map((c) => c.item);
      }
    }

    const { tracker: tkr, skipFullPyramid: skipPyr } = await trackerReadyPromise;
    const lvls = skipPyr ? 0 : 4;
    const grayA = new Float32Array(w * h);
    const grayB = new Float32Array(w * h);
    const rgbaA = new Uint8ClampedArray(w * h * 4);
    const rgbaB = new Uint8ClampedArray(w * h * 4);

    const buildTrackerFrame = (item: RawDecodedItem, idx: number, forceRgba: boolean): { frame: TrackerFrame; getRgba: () => Uint8ClampedArray } => {
      const gray = idx & 1 ? grayB : grayA;
      sampleRawToGray(item.raw, item.layout, item.fmt, item.vw, item.vh, item.vx, item.vy, rotation, flip, item.fullRange, w, h, gray);
      let cachedRgba: Uint8ClampedArray | null = null;
      const getRgba = () => {
        if (!cachedRgba) {
          const dst = idx & 1 ? rgbaB : rgbaA;
          cachedRgba = sampleRawToRgba(item.raw, item.layout, item.fmt, item.vw, item.vh, item.vx, item.vy, rotation, flip, item.matrix, item.fullRange, w, h, dst);
        }
        return cachedRgba;
      };
      if (forceRgba) getRgba();
      return {
        frame: {
          w,
          h,
          gray,
          pyr: lvls > 0 ? buildPyramid(gray, w, h, lvls) : [],
          rgba: cachedRgba,
          ensureRgba: getRgba,
          mask: null,
        },
        getRgba,
      };
    };

    const item0 = await popRaw();
    if (!item0) throw new Error('No frames could be read from this clip');
    const t0 = item0.t + tShift;
    const { frame: frame0, getRgba: getRgba0 } = buildTrackerFrame(item0, 0, true);
    const pxQuad = normQuad.map((v, i) => (i % 2 ? v * h : v * w));
    const initErr = await tkr.init(frame0, pxQuad);
    const initPreview = new Uint8ClampedArray(getRgba0()).buffer;
    recycleRaw(item0.raw);

    if (initErr) {
      disposeResources();
      if (settings.edgeTrack) {
        post({ id: m.id, ok: true, result: { edgeInitFailed: true, t: [], q: [], c: [], s: [], p: [], roi: normQuad.slice(), points: null, state: 0, frameDuration: 1 / 30, lost: false, canceled: false } });
        return;
      }
      post({ id: m.id, ok: false, error: initErr });
      return;
    }

    const initPts = normalisePts(tkr.initialPoints?.(), w, h);
    const initTransfer: Transferable[] = [initPreview];
    if (initPts) initTransfer.push(initPts.buffer);
    post(
      {
        id: m.id,
        type: 'clipProgress',
        init: true,
        t0,
        points: initPts,
        previewRgba: initPreview,
        state: 0,
      },
      initTransfer,
    );

    const fps = new FpsMeter(12);
    let lastT = t0;
    let frameDuration = 1 / 30;
    let batchT: number[] = [];
    let batchQ: number[] = [];
    let batchC: number[] = [];
    let batchS: number[] = [];
    let batchP: number[] = [];
    let lastRoi = normQuad.slice();
    let lastPoints: Float32Array | null = initPts;
    let lastState: 0 | 1 = 0;
    let lost = false;
    let stepIdx = 0;
    let lastPost = performance.now();
    let lastPreview = lastPost;

    while (!clipCanceled) {
      const item = await popRaw();
      if (!item || clipCanceled) {
        if (item) recycleRaw(item.raw);
        break;
      }
      const t = item.t + tShift;
      if (t > limit + 1e-4) {
        recycleRaw(item.raw);
        break;
      }
      if (t > lastT) frameDuration = frameDuration * 0.8 + (t - lastT) * 0.2;
      lastT = t;
      stepIdx++;

      const { frame, getRgba } = buildTrackerFrame(item, stepIdx, false);
      const r = normalise(await tkr.step(frame), w, h);
      const now = performance.now();
      const wantPreview = now - lastPreview >= 260;
      const previewBuf = wantPreview ? new Uint8ClampedArray(getRgba()).buffer : null;
      recycleRaw(item.raw);

      fps.mark(now);
      batchT.push(t);
      for (let k = 0; k < 8; k++) batchQ.push(r.quad[k]);
      batchC.push(r.conf);
      batchS.push(r.state);
      batchP.push(r.tilt?.[0] ?? 0, r.tilt?.[1] ?? 0);
      lastRoi = r.roi;
      lastPoints = r.points;
      lastState = r.state;
      if (r.lost) {
        lost = true;
        if (previewBuf) {
          const ptsCopy = lastPoints ? new Float32Array(lastPoints) : null;
          const tr: Transferable[] = [previewBuf];
          if (ptsCopy) tr.push(ptsCopy.buffer);
          post(
            {
              id: m.id,
              type: 'clipProgress',
              t: batchT,
              q: batchQ,
              c: batchC,
              s: batchS,
              p: batchP,
              roi: lastRoi,
              points: ptsCopy,
              state: lastState,
              fps: fps.fps,
              progress: Math.min(1, (t - srcStart) / Math.max(1e-3, limit - srcStart)),
              previewRgba: previewBuf,
            },
            tr,
          );
          batchT = [];
          batchQ = [];
          batchC = [];
          batchS = [];
          batchP = [];
        }
        break;
      }

      if (now - lastPost >= 80 || previewBuf) {
        const ptsCopy = lastPoints ? new Float32Array(lastPoints) : null;
        const tr: Transferable[] = [];
        if (ptsCopy) tr.push(ptsCopy.buffer);
        if (previewBuf) tr.push(previewBuf);
        post(
          {
            id: m.id,
            type: 'clipProgress',
            t: batchT,
            q: batchQ,
            c: batchC,
            s: batchS,
            p: batchP,
            roi: lastRoi,
            points: ptsCopy,
            state: lastState,
            fps: fps.fps,
            progress: Math.min(1, (t - srcStart) / Math.max(1e-3, limit - srcStart)),
            ...(previewBuf ? { previewRgba: previewBuf } : {}),
          },
          tr,
        );
        batchT = [];
        batchQ = [];
        batchC = [];
        batchS = [];
        batchP = [];
        lastPost = now;
        if (previewBuf) lastPreview = now;
      }
      if (stepIdx % 16 === 0) await workerYield();
    }

    const finalPts = lastPoints ? new Float32Array(lastPoints) : null;
    const finalTr: Transferable[] = [];
    if (finalPts) finalTr.push(finalPts.buffer);
    disposeResources();
    post(
      {
        id: m.id,
        ok: true,
        result: {
          edgeInitFailed: false,
          t: batchT,
          q: batchQ,
          c: batchC,
          s: batchS,
          p: batchP,
          roi: lastRoi,
          points: finalPts,
          state: lastState,
          frameDuration,
          lost,
          canceled: clipCanceled,
        },
      },
      finalTr,
    );
  } catch (err) {
    disposeResources();
    const msg = err instanceof Error ? err.message : String(err);
    const isFallback = msg === 'fallback-main-source' || msg.includes('VideoDecoder');
    post({ id: m.id, ok: false, ...(isFallback ? { code: 'fallback-main-source' } : {}), error: msg });
  }
}

self.onmessage = async (e: MessageEvent<InMsg>) => {
  const m = e.data;
  try {
    if (m.type === 'cancel') {
      clipCanceled = true;
      wakeOnCancel?.();
      return;
    }
    if (m.type === 'runClip') {
      await runClipInWorker(m);
      return;
    }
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
      const built = await createTracker(s, m.modelBase!);
      tracker = built.tracker;
      skipFullPyramid = built.skipFullPyramid;
      needsColour = skipFullPyramid;
      const levels = skipFullPyramid ? 0 : 4;
      const frame = makeFrame(f, levels);
      const quad = m.quad!.map((v, i) => (i % 2 ? v * f.h : v * f.w));
      const err = await tracker.init(frame, quad);
      if (err) {
        tracker = null;
        post({ id: m.id, ok: false, error: err });
        return;
      }
      const initPts = normalisePts(tracker.initialPoints?.(), f.w, f.h);
      post({ id: m.id, ok: true, levels, points: initPts }, initPts ? [initPts.buffer] : []);
      return;
    }
    if (m.type === 'step') {
      if (!tracker) throw new Error('tracker not initialised');
      const f = m.frame!;
      const frame = makeFrame(f, skipFullPyramid ? 0 : 4);
      const r = normalise(await tracker.step(frame), f.w, f.h);
      const ptsCopy = r.points ? new Float32Array(r.points) : null;
      const res = ptsCopy ? { ...r, points: ptsCopy } : r;
      post({ id: m.id, ok: true, result: res }, ptsCopy ? [ptsCopy.buffer] : []);
    }
  } catch (err) {
    post({ id: m.id, ok: false, error: err instanceof Error ? err.message : String(err) });
  }
};
