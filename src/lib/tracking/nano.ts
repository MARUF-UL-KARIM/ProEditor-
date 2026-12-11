// Object tracker: NanoTrack v2+ (Dynamic Siamese ONNX + Multi-View Gallery + Global Appearance Re-ID).
//
// Pipeline:
//   init   – embed pristine anchor exemplar zf0 (127×127), calibrate self-bias on frame 0,
//            build center-weighted universal appearance profile (color/luma histogram + inner patch).
//   step   – genuine neural NanoTrack evaluation on EVERY frame (zero fake/skipped frames):
//            1) Adaptive velocity-predicted 255×255 search crop (~1.5ms LUT crop + ~25ms ORT);
//            2) If anchor score softens under viewpoint/angle changes, test multi-view gallery on same xf;
//            3) If fast motion/reversal misses 255 window, escalate immediately on same frame to
//               dynamic 383×383 (2.25× area) 24×24 feature map with velocity-ordered 16×16 slicing;
//            4) Zero-drift sub-pixel refinement: continuous soft-peak decoding + self-bias cancellation +
//               stillness gate & CNN-bounded 25×25 ZNCC sub-pixel patch lock + velocity-adaptive OneEuro;
//            5) Continuous universal re-detection when occluded, out-of-frame, or rotated away:
//               never hard-aborts mid-clip; scans global appearance proposals + sweeping 383×383 tiles
//               across the whole frame against the multi-view gallery until target returns.
import { OneEuro } from './math';
import { MistakeLedger } from './guard';
import { AnchorModel } from './anchor';
import { MotionKalman } from './kalman';
import { PixelMotion } from './phasecorr';
import { blurTemplateAlongMotion, type ShakeEstimate } from './shake';
import type { MaskImage, StepOut, TrackerFrame } from './pointTracker';

export interface OrtTensor {
  data: Float32Array;
  dims: readonly number[];
}
export interface OrtSession {
  inputNames: readonly string[];
  outputNames: readonly string[];
  run(feeds: Record<string, unknown>): Promise<Record<string, OrtTensor>>;
}
export interface OrtLike {
  Tensor: new (type: 'float32', data: Float32Array, dims: number[]) => unknown;
}

const EXEMPLAR = 127;
const INSTANCE = 255;
const DYN_383 = 383;
const DYN_383_GRID = 24;
const STRIDE = 16;
const SCORE = (INSTANCE - EXEMPLAR) / STRIDE + 8; // 16
const N_CELLS = SCORE * SCORE; // 256
const CONTEXT = 0.5;
const PENALTY_K = 0.11;
const LR = 0.30;

const PATCH_N = 25;
const PATCH_LEN = PATCH_N * PATCH_N;
const HIST_BINS = 80; // 64 RGB (4×4×4) + 16 luma
const HIST_COARSE = 12; // 8 RGB (2×2×2) + 4 luma — survives blur and lighting shifts
const MAX_VIEWS = 6; // slot 0 = immutable zf0 anchor + up to 5 diverse crisp viewpoints

const hann = (() => {
  const w = new Float32Array(N_CELLS);
  const h1 = new Float32Array(SCORE);
  for (let i = 0; i < SCORE; i++) h1[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (SCORE - 1));
  for (let y = 0; y < SCORE; y++) for (let x = 0; x < SCORE; x++) w[y * SCORE + x] = h1[y] * h1[x];
  return w;
})();

const GRID_X = (() => {
  const g = new Float32Array(N_CELLS);
  for (let i = 0; i < N_CELLS; i++) g[i] = ((i % SCORE) - SCORE * 0.5) * STRIDE + INSTANCE * 0.5;
  return g;
})();

const GRID_Y = (() => {
  const g = new Float32Array(N_CELLS);
  for (let i = 0; i < N_CELLS; i++) g[i] = (Math.floor(i / SCORE) - SCORE * 0.5) * STRIDE + INSTANCE * 0.5;
  return g;
})();

const SLICE_CORNERS_383: readonly [number, number][] = [
  [0, 0],
  [0, 8],
  [8, 0],
  [8, 8],
];

const sizeCal = (w: number, h: number) => {
  const pad = (w + h) * 0.5;
  return Math.sqrt((w + pad) * (h + pad));
};

function bhattacharyya(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.sqrt(a[i] * b[i]);
  return s;
}

function cosineSim(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const va = a[i];
    const vb = b[i];
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const den = Math.sqrt(na * nb);
  return den > 1e-9 ? dot / den : 0;
}

interface GalleryView {
  data: Float32Array;
  tensor: unknown;
  hist: Float32Array;
  aspect: number;
  lastUsed: number;
}

interface DecodedHit {
  score: number;
  psr: number;
  x: number;
  y: number;
  w: number;
  h: number;
  pen: number;
}

/** Individual switches for the newer tracking aids (all on by default; used to measure each one on its own). */
export interface TrackerTuning {
  /** lead the search window with the phase-correlation pixel-motion sensor */
  pixelLead: boolean;
  /** re-register the exact selection every frame (anchor) */
  anchor: boolean;
  /** go straight to the wide 383 window when the prediction is too uncertain for the 255 one */
  preEscalate: boolean;
}

export const DEFAULT_TUNING: TrackerTuning = { pixelLead: true, anchor: true, preEscalate: true };

export class NanoTracker {
  private ort: OrtLike;
  private backbone: OrtSession;
  private head: OrtSession;

  private gallery: GalleryView[] = [];
  private activeViewIdx = 0;

  private zCropBuf = new Float32Array(3 * EXEMPLAR * EXEMPLAR);
  private xCropBuf = new Float32Array(3 * INSTANCE * INSTANCE);
  private x383CropBuf = new Float32Array(3 * DYN_383 * DYN_383);
  private sliceBuf = new Float32Array(48 * 16 * 16);

  private zTensor: unknown | null = null;
  private xTensor: unknown | null = null;
  private x383Tensor: unknown | null = null;
  private sliceTensor: unknown | null = null;

  // Precomputed X LUT for fast crop resampling (max out = 383)
  private lutXi = new Int32Array(DYN_383);
  private lutFx = new Float32Array(DYN_383);

  private cellScore = new Float32Array(N_CELLS);
  private cellPen = new Float32Array(N_CELLS);
  private cellCx = new Float32Array(N_CELLS);
  private cellCy = new Float32Array(N_CELLS);
  private cellW = new Float32Array(N_CELLS);
  private cellH = new Float32Array(N_CELLS);

  private px = 0;
  private py = 0;
  private rawPx = 0;
  private rawPy = 0;
  private vx = 0;
  private vy = 0;
  /** camera-compensated target velocity & acceleration (shake subtracted cleanly) */
  private relVx = 0;
  private relVy = 0;
  private relAx = 0;
  private relAy = 0;
  /** smoothed change of velocity, used to lead the search window on accelerating targets */
  private ax = 0;
  private ay = 0;
  /** sharpness of the target on the first frame; a drop against it means motion blur / defocus */
  private sharpRef = 0;
  private blur = 0;
  private lastEscalate = -99;
  /** places where a re-acquired lock failed again, so the same wrong target is not picked repeatedly */
  private ledger = new MistakeLedger();
  private lastRelock: { x: number; y: number; frame: number } | null = null;
  private relockFails = 0;
  private tw = 0;
  private th = 0;
  private rawTw = 0;
  private rawTh = 0;
  private w0 = 0;
  private h0 = 0;
  private lastGoodX = 0;
  private lastGoodY = 0;
  private lostVx = 0;
  private lostVy = 0;

  // Self-bias calibrated once on frame 0 to eliminate initial sub-cell offset drift
  private biasX = 0;
  private biasY = 0;
  private baseScore = 0.9;

  private avg: [number, number, number] = [0, 0, 0];
  private searching = 0;
  private frameNo = 0;
  private tileCursor = 0;
  private followSize: boolean;
  private maskMode: 'none' | 'subject' | 'background';

  // ── new: pixel-motion sensor (phase correlation), motion filter and the anchor ──
  /** measures camera shake and the target's own motion straight from the pixels */
  private pixels = new PixelMotion();
  /** constant-acceleration filter: prediction *and* its uncertainty */
  private kalman = new MotionKalman();
  /** the exact selection, re-registered on every frame */
  private anchor = new AnchorModel();
  /** frames since the anchor last agreed with the network */
  private anchorMiss = 0;
  /** frame of the last re-acquisition, so the anchor stays quiet while the lock settles */
  private lastRelockFrame = -99;
  private lastDecode = { cx: 0, cy: 0, scaleZ: 1, idx: 0 };

  private fx = new OneEuro(2.8, 0.72, 7.0);
  private fy = new OneEuro(2.8, 0.72, 7.0);
  private fw = new OneEuro(0.45, 0.04, 3.0);
  private fh = new OneEuro(0.45, 0.04, 3.0);

  // Zero-drift inner patch lock & universal appearance descriptor
  private patchPrev = new Float32Array(PATCH_LEN);
  private patchTemp = new Float32Array(PATCH_LEN);
  private patchAnchor = new Float32Array(PATCH_LEN);
  private patchBlurTmp = new Float32Array(PATCH_LEN);
  private hasPatchPrev = false;
  private hist0 = new Float32Array(HIST_BINS);
  private histTmp = new Float32Array(HIST_BINS);
  private histC0 = new Float32Array(HIST_COARSE);
  private histCTmp = new Float32Array(HIST_COARSE);
  private lumaGridPrev = new Float32Array(0);
  private lumaGridCurr = new Float32Array(0);
  private lumaW = 0;
  private lumaH = 0;
  private lumaPrevRgba: Uint8ClampedArray | null = null;
  private lumaCurrRgba: Uint8ClampedArray | null = null;
  private lumaRgbaW = 0;
  private lumaRgbaH = 0;
  private lumaGridFrame = -1;
  private patchXi = new Int32Array(PATCH_N);
  private patchFx = new Float32Array(PATCH_N);
  private refineGrid = new Float64Array(9);
  private lastOnnxFrame = 0;

  // 2-frame verification candidate for far/ambiguous re-acquisition
  private reacqCand: { x: number; y: number; w: number; h: number; score: number; viewIdx: number; age: number } | null = null;

  /** last raw network score, 0–1 */
  score = 0;

  private tune: TrackerTuning;

  constructor(ort: OrtLike, backbone: OrtSession, head: OrtSession, opts: { followSize: boolean; mask: 'none' | 'subject' | 'background'; tune?: Partial<TrackerTuning> }) {
    this.tune = { ...DEFAULT_TUNING, ...(opts.tune ?? {}) };
    this.ort = ort;
    this.backbone = backbone;
    this.head = head;
    this.followSize = opts.followSize;
    this.maskMode = opts.mask;
  }

  get pyramidLevels() {
    return 0;
  }

  private requireRgba(f: TrackerFrame): Uint8ClampedArray | null {
    return f.rgba ?? f.ensureRgba?.() ?? null;
  }

  /** Fast square crop centred on (cx, cy), resampled into `data` (CHW float BGR, NanoTrack v2 convention). */
  private crop(f: TrackerFrame, cx: number, cy: number, size: number, out: number, mask: MaskImage | null, data: Float32Array): Float32Array {
    const rgba = this.requireRgba(f)!;
    const { w, h } = f;
    const plane = out * out;
    const plane2 = 2 * plane;
    const k = size / out;
    const halfOut = (out - 1) * 0.5;
    const [ab, ag, ar] = this.avg;

    if (!mask) {
      const xStart = cx - halfOut * k;
      const xiArr = this.lutXi;
      const fxArr = this.lutFx;
      let iSafe0 = out;
      let iSafe1 = 0;
      for (let i = 0; i < out; i++) {
        const sx = xStart + i * k;
        const xi = sx >= 0 ? (sx | 0) : Math.floor(sx);
        xiArr[i] = xi;
        fxArr[i] = sx - xi;
        if (xi >= 0 && xi + 1 < w) {
          if (i < iSafe0) iSafe0 = i;
          iSafe1 = i + 1;
        }
      }

      const yStart = cy - halfOut * k;
      for (let j = 0; j < out; j++) {
        const sy = yStart + j * k;
        const yi = sy >= 0 ? (sy | 0) : Math.floor(sy);
        const fy = sy - yi;
        const omfy = 1 - fy;
        const yIn = yi >= 0 && yi + 1 < h;
        const row0 = yi * w;
        const outRow = j * out;

        if (yIn) {
          // Left border if any
          for (let i = 0; i < iSafe0; i++) {
            const xi = xiArr[i];
            const fx = fxArr[i];
            let b = 0, g = 0, r = 0;
            for (let t = 0; t < 4; t++) {
              const xx = xi + (t & 1), yy = yi + (t >> 1);
              const wgt = (t & 1 ? fx : 1 - fx) * (t >> 1 ? fy : omfy);
              if (wgt === 0) continue;
              if (xx >= 0 && xx < w) {
                const p = (yy * w + xx) << 2;
                b += rgba[p + 2] * wgt;
                g += rgba[p + 1] * wgt;
                r += rgba[p] * wgt;
              } else {
                b += ab * wgt;
                g += ag * wgt;
                r += ar * wgt;
              }
            }
            const o = outRow + i;
            data[o] = b;
            data[plane + o] = g;
            data[plane2 + o] = r;
          }
          // Fast interior loop: factorized horizontal/vertical lerp (3 muls/ch instead of 7) with zero bounds checks
          const rowByteStride = w << 2;
          for (let i = iSafe0; i < iSafe1; i++) {
            const xi = xiArr[i];
            const fx = fxArr[i];
            const p00 = (row0 + xi) << 2;
            const p01 = p00 + 4;
            const p10 = p00 + rowByteStride;
            const p11 = p10 + 4;
            const o = outRow + i;
            const b0 = rgba[p00 + 2] + (rgba[p01 + 2] - rgba[p00 + 2]) * fx;
            const b1 = rgba[p10 + 2] + (rgba[p11 + 2] - rgba[p10 + 2]) * fx;
            data[o] = b0 + (b1 - b0) * fy;
            const g0 = rgba[p00 + 1] + (rgba[p01 + 1] - rgba[p00 + 1]) * fx;
            const g1 = rgba[p10 + 1] + (rgba[p11 + 1] - rgba[p10 + 1]) * fx;
            data[plane + o] = g0 + (g1 - g0) * fy;
            const r0 = rgba[p00] + (rgba[p01] - rgba[p00]) * fx;
            const r1 = rgba[p10] + (rgba[p11] - rgba[p10]) * fx;
            data[plane2 + o] = r0 + (r1 - r0) * fy;
          }
          // Right border if any
          for (let i = iSafe1; i < out; i++) {
            const xi = xiArr[i];
            const fx = fxArr[i];
            let b = 0, g = 0, r = 0;
            for (let t = 0; t < 4; t++) {
              const xx = xi + (t & 1), yy = yi + (t >> 1);
              const wgt = (t & 1 ? fx : 1 - fx) * (t >> 1 ? fy : omfy);
              if (wgt === 0) continue;
              if (xx >= 0 && xx < w) {
                const p = (yy * w + xx) << 2;
                b += rgba[p + 2] * wgt;
                g += rgba[p + 1] * wgt;
                r += rgba[p] * wgt;
              } else {
                b += ab * wgt;
                g += ag * wgt;
                r += ar * wgt;
              }
            }
            const o = outRow + i;
            data[o] = b;
            data[plane + o] = g;
            data[plane2 + o] = r;
          }
        } else {
          for (let i = 0; i < out; i++) {
            const xi = xiArr[i];
            const fx = fxArr[i];
            let b = 0, g = 0, r = 0;
            for (let t = 0; t < 4; t++) {
              const xx = xi + (t & 1), yy = yi + (t >> 1);
              const wgt = (t & 1 ? fx : 1 - fx) * (t >> 1 ? fy : omfy);
              if (wgt === 0) continue;
              if (xx >= 0 && yy >= 0 && xx < w && yy < h) {
                const p = (yy * w + xx) << 2;
                b += rgba[p + 2] * wgt;
                g += rgba[p + 1] * wgt;
                r += rgba[p] * wgt;
              } else {
                b += ab * wgt;
                g += ag * wgt;
                r += ar * wgt;
              }
            }
            const o = outRow + i;
            data[o] = b;
            data[plane + o] = g;
            data[plane2 + o] = r;
          }
        }
      }
      return data;
    }

    for (let j = 0; j < out; j++) {
      const sy = cy + (j - halfOut) * k;
      const yi = Math.floor(sy);
      const fy = sy - yi;
      for (let i = 0; i < out; i++) {
        const sx = cx + (i - halfOut) * k;
        const xi = Math.floor(sx);
        const fx = sx - xi;
        let b = 0, g = 0, r = 0;
        for (let t = 0; t < 4; t++) {
          const xx = xi + (t & 1), yy = yi + (t >> 1);
          const wgt = (t & 1 ? fx : 1 - fx) * (t >> 1 ? fy : 1 - fy);
          if (wgt === 0) continue;
          let pb = ab, pg = ag, pr = ar;
          if (xx >= 0 && yy >= 0 && xx < w && yy < h) {
            const m = mask.data[Math.min(mask.h - 1, Math.floor((yy / h) * mask.h)) * mask.w + Math.min(mask.w - 1, Math.floor((xx / w) * mask.w))];
            const keep = this.maskMode === 'subject' ? m > 96 : m < 128;
            if (keep) {
              const p = (yy * w + xx) << 2;
              pb = rgba[p + 2];
              pg = rgba[p + 1];
              pr = rgba[p];
            }
          }
          b += pb * wgt;
          g += pg * wgt;
          r += pr * wgt;
        }
        const o = j * out + i;
        data[o] = b;
        data[plane + o] = g;
        data[plane2 + o] = r;
      }
    }
    return data;
  }

  private mean(f: TrackerFrame) {
    const rgba = f.rgba ?? f.ensureRgba?.();
    if (!rgba) return;
    let b = 0, g = 0, r = 0, n = 0;
    const step = 4 * 67;
    for (let i = 0; i < rgba.length; i += step) {
      b += rgba[i + 2];
      g += rgba[i + 1];
      r += rgba[i];
      n++;
    }
    this.avg = n > 0 ? [b / n, g / n, r / n] : [0, 0, 0];
  }

  /** Mean gradient strength inside the target box (sampled coarsely). Low values mean blur. */
  private sharpnessAt(f: TrackerFrame, cx: number, cy: number): number {
    const { w, h } = f;
    const hasGray = f.gray.length >= w * h;
    const rgba = hasGray ? null : (f.rgba ?? f.ensureRgba?.() ?? null);
    if (!hasGray && !rgba) return 0;
    const span = Math.max(6, Math.min(this.rawTw, this.rawTh) * 0.5);
    const G = 7;
    let sum = 0;
    let n = 0;
    if (hasGray) {
      const gray = f.gray;
      for (let gy = 0; gy < G; gy++) {
        const y = Math.round(cy + (((gy + 0.5) / G) * 2 - 1) * span);
        if (y < 1 || y >= h - 1) continue;
        const row = y * w;
        for (let gx = 0; gx < G; gx++) {
          const x = Math.round(cx + (((gx + 0.5) / G) * 2 - 1) * span);
          if (x < 1 || x >= w - 1) continue;
          const p = row + x;
          sum += Math.abs(gray[p + 1] - gray[p - 1]) + Math.abs(gray[p + w] - gray[p - w]);
          n++;
        }
      }
      return n ? sum / n / 2 : 0;
    }
    for (let gy = 0; gy < G; gy++) {
      const y = Math.round(cy + (((gy + 0.5) / G) * 2 - 1) * span);
      if (y < 1 || y >= h - 1) continue;
      for (let gx = 0; gx < G; gx++) {
        const x = Math.round(cx + (((gx + 0.5) / G) * 2 - 1) * span);
        if (x < 1 || x >= w - 1) continue;
        const p = (y * w + x) << 2;
        const r0 = 77 * rgba![p - 4] + 150 * rgba![p - 3] + 29 * rgba![p - 2];
        const r1 = 77 * rgba![p + 4] + 150 * rgba![p + 5] + 29 * rgba![p + 6];
        const u0 = 77 * rgba![p - 4 * w] + 150 * rgba![p - 4 * w + 1] + 29 * rgba![p - 4 * w + 2];
        const u1 = 77 * rgba![p + 4 * w] + 150 * rgba![p + 4 * w + 1] + 29 * rgba![p + 4 * w + 2];
        sum += Math.abs(r1 - r0) + Math.abs(u1 - u0);
        n++;
      }
    }
    return n ? sum / n / 512 : 0;
  }

  /** 0 = as crisp as on the first frame, 1 = heavily blurred (motion blur, defocus) at `(cx, cy)`. */
  private blurAtPos(f: TrackerFrame, cx: number, cy: number): number {
    if (this.sharpRef < 0.4) return 0;
    const now = this.sharpnessAt(f, cx, cy);
    const b = 1 - now / this.sharpRef;
    return b < 0 ? 0 : b > 1 ? 1 : b;
  }

  /** 0 = as crisp as on the first frame, 1 = heavily blurred (motion blur, defocus). */
  private blurAt(f: TrackerFrame): number {
    return this.blurAtPos(f, this.rawPx, this.rawPy);
  }

  /** Score the gallery at a candidate position without touching any tracker state (confirms a re-detection). */
  async verifyAt(f: TrackerFrame, x: number, y: number, size: number): Promise<{ score: number; x: number; y: number; w: number; h: number }> {
    if (!this.gallery.length || !this.requireRgba(f)) return { score: 0, x, y, w: size, h: size };
    const sum = this.rawTw + this.rawTh;
    const sz = Math.max(12, Math.sqrt((this.rawTw + CONTEXT * sum) * (this.rawTh + CONTEXT * sum)));
    const scaleZ = EXEMPLAR / sz;
    const sx = sz * (INSTANCE / EXEMPLAR);
    const xf = await this.embed(this.crop(f, x, y, sx, INSTANCE, null, this.xCropBuf), INSTANCE);
    const res = await this.evalViewsOnFeature(xf, x, y, scaleZ, 0, true);
    const hSim = this.histSimAt(f, res.hit.x, res.hit.y, res.hit.w, res.hit.h, res.viewIdx);
    return { score: res.hit.score * (0.6 + 0.4 * hSim), x: res.hit.x, y: res.hit.y, w: res.hit.w, h: res.hit.h };
  }

  /** Move onto a re-detected target, keeping the gallery and the calibrated bias. */
  relocate(f: TrackerFrame, x: number, y: number, w: number, h: number) {
    this.rawPx = this.px = this.lastGoodX = x;
    this.rawPy = this.py = this.lastGoodY = y;
    this.rawTw = this.tw = Math.max(6, w);
    this.rawTh = this.th = Math.max(6, h);
    this.vx = 0;
    this.vy = 0;
    this.relVx = 0;
    this.relVy = 0;
    this.relAx = 0;
    this.relAy = 0;
    this.ax = 0;
    this.ay = 0;
    this.searching = 0;
    this.reacqCand = null;
    this.lastRelockFrame = this.frameNo;
    this.lastOnnxFrame = -99;
    this.fx.reset(x);
    this.fy.reset(y);
    this.fw.reset(this.rawTw);
    this.fh.reset(this.rawTh);
    this.kalman.reset(x, y);
    this.anchor.dropRecent();
    this.anchorMiss = 0;
    if (f.gray.length >= f.w * f.h || f.rgba) {
      this.samplePatch(f, x, y, this.rawTw, this.rawTh, this.patchPrev);
      this.hasPatchPrev = true;
      this.trackLumaSource(f);
      this.pixels.prime(f, x, y, this.rawTw, this.rawTh);
      this.anchor.keepPrev(f);
    }
  }

  /** Sync internal state when an external tracker (EdgeTracker) owns the current frame. */
  syncExternal(f: TrackerFrame, x: number, y: number, w: number, h: number, vx: number, vy: number, cam?: ShakeEstimate) {
    this.frameNo++;
    this.rawPx = this.px = this.lastGoodX = x;
    this.rawPy = this.py = this.lastGoodY = y;
    this.rawTw = this.tw = Math.max(6, w);
    this.rawTh = this.th = Math.max(6, h);
    this.vx = vx;
    this.vy = vy;
    this.relVx = cam ? vx - cam.dx : vx;
    this.relVy = cam ? vy - cam.dy : vy;
    this.relAx = 0;
    this.relAy = 0;
    this.ax = 0;
    this.ay = 0;
    this.searching = 0;
    this.reacqCand = null;
    this.anchorMiss = 0;
    this.fx.reset(x);
    this.fy.reset(y);
    this.fw.reset(this.rawTw);
    this.fh.reset(this.rawTh);
    this.kalman.reset(x, y);
    this.kalman.observeVelocity(vx, vy, 1);
    if (f.gray.length >= f.w * f.h || f.rgba) {
      if (f.rgba && this.frameNo % 8 === 1) this.mean(f);
      this.samplePatch(f, x, y, this.rawTw, this.rawTh, this.patchPrev);
      this.hasPatchPrev = true;
      this.trackLumaSource(f);
      this.pixels.syncFast(f, x, y, this.rawTw, this.rawTh, cam?.dx ?? 0, cam?.dy ?? 0, (cam?.conf ?? 0) > 0.2);
      this.anchor.keepPrev(f);
    }
  }

  private async embed(data: Float32Array, size: number): Promise<OrtTensor> {
    let t: unknown;
    if (size === INSTANCE && data === this.xCropBuf) {
      t = this.xTensor ?? (this.xTensor = new this.ort.Tensor('float32', this.xCropBuf, [1, 3, INSTANCE, INSTANCE]));
    } else if (size === EXEMPLAR && data === this.zCropBuf) {
      t = this.zTensor ?? (this.zTensor = new this.ort.Tensor('float32', this.zCropBuf, [1, 3, EXEMPLAR, EXEMPLAR]));
    } else if (size === DYN_383 && data === this.x383CropBuf) {
      t = this.x383Tensor ?? (this.x383Tensor = new this.ort.Tensor('float32', this.x383CropBuf, [1, 3, DYN_383, DYN_383]));
    } else {
      t = new this.ort.Tensor('float32', data, [1, 3, size, size]);
    }
    const out = await this.backbone.run({ [this.backbone.inputNames[0]]: t });
    return out[this.backbone.outputNames[0]];
  }

  /** Sample compact 25×25 grayscale patch over the inner ~68% of the object box for zero-drift sub-pixel locking. */
  private samplePatch(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number, out: Float32Array) {
    const { w, h } = f;
    const hasGray = f.gray.length >= w * h;
    const rgba = hasGray ? null : (f.rgba ?? f.ensureRgba?.() ?? null);
    if (!hasGray && !rgba) return;
    const spanX = Math.max(10, bw * 0.68);
    const spanY = Math.max(10, bh * 0.68);
    const stepX = spanX / (PATCH_N - 1);
    const stepY = spanY / (PATCH_N - 1);
    const x0 = cx - spanX * 0.5;
    const y0 = cy - spanY * 0.5;
    const maxX = w - 1.001;
    const maxY = h - 1.001;
    const xiArr = this.patchXi;
    const fxArr = this.patchFx;
    for (let px = 0; px < PATCH_N; px++) {
      let sx = x0 + px * stepX;
      if (sx < 0) sx = 0;
      else if (sx > maxX) sx = maxX;
      const xi = sx | 0;
      xiArr[px] = xi;
      fxArr[px] = sx - xi;
    }
    if (hasGray) {
      const gray = f.gray;
      let idx = 0;
      for (let py = 0; py < PATCH_N; py++) {
        let sy = y0 + py * stepY;
        if (sy < 0) sy = 0;
        else if (sy > maxY) sy = maxY;
        const yi = sy | 0;
        const fy = sy - yi;
        const omfy = 1 - fy;
        const row0 = yi * w;
        const row1 = row0 + w;
        for (let px = 0; px < PATCH_N; px++) {
          const xi = xiArr[px];
          const fx = fxArr[px];
          const omfx = 1 - fx;
          out[idx++] = ((gray[row0 + xi] * omfx + gray[row0 + xi + 1] * fx) * omfy + (gray[row1 + xi] * omfx + gray[row1 + xi + 1] * fx) * fy) * 0.00390625;
        }
      }
      return;
    }
    const rowStride = w << 2;
    let idx = 0;
    for (let py = 0; py < PATCH_N; py++) {
      let sy = y0 + py * stepY;
      if (sy < 0) sy = 0;
      else if (sy > maxY) sy = maxY;
      const yi = sy | 0;
      const fy = sy - yi;
      const omfy = 1 - fy;
      const row0 = yi * w;
      for (let px = 0; px < PATCH_N; px++) {
        const fx = fxArr[px];
        const omfx = 1 - fx;
        const p00 = (row0 + xiArr[px]) << 2;
        const p01 = p00 + 4;
        const p10 = p00 + rowStride;
        const p11 = p10 + 4;
        const g00 = 77 * rgba![p00] + 150 * rgba![p00 + 1] + 29 * rgba![p00 + 2];
        const g01 = 77 * rgba![p01] + 150 * rgba![p01 + 1] + 29 * rgba![p01 + 2];
        const g10 = 77 * rgba![p10] + 150 * rgba![p10 + 1] + 29 * rgba![p10 + 2];
        const g11 = 77 * rgba![p11] + 150 * rgba![p11 + 1] + 29 * rgba![p11 + 2];
        out[idx++] = ((g00 * omfx + g01 * fx) * omfy + (g10 * omfx + g11 * fx) * fy) * 0.00390625;
      }
    }
  }

  private patchStats(a: Float32Array, b: Float32Array): { mad: number; zncc: number } {
    let sumA = 0, sumB = 0, mad = 0;
    for (let i = 0; i < PATCH_LEN; i++) {
      const va = a[i], vb = b[i];
      sumA += va;
      sumB += vb;
      mad += va >= vb ? va - vb : vb - va;
    }
    const mA = sumA / PATCH_LEN;
    const mB = sumB / PATCH_LEN;
    let num = 0, dA = 0, dB = 0;
    for (let i = 0; i < PATCH_LEN; i++) {
      const da = a[i] - mA;
      const db = b[i] - mB;
      num += da * db;
      dA += da * da;
      dB += db * db;
    }
    const den = Math.sqrt(dA * dB);
    return { mad: mad / PATCH_LEN, zncc: den > 1e-6 ? num / den : 0 };
  }

  /** Center-weighted universal RGB + Luma histogram over [cx ± bw*0.42, cy ± bh*0.42]. */
  private extractHist(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number, out: Float32Array, mask: MaskImage | null = null, coarse?: Float32Array) {
    out.fill(0);
    if (coarse) coarse.fill(0);
    const rgba = this.requireRgba(f);
    if (!rgba) return;
    const { w, h } = f;
    const hw = Math.max(4, bw * 0.42);
    const hh = Math.max(4, bh * 0.42);
    let wSum = 0;
    const G = 10;
    for (let gy = 0; gy < G; gy++) {
      const ny = (gy + 0.5) / G * 2 - 1;
      const py = Math.max(0, Math.min(h - 1, Math.round(cy + ny * hh)));
      for (let gx = 0; gx < G; gx++) {
        const nx = (gx + 0.5) / G * 2 - 1;
        const px = Math.max(0, Math.min(w - 1, Math.round(cx + nx * hw)));
        if (mask) {
          const mv = mask.data[Math.min(mask.h - 1, Math.floor((py / h) * mask.h)) * mask.w + Math.min(mask.w - 1, Math.floor((px / w) * mask.w))];
          if (this.maskMode === 'subject' ? mv <= 96 : mv >= 128) continue;
        }
        const wt = Math.max(0.15, 1.0 - 0.75 * (nx * nx + ny * ny));
        const p = (py * w + px) << 2;
        const r = rgba[p];
        const g = rgba[p + 1];
        const b = rgba[p + 2];
        const rb = r >> 6; // 0..3
        const gb = g >> 6;
        const bb = b >> 6;
        const rgbBin = (rb << 4) | (gb << 2) | bb;
        const lum = ((77 * r + 150 * g + 29 * b) >> 12); // 0..15
        out[rgbBin] += wt * 0.72;
        out[64 + lum] += wt * 0.28;
        if (coarse) {
          coarse[(r >> 7) << 2 | (g >> 7) << 1 | (b >> 7)] += wt * 0.72;
          coarse[8 + (lum >> 2)] += wt * 0.28;
        }
        wSum += wt;
      }
    }
    if (wSum > 0) {
      const inv = 1 / wSum;
      for (let i = 0; i < HIST_BINS; i++) out[i] *= inv;
      if (coarse) for (let i = 0; i < HIST_COARSE; i++) coarse[i] *= inv;
    }
  }

  private lumaPrevGray: Float32Array | null = null;
  private lumaCurrGray: Float32Array | null = null;

  private trackLumaSource(f: TrackerFrame) {
    const hasGray = f.gray.length >= f.w * f.h;
    if (hasGray) {
      if (this.lumaRgbaW !== f.w || this.lumaRgbaH !== f.h) {
        this.lumaPrevGray = f.gray;
        this.lumaCurrGray = f.gray;
        this.lumaPrevRgba = null;
        this.lumaCurrRgba = null;
        this.lumaRgbaW = f.w;
        this.lumaRgbaH = f.h;
      } else {
        this.lumaPrevGray = this.lumaCurrGray ?? f.gray;
        this.lumaCurrGray = f.gray;
        this.lumaPrevRgba = null;
        this.lumaCurrRgba = null;
      }
      return;
    }
    if (!f.rgba) return;
    if (this.lumaRgbaW !== f.w || this.lumaRgbaH !== f.h) {
      this.lumaPrevRgba = f.rgba;
      this.lumaCurrRgba = f.rgba;
      this.lumaPrevGray = null;
      this.lumaCurrGray = null;
      this.lumaRgbaW = f.w;
      this.lumaRgbaH = f.h;
    } else {
      this.lumaPrevRgba = this.lumaCurrRgba ?? f.rgba;
      this.lumaCurrRgba = f.rgba;
      this.lumaPrevGray = null;
      this.lumaCurrGray = null;
    }
  }

  private fillLumaGrid(rgba: Uint8ClampedArray, fw: number, fh: number, out: Float32Array, lw: number, lh: number) {
    for (let y = 0; y < lh; y++) {
      const sy = Math.min(fh - 1, Math.floor(((y + 0.5) * fh) / lh));
      const row = sy * fw;
      for (let x = 0; x < lw; x++) {
        const sx = Math.min(fw - 1, Math.floor(((x + 0.5) * fw) / lw));
        const p = (row + sx) << 2;
        out[y * lw + x] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) * 0.00390625;
      }
    }
  }

  private fillLumaGridGray(gray: Float32Array, fw: number, fh: number, out: Float32Array, lw: number, lh: number) {
    for (let y = 0; y < lh; y++) {
      const sy = Math.min(fh - 1, Math.floor(((y + 0.5) * fh) / lh));
      const row = sy * fw;
      for (let x = 0; x < lw; x++) {
        const sx = Math.min(fw - 1, Math.floor(((x + 0.5) * fw) / lw));
        out[y * lw + x] = gray[row + sx] * 0.00390625;
      }
    }
  }

  /** Lazy global downsample of luma for coarse motion difference & global appearance scan (computed only when needed). */
  private updateLumaGrid(f: TrackerFrame) {
    if (this.lumaGridFrame === this.frameNo) return;
    const step = Math.max(4, Math.round(Math.max(f.w, f.h) / 96));
    const lw = Math.max(12, Math.floor(f.w / step));
    const lh = Math.max(12, Math.floor(f.h / step));
    const len = lw * lh;
    if (this.lumaGridCurr.length !== len) {
      this.lumaGridCurr = new Float32Array(len);
      this.lumaGridPrev = new Float32Array(len);
    }
    this.lumaW = lw;
    this.lumaH = lh;
    const hasGray = f.gray.length >= f.w * f.h;
    if (this.lumaGridFrame === this.frameNo - 1) {
      this.lumaGridPrev.set(this.lumaGridCurr);
    } else if (hasGray) {
      const prevG = this.lumaPrevGray ?? f.gray;
      this.fillLumaGridGray(prevG, f.w, f.h, this.lumaGridPrev, lw, lh);
    } else {
      const prevSrc = this.lumaPrevRgba ?? this.requireRgba(f)!;
      this.fillLumaGrid(prevSrc, f.w, f.h, this.lumaGridPrev, lw, lh);
    }
    if (hasGray) {
      this.fillLumaGridGray(f.gray, f.w, f.h, this.lumaGridCurr, lw, lh);
    } else {
      this.fillLumaGrid(this.requireRgba(f)!, f.w, f.h, this.lumaGridCurr, lw, lh);
    }
    this.lumaGridFrame = this.frameNo;
  }

  async init(f: TrackerFrame, quad: ArrayLike<number>): Promise<string | null> {
    if (!this.requireRgba(f)) return 'no-colour';
    const xs = [quad[0], quad[2], quad[4], quad[6]], ys = [quad[1], quad[3], quad[5], quad[7]];
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    this.tw = this.rawTw = this.w0 = Math.max(6, x1 - x0);
    this.th = this.rawTh = this.h0 = Math.max(6, y1 - y0);
    this.px = this.rawPx = this.lastGoodX = (x0 + x1) / 2;
    this.py = this.rawPy = this.lastGoodY = (y0 + y1) / 2;
    this.fx.reset(this.px);
    this.fy.reset(this.py);
    this.fw.reset(this.tw);
    this.fh.reset(this.th);
    this.vx = 0;
    this.vy = 0;
    this.relVx = 0;
    this.relVy = 0;
    this.relAx = 0;
    this.relAy = 0;
    this.lostVx = 0;
    this.lostVy = 0;
    this.searching = 0;
    this.frameNo = 0;
    this.lastOnnxFrame = 0;
    this.tileCursor = 0;
    this.activeViewIdx = 0;
    this.reacqCand = null;
    this.ax = 0;
    this.ay = 0;
    this.blur = 0;
    this.lastEscalate = -99;
    this.lastRelock = null;
    this.lastRelockFrame = -99;
    this.relockFails = 0;
    this.ledger = new MistakeLedger();
    this.mean(f);
    this.sharpRef = this.sharpnessAt(f, this.rawPx, this.rawPy);

    const sum = this.rawTw + this.rawTh;
    const sz = Math.max(12, Math.sqrt((this.rawTw + CONTEXT * sum) * (this.rawTh + CONTEXT * sum)));
    const mask = this.maskMode !== 'none' ? f.mask : null;

    const zfOut = await this.embed(this.crop(f, this.rawPx, this.rawPy, sz, EXEMPLAR, mask, this.zCropBuf), EXEMPLAR);
    const zfData = new Float32Array(zfOut.data);
    const zfTensor = new this.ort.Tensor('float32', zfData, Array.from(zfOut.dims));

    this.extractHist(f, this.rawPx, this.rawPy, this.rawTw, this.rawTh, this.hist0, mask, this.histC0);
    this.gallery = [
      {
        data: zfData,
        tensor: zfTensor,
        hist: new Float32Array(this.hist0),
        aspect: this.rawTw / this.rawTh,
        lastUsed: 0,
      },
    ];

    // Frame-0 self-calibration: measure model's stationary regression bias so stationary targets never creep
    this.biasX = 0;
    this.biasY = 0;
    this.baseScore = 0.9;
    const sx = sz * (INSTANCE / EXEMPLAR);
    const scaleZ = EXEMPLAR / sz;
    const xf0 = await this.embed(this.crop(f, this.rawPx, this.rawPy, sx, INSTANCE, null, this.xCropBuf), INSTANCE);
    const cal = await this.runHeadOnView(0, xf0, this.rawPx, this.rawPy, scaleZ, 0.16);
    if (cal.score >= 0.45) {
      const dx0 = cal.x - this.rawPx;
      const dy0 = cal.y - this.rawPy;
      this.biasX = Math.max(-4.5, Math.min(4.5, dx0));
      this.biasY = Math.max(-4.5, Math.min(4.5, dy0));
      this.baseScore = cal.score;
    }

    this.samplePatch(f, this.rawPx, this.rawPy, this.rawTw, this.rawTh, this.patchPrev);
    this.hasPatchPrev = true;
    this.patchAnchor.set(this.patchPrev);
    this.trackLumaSource(f);
    this.updateLumaGrid(f);
    this.lumaGridPrev.set(this.lumaGridCurr);
    this.pixels.prime(f, this.rawPx, this.rawPy, this.rawTw, this.rawTh);
    this.kalman.reset(this.rawPx, this.rawPy);
    this.anchor.init(f, this.rawPx, this.rawPy, this.rawTw, this.rawTh);
    this.anchorMiss = 0;
    this.score = 1;
    return null;
  }

  private decodeHead(cls: Float32Array, box: Float32Array, cx: number, cy: number, scaleZ: number, windowInfluence: number): DecodedHit {
    const tw = this.rawTw * scaleZ;
    const th = this.rawTh * scaleZ;
    const ref = sizeCal(tw, th);
    const ratio = tw / Math.max(1e-3, th);
    let bestIdx = 0;
    let bestP = -1;
    let bestScore = 0;

    for (let i = 0; i < N_CELLS; i++) {
      const d = cls[i] - cls[N_CELLS + i];
      const score = d > 40 ? 0 : d < -40 ? 1 : 1 / (1 + Math.exp(d));
      const gx = GRID_X[i];
      const gy = GRID_Y[i];
      const x1 = gx - box[i], y1 = gy - box[N_CELLS + i];
      const x2 = gx + box[2 * N_CELLS + i], y2 = gy + box[3 * N_CELLS + i];
      const pw = Math.max(1e-3, x2 - x1), ph = Math.max(1e-3, y2 - y1);
      let sc = sizeCal(pw, ph) / ref;
      sc = Math.max(sc, 1 / sc);
      let rc = ratio / (pw / ph);
      rc = Math.max(rc, 1 / rc);
      const penalty = Math.exp(-(rc * sc - 1) * PENALTY_K);
      const p = windowInfluence > 0
        ? penalty * score * (1 - windowInfluence) + hann[i] * windowInfluence
        : penalty * score;
      this.cellScore[i] = score;
      this.cellPen[i] = penalty;
      this.cellCx[i] = (x1 + x2) * 0.5;
      this.cellCy[i] = (y1 + y2) * 0.5;
      this.cellW[i] = pw;
      this.cellH[i] = ph;
      if (p > bestP) {
        bestP = p;
        bestScore = score;
        bestIdx = i;
      }
    }

    const r0 = Math.floor(bestIdx / SCORE);
    const c0 = bestIdx - r0 * SCORE;

    // Second distant peak ratio (PSR) to reject ambiguous clutter during wide/global search
    let secondPeak = 0;
    for (let r = 0; r < SCORE; r++) {
      for (let c = 0; c < SCORE; c++) {
        if (Math.abs(r - r0) <= 2 && Math.abs(c - c0) <= 2) continue;
        const s = this.cellScore[r * SCORE + c];
        if (s > secondPeak) secondPeak = s;
      }
    }

    // Smooth continuous soft-peak blend (zero hard threshold cliffs -> zero jitter jumps)
    const sMin = bestScore * 0.72;
    let wSum = 0;
    let bx = 0, by = 0, bw = 0, bh = 0, penSum = 0;
    for (let dr = -1; dr <= 1; dr++) {
      const nr = r0 + dr;
      if (nr < 0 || nr >= SCORE) continue;
      for (let dc = -1; dc <= 1; dc++) {
        const nc = c0 + dc;
        if (nc < 0 || nc >= SCORE) continue;
        const ni = nr * SCORE + nc;
        const d = this.cellScore[ni] - sMin;
        if (d <= 0) continue;
        const d2 = d * d;
        const w = d2 * d2 + (ni === bestIdx ? 1e-6 : 0);
        wSum += w;
        bx += this.cellCx[ni] * w;
        by += this.cellCy[ni] * w;
        bw += this.cellW[ni] * w;
        bh += this.cellH[ni] * w;
        penSum += this.cellPen[ni] * w;
      }
    }
    if (wSum <= 1e-9) {
      wSum = 1;
      bx = this.cellCx[bestIdx];
      by = this.cellCy[bestIdx];
      bw = this.cellW[bestIdx];
      bh = this.cellH[bestIdx];
      penSum = this.cellPen[bestIdx];
    }

    const mx = bx / wSum;
    const my = by / wSum;
    const mw = bw / wSum;
    const mh = bh / wSum;
    const mPen = penSum / wSum;

    this.lastDecode.cx = cx;
    this.lastDecode.cy = cy;
    this.lastDecode.scaleZ = scaleZ;
    this.lastDecode.idx = bestIdx;
    const nx = cx + (mx - INSTANCE * 0.5) / scaleZ;
    const ny = cy + (my - INSTANCE * 0.5) / scaleZ;
    const lr = mPen * bestScore * (Math.max(this.rawTw, this.rawTh) < 32 ? 0.22 : LR);
    const rwRaw = (mw / scaleZ) * lr + (1 - lr) * this.rawTw;
    const rhRaw = (mh / scaleZ) * lr + (1 - lr) * this.rawTh;
    const nw = bestScore < 0.85 ? Math.max(this.rawTw * 0.9, Math.min(this.rawTw * 1.11, rwRaw)) : rwRaw;
    const nh = bestScore < 0.85 ? Math.max(this.rawTh * 0.9, Math.min(this.rawTh * 1.11, rhRaw)) : rhRaw;
    return { score: bestScore, psr: bestScore - secondPeak, x: nx, y: ny, w: nw, h: nh, pen: mPen };
  }

  private async runHeadOnView(viewIdx: number, xf: OrtTensor, winCx: number, winCy: number, scaleZ: number, windowInfluence: number): Promise<DecodedHit> {
    const view = this.gallery[viewIdx];
    const out = await this.head.run({ [this.head.inputNames[0]]: view.tensor, [this.head.inputNames[1]]: xf });
    return this.decodeHead(out[this.head.outputNames[0]].data, out[this.head.outputNames[1]].data, winCx, winCy, scaleZ, windowInfluence);
  }

  /** Slice a [1, 48, 16, 16] search feature tensor out of a larger dynamic [1, 48, H, W] feature map cleanly with zero reallocations. */
  private sliceFeature16(feat: OrtTensor, rOff: number, cOff: number): unknown {
    const H = feat.dims[2];
    const W = feat.dims[3];
    const C = feat.dims[1];
    const src = feat.data;
    const dst = this.sliceBuf;
    for (let ch = 0; ch < C; ch++) {
      const srcBase = ch * H * W;
      const dstBase = ch * 256;
      for (let r = 0; r < 16; r++) {
        const sRow = srcBase + (r + rOff) * W + cOff;
        dst.set(src.subarray(sRow, sRow + 16), dstBase + r * 16);
      }
    }
    return this.sliceTensor ?? (this.sliceTensor = new this.ort.Tensor('float32', this.sliceBuf, [1, 48, 16, 16]));
  }

  /** Evaluate an `xf` feature tensor against anchor zf0 + fallback diverse gallery views when score drops under rotation/aspect shift. */
  private async evalViewsOnFeature(
    xf: OrtTensor,
    winCx: number,
    winCy: number,
    scaleZ: number,
    windowInfluence: number,
    checkAllOnSoft = true,
  ): Promise<{ hit: DecodedHit; viewIdx: number }> {
    let bestHit = await this.runHeadOnView(0, xf, winCx, winCy, scaleZ, windowInfluence);
    let bestViewIdx = 0;

    // If anchor alone is confident, or frame is blurred (where crisp gallery views fail equally), skip extra head calls
    const softCut = this.searching > 0 ? 0.62 : 0.46;
    if (bestHit.score >= softCut || this.gallery.length <= 1 || !checkAllOnSoft || (this.blur >= 0.38 && this.searching === 0)) {
      return { hit: bestHit, viewIdx: 0 };
    }

    // Check up to 3 alternative viewpoint exemplars on the ALREADY computed xf
    const tried = new Set<number>([0]);
    const candidates: number[] = [];
    if (this.activeViewIdx > 0 && this.activeViewIdx < this.gallery.length) {
      candidates.push(this.activeViewIdx);
      tried.add(this.activeViewIdx);
    }
    for (let i = this.gallery.length - 1; i >= 1 && candidates.length < 3; i--) {
      if (!tried.has(i)) {
        candidates.push(i);
        tried.add(i);
      }
    }

    for (const vIdx of candidates) {
      const h = await this.runHeadOnView(vIdx, xf, winCx, winCy, scaleZ, windowInfluence);
      // Slight preference (+0.03) for original anchor zf0 to prevent drift when anchor is competitive
      if (h.score > bestHit.score + 0.03) {
        bestHit = h;
        bestViewIdx = vIdx;
        if (bestHit.score >= 0.68) break;
      }
    }

    return { hit: bestHit, viewIdx: bestViewIdx };
  }

  /** Appearance agreement of a candidate with the remembered target (fine colour + luma histogram). */
  private histSimAt(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number, viewIdx = 0): number {
    this.extractHist(f, cx, cy, Math.max(6, bw), Math.max(6, bh), this.histTmp);
    const h0 = bhattacharyya(this.histTmp, this.hist0);
    if (viewIdx > 0 && viewIdx < this.gallery.length) {
      return Math.max(h0, bhattacharyya(this.histTmp, this.gallery[viewIdx].hist));
    }
    return h0;
  }

  /** Coarse colour agreement — survives a smear (motion blur smears the target's colours across fine bins). */
  private histSimCoarseAt(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number): number {
    this.extractHist(f, cx, cy, Math.max(6, bw), Math.max(6, bh), this.histTmp, null, this.histCTmp);
    return bhattacharyya(this.histCTmp, this.histC0);
  }

  /** Structure agreement with the target as it looked on the first frame (0–1). Background never matches it. */
  private anchorSimAt(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number): number {
    if (f.gray.length < f.w * f.h && !this.requireRgba(f)) return 0;
    this.samplePatch(f, cx, cy, Math.max(8, bw), Math.max(8, bh), this.patchTemp);
    return this.patchStats(this.patchAnchor, this.patchTemp).zncc;
  }

  /** Directional motion-blur-aware structure agreement against the frame-0 anchor patch (0–1). */
  blurAnchorSimAt(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number, bx: number, by: number): number {
    if (f.gray.length < f.w * f.h && !this.requireRgba(f)) return 0;
    const mw = Math.max(8, bw);
    const mh = Math.max(8, bh);
    this.samplePatch(f, cx, cy, mw, mh, this.patchTemp);
    let best = this.patchStats(this.patchAnchor, this.patchTemp).zncc;
    const span = Math.max(10, Math.max(mw, mh) * 0.68);
    // Test both 0.5× shutter blur (typical video camera) and 1.0× full-frame displacement blur
    for (const k of [0.5, 1.0]) {
      const bTpl = blurTemplateAlongMotion(this.patchAnchor, PATCH_N, bx * k, by * k, span, this.patchBlurTmp);
      if (bTpl) {
        const z = this.patchStats(bTpl, this.patchTemp).zncc;
        if (z > best) best = z;
      }
    }
    return best;
  }

  private isPlausibleLock(f: TrackerFrame, hit: DecodedHit, viewIdx: number): boolean {
    if (hit.score < 0.28) return false;
    const hSim = this.histSimAt(f, hit.x, hit.y, hit.w, hit.h, viewIdx);
    const jump = Math.hypot(hit.x - this.rawPx, hit.y - this.rawPy);
    const bigJump = jump > Math.max(this.rawTw, this.rawTh) * 1.45;

    // Sharp/normal target: fine appearance + PSR gates + structure check for tiny/ambiguous targets
    const candBlur = this.blurAtPos(f, hit.x, hit.y);
    const effBlur = Math.min(this.blur, candBlur);
    if (hSim >= 0.26 || (hSim >= 0.14 && hit.score >= 0.96)) {
      if (hit.psr < 0.045 && hSim < 0.42 && hit.score < 0.90) return false;
      if ((bigJump || hSim < 0.45) && hit.psr < 0.032) return false;
      const small = Math.max(this.rawTw, this.rawTh) < 36;
      const crispRotated = hit.score >= 0.95 && hit.psr >= 0.50 && hSim >= 0.76 && candBlur < 0.25;
      if (!crispRotated && (bigJump || ((small || hit.score < 0.90) && hSim < 0.56))) {
        if (small && bigJump && candBlur > 0.58 && hSim < 0.45) return false;
        if (effBlur > 0.22 && this.histSimCoarseAt(f, hit.x, hit.y, hit.w, hit.h) < (bigJump ? 0.64 : 0.62)) return false;
        const bdx = hit.x - this.rawPx || this.vx;
        const bdy = hit.y - this.rawPy || this.vy;
        const bMag = Math.hypot(bdx, bdy);
        const maxSmear = Math.max(6, Math.max(hit.w, hit.h) * (small ? 0.55 : 1.0));
        const sScale = bMag > maxSmear ? maxSmear / bMag : 1;
        const anc = effBlur > 0.22
          ? this.blurAnchorSimAt(f, hit.x, hit.y, hit.w, hit.h, bdx * sScale, bdy * sScale)
          : this.anchorSimAt(f, hit.x, hit.y, hit.w, hit.h);
        const structSim = effBlur <= 0.22 && this.hasPatchPrev ? Math.max(anc, this.patchStats(this.patchPrev, this.patchTemp).zncc) : anc;
        const minAnc = bigJump ? (effBlur > 0.22 && small ? 0.42 : 0.25) : small ? (effBlur > 0.22 ? 0.30 : 0.18) : 0.12;
        if (structSim < minAnc) return false;
      }
      return true;
    }

    // Blurred target: fine colour bins smeared, so validate with coarse colour + directional motion-blurred anchor
    if (effBlur > 0.22 && candBlur < 0.72 && hit.score >= 0.45 && hit.psr >= 0.12) {
      const cSim = this.histSimCoarseAt(f, hit.x, hit.y, hit.w, hit.h);
      if (cSim >= 0.58) {
        const bdx = hit.x - this.rawPx || this.vx;
        const bdy = hit.y - this.rawPy || this.vy;
        const bMag = Math.hypot(bdx, bdy);
        const maxSmear = Math.max(10, Math.max(hit.w, hit.h) * 0.90);
        const sScale = bMag > maxSmear ? maxSmear / bMag : 1;
        const bAnc = this.blurAnchorSimAt(f, hit.x, hit.y, hit.w, hit.h, bdx * sScale, bdy * sScale);
        if (bAnc >= (bigJump ? 0.26 : 0.20)) return true;
        if (hit.score >= 0.90 && hit.psr >= 0.45 && cSim >= 0.68 && bAnc >= 0.08) return true;
      }
    }
    return false;
  }

  /** Evaluate dynamic 383×383 (2.25× area) crop using centre-first then velocity-ordered 16×16 feature slices. */
  private async evaluateDynamicGrid(
    f: TrackerFrame,
    cropCx: number,
    cropCy: number,
    sz: number,
    scaleZ: number,
    biasX: number,
    biasY: number,
  ): Promise<{ hit: DecodedHit; viewIdx: number; quality: number }> {
    const halfGridOff = (DYN_383_GRID - SCORE) >> 1; // 4
    const sxDyn = sz * (DYN_383 / EXEMPLAR);
    const featDyn = await this.embed(this.crop(f, cropCx, cropCy, sxDyn, DYN_383, null, this.x383CropBuf), DYN_383);

    const corners = SLICE_CORNERS_383.slice().sort((a, b) => {
      const ax = (a[1] - halfGridOff) * biasX + (a[0] - halfGridOff) * biasY;
      const bx = (b[1] - halfGridOff) * biasX + (b[0] - halfGridOff) * biasY;
      return bx - ax;
    });
    // Probe the centre slice [4, 4] first so well-predicted fast/shaky moves finish in ONE head pass
    const tiles: readonly [number, number][] = [[halfGridOff, halfGridOff], ...corners];

    let bestHit: DecodedHit = { score: 0, psr: 0, x: cropCx, y: cropCy, w: this.rawTw, h: this.rawTh, pen: 1 };
    let bestViewIdx = 0;
    let bestQuality = -1;

    for (let s = 0; s < tiles.length; s++) {
      const [rOff, cOff] = tiles[s];
      const winCx = cropCx + ((cOff - halfGridOff) * STRIDE) / scaleZ;
      const winCy = cropCy + ((rOff - halfGridOff) * STRIDE) / scaleZ;
      const sliceT = this.sliceFeature16(featDyn, rOff, cOff) as OrtTensor;
      const res = await this.evalViewsOnFeature(sliceT, winCx, winCy, scaleZ, 0.0, s === 0 || this.searching > 0);
      const hSim = this.histSimAt(f, res.hit.x, res.hit.y, res.hit.w, res.hit.h, res.viewIdx);
      const quality = res.hit.score * (0.62 + 0.38 * hSim);
      if (quality > bestQuality) {
        bestQuality = quality;
        bestHit = res.hit;
        bestViewIdx = res.viewIdx;
        if (res.hit.score >= 0.56 && res.hit.psr >= 0.08 && hSim >= 0.36) break;
      }
    }
    return { hit: bestHit, viewIdx: bestViewIdx, quality: bestQuality };
  }

  /** Fast (< 0.4ms) global full-frame color+luma+motion appearance scan picking top re-entry candidate. */
  private findGlobalAppearanceProposal(f: TrackerFrame): { x: number; y: number; sim: number } | null {
    this.updateLumaGrid(f);
    const bw = Math.max(8, this.rawTw);
    const bh = Math.max(8, this.rawTh);
    const stepX = Math.max(8, Math.round(bw * 0.48));
    const stepY = Math.max(8, Math.round(bh * 0.48));
    const xStart = Math.max(bw * 0.3, Math.min(f.w * 0.5, bw * 0.45));
    const yStart = Math.max(bh * 0.3, Math.min(f.h * 0.5, bh * 0.45));
    const xEnd = Math.max(xStart + 1, f.w - bw * 0.45);
    const yEnd = Math.max(yStart + 1, f.h - bh * 0.45);

    let bestScore = -1;
    let bestX = f.w * 0.5;
    let bestY = f.h * 0.5;

    for (let cy = yStart; cy <= yEnd; cy += stepY) {
      for (let cx = xStart; cx <= xEnd; cx += stepX) {
        this.extractHist(f, cx, cy, bw, bh, this.histTmp);
        const sim = bhattacharyya(this.histTmp, this.hist0);
        // Gentle motion bonus from downsampled luma difference so freshly re-entering objects win over static background
        let motionBonus = 0;
        if (this.lumaW > 0) {
          const lx = Math.max(0, Math.min(this.lumaW - 1, Math.floor((cx / f.w) * this.lumaW)));
          const ly = Math.max(0, Math.min(this.lumaH - 1, Math.floor((cy / f.h) * this.lumaH)));
          const diff = Math.abs(this.lumaGridCurr[ly * this.lumaW + lx] - this.lumaGridPrev[ly * this.lumaW + lx]);
          motionBonus = Math.min(0.14, diff * 1.2);
        }
        const total = sim + motionBonus;
        if (total > bestScore) {
          bestScore = total;
          bestX = cx;
          bestY = cy;
        }
      }
    }

    return bestScore >= 0.42 ? { x: bestX, y: bestY, sim: bestScore } : null;
  }

  /** Zero-drift inner patch lock: holds static scenes at 0.00px & snaps moving unanchored frames cleanly. */
  private refineZeroDrift(f: TrackerFrame, cnnX: number, cnnY: number, rawShiftPx: number, alreadyAnchored = false): [number, number] {
    if (!this.hasPatchPrev || rawShiftPx > Math.max(12, Math.min(28, Math.max(this.rawTw, this.rawTh) * 0.35))) {
      return [cnnX, cnnY];
    }

    // 1. Stationary Gate: hold bit-exact ONLY when luma pixels truly did not move (mad on 0..1 floats)
    const cnnDisp = Math.hypot(cnnX - this.rawPx, cnnY - this.rawPy);
    const maxStillDisp = alreadyAnchored ? 1.2 : 2.2;
    const minStillMad = alreadyAnchored ? 0.007 : 0.010;
    const minStillZncc = alreadyAnchored ? 0.992 : 0.988;
    if (cnnDisp <= maxStillDisp) {
      this.samplePatch(f, this.rawPx, this.rawPy, this.rawTw, this.rawTh, this.patchTemp);
      const st0 = this.patchStats(this.patchPrev, this.patchTemp);
      if (st0.mad <= minStillMad && st0.zncc >= minStillZncc) {
        let better = false;
        for (const [ox, oy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          this.samplePatch(f, this.rawPx + ox, this.rawPy + oy, this.rawTw, this.rawTh, this.patchTemp);
          const s = this.patchStats(this.patchPrev, this.patchTemp);
          if (s.zncc > st0.zncc + 0.004) {
            better = true;
            break;
          }
        }
        if (!better) {
          return [this.rawPx, this.rawPy];
        }
      }
    }

    // Frame-0 anchor already found the exact sub-pixel lock — don't fight it with patchPrev
    if (alreadyAnchored) return [cnnX, cnnY];

    // 2. CNN-Bounded Local 3×3 ZNCC Sub-Pixel Lock (prefers immutable patchAnchor when scale matches, else patchPrev)
    const bx = Math.round(cnnX);
    const by = Math.round(cnnY);
    const grid = this.refineGrid;
    const scaleOk = Math.hypot(this.rawTw, this.rawTh) / Math.max(1, Math.hypot(this.w0, this.h0));
    const useRef = scaleOk >= 0.85 && scaleOk <= 1.18 ? this.patchAnchor : this.patchPrev;
    let bestZ = -1;
    let bestDx = 0;
    let bestDy = 0;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        this.samplePatch(f, bx + dx, by + dy, this.rawTw, this.rawTh, this.patchTemp);
        let z = this.patchStats(useRef, this.patchTemp).zncc;
        if (useRef !== this.patchPrev && z < 0.78) {
          const zp = this.patchStats(this.patchPrev, this.patchTemp).zncc;
          if (zp > z) z = zp;
        }
        grid[(dy + 1) * 3 + (dx + 1)] = z;
        if (z > bestZ) {
          bestZ = z;
          bestDx = dx;
          bestDy = dy;
        }
      }
    }
    if (bestZ < 0.88) return [cnnX, cnnY];

    let subX = bx + bestDx;
    let subY = by + bestDy;
    if (bestDx === 0 && bestDy === 0) {
      const denX = grid[3] - 2 * grid[4] + grid[5];
      if (denX < -1e-4) subX += Math.max(-0.5, Math.min(0.5, (0.5 * (grid[3] - grid[5])) / denX));
      const denY = grid[1] - 2 * grid[4] + grid[7];
      if (denY < -1e-4) subY += Math.max(-0.5, Math.min(0.5, (0.5 * (grid[1] - grid[7])) / denY));
    }

    const lim = Math.max(1.8, Math.min(3.0, Math.max(this.rawTw, this.rawTh) * 0.2));
    const ddx = Math.max(-lim, Math.min(lim, subX - cnnX));
    const ddy = Math.max(-lim, Math.min(lim, subY - cnnY));
    return [cnnX + ddx * 0.88, cnnY + ddy * 0.88];
  }

  /** Admit crisp diverse viewpoints into multi-view gallery with strict anti-background poisoning checks. */
  private async maybeAddGalleryView(f: TrackerFrame, hit: DecodedHit) {
    if (hit.score < 0.78 || hit.psr < 0.20) return;
    const areaRatio = (this.rawTw * this.rawTh) / (this.w0 * this.h0);
    const aspRatio = (this.rawTw / this.rawTh) / (this.w0 / this.h0);
    if (areaRatio < 0.45 || areaRatio > 2.2 || aspRatio < 0.65 || aspRatio > 1.55) return;

    this.extractHist(f, this.rawPx, this.rawPy, this.rawTw, this.rawTh, this.histTmp);
    const histSim = bhattacharyya(this.histTmp, this.hist0);
    // Allow gradual appearance/angle transitions only if strongly supported by slot-0 palette + neural continuity
    if (histSim < 0.36 || (histSim < 0.44 && hit.score < 0.85)) return;

    const sum = this.rawTw + this.rawTh;
    const sz = Math.max(12, Math.sqrt((this.rawTw + CONTEXT * sum) * (this.rawTh + CONTEXT * sum)));
    const mask = this.maskMode !== 'none' ? f.mask : null;
    const freshOut = await this.embed(this.crop(f, this.rawPx, this.rawPy, sz, EXEMPLAR, mask, this.zCropBuf), EXEMPLAR);
    if (!freshOut?.data) return;

    // Check novelty against ALL existing gallery views so we preserve diverse angles instead of duplicates
    let maxCos = -1;
    for (let i = 0; i < this.gallery.length; i++) {
      const c = cosineSim(freshOut.data, this.gallery[i].data);
      if (c > maxCos) maxCos = c;
    }
    if (maxCos >= 0.89) return;

    const dataCopy = new Float32Array(freshOut.data);
    const tensor = new this.ort.Tensor('float32', dataCopy, Array.from(freshOut.dims));
    const newView: GalleryView = {
      data: dataCopy,
      tensor,
      hist: new Float32Array(this.histTmp),
      aspect: this.rawTw / this.rawTh,
      lastUsed: this.frameNo,
    };

    if (this.gallery.length < MAX_VIEWS) {
      this.gallery.push(newView);
      this.activeViewIdx = this.gallery.length - 1;
    } else {
      // Never replace slot 0 (the original anchor zf0); replace least recently useful alternate view
      let victim = 1;
      for (let i = 2; i < this.gallery.length; i++) {
        if (this.gallery[i].lastUsed < this.gallery[victim].lastUsed) victim = i;
      }
      this.gallery[victim] = newView;
      this.activeViewIdx = victim;
    }
  }

  private acceptReacquire(f: TrackerFrame, hit: DecodedHit, viewIdx: number): boolean {
    // A place where a re-acquired lock failed again is the same mistake repeating: demand more proof there.
    const pen = this.ledger.penalty(hit.x, hit.y, this.frameNo);
    if (pen >= 0.75) return false;
    const need = pen * 0.2;
    const rw = Math.max(4, hit.w);
    const rh = Math.max(4, hit.h);
    const areaR = (rw * rh) / (this.w0 * this.h0);
    const aspR = (rw / rh) / (this.w0 / this.h0);
    if (areaR < 0.30 || areaR > 3.2 || aspR < 0.45 || aspR > 2.2) return false;

    const bestHistSim = this.histSimAt(f, hit.x, hit.y, rw, rh, viewIdx);
    const hs0 = viewIdx === 0 ? bestHistSim : this.histSimAt(f, hit.x, hit.y, rw, rh, 0);
    if (viewIdx > 0 && hs0 < 0.20 && this.histSimCoarseAt(f, hit.x, hit.y, rw, rh) < 0.58) return false;
    const effBlur = Math.min(this.blur, this.blurAtPos(f, hit.x, hit.y));
    const bdx = this.vx || hit.x - this.lastGoodX;
    const bdy = this.vy || hit.y - this.lastGoodY;
    const bMag = Math.hypot(bdx, bdy);
    const maxSmear = Math.max(10, Math.max(rw, rh) * 0.85);
    const sScale = bMag > maxSmear ? maxSmear / bMag : 1;
    const ancSim = effBlur > 0.22
      ? this.blurAnchorSimAt(f, hit.x, hit.y, rw, rh, bdx * sScale, bdy * sScale)
      : this.anchorSimAt(f, hit.x, hit.y, rw, rh);
    // A re-acquisition is a lock on something that was not being tracked a moment ago: it must also look like the
    // target in structure, otherwise the scenery it landed on would be adopted.
    if (ancSim < (effBlur > 0.22 ? 0.26 : 0.22)) return false;
    const dist = Math.hypot(hit.x - this.lastGoodX, hit.y - this.lastGoodY);
    const localReach = Math.max(this.rawTw, this.rawTh) * 1.6;
    if (dist <= localReach && hit.score >= 0.5 + need && bestHistSim >= 0.28) {
      return true;
    }

    if (hit.score >= 0.74 + need && hit.psr >= 0.14 && bestHistSim >= 0.34) return true;
    if (hit.score >= 0.82 + need && hit.psr >= 0.22 && bestHistSim >= 0.24) return true;

    // blurred target: coarse colours and directional blurred anchor still agree cleanly
    if (effBlur > 0.22 && hit.score >= 0.56 + need && hit.psr >= 0.16 && bestHistSim >= 0.18) {
      const cSim = this.histSimCoarseAt(f, hit.x, hit.y, rw, rh);
      if (cSim >= 0.58 && (ancSim >= 0.26 || (hit.score >= 0.88 && hit.psr >= 0.45 && cSim >= 0.68 && ancSim >= 0.10))) {
        return true;
      }
    }

    // 2-frame consistency gate for moderate far matches
    if (hit.score >= 0.55 + need && bestHistSim >= 0.32) {
      if (this.reacqCand && this.frameNo - this.reacqCand.age <= 2) {
        const dCand = Math.hypot(hit.x - this.reacqCand.x, hit.y - this.reacqCand.y);
        if (dCand <= Math.max(this.rawTw, this.rawTh) * 0.9) {
          return true;
        }
      }
      this.reacqCand = { x: hit.x, y: hit.y, w: rw, h: rh, score: hit.score, viewIdx, age: this.frameNo };
    }
    return false;
  }

  /** object tracker state the Strong tracker needs in order to decide when to consult it */
  get isSearching(): boolean {
    return this.searching > 0;
  }

  get currentBlur(): number {
    return this.blur;
  }

  private result(state: 0 | 1, conf: number, lost: boolean): StepOut {
    const w = this.followSize ? this.tw : this.w0, h = this.followSize ? this.th : this.h0;
    const x = this.px, y = this.py;
    const quad = [x - w / 2, y - h / 2, x + w / 2, y - h / 2, x + w / 2, y + h / 2, x - w / 2, y + h / 2];
    return { quad, roi: quad, conf, state, lost, points: null };
  }

  private finalizeFrame(
    f: TrackerFrame,
    regX: number,
    regY: number,
    nw: number,
    nh: number,
    scoreVal: number,
    wasSearching: boolean,
    anchored: boolean,
    anchoredFromRef: boolean,
    ancW: number,
    ancH: number,
  ): StepOut {
    const sizeA = Math.max(this.rawTw, this.rawTh);
    const stepDist = Math.hypot(regX - this.rawPx, regY - this.rawPy);
    const [nx, ny] = !wasSearching && scoreVal >= 0.34 && this.blur < 0.45
      ? this.refineZeroDrift(f, regX, regY, stepDist, anchored)
      : [regX, regY];

    if (!wasSearching) {
      const dx = nx - this.rawPx;
      const dy = ny - this.rawPy;
      const pvx = this.vx;
      const pvy = this.vy;
      if (dx === 0 && dy === 0) {
        this.vx = 0;
        this.vy = 0;
      } else {
        const jump = Math.hypot(dx - this.vx, dy - this.vy);
        const alpha = jump > Math.max(this.rawTw, this.rawTh) * 0.25 ? 0.72 : 0.55;
        this.vx = this.vx * (1 - alpha) + dx * alpha;
        this.vy = this.vy * (1 - alpha) + dy * alpha;
      }
      const lim = Math.max(this.rawTw, this.rawTh) * 0.5;
      this.ax = Math.max(-lim, Math.min(lim, this.ax * 0.5 + (dx - pvx) * 0.5));
      this.ay = Math.max(-lim, Math.min(lim, this.ay * 0.5 + (dy - pvy) * 0.5));

      const camDx = this.pixels.gOk ? this.pixels.gdx : 0;
      const camDy = this.pixels.gOk ? this.pixels.gdy : 0;
      const obsRelX = dx - camDx;
      const obsRelY = dy - camDy;
      const pRelX = this.relVx;
      const pRelY = this.relVy;
      const rAlpha = Math.hypot(obsRelX - pRelX, obsRelY - pRelY) > Math.max(this.rawTw, this.rawTh) * 0.22 ? 0.78 : 0.58;
      this.relVx = pRelX * (1 - rAlpha) + obsRelX * rAlpha;
      this.relVy = pRelY * (1 - rAlpha) + obsRelY * rAlpha;
      const rLim = Math.max(this.rawTw, this.rawTh) * 0.45;
      this.relAx = Math.max(-rLim, Math.min(rLim, this.relAx * 0.45 + (obsRelX - pRelX) * 0.55));
      this.relAy = Math.max(-rLim, Math.min(rLim, this.relAy * 0.45 + (obsRelY - pRelY) * 0.55));
    } else {
      this.vx = 0;
      this.vy = 0;
      this.relVx = 0;
      this.relVy = 0;
      this.relAx = 0;
      this.relAy = 0;
      this.ax = 0;
      this.ay = 0;
      this.fx.reset(nx);
      this.fy.reset(ny);
      this.fw.reset(nw);
      this.fh.reset(nh);
    }

    const abruptMove = !wasSearching && (this.pixels.shake || anchored) && Math.hypot(nx - (this.px + this.vx), ny - (this.py + this.vy)) > Math.max(4.5, sizeA * 0.22);

    this.rawPx = nx;
    this.rawPy = ny;
    this.rawTw = nw;
    this.rawTh = nh;
    this.lastGoodX = nx;
    this.lastGoodY = ny;

    const filterSize = () => {
      if (wasSearching) return;
      if (anchored && Math.abs(nw - this.tw) < this.w0 * 0.025 && Math.abs(nh - this.th) < this.h0 * 0.025) return;
      this.tw = this.fw.filter(nw);
      this.th = this.fh.filter(nh);
    };

    if (anchored) {
      if (sizeA < 42) {
        this.fx.setParams(3.2, 0.78);
        this.fy.setParams(3.2, 0.78);
      } else {
        this.fx.setParams(2.8, 0.72);
        this.fy.setParams(2.8, 0.72);
      }
    } else {
      this.fx.setParams(1.4, 0.28);
      this.fy.setParams(1.4, 0.28);
    }

    if (abruptMove) {
      this.fx.reset(nx);
      this.fy.reset(ny);
      this.px = nx;
      this.py = ny;
      filterSize();
    } else if (!wasSearching && Math.hypot(nx - this.px, ny - this.py) < 0.16 && Math.hypot(this.vx, this.vy) < 0.28) {
      filterSize();
    } else {
      const useVelFF = !wasSearching && !this.pixels.shake && (anchored || scoreVal >= 0.72) && Math.hypot(this.vx, this.vy) >= 0.45;
      const ffVx = useVelFF ? this.vx + this.ax * 0.5 : 0;
      const ffVy = useVelFF ? this.vy + this.ay * 0.5 : 0;
      this.px = wasSearching ? nx : this.fx.filter(nx, 30, ffVx);
      this.py = wasSearching ? ny : this.fy.filter(ny, 30, ffVy);
      this.tw = wasSearching ? nw : this.tw;
      this.th = wasSearching ? nh : this.th;
      filterSize();
    }

    this.samplePatch(f, this.rawPx, this.rawPy, this.rawTw, this.rawTh, this.patchPrev);
    this.hasPatchPrev = true;

    if (wasSearching) this.kalman.reset(nx, ny);
    else this.kalman.update(nx, ny, Math.min(1, scoreVal), sizeA);
    this.pixels.setLocal(this.rawPx, this.rawPy, this.rawTw, this.rawTh, Math.max(Math.hypot(this.vx, this.vy), stepDist));
    this.anchor.keepPrev(f);
    if (anchoredFromRef && !wasSearching && this.blur < 0.25 && scoreVal >= 0.72 && (this.frameNo === 1 || this.frameNo % 4 === 0)) {
      this.anchor.commit(f, nx, ny, ancW, ancH, this.frameNo === 1 ? 0.15 : 0.08);
    }

    return this.result(0, Math.min(1, scoreVal), false);
  }

  async step(f: TrackerFrame): Promise<StepOut> {
    const hasGray = f.gray.length >= f.w * f.h;
    if ((!hasGray && !this.requireRgba(f)) || !this.gallery.length) return this.result(1, 0, true);
    this.frameNo++;
    if (f.rgba && (this.frameNo === 1 || this.frameNo % 6 === 0)) this.mean(f);
    this.trackLumaSource(f);
    this.pixels.update(f, Math.max(this.rawTw, this.rawTh));
    let preBlur = this.blurAt(f);
    if (this.pixels.lOk) {
      const lx = Math.max(0, Math.min(f.w, this.rawPx + this.pixels.ldx));
      const ly = Math.max(0, Math.min(f.h, this.rawPy + this.pixels.ldy));
      preBlur = Math.min(preBlur, this.blurAtPos(f, lx, ly));
      if (preBlur >= 0.28 && Math.max(this.rawTw, this.rawTh) < 28) {
        for (const [ox, oy] of [[4, 0], [-4, 0], [0, 4], [0, -4]]) {
          const b = this.blurAtPos(f, Math.max(0, Math.min(f.w, lx + ox)), Math.max(0, Math.min(f.h, ly + oy)));
          if (b < preBlur) preBlur = b;
        }
      }
    } else if (this.pixels.gOk) {
      const bGlo = this.blurAtPos(f, Math.max(0, Math.min(f.w, this.rawPx + this.pixels.gdx)), Math.max(0, Math.min(f.h, this.rawPy + this.pixels.gdy)));
      if (bGlo < preBlur) preBlur = bGlo;
    }
    this.blur = preBlur;

    const sum = this.rawTw + this.rawTh;
    const sz = Math.max(12, Math.sqrt((this.rawTw + CONTEXT * sum) * (this.rawTh + CONTEXT * sum)));
    const scaleZ = EXEMPLAR / sz;
    const sx = sz * (INSTANCE / EXEMPLAR);

    let r: DecodedHit | null = null;
    let matchedView = 0;

    if (this.searching === 0) {
      const size0 = Math.max(this.rawTw, this.rawTh);
      const kp = this.kalman.predict(size0);
      const kalLeadX = kp.x - this.rawPx;
      const kalLeadY = kp.y - this.rawPy;
      const emaLeadX = this.vx + this.ax * 0.5;
      const emaLeadY = this.vy + this.ay * 0.5;
      let leadX = this.pixels.gOk && this.pixels.shake
        ? this.pixels.gdx + this.relVx + 0.5 * this.relAx
        : !this.pixels.shake && kp.sigma < size0 * 0.75
          ? kalLeadX * 0.5 + emaLeadX * 0.5
          : emaLeadX;
      let leadY = this.pixels.gOk && this.pixels.shake
        ? this.pixels.gdy + this.relVy + 0.5 * this.relAy
        : !this.pixels.shake && kp.sigma < size0 * 0.75
          ? kalLeadY * 0.5 + emaLeadY * 0.5
          : emaLeadY;
      const ancLeadW = this.w0;
      const ancLeadH = this.h0;
      let pixSafe = false;
      if (this.tune.pixelLead && this.pixels.lOk && this.blur < 0.58) {
        const disagree = Math.hypot(this.pixels.ldx - leadX, this.pixels.ldy - leadY);
        if (this.pixels.shake || disagree <= Math.max(3, size0 * 0.12) || !this.anchor.ready) {
          pixSafe = true;
        } else {
          const vxP = Math.max(0, Math.min(f.w, this.rawPx + leadX));
          const vyP = Math.max(0, Math.min(f.h, this.rawPy + leadY));
          const pxP = Math.max(0, Math.min(f.w, this.rawPx + this.pixels.ldx));
          const pyP = Math.max(0, Math.min(f.h, this.rawPy + this.pixels.ldy));
          const sVel = this.anchor.simRef(f, vxP, vyP, ancLeadW, ancLeadH);
          const sPix = this.anchor.simRef(f, pxP, pyP, ancLeadW, ancLeadH);
          if (sPix >= sVel - 0.10) {
            pixSafe = true;
          } else if (sVel < 0.55) {
            const evVel = sVel + 0.55 * this.anchor.simColor(f, vxP, vyP, ancLeadW, ancLeadH);
            const evPix = sPix + 0.55 * this.anchor.simColor(f, pxP, pyP, ancLeadW, ancLeadH);
            if (evPix >= evVel - 0.12) pixSafe = true;
          }
        }
        if (pixSafe) {
          if (disagree > Math.max(3, size0 * 0.12)) {
            leadX = this.pixels.ldx;
            leadY = this.pixels.ldy;
          }
          this.kalman.observeVelocity(this.pixels.ldx, this.pixels.ldy, 0.5);
        }
      }
      const speed = Math.hypot(this.vx, this.vy);
      const predDisp = Math.hypot(leadX, leadY);
      const predX = Math.max(0, Math.min(f.w, this.rawPx + leadX));
      const predY = Math.max(0, Math.min(f.h, this.rawPy + leadY));

      // ── Hybrid Visual-Inertial Fast-Step: sub-ms planar gray tracking between ONNX keyframes ──
      const scaleDeltaFast = Math.abs(this.tw / Math.max(1, this.w0) - 1) + Math.abs(this.th / Math.max(1, this.h0) - 1);
      const ancWFast = !this.followSize || scaleDeltaFast < 0.14 ? this.w0 : this.tw;
      const ancHFast = !this.followSize || scaleDeltaFast < 0.14 ? this.h0 : this.th;
      const onnxCadence = this.followSize && scaleDeltaFast >= 0.08 ? 8 : 12;
      if (
        this.tune.anchor &&
        this.anchor.ready &&
        this.maskMode === 'none' &&
        this.frameNo >= 2 &&
        this.frameNo - this.lastRelockFrame >= 2 &&
        this.frameNo - this.lastOnnxFrame < onnxCadence &&
        this.anchorMiss < 2
      ) {
        const radiusFast = this.pixels.shake
          ? Math.max(18, Math.min(34, size0 * 1.65))
          : Math.max(9, Math.min(26, size0 * 0.95));
        const hit = this.anchor.locate(f, predX, predY, ancWFast, ancHFast, radiusFast, false);
        const minZncc = this.anchor.ambiguity > 0.35 ? 0.82 : 0.77;
        const minMargin = hit && hit.zncc >= 0.85 ? 0.032 : 0.055;
        if (hit && hit.zncc >= minZncc && hit.margin >= minMargin) {
          const candX = Math.max(0, Math.min(f.w, predX + hit.dx));
          const candY = Math.max(0, Math.min(f.h, predY + hit.dy));
          const candBlur = this.blurAtPos(f, candX, candY);
          const move = Math.hypot(candX - this.rawPx, candY - this.rawPy);
          const predErr = Math.hypot(hit.dx, hit.dy);
          const reachFast = Math.max(28, size0 * 1.6, predDisp + radiusFast + 4);
          if (candBlur < 0.28 && move <= reachFast && predErr <= radiusFast + 2) {
            const needRt = predErr > 2.5 || hit.margin < 0.11 || this.anchor.ambiguity > 0.35;
            const rt = needRt
              ? this.anchor.roundTrip(f, this.rawPx, this.rawPy, candX, candY, ancWFast, ancHFast, Math.max(5, Math.ceil(predErr) + 2))
              : 0;
            if (rt <= Math.max(1.25, size0 * 0.065)) {
              this.blur = candBlur;
              const estScore = Math.min(1, hit.zncc * 1.05);
              this.score = estScore;
              this.anchorMiss = 0;
              return this.finalizeFrame(f, candX, candY, this.rawTw, this.rawTh, estScore, false, true, true, ancWFast, ancHFast);
            }
          }
        }
      }

      // ── Neural ONNX Keyframe / Escalation Path (materializes RGBA lazily only when running ORT) ──
      if (!this.requireRgba(f)) return this.result(1, 0, true);
      if (this.frameNo % 6 !== 0 && this.frameNo > 1) this.mean(f);
      this.lastOnnxFrame = this.frameNo;

      const dynWin = predDisp > size0 * 0.2 ? 0.08 : 0.16;
      const reach = Math.max(4, (sx - size0) * 0.5);
      const sharpLead = pixSafe;
      const effSigma = sharpLead ? kp.sigma * 0.58 : kp.sigma;
      const relSpeed = this.pixels.gOk && this.pixels.shake ? Math.hypot(this.relVx, this.relVy) : speed;
      const effDisp = this.pixels.gOk && this.pixels.shake
        ? Math.hypot(leadX - this.pixels.gdx - this.relVx, leadY - this.pixels.gdy - this.relVy)
        : sharpLead
          ? Math.hypot(leadX - this.pixels.ldx, leadY - this.pixels.ldy)
          : predDisp;
      const predRefMin = this.pixels.shake ? 0.52 + 0.20 * this.anchor.ambiguity : 0.42;
      const predAnchored =
        this.anchor.ready &&
        this.blur < 0.30 &&
        (this.anchor.simRef(f, predX, predY, ancLeadW, ancLeadH) >= predRefMin ||
          (!this.pixels.shake && this.anchor.simColor(f, predX, predY, ancLeadW, ancLeadH) >= 0.82));
      const tooUncertain =
        this.tune.preEscalate && !predAnchored && (relSpeed > reach * 1.25 || effDisp > reach * 0.95 || effSigma > reach * 1.15);

      let plausible1 = false;
      let didDyn383 = false;
      if (tooUncertain) {
        didDyn383 = true;
        this.lastEscalate = this.frameNo;
        const resDyn = await this.evaluateDynamicGrid(f, predX, predY, sz, scaleZ, leadX, leadY);
        if (this.isPlausibleLock(f, resDyn.hit, resDyn.viewIdx)) {
          r = resDyn.hit;
          matchedView = resDyn.viewIdx;
          plausible1 = true;
        }
      }

      if (!plausible1) {
        const fbX = didDyn383 ? this.rawPx : predX;
        const fbY = didDyn383 ? this.rawPy : predY;
        const xf = await this.embed(this.crop(f, fbX, fbY, sx, INSTANCE, null, this.xCropBuf), INSTANCE);
        const res1 = await this.evalViewsOnFeature(xf, fbX, fbY, scaleZ, didDyn383 ? 0.0 : dynWin, true);
        r = res1.hit;
        matchedView = res1.viewIdx;
        plausible1 = this.isPlausibleLock(f, r, matchedView);

        const canEscalate = !didDyn383 && (this.frameNo - this.lastEscalate >= 2 || speed > size0 * 0.45);
        if ((!plausible1 || r.score < 0.42) && canEscalate) {
          this.lastEscalate = this.frameNo;
          const lead = speed > size0 * 0.25 ? 1 : 0.35;
          const searchCx = Math.max(0, Math.min(f.w, this.rawPx + (this.pixels.gOk && this.pixels.shake ? leadX : this.vx * lead)));
          const searchCy = Math.max(0, Math.min(f.h, this.rawPy + (this.pixels.gOk && this.pixels.shake ? leadY : this.vy * lead)));
          const resDyn = await this.evaluateDynamicGrid(f, searchCx, searchCy, sz, scaleZ, leadX, leadY);
          if (this.isPlausibleLock(f, resDyn.hit, resDyn.viewIdx)) {
            const h1 = plausible1 ? this.histSimAt(f, r.x, r.y, r.w, r.h, matchedView) : 0;
            const q1 = plausible1 ? r.score * (0.62 + 0.38 * h1) : -1;
            if (resDyn.quality > q1) {
              r = resDyn.hit;
              matchedView = resDyn.viewIdx;
              plausible1 = true;
            }
          }
        }
      }

      if (r && !plausible1) {
        const prop = this.findGlobalAppearanceProposal(f);
        if (prop) {
          const xfProp = await this.embed(this.crop(f, prop.x, prop.y, sx, INSTANCE, null, this.xCropBuf), INSTANCE);
          const resProp = await this.evalViewsOnFeature(xfProp, prop.x, prop.y, scaleZ, 0.0, true);
          const hProp = this.histSimAt(f, resProp.hit.x, resProp.hit.y, resProp.hit.w, resProp.hit.h, resProp.viewIdx);
          const cProp = this.histSimCoarseAt(f, resProp.hit.x, resProp.hit.y, resProp.hit.w, resProp.hit.h);
          const maxSm = Math.max(10, Math.max(resProp.hit.w, resProp.hit.h) * 0.85);
          const vMag = Math.hypot(this.vx, this.vy);
          const vs = vMag > maxSm ? maxSm / vMag : 1;
          if (
            this.isPlausibleLock(f, resProp.hit, resProp.viewIdx) &&
            resProp.hit.score >= 0.56 &&
            resProp.hit.psr >= 0.12 &&
            (hProp >= 0.40 || cProp >= 0.65) &&
            this.blurAnchorSimAt(f, resProp.hit.x, resProp.hit.y, resProp.hit.w, resProp.hit.h, this.vx * vs, this.vy * vs) >= 0.28
          ) {
            r = resProp.hit;
            matchedView = resProp.viewIdx;
            plausible1 = true;
          }
        }
      }

      if (!r || !plausible1) {
        if (this.lastRelock && this.frameNo - this.lastRelock.frame <= 10) {
          this.relockFails = Math.min(6, this.relockFails + 1);
          this.ledger.note(this.lastRelock.x, this.lastRelock.y, size0 * 0.6, this.frameNo, 150);
        }
        this.lastRelock = null;
        this.searching = 1;
        this.lastGoodX = this.rawPx;
        this.lastGoodY = this.rawPy;
        this.lostVx = this.vx;
        this.lostVy = this.vy;
        this.vx *= 0.4;
        this.vy *= 0.4;
        this.relVx *= 0.5;
        this.relVy *= 0.5;
        this.score = 0;
        return this.result(1, 0, false);
      }
    } else {
      // ── UNIVERSAL OCCLUSION / EXIT / ANGLE-RECOVERY SEARCH (NEVER ABORTS MID-CLIP) ──
      if (!this.requireRgba(f)) return this.result(1, 0, false);
      this.mean(f);
      this.lastOnnxFrame = this.frameNo;
      this.searching++;

      if (this.reacqCand && this.frameNo - this.reacqCand.age === 1) {
        const xfCand = await this.embed(this.crop(f, this.reacqCand.x, this.reacqCand.y, sx, INSTANCE, null, this.xCropBuf), INSTANCE);
        const resCand = await this.evalViewsOnFeature(xfCand, this.reacqCand.x, this.reacqCand.y, scaleZ, 0.0, true);
        if (this.acceptReacquire(f, resCand.hit, resCand.viewIdx)) {
          r = resCand.hit;
          matchedView = resCand.viewIdx;
        } else {
          this.reacqCand = null;
        }
      }

      if (!r) {
        const tileSpan = sz * (DYN_383 / EXEMPLAR) * 0.72;
        const cols = Math.max(1, Math.ceil(f.w / Math.max(40, tileSpan)));
        const rows = Math.max(1, Math.ceil(f.h / Math.max(40, tileSpan)));
        const totalTiles = cols * rows;

        const gmx = this.tune.pixelLead && this.pixels.gOk ? this.pixels.gdx : 0;
        const gmy = this.tune.pixelLead && this.pixels.gOk ? this.pixels.gdy : 0;
        let scanX = this.lastGoodX + gmx;
        let scanY = this.lastGoodY + gmy;
        const checkLastGood = this.searching % 3 === 1;
        const checkPredVel = !checkLastGood && this.searching <= 5 && this.searching % 3 === 2 && Math.hypot(this.lostVx, this.lostVy) > 2;
        if (checkPredVel) {
          scanX = Math.max(0, Math.min(f.w, this.lastGoodX + this.lostVx * this.searching + gmx));
          scanY = Math.max(0, Math.min(f.h, this.lastGoodY + this.lostVy * this.searching + gmy));
        } else if (!checkLastGood) {
          const tIdx = this.tileCursor % totalTiles;
          this.tileCursor++;
          const tr = Math.floor(tIdx / cols);
          const tc = tIdx % cols;
          scanX = ((tc + 0.5) / cols) * f.w;
          scanY = ((tr + 0.5) / rows) * f.h;
        }

        const resScan = await this.evaluateDynamicGrid(f, scanX, scanY, sz, scaleZ, 0, 0);
        if (this.acceptReacquire(f, resScan.hit, resScan.viewIdx)) {
          r = resScan.hit;
          matchedView = resScan.viewIdx;
        } else {
          const prop = (this.searching <= 4 || this.searching % 2 === 0) ? this.findGlobalAppearanceProposal(f) : null;
          if (prop && Math.hypot(prop.x - scanX, prop.y - scanY) > sx * 0.25) {
            const xfProp = await this.embed(this.crop(f, prop.x, prop.y, sx, INSTANCE, null, this.xCropBuf), INSTANCE);
            const resProp = await this.evalViewsOnFeature(xfProp, prop.x, prop.y, scaleZ, 0.0, true);
            if (this.acceptReacquire(f, resProp.hit, resProp.viewIdx)) {
              r = resProp.hit;
              matchedView = resProp.viewIdx;
            }
          }
        }
      }

      if (!r) {
        this.vx *= 0.5;
        this.vy *= 0.5;
        this.score = 0;
        return this.result(1, 0, false);
      }
    }
    if (!r) return this.result(1, 0, false);

    const wasSearching = this.searching > 0;
    this.searching = 0;
    this.reacqCand = null;
    this.score = r.score;
    this.activeViewIdx = matchedView;
    this.gallery[matchedView].lastUsed = this.frameNo;
    if (wasSearching) {
      this.lastRelock = { x: r.x, y: r.y, frame: this.frameNo };
      this.lastRelockFrame = this.frameNo;
    }

    const scaleToInit = Math.hypot(r.w, r.h) / Math.max(1, Math.hypot(this.w0, this.h0));
    let biasAtten = matchedView === 0
      ? Math.min(1, r.score / Math.max(0.5, this.baseScore)) * Math.max(0, 1 - Math.abs(scaleToInit - 1) * 1.8)
      : 0;
    if (wasSearching) biasAtten = 0;

    const cnnX = Math.max(0, Math.min(f.w, r.x - this.biasX * biasAtten));
    const cnnY = Math.max(0, Math.min(f.h, r.y - this.biasY * biasAtten));
    this.blur = this.blurAtPos(f, cnnX, cnnY);

    let regX = cnnX;
    let regY = cnnY;
    const sizeA = Math.max(this.rawTw, this.rawTh);
    let anchored = false;
    let anchoredFromRef = false;
    const scaleDelta = Math.abs(this.tw / Math.max(1, this.w0) - 1) + Math.abs(this.th / Math.max(1, this.h0) - 1);
    const ancW = !this.followSize || scaleDelta < 0.14 ? this.w0 : this.tw;
    const ancH = !this.followSize || scaleDelta < 0.14 ? this.h0 : this.th;
    const anchorOk = this.tune.anchor && this.anchor.ready && !wasSearching && this.blur < 0.28 && r.score >= 0.50 && this.frameNo >= 1 && this.frameNo - this.lastRelockFrame >= 1;
    if (anchorOk) {
      const radius = Math.max(6.5, Math.min(20, sizeA * 0.72));
      let useRecent = this.anchorMiss >= 2;
      let hit = this.anchor.locate(f, cnnX, cnnY, ancW, ancH, radius, false);
      const isolatedMargin = this.anchor.ambiguity > 0.35 ? 0.24 : 0.16;
      const refGood = !!hit && ((hit.zncc >= 0.68 && hit.margin >= (hit.zncc >= 0.78 ? 0.032 : 0.065)) || (hit.zncc >= 0.52 && hit.margin >= isolatedMargin));
      if (refGood) {
        useRecent = false;
      } else if (useRecent) {
        const hitRec = this.anchor.locate(f, cnnX, cnnY, ancW, ancH, radius, true);
        if (hitRec && hitRec.zncc >= 0.84 && hitRec.margin >= (hitRec.zncc >= 0.90 ? 0.045 : 0.075)) {
          hit = hitRec;
        } else {
          hit = null;
        }
      } else {
        hit = null;
      }
      if (hit) {
        const budget = Math.max(7.5, Math.min(18.0, sizeA * 0.72)) * (1 - 0.22 * this.anchor.ambiguity);
        const pull = useRecent ? 0.80 : 0.97;
        const ax = cnnX + Math.max(-budget, Math.min(budget, hit.dx)) * pull;
        const ay = cnnY + Math.max(-budget, Math.min(budget, hit.dy)) * pull;
        const move = Math.hypot(ax - this.rawPx, ay - this.rawPy);
        const needRt = (move > 2.8 && move < radius + 8) || (move > 0.9 && (hit.margin < 0.11 || this.anchor.ambiguity > 0.35));
        const rt = needRt ? this.anchor.roundTrip(f, this.rawPx, this.rawPy, ax, ay, ancW, ancH, Math.ceil(move) + 2) : 0;
        if (rt <= Math.max(1.45, sizeA * 0.075)) {
          regX = ax;
          regY = ay;
          anchored = true;
          anchoredFromRef = !useRecent && hit.zncc >= 0.70;
          this.anchorMiss = 0;
        } else {
          this.anchorMiss++;
        }
      } else {
        this.anchorMiss++;
      }
    }

    let nw = this.rawTw;
    let nh = this.rawTh;
    if (r.score >= 0.48 || wasSearching) {
      const minScaleW = this.w0 < 28 && r.score < 0.85 ? 0.65 : 0.22;
      const minScaleH = this.h0 < 28 && r.score < 0.85 ? 0.65 : 0.22;
      nw = Math.max(6, Math.min(f.w, Math.max(this.w0 * minScaleW, Math.min(this.w0 * 5.0, r.w))));
      nh = Math.max(6, Math.min(f.h, Math.max(this.h0 * minScaleH, Math.min(this.h0 * 5.0, r.h))));
    }

    const out = this.finalizeFrame(f, regX, regY, nw, nh, r.score, wasSearching, anchored, anchoredFromRef, ancW, ancH);

    if (
      !wasSearching &&
      this.blur < 0.30 &&
      this.frameNo % 24 === 0 &&
      (anchored || r.psr >= 0.24) &&
      (r.score < 0.74 || Math.abs(r.w / Math.max(1, r.h) - this.w0 / Math.max(1, this.h0)) > 0.22)
    ) {
      await this.maybeAddGalleryView(f, r);
    }

    return out;
  }
}
