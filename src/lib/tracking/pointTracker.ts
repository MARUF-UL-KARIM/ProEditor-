// Point-based trackers (Normal Tracking).
//
//  • Flow      – ROI-local pyramidal zero-mean Lucas–Kanade with velocity warm-start, forward-backward check,
//                RANSAC + Huber IRLS motion-model fit (translation / similarity / affine / perspective),
//                patch rescue and coarse-to-fine bounded dual-template recovery.
//  • Features  – consensus tracker: every keypoint remembers its place in the object's own frame, pairwise
//                medians give scale + rotation, IRLS similarity polish locks the constellation without drift.
//  • Frame     – dominant motion of the whole picture (camera tracking).
//  • Dual      – two independent point trackers whose baseline yields position, scale and orientation.
import type { TrackMask, TrackMotionModel, TrackRegionShape } from '../../types';
import {
  applyX,
  applyY,
  fitWeightedAffineIRLS,
  fitWeightedHomographyIRLS,
  fitWeightedSimilarityIRLS,
  fitWeightedTranslationIRLS,
  identity,
  invert,
  localSimilarity,
  median,
  mul,
  mulberry32,
  OneEuro,
  pointInEllipse,
  pointInQuad,
  quadAngle,
  quadCx,
  quadCy,
  quadSize,
  ransac,
  transformQuad,
  wrapAngle,
  type Mat3,
} from './math';
import {
  buildPyramid,
  correlate,
  detectCorners,
  extractPatch,
  searchTemplate,
  trackLK,
  type LKParams,
  type Pyramid,
} from './vision';
import { AnchorModel } from './anchor';
import { blurTemplateAlongMotion, CameraShakeEstimator, type ShakeEstimate } from './shake';

export const POINT_INLIER = 0;
export const POINT_OUTLIER = 1;
export const POINT_LOST = 2;
export const POINT_RESCUED = 3;
export const POINT_SEEDED = 4;
export const POINT_LANDMARK = 5;

export interface MaskImage {
  data: Uint8Array;
  w: number;
  h: number;
}

export interface TrackerFrame {
  w: number;
  h: number;
  gray: Float32Array;
  pyr: Pyramid;
  rgba: Uint8ClampedArray | null;
  /** Lazily materializes RGBA only when an ONNX or chroma step requests colour from a planar YUV frame. */
  ensureRgba?: () => Uint8ClampedArray | null;
  mask: MaskImage | null;
}

export interface StepOut {
  /** recorded motion: the reference quad carried by the measured motion model (frame px) */
  quad: number[];
  /** the selector region as it follows the target (frame px) */
  roi: number[];
  conf: number;
  /** 0 tracked, 1 searching */
  state: 0 | 1;
  lost: boolean;
  /** x, y, status triples (frame px) */
  points: Float32Array | null;
  /** optional 3D perspective tilt [yawDeg, pitchDeg] */
  tilt?: [number, number];
}

export interface PointOptions {
  kind: 'flow' | 'features' | 'frame';
  model: TrackMotionModel;
  shape: TrackRegionShape;
  followSize: boolean;
  followRotation: boolean;
  cornerPin: boolean;
  advanced: boolean;
  mask: TrackMask;
}

interface Params {
  maxPts: number;
  levels: number;
  lk: LKParams;
  fbMax: number;
  thr: number;
  rescue: boolean;
  recover: boolean;
  searchLimit: number;
  reseedEvery: number;
  quality: number;
}

interface CroppedPyr {
  ox: number;
  oy: number;
  w: number;
  h: number;
  pyr: Pyramid;
}

const TPL = 24;
const INV256 = 0.00390625;
const FALLBACK: TrackMotionModel[] = ['perspective', 'affine', 'similarity', 'translation'];
const NEED: Record<TrackMotionModel, number> = { perspective: 12, affine: 7, similarity: 3, translation: 1 };
const ITERS: Record<TrackMotionModel, number> = { perspective: 240, affine: 120, similarity: 75, translation: 30 };

function cropGrayInto(rgba: Uint8ClampedArray | Uint8Array, fullW: number, ox: number, oy: number, cw: number, ch: number, out: Float32Array): Float32Array {
  for (let y = 0; y < ch; y++) {
    const srcRow = (oy + y) * fullW + ox;
    const dstRow = y * cw;
    for (let x = 0; x < cw; x++) {
      const j = (srcRow + x) << 2;
      out[dstRow + x] = (77 * rgba[j] + 150 * rgba[j + 1] + 29 * rgba[j + 2]) * INV256;
    }
  }
  return out;
}

export class PointTracker {
  private o: PointOptions;
  private P!: Params;
  private prevCrop!: CroppedPyr;
  private frameW = 0;
  private frameH = 0;
  private pts = new Float32Array(0);
  /** features: each point's place in the object's own frame. flow / frame: its position in the reference frame. */
  private off = new Float32Array(0);
  /** surviving age (in frames) of each keypoint, boosting long-lived drift-free anchors */
  private age = new Uint16Array(0);
  /** flow / frame: absolute motion, reference frame → current frame */
  private M: Mat3 = identity();
  /** smoothed frame-to-frame transform used for rotation/scale-aware LK warm-start */
  private predStep: Mat3 = identity();
  private n = 0;
  private roi = new Float64Array(8);
  private motion = new Float64Array(8);
  private ref = new Float64Array(8);
  private c0x = 0;
  private c0y = 0;
  private w0 = 0;
  private h0 = 0;
  private pose = { cx: 0, cy: 0, s: 1, th: 0 };
  private vx = 0;
  private vy = 0;
  private relVx = 0;
  private relVy = 0;
  private relAx = 0;
  private relAy = 0;
  private searchCamX = 0;
  private searchCamY = 0;
  private shake = new CameraShakeEstimator();
  private anchor = new AnchorModel();
  private lastCam: ShakeEstimate = { dx: 0, dy: 0, conf: 0 };
  private tplInit: Float32Array | null = null;
  private tplRecent: Float32Array | null = null;
  private tplBlurTmp = new Float32Array(TPL * TPL);
  private tplBlurTmp2 = new Float32Array(TPL * TPL);
  private searching = 0;
  private unlike = 0;
  private frameNo = 0;
  private rand = mulberry32(0x7ac4e7);
  private rawCx = 0;
  private rawCy = 0;
  private lastRawTh = 0;
  private fCx = new OneEuro(2.8, 0.72, 9.0);
  private fCy = new OneEuro(2.8, 0.72, 9.0);
  private fLogS = new OneEuro(1.5, 0.10, 5.0);
  private fTh = new OneEuro(1.6, 0.12, 5.0);
  private fQuad = Array.from({ length: 8 }, () => new OneEuro(2.8, 0.72, 9.0));
  private sCap = 0;
  private sSrcLocal = new Float32Array(0);
  private sGuessLocal = new Float32Array(0);
  private sFwdLocal = new Float32Array(0);
  private sBackLocal = new Float32Array(0);
  private sFwd = new Float32Array(0);
  private sSt = new Uint8Array(0);
  private sSt2 = new Uint8Array(0);
  private sErr = new Float32Array(0);
  private sErr2 = new Float32Array(0);
  private sStatus = new Uint8Array(0);
  private sUse = new Int32Array(0);
  private sWeights = new Float32Array(0);
  private sInlierSet = new Int32Array(0);
  private sFeatVx = new Float64Array(0);
  private sFeatVy = new Float64Array(0);
  private sSeedExisting = new Float32Array(0);
  private sPairRatios = new Float64Array(360);
  private sPairAngs = new Float64Array(360);
  private sDxs = new Float64Array(0);
  private sDys = new Float64Array(0);
  private sDevs = new Float64Array(0);
  private pLocalQ = new Float64Array(8);
  private pSq = new Float64Array(8);
  private pScratch = new Float32Array(TPL * TPL);
  private rSrc = new Float32Array(72 * 2);
  private rGuess = new Float32Array(72 * 2);
  private rOut = new Float32Array(72 * 2);
  private rSt = new Uint8Array(72);
  private rErr = new Float32Array(72);
  private cropBufA = new Float32Array(0);
  private cropBufB = new Float32Array(0);
  private cropToggle = false;

  constructor(o: PointOptions) {
    this.o = o;
  }

  private ensureSolveBufs(n: number) {
    if (n <= this.sCap) return;
    const cap = Math.max(n, 192);
    this.sCap = cap;
    this.sSrcLocal = new Float32Array(cap * 2);
    this.sGuessLocal = new Float32Array(cap * 2);
    this.sFwdLocal = new Float32Array(cap * 2);
    this.sBackLocal = new Float32Array(cap * 2);
    this.sFwd = new Float32Array(cap * 2);
    this.sSt = new Uint8Array(cap);
    this.sSt2 = new Uint8Array(cap);
    this.sErr = new Float32Array(cap);
    this.sErr2 = new Float32Array(cap);
    this.sStatus = new Uint8Array(cap);
    this.sUse = new Int32Array(cap);
    this.sWeights = new Float32Array(cap);
    this.sInlierSet = new Int32Array(cap);
    this.sFeatVx = new Float64Array(cap);
    this.sFeatVy = new Float64Array(cap);
    this.sSeedExisting = new Float32Array(cap * 2);
    this.sDxs = new Float64Array(cap);
    this.sDys = new Float64Array(cap);
    this.sDevs = new Float64Array(cap);
  }

  private resetFilters(q: ArrayLike<number>) {
    const cx = quadCx(q);
    const cy = quadCy(q);
    this.rawCx = cx;
    this.rawCy = cy;
    this.lastRawTh = 0;
    this.fCx.reset(cx);
    this.fCy.reset(cy);
    this.fLogS.reset(0);
    this.fTh.reset(0);
    for (let i = 0; i < 8; i++) this.fQuad[i].reset(q[i]);
  }

  private params(w: number, h: number): Params {
    const k = Math.max(w, h) / 480;
    const adv = this.o.advanced || this.o.kind === 'features';
    const frame = this.o.kind === 'frame';
    const extra = k > 1.25 ? 1 : 0;
    return adv
      ? {
          maxPts: frame ? 180 : this.o.kind === 'features' ? 160 : 112,
          levels: 3 + extra,
          lk: { radius: frame ? 7 : 8, iterations: 16, epsilon: 0.012, minEigen: 0.85, regularize: frame ? 0 : this.o.kind === 'features' ? 0.25 : 0.36 },
          fbMax: (frame || this.o.kind === 'features' ? 1.15 : 1.38) * Math.max(1, k),
          thr: (this.o.kind === 'features' ? 1.5 : 1.55) * Math.max(1, k),
          rescue: this.o.kind !== 'features',
          recover: !frame,
          searchLimit: 60,
          reseedEvery: 4,
          quality: 0.01,
        }
      : {
          maxPts: frame ? 105 : 88,
          levels: 2 + extra,
          lk: { radius: 7, iterations: 10, epsilon: 0.025, minEigen: 0.85, regularize: frame ? 0 : 0.25 },
          fbMax: 1.45 * Math.max(1, k),
          thr: 1.9 * Math.max(1, k),
          rescue: this.o.kind === 'flow',
          recover: !frame,
          searchLimit: 32,
          reseedEvery: 6,
          quality: 0.015,
        };
  }

  get pyramidLevels() {
    return this.P ? this.P.levels : 3;
  }

  /** Build a tiny ROI-local crop pyramid when the worker skips full-frame pyramids (`flow` / `features`), or reuse full frame (`frame` / `dual`). */
  private makeCrop(f: TrackerFrame, cx: number, cy: number, qSize: number, extraPad = 0): CroppedPyr {
    if (f.pyr.length > 0 || this.o.kind === 'frame') {
      return { ox: 0, oy: 0, w: f.w, h: f.h, pyr: f.pyr };
    }
    const half = Math.ceil(Math.max(qSize * 1.25 + 56, 92) + extraPad);
    const x0 = Math.max(0, Math.floor(cx - half));
    const y0 = Math.max(0, Math.floor(cy - half));
    const x1 = Math.min(f.w, Math.ceil(cx + half));
    const y1 = Math.min(f.h, Math.ceil(cy + half));
    const cw = Math.max(24, x1 - x0);
    const ch = Math.max(24, y1 - y0);
    const ox = Math.min(x0, Math.max(0, f.w - cw));
    const oy = Math.min(y0, Math.max(0, f.h - ch));
    const need = cw * ch;
    let buf = this.cropToggle ? this.cropBufA : this.cropBufB;
    if (buf.length < need) {
      buf = new Float32Array(need);
      if (this.cropToggle) this.cropBufA = buf;
      else this.cropBufB = buf;
    }
    this.cropToggle = !this.cropToggle;
    const out = buf.length === need ? buf : buf.subarray(0, need);
    const gray =
      f.gray.length >= f.w * f.h
        ? (() => {
            for (let y = 0; y < ch; y++) out.set(f.gray.subarray((oy + y) * f.w + ox, (oy + y) * f.w + ox + cw), y * cw);
            return out;
          })()
        : cropGrayInto(f.rgba!, f.w, ox, oy, cw, ch, out);
    const lvls = Math.min(Math.max(3, this.P.levels), Math.max(2, Math.floor(Math.log2(Math.min(cw, ch) / 12))));
    return { ox, oy, w: cw, h: ch, pyr: buildPyramid(gray, cw, ch, lvls) };
  }

  private maskOk(mask: MaskImage | null, x: number, y: number): boolean {
    if (!mask || this.o.mask === 'none') return true;
    const mx = Math.min(mask.w - 1, Math.max(0, Math.floor((x / this.frameW) * mask.w)));
    const my = Math.min(mask.h - 1, Math.max(0, Math.floor((y / this.frameH) * mask.h)));
    const v = mask.data[my * mask.w + mx];
    return this.o.mask === 'subject' ? v > 128 : v < 96;
  }

  /** `shrink` pulls the test towards the centre so seeds keep their LK window on the target, not on what is behind it. */
  private inside(x: number, y: number, shrink = 0): boolean {
    if (this.o.kind === 'frame') return true;
    if (shrink > 0) {
      const cx = quadCx(this.roi), cy = quadCy(this.roi);
      const k = 1 / (1 - shrink);
      x = cx + (x - cx) * k;
      y = cy + (y - cy) * k;
    }
    return this.o.shape === 'circle' ? pointInEllipse(this.roi, x, y) : pointInQuad(this.roi, x, y);
  }

  private seed(crop: CroppedPyr, mask: MaskImage | null, max: number): Float32Array {
    if (max <= 0) return new Float32Array(0);
    const frame = this.o.kind === 'frame';
    let x0 = 8, y0 = 8, x1 = crop.w - 9, y1 = crop.h - 9;
    let area = crop.w * crop.h;
    if (!frame) {
      const q = this.roi;
      x0 = Math.max(2, Math.min(q[0], q[2], q[4], q[6]) - crop.ox);
      x1 = Math.min(crop.w - 3, Math.max(q[0], q[2], q[4], q[6]) - crop.ox);
      y0 = Math.max(2, Math.min(q[1], q[3], q[5], q[7]) - crop.oy);
      y1 = Math.min(crop.h - 3, Math.max(q[1], q[3], q[5], q[7]) - crop.oy);
      const s = quadSize(q);
      area = s * s;
    }
    if (x1 - x0 < 3 || y1 - y0 < 3) return new Float32Array(0);
    const minDistFloor = frame ? 3 : Math.max(1.8, Math.min(3, Math.sqrt(area) * 0.14));
    const minDist = Math.min(24, Math.max(minDistFloor, 0.68 * Math.sqrt(area / this.P.maxPts)));
    const shrink = frame ? 0 : Math.min(0.24, (1.1 * this.P.lk.radius) / Math.max(8, Math.sqrt(area)));

    if (this.sSeedExisting.length < this.n * 2) this.sSeedExisting = new Float32Array(Math.max(this.n * 2, 384));
    const existingLocal = this.sSeedExisting;
    for (let i = 0; i < this.n; i++) {
      existingLocal[i * 2] = this.pts[i * 2] - crop.ox;
      existingLocal[i * 2 + 1] = this.pts[i * 2 + 1] - crop.oy;
    }

    const run = (useMask: boolean) =>
      detectCorners(crop.pyr[0], {
        max,
        quality: this.P.quality,
        minDist,
        x0,
        y0,
        x1,
        y1,
        accept: (lx, ly) => {
          const gx = lx + crop.ox;
          const gy = ly + crop.oy;
          return this.inside(gx, gy, shrink) && (!useMask || this.maskOk(mask, gx, gy));
        },
        existing: existingLocal,
        nExisting: this.n,
      });

    let found = run(true);
    if (found.length < 8 && mask && this.o.mask !== 'none') {
      const all = run(false);
      if (all.length > found.length * 2) found = all;
    }
    if (crop.ox !== 0 || crop.oy !== 0) {
      for (let i = 0; i < found.length; i += 2) {
        found[i] += crop.ox;
        found[i + 1] += crop.oy;
      }
    }
    return found;
  }

  private append(add: Float32Array) {
    const m = add.length >> 1;
    if (!m) return;
    const pts = new Float32Array((this.n + m) * 2);
    pts.set(this.pts.subarray(0, this.n * 2));
    pts.set(add, this.n * 2);
    const off = new Float32Array((this.n + m) * 2);
    off.set(this.off.subarray(0, this.n * 2));
    if (this.o.kind === 'features') {
      const { cx, cy, s, th } = this.pose;
      const c = Math.cos(-th), sn = Math.sin(-th);
      for (let i = 0; i < m; i++) {
        const dx = (add[i * 2] - cx) / s, dy = (add[i * 2 + 1] - cy) / s;
        off[(this.n + i) * 2] = dx * c - dy * sn;
        off[(this.n + i) * 2 + 1] = dx * sn + dy * c;
      }
    } else {
      const inv = invert(this.M) ?? identity();
      for (let i = 0; i < m; i++) {
        off[(this.n + i) * 2] = applyX(inv, add[i * 2], add[i * 2 + 1]);
        off[(this.n + i) * 2 + 1] = applyY(inv, add[i * 2], add[i * 2 + 1]);
      }
    }
    const age = new Uint16Array(this.n + m);
    age.set(this.age.subarray(0, this.n));
    this.age = age;
    this.off = off;
    this.pts = pts;
    this.n += m;
  }

  /** Pick the pyramid level at which the region is ~32 px across, so the template is not aliased. */
  private patch(crop: CroppedPyr, q: ArrayLike<number>, out: Float32Array = this.pScratch) {
    const localQ = this.pLocalQ;
    for (let i = 0; i < 4; i++) {
      localQ[i * 2] = q[i * 2] - crop.ox;
      localQ[i * 2 + 1] = q[i * 2 + 1] - crop.oy;
    }
    const size = quadSize(localQ);
    const lvl = Math.max(0, Math.min(crop.pyr.length - 1, Math.round(Math.log2(Math.max(1, size / 32)))));
    const s = 1 / (1 << lvl);
    const sq = this.pSq;
    for (let i = 0; i < 8; i++) sq[i] = localQ[i] * s;
    const ep = extractPatch(crop.pyr[lvl], sq, TPL, out);
    return { patch: ep.patch, std: ep.std, lvl, sq };
  }

  /** Returns null on success or a reason the selection cannot be tracked. */
  init(f: TrackerFrame, quad: ArrayLike<number>): string | null {
    this.frameW = f.w;
    this.frameH = f.h;
    this.P = this.params(f.w, f.h);
    const qSz0 = quadSize(quad);
    if (this.o.kind !== 'frame') {
      this.P.lk.radius = qSz0 < 26 ? 4 : qSz0 < 46 ? 5 : qSz0 < 76 ? 6 : this.P.lk.radius;
    }
    for (let i = 0; i < 8; i++) this.roi[i] = this.motion[i] = this.ref[i] = quad[i];
    this.c0x = quadCx(quad);
    this.c0y = quadCy(quad);
    const xs = [quad[0], quad[2], quad[4], quad[6]];
    const ys = [quad[1], quad[3], quad[5], quad[7]];
    this.w0 = Math.max(6, Math.max(...xs) - Math.min(...xs));
    this.h0 = Math.max(6, Math.max(...ys) - Math.min(...ys));
    this.pose = { cx: this.c0x, cy: this.c0y, s: 1, th: 0 };
    this.M = identity();
    this.predStep = identity();
    this.pts = new Float32Array(0);
    this.off = new Float32Array(0);
    this.age = new Uint16Array(0);
    this.n = 0;
    this.vx = 0;
    this.vy = 0;
    this.relVx = 0;
    this.relVy = 0;
    this.relAx = 0;
    this.relAy = 0;
    this.searchCamX = 0;
    this.searchCamY = 0;
    this.lastCam = { dx: 0, dy: 0, conf: 0 };
    this.shake.reset(f);
    this.searching = 0;
    this.unlike = 0;
    this.frameNo = 0;
    this.resetFilters(this.motion);

    const crop = this.makeCrop(f, this.c0x, this.c0y, qSz0);
    const seeds = this.seed(crop, f.mask, this.P.maxPts);
    const real = seeds.length >> 1;
    this.append(seeds);
    if (real < 5 && this.o.kind !== 'frame') {
      // sparse/smooth texture: add a 4×4 lattice inside the ROI (aperture-safe regularized LK + eigenvalue gate filters flat patches)
      const extra: number[] = [];
      const q = this.roi;
      for (let j = 0; j < 4; j++) {
        for (let i = 0; i < 4; i++) {
          const u = 0.22 + 0.186 * i, v = 0.22 + 0.186 * j;
          const tx = q[0] + (q[2] - q[0]) * u, ty = q[1] + (q[3] - q[1]) * u;
          const bx = q[6] + (q[4] - q[6]) * u, by = q[7] + (q[5] - q[7]) * u;
          const px = tx + (bx - tx) * v, py = ty + (by - ty) * v;
          if (this.inside(px, py)) extra.push(px, py);
        }
      }
      this.append(new Float32Array(extra));
    }
    if (this.n < 1) return 'low-detail';
    if (this.o.kind !== 'frame') {
      const t = this.patch(crop, this.roi);
      this.tplInit = t.std > 1.2 ? t.patch.slice() : null;
      this.tplRecent = t.std > 1.2 ? t.patch.slice() : null;
      if (qSz0 <= 96) this.anchor.init(f, this.c0x, this.c0y, this.w0, this.h0);
    }
    this.prevCrop = crop;
    return null;
  }

  private out(state: 0 | 1, conf: number, lost: boolean, points: Float32Array | null): StepOut {
    return { quad: Array.from(this.motion), roi: Array.from(this.roi), conf, state, lost, points };
  }

  /** `step` is the motion since the last good frame; `abs` (when given) the motion since the reference frame. */
  private updateRegion(step: Mat3, abs: Mat3 | null) {
    const o = this.o;
    if (abs) {
      this.M = abs;
      transformQuad(abs, this.ref, this.motion);
    } else {
      this.M = mul(step, this.M);
      transformQuad(step, this.motion, this.motion);
    }
    if (o.kind === 'frame') return;
    if (o.cornerPin && o.shape === 'quad') {
      for (let i = 0; i < 8; i++) this.roi[i] = this.motion[i];
      return;
    }
    const cx = quadCx(this.roi), cy = quadCy(this.roi);
    const nx = applyX(step, cx, cy), ny = applyY(step, cx, cy);
    const loc = localSimilarity(step, cx, cy);
    const s = o.followSize ? loc.scale : 1;
    const th = o.followRotation && o.shape !== 'circle' ? loc.rotation : 0;
    const c = Math.cos(th) * s, sn = Math.sin(th) * s;
    for (let i = 0; i < 4; i++) {
      const dx = this.roi[i * 2] - cx, dy = this.roi[i * 2 + 1] - cy;
      this.roi[i * 2] = nx + dx * c - dy * sn;
      this.roi[i * 2 + 1] = ny + dx * sn + dy * c;
    }
  }

  private shift(dx: number, dy: number) {
    for (let i = 0; i < 4; i++) {
      this.roi[i * 2] += dx;
      this.roi[i * 2 + 1] += dy;
      this.motion[i * 2] += dx;
      this.motion[i * 2 + 1] += dy;
    }
    this.pose.cx += dx;
    this.pose.cy += dy;
    this.M = mul(new Float64Array([1, 0, dx, 0, 1, dy, 0, 0, 1]), this.M);
    this.predStep = identity();
    this.searchCamX = 0;
    this.searchCamY = 0;
    this.resetFilters(this.motion);
  }

  private reset(f: TrackerFrame, crop: CroppedPyr) {
    this.pts = new Float32Array(0);
    this.off = new Float32Array(0);
    this.age = new Uint16Array(0);
    this.n = 0;
    this.predStep = identity();
    this.searchCamX = 0;
    this.searchCamY = 0;
    this.append(this.seed(crop, f.mask, this.P.maxPts));
    this.prevCrop = crop;
  }

  /**
   * Measure the motion from the last good frame to `currCrop`. With `shift`, the search starts displaced by that much.
   */
  private solve(currCrop: CroppedPyr, shift: [number, number] | null) {
    const P = this.P;
    const o = this.o;
    const n = this.n;
    const A = this.prevCrop;
    const B = currCrop;
    this.ensureSolveBufs(n);
    const srcLocal = this.sSrcLocal;
    const guessLocal = this.sGuessLocal;
    const fwdLocal = this.sFwdLocal;
    const backLocal = this.sBackLocal;
    const fwd = this.sFwd;
    const st = this.sSt;
    const st2 = this.sSt2;
    const err = this.sErr;
    const err2 = this.sErr2;
    const status = this.sStatus;
    status.fill(POINT_LOST, 0, n);
    const use = this.sUse;
    const weights = this.sWeights;
    const set = this.sInlierSet;
    let nUse = 0;
    let ok = false;
    let H: Mat3 | null = null;
    let inliers = 0;
    let geo = 0;
    let pose = this.pose;
    let abs: Mat3 | null = null;

    const isFrame = o.kind === 'frame';
    const predDx = shift
      ? shift[0]
      : isFrame
        ? (this.lastCam.conf >= 0.35 ? this.lastCam.dx : this.vx)
        : this.lastCam.dx + this.relVx + 0.5 * this.relAx;
    const predDy = shift
      ? shift[1]
      : isFrame
        ? (this.lastCam.conf >= 0.35 ? this.lastCam.dy : this.vy)
        : this.lastCam.dy + this.relVy + 0.5 * this.relAy;
    const fastShake = Math.hypot(this.lastCam.dx, this.lastCam.dy) > 5 || Math.hypot(predDx, predDy) > 10;
    const loose = o.kind === 'features'
      ? (this.searching > 0 ? 2 : fastShake ? 1.7 : 1)
      : (this.searching > 0 ? 2.1 : fastShake ? 2.0 : 1);
    const useMatPred = !shift && this.searching === 0 && this.frameNo > 1 && this.lastCam.conf < 0.35 && Math.hypot(this.lastCam.dx, this.lastCam.dy) < 2.5;

    if (n > 0) {
      for (let i = 0; i < n; i++) {
        const gx = this.pts[i * 2];
        const gy = this.pts[i * 2 + 1];
        srcLocal[i * 2] = gx - A.ox;
        srcLocal[i * 2 + 1] = gy - A.oy;
        if (useMatPred) {
          guessLocal[i * 2] = applyX(this.predStep, gx, gy) - B.ox;
          guessLocal[i * 2 + 1] = applyY(this.predStep, gx, gy) - B.oy;
        } else {
          guessLocal[i * 2] = gx + predDx - B.ox;
          guessLocal[i * 2 + 1] = gy + predDy - B.oy;
        }
      }

      trackLK(A.pyr, B.pyr, srcLocal, n, fwdLocal, st, err, P.lk, guessLocal);
      trackLK(B.pyr, A.pyr, fwdLocal, n, backLocal, st2, err2, P.lk, srcLocal);
      const fb2 = P.fbMax * P.fbMax * loose * loose;
      for (let i = 0; i < n; i++) {
        if (!st[i] || !st2[i]) continue;
        fwd[i * 2] = fwdLocal[i * 2] + B.ox;
        fwd[i * 2 + 1] = fwdLocal[i * 2 + 1] + B.oy;
        status[i] = POINT_OUTLIER;
        const dx = backLocal[i * 2] - srcLocal[i * 2];
        const dy = backLocal[i * 2 + 1] - srcLocal[i * 2 + 1];
        const d2 = dx * dx + dy * dy;
        if (d2 > fb2 || err[i] > 48) continue;
        const ageBoost = 1 + Math.min(0.6, this.age[i] * 0.04);
        weights[i] = ageBoost / (1 + err[i] * 0.1 + Math.sqrt(d2) * 0.35);
        use[nUse++] = i;
      }
    }

    if (o.kind === 'features') {
      let s = this.pose.s, th = this.pose.th;
      if (nUse >= 2) {
        const ratios = this.sPairRatios;
        const angs = this.sPairAngs;
        let pairCnt = 0;
        const pairs = Math.min(360, (nUse * (nUse - 1)) / 2);
        for (let k = 0; k < pairs; k++) {
          const i = use[Math.floor(this.rand() * nUse)], j = use[Math.floor(this.rand() * nUse)];
          if (i === j) continue;
          const ox = this.off[j * 2] - this.off[i * 2], oy = this.off[j * 2 + 1] - this.off[i * 2 + 1];
          const od = Math.hypot(ox, oy);
          if (od < 4) continue;
          const px = fwd[j * 2] - fwd[i * 2], py = fwd[j * 2 + 1] - fwd[i * 2 + 1];
          ratios[pairCnt] = Math.hypot(px, py) / od;
          angs[pairCnt] = this.pose.th + wrapAngle(Math.atan2(py, px) - Math.atan2(oy, ox) - this.pose.th);
          pairCnt++;
        }
        if (pairCnt >= 3) {
          s = median(ratios, pairCnt);
          th = median(angs, pairCnt);
        }
      }
      if (nUse >= 1 && s > 0.05 && s < 20) {
        const c = Math.cos(th) * s, sn = Math.sin(th) * s;
        const vx = this.sFeatVx, vy = this.sFeatVy;
        for (let k = 0; k < nUse; k++) {
          const i = use[k];
          vx[k] = fwd[i * 2] - (this.off[i * 2] * c - this.off[i * 2 + 1] * sn);
          vy[k] = fwd[i * 2 + 1] - (this.off[i * 2] * sn + this.off[i * 2 + 1] * c);
        }
        const cx = median(vx, nUse), cy = median(vy, nUse);
        const thr = Math.max(fastShake ? 3.8 : 3, (fastShake ? 0.095 : 0.07) * quadSize(this.ref) * s);
        let wSum = 0, sx = 0, sy = 0;
        for (let k = 0; k < nUse; k++) {
          if (Math.hypot(vx[k] - cx, vy[k] - cy) <= thr) {
            const idx = use[k];
            const w = weights[idx];
            status[idx] = POINT_INLIER;
            inliers++;
            wSum += w;
            sx += w * vx[k];
            sy += w * vy[k];
          }
        }
        ok = inliers >= Math.max(nUse >= 4 ? 3 : 1, 0.28 * nUse, 0.16 * n);
        if (ok) {
          pose = { cx: wSum > 1e-6 ? sx / wSum : cx, cy: wSum > 1e-6 ? sy / wSum : cy, s, th };
          geo = inliers / Math.max(1, nUse);
          if (inliers >= 4) {
            let q = 0;
            for (let k = 0; k < nUse; k++) if (status[use[k]] === POINT_INLIER) set[q++] = use[k];
            const S = fitWeightedSimilarityIRLS(this.off, fwd, weights, set, q, P.thr * 0.85);
            if (S) {
              const ps = Math.hypot(S[0], S[3]);
              if (ps > 0.05 && ps < 20) pose = { cx: S[2], cy: S[5], s: ps, th: this.pose.th + wrapAngle(Math.atan2(S[3], S[0]) - this.pose.th) };
            }
          }
        }
      }
    } else if (nUse >= 1) {
      const start = FALLBACK.indexOf(o.model);
      const prevInv = invert(this.M) ?? identity();
      const rx = quadCx(this.roi), ry = quadCy(this.roi);
      for (let m = start; m < FALLBACK.length; m++) {
        const model = FALLBACK[m];
        if (nUse < NEED[model]) continue;
        let step: Mat3;
        let res;
        if (model === 'translation') {
          const viaSim = nUse >= 6;
          res = ransac(viaSim ? 'similarity' : 'translation', this.pts, fwd, use, nUse, P.thr * loose, ITERS.similarity, this.rand);
          if (!res) continue;
          let q = 0;
          for (let k = 0; k < nUse; k++) if (res.inlier[use[k]]) set[q++] = use[k];
          if (viaSim) {
            const polished = fitWeightedSimilarityIRLS(this.pts, fwd, weights, set, q, P.thr * 0.85) ?? res.H;
            step = new Float64Array([1, 0, applyX(polished, rx, ry) - rx, 0, 1, applyY(polished, rx, ry) - ry, 0, 0, 1]);
          } else {
            step = fitWeightedTranslationIRLS(this.pts, fwd, weights, set, q, P.thr * 0.85) ?? res.H;
          }
          abs = mul(step, this.M);
        } else {
          res = ransac(model, this.off, fwd, use, nUse, P.thr * 1.4 * loose, ITERS[model], this.rand);
          if (!res) continue;
          let q = 0;
          for (let k = 0; k < nUse; k++) if (res.inlier[use[k]]) set[q++] = use[k];
          const refined =
            (model === 'similarity'
              ? fitWeightedSimilarityIRLS(this.off, fwd, weights, set, q, P.thr * 0.85)
              : model === 'affine'
                ? fitWeightedAffineIRLS(this.off, fwd, weights, set, q, P.thr * 0.85)
                : fitWeightedHomographyIRLS(this.off, fwd, weights, set, q, P.thr * 0.9)) ?? res.H;
          abs = refined;
          step = mul(refined, prevInv);
        }
        const highConsensus = fastShake && res.count >= Math.max(6, Math.ceil(0.55 * nUse));
        const enough = res.count >= Math.min(NEED[model], nUse) && res.count >= 0.26 * nUse && (o.kind === 'frame' ? res.count >= 6 : highConsensus || res.count >= 0.16 * n);
        const loc = localSimilarity(step, rx, ry);
        if (!enough || loc.scale < 0.6 || loc.scale > 1.65 || !Number.isFinite(applyX(step, rx, ry))) {
          abs = null;
          continue;
        }
        H = step;
        inliers = res.count;
        for (let k = 0; k < nUse; k++) if (res.inlier[use[k]]) status[use[k]] = POINT_INLIER;
        geo = res.count / nUse;
        ok = true;
        if (P.rescue && model !== 'translation') {
          let cnt = 0;
          for (let i = 0; i < n && cnt < 72; i++) if (status[i] !== POINT_INLIER) set[cnt++] = i;
          if (cnt) {
            for (let k = 0; k < cnt; k++) {
              const i = set[k];
              this.rSrc[k * 2] = this.pts[i * 2] - A.ox;
              this.rSrc[k * 2 + 1] = this.pts[i * 2 + 1] - A.oy;
              this.rGuess[k * 2] = applyX(abs, this.off[i * 2], this.off[i * 2 + 1]) - B.ox;
              this.rGuess[k * 2 + 1] = applyY(abs, this.off[i * 2], this.off[i * 2 + 1]) - B.oy;
            }
            trackLK([A.pyr[0]], [B.pyr[0]], this.rSrc, cnt, this.rOut, this.rSt, this.rErr, { ...P.lk, iterations: 8 }, this.rGuess);
            for (let k = 0; k < cnt; k++) {
              if (!this.rSt[k] || this.rErr[k] > 28) continue;
              if (Math.hypot(this.rOut[k * 2] - this.rGuess[k * 2], this.rOut[k * 2 + 1] - this.rGuess[k * 2 + 1]) > P.thr * 0.9) continue;
              const i = set[k];
              fwd[i * 2] = this.rOut[k * 2] + B.ox;
              fwd[i * 2 + 1] = this.rOut[k * 2 + 1] + B.oy;
              status[i] = POINT_RESCUED;
            }
          }
        }
        break;
      }

      if (!ok && nUse >= 2) {
        const dxs = this.sDxs;
        const dys = this.sDys;
        for (let k = 0; k < nUse; k++) {
          const i = use[k] * 2;
          dxs[k] = fwd[i] - this.pts[i];
          dys[k] = fwd[i + 1] - this.pts[i + 1];
        }
        const mx = median(dxs, nUse);
        const my = median(dys, nUse);
        const devs = this.sDevs;
        for (let k = 0; k < nUse; k++) devs[k] = Math.hypot(dxs[k] - mx, dys[k] - my);
        const mad = median(devs, nUse);
        const gate = Math.max(P.thr * 1.4 * loose, mad * 2.6 + 0.8);
        let q = 0;
        for (let k = 0; k < nUse; k++) {
          if (devs[k] <= gate) set[q++] = use[k];
        }
        if (q >= Math.max(nUse >= 3 ? 2 : 1, Math.ceil(0.28 * nUse)) && (q >= Math.ceil(0.15 * n) || (fastShake && q >= Math.max(5, Math.ceil(0.55 * nUse))))) {
          const stp = fitWeightedTranslationIRLS(this.pts, fwd, weights, set, q, P.thr * 0.85);
          if (stp && Number.isFinite(applyX(stp, rx, ry))) {
            H = stp;
            abs = mul(stp, this.M);
            inliers = q;
            for (let k = 0; k < q; k++) status[set[k]] = POINT_INLIER;
            geo = q / nUse;
            ok = true;
          }
        }
      }
    }

    const points = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const moved = status[i] !== POINT_LOST;
      points[i * 3] = moved ? fwd[i * 2] : this.pts[i * 2];
      points[i * 3 + 1] = moved ? fwd[i * 2 + 1] : this.pts[i * 2 + 1];
      points[i * 3 + 2] = status[i];
    }
    return { ok, H, abs, pose, fwd, status, inliers, geo, points };
  }

  /** Commit a successful measurement: move the region, keep the surviving points, top the set back up. */
  private accept(f: TrackerFrame, currCrop: CroppedPyr, m: ReturnType<PointTracker['solve']>) {
    const o = this.o;
    const P = this.P;
    const prevRawCx = this.rawCx;
    const prevRawCy = this.rawCy;
    const prevPose = this.pose;
    const wasSearching = this.searching > 0;

    const qSz = Math.max(8, quadSize(this.motion));
    const ffVx = o.kind === 'frame' ? this.vx : this.lastCam.dx + this.relVx + 0.5 * this.relAx;
    const ffVy = o.kind === 'frame' ? this.vy : this.lastCam.dy + this.relVy + 0.5 * this.relAy;

    if (o.kind === 'features') {
      this.pose = m.pose;
      let { cx: rawCx, cy: rawCy } = m.pose;
      const { s: rawS, th: rawTh } = m.pose;
      if (!wasSearching && this.anchor.ready && Math.abs(rawTh) < 0.25 && rawS >= 0.82 && rawS <= 1.22) {
        const hit = this.anchor.locate(f, rawCx, rawCy, this.w0, this.h0, Math.max(4.5, Math.min(10, qSz * 0.42)), false);
        if (hit && hit.zncc >= 0.80 && hit.margin >= (hit.zncc >= 0.88 ? 0.035 : 0.06) && Math.hypot(hit.dx, hit.dy) <= Math.max(2.0, qSz * 0.16)) {
          const ax = rawCx + hit.dx;
          const ay = rawCy + hit.dy;
          if (this.anchor.roundTrip(f, prevRawCx, prevRawCy, ax, ay, this.w0, this.h0, 6) <= Math.max(1.1, qSz * 0.06)) {
            rawCx = ax;
            rawCy = ay;
            this.pose.cx = ax;
            this.pose.cy = ay;
          }
        }
      }
      this.rawCx = rawCx;
      this.rawCy = rawCy;

      const abrupt = !wasSearching && Math.hypot(rawCx - prevRawCx - ffVx, rawCy - prevRawCy - ffVy) > Math.max(4.5, qSz * 0.22);
      const cx = wasSearching || abrupt ? rawCx : this.fCx.filter(rawCx, 30, ffVx);
      const cy = wasSearching || abrupt ? rawCy : this.fCy.filter(rawCy, 30, ffVy);
      const s = wasSearching ? rawS : Math.exp(this.fLogS.filter(Math.log(Math.max(0.05, rawS))));
      const unwrappedTh = this.lastRawTh + wrapAngle(rawTh - this.lastRawTh);
      this.lastRawTh = unwrappedTh;
      const th = wasSearching ? unwrappedTh : this.fTh.filter(unwrappedTh);
      if (wasSearching || abrupt) {
        this.fCx.reset(cx);
        this.fCy.reset(cy);
        if (wasSearching) {
          this.fLogS.reset(Math.log(Math.max(0.05, rawS)));
          this.fTh.reset(unwrappedTh);
        }
      }

      const mc = Math.cos(th) * s, ms = Math.sin(th) * s;
      const rs = o.followSize ? s : 1;
      const rth = o.followRotation && o.shape !== 'circle' ? th : 0;
      const rc = Math.cos(rth) * rs, rsn = Math.sin(rth) * rs;
      for (let i = 0; i < 4; i++) {
        const dx = this.ref[i * 2] - this.c0x, dy = this.ref[i * 2 + 1] - this.c0y;
        this.motion[i * 2] = cx + dx * mc - dy * ms;
        this.motion[i * 2 + 1] = cy + dx * ms + dy * mc;
        this.roi[i * 2] = cx + dx * rc - dy * rsn;
        this.roi[i * 2 + 1] = cy + dx * rsn + dy * rc;
      }

      if (wasSearching) {
        this.predStep = identity();
      } else {
        const dS = Math.min(1.14, Math.max(0.88, rawS / Math.max(1e-3, prevPose.s)));
        const dTh = Math.min(0.35, Math.max(-0.35, wrapAngle(rawTh - prevPose.th)));
        const sc = Math.cos(dTh) * dS;
        const ss = Math.sin(dTh) * dS;
        const stepM = new Float64Array([
          sc, -ss, rawCx - (sc * prevRawCx - ss * prevRawCy),
          ss, sc, rawCy - (ss * prevRawCx + sc * prevRawCy),
          0, 0, 1,
        ]);
        for (let i = 0; i < 9; i++) this.predStep[i] = this.predStep[i] * 0.4 + stepM[i] * 0.6;
        this.predStep[6] = 0;
        this.predStep[7] = 0;
        this.predStep[8] = 1;
      }
    } else if (m.H) {
      const oldRoiCx = quadCx(this.roi);
      const oldRoiCy = quadCy(this.roi);
      this.updateRegion(m.H, m.abs);
      let rawCx = quadCx(this.motion);
      let rawCy = quadCy(this.motion);
      const rawSPre = quadSize(this.motion) / quadSize(this.ref);
      const rawThPre = wrapAngle(quadAngle(this.motion) - quadAngle(this.ref));
      if (!wasSearching && o.kind !== 'frame' && !o.cornerPin && this.anchor.ready && Math.abs(rawThPre) < 0.25 && rawSPre >= 0.82 && rawSPre <= 1.22) {
        const hit = this.anchor.locate(f, rawCx, rawCy, this.w0, this.h0, Math.max(4.5, Math.min(10, qSz * 0.42)), false);
        if (hit && hit.zncc >= 0.80 && hit.margin >= (hit.zncc >= 0.88 ? 0.035 : 0.06) && Math.hypot(hit.dx, hit.dy) <= Math.max(2.0, qSz * 0.16)) {
          const ax = rawCx + hit.dx;
          const ay = rawCy + hit.dy;
          if (this.anchor.roundTrip(f, prevRawCx, prevRawCy, ax, ay, this.w0, this.h0, 6) <= Math.max(1.1, qSz * 0.06)) {
            for (let i = 0; i < 4; i++) {
              this.motion[i * 2] += hit.dx;
              this.motion[i * 2 + 1] += hit.dy;
              this.roi[i * 2] += hit.dx;
              this.roi[i * 2 + 1] += hit.dy;
            }
            this.M = mul(new Float64Array([1, 0, hit.dx, 0, 1, hit.dy, 0, 0, 1]), this.M);
            rawCx = ax;
            rawCy = ay;
          }
        }
      }
      this.rawCx = rawCx;
      this.rawCy = rawCy;

      const abrupt = !wasSearching && Math.hypot(this.rawCx - prevRawCx - ffVx, this.rawCy - prevRawCy - ffVy) > Math.max(4.5, qSz * 0.22);
      if (wasSearching) {
        this.resetFilters(this.motion);
        this.predStep = identity();
      } else {
        const stepLoc = localSimilarity(m.H, this.rawCx, this.rawCy);
        if (stepLoc.scale >= 0.85 && stepLoc.scale <= 1.18 && Number.isFinite(m.H[2]) && Number.isFinite(m.H[5])) {
          for (let i = 0; i < 8; i++) this.predStep[i] = this.predStep[i] * 0.4 + m.H[i] * 0.6;
          this.predStep[6] *= 0.6;
          this.predStep[7] *= 0.6;
          this.predStep[8] = 1;
        } else {
          const dvx = this.vx * 0.4 + (this.rawCx - prevRawCx) * 0.6;
          const dvy = this.vy * 0.4 + (this.rawCy - prevRawCy) * 0.6;
          this.predStep = new Float64Array([1, 0, dvx, 0, 1, dvy, 0, 0, 1]);
        }

        if (o.cornerPin || o.model === 'affine' || o.model === 'perspective') {
          const rawMx = this.rawCx;
          const rawMy = this.rawCy;
          if (abrupt) {
            for (let i = 0; i < 8; i++) this.fQuad[i].reset(this.motion[i]);
          } else {
            for (let i = 0; i < 8; i++) this.motion[i] = this.fQuad[i].filter(this.motion[i], 30, i % 2 ? ffVy : ffVx);
          }
          if (o.kind !== 'frame') {
            if (o.cornerPin && o.shape === 'quad') {
              for (let i = 0; i < 8; i++) this.roi[i] = this.motion[i];
            } else {
              const smMx = quadCx(this.motion);
              const smMy = quadCy(this.motion);
              const ddx = smMx - rawMx;
              const ddy = smMy - rawMy;
              for (let i = 0; i < 4; i++) {
                this.roi[i * 2] += ddx;
                this.roi[i * 2 + 1] += ddy;
              }
            }
          }
        } else {
          const rawS = rawSPre;
          const rawTh = rawThPre;
          const cx = abrupt ? this.rawCx : this.fCx.filter(this.rawCx, 30, ffVx);
          const cy = abrupt ? this.rawCy : this.fCy.filter(this.rawCy, 30, ffVy);
          if (abrupt) {
            this.fCx.reset(cx);
            this.fCy.reset(cy);
          }
          const s = Math.exp(this.fLogS.filter(Math.log(Math.max(0.05, rawS))));
          const unwrappedTh = this.lastRawTh + wrapAngle(rawTh - this.lastRawTh);
          this.lastRawTh = unwrappedTh;
          const th = this.fTh.filter(unwrappedTh);
          const mc = Math.cos(th) * s, ms = Math.sin(th) * s;
          for (let i = 0; i < 4; i++) {
            const dx = this.ref[i * 2] - this.c0x, dy = this.ref[i * 2 + 1] - this.c0y;
            this.motion[i * 2] = cx + dx * mc - dy * ms;
            this.motion[i * 2 + 1] = cy + dx * ms + dy * mc;
          }
          if (o.kind !== 'frame') {
            const smRoiCx = oldRoiCx + (cx - prevRawCx);
            const smRoiCy = oldRoiCy + (cy - prevRawCy);
            const curRoiCx = quadCx(this.roi);
            const curRoiCy = quadCy(this.roi);
            const ddx = smRoiCx - curRoiCx;
            const ddy = smRoiCy - curRoiCy;
            for (let i = 0; i < 4; i++) {
              this.roi[i * 2] += ddx;
              this.roi[i * 2 + 1] += ddy;
            }
          }
        }
      }
    }

    this.vx = this.vx * 0.4 + (this.rawCx - prevRawCx) * 0.6;
    this.vy = this.vy * 0.4 + (this.rawCy - prevRawCy) * 0.6;
    if (o.kind !== 'frame') {
      const obsRelX = this.rawCx - prevRawCx - this.lastCam.dx;
      const obsRelY = this.rawCy - prevRawCy - this.lastCam.dy;
      const pRelX = this.relVx;
      const pRelY = this.relVy;
      const rAlpha = Math.hypot(obsRelX - pRelX, obsRelY - pRelY) > qSz * 0.22 ? 0.8 : 0.6;
      this.relVx = pRelX * (1 - rAlpha) + obsRelX * rAlpha;
      this.relVy = pRelY * (1 - rAlpha) + obsRelY * rAlpha;
      const aLim = qSz * 0.45;
      this.relAx = Math.max(-aLim, Math.min(aLim, this.relAx * 0.45 + (obsRelX - pRelX) * 0.55));
      this.relAy = Math.max(-aLim, Math.min(aLim, this.relAy * 0.45 + (obsRelY - pRelY) * 0.55));
      if (this.anchor.ready) this.anchor.keepPrev(f);
    }

    let k = 0;
    for (let i = 0; i < this.n; i++) {
      if (m.status[i] !== POINT_INLIER && m.status[i] !== POINT_RESCUED) continue;
      const x = m.fwd[i * 2], y = m.fwd[i * 2 + 1];
      if (o.kind === 'flow' && !this.inside(x, y)) continue;
      this.pts[k * 2] = x;
      this.pts[k * 2 + 1] = y;
      this.off[k * 2] = this.off[i * 2];
      this.off[k * 2 + 1] = this.off[i * 2 + 1];
      this.age[k] = Math.min(60000, this.age[i] + 1);
      k++;
    }
    this.n = k;
    this.prevCrop = currCrop;
    this.searching = 0;
    this.searchCamX = 0;
    this.searchCamY = 0;
    if (k < 0.68 * P.maxPts && (this.frameNo % P.reseedEvery === 0 || k < 0.4 * P.maxPts)) {
      this.append(this.seed(currCrop, f.mask, P.maxPts - k));
    }
  }

  private evalPatchNcc(crop: CroppedPyr, quad: ArrayLike<number>, qSize: number, dx: number, dy: number) {
    const t = this.patch(crop, quad);
    if (!this.tplInit || t.std <= 1.2) return { ncc: 0, ...t };
    const nccInit = correlate(t.patch, this.tplInit);
    const nccRecent = this.tplRecent ? correlate(t.patch, this.tplRecent) : nccInit;
    const tplHalfBlur = this.o.kind === 'features' ? null : blurTemplateAlongMotion(this.tplInit, TPL, dx * 0.5, dy * 0.5, qSize, this.tplBlurTmp2);
    const nccHalfBlur = tplHalfBlur ? correlate(t.patch, tplHalfBlur) : -1;
    const tplBlur = blurTemplateAlongMotion(this.tplInit, TPL, dx, dy, qSize, this.tplBlurTmp);
    const nccBlur = tplBlur ? correlate(t.patch, tplBlur) : -1;
    return { ncc: Math.max(nccInit, nccRecent * 0.94, nccHalfBlur * 0.98, nccBlur * 0.97), ...t };
  }

  step(f: TrackerFrame): StepOut {
    const P = this.P;
    const o = this.o;
    this.frameNo++;
    const cx = quadCx(this.roi), cy = quadCy(this.roi);
    const qSize = quadSize(this.roi);
    const gone = o.kind !== 'frame' && (cx < -0.04 * f.w || cy < -0.04 * f.h || cx > 1.04 * f.w || cy > 1.04 * f.h);

    this.lastCam = o.kind === 'frame' ? this.shake.estimate(f) : this.shake.estimate(f, cx, cy, qSize, qSize);
    if (o.kind !== 'frame' && this.searching > 0) {
      this.searchCamX = Math.max(-f.w * 0.45, Math.min(f.w * 0.45, this.searchCamX + this.lastCam.dx));
      this.searchCamY = Math.max(-f.h * 0.45, Math.min(f.h * 0.45, this.searchCamY + this.lastCam.dy));
    } else {
      this.searchCamX = 0;
      this.searchCamY = 0;
    }
    const relScale = this.searching === 0 ? 1 : this.searching <= 2 ? 0.5 : 0;
    const predDx = o.kind === 'frame'
      ? (this.lastCam.conf >= 0.35 ? this.lastCam.dx : this.vx)
      : this.searching > 0
        ? this.searchCamX + this.relVx * relScale
        : this.lastCam.dx + this.relVx + 0.5 * this.relAx;
    const predDy = o.kind === 'frame'
      ? (this.lastCam.conf >= 0.35 ? this.lastCam.dy : this.vy)
      : this.searching > 0
        ? this.searchCamY + this.relVy * relScale
        : this.lastCam.dy + this.relVy + 0.5 * this.relAy;
    const predSpeed = Math.hypot(predDx, predDy);

    const dynPad = o.kind === 'frame' ? 0 : predSpeed > 6 ? Math.min(130, predSpeed * 0.9 + 14) : 0;
    const searchPad = (this.searching > 0 ? Math.min(Math.max(f.w, f.h) * 0.45, this.searching * 18) : 0) + dynPad;
    const currCrop = this.makeCrop(f, cx + predDx, cy + predDy, qSize, searchPad);

    let m = this.solve(currCrop, this.searching > 0 && o.kind !== 'frame' ? [predDx, predDy] : null);
    let patchEval: ReturnType<PointTracker['evalPatchNcc']> | null = null;
    if (m.ok && this.tplInit && o.kind !== 'frame') {
      const mQuad = m.abs
        ? transformQuad(m.abs, this.ref)
        : o.kind === 'features'
          ? (() => {
              const mc = Math.cos(m.pose.th) * m.pose.s, ms = Math.sin(m.pose.th) * m.pose.s;
              const qTmp = new Float64Array(8);
              for (let i = 0; i < 4; i++) {
                const dx = this.ref[i * 2] - this.c0x, dy = this.ref[i * 2 + 1] - this.c0y;
                qTmp[i * 2] = m.pose.cx + dx * mc - dy * ms;
                qTmp[i * 2 + 1] = m.pose.cy + dx * ms + dy * mc;
              }
              return qTmp;
            })()
          : this.motion;
      patchEval = this.evalPatchNcc(currCrop, mQuad, qSize, predDx, predDy);
    }

    const needsRescue = !m.ok || (patchEval !== null && (patchEval.ncc < 0.34 || (m.geo < 0.46 && patchEval.ncc < 0.50)));
    if (needsRescue && P.recover && this.tplInit && o.kind !== 'frame' && !gone) {
      const tpl = this.tplRecent ?? this.tplInit;
      const t = this.patch(currCrop, this.motion);
      const size = quadSize(t.sq);
      const offPxX = predDx;
      const offPxY = predDy;
      const sc = 1 << t.lvl;
      const bOx = offPxX / sc;
      const bOy = offPxY / sc;
      const qPred = [t.sq[0] + bOx, t.sq[1] + bOy, t.sq[2] + bOx, t.sq[3] + bOy, t.sq[4] + bOx, t.sq[5] + bOy, t.sq[6] + bOx, t.sq[7] + bOy];
      const radius = Math.min(Math.max(currCrop.pyr[t.lvl].w, currCrop.pyr[t.lvl].h) * 0.46, size * (0.95 + 0.1 * this.searching) + 14);
      const isFeat = o.kind === 'features';
      const tplBlur = isFeat
        ? blurTemplateAlongMotion(this.tplInit, TPL, offPxX, offPxY, qSize, this.tplBlurTmp)
        : (blurTemplateAlongMotion(this.tplInit, TPL, offPxX * 0.5, offPxY * 0.5, qSize, this.tplBlurTmp2) ??
           blurTemplateAlongMotion(this.tplInit, TPL, offPxX, offPxY, qSize, this.tplBlurTmp));
      let hit = searchTemplate(currCrop.pyr[t.lvl], qPred, tpl, TPL, radius, Math.max(1.5, size / 12), tplBlur);
      if (hit.score < 0.56 && this.tplInit !== tpl) {
        const hitInit = searchTemplate(currCrop.pyr[t.lvl], qPred, this.tplInit, TPL, radius, Math.max(1.5, size / 12), tplBlur);
        if (hitInit.score > hit.score) hit = hitInit;
      }
      if ((isFeat ? hit.score < 0.46 : !m.ok && hit.score < 0.44 && this.searching <= 4) && Math.hypot(offPxX, offPxY) < 6) {
        const hyp = Math.max(8, qSize * 0.45);
        for (const [hx, hy] of [[hyp, 0], [0, hyp], [hyp * 0.7, hyp * 0.7], [hyp * 0.7, -hyp * 0.7]]) {
          const hBlur = isFeat
            ? blurTemplateAlongMotion(this.tplInit, TPL, hx, hy, qSize, this.tplBlurTmp)
            : blurTemplateAlongMotion(this.tplInit, TPL, hx * 0.5, hy * 0.5, qSize, this.tplBlurTmp2);
          if (!hBlur) continue;
          const hHit = searchTemplate(currCrop.pyr[t.lvl], qPred, this.tplInit, TPL, radius, Math.max(1.5, size / 12), hBlur);
          if (hHit.score > hit.score) hit = hHit;
        }
      }
      const totalDx = offPxX + hit.dx * sc;
      const totalDy = offPxY + hit.dy * sc;
      const curNcc = patchEval ? patchEval.ncc : -1;
      const hitFloor = isFeat ? 0.48 : 0.46;
      if ((!m.ok && hit.score >= hitFloor) || (m.ok && hit.score >= Math.max(0.48, curNcc + (isFeat ? 0.14 : 0.12)))) {
        const again = this.solve(currCrop, [totalDx, totalDy]);
        let tookAgain = false;
        if (again.ok) {
          const aq = again.abs ? transformQuad(again.abs, this.ref) : this.motion;
          const aEval = this.evalPatchNcc(currCrop, aq, qSize, totalDx, totalDy);
          if (isFeat ? (aEval.ncc >= Math.max(curNcc + 0.06, hit.score - 0.14) || (!m.ok && hit.score < 0.56)) : aEval.ncc >= Math.max(0.30, curNcc + 0.06, hit.score - 0.14)) {
            m = again;
            patchEval = aEval;
            tookAgain = true;
          }
        }
        if (!tookAgain && hit.score >= (isFeat ? 0.52 : 0.48)) {
          this.shift(totalDx, totalDy);
          this.reset(f, currCrop);
          this.searching = 0;
          this.unlike = 0;
          this.relVx = this.relVx * 0.4 + (totalDx - this.lastCam.dx) * 0.6;
          this.relVy = this.relVy * 0.4 + (totalDy - this.lastCam.dy) * 0.6;
          return this.out(0, Math.min(1, hit.score * 0.85), false, m.points);
        }
      }
    }

    if (!m.ok) {
      this.searching++;
      this.vx *= 0.5;
      this.vy *= 0.5;
      this.relVx *= 0.4;
      this.relVy *= 0.4;
      this.relAx = 0;
      this.relAy = 0;
      if (o.kind === 'frame') {
        this.reset(f, currCrop);
        return this.out(1, 0, this.searching > P.searchLimit, m.points);
      }
      return this.out(1, 0, gone || this.searching > P.searchLimit, m.points);
    }

    if (patchEval && this.tplInit && o.kind !== 'frame') {
      if (patchEval.ncc < 0.20 || (patchEval.ncc < 0.28 && m.inliers < 8)) {
        this.unlike = patchEval.ncc < 0.14 ? this.unlike + 2 : this.unlike + 1;
        if (P.recover && this.unlike >= 2) {
          this.unlike = 0;
          this.searching = 1;
          this.relVx *= 0.4;
          this.relVy *= 0.4;
          return this.out(1, 0, false, m.points);
        }
      } else {
        this.unlike = 0;
      }
    }

    const wasSearching = this.searching > 0;
    const evalX = patchEval ? quadCx(this.motion) : cx;
    const evalY = patchEval ? quadCy(this.motion) : cy;
    this.accept(f, currCrop, m);
    let conf = Math.min(1, 0.32 + 0.68 * Math.min(1, m.geo * 1.15) * Math.min(1, m.inliers / 10));
    if (this.tplInit && o.kind !== 'frame') {
      const mx = quadCx(this.motion) - cx;
      const my = quadCy(this.motion) - cy;
      const needReEval = !patchEval || wasSearching || Math.hypot(quadCx(this.motion) - evalX, quadCy(this.motion) - evalY) > 1.0;
      const t = needReEval ? this.evalPatchNcc(currCrop, this.motion, qSize, mx, my) : patchEval!;
      if (t.std > 1.2) {
        conf = 0.65 * conf + 0.35 * Math.max(0, t.ncc);
        if (t.ncc < 0.16) this.unlike++;
        else if (t.ncc >= 0.22) this.unlike = 0;
        if (P.recover && this.unlike >= 2) {
          this.unlike = 0;
          this.searching = 1;
          return this.out(1, 0, false, m.points);
        }
        if (conf >= 0.72 && t.ncc >= 0.48 && Math.hypot(mx, my) < qSize * 0.25 && this.tplRecent) {
          let sq = 0;
          for (let i = 0; i < this.tplRecent.length; i++) {
            const v = this.tplRecent[i] * 0.88 + t.patch[i] * 0.12;
            this.tplRecent[i] = v;
            sq += v * v;
          }
          const invN = sq > 1e-6 ? 1 / Math.sqrt(sq) : 1;
          for (let i = 0; i < this.tplRecent.length; i++) this.tplRecent[i] *= invN;
        }
      }
    }
    return this.out(0, conf, gone, m.points);
  }
}

/** Two anchors tracked at once; their baseline carries scale and orientation. */
export class DualTracker {
  private a: PointTracker;
  private b: PointTracker;
  private half = 12;

  constructor(advanced: boolean) {
    const o: PointOptions = { kind: 'flow', model: 'translation', shape: 'rectangle', followSize: false, followRotation: false, cornerPin: false, advanced, mask: 'none' };
    this.a = new PointTracker(o);
    this.b = new PointTracker(o);
  }

  get pyramidLevels() {
    return 0;
  }

  private box(x: number, y: number): number[] {
    const h = this.half;
    return [x - h, y - h, x + h, y - h, x + h, y + h, x - h, y + h];
  }

  /** The quad encodes both anchors: A is the centre of its left edge, B the centre of its right edge. */
  static compose(ax: number, ay: number, bx: number, by: number): number[] {
    const cx = (ax + bx) / 2, cy = (ay + by) / 2;
    const ux = (bx - ax) / 2, uy = (by - ay) / 2;
    const vx = -uy, vy = ux;
    return [cx - ux - vx, cy - uy - vy, cx + ux - vx, cy + uy - vy, cx + ux + vx, cy + uy + vy, cx - ux + vx, cy - uy + vy];
  }

  init(f: TrackerFrame, quad: ArrayLike<number>): string | null {
    const ax = (quad[0] + quad[6]) / 2, ay = (quad[1] + quad[7]) / 2;
    const bx = (quad[2] + quad[4]) / 2, by = (quad[3] + quad[5]) / 2;
    this.half = Math.max(14, Math.min(Math.max(f.w, f.h) * 0.05, Math.hypot(bx - ax, by - ay) * 0.45));
    return this.a.init(f, this.box(ax, ay)) ?? this.b.init(f, this.box(bx, by));
  }

  step(f: TrackerFrame): StepOut {
    const ra = this.a.step(f);
    const rb = this.b.step(f);
    const ax = quadCx(ra.quad), ay = quadCy(ra.quad), bx = quadCx(rb.quad), by = quadCy(rb.quad);
    const quad = DualTracker.compose(ax, ay, bx, by);
    const na = ra.points ? ra.points.length : 0, nb = rb.points ? rb.points.length : 0;
    const points = new Float32Array(na + nb + 6);
    if (ra.points) points.set(ra.points, 0);
    if (rb.points) points.set(rb.points, na);
    points.set([ax, ay, POINT_LANDMARK, bx, by, POINT_LANDMARK], na + nb);
    return { quad, roi: quad, conf: Math.min(ra.conf, rb.conf), state: ra.state || rb.state ? 1 : 0, lost: ra.lost || rb.lost, points };
  }
}
