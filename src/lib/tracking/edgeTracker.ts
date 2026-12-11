// Edge Track: chroma-aware Canny edge detection + collective multi-dot tracking inside the tracking circle.
//
// How it works:
//  1. ROI-local chroma-aware edge detection (3×3 Gaussian denoise → Scharr luminance + opponent-chroma gradients
//     → Canny non-maximum suppression → adaptive hysteresis + soft-ridge fallback) strictly inside the circle.
//  2. Places tracking dots directly along the detected 1px edge ridges, balanced across 8 angular sectors
//     so diverse edge orientations constrain 2D motion + scale + rotation collectively.
//  3. Tracks only a cropped local pyramid around the predicted circle position with velocity warm-start,
//     zero-mean brightness-compensated, aperture-safe regularized Lucas–Kanade + 3×3 neighborhood edge check.
//  4. Combines all edge dots collectively via RANSAC + Huber-weighted IRLS directly against the reference
//     constellation, yielding rock-steady sub-pixel accuracy without cumulative frame-to-frame drift.

import type { TrackMask, TrackMotionModel } from '../../types';
import { AnchorModel } from './anchor';
import { DepthField, circleOf, colorDistance, dotColorAt } from './appearance';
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
  quadAngle,
  quadArea,
  quadCx,
  quadCy,
  quadSize,
  quadTilt,
  ransac,
  transformQuad,
  wrapAngle,
  type Mat3,
} from './math';
import {
  POINT_INLIER,
  POINT_LOST,
  POINT_OUTLIER,
  POINT_RESCUED,
  type MaskImage,
  type StepOut,
  type TrackerFrame,
} from './pointTracker';
import {
  buildPyramid,
  correlate,
  ensureGradients,
  extractPatch,
  searchTemplate,
  trackLK,
  type LKParams,
  type Pyramid,
} from './vision';
import { blurTemplateAlongMotion, CameraShakeEstimator, type ShakeEstimate } from './shake';

export interface EdgeDetectOptions {
  maxDots: number;
  /** 10–100, default 55 */
  sensitivity: number;
  minDist?: number;
  existing?: Float32Array;
  nExisting?: number;
  accept?: (x: number, y: number) => boolean;
  /** when > 0, return up to this many evenly sampled detected edge pixel coordinates [x, y, ...] */
  maxPreviewEdges?: number;
  /** inward shrink fraction so LK windows stay inside the circle (default 0.06) */
  shrink?: number;
  /** optional RGBA buffer for isoluminant chroma edge detection */
  rgba?: Uint8ClampedArray | Uint8Array | null;
  rgbaW?: number;
  cropOx?: number;
  cropOy?: number;
}

export interface EdgeDetectResult {
  /** interleaved x, y coordinates of tracking dots placed along detected edges */
  dots: Float32Array;
  /** interleaved unit gradient normals (nx, ny) for each dot */
  normals: Float32Array;
  /** normalized edge-strength weight for each dot (0.5–1.6) */
  weights: Float32Array;
  /** interleaved x, y coordinates of detected edge pixels for live visual overlay */
  edgePixels: Float32Array;
  /** total count of detected edge pixels inside the circle */
  edgeCount: number;
  /** overall edge contrast quality inside the circle, 0–1 */
  quality: number;
}

const INV256 = 0.00390625;
const INV32 = 0.03125;

export function grayFromRGBACropInto(
  rgba: Uint8ClampedArray | Uint8Array,
  fullW: number,
  ox: number,
  oy: number,
  cw: number,
  ch: number,
  out: Float32Array,
): Float32Array {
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

/** Fast cropped grayscale extraction from an RGBA frame buffer. */
export function grayFromRGBACrop(
  rgba: Uint8ClampedArray | Uint8Array,
  fullW: number,
  ox: number,
  oy: number,
  cw: number,
  ch: number,
): Float32Array {
  return grayFromRGBACropInto(rgba, fullW, ox, oy, cw, ch, new Float32Array(cw * ch));
}

let eSmooth = new Float32Array(0);
let eRgRaw = new Float32Array(0);
let eByRaw = new Float32Array(0);
let eRgBuf = new Float32Array(0);
let eByBuf = new Float32Array(0);
let eGx = new Float32Array(0);
let eGy = new Float32Array(0);
let eMag = new Float32Array(0);
let eInC = new Uint8Array(0);
let eR2 = new Float32Array(0);
let eNms = new Float32Array(0);
let eState = new Uint8Array(0);
let eQueue = new Int32Array(0);
const eHist = new Int32Array(64);
let eAllEdges = new Int32Array(0);
let eGridHead = new Int32Array(0);
let eGridNext = new Int32Array(0);
let eGridX = new Float32Array(0);
let eGridY = new Float32Array(0);
const eCursors = new Int32Array(8);

/**
 * Detect edges strictly inside the tracking circle using a fast chroma-aware Canny pipeline
 * (3×3 Gaussian → Scharr luma+chroma gradients → gradient-normal NMS → adaptive hysteresis + soft fallback)
 * and place well-distributed tracking dots along the detected edges.
 */
export function detectEdgesInCircle(
  gray: Float32Array,
  w: number,
  h: number,
  quad: ArrayLike<number>,
  opts: EdgeDetectOptions,
): EdgeDetectResult {
  const empty: EdgeDetectResult = {
    dots: new Float32Array(0),
    normals: new Float32Array(0),
    weights: new Float32Array(0),
    edgePixels: new Float32Array(0),
    edgeCount: 0,
    quality: 0,
  };
  if (opts.maxDots <= 0 || w < 8 || h < 8) return empty;

  const cx = quadCx(quad);
  const cy = quadCy(quad);
  const qSize = quadSize(quad);

  // Precompute ellipse basis once for O(1) inline testing
  const ex = (quad[2] + quad[4] - quad[0] - quad[6]) * 0.25;
  const ey = (quad[3] + quad[5] - quad[1] - quad[7]) * 0.25;
  const fx = (quad[6] + quad[4] - quad[0] - quad[2]) * 0.25;
  const fy = (quad[7] + quad[5] - quad[1] - quad[3]) * 0.25;
  const eDet = ex * fy - ey * fx;
  if (Math.abs(eDet) < 1e-12) return empty;
  const invEDet = 1 / eDet;

  const minX = Math.min(quad[0], quad[2], quad[4], quad[6]);
  const maxX = Math.max(quad[0], quad[2], quad[4], quad[6]);
  const minY = Math.min(quad[1], quad[3], quad[5], quad[7]);
  const maxY = Math.max(quad[1], quad[3], quad[5], quad[7]);

  const x0 = Math.max(2, Math.floor(minX));
  const y0 = Math.max(2, Math.floor(minY));
  const x1 = Math.min(w - 3, Math.ceil(maxX));
  const y1 = Math.min(h - 3, Math.ceil(maxY));
  const bw = x1 - x0 + 1;
  const bh = y1 - y0 + 1;
  if (bw < 5 || bh < 5) return empty;


  // 1. Fast 3×3 Gaussian smoothing inside ROI (+1px border so gradients stay clean)
  const sw = bw + 2;
  const sh = bh + 2;
  const sLen = sw * sh;
  if (eSmooth.length < sLen) eSmooth = new Float32Array(sLen);
  const smooth = eSmooth.subarray(0, sLen);
  for (let ly = 0; ly < sh; ly++) {
    const gy = y0 - 1 + ly;
    const r0 = (gy - 1) * w;
    const r1 = gy * w;
    const r2 = (gy + 1) * w;
    const dst = ly * sw;
    for (let lx = 0; lx < sw; lx++) {
      const gx = x0 - 1 + lx;
      smooth[dst + lx] =
        (gray[r0 + gx - 1] +
          2 * gray[r0 + gx] +
          gray[r0 + gx + 1] +
          2 * gray[r1 + gx - 1] +
          4 * gray[r1 + gx] +
          2 * gray[r1 + gx + 1] +
          gray[r2 + gx - 1] +
          2 * gray[r2 + gx] +
          gray[r2 + gx + 1]) *
        0.0625;
    }
  }

  // Optional opponent-chroma buffers for isoluminant color edges, 3×3 Gaussian-denoised to suppress 4:2:0 chroma blocking
  const hasRgba = !!opts.rgba && (opts.rgbaW ?? 0) > 0;
  let rgBuf: Float32Array | null = null;
  let byBuf: Float32Array | null = null;
  if (hasRgba) {
    const rgba = opts.rgba!;
    const rw = opts.rgbaW!;
    const ox = opts.cropOx ?? 0;
    const oy = opts.cropOy ?? 0;
    if (eRgRaw.length < sLen) {
      eRgRaw = new Float32Array(sLen);
      eByRaw = new Float32Array(sLen);
      eRgBuf = new Float32Array(sLen);
      eByBuf = new Float32Array(sLen);
    }
    const rgRaw = eRgRaw.subarray(0, sLen);
    const byRaw = eByRaw.subarray(0, sLen);
    for (let ly = 0; ly < sh; ly++) {
      const srcRow = (oy + y0 - 1 + ly) * rw + ox + x0 - 1;
      const dst = ly * sw;
      for (let lx = 0; lx < sw; lx++) {
        const j = (srcRow + lx) * 4;
        const r = rgba[j];
        const g = rgba[j + 1];
        const b = rgba[j + 2];
        rgRaw[dst + lx] = (r - g) * 0.5;
        byRaw[dst + lx] = (2 * b - r - g) * 0.25;
      }
    }
    rgBuf = eRgBuf.subarray(0, sLen);
    byBuf = eByBuf.subarray(0, sLen);
    rgBuf.set(rgRaw);
    byBuf.set(byRaw);
    for (let ly = 1; ly < sh - 1; ly++) {
      const r0 = (ly - 1) * sw;
      const r1 = ly * sw;
      const r2 = (ly + 1) * sw;
      for (let lx = 1; lx < sw - 1; lx++) {
        rgBuf[r1 + lx] =
          (rgRaw[r0 + lx - 1] + 2 * rgRaw[r0 + lx] + rgRaw[r0 + lx + 1] +
            2 * rgRaw[r1 + lx - 1] + 4 * rgRaw[r1 + lx] + 2 * rgRaw[r1 + lx + 1] +
            rgRaw[r2 + lx - 1] + 2 * rgRaw[r2 + lx] + rgRaw[r2 + lx + 1]) * 0.0625;
        byBuf[r1 + lx] =
          (byRaw[r0 + lx - 1] + 2 * byRaw[r0 + lx] + byRaw[r0 + lx + 1] +
            2 * byRaw[r1 + lx - 1] + 4 * byRaw[r1 + lx] + 2 * byRaw[r1 + lx + 1] +
            byRaw[r2 + lx - 1] + 2 * byRaw[r2 + lx] + byRaw[r2 + lx + 1]) * 0.0625;
      }
    }
  }

  // 2. Scharr 3×3 gradients + chroma fusion inside the circle
  const nPix = bw * bh;
  if (eGx.length < nPix) {
    eGx = new Float32Array(nPix);
    eGy = new Float32Array(nPix);
    eMag = new Float32Array(nPix);
    eInC = new Uint8Array(nPix);
    eR2 = new Float32Array(nPix);
    eNms = new Float32Array(nPix);
    eState = new Uint8Array(nPix);
    eQueue = new Int32Array(nPix);
    eAllEdges = new Int32Array(nPix * 2);
  }
  const gxBuf = eGx.subarray(0, nPix);
  const gyBuf = eGy.subarray(0, nPix);
  const magBuf = eMag.subarray(0, nPix);
  const inCircle = eInC.subarray(0, nPix);
  const r2Buf = eR2.subarray(0, nPix);
  inCircle.fill(0);

  const shrink = opts.shrink ?? 0.06;
  const invShrink = shrink > 0 && shrink < 0.45 ? 1 / (1 - shrink) : 1;
  const invShrink2 = invShrink * invShrink;

  for (let ly = 0; ly < bh; ly++) {
    const sy = ly + 1;
    const sRow = sy * sw;
    const oRow = ly * bw;
    const dyc = y0 + ly - cy;
    for (let lx = 0; lx < bw; lx++) {
      const dxc = x0 + lx - cx;
      const u = (dxc * fy - dyc * fx) * invEDet;
      const v = (dyc * ex - dxc * ey) * invEDet;
      const r2 = u * u + v * v;
      if (r2 > 1) continue;

      const sx = lx + 1;
      const idx = oRow + lx;
      const i = sRow + sx;
      const tl = smooth[i - sw - 1];
      const tr = smooth[i - sw + 1];
      const bl = smooth[i + sw - 1];
      const br = smooth[i + sw + 1];
      const gxL = (3 * (tr + br - tl - bl) + 10 * (smooth[i + 1] - smooth[i - 1])) * INV32;
      const gyL = (3 * (bl + br - tl - tr) + 10 * (smooth[i + sw] - smooth[i - sw])) * INV32;
      const lMag = Math.hypot(gxL, gyL);

      let gx = gxL;
      let gy = gyL;
      let mag = lMag;

      if (rgBuf && byBuf) {
        const rgTl = rgBuf[i - sw - 1], rgTr = rgBuf[i - sw + 1], rgBl = rgBuf[i + sw - 1], rgBr = rgBuf[i + sw + 1];
        const rgx = (3 * (rgTr + rgBr - rgTl - rgBl) + 10 * (rgBuf[i + 1] - rgBuf[i - 1])) * INV32;
        const rgy = (3 * (rgBl + rgBr - rgTl - rgTr) + 10 * (rgBuf[i + sw] - rgBuf[i - sw])) * INV32;
        const byTl = byBuf[i - sw - 1], byTr = byBuf[i - sw + 1], byBl = byBuf[i + sw - 1], byBr = byBuf[i + sw + 1];
        const byx = (3 * (byTr + byBr - byTl - byBl) + 10 * (byBuf[i + 1] - byBuf[i - 1])) * INV32;
        const byy = (3 * (byBl + byBr - byTl - byTr) + 10 * (byBuf[i + sw] - byBuf[i - sw])) * INV32;
        const rgMag = Math.hypot(rgx, rgy);
        const byMag = Math.hypot(byx, byy);
        const cMag = rgMag + byMag;
        if (cMag * 0.85 > lMag) {
          if (rgMag >= byMag) {
            gx = rgx;
            gy = rgy;
          } else {
            gx = byx;
            gy = byy;
          }
        }
        mag = Math.max(lMag, cMag * 0.9) + Math.min(lMag, cMag) * 0.25;
      }

      gxBuf[idx] = gx;
      gyBuf[idx] = gy;
      magBuf[idx] = mag;
      r2Buf[idx] = r2;
      inCircle[idx] = r2 * invShrink2 <= 1 ? 2 : 1;
    }
  }

  // 3. Continuous bilinear-interpolated Canny Non-Maximum Suppression along exact gradient normals (smooth 1px curves)
  const nms = eNms.subarray(0, nPix);
  nms.fill(0);
  const HIST_BINS = 64;
  const HIST_MAX = 48;
  const hist = eHist;
  hist.fill(0);
  let maxMag = 0;
  let sumMag = 0;
  let nzCount = 0;

  const sampleMag = (px: number, py: number) => {
    const cxp = px < 0 ? 0 : px > bw - 1 ? bw - 1 : px;
    const cyp = py < 0 ? 0 : py > bh - 1 ? bh - 1 : py;
    const ix = cxp | 0;
    const iy = cyp | 0;
    const ix1 = ix + 1 < bw ? ix + 1 : ix;
    const iy1 = iy + 1 < bh ? iy + 1 : iy;
    const fx = cxp - ix;
    const fy = cyp - iy;
    const r0 = iy * bw;
    const r1 = iy1 * bw;
    return (
      (magBuf[r0 + ix] * (1 - fx) + magBuf[r0 + ix1] * fx) * (1 - fy) +
      (magBuf[r1 + ix] * (1 - fx) + magBuf[r1 + ix1] * fx) * fy
    );
  };

  for (let ly = 1; ly < bh - 1; ly++) {
    const row = ly * bw;
    for (let lx = 1; lx < bw - 1; lx++) {
      const idx = row + lx;
      if (!inCircle[idx]) continue;
      const m = magBuf[idx];
      if (m < 1.0) continue;
      const invM = 1 / m;
      const nx = gxBuf[idx] * invM;
      const ny = gyBuf[idx] * invM;
      const m1 = sampleMag(lx + nx, ly + ny);
      const m2 = sampleMag(lx - nx, ly - ny);
      if (m >= m1 && m >= m2) {
        nms[idx] = m;
        if (m > maxMag) maxMag = m;
        sumMag += m;
        nzCount++;
        const bin = Math.min(HIST_BINS - 1, Math.floor((m / HIST_MAX) * HIST_BINS));
        hist[bin]++;
      }
    }
  }

  if (maxMag < 1.5 || nzCount === 0) return empty;

  // 4. Adaptive histogram-percentile hysteresis thresholding controlled by sensitivity (10..100)
  const sens = Math.min(100, Math.max(10, opts.sensitivity));
  const tNorm = (sens - 10) / 90;
  const targetTop = Math.max(1, Math.floor(nzCount * (0.12 + 0.52 * tNorm)));
  let cum = 0;
  let pThr = maxMag * 0.25;
  for (let b = HIST_BINS - 1; b >= 0; b--) {
    cum += hist[b];
    if (cum >= targetTop) {
      pThr = ((b + 0.5) / HIST_BINS) * HIST_MAX;
      break;
    }
  }
  const meanNms = sumMag / nzCount;
  const peakFrac = 0.44 - 0.34 * tNorm;
  const meanMult = 1.25 - 0.65 * tNorm;
  const highThr = Math.max(2.0, Math.min(maxMag * peakFrac, pThr * 0.72 + meanNms * meanMult + 1.0));
  const lowThr = Math.max(0.95, highThr * 0.4);

  // 0 = none, 1 = weak, 2 = strong edge
  const edgeState = eState.subarray(0, nPix);
  edgeState.fill(0);
  const queue = eQueue.subarray(0, nPix);
  let qHead = 0;
  let qTail = 0;

  for (let ly = 1; ly < bh - 1; ly++) {
    const row = ly * bw;
    for (let lx = 1; lx < bw - 1; lx++) {
      const idx = row + lx;
      const v = nms[idx];
      if (v >= highThr) {
        edgeState[idx] = 2;
        queue[qTail++] = idx;
      } else if (v >= lowThr) {
        edgeState[idx] = 1;
      }
    }
  }

  // 8-connected hysteresis trace
  while (qHead < qTail) {
    const cur = queue[qHead++];
    const lx = cur % bw;
    const ly = (cur - lx) / bw;
    for (let dy = -1; dy <= 1; dy++) {
      const ny = ly + dy;
      if (ny < 1 || ny >= bh - 1) continue;
      const nRow = ny * bw;
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        const nx = lx + dx;
        if (nx < 1 || nx >= bw - 1) continue;
        const nIdx = nRow + nx;
        if (edgeState[nIdx] === 1) {
          edgeState[nIdx] = 2;
          queue[qTail++] = nIdx;
        }
      }
    }
  }

  // Soft-edge fallback: if strict hysteresis produced too few edges on a soft/blurry region, promote strongest weak ridges
  if (qTail < Math.max(8, Math.floor(opts.maxDots * 0.5))) {
    for (let ly = 1; ly < bh - 1; ly++) {
      const row = ly * bw;
      for (let lx = 1; lx < bw - 1; lx++) {
        const idx = row + lx;
        if (edgeState[idx] === 1 && nms[idx] >= lowThr * 1.1) edgeState[idx] = 2;
      }
    }
  }

  // Collect all strong edge pixels + score each candidate for dot placement
  let edgeCount = 0;
  const allEdges = eAllEdges;
  const sectors: { idx: number; x: number; y: number; score: number; mag: number; cornerBoost: number }[][] = [[], [], [], [], [], [], [], []];

  for (let ly = 1; ly < bh - 1; ly++) {
    const row = ly * bw;
    const py = y0 + ly;
    for (let lx = 1; lx < bw - 1; lx++) {
      const idx = row + lx;
      if (edgeState[idx] !== 2) continue;
      const px = x0 + lx;
      allEdges[edgeCount * 2] = px;
      allEdges[edgeCount * 2 + 1] = py;
      edgeCount++;

      // Slight inward margin for tracking dots so LK patches stay on the target
      if (inCircle[idx] !== 2) continue;
      if (opts.accept && !opts.accept(px, py)) continue;

      let sxx = 0;
      let sxy = 0;
      let syy = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const rr = (ly + dy) * bw + lx;
        for (let dx = -1; dx <= 1; dx++) {
          const g1 = gxBuf[rr + dx];
          const g2 = gyBuf[rr + dx];
          sxx += g1 * g1;
          sxy += g1 * g2;
          syy += g2 * g2;
        }
      }
      const trace = sxx + syy;
      const diff = Math.sqrt((sxx - syy) * (sxx - syy) + 4 * sxy * sxy);
      const lambdaMax = (trace + diff) * 0.5;
      const lambdaMin = Math.max(0, (trace - diff) * 0.5);
      const coherence = (lambdaMax - lambdaMin) / (lambdaMax + lambdaMin + 1e-6);
      const mag = magBuf[idx];
      const sqrtLam = Math.sqrt(lambdaMin);
      const isoRatio = Math.min(1.5, sqrtLam / Math.max(1, mag));
      const structureFactor = 0.72 + 0.28 * Math.max(coherence, Math.min(1, isoRatio));
      const radial = Math.exp(-1.1 * r2Buf[idx]);
      const score = mag * (1 + 0.55 * sqrtLam) * structureFactor * radial;
      const cornerBoost = (0.8 + 0.25 * Math.min(2, sqrtLam / Math.max(1, mag))) * (0.88 + 0.12 * coherence);

      const ang = Math.atan2(py - cy, px - cx);
      const sec = ((Math.floor(((ang + Math.PI) / (2 * Math.PI)) * 8) % 8) + 8) & 7;
      sectors[sec].push({ idx, x: px, y: py, score, mag, cornerBoost });
    }
  }

  if (edgeCount === 0) return empty;

  let edgePixels = new Float32Array(0);
  if (opts.maxPreviewEdges && opts.maxPreviewEdges > 0) {
    const stride = Math.max(1, Math.ceil(edgeCount / opts.maxPreviewEdges));
    const sampled: number[] = [];
    for (let i = 0; i < edgeCount; i += stride) {
      sampled.push(allEdges[i * 2], allEdges[i * 2 + 1]);
    }
    edgePixels = new Float32Array(sampled);
  }

  // 5. Sector-balanced spatial NMS dot placement using flat zero-GC linked-list grid
  for (let s = 0; s < 8; s++) {
    if (sectors[s].length > 1) sectors[s].sort((a, b) => b.score - a.score);
  }

  const circlePerimeter = Math.PI * qSize;
  const minFloor = Math.max(1.8, Math.min(3.2, qSize * 0.12));
  const autoMinDist = Math.max(minFloor, Math.min(20, (circlePerimeter / Math.max(8, opts.maxDots)) * 0.7));
  const minDist = opts.minDist ?? autoMinDist;
  const d2Min = minDist * minDist;
  const cell = Math.max(1, minDist);
  const gOx = x0 - cell;
  const gOy = y0 - cell;
  const gw = Math.ceil((x1 - x0 + 1) / cell) + 3;
  const gh = Math.ceil((y1 - y0 + 1) / cell) + 3;
  const gLen = gw * gh;
  const ne = opts.existing ? (opts.nExisting ?? (opts.existing.length >> 1)) : 0;
  const maxNodes = ne + opts.maxDots;
  if (eGridHead.length < gLen) eGridHead = new Int32Array(gLen);
  const head = eGridHead.subarray(0, gLen);
  head.fill(-1);
  if (eGridNext.length < maxNodes) {
    eGridNext = new Int32Array(maxNodes);
    eGridX = new Float32Array(maxNodes);
    eGridY = new Float32Array(maxNodes);
  }
  const next = eGridNext.subarray(0, maxNodes);
  const gxNode = eGridX.subarray(0, maxNodes);
  const gyNode = eGridY.subarray(0, maxNodes);
  let nodeCount = 0;

  const put = (x: number, y: number) => {
    if (nodeCount >= maxNodes) return;
    const gxi = Math.floor((x - gOx) / cell);
    const gyi = Math.floor((y - gOy) / cell);
    if (gxi < 0 || gxi >= gw || gyi < 0 || gyi >= gh) return;
    const key = gyi * gw + gxi;
    const id = nodeCount++;
    gxNode[id] = x;
    gyNode[id] = y;
    next[id] = head[key];
    head[key] = id;
  };

  const isFree = (x: number, y: number) => {
    const gx = Math.floor((x - gOx) / cell);
    const gy = Math.floor((y - gOy) / cell);
    const y0g = Math.max(0, gy - 1);
    const y1g = Math.min(gh - 1, gy + 1);
    const x0g = Math.max(0, gx - 1);
    const x1g = Math.min(gw - 1, gx + 1);
    for (let yy = y0g; yy <= y1g; yy++) {
      for (let xx = x0g; xx <= x1g; xx++) {
        let id = head[yy * gw + xx];
        while (id !== -1) {
          const dx = gxNode[id] - x;
          const dy = gyNode[id] - y;
          if (dx * dx + dy * dy < d2Min) return false;
          id = next[id];
        }
      }
    }
    return true;
  };

  if (opts.existing) {
    for (let k = 0; k < ne; k++) put(opts.existing[k * 2], opts.existing[k * 2 + 1]);
  }

  const pickedDots: number[] = [];
  const pickedNormals: number[] = [];
  const pickedMags: number[] = [];
  const pickedBoost: number[] = [];
  const cursors = eCursors;
  cursors.fill(0);

  let progressed = true;
  while (pickedMags.length < opts.maxDots && progressed) {
    progressed = false;
    for (let s = 0; s < 8 && pickedMags.length < opts.maxDots; s++) {
      const list = sectors[s];
      while (cursors[s] < list.length) {
        const cand = list[cursors[s]++];
        if (!isFree(cand.x, cand.y)) continue;
        put(cand.x, cand.y);
        pickedDots.push(cand.x, cand.y);
        const invM = cand.mag > 1e-6 ? 1 / cand.mag : 0;
        pickedNormals.push(gxBuf[cand.idx] * invM, gyBuf[cand.idx] * invM);
        pickedMags.push(cand.mag);
        pickedBoost.push(cand.cornerBoost);
        progressed = true;
        break;
      }
    }
  }

  const count = pickedMags.length;
  const weights = new Float32Array(count);
  if (count > 0) {
    let meanW = 0;
    for (let i = 0; i < count; i++) meanW += pickedMags[i];
    meanW = Math.max(1e-6, meanW / count);
    for (let i = 0; i < count; i++) {
      weights[i] = Math.min(1.8, Math.max(0.45, (pickedMags[i] / meanW) * pickedBoost[i]));
    }
  }

  const dotCoverage = Math.min(1, count / Math.max(6, Math.min(opts.maxDots, 16)));
  const contrastScore = Math.min(1, maxMag / 24);
  const quality = dotCoverage * (0.35 + 0.65 * contrastScore);

  return {
    dots: new Float32Array(pickedDots),
    normals: new Float32Array(pickedNormals),
    weights,
    edgePixels,
    edgeCount,
    quality,
  };
}

// ───────────────────────────── EdgeTracker worker engine ─────────────────────────────

export interface EdgeTrackerOptions {
  model: TrackMotionModel;
  followSize: boolean;
  sensitivity: number;
  maxDots: number;
  mask: TrackMask;
  /** Strong tracker: weigh every dot by how well its colour and depth still match what it was seeded on */
  strong?: boolean;
}

interface CroppedPyr {
  ox: number;
  oy: number;
  w: number;
  h: number;
  pyr: Pyramid;
}

const TPL_SIZE = 20;
const ET_FALLBACK: TrackMotionModel[] = ['perspective', 'affine', 'similarity', 'translation'];
const ET_NEED: Record<TrackMotionModel, number> = { perspective: 12, affine: 7, similarity: 3, translation: 1 };
const ET_ITERS: Record<TrackMotionModel, number> = { perspective: 180, affine: 100, similarity: 90, translation: 30 };

export class EdgeTracker {
  private o: EdgeTrackerOptions;
  private prevCrop!: CroppedPyr;
  private frameW = 0;
  private frameH = 0;
  private pts = new Float32Array(0);
  /** Reference-frame coordinates of each edge dot (absolute pose → zero cumulative drift) */
  private off = new Float32Array(0);
  /** Reference unit gradient normals of each edge dot */
  private normals = new Float32Array(0);
  /** Edge-strength weights for collective IRLS voting */
  private weights = new Float32Array(0);
  /** Surviving frame count for each dot */
  private age = new Uint16Array(0);
  /** Strong tracker: colour each dot was seeded on (r, g, b) */
  private dotRef = new Float32Array(0);
  /** Strong tracker: depth cue each dot was seeded on */
  private dotDepth = new Float32Array(0);
  /** Strong tracker: depth cue of the current frame, built for the tracking circle only */
  private depthField: DepthField | null = null;
  private sColor = new Float32Array(3);
  private strong = false;
  /** RGBA of the frame being processed (Strong tracker reads dot colours from it) */
  private rgba: Uint8ClampedArray | null = null;
  private cap = 0;
  private n = 0;
  /** Reference frame → current frame transform */
  private M: Mat3 = identity();
  /** Smoothed frame-to-frame transform for rotation/scale-aware LK warm-start */
  private predStep: Mat3 = identity();
  private ref = new Float64Array(8);
  private motion = new Float64Array(8);
  private roi = new Float64Array(8);
  /** Smoothed collective velocity (px/frame) for warm-starting LK */
  private vx = 0;
  private vy = 0;
  /** World-relative velocity & acceleration (camera shake separated cleanly) */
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
  private tplBlurTmp = new Float32Array(TPL_SIZE * TPL_SIZE);
  private coarseScanBuf = new Float32Array(0);
  private lastNccScore = 1;
  private searching = 0;
  private unlike = 0;
  private frameNo = 0;
  private lk!: LKParams;
  private fbMax = 1.4;
  private thr = 1.8;
  private rand = mulberry32(0xed6e7ac);
  private c0x = 0;
  private c0y = 0;
  private w0 = 0;
  private h0 = 0;
  private rawCx = 0;
  private rawCy = 0;
  private lastRawTh = 0;
  private fCx = new OneEuro(3.4, 0.78, 9.0);
  private fCy = new OneEuro(3.4, 0.78, 9.0);
  private fLogS = new OneEuro(1.5, 0.10, 5.0);
  private fTh = new OneEuro(1.6, 0.12, 5.0);
  private fQuad = Array.from({ length: 8 }, () => new OneEuro(3.4, 0.78, 9.0));
  private fYaw = new OneEuro(1.4, 0.10, 4.0);
  private fPitch = new OneEuro(1.4, 0.10, 4.0);
  private curYaw = 0;
  private curPitch = 0;
  private pTiltQ = new Float64Array(8);
  private sCap = 0;
  private sSrcLocal = new Float32Array(0);
  private sGuessLocal = new Float32Array(0);
  private sFwdLocal = new Float32Array(0);
  private sBackLocal = new Float32Array(0);
  private sSt = new Uint8Array(0);
  private sSt2 = new Uint8Array(0);
  private sErr = new Float32Array(0);
  private sErr2 = new Float32Array(0);
  private sStatus = new Uint8Array(0);
  private sFwdGlobal = new Float32Array(0);
  private sUse = new Int32Array(0);
  private sWeights = new Float32Array(0);
  private sInlierSet = new Int32Array(0);
  private sDxs = new Float64Array(0);
  private sDys = new Float64Array(0);
  private sDevs = new Float64Array(0);
  private sSeedExisting = new Float32Array(0);
  private pLocalQ = new Float64Array(8);
  private pSq = new Float64Array(8);
  private pScratch = new Float32Array(TPL_SIZE * TPL_SIZE);
  private rSrc = new Float32Array(28 * 2);
  private rGuess = new Float32Array(28 * 2);
  private rOut = new Float32Array(28 * 2);
  private rSt = new Uint8Array(28);
  private rErr = new Float32Array(28);
  private cropBufA = new Float32Array(0);
  private cropBufB = new Float32Array(0);
  private cropToggle = false;

  constructor(o: EdgeTrackerOptions) {
    this.o = o;
    this.strong = !!o.strong;
  }

  /** Strong tracker: how well a dot at (x, y) still matches the colour and depth it was seeded on (0.3–1). */
  private appearanceWeight(x: number, y: number, i: number): number {
    const rgba = this.rgba;
    const hasCol = !!rgba && this.dotRef.length >= (i + 1) * 3;
    const hasDep = !!this.depthField && this.dotDepth.length > i;
    if (!hasCol && !hasDep) return 1;
    let col = 1;
    if (hasCol) {
      const c = dotColorAt(rgba!, this.frameW, this.frameH, x, y, this.sColor, 2);
      const cd = colorDistance(c, [this.dotRef[i * 3], this.dotRef[i * 3 + 1], this.dotRef[i * 3 + 2]]);
      col = 1 - Math.min(1, cd / 0.55);
    }
    let dep = 1;
    if (hasDep) {
      const d = this.depthField!.at(x, y);
      const r = this.dotDepth[i];
      if (d > 1e-3 || r > 1e-3) dep = 1 - Math.min(1, Math.abs(Math.log((d + 0.5) / (r + 0.5))) / 1.2);
    }
    if (hasCol && hasDep) return 0.3 + 0.7 * (0.6 * col + 0.4 * dep);
    return 0.3 + 0.7 * (hasCol ? col : dep);
  }

  private ensureSolveBufs(n: number) {
    if (n <= this.sCap) return;
    const cap = Math.max(n, 128);
    this.sCap = cap;
    this.sSrcLocal = new Float32Array(cap * 2);
    this.sGuessLocal = new Float32Array(cap * 2);
    this.sFwdLocal = new Float32Array(cap * 2);
    this.sBackLocal = new Float32Array(cap * 2);
    this.sSt = new Uint8Array(cap);
    this.sSt2 = new Uint8Array(cap);
    this.sErr = new Float32Array(cap);
    this.sErr2 = new Float32Array(cap);
    this.sStatus = new Uint8Array(cap);
    this.sFwdGlobal = new Float32Array(cap * 2);
    this.sUse = new Int32Array(cap);
    this.sWeights = new Float32Array(cap);
    this.sInlierSet = new Int32Array(cap);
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
    this.curYaw = 0;
    this.curPitch = 0;
    this.fYaw.reset(0);
    this.fPitch.reset(0);
  }

  /** Worker skips full-frame pyramid construction; EdgeTracker builds only a tiny local ROI crop pyramid! */
  get pyramidLevels() {
    return 0;
  }

  /** Strong tracker: tell the dots which way the target is moving, so the next crop and the LK warm start follow it. */
  hint(vx: number, vy: number) {
    this.vx = vx;
    this.vy = vy;
    this.relVx = vx - this.lastCam.dx;
    this.relVy = vy - this.lastCam.dy;
  }

  get lastNcc(): number {
    return this.lastNccScore;
  }

  get lastCamShift(): ShakeEstimate {
    return this.lastCam;
  }

  get lastDepth(): DepthField | null {
    return this.depthField;
  }

  /** Initial edge dots in frame pixel coords [x, y, status, ...] for immediate frame-0 feedback. */
  initialPoints(): Float32Array {
    const out = new Float32Array(this.n * 3);
    for (let i = 0; i < this.n; i++) {
      out[i * 3] = this.pts[i * 2];
      out[i * 3 + 1] = this.pts[i * 2 + 1];
      out[i * 3 + 2] = POINT_INLIER;
    }
    return out;
  }

  private maskOk(mask: MaskImage | null, x: number, y: number): boolean {
    if (!mask || this.o.mask === 'none') return true;
    const mx = Math.min(mask.w - 1, Math.max(0, Math.floor((x / this.frameW) * mask.w)));
    const my = Math.min(mask.h - 1, Math.max(0, Math.floor((y / this.frameH) * mask.h)));
    const v = mask.data[my * mask.w + mx];
    return this.o.mask === 'subject' ? v > 128 : v < 96;
  }

  /** Extract a fast local pyramid covering only the tracking circle plus a generous motion margin. */
  private makeCrop(f: TrackerFrame, cx: number, cy: number, qSize: number, extraMargin = 0): CroppedPyr {
    const half = Math.ceil(Math.max(qSize * 1.1 + 52, 82) + extraMargin);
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
        : grayFromRGBACropInto(f.rgba!, f.w, ox, oy, cw, ch, out);
    const levels = Math.min(4, Math.max(2, Math.floor(Math.log2(Math.min(cw, ch) / 14))));
    return { ox, oy, w: cw, h: ch, pyr: buildPyramid(gray, cw, ch, levels) };
  }

  private toCropQuad(crop: CroppedPyr, q: ArrayLike<number>): Float64Array {
    const out = this.pLocalQ;
    for (let i = 0; i < 4; i++) {
      out[i * 2] = q[i * 2] - crop.ox;
      out[i * 2 + 1] = q[i * 2 + 1] - crop.oy;
    }
    return out;
  }

  private ensureDotCap(need: number) {
    if (need <= this.cap) return;
    const nextCap = Math.max(need, this.cap ? this.cap * 2 : 64);
    const copy = <T extends Float32Array | Uint16Array>(arr: T, stride: number, next: T): T => {
      if (this.n > 0 && arr.length >= this.n * stride) next.set(arr.subarray(0, this.n * stride));
      return next;
    };
    this.pts = copy(this.pts, 2, new Float32Array(nextCap * 2));
    this.off = copy(this.off, 2, new Float32Array(nextCap * 2));
    this.normals = copy(this.normals, 2, new Float32Array(nextCap * 2));
    this.weights = copy(this.weights, 1, new Float32Array(nextCap));
    this.age = copy(this.age, 1, new Uint16Array(nextCap));
    this.dotRef = copy(this.dotRef, 3, new Float32Array(nextCap * 3));
    this.dotDepth = copy(this.dotDepth, 1, new Float32Array(nextCap));
    this.cap = nextCap;
  }

  private seedEdges(f: TrackerFrame, crop: CroppedPyr, mask: MaskImage | null, maxAdd: number, rgbaOverride?: Uint8ClampedArray | null) {
    if (maxAdd <= 0) return;
    const localQuad = this.toCropQuad(crop, this.roi);
    if (this.sSeedExisting.length < this.n * 2) this.sSeedExisting = new Float32Array(Math.max(this.n * 2, 256));
    const existingLocal = this.sSeedExisting;
    for (let i = 0; i < this.n; i++) {
      existingLocal[i * 2] = this.pts[i * 2] - crop.ox;
      existingLocal[i * 2 + 1] = this.pts[i * 2 + 1] - crop.oy;
    }

    const rgba = rgbaOverride !== undefined ? rgbaOverride : f.rgba;
    const run = (useMask: boolean, sensitivity: number) =>
      detectEdgesInCircle(crop.pyr[0].img, crop.w, crop.h, localQuad, {
        maxDots: maxAdd,
        sensitivity,
        existing: existingLocal,
        nExisting: this.n,
        accept: useMask && mask && this.o.mask !== 'none' ? (lx, ly) => this.maskOk(mask, lx + crop.ox, ly + crop.oy) : undefined,
        shrink: 0.05,
        rgba,
        rgbaW: f.w,
        cropOx: crop.ox,
        cropOy: crop.oy,
      });

    let res = run(true, this.o.sensitivity);
    if ((res.dots.length >> 1) < 4 && mask && this.o.mask !== 'none') {
      const all = run(false, this.o.sensitivity);
      if (all.dots.length > res.dots.length * 2) res = all;
    }

    // Automatically relax sensitivity once on softer/low-contrast areas
    if (this.n === 0 && (res.dots.length >> 1) < 5 && this.o.sensitivity < 92) {
      res = run(false, Math.min(96, this.o.sensitivity + 30));
    }

    const m = res.dots.length >> 1;
    if (!m) return;

    const inv = invert(this.M) ?? identity();
    this.ensureDotCap(this.n + m);

    for (let i = 0; i < m; i++) {
      const gx = res.dots[i * 2] + crop.ox;
      const gy = res.dots[i * 2 + 1] + crop.oy;
      const k = this.n + i;
      this.pts[k * 2] = gx;
      this.pts[k * 2 + 1] = gy;
      this.off[k * 2] = applyX(inv, gx, gy);
      this.off[k * 2 + 1] = applyY(inv, gx, gy);
      this.normals[k * 2] = res.normals[i * 2];
      this.normals[k * 2 + 1] = res.normals[i * 2 + 1];
      this.weights[k] = res.weights[i];
      this.age[k] = 0;
      if (this.strong) {
        if (rgba) {
          const c = dotColorAt(rgba, this.frameW, this.frameH, gx, gy, this.sColor, 2);
          this.dotRef[k * 3] = c[0];
          this.dotRef[k * 3 + 1] = c[1];
          this.dotRef[k * 3 + 2] = c[2];
        }
        this.dotDepth[k] = this.depthField ? this.depthField.at(gx, gy) : 0;
      }
    }

    this.n += m;
  }

  private extractCropPatch(crop: CroppedPyr, q: ArrayLike<number>, out: Float32Array = this.pScratch) {
    const localQ = this.toCropQuad(crop, q);
    const size = quadSize(localQ);
    const lvl = Math.max(0, Math.min(crop.pyr.length - 1, Math.round(Math.log2(Math.max(1, size / 28)))));
    const s = 1 / (1 << lvl);
    const sq = this.pSq;
    for (let i = 0; i < 8; i++) sq[i] = localQ[i] * s;
    const ep = extractPatch(crop.pyr[lvl], sq, TPL_SIZE, out);
    return { patch: ep.patch, std: ep.std, lvl, sq };
  }

  /**
   * Start (or re-start) tracking at `quad`. With `keepTemplates` the reference appearance learned earlier is
   * kept — that is how the Strong tracker re-locks onto a target that came back into the picture.
   */
  init(f: TrackerFrame, quad: ArrayLike<number>, keepTemplates = false): string | null {
    this.frameW = f.w;
    this.frameH = f.h;
    const rgba0 = f.rgba ?? f.ensureRgba?.() ?? null;
    this.rgba = rgba0;
    const k = Math.max(f.w, f.h) / 480;
    const qSize = quadSize(quad);
    const lkRad = qSize < 26 ? 4 : qSize < 46 ? 5 : qSize < 76 ? 6 : 7;
    // Aperture-safe regularized LK tracks BOTH 2D corners AND 1D edge ridges cleanly across lighting shifts
    this.lk = { radius: lkRad, iterations: qSize < 26 ? 12 : 14, epsilon: 0.012, minEigen: 0.35, regularize: 0.45 };
    this.fbMax = 1.3 * Math.max(1, k);
    this.thr = 1.65 * Math.max(1, k);

    for (let i = 0; i < 8; i++) this.ref[i] = this.motion[i] = this.roi[i] = quad[i];
    this.c0x = quadCx(this.ref);
    this.c0y = quadCy(this.ref);
    const xs = [quad[0], quad[2], quad[4], quad[6]];
    const ys = [quad[1], quad[3], quad[5], quad[7]];
    this.w0 = Math.max(6, Math.max(...xs) - Math.min(...xs));
    this.h0 = Math.max(6, Math.max(...ys) - Math.min(...ys));
    this.resetFilters(this.motion);
    this.M = identity();
    this.predStep = identity();
    this.cap = 0;
    this.pts = new Float32Array(0);
    this.off = new Float32Array(0);
    this.normals = new Float32Array(0);
    this.weights = new Float32Array(0);
    this.age = new Uint16Array(0);
    this.dotRef = new Float32Array(0);
    this.dotDepth = new Float32Array(0);
    this.depthField = null;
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
    this.lastNccScore = 1;
    this.searching = 0;
    this.unlike = 0;
    this.frameNo = 0;
    if (!keepTemplates) this.shake.reset(f);

    const cx = quadCx(this.roi);
    const cy = quadCy(this.roi);
    const crop = this.makeCrop(f, cx, cy, qSize);
    if (this.strong) {
      const c = circleOf(this.roi, f.w, f.h);
      if (c) {
        this.depthField =
          f.gray.length >= f.w * f.h
            ? DepthField.buildFromGray(f.gray, f.w, f.h, c)
            : rgba0
              ? DepthField.build(rgba0, f.w, f.h, c)
              : null;
      }
    }

    this.seedEdges(f, crop, f.mask, this.o.maxDots, rgba0);
    if (this.n < 2) return 'low-detail';

    const t = this.extractCropPatch(crop, this.roi);
    if (!keepTemplates || !this.tplInit) {
      this.tplInit = t.std > 1.2 ? t.patch.slice() : null;
      this.tplRecent = this.tplInit ? this.tplInit.slice() : null;
      if (qSize <= 110) this.anchor.init(f, this.c0x, this.c0y, this.w0, this.h0);
    } else {
      // Never overwrite tplRecent with a clipped border / occluded re-init patch
      const matchInit = t.std > 1.2 ? correlate(t.patch, this.tplInit) : -1;
      this.tplRecent = matchInit >= 0.48 ? t.patch.slice() : this.tplInit.slice();
      this.anchor.keepPrev(f);
    }
    this.prevCrop = crop;
    return null;
  }

  private solve(currCrop: CroppedPyr, shift: [number, number] | null) {
    const n = this.n;
    const A = this.prevCrop;
    const B = currCrop;
    this.ensureSolveBufs(n);
    const srcLocal = this.sSrcLocal;
    const guessLocal = this.sGuessLocal;
    const fwdLocal = this.sFwdLocal;
    const backLocal = this.sBackLocal;
    const st = this.sSt;
    const st2 = this.sSt2;
    const err = this.sErr;
    const err2 = this.sErr2;
    const status = this.sStatus;
    status.fill(POINT_LOST, 0, n);
    const fwdGlobal = this.sFwdGlobal;
    const use = this.sUse;
    const weights = this.sWeights;
    const inlierSet = this.sInlierSet;
    let nUse = 0;

    const predDx = shift ? shift[0] : this.lastCam.dx + this.relVx + 0.5 * this.relAx;
    const predDy = shift ? shift[1] : this.lastCam.dy + this.relVy + 0.5 * this.relAy;
    const useMatPred = !shift && this.searching === 0 && this.frameNo > 1 && this.lastCam.conf < 0.35 && Math.hypot(this.lastCam.dx, this.lastCam.dy) < 2.5;
    const rx0 = quadCx(this.motion);
    const ry0 = quadCy(this.motion);
    const matShiftX = useMatPred ? applyX(this.predStep, rx0, ry0) - rx0 : 0;
    const matShiftY = useMatPred ? applyY(this.predStep, rx0, ry0) - ry0 : 0;
    const txAdj = predDx - matShiftX;
    const tyAdj = predDy - matShiftY;

    for (let i = 0; i < n; i++) {
      const gx = this.pts[i * 2];
      const gy = this.pts[i * 2 + 1];
      srcLocal[i * 2] = gx - A.ox;
      srcLocal[i * 2 + 1] = gy - A.oy;
      if (useMatPred) {
        guessLocal[i * 2] = applyX(this.predStep, gx, gy) + txAdj - B.ox;
        guessLocal[i * 2 + 1] = applyY(this.predStep, gx, gy) + tyAdj - B.oy;
      } else {
        guessLocal[i * 2] = gx + predDx - B.ox;
        guessLocal[i * 2 + 1] = gy + predDy - B.oy;
      }
    }

    const fastShake = Math.hypot(this.lastCam.dx, this.lastCam.dy) > 5 || Math.hypot(predDx, predDy) > 10;
    const loose = this.searching > 0 ? 1.9 : fastShake ? 1.65 : 1;
    if (n > 0) {
      trackLK(A.pyr, B.pyr, srcLocal, n, fwdLocal, st, err, this.lk, guessLocal);
      trackLK(B.pyr, A.pyr, fwdLocal, n, backLocal, st2, err2, this.lk, srcLocal);

      ensureGradients(B.pyr[0]);
      const bgx = B.pyr[0].gx!;
      const bgy = B.pyr[0].gy!;
      const bw = B.w;
      const bh = B.h;
      const fb2 = this.fbMax * this.fbMax * loose * loose;

      for (let i = 0; i < n; i++) {
        if (!st[i] || !st2[i]) continue;
        const lx = fwdLocal[i * 2];
        const ly = fwdLocal[i * 2 + 1];
        fwdGlobal[i * 2] = lx + B.ox;
        fwdGlobal[i * 2 + 1] = ly + B.oy;
        status[i] = POINT_OUTLIER;

        const bdx = backLocal[i * 2] - srcLocal[i * 2];
        const bdy = backLocal[i * 2 + 1] - srcLocal[i * 2 + 1];
        const bd2 = bdx * bdx + bdy * bdy;
        if (bd2 > fb2 || err[i] > 48) continue;

        // 3×3 neighborhood edge check tolerates sub-pixel offset & mild motion blur while blocking flat background drift
        const ix = Math.round(lx);
        const iy = Math.round(ly);
        if (ix >= 1 && ix < bw - 1 && iy >= 1 && iy < bh - 1) {
          let maxG2 = 0;
          for (let dy = -1; dy <= 1; dy++) {
            const rr = (iy + dy) * bw + ix;
            for (let dx = -1; dx <= 1; dx++) {
              const g1 = bgx[rr + dx];
              const g2 = bgy[rr + dx];
              const m2 = g1 * g1 + g2 * g2;
              if (m2 > maxG2) maxG2 = m2;
            }
          }
          if (maxG2 < 0.55) continue; // ~0.74 gradient mag floor
        }
        const ageBoost = 1 + Math.min(0.55, this.age[i] * 0.035);
        weights[i] = (this.weights[i] * ageBoost) / (1 + err[i] * 0.1 + Math.sqrt(bd2) * 0.35);
        // Strong tracker: a dot whose colour or depth no longer matches what it was seeded on has probably slid
        // onto something else, so it counts for less in the collective fit.
        if (this.strong) weights[i] *= this.appearanceWeight(fwdGlobal[i * 2], fwdGlobal[i * 2 + 1], i);
        use[nUse++] = i;
      }
    }

    let ok = false;
    let abs: Mat3 | null = null;
    let step: Mat3 | null = null;
    let inliers = 0;
    let geo = 0;

    if (nUse >= 1) {
      const prevInv = invert(this.M) ?? identity();
      const rx = quadCx(this.roi);
      const ry = quadCy(this.roi);
      const modelStart = ET_FALLBACK.indexOf(this.o.model);
      const maxLevel = this.o.model === 'translation' && this.o.followSize ? 2 : modelStart;

      for (let m = maxLevel; m < ET_FALLBACK.length - 1; m++) {
        const model = ET_FALLBACK[m];
        if (nUse < ET_NEED[model]) continue;
        const res = ransac(model, this.off, fwdGlobal, use, nUse, this.thr * 1.4 * loose, ET_ITERS[model], this.rand);
        if (!res || res.count < Math.max(ET_NEED[model], Math.ceil(0.30 * nUse)) || res.count < Math.ceil(0.16 * n)) {
          continue;
        }
        let q = 0;
        for (let k = 0; k < nUse; k++) {
          if (res.inlier[use[k]]) inlierSet[q++] = use[k];
        }
        const refined =
          (model === 'perspective'
            ? fitWeightedHomographyIRLS(this.off, fwdGlobal, weights, inlierSet, q, this.thr * 0.85)
            : model === 'affine'
              ? fitWeightedAffineIRLS(this.off, fwdGlobal, weights, inlierSet, q, this.thr * 0.8)
              : fitWeightedSimilarityIRLS(this.off, fwdGlobal, weights, inlierSet, q, this.thr * 0.8)) ?? res.H;
        const stp = mul(refined, prevInv);
        const loc = localSimilarity(stp, rx, ry);
        if (loc.scale >= 0.65 && loc.scale <= 1.55 && Number.isFinite(applyX(stp, rx, ry))) {
          abs = refined;
          step = stp;
          inliers = q;
          for (let k = 0; k < q; k++) status[inlierSet[k]] = POINT_INLIER;
          geo = q / nUse;
          ok = true;
          break;
        }
      }

      // Translation fallback or pure translation mode: fit frame-to-frame weighted delta so existing scale/rotation in M stays intact
      if (!ok && nUse >= 1) {
        const dxs = this.sDxs;
        const dys = this.sDys;
        for (let k = 0; k < nUse; k++) {
          const i = use[k] * 2;
          dxs[k] = fwdGlobal[i] - this.pts[i];
          dys[k] = fwdGlobal[i + 1] - this.pts[i + 1];
        }
        const mx = median(dxs, nUse);
        const my = median(dys, nUse);
        const devs = this.sDevs;
        for (let k = 0; k < nUse; k++) devs[k] = Math.hypot(dxs[k] - mx, dys[k] - my);
        const mad = median(devs, nUse);
        const gate = Math.max(this.thr * 1.4 * loose, mad * 2.6 + 0.8);

        let q = 0;
        for (let k = 0; k < nUse; k++) {
          if (devs[k] <= gate) inlierSet[q++] = use[k];
        }
        if (q >= Math.max(nUse >= 3 ? 2 : 1, Math.ceil(0.28 * nUse)) && q >= Math.ceil(0.15 * n)) {
          const stp = fitWeightedTranslationIRLS(this.pts, fwdGlobal, weights, inlierSet, q, this.thr * 0.8);
          if (stp && Number.isFinite(applyX(stp, rx, ry))) {
            abs = mul(stp, this.M);
            step = stp;
            inliers = q;
            for (let k = 0; k < q; k++) status[inlierSet[k]] = POINT_INLIER;
            geo = q / nUse;
            ok = true;
          }
        }
      }

      // Fast edge-guided rescue for dots that missed LK
      if (ok && abs) {
        let cnt = 0;
        for (let i = 0; i < n && cnt < 28; i++) {
          if (status[i] !== POINT_INLIER) inlierSet[cnt++] = i;
        }
        if (cnt > 0) {
          for (let k = 0; k < cnt; k++) {
            const i = inlierSet[k];
            this.rSrc[k * 2] = this.pts[i * 2] - A.ox;
            this.rSrc[k * 2 + 1] = this.pts[i * 2 + 1] - A.oy;
            this.rGuess[k * 2] = applyX(abs, this.off[i * 2], this.off[i * 2 + 1]) - B.ox;
            this.rGuess[k * 2 + 1] = applyY(abs, this.off[i * 2], this.off[i * 2 + 1]) - B.oy;
          }
          trackLK([A.pyr[0]], [B.pyr[0]], this.rSrc, cnt, this.rOut, this.rSt, this.rErr, { ...this.lk, iterations: 8 }, this.rGuess);
          for (let k = 0; k < cnt; k++) {
            if (!this.rSt[k] || this.rErr[k] > 28) continue;
            if (Math.hypot(this.rOut[k * 2] - this.rGuess[k * 2], this.rOut[k * 2 + 1] - this.rGuess[k * 2 + 1]) > this.thr * 0.95) continue;
            const i = inlierSet[k];
            fwdGlobal[i * 2] = this.rOut[k * 2] + B.ox;
            fwdGlobal[i * 2 + 1] = this.rOut[k * 2 + 1] + B.oy;
            status[i] = POINT_RESCUED;
          }
        }
      }
    }

    const points = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const moved = status[i] !== POINT_LOST;
      points[i * 3] = moved ? fwdGlobal[i * 2] : this.pts[i * 2];
      points[i * 3 + 1] = moved ? fwdGlobal[i * 2 + 1] : this.pts[i * 2 + 1];
      points[i * 3 + 2] = status[i];
    }

    return { ok, abs, step, fwdGlobal, status, inliers, geo, points };
  }

  private accept(f: TrackerFrame, currCrop: CroppedPyr, mask: MaskImage | null, m: ReturnType<EdgeTracker['solve']>) {
    const prevRawCx = this.rawCx;
    const prevRawCy = this.rawCy;
    const wasSearching = this.searching > 0;

    if (m.abs && m.step) {
      this.M = m.abs;
      transformQuad(m.abs, this.ref, this.motion);
      let rawCx = quadCx(this.motion);
      let rawCy = quadCy(this.motion);
      const rawS = quadSize(this.motion) / quadSize(this.ref);
      const rawTh = wrapAngle(quadAngle(this.motion) - quadAngle(this.ref));
      const qSz = Math.max(8, quadSize(this.motion));

      if (!wasSearching && qSz <= 110 && this.anchor.ready && Math.abs(rawTh) < 0.25 && rawS >= 0.82 && rawS <= 1.22 && (this.lastNccScore >= 0.55 || this.frameNo <= 2)) {
        const hit = this.anchor.locate(f, rawCx, rawCy, this.w0, this.h0, Math.max(4.5, Math.min(10, qSz * 0.42)), false);
        if (hit && hit.zncc >= 0.82 && hit.margin >= (hit.zncc >= 0.90 ? 0.035 : 0.06) && Math.hypot(hit.dx, hit.dy) <= Math.max(2.0, qSz * 0.16)) {
          const ax = rawCx + hit.dx;
          const ay = rawCy + hit.dy;
          if (this.anchor.roundTrip(f, prevRawCx, prevRawCy, ax, ay, this.w0, this.h0, 6) <= Math.max(1.1, qSz * 0.06)) {
            for (let i = 0; i < 4; i++) {
              this.motion[i * 2] += hit.dx;
              this.motion[i * 2 + 1] += hit.dy;
            }
            this.M = mul(new Float64Array([1, 0, hit.dx, 0, 1, hit.dy, 0, 0, 1]), this.M);
            rawCx = ax;
            rawCy = ay;
          }
        }
      }
      this.rawCx = rawCx;
      this.rawCy = rawCy;

      const oldRoiCx = quadCx(this.roi);
      const oldRoiCy = quadCy(this.roi);
      const stepLoc = localSimilarity(m.step, oldRoiCx, oldRoiCy);
      const rs = this.o.followSize ? stepLoc.scale : 1;
      const stepCx = applyX(m.step, oldRoiCx, oldRoiCy);
      const stepCy = applyY(m.step, oldRoiCx, oldRoiCy);
      const ffVx = this.lastCam.dx + this.relVx + 0.5 * this.relAx;
      const ffVy = this.lastCam.dy + this.relVy + 0.5 * this.relAy;
      const abrupt = !wasSearching && Math.hypot(rawCx - prevRawCx - ffVx, rawCy - prevRawCy - ffVy) > Math.max(4.5, qSz * 0.22);

      let cx = rawCx;
      let cy = rawCy;
      if (wasSearching) {
        this.resetFilters(this.motion);
        this.predStep = identity();
      } else {
        if (stepLoc.scale >= 0.85 && stepLoc.scale <= 1.18 && Number.isFinite(m.step[2]) && Number.isFinite(m.step[5])) {
          for (let i = 0; i < 8; i++) this.predStep[i] = this.predStep[i] * 0.4 + m.step[i] * 0.6;
          this.predStep[6] *= 0.6;
          this.predStep[7] *= 0.6;
          this.predStep[8] = 1;
        } else {
          const dvx = this.vx * 0.4 + (rawCx - prevRawCx) * 0.6;
          const dvy = this.vy * 0.4 + (rawCy - prevRawCy) * 0.6;
          this.predStep = new Float64Array([1, 0, dvx, 0, 1, dvy, 0, 0, 1]);
        }

        if (this.o.model === 'affine' || this.o.model === 'perspective') {
          if (abrupt) {
            for (let i = 0; i < 8; i++) this.fQuad[i].reset(this.motion[i]);
          } else {
            for (let i = 0; i < 8; i++) this.motion[i] = this.fQuad[i].filter(this.motion[i], 30, i % 2 ? ffVy : ffVx);
          }
          cx = quadCx(this.motion);
          cy = quadCy(this.motion);
        } else {
          if (abrupt) {
            this.fCx.reset(rawCx);
            this.fCy.reset(rawCy);
            cx = rawCx;
            cy = rawCy;
          } else {
            cx = this.fCx.filter(rawCx, 30, ffVx);
            cy = this.fCy.filter(rawCy, 30, ffVy);
          }
          const s = Math.exp(this.fLogS.filter(Math.log(Math.max(0.05, rawS))));
          const unwrappedTh = this.lastRawTh + wrapAngle(rawTh - this.lastRawTh);
          this.lastRawTh = unwrappedTh;
          const th = this.fTh.filter(unwrappedTh);
          const mc = Math.cos(th) * s;
          const ms = Math.sin(th) * s;
          for (let i = 0; i < 4; i++) {
            const dx = this.ref[i * 2] - this.c0x;
            const dy = this.ref[i * 2 + 1] - this.c0y;
            this.motion[i * 2] = cx + dx * mc - dy * ms;
            this.motion[i * 2 + 1] = cy + dx * ms + dy * mc;
          }
        }
      }

      const smRoiCx = wasSearching ? stepCx : oldRoiCx + (cx - prevRawCx);
      const smRoiCy = wasSearching ? stepCy : oldRoiCy + (cy - prevRawCy);
      for (let i = 0; i < 4; i++) {
        const dx = this.roi[i * 2] - oldRoiCx;
        const dy = this.roi[i * 2 + 1] - oldRoiCy;
        this.roi[i * 2] = smRoiCx + dx * rs;
        this.roi[i * 2 + 1] = smRoiCy + dy * rs;
      }

      this.vx = this.vx * 0.35 + (rawCx - prevRawCx) * 0.65;
      this.vy = this.vy * 0.35 + (rawCy - prevRawCy) * 0.65;
      const obsRelX = rawCx - prevRawCx - this.lastCam.dx;
      const obsRelY = rawCy - prevRawCy - this.lastCam.dy;
      const prevRelVx = this.relVx;
      const prevRelVy = this.relVy;
      const jumpRel = Math.hypot(obsRelX - prevRelVx, obsRelY - prevRelVy);
      const rAlpha = jumpRel > Math.max(8, qSz * 0.22) ? 0.8 : 0.6;
      this.relVx = prevRelVx * (1 - rAlpha) + obsRelX * rAlpha;
      this.relVy = prevRelVy * (1 - rAlpha) + obsRelY * rAlpha;
      const aLim = Math.max(8, qSz * 0.45);
      this.relAx = Math.max(-aLim, Math.min(aLim, this.relAx * 0.45 + (obsRelX - prevRelVx) * 0.55));
      this.relAy = Math.max(-aLim, Math.min(aLim, this.relAy * 0.45 + (obsRelY - prevRelVy) * 0.55));
      if (this.anchor.ready) this.anchor.keepPrev(f);

      let rawYaw = this.curYaw;
      let rawPitch = this.curPitch;
      let hasTilt = false;
      if (this.o.model === 'perspective') {
        [rawYaw, rawPitch] = quadTilt(this.motion, 1);
        hasTilt = true;
      } else if (this.frameNo % 4 === 0 && m.geo >= 0.45 && m.inliers >= 8) {
        let qn = 0;
        for (let i = 0; i < this.n; i++) {
          if (m.status[i] === POINT_INLIER) this.sInlierSet[qn++] = i;
        }
        if (qn >= 8) {
          const H = fitWeightedHomographyIRLS(this.off, m.fwdGlobal, this.sWeights, this.sInlierSet, qn, this.thr * 0.9);
          if (H) {
            const qH = transformQuad(H, this.ref, this.pTiltQ);
            const refA = quadArea(this.ref);
            const curA = quadArea(qH);
            if (Number.isFinite(curA) && Math.abs(curA) > 10 && refA * curA > 0) {
              [rawYaw, rawPitch] = quadTilt(qH, 1);
              hasTilt = true;
            }
          }
        }
      }
      if (hasTilt) {
        if (wasSearching) {
          this.curYaw = rawYaw;
          this.curPitch = rawPitch;
          this.fYaw.reset(rawYaw);
          this.fPitch.reset(rawPitch);
        } else {
          this.curYaw = this.fYaw.filter(rawYaw);
          this.curPitch = this.fPitch.filter(rawPitch);
        }
      }
    }

    let k = 0;
    for (let i = 0; i < this.n; i++) {
      if (m.status[i] !== POINT_INLIER && m.status[i] !== POINT_RESCUED) continue;
      const x = m.fwdGlobal[i * 2];
      const y = m.fwdGlobal[i * 2 + 1];
      if (!pointInEllipse(this.roi, x, y)) continue;
      this.pts[k * 2] = x;
      this.pts[k * 2 + 1] = y;
      this.off[k * 2] = this.off[i * 2];
      this.off[k * 2 + 1] = this.off[i * 2 + 1];
      this.normals[k * 2] = this.normals[i * 2];
      this.normals[k * 2 + 1] = this.normals[i * 2 + 1];
      this.weights[k] = this.weights[i];
      this.age[k] = Math.min(60000, this.age[i] + 1);
      if (this.strong && this.dotRef.length >= (i + 1) * 3) {
        if (f.rgba) {
          const c = dotColorAt(f.rgba, this.frameW, this.frameH, x, y, this.sColor, 2);
          for (let ch = 0; ch < 3; ch++) this.dotRef[k * 3 + ch] = this.dotRef[i * 3 + ch] * 0.85 + c[ch] * 0.15;
        } else {
          for (let ch = 0; ch < 3; ch++) this.dotRef[k * 3 + ch] = this.dotRef[i * 3 + ch];
        }
        if (this.depthField) this.dotDepth[k] = this.dotDepth[i] * 0.85 + this.depthField.at(x, y) * 0.15;
        else this.dotDepth[k] = this.dotDepth[i];
      }
      k++;
    }
    this.n = k;
    this.prevCrop = currCrop;
    this.searching = 0;
    this.searchCamX = 0;
    this.searchCamY = 0;

    if (k < Math.ceil(this.o.maxDots * 0.78) && (this.frameNo % 4 === 0 || k < Math.ceil(this.o.maxDots * 0.5))) {
      const seedRgba = f.rgba ?? (this.frameNo % 4 === 0 ? f.ensureRgba?.() ?? null : null);
      this.seedEdges(f, currCrop, mask, this.o.maxDots - k, seedRgba);
    }
  }

  private shiftAll(dx: number, dy: number) {
    for (let i = 0; i < 4; i++) {
      this.roi[i * 2] += dx;
      this.roi[i * 2 + 1] += dy;
      this.motion[i * 2] += dx;
      this.motion[i * 2 + 1] += dy;
    }
    this.M = mul(new Float64Array([1, 0, dx, 0, 1, dy, 0, 0, 1]), this.M);
    this.predStep = identity();
    this.searchCamX = 0;
    this.searchCamY = 0;
    this.resetFilters(this.motion);
  }

  private out(state: 0 | 1, conf: number, lost: boolean, points: Float32Array | null): StepOut {
    return { quad: Array.from(this.motion), roi: Array.from(this.roi), conf, state, lost, points, tilt: [this.curYaw, this.curPitch] };
  }

  /** Fast 1/4-res full-frame template scan (~0.3ms) when lost/searching so leaveAndReturn re-locks rapidly without slow LK. */
  private coarseRelockSearch(f: TrackerFrame): number | null {
    if (!this.tplInit) return null;
    const step = Math.max(2, Math.round(Math.min(4, Math.max(this.w0, this.h0) / 8)));
    const cw = Math.max(16, Math.floor(f.w / step));
    const ch = Math.max(16, Math.floor(f.h / step));
    if (this.coarseScanBuf.length < cw * ch) this.coarseScanBuf = new Float32Array(cw * ch);
    const cBuf = this.coarseScanBuf.subarray(0, cw * ch);
    if (f.gray.length >= f.w * f.h) {
      const gray = f.gray;
      for (let y = 0; y < ch; y++) {
        const sy = Math.min(f.h - 1, y * step + (step >> 1)) * f.w;
        const dst = y * cw;
        for (let x = 0; x < cw; x++) {
          cBuf[dst + x] = gray[sy + Math.min(f.w - 1, x * step + (step >> 1))];
        }
      }
    } else if (f.rgba) {
      const rgba = f.rgba;
      for (let y = 0; y < ch; y++) {
        const sy = Math.min(f.h - 1, y * step + (step >> 1)) * f.w;
        const dst = y * cw;
        for (let x = 0; x < cw; x++) {
          const p = (sy + Math.min(f.w - 1, x * step + (step >> 1))) << 2;
          cBuf[dst + x] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) * INV256;
        }
      }
    } else {
      return null;
    }

    const hw = (this.w0 * 0.5) / step;
    const hh = (this.h0 * 0.5) / step;
    const cx0 = cw * 0.5;
    const cy0 = ch * 0.5;
    const cQuad = [cx0 - hw, cy0 - hh, cx0 + hw, cy0 - hh, cx0 + hw, cy0 + hh, cx0 - hw, cy0 + hh];
    const radius = Math.max(cw, ch) * 0.52;
    const hit = searchTemplate({ w: cw, h: ch, img: cBuf, gx: null, gy: null }, cQuad, this.tplInit, TPL_SIZE, radius, 1);
    if (hit.score < 0.44) return null;

    const candX = (cx0 + hit.dx) * step;
    const candY = (cy0 + hit.dy) * step;
    const curCx = quadCx(this.motion);
    const curCy = quadCy(this.motion);
    const qSize = quadSize(this.roi);
    const fineCrop = this.makeCrop(f, candX, candY, qSize, Math.max(12, qSize * 0.6));
    const t = this.extractCropPatch(fineCrop, [
      candX - this.w0 * 0.5, candY - this.h0 * 0.5,
      candX + this.w0 * 0.5, candY - this.h0 * 0.5,
      candX + this.w0 * 0.5, candY + this.h0 * 0.5,
      candX - this.w0 * 0.5, candY + this.h0 * 0.5,
    ]);
    const fineHit = searchTemplate(fineCrop.pyr[t.lvl], t.sq, this.tplInit, TPL_SIZE, Math.max(8, quadSize(t.sq) * 0.8), 1);
    if (fineHit.score < 0.56) return null;

    const sc = 1 << t.lvl;
    const finalX = candX + fineHit.dx * sc;
    const finalY = candY + fineHit.dy * sc;
    if (this.anchor.ready && this.anchor.simRef(f, finalX, finalY, this.w0, this.h0) < 0.45) return null;

    const totalDx = finalX - curCx;
    const totalDy = finalY - curCy;
    this.shiftAll(totalDx, totalDy);
    this.cap = 0;
    this.n = 0;
    this.age = new Uint16Array(0);
    const seedRgba = f.rgba ?? f.ensureRgba?.() ?? null;
    this.seedEdges(f, fineCrop, f.mask, this.o.maxDots, seedRgba);
    if (this.n < 2) {
      this.shiftAll(-totalDx, -totalDy);
      return null;
    }
    this.prevCrop = fineCrop;
    this.searching = 0;
    this.unlike = 0;
    this.lastNccScore = fineHit.score;
    this.vx = 0;
    this.vy = 0;
    this.relVx = 0;
    this.relVy = 0;
    this.relAx = 0;
    this.relAy = 0;
    if (this.anchor.ready) this.anchor.keepPrev(f);
    return fineHit.score;
  }

  private evalPatchNcc(crop: CroppedPyr, quad: ArrayLike<number>, qSize: number, dx: number, dy: number): { ncc: number; patch: Float32Array; std: number; lvl: number; sq: Float64Array } {
    const t = this.extractCropPatch(crop, quad);
    if (!this.tplInit || t.std <= 1.0) return { ncc: 0, ...t };
    const nccInit = correlate(t.patch, this.tplInit);
    const nccRecent = this.tplRecent ? correlate(t.patch, this.tplRecent) : nccInit;
    let nccBlur = -1;
    const tplBlur = blurTemplateAlongMotion(this.tplInit, TPL_SIZE, dx, dy, qSize, this.tplBlurTmp);
    if (tplBlur) nccBlur = correlate(t.patch, tplBlur);
    return { ncc: Math.max(nccInit, nccRecent * 0.94, nccBlur * 0.97), ...t };
  }

  step(f: TrackerFrame, opts?: { skipTemplateRescue?: boolean }): StepOut {
    this.frameNo++;
    this.rgba = f.rgba;
    const cx = quadCx(this.roi);
    const cy = quadCy(this.roi);
    const qSize = quadSize(this.roi);

    this.lastCam = this.shake.estimate(f, cx, cy, qSize, qSize);
    if (this.strong) {
      const c = circleOf(this.roi, f.w, f.h);
      if (c) {
        this.depthField =
          f.gray.length >= f.w * f.h
            ? DepthField.buildFromGray(f.gray, f.w, f.h, c)
            : f.rgba
              ? DepthField.build(f.rgba, f.w, f.h, c)
              : null;
      } else {
        this.depthField = null;
      }
    }

    if (this.searching > 0) {
      this.searchCamX = Math.max(-f.w * 0.45, Math.min(f.w * 0.45, this.searchCamX + this.lastCam.dx));
      this.searchCamY = Math.max(-f.h * 0.45, Math.min(f.h * 0.45, this.searchCamY + this.lastCam.dy));
    } else {
      this.searchCamX = 0;
      this.searchCamY = 0;
    }

    const gone = cx < -0.04 * f.w || cy < -0.04 * f.h || cx > 1.04 * f.w || cy > 1.04 * f.h;
    if (this.searching >= 2 && !opts?.skipTemplateRescue) {
      const foundScore = this.coarseRelockSearch(f);
      if (foundScore !== null) {
        return this.out(0, Math.min(1, foundScore * 0.88), false, this.initialPoints());
      }
      this.searching++;
      this.lastNccScore = 0;
      return this.out(1, 0, gone && this.searching > 90, null);
    }

    const predDx = this.searching > 0 ? this.searchCamX : this.lastCam.dx + this.relVx + 0.5 * this.relAx;
    const predDy = this.searching > 0 ? this.searchCamY : this.lastCam.dy + this.relVy + 0.5 * this.relAy;
    const predSpeed = Math.hypot(predDx, predDy);

    const dynPad = predSpeed > 6 ? Math.min(130, predSpeed * 0.9 + 14) : 0;
    const searchPad = this.searching > 0 ? Math.min(160, this.searching * 14 + dynPad) : dynPad;
    const currCrop = this.makeCrop(f, cx + predDx, cy + predDy, qSize, searchPad);

    let m = this.solve(currCrop, this.searching > 0 ? [predDx, predDy] : null);
    let evalQuad = m.ok ? (m.abs ? transformQuad(m.abs, this.ref) : this.motion) : null;
    let patchEval = m.ok && this.tplInit && evalQuad
      ? this.evalPatchNcc(currCrop, evalQuad, qSize, predDx, predDy)
      : null;

    // If LK missed OR landed on a suspiciously low-correlation edge smear, run blur-aware coarse template rescue
    const needsRescue = !opts?.skipTemplateRescue && (!m.ok || (patchEval !== null && (patchEval.ncc < 0.36 || (m.geo < 0.48 && patchEval.ncc < 0.52))));
    if (needsRescue && this.tplInit && !gone) {
      const tpl = this.tplRecent ?? this.tplInit;
      const t = this.extractCropPatch(currCrop, this.motion);
      const size = quadSize(t.sq);
      const offPxX = predDx;
      const offPxY = predDy;
      const baseOffX = offPxX / (1 << t.lvl);
      const baseOffY = offPxY / (1 << t.lvl);
      const qPred = [
        t.sq[0] + baseOffX, t.sq[1] + baseOffY,
        t.sq[2] + baseOffX, t.sq[3] + baseOffY,
        t.sq[4] + baseOffX, t.sq[5] + baseOffY,
        t.sq[6] + baseOffX, t.sq[7] + baseOffY,
      ];
      const radius = Math.min(Math.max(currCrop.pyr[t.lvl].w, currCrop.pyr[t.lvl].h) * 0.46, size * (1.25 + 0.1 * this.searching) + 16);
      let tplBlur = blurTemplateAlongMotion(this.tplInit, TPL_SIZE, offPxX, offPxY, qSize, this.tplBlurTmp);
      let hit = searchTemplate(currCrop.pyr[t.lvl], qPred, tpl, TPL_SIZE, radius, Math.max(1.5, size / 12), tplBlur);
      if (hit.score < 0.55 && this.tplInit !== tpl) {
        const hitInit = searchTemplate(currCrop.pyr[t.lvl], qPred, this.tplInit, TPL_SIZE, radius, Math.max(1.5, size / 12), tplBlur);
        if (hitInit.score > hit.score) hit = hitInit;
      }
      // If sudden motion blur occurred from standstill or changed direction sharply, test H/V smear hypotheses
      if (hit.score < 0.46 && (Math.hypot(offPxX, offPxY) < 6 || (!m.ok && this.searching <= 4))) {
        const hyp = Math.max(8, qSize * 0.45);
        for (const [hx, hy] of [[hyp, 0], [0, hyp], [hyp * 0.7, hyp * 0.7], [hyp * 0.7, -hyp * 0.7]]) {
          const hBlur = blurTemplateAlongMotion(this.tplInit, TPL_SIZE, hx, hy, qSize, this.tplBlurTmp);
          if (!hBlur) continue;
          const hHit = searchTemplate(currCrop.pyr[t.lvl], qPred, this.tplInit, TPL_SIZE, radius, Math.max(1.5, size / 12), hBlur);
          if (hHit.score > hit.score) {
            hit = hHit;
            tplBlur = hBlur;
          }
        }
      }
      const sc = 1 << t.lvl;
      const totalDx = offPxX + hit.dx * sc;
      const totalDy = offPxY + hit.dy * sc;
      const curNcc = patchEval ? patchEval.ncc : -1;

      if ((!m.ok && hit.score >= 0.48) || (m.ok && hit.score >= Math.max(0.48, curNcc + 0.14))) {
        const again = this.solve(currCrop, [totalDx, totalDy]);
        let tookAgain = false;
        if (again.ok) {
          const aq = again.abs ? transformQuad(again.abs, this.ref) : this.motion;
          const aEval = this.evalPatchNcc(currCrop, aq, qSize, totalDx, totalDy);
          // Only accept LK refit if it didn't slide away from the clean template peak onto a background smear
          if (aEval.ncc >= Math.max(curNcc + 0.06, hit.score - 0.14) || (!m.ok && hit.score < 0.56)) {
            m = again;
            evalQuad = aq;
            patchEval = aEval;
            tookAgain = true;
          }
        }
        if (!tookAgain && hit.score >= 0.52) {
          this.shiftAll(totalDx, totalDy);
          this.cap = 0;
          this.n = 0;
          this.age = new Uint16Array(0);
          this.seedEdges(f, currCrop, f.mask, this.o.maxDots, f.rgba ?? f.ensureRgba?.() ?? null);
          this.prevCrop = currCrop;
          this.searching = 0;
          this.unlike = 0;
          this.lastNccScore = hit.score;
          this.relVx = this.relVx * 0.4 + (totalDx - this.lastCam.dx) * 0.6;
          this.relVy = this.relVy * 0.4 + (totalDy - this.lastCam.dy) * 0.6;
          if (this.anchor.ready) this.anchor.keepPrev(f);
          return this.out(0, Math.min(1, hit.score * 0.86), false, this.initialPoints());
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
      this.lastNccScore = 0;
      if (this.searching === 1 && !opts?.skipTemplateRescue) {
        const foundScore = this.coarseRelockSearch(f);
        if (foundScore !== null) {
          return this.out(0, Math.min(1, foundScore * 0.88), false, this.initialPoints());
        }
      }
      return this.out(1, 0, gone && this.searching > 90, m.points);
    }

    // Reject solutions clipped onto frame borders or sudden wild jumps onto weak background smears
    const mQuad = evalQuad ?? (m.abs ? transformQuad(m.abs, this.ref) : this.motion);
    const mcx = quadCx(mQuad);
    const mcy = quadCy(mQuad);
    const jumpErr = Math.hypot(mcx - (cx + predDx), mcy - (cy + predDy));
    const borderClipped =
      mcx < qSize * 0.16 || mcx > f.w - qSize * 0.16 || mcy < qSize * 0.16 || mcy > f.h - qSize * 0.16;
    if (
      (borderClipped && (!patchEval || patchEval.ncc < 0.46 || m.geo < 0.65)) ||
      (jumpErr > Math.max(12, qSize * 0.85) && (!patchEval || patchEval.ncc < 0.42))
    ) {
      this.searching++;
      this.lastNccScore = 0;
      return this.out(1, 0, gone && this.searching > 90, m.points);
    }

    // Immediate post-solve sanity gate so drifted background edge smears are rejected rapidly
    if (patchEval && this.tplInit) {
      this.lastNccScore = patchEval.ncc;
      if (patchEval.ncc < 0.18 || (patchEval.ncc < 0.24 && m.inliers < 10) || (patchEval.ncc < 0.30 && m.inliers < 8)) {
        this.unlike = patchEval.ncc < 0.18 ? this.unlike + 2 : this.unlike + 1;
        if (this.unlike >= 2) {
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
    const preCx = quadCx(mQuad);
    const preCy = quadCy(mQuad);
    this.accept(f, currCrop, f.mask, m);

    let conf = Math.min(1, 0.35 + 0.65 * Math.min(1, m.geo * 1.15) * Math.min(1, m.inliers / 8));
    if (this.tplInit) {
      const mx = quadCx(this.motion) - cx;
      const my = quadCy(this.motion) - cy;
      const needReEval = !patchEval || wasSearching || Math.hypot(quadCx(this.motion) - preCx, quadCy(this.motion) - preCy) > 1.0;
      const t = needReEval ? this.evalPatchNcc(currCrop, this.motion, qSize, mx, my) : patchEval!;
      if (t.std > 1.2) {
        this.lastNccScore = t.ncc;
        conf = 0.68 * conf + 0.32 * Math.max(0, t.ncc);
        // Adapt recent template ONLY on sharp, rock-solid frames (never absorb motion blur or drift!)
        if (conf >= 0.72 && t.ncc >= 0.50 && Math.hypot(mx, my) < qSize * 0.25 && this.tplRecent) {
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

    return this.out(0, conf, gone && !this.strong, m.points);
  }
}
