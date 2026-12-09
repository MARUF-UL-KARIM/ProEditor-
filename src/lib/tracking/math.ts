// Planar geometry for the tracker: 3×3 transforms, robust model fitting (RANSAC) and quad helpers.
// Everything here is pure and allocation-light so it can run per frame inside the tracking worker.
import type { TrackMotionModel } from '../../types';

/** Row-major 3×3 matrix. */
export type Mat3 = Float64Array;

export const identity = (): Mat3 => new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);

export function mul(a: Mat3, b: Mat3): Mat3 {
  const o = new Float64Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
  return o;
}

export function invert(m: Mat3): Mat3 | null {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-14) return null;
  const k = 1 / det;
  return new Float64Array([A * k, (c * h - b * i) * k, (b * f - c * e) * k, B * k, (a * i - c * g) * k, (c * d - a * f) * k, C * k, (b * g - a * h) * k, (a * e - b * d) * k]);
}

export function applyX(m: Mat3, x: number, y: number): number {
  return (m[0] * x + m[1] * y + m[2]) / (m[6] * x + m[7] * y + m[8]);
}
export function applyY(m: Mat3, x: number, y: number): number {
  return (m[3] * x + m[4] * y + m[5]) / (m[6] * x + m[7] * y + m[8]);
}

/** Local similarity (uniform scale + rotation) of a transform around a point, from its Jacobian. */
export function localSimilarity(m: Mat3, x: number, y: number): { scale: number; rotation: number } {
  const X = m[0] * x + m[1] * y + m[2];
  const Y = m[3] * x + m[4] * y + m[5];
  const W = m[6] * x + m[7] * y + m[8];
  const w2 = W * W || 1e-12;
  const j00 = (m[0] * W - X * m[6]) / w2;
  const j01 = (m[1] * W - X * m[7]) / w2;
  const j10 = (m[3] * W - Y * m[6]) / w2;
  const j11 = (m[4] * W - Y * m[7]) / w2;
  const det = j00 * j11 - j01 * j10;
  return { scale: Math.sqrt(Math.abs(det)) || 1, rotation: Math.atan2(j10 - j01, j00 + j11) };
}

/** In-place Gaussian elimination with partial pivoting. `A` is n×n row-major, `b` length n. Solution is left in `b`. */
export function solveLinear(A: Float64Array, b: Float64Array, n: number): boolean {
  for (let c = 0; c < n; c++) {
    let piv = c;
    let best = Math.abs(A[c * n + c]);
    for (let r = c + 1; r < n; r++) {
      const v = Math.abs(A[r * n + c]);
      if (v > best) {
        best = v;
        piv = r;
      }
    }
    if (best < 1e-12) return false;
    if (piv !== c) {
      for (let k = c; k < n; k++) {
        const t = A[c * n + k];
        A[c * n + k] = A[piv * n + k];
        A[piv * n + k] = t;
      }
      const t = b[c];
      b[c] = b[piv];
      b[piv] = t;
    }
    const d = A[c * n + c];
    for (let r = c + 1; r < n; r++) {
      const f = A[r * n + c] / d;
      if (f === 0) continue;
      for (let k = c; k < n; k++) A[r * n + k] -= f * A[c * n + k];
      b[r] -= f * b[c];
    }
  }
  for (let r = n - 1; r >= 0; r--) {
    let s = b[r];
    for (let k = r + 1; k < n; k++) s -= A[r * n + k] * b[k];
    b[r] = s / A[r * n + r];
  }
  return true;
}

/** Deterministic PRNG so the same footage always produces the same track. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

type Pts = ArrayLike<number>;

// ───────────────────────────── least-squares fits ─────────────────────────────
// src / dst are interleaved x,y arrays; idx selects which correspondences to use.

function fitTranslationInto(src: Pts, dst: Pts, idx: ArrayLike<number>, n: number, o: Float64Array): boolean {
  if (n < 1) return false;
  let dx = 0;
  let dy = 0;
  for (let k = 0; k < n; k++) {
    const i = idx[k] * 2;
    dx += dst[i] - src[i];
    dy += dst[i + 1] - src[i + 1];
  }
  o[0] = 1; o[1] = 0; o[2] = dx / n;
  o[3] = 0; o[4] = 1; o[5] = dy / n;
  o[6] = 0; o[7] = 0; o[8] = 1;
  return true;
}

function fitSimilarityInto(src: Pts, dst: Pts, idx: ArrayLike<number>, n: number, o: Float64Array): boolean {
  if (n < 2) return false;
  let mx = 0, my = 0, ux = 0, uy = 0;
  for (let k = 0; k < n; k++) {
    const i = idx[k] * 2;
    mx += src[i];
    my += src[i + 1];
    ux += dst[i];
    uy += dst[i + 1];
  }
  mx /= n; my /= n; ux /= n; uy /= n;
  let a = 0, b = 0, d = 0;
  for (let k = 0; k < n; k++) {
    const i = idx[k] * 2;
    const xs = src[i] - mx, ys = src[i + 1] - my, xd = dst[i] - ux, yd = dst[i + 1] - uy;
    a += xs * xd + ys * yd;
    b += xs * yd - ys * xd;
    d += xs * xs + ys * ys;
  }
  if (d < 1e-9) return false;
  const c = a / d;
  const s = b / d;
  if (c * c + s * s < 1e-6) return false;
  o[0] = c; o[1] = -s; o[2] = ux - (c * mx - s * my);
  o[3] = s; o[4] = c; o[5] = uy - (s * mx + c * my);
  o[6] = 0; o[7] = 0; o[8] = 1;
  return true;
}

function fitAffineInto(src: Pts, dst: Pts, idx: ArrayLike<number>, n: number, o: Float64Array): boolean {
  if (n < 3) return false;
  let mx = 0, my = 0, ux = 0, uy = 0;
  for (let k = 0; k < n; k++) {
    const i = idx[k] * 2;
    mx += src[i]; my += src[i + 1]; ux += dst[i]; uy += dst[i + 1];
  }
  mx /= n; my /= n; ux /= n; uy /= n;
  let sxx = 0, sxy = 0, syy = 0, sxu = 0, syu = 0, sxv = 0, syv = 0;
  for (let k = 0; k < n; k++) {
    const i = idx[k] * 2;
    const x = src[i] - mx, y = src[i + 1] - my, u = dst[i] - ux, v = dst[i + 1] - uy;
    sxx += x * x; sxy += x * y; syy += y * y;
    sxu += x * u; syu += y * u; sxv += x * v; syv += y * v;
  }
  const det = sxx * syy - sxy * sxy;
  if (Math.abs(det) < 1e-9 * Math.max(1, sxx * syy)) return false;
  const a = (sxu * syy - syu * sxy) / det;
  const b = (syu * sxx - sxu * sxy) / det;
  const c = (sxv * syy - syv * sxy) / det;
  const d = (syv * sxx - sxv * sxy) / det;
  if (a * d - b * c < 1e-4) return false; // mirrored or collapsed
  o[0] = a; o[1] = b; o[2] = ux - a * mx - b * my;
  o[3] = c; o[4] = d; o[5] = uy - c * mx - d * my;
  o[6] = 0; o[7] = 0; o[8] = 1;
  return true;
}

const AtA = new Float64Array(64);
const Atb = new Float64Array(8);
const fRow = new Float64Array(8);
const fHn = new Float64Array(9);
const fTs = new Float64Array(9);
const fTdInv = new Float64Array(9);
const fTmp = new Float64Array(9);
let rwScratch = new Float64Array(256);

function getRwScratch(n: number): Float64Array {
  if (rwScratch.length < n) rwScratch = new Float64Array(Math.max(n, rwScratch.length * 2));
  return rwScratch;
}

function mulInto(a: Mat3, b: Mat3, o: Float64Array) {
  for (let r = 0; r < 3; r++) {
    const r3 = r * 3;
    const a0 = a[r3], a1 = a[r3 + 1], a2 = a[r3 + 2];
    o[r3] = a0 * b[0] + a1 * b[3] + a2 * b[6];
    o[r3 + 1] = a0 * b[1] + a1 * b[4] + a2 * b[7];
    o[r3 + 2] = a0 * b[2] + a1 * b[5] + a2 * b[8];
  }
}

function fitHomographyInto(src: Pts, dst: Pts, idx: ArrayLike<number>, n: number, h: Float64Array, allowOppositeWinding = false): boolean {
  if (n < 4) return false;
  // Hartley normalisation keeps the normal equations well conditioned.
  let mx = 0, my = 0, ux = 0, uy = 0;
  for (let k = 0; k < n; k++) {
    const i = idx[k] * 2;
    mx += src[i]; my += src[i + 1]; ux += dst[i]; uy += dst[i + 1];
  }
  mx /= n; my /= n; ux /= n; uy /= n;
  let ds = 0, dd = 0;
  for (let k = 0; k < n; k++) {
    const i = idx[k] * 2;
    ds += Math.hypot(src[i] - mx, src[i + 1] - my);
    dd += Math.hypot(dst[i] - ux, dst[i + 1] - uy);
  }
  if (ds < 1e-9 || dd < 1e-9) return false;
  const ss = (Math.SQRT2 * n) / ds;
  const sd = (Math.SQRT2 * n) / dd;
  AtA.fill(0);
  Atb.fill(0);
  const row = fRow;
  for (let k = 0; k < n; k++) {
    const i = idx[k] * 2;
    const x = (src[i] - mx) * ss, y = (src[i + 1] - my) * ss, u = (dst[i] - ux) * sd, v = (dst[i + 1] - uy) * sd;
    row[0] = x; row[1] = y; row[2] = 1; row[3] = 0; row[4] = 0; row[5] = 0; row[6] = -u * x; row[7] = -u * y;
    for (let r = 0; r < 8; r++) {
      const rv = row[r];
      if (rv === 0) continue;
      Atb[r] += rv * u;
      for (let c = r; c < 8; c++) AtA[r * 8 + c] += rv * row[c];
    }
    row[0] = 0; row[1] = 0; row[2] = 0; row[3] = x; row[4] = y; row[5] = 1; row[6] = -v * x; row[7] = -v * y;
    for (let r = 0; r < 8; r++) {
      const rv = row[r];
      if (rv === 0) continue;
      Atb[r] += rv * v;
      for (let c = r; c < 8; c++) AtA[r * 8 + c] += rv * row[c];
    }
  }
  for (let r = 0; r < 8; r++) for (let c = 0; c < r; c++) AtA[r * 8 + c] = AtA[c * 8 + r];
  for (let r = 0; r < 8; r++) AtA[r * 8 + r] += 1e-10;
  if (!solveLinear(AtA, Atb, 8)) return false;
  fHn[0] = Atb[0]; fHn[1] = Atb[1]; fHn[2] = Atb[2];
  fHn[3] = Atb[3]; fHn[4] = Atb[4]; fHn[5] = Atb[5];
  fHn[6] = Atb[6]; fHn[7] = Atb[7]; fHn[8] = 1;
  fTs[0] = ss; fTs[1] = 0; fTs[2] = -mx * ss;
  fTs[3] = 0; fTs[4] = ss; fTs[5] = -my * ss;
  fTs[6] = 0; fTs[7] = 0; fTs[8] = 1;
  const invSd = 1 / sd;
  fTdInv[0] = invSd; fTdInv[1] = 0; fTdInv[2] = ux;
  fTdInv[3] = 0; fTdInv[4] = invSd; fTdInv[5] = uy;
  fTdInv[6] = 0; fTdInv[7] = 0; fTdInv[8] = 1;
  mulInto(fHn, fTs, fTmp);
  mulInto(fTdInv, fTmp, h);
  if (Math.abs(h[8]) < 1e-12) return false;
  const invH8 = 1 / h[8];
  for (let i = 0; i < 9; i++) h[i] *= invH8;
  // reject mirrored / collapsed solutions and anything that folds the points through the horizon
  const det = h[0] * h[4] - h[1] * h[3];
  if (!allowOppositeWinding) {
    if (det < 1e-4) return false;
  } else {
    const orient = quadArea(src) * quadArea(dst) < 0 ? -1 : 1;
    if (det * orient < 1e-6) return false;
  }
  for (let k = 0; k < n; k++) {
    const i = idx[k] * 2;
    if (h[6] * src[i] + h[7] * src[i + 1] + 1 < 0.05) return false;
  }
  return true;
}

function fitHomography(src: Pts, dst: Pts, idx: ArrayLike<number>, n: number, allowOppositeWinding = false): Mat3 | null {
  const h = new Float64Array(9);
  return fitHomographyInto(src, dst, idx, n, h, allowOppositeWinding) ? h : null;
}

export const MODEL_MIN: Record<TrackMotionModel, number> = { translation: 1, similarity: 2, affine: 3, perspective: 4 };

function fitModelInto(model: TrackMotionModel, src: Pts, dst: Pts, idx: ArrayLike<number>, n: number, out: Float64Array): boolean {
  switch (model) {
    case 'translation':
      return fitTranslationInto(src, dst, idx, n, out);
    case 'similarity':
      return fitSimilarityInto(src, dst, idx, n, out);
    case 'affine':
      return fitAffineInto(src, dst, idx, n, out);
    default:
      return fitHomographyInto(src, dst, idx, n, out);
  }
}

export function fitModel(model: TrackMotionModel, src: Pts, dst: Pts, idx: ArrayLike<number>, n: number): Mat3 | null {
  const out = new Float64Array(9);
  return fitModelInto(model, src, dst, idx, n, out) ? out : null;
}

/** Huber-weighted IRLS translation fit across inlier correspondences. */
export function fitWeightedTranslationIRLS(
  src: Pts,
  dst: Pts,
  weights: ArrayLike<number> | null,
  idx: ArrayLike<number>,
  count: number,
  huberDelta: number,
): Mat3 | null {
  if (count < 1) return null;
  const rw = getRwScratch(count);
  for (let k = 0; k < count; k++) rw[k] = weights ? weights[idx[k]] || 1 : 1;
  let tx = 0;
  let ty = 0;
  for (let iter = 0; iter < 3; iter++) {
    let wsum = 0;
    let sx = 0;
    let sy = 0;
    for (let k = 0; k < count; k++) {
      const i = idx[k] * 2;
      const w = rw[k];
      wsum += w;
      sx += w * (dst[i] - src[i]);
      sy += w * (dst[i + 1] - src[i + 1]);
    }
    if (wsum < 1e-9) break;
    tx = sx / wsum;
    ty = sy / wsum;
    if (iter < 2) {
      for (let k = 0; k < count; k++) {
        const i = idx[k] * 2;
        const r = Math.hypot(src[i] + tx - dst[i], src[i + 1] + ty - dst[i + 1]);
        const huber = r <= huberDelta ? 1 : huberDelta / r;
        rw[k] = (weights ? weights[idx[k]] || 1 : 1) * huber;
      }
    }
  }
  return new Float64Array([1, 0, tx, 0, 1, ty, 0, 0, 1]);
}

/** Huber-weighted IRLS similarity fit across inlier correspondences. */
export function fitWeightedSimilarityIRLS(
  src: Pts,
  dst: Pts,
  weights: ArrayLike<number> | null,
  idx: ArrayLike<number>,
  count: number,
  huberDelta: number,
): Mat3 | null {
  if (count < 2) return null;
  const rw = getRwScratch(count);
  for (let k = 0; k < count; k++) rw[k] = weights ? weights[idx[k]] || 1 : 1;
  let H: Mat3 | null = null;
  for (let iter = 0; iter < 4; iter++) {
    let wsum = 0, mx = 0, my = 0, ux = 0, uy = 0;
    for (let k = 0; k < count; k++) {
      const i = idx[k] * 2;
      const w = rw[k];
      wsum += w;
      mx += w * src[i];
      my += w * src[i + 1];
      ux += w * dst[i];
      uy += w * dst[i + 1];
    }
    if (wsum < 1e-9) return H;
    mx /= wsum; my /= wsum; ux /= wsum; uy /= wsum;
    let a = 0, b = 0, d = 0;
    for (let k = 0; k < count; k++) {
      const i = idx[k] * 2;
      const w = rw[k];
      const xs = src[i] - mx, ys = src[i + 1] - my, xd = dst[i] - ux, yd = dst[i + 1] - uy;
      a += w * (xs * xd + ys * yd);
      b += w * (xs * yd - ys * xd);
      d += w * (xs * xs + ys * ys);
    }
    if (d < 1e-9) return H;
    const c = a / d;
    const s = b / d;
    const sc2 = c * c + s * s;
    if (sc2 < 0.04 || sc2 > 25) return H;
    if (!H) H = new Float64Array(9);
    H[0] = c; H[1] = -s; H[2] = ux - (c * mx - s * my);
    H[3] = s; H[4] = c; H[5] = uy - (s * mx + c * my);
    H[6] = 0; H[7] = 0; H[8] = 1;
    if (iter < 3) {
      for (let k = 0; k < count; k++) {
        const i = idx[k] * 2;
        const px = H[0] * src[i] + H[1] * src[i + 1] + H[2];
        const py = H[3] * src[i] + H[4] * src[i + 1] + H[5];
        const r = Math.hypot(px - dst[i], py - dst[i + 1]);
        const huber = r <= huberDelta ? 1 : huberDelta / r;
        rw[k] = (weights ? weights[idx[k]] || 1 : 1) * huber;
      }
    }
  }
  return H;
}

/** Huber-weighted IRLS affine fit across inlier correspondences. */
export function fitWeightedAffineIRLS(
  src: Pts,
  dst: Pts,
  weights: ArrayLike<number> | null,
  idx: ArrayLike<number>,
  count: number,
  huberDelta: number,
): Mat3 | null {
  if (count < 3) return null;
  const rw = getRwScratch(count);
  for (let k = 0; k < count; k++) rw[k] = weights ? weights[idx[k]] || 1 : 1;
  let H: Mat3 | null = null;
  for (let iter = 0; iter < 4; iter++) {
    let wsum = 0, mx = 0, my = 0, ux = 0, uy = 0;
    for (let k = 0; k < count; k++) {
      const i = idx[k] * 2;
      const w = rw[k];
      wsum += w;
      mx += w * src[i];
      my += w * src[i + 1];
      ux += w * dst[i];
      uy += w * dst[i + 1];
    }
    if (wsum < 1e-9) return H;
    mx /= wsum; my /= wsum; ux /= wsum; uy /= wsum;
    let sxx = 0, sxy = 0, syy = 0, sxu = 0, syu = 0, sxv = 0, syv = 0;
    for (let k = 0; k < count; k++) {
      const i = idx[k] * 2;
      const w = rw[k];
      const x = src[i] - mx, y = src[i + 1] - my, u = dst[i] - ux, v = dst[i + 1] - uy;
      sxx += w * x * x; sxy += w * x * y; syy += w * y * y;
      sxu += w * x * u; syu += w * y * u; sxv += w * x * v; syv += w * y * v;
    }
    const det = sxx * syy - sxy * sxy;
    if (Math.abs(det) < 1e-9 * Math.max(1, sxx * syy)) return H;
    const a = (sxu * syy - syu * sxy) / det;
    const b = (syu * sxx - sxu * sxy) / det;
    const c = (sxv * syy - syv * sxy) / det;
    const d = (syv * sxx - sxv * sxy) / det;
    if (a * d - b * c < 1e-4) return H;
    if (!H) H = new Float64Array(9);
    H[0] = a; H[1] = b; H[2] = ux - a * mx - b * my;
    H[3] = c; H[4] = d; H[5] = uy - c * mx - d * my;
    H[6] = 0; H[7] = 0; H[8] = 1;
    if (iter < 3) {
      for (let k = 0; k < count; k++) {
        const i = idx[k] * 2;
        const px = H[0] * src[i] + H[1] * src[i + 1] + H[2];
        const py = H[3] * src[i] + H[4] * src[i + 1] + H[5];
        const r = Math.hypot(px - dst[i], py - dst[i + 1]);
        const huber = r <= huberDelta ? 1 : huberDelta / r;
        rw[k] = (weights ? weights[idx[k]] || 1 : 1) * huber;
      }
    }
  }
  return H;
}

/** Huber-weighted IRLS normalized DLT homography fit across inlier correspondences. */
export function fitWeightedHomographyIRLS(
  src: Pts,
  dst: Pts,
  weights: ArrayLike<number> | null,
  idx: ArrayLike<number>,
  count: number,
  huberDelta: number,
): Mat3 | null {
  if (count < 4) return null;
  const rw = getRwScratch(count);
  for (let k = 0; k < count; k++) rw[k] = weights ? weights[idx[k]] || 1 : 1;
  let H: Mat3 | null = null;
  const row = fRow;
  for (let iter = 0; iter < 3; iter++) {
    let wsum = 0, mx = 0, my = 0, ux = 0, uy = 0;
    for (let k = 0; k < count; k++) {
      const i = idx[k] * 2;
      const w = rw[k];
      wsum += w;
      mx += w * src[i]; my += w * src[i + 1]; ux += w * dst[i]; uy += w * dst[i + 1];
    }
    if (wsum < 1e-9) return H;
    mx /= wsum; my /= wsum; ux /= wsum; uy /= wsum;
    let ds = 0, dd = 0;
    for (let k = 0; k < count; k++) {
      const i = idx[k] * 2;
      const w = rw[k];
      ds += w * Math.hypot(src[i] - mx, src[i + 1] - my);
      dd += w * Math.hypot(dst[i] - ux, dst[i + 1] - uy);
    }
    if (ds < 1e-9 || dd < 1e-9) return H;
    const ss = (Math.SQRT2 * wsum) / ds;
    const sd = (Math.SQRT2 * wsum) / dd;
    AtA.fill(0);
    Atb.fill(0);
    const acc = (rhs: number, w: number) => {
      for (let r = 0; r < 8; r++) {
        const v = row[r];
        if (v === 0) continue;
        const wv = w * v;
        Atb[r] += wv * rhs;
        for (let c = r; c < 8; c++) AtA[r * 8 + c] += wv * row[c];
      }
    };
    for (let k = 0; k < count; k++) {
      const i = idx[k] * 2;
      const w = rw[k];
      const x = (src[i] - mx) * ss, y = (src[i + 1] - my) * ss, u = (dst[i] - ux) * sd, v = (dst[i + 1] - uy) * sd;
      row[0] = x; row[1] = y; row[2] = 1; row[3] = 0; row[4] = 0; row[5] = 0; row[6] = -u * x; row[7] = -u * y;
      acc(u, w);
      row[0] = 0; row[1] = 0; row[2] = 0; row[3] = x; row[4] = y; row[5] = 1; row[6] = -v * x; row[7] = -v * y;
      acc(v, w);
    }
    for (let r = 0; r < 8; r++) for (let c = 0; c < r; c++) AtA[r * 8 + c] = AtA[c * 8 + r];
    for (let r = 0; r < 8; r++) AtA[r * 8 + r] += 1e-10;
    if (!solveLinear(AtA, Atb, 8)) return H;
    const hn = new Float64Array([Atb[0], Atb[1], Atb[2], Atb[3], Atb[4], Atb[5], Atb[6], Atb[7], 1]);
    const ts = new Float64Array([ss, 0, -mx * ss, 0, ss, -my * ss, 0, 0, 1]);
    const tdInv = new Float64Array([1 / sd, 0, ux, 0, 1 / sd, uy, 0, 0, 1]);
    const next = mul(tdInv, mul(hn, ts));
    if (Math.abs(next[8]) < 1e-12) return H;
    for (let i = 0; i < 9; i++) next[i] /= next[8];
    if (next[0] * next[4] - next[1] * next[3] < 1e-4) return H;
    let valid = true;
    for (let k = 0; k < count; k++) {
      const i = idx[k] * 2;
      if (next[6] * src[i] + next[7] * src[i + 1] + 1 < 0.05) { valid = false; break; }
    }
    if (!valid) return H;
    H = next;
    if (iter < 2) {
      for (let k = 0; k < count; k++) {
        const i = idx[k] * 2;
        const w = H[6] * src[i] + H[7] * src[i + 1] + 1;
        const px = (H[0] * src[i] + H[1] * src[i + 1] + H[2]) / w;
        const py = (H[3] * src[i] + H[4] * src[i + 1] + H[5]) / w;
        const r = Math.hypot(px - dst[i], py - dst[i + 1]);
        const huber = r <= huberDelta ? 1 : huberDelta / r;
        rw[k] = (weights ? weights[idx[k]] || 1 : 1) * huber;
      }
    }
  }
  return H;
}

export interface RansacResult {
  H: Mat3;
  inlier: Uint8Array;
  count: number;
  /** RMS reprojection error of the inliers, px */
  error: number;
}

const rSample = new Int32Array(4);
const rCandH = new Float64Array(9);
const rBestH = new Float64Array(9);
const rWorkH = new Float64Array(9);
let rSet = new Int32Array(256);

/**
 * Robust fit of a planar motion model to point correspondences.
 * `use` selects the candidate indices (already filtered by the forward-backward check).
 */
export function ransac(model: TrackMotionModel, src: Pts, dst: Pts, use: Int32Array, nUse: number, thresh: number, maxIter: number, rand: () => number): RansacResult | null {
  const m = MODEL_MIN[model];
  if (nUse < m) return null;
  const t2 = thresh * thresh;
  const total = src.length >> 1;
  const sample = rSample;
  const candH = rCandH;
  const bestH = rBestH;
  const isAffine = model !== 'perspective';
  let hasBest = false;
  let bestCount = 0;
  let bestErr = Infinity;
  let iters = nUse === m ? 1 : maxIter;

  for (let it = 0; it < iters; it++) {
    for (let k = 0; k < m; k++) {
      let pick = 0;
      let ok = false;
      for (let guard = 0; guard < 20 && !ok; guard++) {
        pick = use[Math.min(nUse - 1, Math.floor(rand() * nUse))];
        ok = true;
        for (let j = 0; j < k; j++) if (sample[j] === pick) ok = false;
      }
      sample[k] = pick;
    }
    if (!fitModelInto(model, src, dst, sample, m, candH)) continue;

    let c = 0;
    let e = 0;
    const h0 = candH[0], h1 = candH[1], h2 = candH[2];
    const h3 = candH[3], h4 = candH[4], h5 = candH[5];
    if (isAffine) {
      for (let k = 0; k < nUse; k++) {
        const i = use[k] * 2;
        const sx = src[i], sy = src[i + 1];
        const dx = h0 * sx + h1 * sy + h2 - dst[i];
        const dy = h3 * sx + h4 * sy + h5 - dst[i + 1];
        const d = dx * dx + dy * dy;
        if (d <= t2) {
          c++;
          e += d;
        }
      }
    } else {
      const h6 = candH[6], h7 = candH[7], h8 = candH[8];
      for (let k = 0; k < nUse; k++) {
        const i = use[k] * 2;
        const sx = src[i], sy = src[i + 1];
        const w = h6 * sx + h7 * sy + h8;
        const dx = (h0 * sx + h1 * sy + h2) / w - dst[i];
        const dy = (h3 * sx + h4 * sy + h5) / w - dst[i + 1];
        const d = dx * dx + dy * dy;
        if (d <= t2) {
          c++;
          e += d;
        }
      }
    }

    if (c > bestCount || (c === bestCount && e < bestErr)) {
      bestH.set(candH);
      hasBest = true;
      bestCount = c;
      bestErr = e;
      const w = c / nUse;
      if (w > 0.999) break;
      const need = Math.log(1 - 0.995) / Math.log(1 - Math.pow(w, m) + 1e-12);
      if (Number.isFinite(need)) iters = Math.min(iters, Math.max(it + 1, Math.ceil(need)));
    }
  }
  if (!hasBest || bestCount < m) return null;

  // local optimisation: refit on the consensus set, twice
  const inlier = new Uint8Array(total);
  if (rSet.length < nUse) rSet = new Int32Array(Math.max(nUse, rSet.length * 2));
  const set = rSet;
  const workH = rWorkH;
  workH.set(bestH);
  let count = 0;
  let err = 0;
  for (let round = 0; round < 3; round++) {
    count = 0;
    err = 0;
    const h0 = workH[0], h1 = workH[1], h2 = workH[2];
    const h3 = workH[3], h4 = workH[4], h5 = workH[5];
    if (isAffine) {
      for (let k = 0; k < nUse; k++) {
        const i = use[k] * 2;
        const sx = src[i], sy = src[i + 1];
        const dx = h0 * sx + h1 * sy + h2 - dst[i];
        const dy = h3 * sx + h4 * sy + h5 - dst[i + 1];
        const d = dx * dx + dy * dy;
        if (d <= t2) {
          set[count++] = use[k];
          err += d;
        }
      }
    } else {
      const h6 = workH[6], h7 = workH[7], h8 = workH[8];
      for (let k = 0; k < nUse; k++) {
        const i = use[k] * 2;
        const sx = src[i], sy = src[i + 1];
        const w = h6 * sx + h7 * sy + h8;
        const dx = (h0 * sx + h1 * sy + h2) / w - dst[i];
        const dy = (h3 * sx + h4 * sy + h5) / w - dst[i + 1];
        const d = dx * dx + dy * dy;
        if (d <= t2) {
          set[count++] = use[k];
          err += d;
        }
      }
    }
    if (round === 2 || count < m) break;
    if (!fitModelInto(model, src, dst, set, count, candH)) break;
    workH.set(candH);
  }
  if (count < m) return null;
  for (let k = 0; k < count; k++) inlier[set[k]] = 1;
  return { H: new Float64Array(workH), inlier, count, error: Math.sqrt(err / count) };
}

// ───────────────────────────── quads ─────────────────────────────
// A quad is 8 numbers: TL, TR, BR, BL (x,y each).

export type Quad = ArrayLike<number>;

export const quadCx = (q: Quad, o = 0) => (q[o] + q[o + 2] + q[o + 4] + q[o + 6]) / 4;
export const quadCy = (q: Quad, o = 0) => (q[o + 1] + q[o + 3] + q[o + 5] + q[o + 7]) / 4;

/** Signed shoelace area; `ax` scales x so normalised coordinates can be measured in square pixels. */
export function quadArea(q: Quad, o = 0, ax = 1): number {
  let a = 0;
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4;
    a += q[o + i * 2] * ax * q[o + j * 2 + 1] - q[o + j * 2] * ax * q[o + i * 2 + 1];
  }
  return a / 2;
}

/** Characteristic size: square root of the area. */
export const quadSize = (q: Quad, o = 0, ax = 1) => Math.sqrt(Math.abs(quadArea(q, o, ax))) || 1e-6;

/** Orientation of the quad's horizontal mid-axis (left edge centre → right edge centre), radians. */
export function quadAngle(q: Quad, o = 0, ax = 1): number {
  const lx = (q[o] + q[o + 6]) / 2, ly = (q[o + 1] + q[o + 7]) / 2;
  const rx = (q[o + 2] + q[o + 4]) / 2, ry = (q[o + 3] + q[o + 5]) / 2;
  return Math.atan2(ry - ly, (rx - lx) * ax);
}

/** Build a rotated rectangle. Sizes are in the same units as the centre; `ax` (= width/height of the frame) keeps it rectangular in pixels when coordinates are normalised. */
export function rectQuad(cx: number, cy: number, w: number, h: number, rot: number, ax = 1): number[] {
  const c = Math.cos(rot), s = Math.sin(rot);
  const out: number[] = [];
  const hw = (w * ax) / 2, hh = h / 2;
  for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
    const x = sx * hw, y = sy * hh;
    out.push(cx + (x * c - y * s) / ax, cy + x * s + y * c);
  }
  return out;
}

/**
 * Project a w×h rectangle with 3D yaw (horizontal turn, deg) and pitch (vertical tilt, deg), then apply 2D roll and centre.
 * Returns [TLx, TLy, TRx, TRy, BRx, BRy, BLx, BLy] in pixels.
 */
export function projectPerspectiveQuad(
  cx: number,
  cy: number,
  w: number,
  h: number,
  rotationDeg: number,
  yawDeg: number,
  pitchDeg: number,
): number[] {
  const rad = Math.PI / 180;
  const yaw = Math.max(-75, Math.min(75, yawDeg)) * rad;
  const pitch = Math.max(-75, Math.min(75, pitchDeg)) * rad;
  const rot = rotationDeg * rad;
  const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
  const cpitch = Math.cos(pitch), spitch = Math.sin(pitch);
  const cr = Math.cos(rot), sr = Math.sin(rot);
  const F = Math.max(w, h, 80) * 1.1;
  const hw = w * 0.5, hh = h * 0.5;
  const out: number[] = [];
  for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
    const x0 = sx * hw;
    const y0 = sy * hh;
    const x1 = x0 * cyaw;
    const z1 = x0 * syaw;
    const y2 = y0 * cpitch - z1 * spitch;
    const z2 = y0 * spitch + z1 * cpitch;
    const k = F / Math.max(F * 0.25, F + z2);
    const px = x1 * k;
    const py = y2 * k;
    out.push(cx + px * cr - py * sr, cy + px * sr + py * cr);
  }
  return out;
}

/** Extract approximate 3D [yawDeg, pitchDeg] perspective tilt from any tracked quad. */
export function quadTilt(q: Quad, ax = 1, o = 0): [number, number] {
  const wT = Math.hypot((q[o + 2] - q[o]) * ax, q[o + 3] - q[o + 1]);
  const wB = Math.hypot((q[o + 4] - q[o + 6]) * ax, q[o + 5] - q[o + 7]);
  const hL = Math.hypot((q[o + 6] - q[o]) * ax, q[o + 7] - q[o + 1]);
  const hR = Math.hypot((q[o + 4] - q[o + 2]) * ax, q[o + 5] - q[o + 3]);
  const sY = hL + hR > 1e-6 ? ((hL - hR) / (hL + hR)) * 2.9 : 0;
  const sP = wT + wB > 1e-6 ? ((wT - wB) / (wT + wB)) * 2.9 : 0;
  const yaw = (Math.asin(Math.max(-0.96, Math.min(0.96, sY))) * 180) / Math.PI;
  const pitch = (Math.asin(Math.max(-0.96, Math.min(0.96, sP))) * 180) / Math.PI;
  return [Math.max(-72, Math.min(72, yaw)), Math.max(-72, Math.min(72, pitch))];
}

export function pointInQuad(q: Quad, x: number, y: number): boolean {
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4;
    const cr = (q[j * 2] - q[i * 2]) * (y - q[i * 2 + 1]) - (q[j * 2 + 1] - q[i * 2 + 1]) * (x - q[i * 2]);
    if (Math.abs(cr) < 1e-12) continue;
    const s = cr > 0 ? 1 : -1;
    if (sign === 0) sign = s;
    else if (s !== sign) return false;
  }
  return true;
}

/** Inside the ellipse inscribed in a (parallelogram-ish) quad. */
export function pointInEllipse(q: Quad, x: number, y: number): boolean {
  const cx = quadCx(q), cy = quadCy(q);
  const ex = (q[2] + q[4] - q[0] - q[6]) / 4, ey = (q[3] + q[5] - q[1] - q[7]) / 4; // half horizontal axis
  const fx = (q[6] + q[4] - q[0] - q[2]) / 4, fy = (q[7] + q[5] - q[1] - q[3]) / 4; // half vertical axis
  const det = ex * fy - ey * fx;
  if (Math.abs(det) < 1e-12) return false;
  const dx = x - cx, dy = y - cy;
  const u = (dx * fy - dy * fx) / det;
  const v = (dy * ex - dx * ey) / det;
  return u * u + v * v <= 1;
}

const IDX4 = new Int32Array([0, 1, 2, 3]);
/** Exact homography taking one quad onto another (supports opposite-winding NDC quads). */
export function quadToQuad(src: Quad, dst: Quad): Mat3 | null {
  return fitHomography(src, dst, IDX4, 4, true);
}

export function transformQuad(H: Mat3, q: Quad, out: Float64Array | number[] = new Float64Array(8)): Float64Array | number[] {
  for (let i = 0; i < 4; i++) {
    const x = q[i * 2], y = q[i * 2 + 1];
    const w = H[6] * x + H[7] * y + H[8];
    out[i * 2] = (H[0] * x + H[1] * y + H[2]) / w;
    out[i * 2 + 1] = (H[3] * x + H[4] * y + H[5]) / w;
  }
  return out;
}

let medScratch = new Float64Array(512);

export function median(values: number[] | Float64Array | Float32Array, n = values.length): number {
  if (n <= 0) return 0;
  if (medScratch.length < n) medScratch = new Float64Array(Math.max(n, medScratch.length * 2));
  const sub = medScratch.subarray(0, n);
  for (let i = 0; i < n; i++) sub[i] = values[i];
  sub.sort();
  const m = n >> 1;
  return n % 2 ? sub[m] : (sub[m - 1] + sub[m]) / 2;
}

export const wrapAngle = (a: number) => {
  a = (a + Math.PI) % (2 * Math.PI);
  if (a < 0) a += 2 * Math.PI;
  return a - Math.PI;
};

/**
 * Adaptive One-Euro filter (per-frame, 30fps nominal): kills sub-pixel tremor when motion is slow
 * while opening its cutoff linearly with velocity so fast motion tracks with zero lag.
 */
export class OneEuro {
  private minCut: number;
  private beta: number;
  private dCut: number;
  private x = 0;
  private dx = 0;
  private init = false;

  constructor(minCut = 2.4, beta = 0.08, dCut = 6.0) {
    this.minCut = minCut;
    this.beta = beta;
    this.dCut = dCut;
  }

  setParams(minCut: number, beta: number) {
    this.minCut = minCut;
    this.beta = beta;
  }

  reset(v?: number) {
    if (v === undefined) {
      this.init = false;
      this.dx = 0;
    } else {
      this.x = v;
      this.dx = 0;
      this.init = true;
    }
  }

  filter(v: number, rate = 30, vel = 0): number {
    if (!this.init) {
      this.x = v;
      this.dx = 0;
      this.init = true;
      return v;
    }
    const alpha = (cut: number) => {
      const te = 1 / rate;
      const tau = 1 / (2 * Math.PI * cut);
      return 1 / (1 + tau / te);
    };
    const rawDx = (v - this.x) * rate;
    const ad = alpha(this.dCut);
    this.dx = ad * rawDx + (1 - ad) * this.dx;
    const cut = this.minCut + this.beta * Math.abs(this.dx);
    const a = alpha(cut);
    const pred = this.x + vel;
    const base = vel > 0 ? (v > this.x ? Math.min(v, pred) : this.x) : vel < 0 ? (v < this.x ? Math.max(v, pred) : this.x) : this.x;
    this.x = a * v + (1 - a) * base;
    return this.x;
  }
}
