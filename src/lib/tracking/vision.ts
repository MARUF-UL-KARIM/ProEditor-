// Low-level vision primitives used by the trackers: image pyramids, Scharr gradients, Shi–Tomasi corners,
// zero-mean pyramidal Lucas–Kanade optical flow (with optional aperture-safe Tikhonov regularization for edges)
// and coarse-to-fine normalised cross-correlation template matching.

export interface Level {
  w: number;
  h: number;
  img: Float32Array;
  gx: Float32Array | null;
  gy: Float32Array | null;
}
export type Pyramid = Level[];

const INV256 = 0.00390625;
const INV32 = 0.03125;

export function grayFromRGBA(rgba: Uint8ClampedArray | Uint8Array, w: number, h: number): Float32Array {
  const n = w * h;
  const out = new Float32Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    out[i] = (77 * rgba[j] + 150 * rgba[j + 1] + 29 * rgba[j + 2]) * INV256;
  }
  return out;
}

function clampMirror(v: number, n: number): number {
  if (v < 0) return -v < n ? -v : 0;
  if (v >= n) {
    const r = 2 * n - 2 - v;
    return r >= 0 ? r : n - 1;
  }
  return v;
}

function pyrDown(src: Level): Level {
  const { w, h, img } = src;
  const w2 = (w + 1) >> 1;
  const h2 = (h + 1) >> 1;
  const tmp = new Float32Array(w2 * h);
  const xInteriorEnd = Math.min(w2, (w - 2 + 1) >> 1);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    const dst = y * w2;
    let x2 = 0;
    for (; x2 < 1 && x2 < w2; x2++) {
      const x = x2 * 2;
      tmp[dst + x2] =
        img[row + clampMirror(x - 2, w)] +
        4 * img[row + clampMirror(x - 1, w)] +
        6 * img[row + x] +
        4 * img[row + clampMirror(x + 1, w)] +
        img[row + clampMirror(x + 2, w)];
    }
    for (; x2 < xInteriorEnd; x2++) {
      const o = row + x2 * 2;
      tmp[dst + x2] = img[o - 2] + 4 * img[o - 1] + 6 * img[o] + 4 * img[o + 1] + img[o + 2];
    }
    for (; x2 < w2; x2++) {
      const x = x2 * 2;
      tmp[dst + x2] =
        img[row + clampMirror(x - 2, w)] +
        4 * img[row + clampMirror(x - 1, w)] +
        6 * img[row + x] +
        4 * img[row + clampMirror(x + 1, w)] +
        img[row + clampMirror(x + 2, w)];
    }
  }

  const out = new Float32Array(w2 * h2);
  let y2 = 0;
  for (; y2 < 1 && y2 < h2; y2++) {
    const y = y2 * 2;
    const a = clampMirror(y - 2, h) * w2;
    const b = clampMirror(y - 1, h) * w2;
    const c = y * w2;
    const d = (y + 1 < h ? y + 1 : clampMirror(y + 1, h)) * w2;
    const e = (y + 2 < h ? y + 2 : clampMirror(y + 2, h)) * w2;
    const dst = y2 * w2;
    for (let x = 0; x < w2; x++) {
      out[dst + x] = (tmp[a + x] + 4 * tmp[b + x] + 6 * tmp[c + x] + 4 * tmp[d + x] + tmp[e + x]) * INV256;
    }
  }
  const yInteriorEnd = Math.min(h2, (h - 2 + 1) >> 1);
  for (; y2 < yInteriorEnd; y2++) {
    const y = y2 * 2;
    const c = y * w2;
    const a = c - 2 * w2;
    const b = c - w2;
    const d = c + w2;
    const e = c + 2 * w2;
    const dst = y2 * w2;
    for (let x = 0; x < w2; x++) {
      out[dst + x] = (tmp[a + x] + 4 * tmp[b + x] + 6 * tmp[c + x] + 4 * tmp[d + x] + tmp[e + x]) * INV256;
    }
  }
  for (; y2 < h2; y2++) {
    const y = y2 * 2;
    const a = (y >= 2 ? y - 2 : clampMirror(y - 2, h)) * w2;
    const b = (y >= 1 ? y - 1 : clampMirror(y - 1, h)) * w2;
    const c = y * w2;
    const d = (y + 1 < h ? y + 1 : clampMirror(y + 1, h)) * w2;
    const e = (y + 2 < h ? y + 2 : clampMirror(y + 2, h)) * w2;
    const dst = y2 * w2;
    for (let x = 0; x < w2; x++) {
      out[dst + x] = (tmp[a + x] + 4 * tmp[b + x] + 6 * tmp[c + x] + 4 * tmp[d + x] + tmp[e + x]) * INV256;
    }
  }
  return { w: w2, h: h2, img: out, gx: null, gy: null };
}

/** `levels` is the index of the coarsest level (0 = just the base image). */
export function buildPyramid(gray: Float32Array, w: number, h: number, levels: number): Pyramid {
  const pyr: Pyramid = [{ w, h, img: gray, gx: null, gy: null }];
  for (let l = 1; l <= levels; l++) {
    const prev = pyr[l - 1];
    if (Math.min(prev.w, prev.h) < 20) break;
    pyr.push(pyrDown(prev));
  }
  return pyr;
}

/** Scharr derivatives (normalised by 32), zero at the border. Computed once per level and cached on it. */
export function ensureGradients(L: Level) {
  if (L.gx) return;
  const { w, h, img } = L;
  const gx = new Float32Array(w * h);
  const gy = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    const o = y * w;
    for (let x = 1; x < w - 1; x++) {
      const i = o + x;
      const tl = img[i - w - 1];
      const tr = img[i - w + 1];
      const bl = img[i + w - 1];
      const br = img[i + w + 1];
      gx[i] = (3 * (tr + br - tl - bl) + 10 * (img[i + 1] - img[i - 1])) * INV32;
      gy[i] = (3 * (bl + br - tl - tr) + 10 * (img[i + w] - img[i - w])) * INV32;
    }
  }
  L.gx = gx;
  L.gy = gy;
}

function sampleClamped(a: Float32Array, w: number, h: number, x: number, y: number): number {
  if (x < 0) x = 0;
  else if (x > w - 1) x = w - 1;
  if (y < 0) y = 0;
  else if (y > h - 1) y = h - 1;
  const x0 = x | 0;
  const y0 = y | 0;
  const x1 = x0 + 1 < w ? x0 + 1 : x0;
  const y1 = y0 + 1 < h ? y0 + 1 : y0;
  const fx = x - x0;
  const fy = y - y0;
  const row0 = y0 * w;
  const row1 = y1 * w;
  const p = a[row0 + x0];
  const q = a[row0 + x1];
  const r = a[row1 + x0];
  const s = a[row1 + x1];
  return (p + (q - p) * fx) * (1 - fy) + (r + (s - r) * fx) * fy;
}

export const bilinear = sampleClamped;

export interface LKParams {
  /** half window: the patch is (2r+1)² */
  radius: number;
  iterations: number;
  epsilon: number;
  /** minimum mean eigenvalue of the structure tensor (intensity²/px²) for a patch to be trackable */
  minEigen: number;
  /** optional Tikhonov damping (0 = pure 2D corner gate, >0 = aperture-safe edge tracking along edge normals) */
  regularize?: number;
}

const MAX_PATCH = 31 * 31;
const tI = new Float32Array(MAX_PATCH);
const tGx = new Float32Array(MAX_PATCH);
const tGy = new Float32Array(MAX_PATCH);

let dcResp = new Float32Array(0);
let dcHead = new Int32Array(0);
let dcNext = new Int32Array(0);
let dcPx = new Float32Array(0);
let dcPy = new Float32Array(0);
const dcBucketMax = new Float32Array(16);
const dcBuckets: number[][] = Array.from({ length: 16 }, () => []);
const dcCursors = new Int32Array(16);

/**
 * Track `n` points from pyramid A to pyramid B using zero-mean brightness-compensated inverse-compositional LK.
 * pts / out are interleaved x,y at level-0 resolution. status[i] = 1 when the point was found; err[i] is the
 * zero-mean SAD photometric difference of the matched patch.
 */
export function trackLK(
  A: Pyramid,
  B: Pyramid,
  pts: Float32Array,
  n: number,
  out: Float32Array,
  status: Uint8Array,
  err: Float32Array,
  p: LKParams,
  guess?: Float32Array | null,
) {
  const top = Math.min(A.length, B.length) - 1;
  const r = Math.min(15, p.radius);
  const side = 2 * r + 1;
  const area = side * side;
  const invArea = 1 / area;
  const eps2 = p.epsilon * p.epsilon;
  const reg = p.regularize ?? 0;
  const stepMax = Math.max(2, r * 1.15);

  for (let l = 0; l <= top; l++) ensureGradients(A[l]);

  for (let i = 0; i < n; i++) {
    const px = pts[i * 2];
    const py = pts[i * 2 + 1];
    const sc = 1 / (1 << top);
    let nx = (guess ? guess[i * 2] : px) * sc;
    let ny = (guess ? guess[i * 2 + 1] : py) * sc;
    let ok = false;
    let photo = 0;

    for (let level = top; level >= 0; level--) {
      const LA = A[level];
      const LB = B[level];
      const w = LA.w;
      const h = LA.h;
      const bw = LB.w;
      const bh = LB.h;
      const s = 1 / (1 << level);
      const sx = px * s;
      const sy = py * s;
      if (level !== top) {
        nx *= 2;
        ny *= 2;
      }
      const img = LA.img;
      const gx = LA.gx!;
      const gy = LA.gy!;

      let a = 0;
      let b = 0;
      let c = 0;
      let sumA = 0;
      let sumA2 = 0;
      let sumGx = 0;
      let sumGy = 0;
      let sumGxT = 0;
      let sumGyT = 0;
      const ix = Math.floor(sx);
      const iy = Math.floor(sy);
      const fx = sx - ix;
      const fy = sy - iy;
      const inside = ix - r >= 0 && iy - r >= 0 && ix + r + 1 < w && iy + r + 1 < h;
      let k = 0;

      if (inside) {
        const w00 = (1 - fx) * (1 - fy);
        const w01 = fx * (1 - fy);
        const w10 = (1 - fx) * fy;
        const w11 = fx * fy;
        let row = (iy - r) * w + ix - r;
        const stepRow = w - side;
        for (let dy = 0; dy < side; dy++, row += stepRow) {
          for (let dx = 0; dx < side; dx++, row++, k++) {
            const o1 = row + w;
            const val = img[row] * w00 + img[row + 1] * w01 + img[o1] * w10 + img[o1 + 1] * w11;
            const g1 = gx[row] * w00 + gx[row + 1] * w01 + gx[o1] * w10 + gx[o1 + 1] * w11;
            const g2 = gy[row] * w00 + gy[row + 1] * w01 + gy[o1] * w10 + gy[o1 + 1] * w11;
            tI[k] = val;
            sumA += val;
            sumA2 += val * val;
            tGx[k] = g1;
            tGy[k] = g2;
            sumGx += g1;
            sumGy += g2;
            sumGxT += g1 * val;
            sumGyT += g2 * val;
            a += g1 * g1;
            b += g1 * g2;
            c += g2 * g2;
          }
        }
      } else {
        for (let dy = -r; dy <= r; dy++) {
          for (let dx = -r; dx <= r; dx++, k++) {
            const val = sampleClamped(img, w, h, sx + dx, sy + dy);
            const g1 = sampleClamped(gx, w, h, sx + dx, sy + dy);
            const g2 = sampleClamped(gy, w, h, sx + dx, sy + dy);
            tI[k] = val;
            sumA += val;
            sumA2 += val * val;
            tGx[k] = g1;
            tGy[k] = g2;
            sumGx += g1;
            sumGy += g2;
            sumGxT += g1 * val;
            sumGyT += g2 * val;
            a += g1 * g1;
            b += g1 * g2;
            c += g2 * g2;
          }
        }
      }

      const disc = Math.sqrt((a - c) * (a - c) + 4 * b * b);
      const lMax = (a + c + disc) * 0.5 * invArea;
      const lMin = (a + c - disc) * 0.5 * invArea;

      let aSolve = a;
      let cSolve = c;
      let detSolve = a * c - b * b;

      if (reg > 0) {
        if (lMax < p.minEigen || a + c <= 1e-6) {
          if (level === 0) ok = false;
          continue;
        }
        if (lMin < p.minEigen * 1.5) {
          const lam = reg * Math.max(1, (a + c) * 0.04);
          aSolve = a + lam;
          cSolve = c + lam;
          detSolve = aSolve * cSolve - b * b;
        }
        if (detSolve <= 1e-8) {
          if (level === 0) ok = false;
          continue;
        }
      } else {
        if (lMin < p.minEigen || detSolve <= 1e-8) {
          if (level === 0) ok = false;
          continue;
        }
      }

      const invDet = 1 / detSolve;
      const meanA = sumA * invArea;
      const varA = Math.max(0, sumA2 - sumA * meanA);
      const stdA = Math.sqrt(varA * invArea);
      const imgB = LB.img;
      const bStepRow = bw - side;
      let ldx = 0;
      let ldy = 0;
      let lastBias = 0;
      let lastGain = 1;

      for (let it = 0; it < p.iterations; it++) {
        if (nx < -r || ny < -r || nx >= bw + r || ny >= bh + r) break;
        const jx = Math.floor(nx);
        const jy = Math.floor(ny);
        const gxf = nx - jx;
        const gyf = ny - jy;
        let sumB = 0;
        let sumB2 = 0;
        let sumGxB = 0;
        let sumGyB = 0;
        k = 0;
        if (jx - r >= 0 && jy - r >= 0 && jx + r + 1 < bw && jy + r + 1 < bh) {
          const omx = 1 - gxf;
          const omy = 1 - gyf;
          const w00 = omx * omy;
          const w01 = gxf * omy;
          const w10 = omx * gyf;
          const w11 = gxf * gyf;
          let o = (jy - r) * bw + jx - r;
          for (let dy = 0; dy < side; dy++, o += bStepRow) {
            for (let dx = 0; dx < side; dx++, o++, k++) {
              const o1 = o + bw;
              const v = imgB[o] * w00 + imgB[o + 1] * w01 + imgB[o1] * w10 + imgB[o1 + 1] * w11;
              sumB += v;
              sumB2 += v * v;
              sumGxB += tGx[k] * v;
              sumGyB += tGy[k] * v;
            }
          }
        } else {
          for (let dy = -r; dy <= r; dy++) {
            for (let dx = -r; dx <= r; dx++, k++) {
              const v = sampleClamped(imgB, bw, bh, nx + dx, ny + dy);
              sumB += v;
              sumB2 += v * v;
              sumGxB += tGx[k] * v;
              sumGyB += tGy[k] * v;
            }
          }
        }

        const meanB = sumB * invArea;
        const varB = Math.max(0, sumB2 - sumB * meanB);
        const stdB = Math.sqrt(varB * invArea);
        const gain = stdA > 2.5 && stdB > 2.5 ? Math.min(1.5, Math.max(0.65, stdA / stdB)) : 1;
        lastGain = gain;
        lastBias = meanA - gain * meanB;

        const sumX = gain * sumGxB + lastBias * sumGx - sumGxT;
        const sumY = gain * sumGyB + lastBias * sumGy - sumGyT;

        let ddx = (b * sumY - cSolve * sumX) * invDet;
        let ddy = (b * sumX - aSolve * sumY) * invDet;
        const stepLen = Math.hypot(ddx, ddy);
        if (stepLen > stepMax) {
          const invS = stepMax / stepLen;
          ddx *= invS;
          ddy *= invS;
        }
        nx += ddx;
        ny += ddy;
        if (ddx * ddx + ddy * ddy <= eps2) break;
        if (it > 0 && Math.abs(ddx + ldx) < 0.01 && Math.abs(ddy + ldy) < 0.01) {
          nx -= ddx * 0.5;
          ny -= ddy * 0.5;
          break;
        }
        ldx = ddx;
        ldy = ddy;
      }

      if (level === 0) {
        if (!(nx >= 0 && ny >= 0 && nx <= bw - 1 && ny <= bh - 1)) {
          ok = false;
          break;
        }
        let acc = 0;
        k = 0;
        const fx0 = Math.floor(nx);
        const fy0 = Math.floor(ny);
        if (fx0 - r >= 0 && fy0 - r >= 0 && fx0 + r + 1 < bw && fy0 + r + 1 < bh) {
          const fxf = nx - fx0;
          const fyf = ny - fy0;
          const w00 = (1 - fxf) * (1 - fyf);
          const w01 = fxf * (1 - fyf);
          const w10 = (1 - fxf) * fyf;
          const w11 = fxf * fyf;
          for (let dy = -r; dy <= r; dy += 2) {
            const row0 = (fy0 + dy) * bw + fx0;
            const row1 = row0 + bw;
            const tRow = (dy + r) * side + r;
            for (let dx = -r; dx <= r; dx += 2) {
              const o0 = row0 + dx;
              const o1 = row1 + dx;
              const val = imgB[o0] * w00 + imgB[o0 + 1] * w01 + imgB[o1] * w10 + imgB[o1 + 1] * w11;
              acc += Math.abs(lastGain * val + lastBias - tI[tRow + dx]);
              k++;
            }
          }
        } else {
          for (let dy = -r; dy <= r; dy += 2) {
            for (let dx = -r; dx <= r; dx += 2) {
              acc += Math.abs(lastGain * sampleClamped(imgB, bw, bh, nx + dx, ny + dy) + lastBias - tI[(dy + r) * side + dx + r]);
              k++;
            }
          }
        }
        photo = acc / k;
        ok = true;
      }
    }

    if (ok) {
      out[i * 2] = nx;
      out[i * 2 + 1] = ny;
      status[i] = 1;
      err[i] = photo;
    } else {
      out[i * 2] = px;
      out[i * 2 + 1] = py;
      status[i] = 0;
      err[i] = 1e6;
    }
  }
}

export interface CornerOptions {
  max: number;
  /** fraction of the strongest response a corner must reach */
  quality: number;
  minDist: number;
  /** bounding box to search (level-0 px) */
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  /** optional predicate (region shape / mask) */
  accept?: (x: number, y: number) => boolean;
  /** existing points to keep away from (interleaved), and how many */
  existing?: Float32Array;
  nExisting?: number;
}

/**
 * Spatial-balanced Shi–Tomasi corners: computes 3×3 structure tensor minor eigenvalue, selects local maxima
 * across 4×4 spatial buckets (so one bright corner doesn't starve the rest of the object), and enforces `minDist`
 * with a zero-allocation flat spatial hash grid.
 */
export function detectCorners(L: Level, o: CornerOptions): Float32Array {
  ensureGradients(L);
  const { w, h } = L;
  const gx = L.gx!;
  const gy = L.gy!;
  const x0 = Math.max(2, Math.floor(o.x0));
  const y0 = Math.max(2, Math.floor(o.y0));
  const x1 = Math.min(w - 3, Math.ceil(o.x1));
  const y1 = Math.min(h - 3, Math.ceil(o.y1));
  const bw = x1 - x0 + 1;
  const bh = y1 - y0 + 1;
  if (bw < 3 || bh < 3 || o.max <= 0) return new Float32Array(0);

  const respSize = bw * bh;
  if (dcResp.length < respSize) dcResp = new Float32Array(respSize);
  const resp = dcResp;
  let maxR = 0;
  for (let y = y0; y <= y1; y++) {
    const r0 = (y - 1) * w;
    const r1 = y * w;
    const r2 = (y + 1) * w;
    const outRow = (y - y0) * bw;
    for (let x = x0; x <= x1; x++) {
      const i0 = r0 + x, i1 = r1 + x, i2 = r2 + x;
      const g100 = gx[i0 - 1], g200 = gy[i0 - 1];
      const g101 = gx[i0], g201 = gy[i0];
      const g102 = gx[i0 + 1], g202 = gy[i0 + 1];
      const g110 = gx[i1 - 1], g210 = gy[i1 - 1];
      const g111 = gx[i1], g211 = gy[i1];
      const g112 = gx[i1 + 1], g212 = gy[i1 + 1];
      const g120 = gx[i2 - 1], g220 = gy[i2 - 1];
      const g121 = gx[i2], g221 = gy[i2];
      const g122 = gx[i2 + 1], g222 = gy[i2 + 1];
      const a =
        g100 * g100 + g101 * g101 + g102 * g102 +
        g110 * g110 + g111 * g111 + g112 * g112 +
        g120 * g120 + g121 * g121 + g122 * g122;
      const b =
        g100 * g200 + g101 * g201 + g102 * g202 +
        g110 * g210 + g111 * g211 + g112 * g212 +
        g120 * g220 + g121 * g221 + g122 * g222;
      const c =
        g200 * g200 + g201 * g201 + g202 * g202 +
        g210 * g210 + g211 * g211 + g212 * g212 +
        g220 * g220 + g221 * g221 + g222 * g222;
      const e = (a + c - Math.sqrt((a - c) * (a - c) + 4 * b * b)) * 0.5;
      resp[outRow + (x - x0)] = e;
      if (e > maxR) maxR = e;
    }
  }
  if (maxR <= 1e-6) return new Float32Array(0);

  // Per-bucket adaptive threshold blended with global threshold so softer areas still yield keypoints
  const B = 4;
  dcBucketMax.fill(0);
  const bucketMax = dcBucketMax;
  for (let y = 1; y < bh - 1; y++) {
    const by = Math.min(B - 1, ((y * B) / bh) | 0);
    const row = y * bw;
    const byB = by * B;
    for (let x = 1; x < bw - 1; x++) {
      const v = resp[row + x];
      const bx = Math.min(B - 1, ((x * B) / bw) | 0);
      const bi = byB + bx;
      if (v > bucketMax[bi]) bucketMax[bi] = v;
    }
  }

  const globalFloor = Math.max(4, Math.min(maxR * o.quality, 42));
  for (let bi = 0; bi < 16; bi++) dcBuckets[bi].length = 0;
  for (let y = 1; y < bh - 1; y++) {
    const by = Math.min(B - 1, ((y * B) / bh) | 0);
    const row = y * bw;
    const byB = by * B;
    for (let x = 1; x < bw - 1; x++) {
      const i = row + x;
      const v = resp[i];
      if (v < 3) continue;
      if (
        v < resp[i - 1] ||
        v < resp[i + 1] ||
        v < resp[i - bw] ||
        v < resp[i + bw] ||
        v < resp[i - bw - 1] ||
        v < resp[i - bw + 1] ||
        v < resp[i + bw - 1] ||
        v < resp[i + bw + 1]
      ) {
        continue;
      }
      const bx = Math.min(B - 1, ((x * B) / bw) | 0);
      const bi = byB + bx;
      const thr = Math.min(globalFloor, Math.max(3.5, bucketMax[bi] * o.quality));
      if (v < thr) continue;
      if (o.accept && !o.accept(x + x0, y + y0)) continue;
      dcBuckets[bi].push(i);
    }
  }

  for (let bi = 0; bi < B * B; bi++) {
    if (dcBuckets[bi].length > 1) dcBuckets[bi].sort((p, q) => resp[q] - resp[p]);
  }

  // Flat linked-list spatial hash grid for fast minDist NMS without Map allocations
  const cell = Math.max(1, o.minDist);
  const gw = Math.ceil(w / cell) + 1;
  const gh = Math.ceil(h / cell) + 1;
  const gridSize = gw * gh;
  const ne = o.existing ? (o.nExisting ?? (o.existing.length >> 1)) : 0;
  const maxNodes = ne + o.max;
  if (dcHead.length < gridSize) dcHead = new Int32Array(gridSize);
  dcHead.fill(-1, 0, gridSize);
  if (dcNext.length < maxNodes) {
    dcNext = new Int32Array(maxNodes);
    dcPx = new Float32Array(maxNodes);
    dcPy = new Float32Array(maxNodes);
  }
  const head = dcHead;
  const next = dcNext;
  const pxBuf = dcPx;
  const pyBuf = dcPy;
  let nodeCount = 0;
  const d2Min = o.minDist * o.minDist;

  const put = (x: number, y: number) => {
    if (nodeCount >= maxNodes) return;
    const gx = Math.min(gw - 1, Math.max(0, Math.floor(x / cell)));
    const gy = Math.min(gh - 1, Math.max(0, Math.floor(y / cell)));
    const key = gy * gw + gx;
    const id = nodeCount++;
    pxBuf[id] = x;
    pyBuf[id] = y;
    next[id] = head[key];
    head[key] = id;
  };

  const free = (x: number, y: number) => {
    const gx = Math.floor(x / cell);
    const gy = Math.floor(y / cell);
    const yStart = Math.max(0, gy - 1);
    const yEnd = Math.min(gh - 1, gy + 1);
    const xStart = Math.max(0, gx - 1);
    const xEnd = Math.min(gw - 1, gx + 1);
    for (let yy = yStart; yy <= yEnd; yy++) {
      for (let xx = xStart; xx <= xEnd; xx++) {
        let id = head[yy * gw + xx];
        while (id !== -1) {
          const dx = pxBuf[id] - x;
          const dy = pyBuf[id] - y;
          if (dx * dx + dy * dy < d2Min) return false;
          id = next[id];
        }
      }
    }
    return true;
  };

  if (o.existing) {
    for (let k = 0; k < ne; k++) put(o.existing[k * 2], o.existing[k * 2 + 1]);
  }

  const out: number[] = [];
  dcCursors.fill(0);
  const cursors = dcCursors;
  let progressed = true;
  while (out.length < o.max * 2 && progressed) {
    progressed = false;
    for (let bi = 0; bi < B * B && out.length < o.max * 2; bi++) {
      const list = dcBuckets[bi];
      while (cursors[bi] < list.length) {
        const i = list[cursors[bi]++];
        const lx = i % bw;
        const ly = Math.floor(i / bw);
        let sx = lx + x0;
        let sy = ly + y0;
        if (!free(sx, sy)) continue;
        // 1D quadratic sub-pixel peak refinement along x & y inside 3×3 response
        if (lx > 0 && lx < bw - 1 && ly > 0 && ly < bh - 1) {
          const c = resp[i];
          const dxDen = resp[i - 1] - 2 * c + resp[i + 1];
          if (dxDen < -1e-6) {
            const ox = (0.5 * (resp[i - 1] - resp[i + 1])) / dxDen;
            if (Math.abs(ox) < 0.5) sx += ox;
          }
          const dyDen = resp[i - bw] - 2 * c + resp[i + bw];
          if (dyDen < -1e-6) {
            const oy = (0.5 * (resp[i - bw] - resp[i + bw])) / dyDen;
            if (Math.abs(oy) < 0.5) sy += oy;
          }
        }
        put(sx, sy);
        out.push(sx, sy);
        progressed = true;
        break;
      }
    }
  }
  return new Float32Array(out);
}

// ───────────────────────────── template matching ─────────────────────────────

/** Sample an S×S patch through a quad (bilinear in the quad's own frame) and normalise it to zero mean / unit norm. */
export function extractPatch(
  L: Level,
  q: ArrayLike<number>,
  S: number,
  out: Float32Array = new Float32Array(S * S),
  dx = 0,
  dy = 0,
): { patch: Float32Array; std: number } {
  let sum = 0;
  let k = 0;
  const invS = 1 / S;
  const q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3], q4 = q[4], q5 = q[5], q6 = q[6], q7 = q[7];
  for (let j = 0; j < S; j++) {
    const v = (j + 0.5) * invS;
    const lx = q0 + (q6 - q0) * v + dx;
    const ly = q1 + (q7 - q1) * v + dy;
    const rx = q2 + (q4 - q2) * v + dx;
    const ry = q3 + (q5 - q3) * v + dy;
    const vx = rx - lx;
    const vy = ry - ly;
    for (let i = 0; i < S; i++, k++) {
      const u = (i + 0.5) * invS;
      const val = sampleClamped(L.img, L.w, L.h, lx + vx * u, ly + vy * u);
      out[k] = val;
      sum += val;
    }
  }
  const mean = sum / k;
  let sq = 0;
  for (let i = 0; i < k; i++) {
    const v = out[i] - mean;
    out[i] = v;
    sq += v * v;
  }
  const norm = Math.sqrt(sq);
  if (norm > 1e-6) {
    const invNorm = 1 / norm;
    for (let i = 0; i < k; i++) out[i] *= invNorm;
  }
  return { patch: out, std: norm / Math.sqrt(k) };
}

export function correlate(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

let stScratch = new Float32Array(0);
const ST_CS = 9;
const stCoarseTpl = new Float32Array(ST_CS * ST_CS);
const stCoarseAlt = new Float32Array(ST_CS * ST_CS);
const stCoarseCand = new Float32Array(ST_CS * ST_CS);

function downsampleTplZeroMean(src: Float32Array, S: number, dst: Float32Array, cs: number): boolean {
  let mean = 0;
  for (let y = 0; y < cs; y++) {
    const sy = Math.min(S - 1, Math.floor(((y + 0.5) * S) / cs));
    const r = sy * S;
    for (let x = 0; x < cs; x++) {
      const sx = Math.min(S - 1, Math.floor(((x + 0.5) * S) / cs));
      const v = src[r + sx];
      dst[y * cs + x] = v;
      mean += v;
    }
  }
  mean /= cs * cs;
  let sq = 0;
  for (let i = 0; i < cs * cs; i++) {
    const v = dst[i] - mean;
    dst[i] = v;
    sq += v * v;
  }
  if (sq <= 1e-8) return false;
  const inv = 1 / Math.sqrt(sq);
  for (let i = 0; i < cs * cs; i++) dst[i] *= inv;
  return true;
}

/**
 * Fast 2-stage coarse-to-fine bounded re-detection: sweeps a compact 9×9 template over ±radius (~8× faster),
 * keeps the top 4 spatial peaks, then refines with full S×S correlation + 1px sub-pixel polish.
 */
export function searchTemplate(
  L: Level,
  q: ArrayLike<number>,
  tpl: Float32Array,
  S: number,
  radius: number,
  step: number,
  tplAlt?: Float32Array | null,
): { dx: number; dy: number; score: number } {
  const len = S * S;
  if (stScratch.length < len) stScratch = new Float32Array(len);
  const scratch = stScratch.subarray(0, len);
  const coarseStep = Math.max(1.5, Math.min(4.0, step * 1.1));

  let best = { dx: 0, dy: 0, score: -1 };
  const evalFull = (dx: number, dy: number): number => {
    const { patch, std } = extractPatch(L, q, S, scratch, dx, dy);
    if (std < 1.0) return -1;
    let sc = correlate(patch, tpl);
    if (tplAlt) {
      const scAlt = correlate(patch, tplAlt) * 0.97;
      if (scAlt > sc) sc = scAlt;
    }
    return sc;
  };

  const scan = (cx: number, cy: number, rad: number, st: number) => {
    for (let dy = cy - rad; dy <= cy + rad + 1e-6; dy += st) {
      for (let dx = cx - rad; dx <= cx + rad + 1e-6; dx += st) {
        const sc = evalFull(dx, dy);
        if (sc > best.score) best = { dx, dy, score: sc };
      }
    }
  };

  const useCoarse = radius / coarseStep > 8 && S >= 14 && downsampleTplZeroMean(tpl, S, stCoarseTpl, ST_CS);
  const hasAlt = useCoarse && tplAlt ? downsampleTplZeroMean(tplAlt, S, stCoarseAlt, ST_CS) : false;

  if (useCoarse) {
    const invCs = 1 / ST_CS;
    const cs2 = ST_CS * ST_CS;
    const { img, w, h } = L;
    const q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3], q4 = q[4], q5 = q[5], q6 = q[6], q7 = q[7];
    const topDx = [0, 0, 0, 0];
    const topDy = [0, 0, 0, 0];
    const topSc = [-Infinity, -Infinity, -Infinity, -Infinity];

    for (let dy = -radius; dy <= radius + 1e-6; dy += coarseStep) {
      for (let dx = -radius; dx <= radius + 1e-6; dx += coarseStep) {
        let sum = 0;
        let k = 0;
        for (let j = 0; j < ST_CS; j++) {
          const v = (j + 0.5) * invCs;
          const lx = q0 + (q6 - q0) * v + dx;
          const ly = q1 + (q7 - q1) * v + dy;
          const vx = q2 + (q4 - q2) * v + dx - lx;
          const vy = q3 + (q5 - q3) * v + dy - ly;
          for (let i = 0; i < ST_CS; i++, k++) {
            const u = (i + 0.5) * invCs;
            const val = sampleClamped(img, w, h, lx + vx * u, ly + vy * u);
            stCoarseCand[k] = val;
            sum += val;
          }
        }
        const mean = sum / cs2;
        let sq = 0, d0 = 0, dA = 0;
        for (let i = 0; i < cs2; i++) {
          const dv = stCoarseCand[i] - mean;
          sq += dv * dv;
          d0 += dv * stCoarseTpl[i];
          if (hasAlt) dA += dv * stCoarseAlt[i];
        }
        if (sq <= cs2) continue;
        const inv = 1 / Math.sqrt(sq);
        let sc = d0 * inv;
        if (hasAlt && dA * inv * 0.97 > sc) sc = dA * inv * 0.97;
        for (let t = 0; t < 4; t++) {
          if (sc > topSc[t]) {
            for (let m = 3; m > t; m--) {
              topSc[m] = topSc[m - 1];
              topDx[m] = topDx[m - 1];
              topDy[m] = topDy[m - 1];
            }
            topSc[t] = sc;
            topDx[t] = dx;
            topDy[t] = dy;
            break;
          }
        }
      }
    }
    const midStep = Math.max(1, coarseStep * 0.5);
    for (let t = 0; t < 4; t++) {
      if (Number.isFinite(topSc[t])) scan(topDx[t], topDy[t], coarseStep, midStep);
    }
    if (best.score > -1 && midStep > 1) scan(best.dx, best.dy, midStep * 1.1, 1);
  } else {
    scan(0, 0, radius, Math.max(1.25, Math.min(3.5, step * 0.9)));
    if (best.score > -1) {
      const midStep = Math.max(1, coarseStep * 0.45);
      scan(best.dx, best.dy, coarseStep, midStep);
      if (midStep > 1) scan(best.dx, best.dy, midStep * 1.1, 1);
    }
  }
  return best;
}
