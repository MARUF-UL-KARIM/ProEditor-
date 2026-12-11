// Phase correlation — an FFT-based translation sensor for the trackers.
//
// Why this is here: the neural score map can only see what fits inside its search crop, and a patch search can be
// fooled by brightness changes or by a target that is smeared by motion blur. Phase correlation has neither
// weakness — it whitens the spectrum, so gain/exposure changes and blur barely move the peak, and it measures any
// displacement up to half the window in one shot. It is a *sensor*, not a tracker: it never decides where the
// target is, it only tells the tracker how far the picture (or the target's neighbourhood) moved since the last
// frame so the search window can be led to the right place.
//
// Two instances are used:
//   • global — the whole frame, i.e. camera shake / pan;
//   • local  — a window around the target, i.e. the target's own motion, however fast.
import type { TrackerFrame } from './pointTracker';

export interface Shift {
  /** content moved by (dx, dy) frame pixels between the previous and the current frame */
  dx: number;
  dy: number;
  /** height of the correlation peak, 0–1 */
  peak: number;
  /** peak-to-sidelobe ratio: how much the peak stands out from the rest of the surface */
  psr: number;
  /** true when the peak is strong and unambiguous enough to be used as a prediction */
  ok: boolean;
}

const TWO_PI = Math.PI * 2;

/** In-place iterative radix-2 FFT over one axis of an n×n complex image (rows when `axis` is 0, columns when 1). */
class Fft2 {
  readonly n: number;
  private rev: Uint16Array;
  private wr: Float32Array;
  private wi: Float32Array;
  private cr: Float32Array;
  private ci: Float32Array;

  constructor(n: number) {
    if (n & (n - 1)) throw new Error('phase correlation size must be a power of two');
    this.n = n;
    const bits = Math.round(Math.log2(n));
    this.rev = new Uint16Array(n);
    for (let i = 0; i < n; i++) {
      let r = 0;
      for (let b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
      this.rev[i] = r;
    }
    // twiddles for the forward transform (e^{-2πik/n}); the inverse uses the conjugate
    this.wr = new Float32Array(n >> 1);
    this.wi = new Float32Array(n >> 1);
    for (let k = 0; k < n >> 1; k++) {
      this.wr[k] = Math.cos((TWO_PI * k) / n);
      this.wi[k] = -Math.sin((TWO_PI * k) / n);
    }
    this.cr = new Float32Array(n);
    this.ci = new Float32Array(n);
  }

  private pass(re: Float32Array, im: Float32Array, offset: number, stride: number, inverse: boolean) {
    const n = this.n;
    const rev = this.rev;
    const wr = this.wr;
    const wi = this.wi;
    const sign = inverse ? -1 : 1;
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) {
        const a = offset + i * stride;
        const b = offset + j * stride;
        const tr = re[a];
        const ti = im[a];
        re[a] = re[b];
        im[a] = im[b];
        re[b] = tr;
        im[b] = ti;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const half = len >> 1;
      const step = n / len;
      for (let i = 0; i < n; i += len) {
        for (let k = 0; k < half; k++) {
          const idx = k * step;
          const c = wr[idx];
          const s = wi[idx] * sign;
          const a = offset + (i + k) * stride;
          const b = a + half * stride;
          const rb = re[b];
          const ib = im[b];
          const tr = rb * c - ib * s;
          const ti = rb * s + ib * c;
          re[b] = re[a] - tr;
          im[b] = im[a] - ti;
          re[a] += tr;
          im[a] += ti;
        }
      }
    }
  }

  transform(re: Float32Array, im: Float32Array, inverse: boolean) {
    const n = this.n;
    const cr = this.cr;
    const ci = this.ci;
    for (let y = 0; y < n; y++) this.pass(re, im, y * n, 1, inverse);
    for (let x = 0; x < n; x++) {
      for (let y = 0; y < n; y++) {
        const p = y * n + x;
        cr[y] = re[p];
        ci[y] = im[p];
      }
      this.pass(cr, ci, 0, 1, inverse);
      for (let y = 0; y < n; y++) {
        const p = y * n + x;
        re[p] = cr[y];
        im[p] = ci[y];
      }
    }
    if (inverse) {
      const k = 1 / (n * n);
      for (let i = 0; i < n * n; i++) {
        re[i] *= k;
        im[i] *= k;
      }
    }
  }
}

/**
 * One phase-correlation window. Feed it the same rectangle of every frame; it keeps the previous spectrum so each
 * frame costs one forward and one inverse transform.
 */
export class PhaseWindow {
  readonly n: number;
  private fft: Fft2;
  private hann: Float32Array;
  private pr = new Float32Array(0);
  private pi = new Float32Array(0);
  private cr = new Float32Array(0);
  private ci = new Float32Array(0);
  private has = false;
  /** frame pixels per sample, per axis */
  scaleX = 1;
  scaleY = 1;

  constructor(n: number) {
    this.n = n;
    this.fft = new Fft2(n);
    const len = n * n;
    this.pr = new Float32Array(len);
    this.pi = new Float32Array(len);
    this.cr = new Float32Array(len);
    this.ci = new Float32Array(len);
    const h1 = new Float32Array(n);
    for (let i = 0; i < n; i++) h1[i] = 0.5 - 0.5 * Math.cos((TWO_PI * i) / (n - 1));
    this.hann = new Float32Array(len);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) this.hann[y * n + x] = h1[y] * h1[x];
  }

  reset() {
    this.has = false;
  }

  /** Store the spectrum of a window without correlating it (used when the window itself has moved). */
  setReference(samples: Float32Array): void {
    const len = this.n * this.n;
    const cr = this.cr;
    const ci = this.ci;
    const hann = this.hann;
    let mean = 0;
    for (let i = 0; i < len; i++) mean += samples[i];
    mean /= len;
    for (let i = 0; i < len; i++) {
      cr[i] = (samples[i] - mean) * hann[i];
      ci[i] = 0;
    }
    this.fft.transform(cr, ci, false);
    this.pr.set(cr);
    this.pi.set(ci);
    this.has = true;
  }

  /**
   * `samples` is an n×n luma image of the tracked rectangle. Returns how far the content of that rectangle moved
   * since the previous call, or null on the very first call.
   */
  update(samples: Float32Array): Shift | null {
    const n = this.n;
    const len = n * n;
    const cr = this.cr;
    const ci = this.ci;
    const hann = this.hann;
    // remove the mean, then window: the Hann taper is what keeps frame edges from smearing the peak
    let mean = 0;
    for (let i = 0; i < len; i++) mean += samples[i];
    mean /= len;
    for (let i = 0; i < len; i++) {
      cr[i] = (samples[i] - mean) * hann[i];
      ci[i] = 0;
    }
    this.fft.transform(cr, ci, false);

    let out: Shift | null = null;
    if (this.has) {
      const pr = this.pr;
      const pi = this.pi;
      for (let i = 0; i < len; i++) {
        // Save current frame's forward spectrum while correlating against previous frame's conjugate
        const crv = cr[i], civ = ci[i], prv = pr[i], piv = pi[i];
        pr[i] = crv;
        pi[i] = civ;
        const xr = crv * prv + civ * piv;
        const xi = civ * prv - crv * piv;
        const m = Math.sqrt(xr * xr + xi * xi) + 1e-6;
        cr[i] = xr / m;
        ci[i] = xi / m;
      }
      cr[0] = 0;
      ci[0] = 0;
      this.fft.transform(cr, ci, true);

      let best = 0;
      let bestV = -Infinity;
      let sum = 0;
      let sum2 = 0;
      for (let i = 0; i < len; i++) {
        const v = cr[i];
        sum += v;
        sum2 += v * v;
        if (v > bestV) {
          bestV = v;
          best = i;
        }
      }
      const by = (best / n) | 0;
      const bx = best - by * n;
      let cnt = len;
      const yMin = by - 2 < 0 ? 0 : by - 2;
      const yMax = by + 2 >= n ? n - 1 : by + 2;
      const xMin = bx - 2 < 0 ? 0 : bx - 2;
      const xMax = bx + 2 >= n ? n - 1 : bx + 2;
      for (let y = yMin; y <= yMax; y++) {
        const row = y * n;
        for (let x = xMin; x <= xMax; x++) {
          const v = cr[row + x];
          sum -= v;
          sum2 -= v * v;
          cnt--;
        }
      }
      const mu = cnt ? sum / cnt : 0;
      const sd = cnt ? Math.sqrt(Math.max(1e-9, sum2 / cnt - mu * mu)) : 1;
      const psr = (bestV - mu) / sd;

      // parabolic sub-sample refinement (circular neighbours)
      const xl = cr[by * n + ((bx + n - 1) % n)];
      const xr2 = cr[by * n + ((bx + 1) % n)];
      const yu = cr[((by + n - 1) % n) * n + bx];
      const yd = cr[((by + 1) % n) * n + bx];
      const denX = xl - 2 * bestV + xr2;
      const denY = yu - 2 * bestV + yd;
      const subX = denX < -1e-6 ? Math.max(-0.5, Math.min(0.5, (0.5 * (xl - xr2)) / denX)) : 0;
      const subY = denY < -1e-6 ? Math.max(-0.5, Math.min(0.5, (0.5 * (yu - yd)) / denY)) : 0;

      let sx = bx + subX;
      let sy = by + subY;
      if (sx > n / 2) sx -= n;
      if (sx < -n / 2) sx += n;
      if (sy > n / 2) sy -= n;
      if (sy < -n / 2) sy += n;
      out = { dx: sx * this.scaleX, dy: sy * this.scaleY, peak: bestV, psr, ok: bestV >= 0.05 && psr >= 6 };
    } else {
      this.pr.set(cr);
      this.pi.set(ci);
      this.has = true;
    }

    return out;
  }
}

let srXOff = new Int32Array(0);
let srYRow = new Int32Array(0);

/**
 * Fill `out` (n×n) with the luma of the frame rectangle centred on (cx, cy) with half-extents (hx, hy).
 * Uses up to 2×2 footprint taps so coarse downscales avoid texture aliasing at low CPU cost.
 */
export function sampleRect(rgba: Uint8ClampedArray | Uint8Array, fw: number, fh: number, cx: number, cy: number, hx: number, hy: number, n: number, out: Float32Array): void {
  const sx = (2 * hx) / n;
  const sy = (2 * hy) / n;
  const x0 = cx - hx;
  const y0 = cy - hy;
  const tapsX = sx >= 6.0 ? 4 : sx >= 3.0 ? 3 : sx >= 1.7 ? 2 : 1;
  const tapsY = sy >= 6.0 ? 4 : sy >= 3.0 ? 3 : sy >= 1.7 ? 2 : 1;
  const maxX = fw - 1;
  const maxY = fh - 1;
  const inv = 0.00390625 / (tapsX * tapsY);

  const needX = n * tapsX;
  const needY = n * tapsY;
  if (srXOff.length < needX) srXOff = new Int32Array(needX);
  if (srYRow.length < needY) srYRow = new Int32Array(needY);

  for (let i = 0; i < n; i++) {
    const baseX = x0 + (i + 0.5) * sx;
    const dst = i * tapsX;
    for (let tx = 0; tx < tapsX; tx++) {
      let px = Math.round(baseX + ((tx + 0.5) / tapsX - 0.5) * sx);
      if (px < 0) px = 0;
      else if (px > maxX) px = maxX;
      srXOff[dst + tx] = px << 2;
    }
  }
  for (let j = 0; j < n; j++) {
    const baseY = y0 + (j + 0.5) * sy;
    const dst = j * tapsY;
    for (let ty = 0; ty < tapsY; ty++) {
      let py = Math.round(baseY + ((ty + 0.5) / tapsY - 0.5) * sy);
      if (py < 0) py = 0;
      else if (py > maxY) py = maxY;
      srYRow[dst + ty] = (py * fw) << 2;
    }
  }

  if (tapsX === 1 && tapsY === 1) {
    for (let j = 0; j < n; j++) {
      const dst = j * n;
      const row = srYRow[j];
      for (let i = 0; i < n; i++) {
        const p = row + srXOff[i];
        out[dst + i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) * inv;
      }
    }
    return;
  }

  if (tapsX === 2 && tapsY === 2) {
    for (let j = 0; j < n; j++) {
      const dst = j * n;
      const yBase = j << 1;
      const r0 = srYRow[yBase];
      const r1 = srYRow[yBase + 1];
      for (let i = 0; i < n; i++) {
        const xBase = i << 1;
        const x0o = srXOff[xBase];
        const x1o = srXOff[xBase + 1];
        const p00 = r0 + x0o;
        const p01 = r0 + x1o;
        const p10 = r1 + x0o;
        const p11 = r1 + x1o;
        out[dst + i] =
          (77 * (rgba[p00] + rgba[p01] + rgba[p10] + rgba[p11]) +
            150 * (rgba[p00 + 1] + rgba[p01 + 1] + rgba[p10 + 1] + rgba[p11 + 1]) +
            29 * (rgba[p00 + 2] + rgba[p01 + 2] + rgba[p10 + 2] + rgba[p11 + 2])) *
          inv;
      }
    }
    return;
  }

  for (let j = 0; j < n; j++) {
    const dst = j * n;
    const yBase = j * tapsY;
    for (let i = 0; i < n; i++) {
      const xBase = i * tapsX;
      let acc = 0;
      for (let ty = 0; ty < tapsY; ty++) {
        const row = srYRow[yBase + ty];
        for (let tx = 0; tx < tapsX; tx++) {
          const p = row + srXOff[xBase + tx];
          acc += 77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2];
        }
      }
      out[dst + i] = acc * inv;
    }
  }
}

/** Grayscale fast-path equivalent of `sampleRect` reading 0..255 luma directly into 0..1 float output. */
export function sampleRectGray(gray: Float32Array, fw: number, fh: number, cx: number, cy: number, hx: number, hy: number, n: number, out: Float32Array): void {
  const sx = (2 * hx) / n;
  const sy = (2 * hy) / n;
  const x0 = cx - hx;
  const y0 = cy - hy;
  const tapsX = sx >= 6.0 ? 4 : sx >= 3.0 ? 3 : sx >= 1.7 ? 2 : 1;
  const tapsY = sy >= 6.0 ? 4 : sy >= 3.0 ? 3 : sy >= 1.7 ? 2 : 1;
  const maxX = fw - 1;
  const maxY = fh - 1;
  const inv = 0.00390625 / (tapsX * tapsY);

  const needX = n * tapsX;
  const needY = n * tapsY;
  if (srXOff.length < needX) srXOff = new Int32Array(needX);
  if (srYRow.length < needY) srYRow = new Int32Array(needY);

  for (let i = 0; i < n; i++) {
    const baseX = x0 + (i + 0.5) * sx;
    const dst = i * tapsX;
    for (let tx = 0; tx < tapsX; tx++) {
      let px = Math.round(baseX + ((tx + 0.5) / tapsX - 0.5) * sx);
      if (px < 0) px = 0;
      else if (px > maxX) px = maxX;
      srXOff[dst + tx] = px;
    }
  }
  for (let j = 0; j < n; j++) {
    const baseY = y0 + (j + 0.5) * sy;
    const dst = j * tapsY;
    for (let ty = 0; ty < tapsY; ty++) {
      let py = Math.round(baseY + ((ty + 0.5) / tapsY - 0.5) * sy);
      if (py < 0) py = 0;
      else if (py > maxY) py = maxY;
      srYRow[dst + ty] = py * fw;
    }
  }

  if (tapsX === 1 && tapsY === 1) {
    for (let j = 0; j < n; j++) {
      const dst = j * n;
      const row = srYRow[j];
      for (let i = 0; i < n; i++) {
        out[dst + i] = gray[row + srXOff[i]] * inv;
      }
    }
    return;
  }

  if (tapsX === 2 && tapsY === 2) {
    for (let j = 0; j < n; j++) {
      const dst = j * n;
      const yBase = j << 1;
      const r0 = srYRow[yBase];
      const r1 = srYRow[yBase + 1];
      for (let i = 0; i < n; i++) {
        const xBase = i << 1;
        const x0o = srXOff[xBase];
        const x1o = srXOff[xBase + 1];
        out[dst + i] = (gray[r0 + x0o] + gray[r0 + x1o] + gray[r1 + x0o] + gray[r1 + x1o]) * inv;
      }
    }
    return;
  }

  for (let j = 0; j < n; j++) {
    const dst = j * n;
    const yBase = j * tapsY;
    for (let i = 0; i < n; i++) {
      const xBase = i * tapsX;
      let acc = 0;
      for (let ty = 0; ty < tapsY; ty++) {
        const row = srYRow[yBase + ty];
        for (let tx = 0; tx < tapsX; tx++) {
          acc += gray[row + srXOff[xBase + tx]];
        }
      }
      out[dst + i] = acc * inv;
    }
  }
}

const GLOBAL_N = 64;
const LOCAL_N = 32;

function sparseMad(a: Float32Array, b: Float32Array, len: number, step = 5): number {
  let s = 0;
  let c = 0;
  for (let i = 0; i < len; i += step) {
    const d = a[i] - b[i];
    s += d >= 0 ? d : -d;
    c++;
  }
  return c > 0 ? s / c : 1;
}

/**
 * The pixel-motion sensor pair used by the trackers: camera shake from the whole frame and the target's own
 * motion from a window around it. Static camera frames short-circuit the 64² FFT cleanly via sparse L1 check.
 */
export class PixelMotion {
  private global = new PhaseWindow(GLOBAL_N);
  private local = new PhaseWindow(LOCAL_N);
  private gbuf = new Float32Array(GLOBAL_N * GLOBAL_N);
  private prevGbuf = new Float32Array(GLOBAL_N * GLOBAL_N);
  private hasPrevGbuf = false;
  private globalSpecStale = false;
  private lbuf = new Float32Array(LOCAL_N * LOCAL_N);
  private prevLbuf = new Float32Array(LOCAL_N * LOCAL_N);
  private hasPrevLbuf = false;
  private localSpecStale = false;
  private lcx = 0;
  private lcy = 0;
  private lhx = 0;
  private lhy = 0;
  private pending = false;
  private globalPending = false;
  private primed = false;
  private prevRgba: Uint8ClampedArray | null = null;
  private prevGray: Float32Array | null = null;
  private prevW = 0;
  private prevH = 0;
  private recentPeak = 0;

  /** last measured camera motion (frame px) */
  gdx = 0;
  gdy = 0;
  gOk = false;
  /** last measured motion of the target's neighbourhood (frame px) */
  ldx = 0;
  ldy = 0;
  lOk = false;
  /** true when the picture itself moved a lot this frame (hand-held shake, whip pan) */
  shake = false;

  reset() {
    this.global.reset();
    this.local.reset();
    this.hasPrevGbuf = false;
    this.globalSpecStale = false;
    this.hasPrevLbuf = false;
    this.localSpecStale = false;
    this.primed = false;
    this.pending = false;
    this.globalPending = false;
    this.prevRgba = null;
    this.prevGray = null;
    this.recentPeak = 0;
    this.gdx = this.gdy = this.ldx = this.ldy = 0;
    this.gOk = this.lOk = false;
    this.shake = false;
  }

  /** First frame: remember the picture without measuring anything. */
  prime(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number): void {
    this.reset();
    this.setLocal(cx, cy, bw, bh, 0);
    this.pending = false;
    this.primed = true;
    this.update(f, Math.max(bw, bh));
  }

  /** Zero-FFT external frame sync: cache frame pointer lazily so calm external frames pay zero FFT cost. */
  syncFast(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number, gdx = 0, gdy = 0, gOk = false): void {
    const size = Math.max(bw, bh);
    this.lcx = cx;
    this.lcy = cy;
    this.lhx = this.lhy = Math.max(12, Math.min(size * 0.9, 160));
    this.primed = true;
    this.pending = true;
    this.globalPending = true;
    this.hasPrevGbuf = false;
    this.hasPrevLbuf = false;
    this.globalSpecStale = false;
    this.localSpecStale = false;
    const hasGray = f.gray.length >= f.w * f.h;
    this.prevGray = hasGray ? f.gray : null;
    this.prevRgba = !hasGray ? f.rgba : null;
    this.prevW = f.w;
    this.prevH = f.h;
    this.gdx = gdx;
    this.gdy = gdy;
    this.gOk = gOk;
    this.shake = gOk && Math.hypot(gdx, gdy) > Math.max(3, size * 0.22);
    this.lOk = false;
  }

  /**
   * Tell the sensor where the target is now. Re-centres the local window once the target drifts far enough from
   * the window centre, preserving the previous spectrum on small smooth moves.
   */
  setLocal(cx: number, cy: number, bw: number, bh: number, expectedMotion: number) {
    const size = Math.max(bw, bh);
    this.recentPeak = Math.max(this.recentPeak * 0.94, expectedMotion);
    const motionReach = Math.max(expectedMotion, this.recentPeak);
    const maxHalf = Math.max(72, Math.min(140, size * 2.6));
    // wide enough to hold tiny targets comfortably plus peak camera shake without diluting target SNR
    const half = Math.max(24, size * 1.15, Math.min(size * 1.15 + motionReach * 1.15, maxHalf));
    const moved = Math.hypot(cx - this.lcx, cy - this.lcy) > Math.max(4, half * 0.16) || Math.abs(half - this.lhx) > this.lhx * 0.22;
    if (moved || !this.primed) {
      this.lcx = cx;
      this.lcy = cy;
      this.lhx = half;
      this.lhy = half;
      this.pending = true;
    }
  }

  /** Measure the motion between the previous frame and this one. */
  update(f: TrackerFrame, targetSize: number): void {
    const hasGray = f.gray.length >= f.w * f.h;
    const rgba = f.rgba;
    if (!hasGray && !rgba) {
      this.gOk = this.lOk = false;
      return;
    }
    // ── camera motion: the whole picture at 64×64 ──
    this.global.scaleX = f.w / GLOBAL_N;
    this.global.scaleY = f.h / GLOBAL_N;
    if (this.globalPending) {
      if (this.prevGray && this.prevW === f.w && this.prevH === f.h) {
        sampleRectGray(this.prevGray, f.w, f.h, f.w * 0.5, f.h * 0.5, f.w * 0.5, f.h * 0.5, GLOBAL_N, this.prevGbuf);
        this.hasPrevGbuf = true;
        this.globalSpecStale = true;
      } else if (this.prevRgba && this.prevW === f.w && this.prevH === f.h) {
        sampleRect(this.prevRgba, f.w, f.h, f.w * 0.5, f.h * 0.5, f.w * 0.5, f.h * 0.5, GLOBAL_N, this.prevGbuf);
        this.hasPrevGbuf = true;
        this.globalSpecStale = true;
      } else {
        this.global.reset();
        this.hasPrevGbuf = false;
        this.globalSpecStale = false;
      }
      this.globalPending = false;
    }
    if (hasGray) sampleRectGray(f.gray, f.w, f.h, f.w * 0.5, f.h * 0.5, f.w * 0.5, f.h * 0.5, GLOBAL_N, this.gbuf);
    else sampleRect(rgba!, f.w, f.h, f.w * 0.5, f.h * 0.5, f.w * 0.5, f.h * 0.5, GLOBAL_N, this.gbuf);
    if (this.hasPrevGbuf && sparseMad(this.gbuf, this.prevGbuf, GLOBAL_N * GLOBAL_N, 5) < 0.0045) {
      // Scene / camera is static (< 1.15/255 avg diff): zero global FFT cost
      this.gdx = 0;
      this.gdy = 0;
      this.gOk = true;
      this.shake = false;
      this.globalSpecStale = true;
    } else {
      if (this.globalSpecStale && this.hasPrevGbuf) {
        this.global.setReference(this.prevGbuf);
        this.globalSpecStale = false;
      }
      const g = this.global.update(this.gbuf);
      if (g) {
        this.gdx = g.dx;
        this.gdy = g.dy;
        this.gOk = g.ok;
        this.shake = g.ok && Math.hypot(g.dx, g.dy) > Math.max(3, targetSize * 0.22);
      }
    }
    this.prevGbuf.set(this.gbuf);
    this.hasPrevGbuf = true;

    // ── target motion: a window around the target at 32×32 ──
    if (!this.primed) {
      this.setLocal(this.lcx, this.lcy, targetSize, targetSize, 0);
      this.primed = true;
    }
    const scaleX = (2 * this.lhx) / LOCAL_N;
    const scaleY = (2 * this.lhy) / LOCAL_N;
    this.local.scaleX = scaleX;
    this.local.scaleY = scaleY;
    if (this.pending) {
      if (this.prevGray && this.prevW === f.w && this.prevH === f.h) {
        sampleRectGray(this.prevGray, f.w, f.h, this.lcx, this.lcy, this.lhx, this.lhy, LOCAL_N, this.prevLbuf);
        this.hasPrevLbuf = true;
        this.localSpecStale = true;
      } else if (this.prevRgba && this.prevW === f.w && this.prevH === f.h) {
        sampleRect(this.prevRgba, f.w, f.h, this.lcx, this.lcy, this.lhx, this.lhy, LOCAL_N, this.prevLbuf);
        this.hasPrevLbuf = true;
        this.localSpecStale = true;
      } else {
        this.local.reset();
        this.hasPrevLbuf = false;
        this.localSpecStale = false;
      }
      this.pending = false;
    }
    if (hasGray) sampleRectGray(f.gray, f.w, f.h, this.lcx, this.lcy, this.lhx, this.lhy, LOCAL_N, this.lbuf);
    else sampleRect(rgba!, f.w, f.h, this.lcx, this.lcy, this.lhx, this.lhy, LOCAL_N, this.lbuf);
    if (this.hasPrevLbuf && sparseMad(this.lbuf, this.prevLbuf, LOCAL_N * LOCAL_N, 4) < 0.005) {
      this.ldx = 0;
      this.ldy = 0;
      this.lOk = true;
      this.localSpecStale = true;
    } else {
      if (this.localSpecStale && this.hasPrevLbuf) {
        this.local.setReference(this.prevLbuf);
        this.localSpecStale = false;
      }
      const l = this.local.update(this.lbuf);
      if (l) {
        this.ldx = l.dx;
        this.ldy = l.dy;
        this.lOk = l.ok;
      } else {
        this.lOk = false;
      }
    }
    this.prevLbuf.set(this.lbuf);
    this.hasPrevLbuf = true;
    this.prevGray = hasGray ? f.gray : null;
    this.prevRgba = !hasGray ? rgba : null;
    this.prevW = f.w;
    this.prevH = f.h;
  }
}
