// Appearance cues for the Strong tracker: dot colours and a depth cue.
//
// EVERY read here is restricted to the tracking circle (the ellipse inscribed in the selector quad). Nothing in
// this module ever looks at the rest of the frame, so turning Strong tracker on costs work proportional to the
// circle — never to the video. When Strong tracker is off, none of this code runs at all.

export const COLOR_BINS = 64; // 4×4×4 RGB
export const LUMA_BINS = 16;
export const SIG_BINS = COLOR_BINS + LUMA_BINS;
/** depth signature: histogram + mean + spread */
export const DEPTH_BINS = 8;
export const DEPTH_LEN = DEPTH_BINS + 2;

export interface Circle {
  cx: number;
  cy: number;
  /** half horizontal axis */
  ex: number;
  ey: number;
  /** half vertical axis */
  fx: number;
  fy: number;
  invDet: number;
  /** bounding box of the ellipse, clipped to the frame */
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/** The circle inscribed in a quad, in frame pixels. */
export function circleOf(quad: ArrayLike<number>, w: number, h: number): Circle | null {
  const cx = (quad[0] + quad[2] + quad[4] + quad[6]) / 4;
  const cy = (quad[1] + quad[3] + quad[5] + quad[7]) / 4;
  const ex = (quad[2] + quad[4] - quad[0] - quad[6]) * 0.25;
  const ey = (quad[3] + quad[5] - quad[1] - quad[7]) * 0.25;
  const fx = (quad[6] + quad[4] - quad[0] - quad[2]) * 0.25;
  const fy = (quad[7] + quad[5] - quad[1] - quad[3]) * 0.25;
  const det = ex * fy - ey * fx;
  if (!(Math.abs(det) > 1e-9)) return null;
  const rx = Math.hypot(ex, fx);
  const ry = Math.hypot(ey, fy);
  return {
    cx,
    cy,
    ex,
    ey,
    fx,
    fy,
    invDet: 1 / det,
    x0: Math.max(0, Math.floor(cx - rx)),
    y0: Math.max(0, Math.floor(cy - ry)),
    x1: Math.min(w - 1, Math.ceil(cx + rx)),
    y1: Math.min(h - 1, Math.ceil(cy + ry)),
  };
}

/** An upright circle of half-size `half` (used by the re-detection scan). */
export function circleAt(cx: number, cy: number, half: number, w: number, h: number): Circle | null {
  return circleOf([cx - half, cy - half, cx + half, cy - half, cx + half, cy + half, cx - half, cy + half], w, h);
}

export function insideCircle(c: Circle, x: number, y: number): boolean {
  const dx = x - c.cx;
  const dy = y - c.cy;
  const u = (dx * c.fy - dy * c.fx) * c.invDet;
  const v = (dy * c.ex - dx * c.ey) * c.invDet;
  return u * u + v * v <= 1;
}

/**
 * Colour signature of the inside of a circle: a centre-weighted RGB (4×4×4) + luma (16) histogram sampled on a
 * `grid`×`grid` lattice that lies strictly inside the ellipse. Returns how many samples were taken.
 */
export function sampleColorSig(
  rgba: Uint8ClampedArray | Uint8Array,
  w: number,
  h: number,
  c: Circle,
  out: Float32Array,
  grid = 10,
): number {
  out.fill(0);
  let wSum = 0;
  let n = 0;
  for (let gy = 0; gy < grid; gy++) {
    const ny = ((gy + 0.5) / grid) * 2 - 1;
    for (let gx = 0; gx < grid; gx++) {
      const nx = ((gx + 0.5) / grid) * 2 - 1;
      const r2 = nx * nx + ny * ny;
      if (r2 > 1) continue;
      const x = Math.round(c.cx + nx * c.ex + ny * c.fx);
      const y = Math.round(c.cy + nx * c.ey + ny * c.fy);
      if (x < 0 || y < 0 || x >= w || y >= h) continue;
      const p = (y * w + x) << 2;
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      const wt = Math.max(0.15, 1 - 0.75 * r2);
      out[((r >> 6) << 4) | ((g >> 6) << 2) | (b >> 6)] += wt * 0.72;
      out[COLOR_BINS + (((77 * r + 150 * g + 29 * b) >> 12) & 15)] += wt * 0.28;
      wSum += wt;
      n++;
    }
  }
  if (wSum > 0) {
    const inv = 1 / wSum;
    for (let i = 0; i < SIG_BINS; i++) out[i] *= inv;
  }
  return n;
}

export function colorSim(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < SIG_BINS; i++) s += Math.sqrt(Math.max(0, a[i]) * Math.max(0, b[i]));
  return s > 1 ? 1 : s;
}

/** Mean colour of a (2r+1)² neighbourhood — the colour of one tracking dot. */
export function dotColorAt(
  rgba: Uint8ClampedArray | Uint8Array,
  w: number,
  h: number,
  x: number,
  y: number,
  out: Float32Array,
  r = 2,
): Float32Array {
  let R = 0;
  let G = 0;
  let B = 0;
  let n = 0;
  const x0 = Math.round(x) - r;
  const y0 = Math.round(y) - r;
  for (let dy = 0; dy <= 2 * r; dy++) {
    const yy = y0 + dy;
    if (yy < 0 || yy >= h) continue;
    for (let dx = 0; dx <= 2 * r; dx++) {
      const xx = x0 + dx;
      if (xx < 0 || xx >= w) continue;
      const p = (yy * w + xx) << 2;
      R += rgba[p];
      G += rgba[p + 1];
      B += rgba[p + 2];
      n++;
    }
  }
  if (n > 0) {
    out[0] = R / n;
    out[1] = G / n;
    out[2] = B / n;
  } else {
    out[0] = out[1] = out[2] = 0;
  }
  return out;
}

/** 0 = identical colour, 1 = completely different (normalised RGB distance). */
export function colorDistance(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const dr = a[0] - b[0];
  const dg = a[1] - b[1];
  const db = a[2] - b[2];
  return Math.min(1, Math.sqrt(dr * dr + dg * dg + db * db) / 220);
}

let depthGray = new Float32Array(0);
let depthMag = new Float32Array(0);
let depthSharp = new Float32Array(0);

/**
 * Depth cue of the inside of a circle. There is no depth sensor and no depth network here: the cue is the classic
 * monocular one — how sharply and contrasty each part of the circle is structured (in-focus, near surfaces keep
 * their high-frequency detail, defocused or far ones do not). It is a *relative* depth ordering inside the
 * circle, which is all the tracker needs to tell the target from what is behind it and to recognise it again.
 */
export class DepthField {
  ox = 0;
  oy = 0;
  w = 0;
  h = 0;
  /** 5×5-smoothed gradient magnitude per pixel of the circle's bounding box */
  sharp: Float32Array = new Float32Array(0);
  gray: Float32Array = new Float32Array(0);

  /** Build the field for one circle. Only the circle's own bounding box is touched. */
  static build(rgba: Uint8ClampedArray | Uint8Array, fw: number, fh: number, c: Circle): DepthField | null {
    const w = c.x1 - c.x0 + 1;
    const h = c.y1 - c.y0 + 1;
    if (w < 6 || h < 6) return null;
    const n = w * h;
    if (depthGray.length < n) {
      depthGray = new Float32Array(n);
      depthMag = new Float32Array(n);
      depthSharp = new Float32Array(n);
    }
    const gray = depthGray.subarray(0, n);
    for (let y = 0; y < h; y++) {
      const src = ((c.y0 + y) * fw + c.x0) << 2;
      const dst = y * w;
      for (let x = 0; x < w; x++) {
        const p = src + (x << 2);
        gray[dst + x] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) * 0.00390625;
      }
    }
    return DepthField.fromSubGray(gray, w, h, c.x0, c.y0);
  }

  /** Fast planar-gray equivalent of `DepthField.build` reading 0..255 luma directly. */
  static buildFromGray(srcGray: Float32Array, fw: number, _fh: number, c: Circle): DepthField | null {
    const w = c.x1 - c.x0 + 1;
    const h = c.y1 - c.y0 + 1;
    if (w < 6 || h < 6) return null;
    const n = w * h;
    if (depthGray.length < n) {
      depthGray = new Float32Array(n);
      depthMag = new Float32Array(n);
      depthSharp = new Float32Array(n);
    }
    const gray = depthGray.subarray(0, n);
    for (let y = 0; y < h; y++) {
      const src = (c.y0 + y) * fw + c.x0;
      const dst = y * w;
      for (let x = 0; x < w; x++) {
        gray[dst + x] = srcGray[src + x] * 0.00390625;
      }
    }
    return DepthField.fromSubGray(gray, w, h, c.x0, c.y0);
  }

  private static fromSubGray(gray: Float32Array, w: number, h: number, ox: number, oy: number): DepthField {
    const n = w * h;
    const mag = depthMag.subarray(0, n);
    const sharp = depthSharp.subarray(0, n);
    mag.fill(0);
    for (let y = 1; y < h - 1; y++) {
      const o = y * w;
      for (let x = 1; x < w - 1; x++) {
        const i = o + x;
        mag[i] = Math.abs(gray[i + 1] - gray[i - 1]) + Math.abs(gray[i + w] - gray[i - w]);
      }
    }
    for (let y = 0; y < h; y++) {
      const o = y * w;
      for (let x = 0; x < w; x++) {
        const a = x > 1 ? x - 2 : 0;
        const b = x < w - 2 ? x + 2 : w - 1;
        let s = 0;
        for (let k = a; k <= b; k++) s += mag[o + k];
        sharp[o + x] = s / (b - a + 1);
      }
    }
    const f = new DepthField();
    f.ox = ox;
    f.oy = oy;
    f.w = w;
    f.h = h;
    f.sharp = sharp;
    f.gray = gray;
    return f;
  }

  /** Local sharpness (≈ relative nearness) at a frame-pixel position; 0 outside the circle's box. */
  at(x: number, y: number): number {
    const lx = Math.round(x) - this.ox;
    const ly = Math.round(y) - this.oy;
    if (lx < 0 || ly < 0 || lx >= this.w || ly >= this.h) return 0;
    return this.sharp[ly * this.w + lx];
  }
}

const cellVals = new Float32Array(64);

/**
 * Depth signature of a circle: a coarse lattice of depth-cue values (normalised inside the circle) turned into a
 * histogram + mean + spread. Comparable across frames and across candidate positions.
 */
export function depthSignature(field: DepthField, c: Circle, out: Float32Array, grid = 6): number {
  out.fill(0);
  let n = 0;
  let maxV = 1e-6;
  for (let gy = 0; gy < grid; gy++) {
    const ny = ((gy + 0.5) / grid) * 2 - 1;
    for (let gx = 0; gx < grid; gx++) {
      const nx = ((gx + 0.5) / grid) * 2 - 1;
      if (nx * nx + ny * ny > 1) continue;
      const v = field.at(c.cx + nx * c.ex + ny * c.fx, c.cy + nx * c.ey + ny * c.fy);
      if (n < cellVals.length) cellVals[n++] = v;
      if (v > maxV) maxV = v;
    }
  }
  if (!n) return 0;
  let mean = 0;
  for (let i = 0; i < n; i++) {
    const d = cellVals[i] / maxV;
    mean += d;
    const bin = Math.min(DEPTH_BINS - 1, Math.floor(d * DEPTH_BINS));
    out[bin] += 1 / n;
  }
  mean /= n;
  let spread = 0;
  for (let i = 0; i < n; i++) {
    const d = cellVals[i] / maxV - mean;
    spread += d * d;
  }
  out[DEPTH_BINS] = mean;
  out[DEPTH_BINS + 1] = Math.sqrt(spread / n);
  return n;
}

export function depthSim(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < DEPTH_BINS; i++) s += Math.sqrt(Math.max(0, a[i]) * Math.max(0, b[i]));
  const meanClose = 1 - Math.min(1, Math.abs(a[DEPTH_BINS] - b[DEPTH_BINS]) * 2);
  return Math.min(1, 0.75 * Math.min(1, s) + 0.25 * meanClose);
}
