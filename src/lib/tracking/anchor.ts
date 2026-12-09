// Anchor — keeps the tracker glued onto the exact spot the user selected.
//
// Uses a radially-weighted elliptical ZNCC template centred on the exact user selection so outer background
// inside a loose box cannot hijack the match, corners never distort under rotation, and micro-jitter drops
// to sub-pixel levels while keeping per-frame cost under ~0.25 ms.
import type { TrackerFrame } from './pointTracker';

const MAX_N = 22;
const HIST = 80; // 64 RGB (4×4×4) + 16 luma

export interface AnchorHit {
  /** offset of the anchor from the queried position (frame px) */
  dx: number;
  dy: number;
  /** correlation of the best match, −1…1 */
  zncc: number;
  /** best minus best-elsewhere: how much the peak stands out */
  margin: number;
}

function histOf(rgba: Uint8ClampedArray | Uint8Array, w: number, h: number, cx: number, cy: number, hx: number, hy: number, out: Float32Array, G = 12): void {
  out.fill(0);
  let wSum = 0;
  for (let gy = 0; gy < G; gy++) {
    const ny = ((gy + 0.5) / G) * 2 - 1;
    const py = Math.round(cy + ny * hy);
    if (py < 0 || py >= h) continue;
    for (let gx = 0; gx < G; gx++) {
      const nx = ((gx + 0.5) / G) * 2 - 1;
      const px = Math.round(cx + nx * hx);
      if (px < 0 || px >= w) continue;
      const wt = Math.max(0.2, 1 - 0.7 * (nx * nx + ny * ny));
      const p = (py * w + px) << 2;
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      out[((r >> 6) << 4) | ((g >> 6) << 2) | (b >> 6)] += wt * 0.72;
      out[64 + (((77 * r + 150 * g + 29 * b) >> 12) & 15)] += wt * 0.28;
      wSum += wt;
    }
  }
  if (wSum > 0) {
    const inv = 1 / wSum;
    for (let i = 0; i < HIST; i++) out[i] *= inv;
  }
}

function bhatt(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < HIST; i++) s += Math.sqrt(Math.max(0, a[i]) * Math.max(0, b[i]));
  return s > 1 ? 1 : s;
}

export class AnchorModel {
  /** side of the working patch; chosen so one sample is ~1 px for small targets */
  private n = MAX_N;
  /** active samples inside the inscribed ellipse */
  private mLen = 0;
  private rowY = new Int32Array(MAX_N);
  private rowX0 = new Int32Array(MAX_N);
  private rowX1 = new Int32Array(MAX_N);
  private nRows = 0;

  /** radial Gaussian weights normalised so Σ wArr = 1 */
  private wArr = new Float32Array(MAX_N * MAX_N);
  /** unweighted normalised template (for commit blending & similarity checks) and w-premultiplied template */
  private refRaw = new Float32Array(MAX_N * MAX_N);
  private refW = new Float32Array(MAX_N * MAX_N);
  private refOk = false;

  private recentRaw = new Float32Array(MAX_N * MAX_N);
  private recentW = new Float32Array(MAX_N * MAX_N);
  private recentOk = false;

  private refHist = new Float32Array(HIST);
  private ringHist = new Float32Array(HIST);
  private ringOk = false;
  private tmp = new Float32Array(MAX_N * MAX_N);
  private tmp2 = new Float32Array(MAX_N * MAX_N);
  private tmp2W = new Float32Array(MAX_N * MAX_N);
  private hTmp = new Float32Array(HIST);
  private grid = new Float32Array(0);
  private scores = new Float32Array(0);

  /** 0 = the target is unmistakable, 1 = its surroundings look just like it */
  ambiguity = 0;
  /** 0 = the target's colours differ from the ring, 1 = identical */
  colorAmbiguity = 0;

  private prevRgba: Uint8ClampedArray | null = null;
  private prevW = 0;
  private prevH = 0;

  get ready(): boolean {
    return this.refOk;
  }

  /** Precompute elliptical geometry & radial centre weights once per init(). */
  private buildGeometry(n: number): void {
    this.n = n;
    let m = 0;
    let nr = 0;
    let wSum = 0;
    const invHalf = 2 / Math.max(1, n - 1);
    for (let py = 0; py < n; py++) {
      const ny = py * invHalf - 1;
      let xs = n;
      let xe = 0;
      for (let px = 0; px < n; px++) {
        const nx = px * invHalf - 1;
        const r2 = nx * nx + ny * ny;
        if (r2 <= 1.04) {
          if (px < xs) xs = px;
          xe = px + 1;
          const wt = Math.max(0.02, Math.exp(-4.6 * r2));
          this.wArr[m++] = wt;
          wSum += wt;
        }
      }
      if (xs < xe) {
        this.rowY[nr] = py;
        this.rowX0[nr] = xs;
        this.rowX1[nr] = xe;
        nr++;
      }
    }
    this.nRows = nr;
    this.mLen = m;
    if (wSum > 0) {
      const inv = 1 / wSum;
      for (let i = 0; i < m; i++) this.wArr[i] *= inv;
    }
  }

  /** Sample the active elliptical pixels centred on (cx, cy) covering spanX × spanY frame pixels. */
  private sampleActive(rgba: Uint8ClampedArray | Uint8Array, w: number, h: number, cx: number, cy: number, spanX: number, spanY: number, out: Float32Array): void {
    const n = this.n;
    const stepX = spanX / (n - 1);
    const stepY = spanY / (n - 1);
    const x0 = cx - spanX * 0.5;
    const y0 = cy - spanY * 0.5;
    const maxX = w - 1.001;
    const maxY = h - 1.001;
    const rowStride = w << 2;
    const aa = stepX > 1.85 || stepY > 1.85;
    const oxA = aa ? -0.25 * stepX : 0;
    const oyA = aa ? -0.25 * stepY : 0;
    const oxB = aa ? 0.25 * stepX : 0;
    const oyB = aa ? 0.25 * stepY : 0;
    let idx = 0;

    for (let r = 0; r < this.nRows; r++) {
      const py = this.rowY[r];
      const xs = this.rowX0[r];
      const xe = this.rowX1[r];
      const baseSy = y0 + py * stepY;
      if (!aa) {
        const sy = baseSy < 0 ? 0 : baseSy > maxY ? maxY : baseSy;
        const yi = sy | 0;
        const fy = sy - yi;
        const omfy = 1 - fy;
        const r0 = yi * w;
        for (let px = xs; px < xe; px++) {
          let sx = x0 + px * stepX;
          if (sx < 0) sx = 0;
          else if (sx > maxX) sx = maxX;
          const xi = sx | 0;
          const fx = sx - xi;
          const omfx = 1 - fx;
          const p00 = (r0 + xi) << 2;
          const p01 = p00 + 4;
          const p10 = p00 + rowStride;
          const p11 = p10 + 4;
          const top = (77 * rgba[p00] + 150 * rgba[p00 + 1] + 29 * rgba[p00 + 2]) * omfx + (77 * rgba[p01] + 150 * rgba[p01 + 1] + 29 * rgba[p01 + 2]) * fx;
          const bot = (77 * rgba[p10] + 150 * rgba[p10 + 1] + 29 * rgba[p10 + 2]) * omfx + (77 * rgba[p11] + 150 * rgba[p11 + 1] + 29 * rgba[p11 + 2]) * fx;
          out[idx++] = (top * omfy + bot * fy) * 0.00390625;
        }
      } else {
        let syA = baseSy + oyA;
        if (syA < 0) syA = 0;
        else if (syA > maxY) syA = maxY;
        const yiA = syA | 0;
        const fyA = syA - yiA;
        const omfyA = 1 - fyA;
        const r0A = yiA * w;

        let syB = baseSy + oyB;
        if (syB < 0) syB = 0;
        else if (syB > maxY) syB = maxY;
        const yiB = syB | 0;
        const fyB = syB - yiB;
        const omfyB = 1 - fyB;
        const r0B = yiB * w;

        for (let px = xs; px < xe; px++) {
          const baseSx = x0 + px * stepX;
          let sxA = baseSx + oxA;
          if (sxA < 0) sxA = 0;
          else if (sxA > maxX) sxA = maxX;
          const xiA = sxA | 0;
          const fxA = sxA - xiA;
          const omfxA = 1 - fxA;
          const a00 = (r0A + xiA) << 2;
          const a01 = a00 + 4;
          const a10 = a00 + rowStride;
          const a11 = a10 + 4;
          const lA =
            ((77 * rgba[a00] + 150 * rgba[a00 + 1] + 29 * rgba[a00 + 2]) * omfxA +
              (77 * rgba[a01] + 150 * rgba[a01 + 1] + 29 * rgba[a01 + 2]) * fxA) *
              omfyA +
            ((77 * rgba[a10] + 150 * rgba[a10 + 1] + 29 * rgba[a10 + 2]) * omfxA +
              (77 * rgba[a11] + 150 * rgba[a11 + 1] + 29 * rgba[a11 + 2]) * fxA) *
              fyA;

          let sxB = baseSx + oxB;
          if (sxB < 0) sxB = 0;
          else if (sxB > maxX) sxB = maxX;
          const xiB = sxB | 0;
          const fxB = sxB - xiB;
          const omfxB = 1 - fxB;
          const b00 = (r0B + xiB) << 2;
          const b01 = b00 + 4;
          const b10 = b00 + rowStride;
          const b11 = b10 + 4;
          const lB =
            ((77 * rgba[b00] + 150 * rgba[b00 + 1] + 29 * rgba[b00 + 2]) * omfxB +
              (77 * rgba[b01] + 150 * rgba[b01 + 1] + 29 * rgba[b01 + 2]) * fxB) *
              omfyB +
            ((77 * rgba[b10] + 150 * rgba[b10 + 1] + 29 * rgba[b10 + 2]) * omfxB +
              (77 * rgba[b11] + 150 * rgba[b11 + 1] + 29 * rgba[b11 + 2]) * fxB) *
              fyB;

          out[idx++] = (lA + lB) * 0.001953125;
        }
      }
    }
  }

  /** Normalise `raw` under radial weights `wArr` and fill pre-weighted `wOut[k] = wArr[k] * raw[k]`. */
  private normaliseWeighted(raw: Float32Array, wOut: Float32Array): number {
    const m = this.mLen;
    const wArr = this.wArr;
    let mu = 0;
    for (let i = 0; i < m; i++) mu += wArr[i] * raw[i];
    let vSum = 0;
    for (let i = 0; i < m; i++) {
      const d = raw[i] - mu;
      raw[i] = d;
      vSum += wArr[i] * d * d;
    }
    const sd = Math.sqrt(vSum);
    if (sd > 1e-4) {
      const inv = 1 / sd;
      for (let i = 0; i < m; i++) {
        const val = raw[i] * inv;
        raw[i] = val;
        wOut[i] = wArr[i] * val;
      }
    } else {
      wOut.fill(0, 0, m);
    }
    return sd;
  }

  /** Weighted ZNCC at lattice offset (ox, oy) in one sequential scan over the elliptical rows. */
  private znccAt(tplW: Float32Array, gw: number, ox: number, oy: number): number {
    const grid = this.grid;
    const wArr = this.wArr;
    const nRows = this.nRows;
    const rowY = this.rowY;
    const rowX0 = this.rowX0;
    const rowX1 = this.rowX1;
    let sum = 0;
    let sum2 = 0;
    let dot = 0;
    let k = 0;
    for (let r = 0; r < nRows; r++) {
      const base = (oy + rowY[r]) * gw + ox;
      const xe = rowX1[r];
      for (let px = rowX0[r]; px < xe; px++) {
        const v = grid[base + px];
        const wk = wArr[k];
        sum += wk * v;
        sum2 += wk * v * v;
        dot += v * tplW[k];
        k++;
      }
    }
    const varSum = sum2 - sum * sum;
    return varSum > 1e-6 ? dot / Math.sqrt(varSum) : 0;
  }

  /** Weighted correlation between an active-sample buffer `tmp` and a pre-weighted template `tplW`. */
  private corrSample(tmp: Float32Array, tplW: Float32Array): number {
    const m = this.mLen;
    const wArr = this.wArr;
    let sum = 0;
    let sum2 = 0;
    let dot = 0;
    for (let i = 0; i < m; i++) {
      const v = tmp[i];
      const wk = wArr[i];
      sum += wk * v;
      sum2 += wk * v * v;
      dot += v * tplW[i];
    }
    const varSum = sum2 - sum * sum;
    return varSum > 1e-6 ? dot / Math.sqrt(varSum) : 0;
  }

  private latXi = new Int32Array(0);
  private latFx = new Float32Array(0);
  private latXiB = new Int32Array(0);
  private latFxB = new Float32Array(0);

  /** Sample the search lattice: patch area grown by ±R samples. Anti-aliases when step > 1.85 px. */
  private lattice(rgba: Uint8ClampedArray | Uint8Array, w: number, h: number, cx: number, cy: number, spanX: number, spanY: number, rx: number, ry: number): { gw: number; gh: number; stepX: number; stepY: number } {
    const n = this.n;
    const stepX = spanX / (n - 1);
    const stepY = spanY / (n - 1);
    const gw = n + 2 * rx;
    const gh = n + 2 * ry;
    if (this.grid.length < gw * gh) this.grid = new Float32Array(gw * gh);
    if (this.scores.length < gw * gh) this.scores = new Float32Array(gw * gh);
    if (this.latXi.length < gw) {
      this.latXi = new Int32Array(gw);
      this.latFx = new Float32Array(gw);
      this.latXiB = new Int32Array(gw);
      this.latFxB = new Float32Array(gw);
    }
    const x0 = cx - spanX * 0.5 - rx * stepX;
    const y0 = cy - spanY * 0.5 - ry * stepY;
    const maxX = w - 1.001;
    const maxY = h - 1.001;
    const xiArr = this.latXi;
    const fxArr = this.latFx;
    const aa = stepX > 1.85 || stepY > 1.85;
    const rowStride = w << 2;

    if (!aa) {
      for (let i = 0; i < gw; i++) {
        let sx = x0 + i * stepX;
        if (sx < 0) sx = 0;
        else if (sx > maxX) sx = maxX;
        const xi = sx | 0;
        xiArr[i] = xi;
        fxArr[i] = sx - xi;
      }
      for (let j = 0; j < gh; j++) {
        let sy = y0 + j * stepY;
        if (sy < 0) sy = 0;
        else if (sy > maxY) sy = maxY;
        const yi = sy | 0;
        const fy = sy - yi;
        const omfy = 1 - fy;
        const row0 = yi * w;
        const dst = j * gw;
        for (let i = 0; i < gw; i++) {
          const fx = fxArr[i];
          const omfx = 1 - fx;
          const p00 = (row0 + xiArr[i]) << 2;
          const p01 = p00 + 4;
          const p10 = p00 + rowStride;
          const p11 = p10 + 4;
          const top = (77 * rgba[p00] + 150 * rgba[p00 + 1] + 29 * rgba[p00 + 2]) * omfx + (77 * rgba[p01] + 150 * rgba[p01 + 1] + 29 * rgba[p01 + 2]) * fx;
          const bot = (77 * rgba[p10] + 150 * rgba[p10 + 1] + 29 * rgba[p10 + 2]) * omfx + (77 * rgba[p11] + 150 * rgba[p11 + 1] + 29 * rgba[p11 + 2]) * fx;
          this.grid[dst + i] = (top * omfy + bot * fy) * 0.00390625;
        }
      }
    } else {
      const oxA = -0.25 * stepX;
      const oyA = -0.25 * stepY;
      const oxB = 0.25 * stepX;
      const oyB = 0.25 * stepY;
      const xiB = this.latXiB;
      const fxB = this.latFxB;
      for (let i = 0; i < gw; i++) {
        const baseSx = x0 + i * stepX;
        let sxA = baseSx + oxA;
        if (sxA < 0) sxA = 0;
        else if (sxA > maxX) sxA = maxX;
        const ia = sxA | 0;
        xiArr[i] = ia;
        fxArr[i] = sxA - ia;

        let sxB = baseSx + oxB;
        if (sxB < 0) sxB = 0;
        else if (sxB > maxX) sxB = maxX;
        const ib = sxB | 0;
        xiB[i] = ib;
        fxB[i] = sxB - ib;
      }
      for (let j = 0; j < gh; j++) {
        const baseSy = y0 + j * stepY;
        let syA = baseSy + oyA;
        if (syA < 0) syA = 0;
        else if (syA > maxY) syA = maxY;
        const yiA = syA | 0;
        const fyA = syA - yiA;
        const omfyA = 1 - fyA;
        const rowA = yiA * w;

        let syB = baseSy + oyB;
        if (syB < 0) syB = 0;
        else if (syB > maxY) syB = maxY;
        const yiB = syB | 0;
        const fyB = syB - yiB;
        const omfyB = 1 - fyB;
        const rowB = yiB * w;

        const dst = j * gw;
        for (let i = 0; i < gw; i++) {
          const fa = fxArr[i];
          const omfa = 1 - fa;
          const a00 = (rowA + xiArr[i]) << 2;
          const a01 = a00 + 4;
          const a10 = a00 + rowStride;
          const a11 = a10 + 4;
          const lA =
            ((77 * rgba[a00] + 150 * rgba[a00 + 1] + 29 * rgba[a00 + 2]) * omfa +
              (77 * rgba[a01] + 150 * rgba[a01 + 1] + 29 * rgba[a01 + 2]) * fa) *
              omfyA +
            ((77 * rgba[a10] + 150 * rgba[a10 + 1] + 29 * rgba[a10 + 2]) * omfa +
              (77 * rgba[a11] + 150 * rgba[a11 + 1] + 29 * rgba[a11 + 2]) * fa) *
              fyA;

          const fb = fxB[i];
          const omfb = 1 - fb;
          const b00 = (rowB + xiB[i]) << 2;
          const b01 = b00 + 4;
          const b10 = b00 + rowStride;
          const b11 = b10 + 4;
          const lB =
            ((77 * rgba[b00] + 150 * rgba[b00 + 1] + 29 * rgba[b00 + 2]) * omfb +
              (77 * rgba[b01] + 150 * rgba[b01 + 1] + 29 * rgba[b01 + 2]) * fb) *
              omfyB +
            ((77 * rgba[b10] + 150 * rgba[b10 + 1] + 29 * rgba[b10 + 2]) * omfb +
              (77 * rgba[b11] + 150 * rgba[b11 + 1] + 29 * rgba[b11 + 2]) * fb) *
              fyB;

          this.grid[dst + i] = (lA + lB) * 0.001953125;
        }
      }
    }
    return { gw, gh, stepX, stepY };
  }

  /** Learn the selection exactly as it was placed, plus what surrounds it. */
  init(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number): void {
    const rgba = f.rgba;
    if (!rgba) {
      this.refOk = false;
      return;
    }
    const spanX = Math.max(5, bw * 0.90);
    const spanY = Math.max(5, bh * 0.90);
    this.buildGeometry(Math.max(9, Math.min(MAX_N, Math.round(Math.max(spanX, spanY)))));
    this.sampleActive(rgba, f.w, f.h, cx, cy, spanX, spanY, this.refRaw);
    this.refOk = this.normaliseWeighted(this.refRaw, this.refW) > 1e-3;
    this.recentOk = false;

    histOf(rgba, f.w, f.h, cx, cy, Math.max(3, bw * 0.36), Math.max(3, bh * 0.36), this.refHist);

    // ── negative model: the ring of scenery around the selection ──
    this.ringHist.fill(0);
    let ringN = 0;
    const size = Math.max(bw, bh);
    for (let k = 0; k < 16; k++) {
      const ang = (k / 16) * Math.PI * 2;
      const dist = size * (k % 2 ? 1.25 : 1.7);
      const rx = cx + Math.cos(ang) * dist;
      const ry = cy + Math.sin(ang) * dist;
      if (rx < 0 || ry < 0 || rx >= f.w || ry >= f.h) continue;
      histOf(rgba, f.w, f.h, rx, ry, Math.max(3, bw * 0.36), Math.max(3, bh * 0.36), this.hTmp, 8);
      for (let i = 0; i < HIST; i++) this.ringHist[i] += this.hTmp[i];
      ringN++;
    }
    this.ringOk = ringN > 0;
    if (ringN > 0) for (let i = 0; i < HIST; i++) this.ringHist[i] /= ringN;
    this.colorAmbiguity = this.ringOk ? bhatt(this.refHist, this.ringHist) : 0;

    // ── structural ambiguity: does the scenery around the selection match it? ──
    let worst = -1;
    if (this.refOk) {
      for (let k = 0; k < 12; k++) {
        const ang = (k / 12) * Math.PI * 2;
        const dist = size * (k % 2 ? 1.0 : 1.45);
        const rx = cx + Math.cos(ang) * dist;
        const ry = cy + Math.sin(ang) * dist;
        if (rx < 0 || ry < 0 || rx >= f.w || ry >= f.h) continue;
        this.sampleActive(rgba, f.w, f.h, rx, ry, spanX, spanY, this.tmp);
        const z = this.corrSample(this.tmp, this.refW);
        if (z > worst) worst = z;
      }
    }
    const structural = worst < 0 ? 0 : Math.max(0, Math.min(1, (worst - 0.35) / 0.5));
    this.ambiguity = Math.max(structural, this.colorAmbiguity > 0.9 ? 0.6 : 0);

    this.prevRgba = rgba;
    this.prevW = f.w;
    this.prevH = f.h;
  }

  /** Remember this frame so the next step can check a move in both directions. */
  keepPrev(f: TrackerFrame): void {
    this.prevRgba = f.rgba;
    this.prevW = f.w;
    this.prevH = f.h;
  }

  /** Agreement of what is at (cx, cy) now with the untouched selection, −1…1. */
  simRef(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number): number {
    if (!this.refOk || !f.rgba) return 0;
    this.sampleActive(f.rgba, f.w, f.h, cx, cy, Math.max(5, bw * 0.90), Math.max(5, bh * 0.90), this.tmp);
    return this.corrSample(this.tmp, this.refW);
  }

  /** How much a candidate looks like the scenery around the selection (1 = indistinguishable). */
  simBackground(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number): number {
    if (!this.ringOk || !f.rgba) return 0;
    histOf(f.rgba, f.w, f.h, cx, cy, Math.max(3, bw * 0.36), Math.max(3, bh * 0.36), this.hTmp);
    return bhatt(this.hTmp, this.ringHist);
  }

  /** Colour agreement of a candidate with the selection as it was placed. */
  simColor(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number): number {
    if (!f.rgba) return 0;
    histOf(f.rgba, f.w, f.h, cx, cy, Math.max(3, bw * 0.36), Math.max(3, bh * 0.36), this.hTmp);
    return bhatt(this.hTmp, this.refHist);
  }

  /** Search `tplW` over a lattice of the frame around (cx, cy). */
  private search(rgba: Uint8ClampedArray | Uint8Array, w: number, h: number, tplW: Float32Array, cx: number, cy: number, spanX: number, spanY: number, radius: number): AnchorHit | null {
    const stepX0 = spanX / (this.n - 1);
    const stepY0 = spanY / (this.n - 1);
    const rx = Math.max(2, Math.min(12, Math.round(radius / stepX0)));
    const ry = Math.max(2, Math.min(12, Math.round(radius / stepY0)));
    const { gw, stepX, stepY } = this.lattice(rgba, w, h, cx, cy, spanX, spanY, rx, ry);
    const sc = this.scores;
    const coarse = rx <= 6 && ry <= 6 ? 1 : 2;
    const startX = coarse === 2 ? (rx & 1) : 0;
    const startY = coarse === 2 ? (ry & 1) : 0;

    let best = -2;
    let bix = rx;
    let biy = ry;
    for (let iy = startY; iy <= 2 * ry; iy += coarse) {
      for (let ix = startX; ix <= 2 * rx; ix += coarse) {
        const z = this.znccAt(tplW, gw, ix, iy);
        sc[iy * gw + ix] = z;
        if (z > best) {
          best = z;
          bix = ix;
          biy = iy;
        }
      }
    }
    if (best < -1) return null;

    if (coarse > 1) {
      const cix = bix;
      const ciy = biy;
      for (let iy = Math.max(0, ciy - coarse); iy <= Math.min(2 * ry, ciy + coarse); iy++) {
        for (let ix = Math.max(0, cix - coarse); ix <= Math.min(2 * rx, cix + coarse); ix++) {
          if (ix === cix && iy === ciy) continue;
          const z = this.znccAt(tplW, gw, ix, iy);
          sc[iy * gw + ix] = z;
          if (z > best) {
            best = z;
            bix = ix;
            biy = iy;
          }
        }
      }
    }

    const excl = Math.max(2, Math.min(4, Math.round(this.n * 0.2)));
    let second = -2;
    for (let iy = startY; iy <= 2 * ry; iy += coarse) {
      for (let ix = startX; ix <= 2 * rx; ix += coarse) {
        if (Math.abs(ix - bix) <= excl && Math.abs(iy - biy) <= excl) continue;
        const z = sc[iy * gw + ix];
        if (z > second) second = z;
      }
    }

    const zl = bix > 0 ? this.znccAt(tplW, gw, bix - 1, biy) : best;
    const zr = bix < 2 * rx ? this.znccAt(tplW, gw, bix + 1, biy) : best;
    const zu = biy > 0 ? this.znccAt(tplW, gw, bix, biy - 1) : best;
    const zd = biy < 2 * ry ? this.znccAt(tplW, gw, bix, biy + 1) : best;
    const denX = zl - 2 * best + zr;
    const denY = zu - 2 * best + zd;
    const subX = denX < -1e-5 ? Math.max(-0.5, Math.min(0.5, (0.5 * (zl - zr)) / denX)) : 0;
    const subY = denY < -1e-5 ? Math.max(-0.5, Math.min(0.5, (0.5 * (zu - zd)) / denY)) : 0;

    return { dx: (bix - rx + subX) * stepX, dy: (biy - ry + subY) * stepY, zncc: best, margin: best - Math.max(second, -1) };
  }

  /** Re-register the selection around (cx, cy). */
  locate(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number, radius: number, useRecent = false): AnchorHit | null {
    const rgba = f.rgba;
    if (!rgba) return null;
    const tpl = useRecent ? (this.recentOk ? this.recentW : null) : this.refOk ? this.refW : null;
    if (!tpl) return null;
    return this.search(rgba, f.w, f.h, tpl, cx, cy, Math.max(5, bw * 0.90), Math.max(5, bh * 0.90), radius);
  }

  /** Round-trip check of a move against previous frame (centred on `from` so fast targets stay invariant to speed). */
  roundTrip(f: TrackerFrame, fromX: number, fromY: number, toX: number, toY: number, bw: number, bh: number, radius: number): number {
    const rgba = f.rgba;
    const prev = this.prevRgba;
    if (!rgba || !prev || prev === rgba || this.prevW !== f.w || this.prevH !== f.h) return 0;
    const spanX = Math.max(5, bw * 0.90);
    const spanY = Math.max(5, bh * 0.90);
    this.sampleActive(rgba, f.w, f.h, toX, toY, spanX, spanY, this.tmp2);
    if (this.normaliseWeighted(this.tmp2, this.tmp2W) < 1e-3) return 0;
    const rtRadius = Math.max(4, Math.min(7, Math.min(radius > 0 ? radius : 7, Math.max(bw, bh) * 0.32)));
    const hit = this.search(prev, f.w, f.h, this.tmp2W, fromX, fromY, spanX, spanY, rtRadius);
    if (!hit || hit.zncc < 0.5) return Infinity;
    return Math.hypot(hit.dx, hit.dy);
  }

  /** Update keyframe template strictly when well-anchored so viewpoint shifts adapt without drift. */
  commit(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number, weight: number): void {
    const rgba = f.rgba;
    if (!rgba) return;
    const spanX = Math.max(5, bw * 0.90);
    const spanY = Math.max(5, bh * 0.90);
    this.sampleActive(rgba, f.w, f.h, cx, cy, spanX, spanY, this.tmp);
    if (this.normaliseWeighted(this.tmp, this.tmp2W) <= 1e-3) return;
    const m = this.mLen;
    if (!this.recentOk) {
      this.recentRaw.set(this.tmp.subarray(0, m));
      this.recentW.set(this.tmp2W.subarray(0, m));
      this.recentOk = true;
      return;
    }
    for (let i = 0; i < m; i++) {
      this.recentRaw[i] = this.recentRaw[i] * (1 - weight) + this.tmp[i] * weight;
    }
    if (this.normaliseWeighted(this.recentRaw, this.recentW) <= 1e-3) this.recentOk = false;
  }

  /** Forget the moving template. */
  dropRecent(): void {
    this.recentOk = false;
  }
}
