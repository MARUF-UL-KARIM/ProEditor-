// Anchor — keeps the tracker on the exact spot the user selected.
//
// The neural tracker answers "where is something that looks like this?"; it works on a coarse stride grid and it
// is happy to slide onto a neighbour that looks alike. The anchor answers a different question: "where are the
// exact pixels I selected?". It keeps the untouched frame-0 appearance of the selection, re-registers it against
// every frame with a coarse-to-fine zero-mean normalised correlation, and hands the tracker a *bounded* drift
// correction. Three guards make sure it can never drag the tracker off the target:
//
//   • margin     — the best match must stand clear of the second-best one, so a repetitive background cannot vote;
//   • budget     — a correction is capped per frame, so a wrong match can never yank the box away;
//   • round-trip — the move is tracked forwards and backwards; a move that does not come back is not trusted.
//
// A negative model (the appearance of the ring around the selection) and an "ambiguity" score tell the tracker how
// much the surroundings resemble the target, which is what decides how much the anchor is allowed to say.
//
// Cost: the search window is sampled ONCE into a ~1 px lattice and every candidate is then a sub-window of it, so
// a whole re-registration is a few tens of thousands of multiply-adds — well under a tenth of a tracker step.
import type { TrackerFrame } from './pointTracker';

const MAX_N = 32;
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
  /** side of the working patch; chosen so one sample is about one frame pixel */
  private n = MAX_N;
  private len = MAX_N * MAX_N;
  private ref = new Float32Array(MAX_N * MAX_N);
  private refOk = false;
  private recent = new Float32Array(MAX_N * MAX_N);
  private recentOk = false;
  private refHist = new Float32Array(HIST);
  private ringHist = new Float32Array(HIST);
  private ringOk = false;
  private tmp = new Float32Array(MAX_N * MAX_N);
  private tmp2 = new Float32Array(MAX_N * MAX_N);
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

  /** Sample an n×n patch centred on (cx, cy) covering spanX × spanY frame pixels (bilinear). */
  private sample(rgba: Uint8ClampedArray | Uint8Array, w: number, h: number, cx: number, cy: number, spanX: number, spanY: number, out: Float32Array): void {
    const n = this.n;
    const stepX = spanX / (n - 1);
    const stepY = spanY / (n - 1);
    const x0 = cx - spanX * 0.5;
    const y0 = cy - spanY * 0.5;
    let idx = 0;
    for (let py = 0; py < n; py++) {
      const sy = y0 + py * stepY;
      const yc = sy < 0 ? 0 : sy > h - 1.001 ? h - 1.001 : sy;
      const yi = yc | 0;
      const fy = yc - yi;
      const omfy = 1 - fy;
      const row0 = yi * w;
      const row1 = row0 + w;
      for (let px = 0; px < n; px++) {
        const sx = x0 + px * stepX;
        const xc = sx < 0 ? 0 : sx > w - 1.001 ? w - 1.001 : sx;
        const xi = xc | 0;
        const fx = xc - xi;
        const omfx = 1 - fx;
        const p00 = (row0 + xi) << 2;
        const p01 = p00 + 4;
        const p10 = (row1 + xi) << 2;
        const p11 = p10 + 4;
        const top = (77 * rgba[p00] + 150 * rgba[p00 + 1] + 29 * rgba[p00 + 2]) * omfx + (77 * rgba[p01] + 150 * rgba[p01 + 1] + 29 * rgba[p01 + 2]) * fx;
        const bot = (77 * rgba[p10] + 150 * rgba[p10 + 1] + 29 * rgba[p10 + 2]) * omfx + (77 * rgba[p11] + 150 * rgba[p11 + 1] + 29 * rgba[p11 + 2]) * fx;
        out[idx++] = (top * omfy + bot * fy) * 0.00390625;
      }
    }
  }

  /** Turn `a` into a zero-mean, unit-norm template in place. Returns the norm before normalising (0 = flat). */
  private normalise(a: Float32Array): number {
    const len = this.len;
    let m = 0;
    for (let i = 0; i < len; i++) m += a[i];
    m /= len;
    let sq = 0;
    for (let i = 0; i < len; i++) {
      const v = a[i] - m;
      a[i] = v;
      sq += v * v;
    }
    const nrm = Math.sqrt(sq);
    if (nrm > 1e-6) {
      const inv = 1 / nrm;
      for (let i = 0; i < len; i++) a[i] *= inv;
    }
    return nrm;
  }

  /** Correlation of a zero-mean unit-norm template with the sub-window of the lattice at (ox, oy). */
  private znccAt(tpl: Float32Array, gw: number, ox: number, oy: number): number {
    const n = this.n;
    let m = 0;
    for (let py = 0; py < n; py++) {
      const row = (oy + py) * gw + ox;
      for (let px = 0; px < n; px++) m += this.grid[row + px];
    }
    m /= this.len;
    let dot = 0;
    let sq = 0;
    let k = 0;
    for (let py = 0; py < n; py++) {
      const row = (oy + py) * gw + ox;
      for (let px = 0; px < n; px++) {
        const v = this.grid[row + px] - m;
        dot += v * tpl[k++];
        sq += v * v;
      }
    }
    return sq > 1e-6 ? dot / Math.sqrt(sq) : 0;
  }

  /**
   * Sample the search lattice: the patch area grown by ±R pixels, at the patch's own sampling step, so that every
   * candidate offset is a plain sub-window.
   */
  private lattice(rgba: Uint8ClampedArray | Uint8Array, w: number, h: number, cx: number, cy: number, spanX: number, spanY: number, rx: number, ry: number): { gw: number; gh: number; stepX: number; stepY: number } {
    const n = this.n;
    const stepX = spanX / (n - 1);
    const stepY = spanY / (n - 1);
    const gw = n + 2 * rx;
    const gh = n + 2 * ry;
    if (this.grid.length < gw * gh) this.grid = new Float32Array(gw * gh);
    if (this.scores.length < gw * gh) this.scores = new Float32Array(gw * gh);
    const x0 = cx - spanX * 0.5 - rx * stepX;
    const y0 = cy - spanY * 0.5 - ry * stepY;
    for (let j = 0; j < gh; j++) {
      const sy = y0 + j * stepY;
      const yc = sy < 0 ? 0 : sy > h - 1.001 ? h - 1.001 : sy;
      const yi = yc | 0;
      const fy = yc - yi;
      const omfy = 1 - fy;
      const row0 = yi * w;
      const row1 = row0 + w;
      const dst = j * gw;
      for (let i = 0; i < gw; i++) {
        const sx = x0 + i * stepX;
        const xc = sx < 0 ? 0 : sx > w - 1.001 ? w - 1.001 : sx;
        const xi = xc | 0;
        const fx = xc - xi;
        const omfx = 1 - fx;
        const p00 = (row0 + xi) << 2;
        const p01 = p00 + 4;
        const p10 = (row1 + xi) << 2;
        const p11 = p10 + 4;
        const top = (77 * rgba[p00] + 150 * rgba[p00 + 1] + 29 * rgba[p00 + 2]) * omfx + (77 * rgba[p01] + 150 * rgba[p01 + 1] + 29 * rgba[p01 + 2]) * fx;
        const bot = (77 * rgba[p10] + 150 * rgba[p10 + 1] + 29 * rgba[p10 + 2]) * omfx + (77 * rgba[p11] + 150 * rgba[p11 + 1] + 29 * rgba[p11 + 2]) * fx;
        this.grid[dst + i] = (top * omfy + bot * fy) * 0.00390625;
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
    const spanX = Math.max(4, bw * 0.92);
    const spanY = Math.max(4, bh * 0.92);
    // one sample ≈ one frame pixel, so the search lattice is ~1 px and small targets keep their detail
    this.n = Math.max(8, Math.min(MAX_N, Math.round(Math.max(spanX, spanY))));
    this.len = this.n * this.n;
    this.sample(rgba, f.w, f.h, cx, cy, spanX, spanY, this.ref);
    this.refOk = this.normalise(this.ref) > 1e-3;
    this.recentOk = false;

    histOf(rgba, f.w, f.h, cx, cy, Math.max(3, bw * 0.42), Math.max(3, bh * 0.42), this.refHist);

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
      histOf(rgba, f.w, f.h, rx, ry, Math.max(3, bw * 0.42), Math.max(3, bh * 0.42), this.hTmp, 8);
      for (let i = 0; i < HIST; i++) this.ringHist[i] += this.hTmp[i];
      ringN++;
    }
    this.ringOk = ringN > 0;
    if (ringN > 0) for (let i = 0; i < HIST; i++) this.ringHist[i] /= ringN;
    this.colorAmbiguity = this.ringOk ? bhatt(this.refHist, this.ringHist) : 0;

    // ── structural ambiguity: does the scenery around the selection match it pixel for pixel? ──
    let worst = -1;
    if (this.refOk) {
      for (let k = 0; k < 16; k++) {
        const ang = (k / 16) * Math.PI * 2;
        const dist = size * (k % 2 ? 1.0 : 1.45);
        const rx = cx + Math.cos(ang) * dist;
        const ry = cy + Math.sin(ang) * dist;
        if (rx < 0 || ry < 0 || rx >= f.w || ry >= f.h) continue;
        this.sample(rgba, f.w, f.h, rx, ry, spanX, spanY, this.tmp);
        let m = 0;
        for (let i = 0; i < this.len; i++) m += this.tmp[i];
        m /= this.len;
        let dot = 0;
        let sq = 0;
        for (let i = 0; i < this.len; i++) {
          const v = this.tmp[i] - m;
          dot += v * this.ref[i];
          sq += v * v;
        }
        const z = sq > 1e-6 ? dot / Math.sqrt(sq) : 0;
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
    const spanX = Math.max(4, bw * 0.92);
    const spanY = Math.max(4, bh * 0.92);
    this.sample(f.rgba, f.w, f.h, cx, cy, spanX, spanY, this.tmp);
    let m = 0;
    for (let i = 0; i < this.len; i++) m += this.tmp[i];
    m /= this.len;
    let dot = 0;
    let sq = 0;
    for (let i = 0; i < this.len; i++) {
      const v = this.tmp[i] - m;
      dot += v * this.ref[i];
      sq += v * v;
    }
    return sq > 1e-6 ? dot / Math.sqrt(sq) : 0;
  }

  /** How much a candidate looks like the scenery around the selection (1 = indistinguishable). */
  simBackground(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number): number {
    if (!this.ringOk || !f.rgba) return 0;
    histOf(f.rgba, f.w, f.h, cx, cy, Math.max(3, bw * 0.42), Math.max(3, bh * 0.42), this.hTmp);
    return bhatt(this.hTmp, this.ringHist);
  }

  /** Colour agreement of a candidate with the selection as it was placed. */
  simColor(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number): number {
    if (!f.rgba) return 0;
    histOf(f.rgba, f.w, f.h, cx, cy, Math.max(3, bw * 0.42), Math.max(3, bh * 0.42), this.hTmp);
    return bhatt(this.hTmp, this.refHist);
  }

  /**
   * Search `tpl` over a lattice of the frame around (cx, cy). Returns the best offset in frame pixels, the
   * correlation there, and how much it beats the best peak anywhere else.
   */
  private search(rgba: Uint8ClampedArray | Uint8Array, w: number, h: number, tpl: Float32Array, cx: number, cy: number, spanX: number, spanY: number, radius: number): AnchorHit | null {
    const stepX0 = spanX / (this.n - 1);
    const stepY0 = spanY / (this.n - 1);
    const rx = Math.max(1, Math.min(8, Math.round(radius / stepX0)));
    const ry = Math.max(1, Math.min(8, Math.round(radius / stepY0)));
    const { gw, stepX, stepY } = this.lattice(rgba, w, h, cx, cy, spanX, spanY, rx, ry);
    const sc = this.scores;
    const coarse = rx > 3 || ry > 3 ? 2 : 1;

    let best = -2;
    let bix = rx;
    let biy = ry;
    for (let iy = 0; iy <= 2 * ry; iy += coarse) {
      for (let ix = 0; ix <= 2 * rx; ix += coarse) {
        const z = this.znccAt(tpl, gw, ix, iy);
        sc[iy * gw + ix] = z;
        if (z > best) {
          best = z;
          bix = ix;
          biy = iy;
        }
      }
    }
    if (best < -1) return null;

    // refine around the coarse winner at single-lattice resolution
    const cix = bix;
    const ciy = biy;
    for (let iy = Math.max(0, ciy - coarse); iy <= Math.min(2 * ry, ciy + coarse); iy++) {
      for (let ix = Math.max(0, cix - coarse); ix <= Math.min(2 * rx, cix + coarse); ix++) {
        if (ix === cix && iy === ciy) continue;
        const z = this.znccAt(tpl, gw, ix, iy);
        sc[iy * gw + ix] = z;
        if (z > best) {
          best = z;
          bix = ix;
          biy = iy;
        }
      }
    }

    // second-best peak away from the winner: a repetitive background shows up here
    let second = -2;
    for (let iy = 0; iy <= 2 * ry; iy += coarse) {
      for (let ix = 0; ix <= 2 * rx; ix += coarse) {
        if (Math.abs(ix - bix) <= 1 && Math.abs(iy - biy) <= 1) continue;
        const z = sc[iy * gw + ix];
        if (z > second) second = z;
      }
    }

    // sub-lattice parabola through the four neighbours of the winner
    const zl = bix > 0 ? this.znccAt(tpl, gw, bix - 1, biy) : best;
    const zr = bix < 2 * rx ? this.znccAt(tpl, gw, bix + 1, biy) : best;
    const zu = biy > 0 ? this.znccAt(tpl, gw, bix, biy - 1) : best;
    const zd = biy < 2 * ry ? this.znccAt(tpl, gw, bix, biy + 1) : best;
    const denX = zl - 2 * best + zr;
    const denY = zu - 2 * best + zd;
    const subX = denX < -1e-5 ? Math.max(-0.5, Math.min(0.5, (0.5 * (zl - zr)) / denX)) : 0;
    const subY = denY < -1e-5 ? Math.max(-0.5, Math.min(0.5, (0.5 * (zu - zd)) / denY)) : 0;

    return { dx: (bix - rx + subX) * stepX, dy: (biy - ry + subY) * stepY, zncc: best, margin: best - Math.max(second, -1) };
  }

  /**
   * Re-register the selection around (cx, cy). `useRecent` searches the slowly-updated template instead of the
   * untouched one (used when the target has turned or changed lighting and no longer matches frame 0).
   */
  locate(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number, radius: number, useRecent = false): AnchorHit | null {
    const rgba = f.rgba;
    if (!rgba) return null;
    const tpl = useRecent ? (this.recentOk ? this.recent : null) : this.refOk ? this.ref : null;
    if (!tpl) return null;
    return this.search(rgba, f.w, f.h, tpl, cx, cy, Math.max(4, bw * 0.92), Math.max(4, bh * 0.92), radius);
  }

  /**
   * Round-trip check of a move: take what is at the new place on this frame and look for it on the previous frame.
   * Returns the distance between where it should have come from and where it was actually found (px); 0 = the
   * move is consistent in both directions.
   */
  roundTrip(f: TrackerFrame, fromX: number, fromY: number, toX: number, toY: number, bw: number, bh: number, radius: number): number {
    const rgba = f.rgba;
    const prev = this.prevRgba;
    if (!rgba || !prev || prev === rgba || this.prevW !== f.w || this.prevH !== f.h) return 0;
    const spanX = Math.max(4, bw * 0.92);
    const spanY = Math.max(4, bh * 0.92);
    this.sample(rgba, f.w, f.h, toX, toY, spanX, spanY, this.tmp2);
    if (this.normalise(this.tmp2) < 1e-3) return 0;
    // search the previous frame around the new place; a consistent move finds the content at the old place
    const hit = this.search(prev, f.w, f.h, this.tmp2, toX, toY, spanX, spanY, radius);
    if (!hit || hit.zncc < 0.5) return Infinity;
    return Math.hypot(toX + hit.dx - fromX, toY + hit.dy - fromY);
  }

  /**
   * Teach the slowly-updated template what the target looks like now. Only called on a solid, anchored, crisp
   * frame, so the template can never absorb a distractor.
   */
  commit(f: TrackerFrame, cx: number, cy: number, bw: number, bh: number, weight: number): void {
    const rgba = f.rgba;
    if (!rgba) return;
    const spanX = Math.max(4, bw * 0.92);
    const spanY = Math.max(4, bh * 0.92);
    this.sample(rgba, f.w, f.h, cx, cy, spanX, spanY, this.tmp);
    if (!this.recentOk) {
      this.recent.set(this.tmp);
      if (this.normalise(this.recent) > 1e-3) this.recentOk = true;
      return;
    }
    for (let i = 0; i < this.len; i++) this.recent[i] = this.recent[i] * (1 - weight) + this.tmp[i] * weight;
    if (this.normalise(this.recent) < 1e-3) this.recentOk = false;
  }

  /** Forget the moving template (after a re-acquisition the recent look may be the wrong thing). */
  dropRecent(): void {
    this.recentOk = false;
  }
}
