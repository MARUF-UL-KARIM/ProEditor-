// Global camera-shake (ego-motion) estimator and directional motion-blur template synthesis.
//
// Why this exists:
//   Handheld camera shake moves the entire background suddenly (+20 to -30 px in one frame), which breaks
//   smooth inertia predictors (velocity points opposite to the shake reversal!). By measuring the dominant
//   background translation directly across a tiny (~80x60) luma grid in ~0.15 ms while masking out the
//   tracked object box, every tracker separates camera shake (camDx, camDy) from true object motion.
//   Directional blur synthesis applies the predicted displacement vector to the crisp reference template so
//   high-speed smeared targets match cleanly without drifting from template updates.
import type { TrackerFrame } from './pointTracker';

export interface ShakeEstimate {
  /** estimated global background translation since previous frame, in full-frame pixels */
  dx: number;
  dy: number;
  /** 0..1 confidence that the estimated shift reflects genuine textured background motion */
  conf: number;
}

const MAX_DIM = 80;
const MAX_SHIFT_X = 20;
const MAX_SHIFT_Y = 15;

export class CameraShakeEstimator {
  private w = 0;
  private h = 0;
  private prev = new Float32Array(0);
  private curr = new Float32Array(0);
  private mask = new Uint8Array(0);
  private projX0 = new Float64Array(MAX_DIM);
  private projX1 = new Float64Array(MAX_DIM);
  private projY0 = new Float64Array(MAX_DIM);
  private projY1 = new Float64Array(MAX_DIM);
  private rowCnt = new Int32Array(MAX_DIM);
  private colCnt = new Int32Array(MAX_DIM);
  private peakX = new Int32Array(3);
  private peakScoreX = new Float64Array(3);
  private peakY = new Int32Array(3);
  private peakScoreY = new Float64Array(3);
  private candDx = new Float64Array(12);
  private candDy = new Float64Array(12);
  private tileScores = new Float64Array(9);
  private cPrev = new Float32Array(25 * 20);
  private cCurr = new Float32Array(25 * 20);
  private cMask = new Uint8Array(25 * 20);
  private hasPrev = false;
  private lastDx = 0;
  private lastDy = 0;

  private gridSize(fw: number, fh: number): { gw: number; gh: number } {
    const scale = Math.min(1, MAX_DIM / Math.max(fw, fh));
    const gw = Math.max(16, Math.min(MAX_DIM, Math.round(fw * scale)));
    const gh = Math.max(12, Math.min(MAX_DIM, Math.round(fh * scale)));
    return { gw, gh };
  }

  private sampleFrame(f: TrackerFrame, dst: Float32Array, gw: number, gh: number) {
    const fw = f.w;
    const fh = f.h;
    if (f.gray.length >= fw * fh) {
      const gray = f.gray;
      for (let y = 0; y < gh; y++) {
        const sy = Math.min(fh - 1, Math.floor(((y + 0.5) * fh) / gh));
        const row = sy * fw;
        const off = y * gw;
        for (let x = 0; x < gw; x++) {
          const sx = Math.min(fw - 1, Math.floor(((x + 0.5) * fw) / gw));
          dst[off + x] = gray[row + sx];
        }
      }
    } else if (f.rgba) {
      const rgba = f.rgba;
      for (let y = 0; y < gh; y++) {
        const sy = Math.min(fh - 1, Math.floor(((y + 0.5) * fh) / gh));
        const row = sy * fw;
        const off = y * gw;
        for (let x = 0; x < gw; x++) {
          const sx = Math.min(fw - 1, Math.floor(((x + 0.5) * fw) / gw));
          const p = (row + sx) << 2;
          dst[off + x] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) * 0.00390625;
        }
      }
    }
  }

  reset(f: TrackerFrame) {
    const { gw, gh } = this.gridSize(f.w, f.h);
    const len = gw * gh;
    if (this.curr.length !== len) {
      this.prev = new Float32Array(len);
      this.curr = new Float32Array(len);
      this.mask = new Uint8Array(len);
    }
    this.w = gw;
    this.h = gh;
    this.sampleFrame(f, this.curr, gw, gh);
    this.prev.set(this.curr);
    this.hasPrev = true;
    this.lastDx = 0;
    this.lastDy = 0;
  }

  /** Advance internal frame buffer without running search (used when another tracker already estimated camera shake). */
  updateFrame(f: TrackerFrame) {
    const { gw, gh } = this.gridSize(f.w, f.h);
    if (!this.hasPrev || this.w !== gw || this.h !== gh) {
      this.reset(f);
      return;
    }
    const tmp = this.prev;
    this.prev = this.curr;
    this.curr = tmp;
    this.sampleFrame(f, this.curr, gw, gh);
  }

  /**
   * Estimate global frame displacement (camDx, camDy) from previous frame to `f`, masking out an optional
   * object box `[exclCx, exclCy, exclW, exclH]` in full-frame pixels so object motion never biases camera shake.
   */
  estimate(f: TrackerFrame, exclCx = -1, exclCy = -1, exclW = 0, exclH = 0): ShakeEstimate {
    const { gw, gh } = this.gridSize(f.w, f.h);
    if (!this.hasPrev || this.w !== gw || this.h !== gh) {
      this.reset(f);
      return { dx: 0, dy: 0, conf: 0 };
    }

    const tmp = this.prev;
    this.prev = this.curr;
    this.curr = tmp;
    this.sampleFrame(f, this.curr, gw, gh);

    const sxToGrid = gw / Math.max(1, f.w);
    const syToGrid = gh / Math.max(1, f.h);
    const ex0 = exclW > 0 ? Math.floor((exclCx - exclW * 0.72) * sxToGrid) : -1;
    const ex1 = exclW > 0 ? Math.ceil((exclCx + exclW * 0.72) * sxToGrid) : -1;
    const ey0 = exclH > 0 ? Math.floor((exclCy - exclH * 0.72) * syToGrid) : -1;
    const ey1 = exclH > 0 ? Math.ceil((exclCy + exclH * 0.72) * syToGrid) : -1;

    this.mask.fill(1);
    let bgCount = gw * gh;
    if (exclW > 0 && exclH > 0) {
      const yA = Math.max(0, ey0);
      const yB = Math.min(gh - 1, ey1);
      const xA = Math.max(0, ex0);
      const xB = Math.min(gw - 1, ex1);
      // Leave at least ~35% of the frame unmasked so giant objects fall back to full-frame background
      const boxArea = Math.max(0, (xB - xA + 1) * (yB - yA + 1));
      if (boxArea < gw * gh * 0.6) {
        for (let y = yA; y <= yB; y++) {
          const row = y * gw;
          for (let x = xA; x <= xB; x++) {
            this.mask[row + x] = 0;
            bgCount--;
          }
        }
      }
    }
    if (bgCount < 32) return { dx: 0, dy: 0, conf: 0 };

    // 1. Check background texture / variance first so uniform fades or opaque cards return conf = 0 cleanly
    let sumP = 0;
    let sumP2 = 0;
    let sumN = 0;
    for (let i = 0; i < gw * gh; i++) {
      if (!this.mask[i]) continue;
      const v = this.prev[i];
      sumP += v;
      sumP2 += v * v;
      sumN++;
    }
    const meanP = sumP / Math.max(1, sumN);
    const stdP = Math.sqrt(Math.max(0, sumP2 / Math.max(1, sumN) - meanP * meanP));
    if (stdP < 2.2) return { dx: 0, dy: 0, conf: 0 };

    // 2. Fast 1D mean-subtracted projection cross-correlation to catch even +/- 100px+ sudden whip shakes
    this.projX0.fill(0, 0, gw);
    this.projX1.fill(0, 0, gw);
    this.colCnt.fill(0, 0, gw);
    this.projY0.fill(0, 0, gh);
    this.projY1.fill(0, 0, gh);
    this.rowCnt.fill(0, 0, gh);

    let sumC = 0;
    for (let i = 0; i < gw * gh; i++) {
      if (this.mask[i]) sumC += this.curr[i];
    }
    const meanC = sumC / Math.max(1, sumN);

    for (let y = 0; y < gh; y++) {
      const row = y * gw;
      for (let x = 0; x < gw; x++) {
        const idx = row + x;
        if (!this.mask[idx]) continue;
        const p = this.prev[idx] - meanP;
        const c = this.curr[idx] - meanC;
        this.projX0[x] += p;
        this.projX1[x] += c;
        this.colCnt[x]++;
        this.projY0[y] += p;
        this.projY1[y] += c;
        this.rowCnt[y]++;
      }
    }
    for (let x = 0; x < gw; x++) {
      if (this.colCnt[x] > 0) {
        this.projX0[x] /= this.colCnt[x];
        this.projX1[x] /= this.colCnt[x];
      }
    }
    for (let y = 0; y < gh; y++) {
      if (this.rowCnt[y] > 0) {
        this.projY0[y] /= this.rowCnt[y];
        this.projY1[y] /= this.rowCnt[y];
      }
    }

    const maxSx = Math.min(MAX_SHIFT_X, Math.floor(gw * 0.3));
    const maxSy = Math.min(MAX_SHIFT_Y, Math.floor(gh * 0.3));
    this.top1DShifts(this.projX0, this.projX1, gw, maxSx, this.peakX, this.peakScoreX);
    this.top1DShifts(this.projY0, this.projY1, gh, maxSy, this.peakY, this.peakScoreY);

    // Build candidate shifts: (0,0), previous shift, top 2x2 from projections, and clamped projection pairs
    let nCand = 0;
    const pushCand = (dx: number, dy: number) => {
      for (let k = 0; k < nCand; k++) {
        if (Math.abs(this.candDx[k] - dx) < 0.6 && Math.abs(this.candDy[k] - dy) < 0.6) return;
      }
      if (nCand < this.candDx.length) {
        this.candDx[nCand] = dx;
        this.candDy[nCand] = dy;
        nCand++;
      }
    };

    pushCand(0, 0);
    pushCand(Math.round(this.lastDx * sxToGrid), Math.round(this.lastDy * syToGrid));

    // Fast 4x-downsampled 2D exhaustive coarse block sweep (~0.02 ms) catches diagonal + whip shakes
    const cw = Math.max(4, gw >> 2);
    const ch = Math.max(3, gh >> 2);
    if (this.cPrev.length < cw * ch) {
      this.cPrev = new Float32Array(cw * ch);
      this.cCurr = new Float32Array(cw * ch);
      this.cMask = new Uint8Array(cw * ch);
    }
    const cPrev = this.cPrev;
    const cCurr = this.cCurr;
    const cMask = this.cMask;
    for (let cy = 0; cy < ch; cy++) {
      const yBase = cy << 2;
      for (let cx = 0; cx < cw; cx++) {
        const xBase = cx << 2;
        let sp = 0, sc = 0, cnt = 0;
        for (let dy = 0; dy < 4 && yBase + dy < gh; dy++) {
          const row = (yBase + dy) * gw + xBase;
          for (let dx = 0; dx < 4 && xBase + dx < gw; dx++) {
            const idx = row + dx;
            if (!this.mask[idx]) continue;
            sp += this.prev[idx];
            sc += this.curr[idx];
            cnt++;
          }
        }
        const ci = cy * cw + cx;
        if (cnt >= 4) {
          cPrev[ci] = sp / cnt;
          cCurr[ci] = sc / cnt;
          cMask[ci] = 1;
        } else {
          cMask[ci] = 0;
        }
      }
    }

    const cMaxX = Math.max(1, Math.ceil(maxSx / 4));
    const cMaxY = Math.max(1, Math.ceil(maxSy / 4));
    let cBest1 = Infinity, cDx1 = 0, cDy1 = 0;
    let cBest2 = Infinity, cDx2 = 0, cDy2 = 0;
    for (let cdy = -cMaxY; cdy <= cMaxY; cdy++) {
      for (let cdx = -cMaxX; cdx <= cMaxX; cdx++) {
        let sad = 0, cnt = 0;
        for (let cy = 0; cy < ch; cy++) {
          const ny = cy + cdy;
          if (ny < 0 || ny >= ch) continue;
          const r0 = cy * cw;
          const r1 = ny * cw;
          for (let cx = 0; cx < cw; cx++) {
            const nx = cx + cdx;
            if (nx < 0 || nx >= cw) continue;
            const i0 = r0 + cx;
            if (!cMask[i0] || !cMask[r1 + nx]) continue;
            const d = cPrev[i0] - cCurr[r1 + nx];
            sad += d >= 0 ? d : -d;
            cnt++;
          }
        }
        if (cnt < Math.max(8, (cw * ch) >> 2)) continue;
        const cost = sad / cnt;
        if (cost < cBest1) {
          cBest2 = cBest1; cDx2 = cDx1; cDy2 = cDy1;
          cBest1 = cost; cDx1 = cdx * 4; cDy1 = cdy * 4;
        } else if (cost < cBest2 && (Math.abs(cdx * 4 - cDx1) >= 4 || Math.abs(cdy * 4 - cDy1) >= 4)) {
          cBest2 = cost; cDx2 = cdx * 4; cDy2 = cdy * 4;
        }
      }
    }
    if (Number.isFinite(cBest1)) pushCand(cDx1, cDy1);
    if (Number.isFinite(cBest2)) pushCand(cDx2, cDy2);
    for (let ix = 0; ix < 2; ix++) {
      for (let iy = 0; iy < 2; iy++) {
        pushCand(this.peakX[ix], this.peakY[iy]);
      }
    }

    // 3. Score candidates with robust median ZSAD across 9 background tiles
    let bestDx = 0;
    let bestDy = 0;
    let bestCost = Infinity;
    let zeroCost = Infinity;

    for (let c = 0; c < nCand; c++) {
      const cost = this.scoreShiftTiles(gw, gh, Math.round(this.candDx[c]), Math.round(this.candDy[c]));
      if (c === 0) zeroCost = cost;
      if (cost < bestCost) {
        bestCost = cost;
        bestDx = Math.round(this.candDx[c]);
        bestDy = Math.round(this.candDy[c]);
      }
    }

    if (!Number.isFinite(bestCost)) return { dx: 0, dy: 0, conf: 0 };
    if (zeroCost <= bestCost * 1.03) {
      bestDx = 0;
      bestDy = 0;
      bestCost = zeroCost;
    }

    // 4. Local 5x5 grid ZSAD refinement around coarse winner (+-2 grid cells catches 4x4 cell alignment)
    let rx = bestDx;
    let ry = bestDy;
    let rCost = bestCost;
    for (let dy = -2; dy <= 2; dy++) {
      for (let dx = -2; dx <= 2; dx++) {
        if (dx === 0 && dy === 0) continue;
        const c = this.scoreShiftTiles(gw, gh, bestDx + dx, bestDy + dy);
        if (c < rCost) {
          rCost = c;
          rx = bestDx + dx;
          ry = bestDy + dy;
        }
      }
    }

    // Sub-pixel Gauss-Newton polish (3 iterations over unmasked background interior)
    let subDx = rx;
    let subDy = ry;
    const prev = this.prev;
    const curr = this.curr;
    const mask = this.mask;
    const biasDiff = meanC - meanP;

    for (let it = 0; it < 3; it++) {
      let sxx = 0;
      let sxy = 0;
      let syy = 0;
      let bx = 0;
      let by = 0;
      let samples = 0;
      for (let y = 2; y < gh - 2; y += 2) {
        const cy = y + subDy;
        if (cy < 1 || cy >= gh - 2) continue;
        const yi = cy | 0;
        const fy = cy - yi;
        const omfy = 1 - fy;
        const pRow = y * gw;
        const cRow0 = yi * gw;
        const cRow1 = cRow0 + gw;
        for (let x = 2; x < gw - 2; x += 2) {
          const pIdx = pRow + x;
          if (!mask[pIdx]) continue;
          const cx = x + subDx;
          if (cx < 1 || cx >= gw - 2) continue;
          const xi = cx | 0;
          const fx = cx - xi;
          const omfx = 1 - fx;
          const cIdx0 = cRow0 + xi;
          const cIdx1 = cRow1 + xi;
          const cVal =
            (curr[cIdx0] * omfx + curr[cIdx0 + 1] * fx) * omfy +
            (curr[cIdx1] * omfx + curr[cIdx1 + 1] * fx) * fy;
          const gx = (prev[pIdx + 1] - prev[pIdx - 1]) * 0.5;
          const gy = (prev[pIdx + gw] - prev[pIdx - gw]) * 0.5;
          const g2 = gx * gx + gy * gy;
          if (g2 < 0.25) continue;
          const residual = prev[pIdx] + biasDiff - cVal;
          // Huber weight rejects foreground / parallax outliers cleanly
          const h = Math.abs(residual) <= 12 ? 1 : 12 / Math.abs(residual);
          sxx += h * gx * gx;
          sxy += h * gx * gy;
          syy += h * gy * gy;
          bx += h * gx * residual;
          by += h * gy * residual;
          samples++;
        }
      }
      if (samples < 12) break;
      const det = sxx * syy - sxy * sxy;
      if (det <= 1e-6) break;
      const invDet = 1 / det;
      const ddx = (syy * bx - sxy * by) * invDet;
      const ddy = (sxx * by - sxy * bx) * invDet;
      if (Math.hypot(ddx, ddy) > 1.8) break;
      subDx += ddx;
      subDy += ddy;
      if (ddx * ddx + ddy * ddy < 1e-4) break;
    }

    // Verify refined shift improved or stayed competitive against frame difference
    const stdConf = Math.max(0, 1 - rCost / Math.max(4, stdP * 0.92));
    const relGain = zeroCost > 4 && (rx !== 0 || ry !== 0) ? Math.max(0, 1 - rCost / zeroCost) : 0;
    const confRaw = Math.max(stdConf, relGain);
    const fullDx = subDx / sxToGrid;
    const fullDy = subDy / syToGrid;

    if (confRaw < 0.24 || !Number.isFinite(fullDx) || !Number.isFinite(fullDy)) {
      return { dx: 0, dy: 0, conf: 0 };
    }
    this.lastDx = fullDx;
    this.lastDy = fullDy;
    return { dx: fullDx, dy: fullDy, conf: confRaw };
  }

  private top1DShifts(a: Float64Array, b: Float64Array, len: number, maxS: number, outIdx: Int32Array, outSc: Float64Array) {
    outIdx.fill(0);
    outSc.fill(-Infinity);
    for (let s = -maxS; s <= maxS; s++) {
      const start = Math.max(0, -s);
      const end = Math.min(len, len - s);
      if (end - start < 6) continue;
      let num = 0;
      let da = 0;
      let db = 0;
      for (let i = start; i < end; i++) {
        const va = a[i];
        const vb = b[i + s];
        num += va * vb;
        da += va * va;
        db += vb * vb;
      }
      const den = Math.sqrt(da * db);
      const sc = den > 1e-9 ? num / den : -1;
      for (let k = 0; k < 3; k++) {
        if (sc > outSc[k]) {
          for (let j = 2; j > k; j--) {
            outSc[j] = outSc[j - 1];
            outIdx[j] = outIdx[j - 1];
          }
          outSc[k] = sc;
          outIdx[k] = s;
          break;
        }
      }
    }
  }

  private scoreShiftTiles(gw: number, gh: number, dx: number, dy: number): number {
    const prev = this.prev;
    const curr = this.curr;
    const mask = this.mask;
    const tScores = this.tileScores;
    let nTiles = 0;

    for (let ty = 0; ty < 3; ty++) {
      const y0 = Math.floor((ty * gh) / 3);
      const y1 = Math.floor(((ty + 1) * gh) / 3);
      for (let tx = 0; tx < 3; tx++) {
        const x0 = Math.floor((tx * gw) / 3);
        const x1 = Math.floor(((tx + 1) * gw) / 3);
        let sum = 0;
        let cnt = 0;
        let meanP = 0;
        let meanC = 0;
        for (let y = y0; y < y1; y += 2) {
          const ny = y + dy;
          if (ny < 0 || ny >= gh) continue;
          const pRow = y * gw;
          const cRow = ny * gw;
          for (let x = x0; x < x1; x += 2) {
            const pIdx = pRow + x;
            if (!mask[pIdx]) continue;
            const nx = x + dx;
            if (nx < 0 || nx >= gw) continue;
            meanP += prev[pIdx];
            meanC += curr[cRow + nx];
            cnt++;
          }
        }
        if (cnt < 6) continue;
        meanP /= cnt;
        meanC /= cnt;
        const shiftBias = meanC - meanP;
        for (let y = y0; y < y1; y += 2) {
          const ny = y + dy;
          if (ny < 0 || ny >= gh) continue;
          const pRow = y * gw;
          const cRow = ny * gw;
          for (let x = x0; x < x1; x += 2) {
            const pIdx = pRow + x;
            if (!mask[pIdx]) continue;
            const nx = x + dx;
            if (nx < 0 || nx >= gw) continue;
            const d = prev[pIdx] + shiftBias - curr[cRow + nx];
            sum += d >= 0 ? d : -d;
          }
        }
        tScores[nTiles++] = sum / cnt;
      }
    }
    if (nTiles === 0) return Infinity;
    const sub = tScores.subarray(0, nTiles);
    sub.sort();
    // Lower-median across tiles ignores both border-clipped tiles and moving foreground occluders
    return sub[Math.min(nTiles - 1, nTiles >> 1)];
  }
}

/**
 * Synthesize a zero-mean unit-norm motion-blurred template along pixel displacement (bx, by)
 * directly from an immutable sharp reference template (`S × S`).
 * Zero drift: never modifies `src`, strictly models physical linear shutter blur!
 */
export function blurTemplateAlongMotion(
  src: Float32Array,
  S: number,
  bx: number,
  by: number,
  objSize: number,
  out: Float32Array,
): Float32Array | null {
  const bLen = Math.hypot(bx, by);
  if (bLen < 2.5 || objSize < 6) return null;
  // Convert frame pixel smear length to normalized S×S template pixels
  const pxSpanX = (bx / objSize) * S;
  const pxSpanY = (by / objSize) * S;
  const taps = Math.max(3, Math.min(9, Math.round(Math.hypot(pxSpanX, pxSpanY)) | 1));
  const halfTaps = (taps - 1) * 0.5;
  const len = S * S;
  out.fill(0, 0, len);

  for (let t = 0; t < taps; t++) {
    const u = halfTaps > 0 ? (t - halfTaps) / taps : 0;
    const ox = pxSpanX * u;
    const oy = pxSpanY * u;
    for (let y = 0; y < S; y++) {
      const sy = y + oy;
      if (sy < 0 || sy >= S - 1) continue;
      const y0 = sy | 0;
      const y1 = y0 + 1;
      const fy = sy - y0;
      const omfy = 1 - fy;
      const r0 = y0 * S;
      const r1 = y1 * S;
      const dstRow = y * S;
      for (let x = 0; x < S; x++) {
        const sx = x + ox;
        if (sx < 0 || sx >= S - 1) continue;
        const x0 = sx | 0;
        const x1 = x0 + 1;
        const fx = sx - x0;
        const omfx = 1 - fx;
        out[dstRow + x] +=
          (src[r0 + x0] * omfx + src[r0 + x1] * fx) * omfy +
          (src[r1 + x0] * omfx + src[r1 + x1] * fx) * fy;
      }
    }
  }

  let mean = 0;
  for (let i = 0; i < len; i++) mean += out[i];
  mean /= len;
  let sq = 0;
  for (let i = 0; i < len; i++) {
    const v = out[i] - mean;
    out[i] = v;
    sq += v * v;
  }
  if (sq <= 1e-8) return null;
  const inv = 1 / Math.sqrt(sq);
  for (let i = 0; i < len; i++) out[i] *= inv;
  return out;
}
