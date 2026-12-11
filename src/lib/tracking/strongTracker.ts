// Strong tracker: the Edge Track circle with a memory.
//
// It fuses the four things the user asked for — the colours of the tracking dots, a depth cue, the existing edge
// tracking and the object tracker (NanoTrack) — and it never gives up on a target that leaves the picture or goes
// behind something: while the target is away it keeps searching the frame with the remembered colour + depth +
// structure signature, and the moment the target comes back it is detected again and tracking resumes.
//
// Cost control: colour and depth are read only inside the tracking circle (see appearance.ts), the object tracker
// is consulted on a cadence rather than on every frame, and the whole class only exists when Strong tracker is on.
import {
  DEPTH_LEN,
  DepthField,
  SIG_BINS,
  circleAt,
  circleOf,
  colorSim,
  depthSim,
  depthSignature,
  sampleColorSig,
} from './appearance';
import { EdgeTracker, type EdgeTrackerOptions } from './edgeTracker';
import { MistakeLedger } from './guard';
import { quadCx, quadCy, quadSize, rectQuad } from './math';
import type { NanoTracker } from './nano';
import type { StepOut, TrackerFrame } from './pointTracker';
import { correlate, extractPatch, searchTemplate } from './vision';

const TPL = 20;

export interface StrongTrackerOptions extends EdgeTrackerOptions {
  /** object tracker fused with the edge dots; null when the network could not be loaded (colour + depth still run) */
  nano: NanoTracker | null;
}

interface Candidate {
  x: number;
  y: number;
  s: number;
}

interface Crop {
  w: number;
  h: number;
  x0: number;
  y0: number;
  img: Float32Array;
}

export class StrongEdgeTracker {
  readonly pyramidLevels = 0;

  private edge: EdgeTracker;
  private nano: NanoTracker | null;
  private ledger = new MistakeLedger();
  private frameNo = 0;
  private hasMem = false;
  private memColor = new Float32Array(SIG_BINS);
  private memDepth = new Float32Array(DEPTH_LEN);
  private memTpl = new Float32Array(TPL * TPL);
  private memTplOk = false;
  private refSize = 0;
  private lastX = 0;
  private lastY = 0;
  private vx = 0;
  private vy = 0;
  private nanoX = 0;
  private nanoY = 0;
  private nanoVx = 0;
  private nanoVy = 0;
  private nanoLock = false;
  private disagree = 0;
  private lockFrames = 0;
  private weakLook = 0;
  private nanoDisagree = 0;
  private distrust = 0;
  private relockFails = 0;
  private lastRelock: { x: number; y: number; frame: number } | null = null;
  private cand: { x: number; y: number; frame: number } | null = null;
  private edgePending = false;
  private lastQuad: number[] | null = null;
  private sigTmp = new Float32Array(SIG_BINS);
  private depthTmp = new Float32Array(DEPTH_LEN);
  private cropGray = new Float32Array(0);
  private patchTmp = new Float32Array(TPL * TPL);
  private cands: Candidate[] = [];

  constructor(o: StrongTrackerOptions) {
    this.edge = new EdgeTracker({ ...o, strong: true });
    this.nano = o.nano;
  }

  initialPoints(): Float32Array {
    return this.edge.initialPoints();
  }

  async init(f: TrackerFrame, quad: ArrayLike<number>): Promise<string | null> {
    const err = this.edge.init(f, quad);
    if (err) return err;
    this.refSize = quadSize(quad);
    this.lastX = this.nanoX = quadCx(quad);
    this.lastY = this.nanoY = quadCy(quad);
    this.vx = this.vy = this.nanoVx = this.nanoVy = 0;
    this.disagree = 0;
    this.lockFrames = 0;
    this.weakLook = 0;
    this.nanoDisagree = 0;
    this.distrust = 0;
    this.relockFails = 0;
    this.nanoLock = false;
    this.lastRelock = null;
    this.cand = null;
    this.edgePending = false;
    this.lastQuad = Array.from(quad);
    if (this.nano) {
      try {
        const e2 = await this.nano.init(f, quad);
        if (e2) this.nano = null;
      } catch {
        this.nano = null;
      }
    }
    this.learn(f, quad, 1);
    this.hasMem = true;
    return null;
  }

  /** Gray crop around a point (only the neighbourhood of the circle is ever read). */
  private cropAround(f: TrackerFrame, cx: number, cy: number, half: number): Crop | null {
    const hasGray = f.gray.length >= f.w * f.h;
    const rgba = hasGray ? null : (f.rgba ?? f.ensureRgba?.() ?? null);
    if (!hasGray && !rgba) return null;
    const x0 = Math.max(0, Math.floor(cx - half));
    const y0 = Math.max(0, Math.floor(cy - half));
    const x1 = Math.min(f.w, Math.ceil(cx + half));
    const y1 = Math.min(f.h, Math.ceil(cy + half));
    const w = x1 - x0;
    const h = y1 - y0;
    if (w < 8 || h < 8) return null;
    if (this.cropGray.length < w * h) this.cropGray = new Float32Array(w * h);
    const img = this.cropGray.subarray(0, w * h);
    if (hasGray) {
      const gray = f.gray;
      for (let y = 0; y < h; y++) {
        const src = (y0 + y) * f.w + x0;
        const dst = y * w;
        for (let x = 0; x < w; x++) img[dst + x] = gray[src + x] * 0.00390625;
      }
    } else {
      for (let y = 0; y < h; y++) {
        let src = ((y0 + y) * f.w + x0) << 2;
        const dst = y * w;
        for (let x = 0; x < w; x++, src += 4) img[dst + x] = (77 * rgba![src] + 150 * rgba![src + 1] + 29 * rgba![src + 2]) * 0.00390625;
      }
    }
    return { w, h, x0, y0, img };
  }

  /** Small zero-mean patch of the circle, for the structure check of a re-detection candidate. */
  private patchAt(f: TrackerFrame, quad: ArrayLike<number>): Float32Array | null {
    const size = quadSize(quad);
    const crop = this.cropAround(f, quadCx(quad), quadCy(quad), Math.ceil(size * 0.75 + 6));
    if (!crop) return null;
    const local = [quad[0] - crop.x0, quad[1] - crop.y0, quad[2] - crop.x0, quad[3] - crop.y0, quad[4] - crop.x0, quad[5] - crop.y0, quad[6] - crop.x0, quad[7] - crop.y0];
    const r = extractPatch({ w: crop.w, h: crop.h, img: crop.img, gx: null, gy: null }, local, TPL, this.patchTmp);
    return r.std > 1.2 ? r.patch : null;
  }

  /** Colour + depth agreement of a circle with what the tracker remembers. Everything is read inside the circle. */
  private appearanceAt(f: TrackerFrame, quad: ArrayLike<number>, cachedField?: DepthField | null): number {
    if (!this.hasMem) return 0;
    const rgba = f.rgba ?? f.ensureRgba?.() ?? null;
    if (!rgba) return 0;
    const c = circleOf(quad, f.w, f.h);
    if (!c) return 0;
    if (sampleColorSig(rgba, f.w, f.h, c, this.sigTmp) < 6) return 0;
    const cs = colorSim(this.sigTmp, this.memColor);
    const aligned =
      cachedField &&
      Math.abs(cachedField.ox - c.x0) <= 2 &&
      Math.abs(cachedField.oy - c.y0) <= 2 &&
      Math.abs(cachedField.w - (c.x1 - c.x0 + 1)) <= 2 &&
      Math.abs(cachedField.h - (c.y1 - c.y0 + 1)) <= 2;
    const field = aligned
      ? cachedField
      : f.gray.length >= f.w * f.h
        ? DepthField.buildFromGray(f.gray, f.w, f.h, c)
        : DepthField.build(rgba, f.w, f.h, c);
    if (!field) return cs;
    depthSignature(field, c, this.depthTmp);
    return 0.68 * cs + 0.32 * depthSim(this.depthTmp, this.memDepth);
  }

  /** Remember what the target looks like (colour + depth + structure). `blend` 1 = replace, small = adapt. */
  private learn(f: TrackerFrame, quad: ArrayLike<number>, blend: number, cachedField?: DepthField | null) {
    const rgba = f.rgba ?? f.ensureRgba?.() ?? null;
    if (!rgba) return;
    const c = circleOf(quad, f.w, f.h);
    if (!c) return;
    const fresh = !this.hasMem || blend >= 1;
    if (sampleColorSig(rgba, f.w, f.h, c, this.sigTmp) >= 6) {
      if (fresh) this.memColor.set(this.sigTmp);
      else for (let i = 0; i < SIG_BINS; i++) this.memColor[i] += (this.sigTmp[i] - this.memColor[i]) * blend;
    }
    const aligned =
      cachedField &&
      Math.abs(cachedField.ox - c.x0) <= 2 &&
      Math.abs(cachedField.oy - c.y0) <= 2 &&
      Math.abs(cachedField.w - (c.x1 - c.x0 + 1)) <= 2 &&
      Math.abs(cachedField.h - (c.y1 - c.y0 + 1)) <= 2;
    const field = aligned
      ? cachedField
      : f.gray.length >= f.w * f.h
        ? DepthField.buildFromGray(f.gray, f.w, f.h, c)
        : DepthField.build(rgba, f.w, f.h, c);
    if (field && depthSignature(field, c, this.depthTmp) > 0) {
      if (fresh) this.memDepth.set(this.depthTmp);
      else for (let i = 0; i < DEPTH_LEN; i++) this.memDepth[i] += (this.depthTmp[i] - this.memDepth[i]) * blend;
    }
    const p = this.patchAt(f, quad);
    if (p) {
      if (fresh || !this.memTplOk) {
        this.memTpl.set(p);
        this.memTplOk = true;
      } else {
        let sq = 0;
        for (let i = 0; i < TPL * TPL; i++) {
          const v = this.memTpl[i] * (1 - blend) + p[i] * blend;
          this.memTpl[i] = v;
          sq += v * v;
        }
        const inv = sq > 1e-6 ? 1 / Math.sqrt(sq) : 1;
        for (let i = 0; i < TPL * TPL; i++) this.memTpl[i] *= inv;
      }
    }
  }

  /**
   * Look for the target anywhere in the frame. Coarse colour scan → colour + depth + structure check of the best
   * few → sub-pixel refinement → the same place must win on two consecutive frames → the object tracker confirms
   * it when available. Spots that already failed are skipped, so the same mistake is not repeated.
   */
  private async reacquire(f: TrackerFrame): Promise<number[] | null> {
    const rgba = f.rgba ?? f.ensureRgba?.() ?? null;
    if (!rgba || !this.hasMem) return null;
    const size = this.refSize;
    const step = Math.max(8, size * 0.4);
    const half = size * 0.5;
    const floor = Math.min(0.52, 0.34 + 0.06 * Math.min(3, this.relockFails));
    const cands = this.cands;
    cands.length = 0;
    for (let cy = half * 0.5; cy <= f.h - half * 0.5; cy += step) {
      for (let cx = half * 0.5; cx <= f.w - half * 0.5; cx += step) {
        const pen = this.ledger.penalty(cx, cy, this.frameNo);
        if (pen >= 0.75) continue;
        const c = circleAt(cx, cy, half, f.w, f.h);
        if (!c || sampleColorSig(rgba, f.w, f.h, c, this.sigTmp, 7) < 6) continue;
        const s = colorSim(this.sigTmp, this.memColor) * (1 - pen * 0.6);
        if (s < floor) continue;
        cands.push({ x: cx, y: cy, s });
      }
    }
    if (!cands.length) return null;
    cands.sort((a, b) => b.s - a.s);

    let best: Candidate | null = null;
    let bestScore = 0;
    let bestTpl = 1;
    for (let k = 0; k < Math.min(3, cands.length); k++) {
      const cd = cands[k];
      const quad = rectQuad(cd.x, cd.y, size, size, 0);
      const app = this.appearanceAt(f, quad);
      let score = 0.55 * cd.s + 0.45 * app;
      let tpl = 1;
      if (this.memTplOk) {
        const p = this.patchAt(f, quad);
        tpl = p ? correlate(p, this.memTpl) : 0;
        score = p ? 0.4 * cd.s + 0.3 * app + 0.3 * Math.max(0, tpl) : score * 0.8;
      }
      if (score > bestScore) {
        bestScore = score;
        best = cd;
        bestTpl = tpl;
      }
    }
    if (!best || bestScore < 0.5 + 0.05 * Math.min(3, this.relockFails) || (!this.nano && this.memTplOk && bestTpl < 0.28)) {
      // (a merely weak candidate is not a mistake — only a lock that failed again is noted in the ledger)
      return null;
    }

    // the same place has to win on two consecutive frames before anything is re-locked
    if (!this.cand || Math.hypot(this.cand.x - best.x, this.cand.y - best.y) > size * 0.9 || this.frameNo - this.cand.frame > 2) {
      this.cand = { x: best.x, y: best.y, frame: this.frameNo };
      return null;
    }

    // refine the grid position against the remembered structure so the re-locked circle sits on the target
    let rx = best.x;
    let ry = best.y;
    if (this.memTplOk) {
      const crop = this.cropAround(f, best.x, best.y, Math.ceil(size * 1.15 + 8));
      if (crop) {
        const local = rectQuad(best.x - crop.x0, best.y - crop.y0, size, size, 0);
        const hit = searchTemplate({ w: crop.w, h: crop.h, img: crop.img, gx: null, gy: null }, local, this.memTpl, TPL, Math.min(size * 0.5, Math.min(crop.w, crop.h) * 0.35), Math.max(2, size / 12));
        if (hit.score >= 0.4) {
          rx += hit.dx;
          ry += hit.dy;
        }
      }
    }

    if (this.nano) {
      try {
        const v = await this.nano.verifyAt(f, rx, ry, size);
        if (v.score < 0.5 || Math.hypot(v.x - rx, v.y - ry) > size * 0.6) {
          this.ledger.note(best.x, best.y, size * 0.5, this.frameNo, 90);
          this.cand = null;
          return null;
        }
        rx = v.x;
        ry = v.y;
      } catch {
        this.nano = null;
      }
    }
    this.cand = null;
    return rectQuad(rx, ry, size, size, 0);
  }

  /** Adopt a trusted quad from NanoTracker, seeding edge dots now or lazily once gradients recover from blur. */
  private adoptNanoQuad(f: TrackerFrame, quad: number[], conf: number): StepOut {
    const err = this.edge.init(f, quad, true);
    this.edgePending = !!err;
    this.lastQuad = quad.slice();
    return {
      quad: this.lastQuad,
      roi: this.lastQuad.slice(),
      conf: Math.min(1, conf),
      state: 0,
      lost: false,
      points: err ? null : this.edge.initialPoints(),
    };
  }

  async step(f: TrackerFrame): Promise<StepOut> {
    this.frameNo++;

    // Fast neural-lead mode: when Edge lost Canny gradients under heavy blur or recovery, let NanoTracker lead
    // instead of wasting time running a doomed EdgeTracker crop+solve every blurred frame, and re-seed Edge lazily.
    if (this.edgePending && this.nano) {
      let o: StepOut | null = null;
      try {
        o = await this.nano.step(f);
      } catch {
        this.nano = null;
        this.edgePending = false;
      }
      if (o && o.state === 0) {
        const ox = quadCx(o.quad);
        const oy = quadCy(o.quad);
        const pen = this.ledger.penalty(ox, oy, this.frameNo);
        const look = this.appearanceAt(f, o.quad);
        if (pen < 0.65 && (look >= 0.24 || o.conf >= 0.52)) {
          if (this.nanoLock) {
            this.nanoVx = this.nanoVx * 0.45 + (ox - this.nanoX) * 0.55;
            this.nanoVy = this.nanoVy * 0.45 + (oy - this.nanoY) * 0.55;
          }
          this.nanoX = ox;
          this.nanoY = oy;
          this.nanoLock = true;
          this.vx = this.vx * 0.45 + (ox - this.lastX) * 0.55;
          this.vy = this.vy * 0.45 + (oy - this.lastY) * 0.55;
          this.lastX = ox;
          this.lastY = oy;
          this.lockFrames++;
          this.weakLook = 0;
          if (this.distrust > 0) this.distrust--;

          if (
            (this.frameNo % 2 === 0 || o.conf >= 0.74) &&
            o.conf >= 0.62 &&
            this.nano &&
            this.nano.currentBlur < 0.28 &&
            !this.edge.init(f, o.quad, true)
          ) {
            this.edgePending = false;
            this.edge.hint(this.vx, this.vy);
            this.lastQuad = o.quad.slice();
            return { quad: this.lastQuad, roi: this.lastQuad.slice(), conf: Math.min(1, o.conf), state: 0, lost: false, points: this.edge.initialPoints() };
          }
          this.lastQuad = o.quad.slice();
          return { quad: this.lastQuad, roi: this.lastQuad.slice(), conf: Math.min(1, o.conf), state: 0, lost: false, points: null };
        }
      }
      this.nanoLock = !!(o && o.state === 0);
      this.lockFrames = 0;
      const q = this.lastQuad ?? rectQuad(this.lastX, this.lastY, this.refSize, this.refSize, 0);
      return { quad: q.slice(), roi: q.slice(), conf: 0, state: 1, lost: false, points: null };
    }

    // tell the dots which way the target is moving so their crop and warm start follow fast motion
    if (this.nanoLock && Math.hypot(this.nanoVx - this.vx, this.nanoVy - this.vy) > 4) {
      this.edge.hint(this.nanoVx, this.nanoVy);
    } else if (this.lockFrames > 0) {
      this.edge.hint(this.vx, this.vy);
    }

    const e = this.edge.step(f);
    const ex = quadCx(e.quad);
    const ey = quadCy(e.quad);
    const esz = quadSize(e.quad);
    const edgeNcc = this.edge.lastNcc;
    const cam = this.edge.lastCamShift;
    const shakeMag = Math.hypot(cam.dx, cam.dy);
    const edgeSpeed = Math.hypot(ex - this.lastX, ey - this.lastY);
    const locked = e.state === 0 && !e.lost && this.distrust === 0;

    // Consult the object tracker immediately whenever edges face fast motion/low NCC, blur, shake, disagreement,
    // low confidence, or loss; on rock-solid calm frames, keep it synced cleanly in planar gray and check every 14th frame.
    let o: StepOut | null = null;
    if (this.nano) {
      const needNano =
        !locked ||
        e.conf < 0.64 ||
        edgeNcc < 0.46 ||
        (edgeSpeed > Math.max(14, this.refSize * 0.45) && edgeNcc < 0.56) ||
        (shakeMag > 10.0 && (e.conf < 0.72 || edgeNcc < 0.54)) ||
        this.disagree > 0 ||
        this.distrust > 0 ||
        !this.nanoLock ||
        this.frameNo % 14 === 0;

      if (needNano) {
        try {
          o = await this.nano.step(f);
          const ox = quadCx(o.quad);
          const oy = quadCy(o.quad);
          if (o.state === 0 && this.nanoLock) {
            this.nanoVx = this.nanoVx * 0.45 + (ox - this.nanoX) * 0.55;
            this.nanoVy = this.nanoVy * 0.45 + (oy - this.nanoY) * 0.55;
          }
          this.nanoX = ox;
          this.nanoY = oy;
          this.nanoLock = o.state === 0;
        } catch {
          this.nano = null;
        }
      } else {
        this.nano.syncExternal(f, ex, ey, esz, esz, this.vx, this.vy, cam);
        this.nanoVx = this.vx;
        this.nanoVy = this.vy;
        this.nanoX = ex;
        this.nanoY = ey;
      }
    }
    if (this.distrust > 0) this.distrust--;

    if (locked) {
      this.lockFrames++;
      let out = e;
      let usedEdgeField = true;
      if (o && o.state === 0) {
        const ox = quadCx(o.quad);
        const oy = quadCy(o.quad);
        const oSize = quadSize(o.quad);
        const d = Math.hypot(ox - ex, oy - ey);
        const disagreeThr = Math.max(3.8, Math.max(esz, oSize) * 0.14);

        if (d > disagreeThr) {
          // Arbitrate edge vs object tracker using appearance + directional blur-aware structure agreement
          const appEdge = this.appearanceAt(f, e.quad, this.edge.lastDepth);
          const appNano = this.appearanceAt(f, o.quad);
          const nccNano = this.nano
            ? this.nano.blurAnchorSimAt(f, ox, oy, oSize, oSize, ox - this.lastX, oy - this.lastY)
            : 0;
          const edgeTrust = e.conf * 0.32 + appEdge * 0.30 + Math.max(0, edgeNcc) * 0.38;
          const nanoTrust = o.conf * 0.36 + appNano * 0.26 + Math.max(0, nccNano) * 0.38;

          this.disagree++;
          if (
            (o.conf >= 0.56 && (nanoTrust >= edgeTrust || e.conf < 0.58 || edgeNcc < 0.45 || this.disagree >= 2)) ||
            (e.conf < 0.55 && o.conf >= 0.50)
          ) {
            out = this.adoptNanoQuad(f, o.quad, Math.max(o.conf, nanoTrust));
            if (this.nano && this.nano.currentBlur >= 0.28) this.edgePending = true;
            this.disagree = 0;
            this.lockFrames = 0;
            this.weakLook = 0;
            usedEdgeField = false;
          } else {
            out = { ...e, conf: e.conf * 0.85 };
          }
        } else {
          this.disagree = 0;
          this.nanoDisagree = 0;
          if (o.conf >= 0.72 && e.conf < 0.58) {
            out = this.adoptNanoQuad(f, o.quad, o.conf * 0.94);
            if (this.nano && this.nano.currentBlur >= 0.28) this.edgePending = true;
            this.lockFrames = 0;
            this.weakLook = 0;
            usedEdgeField = false;
          } else {
            out = { ...e, conf: Math.min(1, e.conf * 1.06 + 0.04) };
          }
        }
      } else if (o) {
        // Object tracker returned lost; keep established EdgeTracker locks when structure or appearance still agrees
        this.nanoDisagree++;
        const cached = usedEdgeField ? this.edge.lastDepth : null;
        const lookNow = this.appearanceAt(f, out.quad, cached);
        const structOk = !this.memTplOk || (() => {
          const p = this.patchAt(f, out.quad);
          return p ? correlate(p, this.memTpl) >= 0.34 : false;
        })();
        if (
          (this.lockFrames <= 4 && (!structOk || lookNow < 0.42)) ||
          (!structOk && lookNow < 0.34) ||
          (this.nanoDisagree >= 2 && !structOk && edgeNcc < 0.48)
        ) {
          this.weakLook = 0;
          this.nanoDisagree = 0;
          this.distrust = 4;
          this.lockFrames = 0;
          if (this.nano?.isSearching) this.edgePending = true;
          return { ...e, state: 1, lost: false, conf: 0 };
        }
        out = { ...e, conf: e.conf * 0.88 };
      } else {
        this.nanoDisagree = 0;
      }

      // Quality guard: check every 4th frame or when weak/low-NCC, reusing edge DepthField
      if (this.frameNo % 4 === 0 || out.conf < 0.65 || edgeNcc < 0.45) {
        const cached = usedEdgeField ? this.edge.lastDepth : null;
        const look = this.appearanceAt(f, out.quad, cached);
        if (look >= 0.72 && out.conf >= 0.65 && edgeNcc >= 0.55) this.learn(f, out.quad, 0.05, cached);
        const badLook = look < 0.18 || (look < 0.28 && usedEdgeField && edgeNcc < 0.25);
        this.weakLook = badLook ? this.weakLook + 1 : 0;
        if (this.weakLook >= 2) {
          this.weakLook = 0;
          this.distrust = 6;
          this.lockFrames = 0;
          if (this.nano?.isSearching) this.edgePending = true;
          return { ...e, state: 1, lost: false, conf: 0 };
        }
      }

      const q = out.quad;
      const ncx = quadCx(q);
      const ncy = quadCy(q);
      this.vx = this.vx * 0.45 + (ncx - this.lastX) * 0.55;
      this.vy = this.vy * 0.45 + (ncy - this.lastY) * 0.55;
      this.lastX = ncx;
      this.lastY = ncy;
      this.lastQuad = q.slice();
      if (this.relockFails > 0 && this.lockFrames > 30) this.relockFails = 0;
      return out;
    }

    // ── the target is not where it was: out of the picture, or behind something ──
    this.lockFrames = 0;
    this.disagree = 0;
    this.weakLook = 0;
    if (this.lastRelock && this.frameNo - this.lastRelock.frame <= 8) {
      // A lock that is lost again within a few frames at the same place is the same mistake repeating.
      this.relockFails = Math.min(6, this.relockFails + 1);
      this.ledger.note(this.lastRelock.x, this.lastRelock.y, this.refSize * 0.6, this.frameNo, 150);
    }
    this.lastRelock = null;

    let found: number[] | null = null;
    let byObject = false;
    if (o && o.state === 0 && o.conf >= 0.5) {
      const ox = quadCx(o.quad);
      const oy = quadCy(o.quad);
      const osz = quadSize(o.quad);
      const pen = this.ledger.penalty(ox, oy, this.frameNo);
      const app = this.appearanceAt(f, o.quad);
      const structOk =
        !this.memTplOk ||
        (() => {
          const p = this.patchAt(f, o.quad);
          if (p && correlate(p, this.memTpl) >= 0.28) return true;
          return (this.nano?.currentBlur ?? 0) > 0.22
            ? (this.nano?.blurAnchorSimAt(f, ox, oy, osz, osz, ox - this.lastX, oy - this.lastY) ?? 0) >= 0.22
            : false;
        })();
      if (pen < 0.65 && structOk && (app >= 0.30 || o.conf >= 0.76)) {
        found = o.quad;
        byObject = true;
      }
    } else if (!this.nano) {
      // Without the object tracker the colour + depth + structure memory does the re-detection itself.
      found = await this.reacquire(f);
    }

    if (found) {
      const blurNow = byObject ? (this.nano?.currentBlur ?? 0) : 0;
      const initErr = blurNow >= 0.28 ? 'low-detail' : this.edge.init(f, found, true);
      if (!initErr || byObject) {
        const fx = quadCx(found);
        const fy = quadCy(found);
        if (this.nano && !byObject) this.nano.relocate(f, fx, fy, quadSize(found), quadSize(found));
        this.lastX = this.nanoX = fx;
        this.lastY = this.nanoY = fy;
        this.vx = this.vy = this.nanoVx = this.nanoVy = 0;
        this.nanoLock = byObject;
        this.distrust = 0;
        this.edgePending = !!initErr;
        this.lastRelock = { x: fx, y: fy, frame: this.frameNo };
        this.learn(f, found, 0.25);
        this.lastQuad = found.slice();
        return {
          quad: this.lastQuad,
          roi: this.lastQuad.slice(),
          conf: byObject ? Math.max(0.5, o?.conf ?? 0.5) : 0.5,
          state: 0,
          lost: false,
          points: initErr ? null : this.edge.initialPoints(),
        };
      }
    }

    if (this.nano?.isSearching) this.edgePending = true;
    // keep looking: never end the track just because the target is temporarily away
    return { ...e, state: 1, lost: false, conf: 0 };
  }
}
