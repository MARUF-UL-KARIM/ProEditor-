// Constant-acceleration Kalman filter for the tracked centre.
//
// It replaces the hand-tuned "velocity + acceleration" lead with a proper estimate: every frame it predicts where
// the target should be *and* how uncertain that is. The uncertainty is what the tracker uses to decide how wide to
// open its search window and when it must pay for the wide (383) neural pass, so a steady target costs one cheap
// pass and a shaking one gets the room it needs. Measurement noise follows the confidence of the lock, and the
// process noise opens up on its own when the picture is shaken — a hand-held jump is not smoothed away.

/** One axis: position, velocity, acceleration with a 3×3 covariance. */
class Axis {
  p = 0;
  v = 0;
  a = 0;
  // covariance (symmetric): [pp pv pa / vv va / aa]
  pp = 1;
  pv = 0;
  pa = 0;
  vv = 1;
  va = 0;
  aa = 1;
  /** extra process noise, raised by surprises and relaxed again */
  boost = 1;

  reset(p: number) {
    this.p = p;
    this.v = 0;
    this.a = 0;
    this.pp = 4;
    this.pv = this.pa = this.vv = this.va = 0;
    this.aa = 1;
    this.boost = 1;
  }

  /** Advance one frame. `q` is the base process noise in px². */
  predict(q: number) {
    const k = this.boost;
    const qp = q * 0.15 * k;
    const qv = q * k;
    const qa = q * k;
    // x' = F x with F = [[1,1,½],[0,1,1],[0,0,0.85]] — the acceleration is damped so a one-off jerk decays
    const p = this.p + this.v + 0.5 * this.a;
    const v = this.v + this.a;
    const a = this.a * 0.85;
    // P' = F P Fᵀ + Q
    const pp = this.pp + 2 * this.pv + this.pa + this.vv + this.va + 0.25 * this.aa + qp;
    const pv = this.pv + this.pa + this.vv + 1.5 * this.va + 0.5 * this.aa;
    const pa = (this.pa + this.va + 0.5 * this.aa) * 0.85;
    const vv = this.vv + 2 * this.va + this.aa + qv;
    const va = (this.va + this.aa) * 0.85;
    const aa = this.aa * 0.7225 + qa;
    this.p = p;
    this.v = v;
    this.a = a;
    this.pp = pp;
    this.pv = pv;
    this.pa = pa;
    this.vv = vv;
    this.va = va;
    this.aa = aa;
  }

  /** Fold in a measurement with noise `r` (px²). Returns the innovation (measurement − prediction). */
  update(z: number, r: number): number {
    const y = z - this.p;
    const s = this.pp + r;
    const k0 = this.pp / s;
    const k1 = this.pv / s;
    const k2 = this.pa / s;
    this.p += k0 * y;
    this.v += k1 * y;
    this.a += k2 * y;
    const pp = this.pp - k0 * this.pp;
    const pv = this.pv - k0 * this.pv;
    const pa = this.pa - k0 * this.pa;
    const vv = this.vv - k1 * this.pv;
    const va = this.va - k1 * this.pa;
    const aa = this.aa - k2 * this.pa;
    this.pp = pp;
    this.pv = pv;
    this.pa = pa;
    this.vv = vv;
    this.va = va;
    this.aa = aa;
    // a surprise means the model was too stiff for what the target just did: open the process noise up, then let
    // it relax back so the filter does not stay twitchy
    const nis = (y * y) / s;
    if (nis > 6) this.boost = Math.min(12, this.boost * (1 + Math.min(2.2, (nis - 6) * 0.2)));
    else this.boost = Math.max(1, this.boost * 0.65);
    return y;
  }

  get sigma(): number {
    return Math.sqrt(Math.max(0, this.pp));
  }
}

export class MotionKalman {
  private x = new Axis();
  private y = new Axis();
  private started = false;
  /** px² of process noise per frame for a target of size 1; scaled by the target size */
  qBase = 0.2;

  reset(px: number, py: number) {
    this.x.reset(px);
    this.y.reset(py);
    this.started = true;
  }

  /** Where the target should be on the next frame, and how sure the filter is about it (1σ, px). */
  predict(size: number): { x: number; y: number; vx: number; vy: number; sigma: number } {
    if (!this.started) return { x: 0, y: 0, vx: 0, vy: 0, sigma: 0 };
    // one frame of "the target may have changed its motion by ~6% of its own size"
    const q = this.qBase * Math.max(4, size * size) * 0.0036;
    this.x.predict(q);
    this.y.predict(q);
    return { x: this.x.p, y: this.y.p, vx: this.x.v, vy: this.y.v, sigma: Math.hypot(this.x.sigma, this.y.sigma) };
  }

  /** Fold in a measured centre. `conf` 0–1 is how much the measurement can be trusted. */
  update(px: number, py: number, conf: number, size: number) {
    if (!this.started) this.reset(px, py);
    const base = Math.max(1.5, size * 0.05);
    const r = base * base / Math.max(0.15, Math.min(1, conf));
    this.x.update(px, r);
    this.y.update(py, r);
  }

  /** Nudge the velocity without touching the position (used when a pixel-motion sensor measured the motion). */
  observeVelocity(vx: number, vy: number, weight: number) {
    this.x.v += (vx - this.x.v) * weight;
    this.y.v += (vy - this.y.v) * weight;
  }

  get vx() {
    return this.x.v;
  }
  get vy() {
    return this.y.v;
  }
  get sigma() {
    return Math.hypot(this.x.sigma, this.y.sigma);
  }
  /** how surprised the filter is: >1 means the target is moving in a way the model did not expect */
  get boost() {
    return Math.max(this.x.boost, this.y.boost);
  }
}
