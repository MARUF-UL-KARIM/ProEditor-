// Guards that keep tracking quality from degrading: a ledger of places where a lock was tried and failed (so the
// same wrong target is never picked again and again), the frame pacing that keeps the app's load near the target
// tracking speed, and the meter that reports the speed that was actually measured.

/** Target tracking speed, frames per second. The HUD always shows the measured value, never this number. */
export const TARGET_TRACK_FPS = 10;

interface Entry {
  x: number;
  y: number;
  r: number;
  until: number;
  hits: number;
}

/** Remembers spots where the tracker locked on and lost the target again, and makes later candidates pay for it. */
export class MistakeLedger {
  private items: Entry[] = [];

  note(x: number, y: number, r: number, frame: number, ttl = 120) {
    for (const it of this.items) {
      if (Math.hypot(it.x - x, it.y - y) <= Math.max(it.r, r)) {
        it.x = x;
        it.y = y;
        it.r = Math.max(it.r, r);
        it.until = Math.max(it.until, frame + ttl);
        it.hits++;
        return;
      }
    }
    this.items.push({ x, y, r, until: frame + ttl, hits: 1 });
    if (this.items.length > 12) this.items.shift();
  }

  /** 0 = nothing known about this spot; 1 = it has already failed repeatedly. */
  penalty(x: number, y: number, frame: number): number {
    let p = 0;
    for (const it of this.items) {
      if (frame > it.until) continue;
      const d = Math.hypot(it.x - x, it.y - y);
      if (d > it.r) continue;
      const strength = Math.min(1, 0.5 + 0.25 * (it.hits - 1));
      p = Math.max(p, strength * (1 - 0.5 * (d / Math.max(1e-6, it.r))));
    }
    return p;
  }

  get size() {
    return this.items.length;
  }
}

/** Frames per second measured from the timestamps of steps that actually finished. */
export class FpsMeter {
  private stamps: number[] = [];

  constructor(private readonly window = 12) {}

  mark(now = performance.now()) {
    this.stamps.push(now);
    if (this.stamps.length > this.window) this.stamps.shift();
  }

  /** measured frames per second over the last few completed steps (0 until two steps have finished) */
  get fps(): number {
    const s = this.stamps;
    if (s.length < 2) return 0;
    const span = s[s.length - 1] - s[0];
    return span > 0 ? ((s.length - 1) * 1000) / span : 0;
  }

  get samples() {
    return this.stamps.length;
  }
}

/**
 * Keeps the analysis loop near the target speed: when a frame finished early the loop waits, when it ran long
 * nothing is added. It never speeds anything up and never changes what is measured.
 */
export class Pacer {
  private next = 0;

  constructor(private readonly targetFps = TARGET_TRACK_FPS) {}

  async wait(): Promise<void> {
    const gap = 1000 / Math.max(1, this.targetFps);
    const now = performance.now();
    if (this.next < now - gap * 4) this.next = now; // first frame, or the loop was paused
    const until = Math.max(now, this.next + gap);
    this.next = until;
    const delay = until - now;
    if (delay > 1) await new Promise<void>((r) => setTimeout(r, delay));
  }
}

/**
 * Commit-time quality guard. A lock that is lost again within a few frames at the same place is the same mistake
 * repeating; those samples are demoted to "searching" so a repeated failure never reaches the committed motion.
 * Returns how many samples were demoted.
 */
export function demoteRepeatedLocks(live: { t: number[]; q: number[]; c: number[]; s: number[] }, maxRun = 6): number {
  const n = live.t.length;
  if (n < 4) return 0;
  interface Run {
    a: number;
    b: number;
    x: number;
    y: number;
    size: number;
  }
  const runs: Run[] = [];
  let i = 0;
  while (i < n) {
    if (live.s[i] !== 0) {
      i++;
      continue;
    }
    const a = i;
    while (i < n && live.s[i] === 0) i++;
    const b = i - 1;
    // only short locks with a failure on both sides are suspicious
    if (b - a + 1 > maxRun || a === 0 || b === n - 1) continue;
    const o = a * 8;
    const x = (live.q[o] + live.q[o + 2] + live.q[o + 4] + live.q[o + 6]) / 4;
    const y = (live.q[o + 1] + live.q[o + 3] + live.q[o + 5] + live.q[o + 7]) / 4;
    const size = Math.hypot(live.q[o + 2] - live.q[o], live.q[o + 3] - live.q[o + 1]) || 1;
    runs.push({ a, b, x, y, size });
  }
  if (runs.length < 2) return 0;
  const used = new Uint8Array(runs.length);
  let demoted = 0;
  for (let k = 0; k < runs.length; k++) {
    if (used[k]) continue;
    const group = [k];
    used[k] = 1;
    for (let j = k + 1; j < runs.length; j++) {
      if (used[j]) continue;
      const rk = runs[k];
      const rj = runs[j];
      if (Math.hypot(rk.x - rj.x, rk.y - rj.y) <= Math.max(rk.size, rj.size) * 0.6) {
        group.push(j);
        used[j] = 1;
      }
    }
    if (group.length < 2) continue;
    for (const g of group) {
      for (let m = runs[g].a; m <= runs[g].b; m++) {
        live.s[m] = 1;
        live.c[m] = 0;
        demoted++;
      }
    }
  }
  return demoted;
}
