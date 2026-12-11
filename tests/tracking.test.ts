// Synthetic-footage harness for the trackers: runs them on generated frames (no browser, no video file) and reports
// accuracy, re-detection after the target leaves the picture / goes behind something, and the real cost per frame.
//   npm run test:tracking
import { readFileSync } from 'node:fs';
import { EdgeTracker } from '../src/lib/tracking/edgeTracker';
import { quadCx, quadCy, quadSize, rectQuad } from '../src/lib/tracking/math';
import { NanoTracker, type OrtLike, type OrtSession } from '../src/lib/tracking/nano';
import type { StepOut, TrackerFrame } from '../src/lib/tracking/pointTracker';
import { StrongEdgeTracker } from '../src/lib/tracking/strongTracker';

const W = 320;
const H = 240;

let seed = 12345;
const rnd = () => {
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return seed / 4294967296;
};

const bg = (() => {
  const b = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const p = (y * W + x) << 2;
      const n = rnd() * 26;
      b[p] = 34 + (x / W) * 30 + n;
      b[p + 1] = 44 + (y / H) * 26 + n;
      b[p + 2] = 58 + n;
      b[p + 3] = 255;
    }
  }
  // a few static background structures so the background has edges of its own
  for (let k = 0; k < 14; k++) {
    const x0 = Math.floor(rnd() * W);
    const y0 = Math.floor(rnd() * H);
    const w = 20 + Math.floor(rnd() * 60);
    const h = 6 + Math.floor(rnd() * 30);
    const v = 60 + Math.floor(rnd() * 60);
    for (let y = y0; y < Math.min(H, y0 + h); y++) {
      for (let x = x0; x < Math.min(W, x0 + w); x++) {
        const p = (y * W + x) << 2;
        b[p] = v;
        b[p + 1] = v + 8;
        b[p + 2] = v + 16;
      }
    }
  }
  return b;
})();

import { PointTracker } from '../src/lib/tracking/pointTracker';

interface Pose {
  x: number;
  y: number;
  /** motion-blur smear in px for this frame */
  bx?: number;
  by?: number;
  /** the target is behind something */
  hidden?: boolean;
  scale?: number;
  angle?: number;
  /** simulated camera offset in px */
  camX?: number;
  camY?: number;
}

function makeBg(imgW: number, imgH: number): Uint8ClampedArray {
  let s = 12345 + imgW;
  const r = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const b = new Uint8ClampedArray(imgW * imgH * 4);
  for (let y = 0; y < imgH; y++) {
    for (let x = 0; x < imgW; x++) {
      const p = (y * imgW + x) << 2;
      const n = r() * 26;
      b[p] = 34 + (x / imgW) * 30 + n;
      b[p + 1] = 44 + (y / imgH) * 26 + n;
      b[p + 2] = 58 + n;
      b[p + 3] = 255;
    }
  }
  for (let k = 0; k < 18; k++) {
    const x0 = Math.floor(r() * imgW);
    const y0 = Math.floor(r() * imgH);
    const w = 20 + Math.floor(r() * 60);
    const h = 6 + Math.floor(r() * 30);
    const v = 60 + Math.floor(r() * 60);
    for (let y = y0; y < Math.min(imgH, y0 + h); y++) {
      for (let x = x0; x < Math.min(imgW, x0 + w); x++) {
        const p = (y * imgW + x) << 2;
        b[p] = v;
        b[p + 1] = v + 8;
        b[p + 2] = v + 16;
      }
    }
  }
  return b;
}

/** Draw the target of given radius at arbitrary resolution with optional shake, blur, rotation, scale, or occlusion. */
function renderSize(pose: Pose, baseR: number, imgW: number, imgH: number, bgBuf: Uint8ClampedArray): Uint8ClampedArray {
  const out = new Uint8ClampedArray(imgW * imgH * 4);
  const cxBg = Math.round(pose.camX ?? 0);
  const cyBg = Math.round(pose.camY ?? 0);
  if (cxBg === 0 && cyBg === 0) {
    out.set(bgBuf);
  } else {
    for (let y = 0; y < imgH; y++) {
      let sy = (y - cyBg) % (imgH * 2 - 2);
      if (sy < 0) sy += imgH * 2 - 2;
      if (sy >= imgH) sy = imgH * 2 - 2 - sy;
      const dstRow = y * imgW;
      const srcRow = sy * imgW;
      for (let x = 0; x < imgW; x++) {
        let sx = (x - cxBg) % (imgW * 2 - 2);
        if (sx < 0) sx += imgW * 2 - 2;
        if (sx >= imgW) sx = imgW * 2 - 2 - sx;
        const dp = (dstRow + x) << 2;
        const sp = (srcRow + sx) << 2;
        out[dp] = bgBuf[sp];
        out[dp + 1] = bgBuf[sp + 1];
        out[dp + 2] = bgBuf[sp + 2];
        out[dp + 3] = 255;
      }
    }
  }

  const r = baseR * (pose.scale ?? 1);
  const rot = pose.angle ?? 0;
  const taps = Math.max(1, Math.min(12, Math.round(Math.hypot(pose.bx ?? 0, pose.by ?? 0))));
  for (let t = 0; t < taps; t++) {
    const u = taps === 1 ? 0 : t / (taps - 1) - 0.5;
    const cx = pose.x + (pose.bx ?? 0) * u;
    const cy = pose.y + (pose.by ?? 0) * u;
    const a = 1 / taps;
    for (let y = Math.max(0, Math.floor(cy - r)); y <= Math.min(imgH - 1, Math.ceil(cy + r)); y++) {
      for (let x = Math.max(0, Math.floor(cx - r)); x <= Math.min(imgW - 1, Math.ceil(cx + r)); x++) {
        const dx = x - cx;
        const dy = y - cy;
        const d = Math.hypot(dx, dy);
        if (d > r) continue;
        const ang = Math.atan2(dy, dx) - rot;
        const ring = d > r * 0.78;
        const core = d < r * 0.3;
        const stripe = (((Math.floor(((ang + Math.PI) / (2 * Math.PI)) * 8) % 2) + 2) % 2) === 0;
        let R = ring ? 240 : core ? 250 : stripe ? 255 : 60;
        let G = ring ? 236 : core ? 250 : stripe ? 106 : 40;
        let B = ring ? 220 : core ? 245 : stripe ? 61 : 30;
        if (d > r * 0.55 && d < r * 0.62) {
          R = 56;
          G = 232;
          B = 208;
        }
        const p = (y * imgW + x) << 2;
        out[p] += (R - out[p]) * a;
        out[p + 1] += (G - out[p + 1]) * a;
        out[p + 2] += (B - out[p + 2]) * a;
      }
    }
  }
  if (pose.hidden) {
    for (let y = 0; y < imgH; y++) {
      for (let x = 0; x < imgW; x++) {
        const p = (y * imgW + x) << 2;
        const n = ((x * 7 + y * 13) % 17) - 8;
        out[p] = 96 + n;
        out[p + 1] = 104 + n;
        out[p + 2] = 118 + n;
      }
    }
  }
  return out;
}

interface Result {
  tracked: number;
  total: number;
  meanErr: number;
  maxErr: number;
  /** mean consecutive error jitter (|e_i - e_{i-1}|) across contiguous locked frames */
  jitter: number;
  /** frames the tracker claimed a lock while being clearly wrong */
  wrong: number;
  /** frames between the target coming back and the tracker locking on again correctly (null = never) */
  reacquire: number | null;
  msPerFrame: number;
}

async function run(name: string, make: () => { init(f: TrackerFrame, q: number[]): string | null | Promise<string | null>; step(f: TrackerFrame): StepOut | Promise<StepOut>; initialPoints?(): Float32Array }, poses: Pose[], quad: number[], gapFrom: number, gapTo: number, radius = 22, imgW = W, imgH = H, bgBuf = bg): Promise<Result> {
  const tr = make();
  const frameAt = (p: Pose): TrackerFrame => ({ w: imgW, h: imgH, gray: new Float32Array(0), pyr: [], rgba: renderSize(p, radius, imgW, imgH, bgBuf), mask: null });
  const err = await tr.init(frameAt(poses[0]), quad);
  if (err) throw new Error(`${name}: init failed (${err})`);
  let tracked = 0;
  let sum = 0;
  let max = 0;
  let jitSum = 0;
  let jitCount = 0;
  let prevErr: number | null = null;
  let wrong = 0;
  let reacquire: number | null = null;
  const wrongThr = Math.max(4.5, radius * 0.54);
  const t0 = performance.now();
  for (let i = 1; i < poses.length; i++) {
    const out = await tr.step(frameAt(poses[i]));
    const inside = poses[i].x > 0 && poses[i].x < imgW && poses[i].y > 0 && poses[i].y < imgH && !poses[i].hidden;
    if (out.state === 0 && !out.lost) {
      tracked++;
      if (inside) {
        const e = Math.hypot(quadCx(out.quad) - poses[i].x, quadCy(out.quad) - poses[i].y);
        sum += e;
        if (e > max) max = e;
        if (e > wrongThr) wrong++;
        if (prevErr !== null) {
          jitSum += Math.abs(e - prevErr);
          jitCount++;
        }
        prevErr = e;
        if (i > gapTo && reacquire === null && e <= Math.max(4, radius * 0.36)) reacquire = i - gapTo;
      } else {
        prevErr = null;
      }
    } else {
      prevErr = null;
    }
  }
  const ms = (performance.now() - t0) / Math.max(1, poses.length - 1);
  const fps = 1000 / Math.max(0.1, ms);
  const res = {
    tracked,
    total: poses.length - 1,
    meanErr: tracked ? sum / tracked : NaN,
    maxErr: max,
    jitter: jitCount ? jitSum / jitCount : 0,
    wrong,
    reacquire,
    msPerFrame: ms,
  };
  console.log(
    `${name.padEnd(30)} locked ${String(res.tracked).padStart(3)}/${res.total}  mean ${res.meanErr.toFixed(2)}px  jit ${res.jitter.toFixed(2)}px  max ${res.maxErr.toFixed(1)}px  wrong ${String(res.wrong).padStart(3)}  re-detect ${res.reacquire === null ? 'never' : `${res.reacquire}f`}  ${ms.toFixed(1)}ms (${fps.toFixed(0)}fps)`,
  );
  return res;
}

const Q = (p: Pose) => rectQuad(p.x, p.y, 44 * (p.scale ?? 1), 44 * (p.scale ?? 1), 0);

// ── scenarios ──
const smooth: Pose[] = Array.from({ length: 90 }, (_, i) => ({ x: 120 + Math.sin(i / 9) * 60, y: 120 + Math.cos(i / 13) * 40 }));

const leaveAndReturn: Pose[] = Array.from({ length: 120 }, (_, i) => {
  if (i < 40) return { x: 140 + i * 4.2, y: 120 };
  if (i < 62) return { x: 140 + 39 * 4.2 + (i - 39) * 6, y: 120 }; // out of the picture
  if (i < 82) return { x: -40, y: 120 }; // away
  return { x: 150 + Math.sin((i - 82) / 6) * 40, y: 120 }; // back
});

const occluded: Pose[] = Array.from({ length: 110 }, (_, i) => ({
  x: 160 + Math.sin(i / 8) * 50,
  y: 120 + Math.cos(i / 11) * 30,
  hidden: i >= 45 && i < 62,
}));

/** the same fast motion, but tracking starts on a crisp frame and the blur only arrives afterwards */
const fastBlurredCrisp: Pose[] = Array.from({ length: 80 }, (_, i) => {
  if (i === 0) return { x: 160, y: 180 };
  const x = 160 + Math.sin(i / 3.2) * 110;
  const y = 120 + Math.cos(i / 4.1) * 60;
  const px = 160 + Math.sin((i - 1) / 3.2) * 110;
  const py = 120 + Math.cos((i - 1) / 4.1) * 60;
  return { x, y, bx: x - px, by: y - py };
});

const fastBlurred: Pose[] = Array.from({ length: 80 }, (_, i) => {
  const x = 160 + Math.sin(i / 3.2) * 110;
  const y = 120 + Math.cos(i / 4.1) * 60;
  const px = 160 + Math.sin((i - 1) / 3.2) * 110;
  const py = 120 + Math.cos((i - 1) / 4.1) * 60;
  return { x, y, bx: x - px, by: y - py };
});

/** Violent handheld camera shake with sudden +/-26px reversals + mild blur */
const shakyCam: Pose[] = Array.from({ length: 90 }, (_, i) => {
  const camX = i === 0 ? 0 : Math.sin(i * 1.9) * 26 + Math.cos(i * 0.7) * 12;
  const camY = i === 0 ? 0 : Math.cos(i * 2.15) * 18 + Math.sin(i * 0.9) * 8;
  const pCamX = i <= 1 ? 0 : Math.sin((i - 1) * 1.9) * 26 + Math.cos((i - 1) * 0.7) * 12;
  const pCamY = i <= 1 ? 0 : Math.cos((i - 1) * 2.15) * 18 + Math.sin((i - 1) * 0.9) * 8;
  const wx = 160 + Math.sin(i / 10) * 45;
  const wy = 120 + Math.cos(i / 12) * 25;
  const pwx = i === 0 ? wx : 160 + Math.sin((i - 1) / 10) * 45;
  const pwy = i === 0 ? wy : 120 + Math.cos((i - 1) / 12) * 25;
  const x = wx + camX;
  const y = wy + camY;
  const bx = i === 0 ? 0 : (wx + camX - (pwx + pCamX)) * 0.45;
  const by = i === 0 ? 0 : (wy + camY - (pwy + pCamY)) * 0.45;
  return { x, y, camX, camY, bx, by };
});

/** Simultaneous violent camera shake AND fast smeared target motion */
const shakyFast: Pose[] = Array.from({ length: 80 }, (_, i) => {
  const camX = i === 0 ? 0 : Math.sin(i * 2.05) * 22;
  const camY = i === 0 ? 0 : Math.cos(i * 2.3) * 16;
  const pCamX = i <= 1 ? 0 : Math.sin((i - 1) * 2.05) * 22;
  const pCamY = i <= 1 ? 0 : Math.cos((i - 1) * 2.3) * 16;
  const wx = 160 + Math.sin(i / 4.2) * 75;
  const wy = 120 + Math.cos(i / 5.0) * 42;
  const pwx = i === 0 ? wx : 160 + Math.sin((i - 1) / 4.2) * 75;
  const pwy = i === 0 ? wy : 120 + Math.cos((i - 1) / 5.0) * 42;
  const x = wx + camX;
  const y = wy + camY;
  return { x, y, camX, camY, bx: i === 0 ? 0 : (wx + camX - (pwx + pCamX)) * 0.7, by: i === 0 ? 0 : (wy + camY - (pwy + pCamY)) * 0.7 };
});

/** Rotating + scaling + fast translating target */
const rotateScale: Pose[] = Array.from({ length: 80 }, (_, i) => ({
  x: 160 + Math.sin(i / 6) * 70,
  y: 120 + Math.cos(i / 7.5) * 42,
  scale: 0.75 + 0.45 * (0.5 + 0.5 * Math.sin(i / 14)),
  angle: i * 0.08,
}));

async function loadOrt(): Promise<{ ort: OrtLike; backbone: OrtSession; head: OrtSession } | null> {
  try {
    const ort = await import('onnxruntime-node');
    const opts = { executionProviders: ['cpu'], graphOptimizationLevel: 'all' as const };
    const backbone = (await ort.InferenceSession.create(readFileSync('public/models/tracking/nanotrack_backbone_dyn.onnx'), opts)) as unknown as OrtSession;
    const head = (await ort.InferenceSession.create(readFileSync('public/models/tracking/nanotrack_head_sim.onnx'), opts)) as unknown as OrtSession;
    return { ort: ort as unknown as OrtLike, backbone, head };
  } catch (e) {
    console.warn('object tracker unavailable in this environment:', (e as Error).message);
    return null;
  }
}

const edgeOpts = { model: 'similarity' as const, followSize: true, sensitivity: 55, maxDots: 32, mask: 'none' as const };
const flowOpts = { kind: 'flow' as const, model: 'similarity' as const, shape: 'circle' as const, followSize: true, followRotation: true, cornerPin: false, advanced: true, mask: 'none' as const };
const featOpts = { kind: 'features' as const, model: 'similarity' as const, shape: 'circle' as const, followSize: true, followRotation: true, cornerPin: false, advanced: true, mask: 'none' as const };

async function main() {
  console.log(`\n== Normal Flow (advanced) ==`);
  await run('smooth', () => new PointTracker(flowOpts), smooth, Q(smooth[0]), 0, 0);
  await run('shaky handheld camera', () => new PointTracker(flowOpts), shakyCam, Q(shakyCam[0]), 0, 0);
  await run('shaky + fast blurred object', () => new PointTracker(flowOpts), shakyFast, Q(shakyFast[0]), 0, 0);
  await run('rotate + scale + translate', () => new PointTracker(flowOpts), rotateScale, Q(rotateScale[0]), 0, 0);

  console.log(`\n== Normal Features (constellation) ==`);
  await run('shaky handheld camera', () => new PointTracker(featOpts), shakyCam, Q(shakyCam[0]), 0, 0);
  await run('rotate + scale + translate', () => new PointTracker(featOpts), rotateScale, Q(rotateScale[0]), 0, 0);

  console.log(`\n== Edge Track, Strong tracker OFF ==`);
  await run('smooth', () => new EdgeTracker(edgeOpts), smooth, Q(smooth[0]), 0, 0);
  await run('fast + blur (crisp start)', () => new EdgeTracker(edgeOpts), fastBlurredCrisp, Q(fastBlurredCrisp[0]), 0, 0);
  await run('shaky handheld camera', () => new EdgeTracker(edgeOpts), shakyCam, Q(shakyCam[0]), 0, 0);
  await run('shaky + fast blurred object', () => new EdgeTracker(edgeOpts), shakyFast, Q(shakyFast[0]), 0, 0);
  await run('rotate + scale + translate', () => new EdgeTracker(edgeOpts), rotateScale, Q(rotateScale[0]), 0, 0);
  await run('leaves the picture and returns', () => new EdgeTracker(edgeOpts), leaveAndReturn, Q(leaveAndReturn[0]), 62, 82);
  await run('goes behind something', () => new EdgeTracker(edgeOpts), occluded, Q(occluded[0]), 45, 62);

  console.log(`\n== Edge Track, Strong tracker ON (colour + depth + edge dots) ==`);
  await run('smooth', () => new StrongEdgeTracker({ ...edgeOpts, nano: null }), smooth, Q(smooth[0]), 0, 0);
  await run('fast + blur (crisp start)', () => new StrongEdgeTracker({ ...edgeOpts, nano: null }), fastBlurredCrisp, Q(fastBlurredCrisp[0]), 0, 0);
  await run('shaky handheld camera', () => new StrongEdgeTracker({ ...edgeOpts, nano: null }), shakyCam, Q(shakyCam[0]), 0, 0);
  await run('shaky + fast blurred object', () => new StrongEdgeTracker({ ...edgeOpts, nano: null }), shakyFast, Q(shakyFast[0]), 0, 0);
  await run('leaves the picture and returns', () => new StrongEdgeTracker({ ...edgeOpts, nano: null }), leaveAndReturn, Q(leaveAndReturn[0]), 62, 82);
  await run('goes behind something', () => new StrongEdgeTracker({ ...edgeOpts, nano: null }), occluded, Q(occluded[0]), 45, 62);

  const ort = await loadOrt();
  if (ort) {
    const nano = () => new NanoTracker(ort.ort, ort.backbone, ort.head, { followSize: true, mask: 'none' });
    console.log(`\n== Object tracker (NanoTrack) ==`);
    await run('smooth', nano, smooth, Q(smooth[0]), 0, 0);
    await run('fast motion + motion blur', nano, fastBlurred, Q(fastBlurred[0]), 0, 0);
    await run('fast + blur (crisp start)', nano, fastBlurredCrisp, Q(fastBlurredCrisp[0]), 0, 0);
    await run('shaky handheld camera', nano, shakyCam, Q(shakyCam[0]), 0, 0);
    await run('shaky + fast blurred object', nano, shakyFast, Q(shakyFast[0]), 0, 0);
    await run('leaves the picture and returns', nano, leaveAndReturn, Q(leaveAndReturn[0]), 62, 82);

    console.log(`\n== Edge Track, Strong tracker ON (colour + depth + edge dots + object tracker) ==`);
    await run('smooth', () => new StrongEdgeTracker({ ...edgeOpts, nano: nano() }), smooth, Q(smooth[0]), 0, 0);
    await run('fast motion + motion blur', () => new StrongEdgeTracker({ ...edgeOpts, nano: nano() }), fastBlurred, Q(fastBlurred[0]), 0, 0);
    await run('fast + blur (crisp start)', () => new StrongEdgeTracker({ ...edgeOpts, nano: nano() }), fastBlurredCrisp, Q(fastBlurredCrisp[0]), 0, 0);
    await run('shaky handheld camera', () => new StrongEdgeTracker({ ...edgeOpts, nano: nano() }), shakyCam, Q(shakyCam[0]), 0, 0);
    await run('shaky + fast blurred object', () => new StrongEdgeTracker({ ...edgeOpts, nano: nano() }), shakyFast, Q(shakyFast[0]), 0, 0);
    await run('leaves the picture and returns', () => new StrongEdgeTracker({ ...edgeOpts, nano: nano() }), leaveAndReturn, Q(leaveAndReturn[0]), 62, 82);
    await run('goes behind something', () => new StrongEdgeTracker({ ...edgeOpts, nano: nano() }), occluded, Q(occluded[0]), 45, 62);

    // 960x540 tiny target glue & >20 FPS validation
    const HW = 960;
    const HH = 540;
    const bgHi = makeBg(HW, HH);
    const tinyStatic: Pose[] = Array.from({ length: 40 }, () => ({ x: 480, y: 270 }));
    const tinySmooth: Pose[] = Array.from({ length: 60 }, (_, i) => ({ x: 480 + Math.sin(i / 8) * 140, y: 270 + Math.cos(i / 10) * 90 }));
    const tinyShaky: Pose[] = Array.from({ length: 60 }, (_, i) => {
      const camX = i === 0 ? 0 : Math.sin(i * 1.9) * 34 + Math.cos(i * 0.7) * 16;
      const camY = i === 0 ? 0 : Math.cos(i * 2.1) * 24 + Math.sin(i * 0.9) * 12;
      const wx = 480 + Math.sin(i / 9) * 80;
      const wy = 270 + Math.cos(i / 11) * 50;
      return { x: wx + camX, y: wy + camY, camX, camY };
    });
    const Q12 = (p: Pose) => rectQuad(p.x, p.y, 12, 12, 0);
    const Q16 = (p: Pose) => rectQuad(p.x, p.y, 16, 16, 0);

    console.log(`\n== 960x540 Tiny Target (12px & 16px) NanoTracker ==`);
    const rStatic12 = await run('540p 12px static hold', nano, tinyStatic, Q12(tinyStatic[0]), 0, 0, 6, HW, HH, bgHi);
    const rSmooth12 = await run('540p 12px smooth', nano, tinySmooth, Q12(tinySmooth[0]), 0, 0, 6, HW, HH, bgHi);
    const rShaky12 = await run('540p 12px shaky', nano, tinyShaky, Q12(tinyShaky[0]), 0, 0, 6, HW, HH, bgHi);
    const rShaky16 = await run('540p 16px shaky', nano, tinyShaky, Q16(tinyShaky[0]), 0, 0, 8, HW, HH, bgHi);

    if (rStatic12.meanErr > 0.05 || rStatic12.jitter > 0.05) throw new Error(`Static lock regression: mean=${rStatic12.meanErr}, jit=${rStatic12.jitter}`);
    if (rSmooth12.meanErr > 1.5 || rSmooth12.wrong > 0 || rSmooth12.msPerFrame >= 50) throw new Error(`Smooth 12px failed speed/accuracy SLA: ${JSON.stringify(rSmooth12)}`);
    if (rShaky12.meanErr > 2.0 || rShaky12.jitter > 1.5 || rShaky12.wrong > 0 || rShaky12.msPerFrame >= 50) throw new Error(`Shaky 12px failed glue/speed SLA: ${JSON.stringify(rShaky12)}`);
    if (rShaky16.meanErr > 2.0 || rShaky16.jitter > 1.5 || rShaky16.wrong > 0 || rShaky16.msPerFrame >= 50) throw new Error(`Shaky 16px failed glue/speed SLA: ${JSON.stringify(rShaky16)}`);

    // Planar YUV luma fast-path (simulates worker WebCodecs zero-copy gray + lazy ensureRgba, pre-decoded outside timer)
    const toLuma = (rgba: Uint8ClampedArray, w: number, h: number) => {
      const g = new Float32Array(w * h);
      for (let i = 0; i < g.length; i++) {
        const p = i << 2;
        g[i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) * 0.00390625;
      }
      return g;
    };
    const accelFast: Pose[] = Array.from({ length: 90 }, (_, i) => ({
      x: 120 + i * 2.2 + 0.08 * i * i,
      y: 270 + Math.sin(i / 7) * 55,
    }));
    const accelTiny: Pose[] = Array.from({ length: 90 }, (_, i) => ({
      x: 160 + i * 1.6 + 0.05 * i * i,
      y: 260 + Math.cos(i / 8) * 38,
    }));
    const runPlanar = async (
      label: string,
      make: () => {
        init(f: TrackerFrame, q: number[]): string | null | Promise<string | null>;
        step(f: TrackerFrame): StepOut | Promise<StepOut>;
      },
      poses: Pose[],
      quad: number[],
      rad: number,
    ) => {
      const pre = poses.map((p) => {
        const rgba = renderSize(p, rad, HW, HH, bgHi);
        const gray = toLuma(rgba, HW, HH);
        return { gray, rgba };
      });
      const frameFor = (idx: number): TrackerFrame => ({
        w: HW,
        h: HH,
        gray: pre[idx].gray,
        pyr: [],
        rgba: null,
        ensureRgba: () => pre[idx].rgba,
        mask: null,
      });
      const tr = make();
      const err = await tr.init({ ...frameFor(0), rgba: pre[0].rgba }, quad);
      if (err) throw new Error(`${label}: init failed (${err})`);
      let sum = 0;
      let locked = 0;
      let wrong = 0;
      const t0 = performance.now();
      for (let i = 1; i < poses.length; i++) {
        const out = await tr.step(frameFor(i));
        if (out.state === 0 && !out.lost) {
          locked++;
          const e = Math.hypot(quadCx(out.quad) - poses[i].x, quadCy(out.quad) - poses[i].y);
          sum += e;
          if (e > Math.max(4.5, rad * 0.54)) wrong++;
        }
      }
      const ms = (performance.now() - t0) / (poses.length - 1);
      const meanErr = locked ? sum / locked : NaN;
      console.log(`${label.padEnd(34)} locked ${String(locked).padStart(3)}/${poses.length - 1}  mean ${meanErr.toFixed(2)}px  wrong ${wrong}  ${ms.toFixed(2)}ms (${(1000 / Math.max(0.05, ms)).toFixed(0)}fps)`);
      return { locked, total: poses.length - 1, meanErr, wrong, msPerFrame: ms };
    };

    console.log(`\n== 960x540 Planar-Gray Fast Path & Small Accelerating Targets ==`);
    const pPt = await runPlanar('PointTracker 540p 12px accel', () => new PointTracker(flowOpts), accelTiny, Q12(accelTiny[0]), 6);
    const pEdge = await runPlanar('EdgeTracker 540p 16px accel', () => new EdgeTracker(edgeOpts), accelFast, Q16(accelFast[0]), 8);
    const pNano = await runPlanar('NanoTracker 540p 12px accel', nano, accelTiny, Q12(accelTiny[0]), 6);
    const pStrong = await runPlanar('StrongTracker 540p 16px accel', () => new StrongEdgeTracker({ ...edgeOpts, nano: nano() }), accelFast, Q16(accelFast[0]), 8);
    if (pPt.meanErr > 1.2 || pPt.wrong > 0 || pPt.msPerFrame > 5) throw new Error(`PointTracker planar SLA failed: ${JSON.stringify(pPt)}`);
    if (pEdge.meanErr > 1.5 || pEdge.wrong > 0 || pEdge.msPerFrame > 5) throw new Error(`EdgeTracker planar SLA failed: ${JSON.stringify(pEdge)}`);
    if (pNano.meanErr > 1.5 || pNano.wrong > 0 || pNano.msPerFrame > 8) throw new Error(`NanoTracker planar SLA failed: ${JSON.stringify(pNano)}`);
    if (pStrong.meanErr > 1.5 || pStrong.wrong > 0 || pStrong.msPerFrame > 8) throw new Error(`StrongTracker planar SLA failed: ${JSON.stringify(pStrong)}`);
  }
  console.log('');
  void quadSize;
}

void main();
