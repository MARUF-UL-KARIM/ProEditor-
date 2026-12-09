// Semantic trackers: face, hands and body. MediaPipe landmark models (the same task files the reference app bundles)
// run on the main thread with the GPU delegate; this module turns their landmarks into the common tracking result —
// a quad that follows an entity, a single landmark, or a user-drawn area riding on the entity's rigid motion.
import type { FaceLandmarker, HandLandmarker, PoseLandmarker } from '@mediapipe/tasks-vision';
import type { TrackSelectionMode } from '../../types';
import { createMediaPipeTask } from '../mediapipe';
import { resolveModelUrl } from '../modelUrl';
import type { StepResult } from './client';
import { MotionKalman } from './kalman';
import { fitModel, OneEuro, quadCx, quadCy } from './math';
import { PixelMotion } from './phasecorr';
import { POINT_LANDMARK, type TrackerFrame } from './pointTracker';

export type SemanticKind = 'face' | 'hands' | 'body';

export interface LandmarkDef {
  id: string;
  label: string;
  /** landmark indices that are averaged */
  idx: number[];
}

export const LANDMARKS: Record<SemanticKind, LandmarkDef[]> = {
  face: [
    { id: 'nose', label: 'Nose tip', idx: [1] },
    { id: 'brow', label: 'Between the eyes', idx: [168] },
    { id: 'eyeL', label: 'Eye (screen left)', idx: [33, 133] },
    { id: 'eyeR', label: 'Eye (screen right)', idx: [362, 263] },
    { id: 'mouth', label: 'Mouth', idx: [13, 14] },
    { id: 'chin', label: 'Chin', idx: [152] },
    { id: 'forehead', label: 'Forehead', idx: [10] },
    { id: 'cheekL', label: 'Cheek (screen left)', idx: [234] },
    { id: 'cheekR', label: 'Cheek (screen right)', idx: [454] },
  ],
  hands: [
    { id: 'palm', label: 'Palm', idx: [0, 5, 9, 13, 17] },
    { id: 'wrist', label: 'Wrist', idx: [0] },
    { id: 'thumb', label: 'Thumb tip', idx: [4] },
    { id: 'index', label: 'Index fingertip', idx: [8] },
    { id: 'middle', label: 'Middle fingertip', idx: [12] },
    { id: 'ring', label: 'Ring fingertip', idx: [16] },
    { id: 'pinky', label: 'Little fingertip', idx: [20] },
  ],
  body: [
    { id: 'nose', label: 'Head', idx: [0] },
    { id: 'eyeL', label: 'Eye (left)', idx: [2] },
    { id: 'eyeR', label: 'Eye (right)', idx: [5] },
    { id: 'chest', label: 'Chest', idx: [11, 12] },
    { id: 'torso', label: 'Torso', idx: [11, 12, 23, 24] },
    { id: 'hips', label: 'Hips', idx: [23, 24] },
    { id: 'shoulderL', label: 'Shoulder (left)', idx: [11] },
    { id: 'shoulderR', label: 'Shoulder (right)', idx: [12] },
    { id: 'elbowL', label: 'Elbow (left)', idx: [13] },
    { id: 'elbowR', label: 'Elbow (right)', idx: [14] },
    { id: 'wristL', label: 'Wrist (left)', idx: [15] },
    { id: 'wristR', label: 'Wrist (right)', idx: [16] },
    { id: 'handL', label: 'Hand (left)', idx: [19] },
    { id: 'handR', label: 'Hand (right)', idx: [20] },
    { id: 'hipL', label: 'Hip (left)', idx: [23] },
    { id: 'hipR', label: 'Hip (right)', idx: [24] },
    { id: 'kneeL', label: 'Knee (left)', idx: [25] },
    { id: 'kneeR', label: 'Knee (right)', idx: [26] },
    { id: 'ankleL', label: 'Ankle (left)', idx: [27] },
    { id: 'ankleR', label: 'Ankle (right)', idx: [28] },
    { id: 'footL', label: 'Foot (left)', idx: [31] },
    { id: 'footR', label: 'Foot (right)', idx: [32] },
  ],
};

const MODELS: Record<SemanticKind, { local: string; remote: string }> = {
  face: { local: '/mediapipe/models/face_landmarker.task', remote: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task' },
  hands: { local: '/mediapipe/models/hand_landmarker.task', remote: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task' },
  body: { local: '/mediapipe/models/pose_landmarker_lite.task', remote: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task' },
};

type AnyLandmarker = FaceLandmarker | HandLandmarker | PoseLandmarker;
const loaded: Partial<Record<SemanticKind, AnyLandmarker>> = {};
const loadedRoi: Partial<Record<SemanticKind, AnyLandmarker>> = {};
const loading: Partial<Record<SemanticKind, Promise<void>>> = {};
const loadingRoi: Partial<Record<SemanticKind, Promise<void>>> = {};
let clock = 0;

const EMPTY_GRAY = new Float32Array(0);
let roiCropBuf: ImageData | null = null;
let roiCropSize = 0;

export const landmarkerReady = (kind: SemanticKind) => !!loaded[kind];

export function ensureLandmarker(kind: SemanticKind): Promise<void> {
  if (loaded[kind]) {
    if (!loadedRoi[kind] && !loadingRoi[kind]) void ensureRoiLandmarker(kind);
    return Promise.resolve();
  }
  if (!loading[kind]) {
    loading[kind] = (async () => {
      const mp = await import('@mediapipe/tasks-vision');
      const files = await mp.FilesetResolver.forVisionTasks('/mediapipe/wasm');
      const modelAssetPath = await resolveModelUrl(MODELS[kind].local, MODELS[kind].remote);
      loaded[kind] = await createMediaPipeTask((delegate): Promise<AnyLandmarker> => {
        const baseOptions = { modelAssetPath, delegate };
        if (kind === 'face') return mp.FaceLandmarker.createFromOptions(files, { baseOptions, runningMode: 'VIDEO', numFaces: 4, minFaceDetectionConfidence: 0.4, minFacePresenceConfidence: 0.4, minTrackingConfidence: 0.4 });
        if (kind === 'hands') return mp.HandLandmarker.createFromOptions(files, { baseOptions, runningMode: 'VIDEO', numHands: 4, minHandDetectionConfidence: 0.4, minHandPresenceConfidence: 0.4, minTrackingConfidence: 0.4 });
        return mp.PoseLandmarker.createFromOptions(files, { baseOptions, runningMode: 'VIDEO', numPoses: 3, minPoseDetectionConfidence: 0.4, minPosePresenceConfidence: 0.4, minTrackingConfidence: 0.4 });
      });
      // Warm single-target ROI landmarker in the background (reuses cached model bytes)
      void ensureRoiLandmarker(kind);
    })();
    loading[kind]!.catch(() => delete loading[kind]);
  }
  return loading[kind]!;
}

export function ensureRoiLandmarker(kind: SemanticKind): Promise<void> {
  if (loadedRoi[kind]) return Promise.resolve();
  if (!loadingRoi[kind]) {
    loadingRoi[kind] = (async () => {
      const mp = await import('@mediapipe/tasks-vision');
      const files = await mp.FilesetResolver.forVisionTasks('/mediapipe/wasm');
      const modelAssetPath = await resolveModelUrl(MODELS[kind].local, MODELS[kind].remote);
      loadedRoi[kind] = await createMediaPipeTask((delegate): Promise<AnyLandmarker> => {
        const baseOptions = { modelAssetPath, delegate };
        if (kind === 'face') return mp.FaceLandmarker.createFromOptions(files, { baseOptions, runningMode: 'VIDEO', numFaces: 1, minFaceDetectionConfidence: 0.32, minFacePresenceConfidence: 0.32, minTrackingConfidence: 0.32 });
        if (kind === 'hands') return mp.HandLandmarker.createFromOptions(files, { baseOptions, runningMode: 'VIDEO', numHands: 1, minHandDetectionConfidence: 0.32, minHandPresenceConfidence: 0.32, minTrackingConfidence: 0.32 });
        return mp.PoseLandmarker.createFromOptions(files, { baseOptions, runningMode: 'VIDEO', numPoses: 1, minPoseDetectionConfidence: 0.32, minPosePresenceConfidence: 0.32, minTrackingConfidence: 0.32 });
      });
    })().catch(() => {
      delete loadingRoi[kind];
    });
  }
  return loadingRoi[kind]!;
}

export interface SemanticEntity {
  /** landmarks, x,y pairs normalised to the frame */
  pts: Float32Array;
  vis: Float32Array | null;
  /** oriented box around the entity, normalised */
  quad: number[];
  cx: number;
  cy: number;
  /** orientation of the entity's own horizontal axis, radians (square pixels) */
  angle: number;
  /** √area of the box in frame heights */
  size: number;
  /** estimated 3D perspective yaw & pitch (degrees) */
  yaw: number;
  pitch: number;
}

export interface SemanticCrop {
  /** crop centre, normalised [0..1] */
  cx: number;
  cy: number;
  /** square span in normalised frame heights */
  spanH: number;
}

function axis(kind: SemanticKind, p: Float32Array, a: number): [number, number] {
  const X = (i: number) => p[i * 2] * a;
  const Y = (i: number) => p[i * 2 + 1];
  let ex = 1, ey = 0;
  if (kind === 'face') {
    ex = X(263) - X(33);
    ey = Y(263) - Y(33);
  } else {
    // "up" runs wrist → middle knuckle (hand) or hips → shoulders (body); the horizontal axis is perpendicular to it
    const ux = kind === 'hands' ? X(9) - X(0) : (X(11) + X(12)) / 2 - (X(23) + X(24)) / 2;
    const uy = kind === 'hands' ? Y(9) - Y(0) : (Y(11) + Y(12)) / 2 - (Y(23) + Y(24)) / 2;
    ex = -uy;
    ey = ux;
  }
  const n = Math.hypot(ex, ey);
  return n > 1e-6 ? [ex / n, ey / n] : [1, 0];
}

const clampDeg = (v: number, lim = 65) => (Number.isFinite(v) ? Math.max(-lim, Math.min(lim, v)) : 0);

function estimateSemanticTilt(
  kind: SemanticKind,
  pts: Float32Array,
  zPts: Float32Array | null,
  vis: Float32Array | null,
  a: number,
  ex: number,
  ey: number,
  fx: number,
  fy: number,
): [number, number] {
  if (!zPts) return [0, 0];
  const n = pts.length >> 1;
  const axisSlope = (i1: number, i2: number, ax: number, ay: number): number | null => {
    if (i1 >= n || i2 >= n) return null;
    if (vis && (vis[i1] < 0.3 || vis[i2] < 0.3)) return null;
    const dx = (pts[i2 * 2] - pts[i1 * 2]) * a;
    const dy = pts[i2 * 2 + 1] - pts[i1 * 2 + 1];
    const proj = dx * ax + dy * ay;
    const span = Math.hypot(dx, dy);
    if (Math.abs(proj) < 1e-4 || span < 1e-4) return null;
    const sign = proj >= 0 ? 1 : -1;
    const dz = (zPts[i2] - zPts[i1]) * sign;
    return (Math.atan2(dz, span) * 180) / Math.PI;
  };

  if (kind === 'face' && n >= 455) {
    const zYaw = axisSlope(234, 454, ex, ey) ?? 0;
    const uN = pts[2] * a * ex + pts[3] * ey;
    const uL = pts[234 * 2] * a * ex + pts[234 * 2 + 1] * ey;
    const uR = pts[454 * 2] * a * ex + pts[454 * 2 + 1] * ey;
    const du = uR - uL;
    const asym = du > 1e-4 ? (uN - uL - (uR - uN)) / du : 0;
    const aYaw = (Math.asin(Math.max(-0.92, Math.min(0.92, asym * 0.85))) * 180) / Math.PI;
    const yaw = clampDeg(0.65 * zYaw * 1.25 + 0.35 * aYaw);

    const zPitch = axisSlope(10, 152, fx, fy) ?? 0;
    const vB = pts[168 * 2] * a * fx + pts[168 * 2 + 1] * fy;
    const vC = pts[152 * 2] * a * fx + pts[152 * 2 + 1] * fy;
    const vN = pts[2] * a * fx + pts[3] * fy;
    const dv = vC - vB;
    const rPitch = dv > 1e-4 ? clampDeg(((vN - vB) / dv - 0.43) * 85) : 0;
    const pitch = clampDeg(0.7 * zPitch + 0.3 * rPitch);
    return [yaw, pitch];
  }

  if (kind === 'body' && n >= 25) {
    let yAcc = 0, yW = 0;
    const sYaw = axisSlope(12, 11, ex, ey);
    if (sYaw !== null) { yAcc += sYaw; yW += 1; }
    const hYaw = axisSlope(24, 23, ex, ey);
    if (hYaw !== null) { yAcc += hYaw * 0.55; yW += 0.55; }
    const eYaw = axisSlope(8, 7, ex, ey);
    if (eYaw !== null) { yAcc += eYaw * 0.5; yW += 0.5; }
    const yaw = yW > 0 ? clampDeg((yAcc / yW) * 0.85) : 0;

    let pitch = 0;
    const visOk = (i: number) => !vis || vis[i] >= 0.3;
    if (visOk(11) && visOk(12) && visOk(23) && visOk(24)) {
      const sx = ((pts[11 * 2] + pts[12 * 2]) * 0.5) * a, sy = (pts[11 * 2 + 1] + pts[12 * 2 + 1]) * 0.5, sz = (zPts[11] + zPts[12]) * 0.5;
      const hx = ((pts[23 * 2] + pts[24 * 2]) * 0.5) * a, hy = (pts[23 * 2 + 1] + pts[24 * 2 + 1]) * 0.5, hz = (zPts[23] + zPts[24]) * 0.5;
      const dx = hx - sx, dy = hy - sy, span = Math.hypot(dx, dy);
      if (span > 1e-4) {
        const sign = dx * fx + dy * fy >= 0 ? 1 : -1;
        pitch = clampDeg(((Math.atan2((hz - sz) * sign, span) * 180) / Math.PI) * 0.85);
      }
    }
    return [yaw, pitch];
  }

  if (kind === 'hands' && n >= 18) {
    let yAcc = 0, yW = 0;
    const kYaw = axisSlope(5, 17, ex, ey);
    if (kYaw !== null) { yAcc += kYaw; yW += 1; }
    const pYaw = axisSlope(1, 13, ex, ey);
    if (pYaw !== null) { yAcc += pYaw * 0.5; yW += 0.5; }
    const yaw = yW > 0 ? clampDeg(yAcc / yW) : 0;
    const pitch = clampDeg(axisSlope(9, 0, fx, fy) ?? 0);
    return [yaw, pitch];
  }

  return [0, 0];
}

function describe(kind: SemanticKind, pts: Float32Array, vis: Float32Array | null, a: number, zPts: Float32Array | null = null): SemanticEntity {
  const [ex, ey] = axis(kind, pts, a);
  const fx = -ey, fy = ex;
  let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
  const n = Math.min(pts.length >> 1, kind === 'face' ? 468 : 999);
  let used = 0;
  for (let pass = 0; pass < 2 && used < 4; pass++) {
    u0 = v0 = Infinity;
    u1 = v1 = -Infinity;
    used = 0;
    for (let i = 0; i < n; i++) {
      if (pass === 0 && vis && vis[i] < 0.35) continue;
      const x = pts[i * 2] * a, y = pts[i * 2 + 1];
      const u = x * ex + y * ey, v = x * fx + y * fy;
      if (u < u0) u0 = u;
      if (u > u1) u1 = u;
      if (v < v0) v0 = v;
      if (v > v1) v1 = v;
      used++;
    }
  }
  const pad = 0.06;
  const w = (u1 - u0) * (1 + pad * 2), h = (v1 - v0) * (1 + pad * 2);
  const cu = (u0 + u1) / 2, cv = (v0 + v1) / 2;
  const cx = cu * ex + cv * fx, cy = cu * ey + cv * fy;
  const quad: number[] = [];
  for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) quad.push((cx + (sx * w * ex) / 2 + (sy * h * fx) / 2) / a, cy + (sx * w * ey) / 2 + (sy * h * fy) / 2);
  const [yaw, pitch] = estimateSemanticTilt(kind, pts, zPts, vis, a, ex, ey, fx, fy);
  return { pts, vis, quad, cx: cx / a, cy, angle: Math.atan2(ey, ex), size: Math.sqrt(Math.max(1e-8, w * h)), yaw, pitch };
}

function runLandmarker(lm: AnyLandmarker, kind: SemanticKind, source: TexImageSource): { x: number; y: number; z?: number; visibility?: number }[][] {
  clock = Math.max(clock + 34, Math.floor(performance.now()));
  try {
    if (kind === 'face') return (lm as FaceLandmarker).detectForVideo(source as never, clock).faceLandmarks ?? [];
    if (kind === 'hands') return (lm as HandLandmarker).detectForVideo(source as never, clock).landmarks ?? [];
    return (lm as PoseLandmarker).detectForVideo(source as never, clock).landmarks ?? [];
  } catch (e) {
    console.warn('landmark detection failed', e);
    return [];
  }
}

/** Run the landmark model on a frame. Accepts HTMLVideoElement, HTMLCanvasElement, or ImageData directly. */
export function detectEntities(kind: SemanticKind, source: TexImageSource, aspect: number): SemanticEntity[] {
  const lm = loaded[kind];
  if (!lm) return [];
  const groups = runLandmarker(lm, kind, source);
  const out: SemanticEntity[] = [];
  for (const g of groups) {
    if (!g || g.length < 5) continue;
    const pts = new Float32Array(g.length * 2);
    const zPts = new Float32Array(g.length);
    const vis = kind === 'body' ? new Float32Array(g.length) : null;
    for (let i = 0; i < g.length; i++) {
      pts[i * 2] = g[i].x;
      pts[i * 2 + 1] = g[i].y;
      zPts[i] = (g[i].z ?? 0) * aspect;
      if (vis) vis[i] = g[i].visibility ?? 1;
    }
    out.push(describe(kind, pts, vis, aspect, zPts));
  }
  return out;
}

/**
 * Fast stabilized ROI landmark detection: crops a square `ImageData` centred on `crop` so MediaPipe runs on
 * 8× fewer pixels with a single-target landmarker while the target stays centred despite fast motion or shake.
 */
export function detectEntitiesROI(kind: SemanticKind, frame: ImageData, aspect: number, crop: SemanticCrop): SemanticEntity[] {
  const lm = loadedRoi[kind] ?? loaded[kind];
  if (!lm) return [];
  const w = frame.width;
  const h = frame.height;
  const outPx = kind === 'body' ? 288 : 256;
  const spanPx = Math.max(96, crop.spanH * h);

  // If the ROI already spans nearly the full frame and is small, pass frame ImageData directly
  if (spanPx >= Math.max(w, h) * 0.94 && Math.max(w, h) <= 360) {
    return detectEntities(kind, frame, aspect);
  }

  if (!roiCropBuf || roiCropSize !== outPx) {
    roiCropBuf = new ImageData(outPx, outPx);
    roiCropSize = outPx;
  }

  const x0 = crop.cx * w - spanPx * 0.5;
  const y0 = crop.cy * h - spanPx * 0.5;
  const step = spanPx / outPx;
  const src = frame.data;
  const dst = roiCropBuf.data;

  for (let j = 0; j < outPx; j++) {
    const sy = y0 + (j + 0.5) * step - 0.5;
    const dstRow = j * outPx;
    if (sy < 0 || sy >= h - 1) {
      const cy = Math.round(sy);
      if (cy < 0 || cy >= h) {
        for (let i = 0; i < outPx; i++) {
          const dp = (dstRow + i) << 2;
          dst[dp] = 16;
          dst[dp + 1] = 16;
          dst[dp + 2] = 16;
          dst[dp + 3] = 255;
        }
        continue;
      }
      const srcRow = cy * w;
      for (let i = 0; i < outPx; i++) {
        const cx = Math.round(x0 + (i + 0.5) * step - 0.5);
        const dp = (dstRow + i) << 2;
        if (cx < 0 || cx >= w) {
          dst[dp] = 16;
          dst[dp + 1] = 16;
          dst[dp + 2] = 16;
          dst[dp + 3] = 255;
        } else {
          const sp = (srcRow + cx) << 2;
          dst[dp] = src[sp];
          dst[dp + 1] = src[sp + 1];
          dst[dp + 2] = src[sp + 2];
          dst[dp + 3] = 255;
        }
      }
      continue;
    }
    const yi = sy | 0;
    const fy = sy - yi;
    const omfy = 1 - fy;
    const r0 = yi * w;
    const r1 = (yi + 1) * w;
    for (let i = 0; i < outPx; i++) {
      const sx = x0 + (i + 0.5) * step - 0.5;
      const dp = (dstRow + i) << 2;
      if (sx < 0 || sx >= w - 1) {
        const cx = Math.round(sx);
        if (cx < 0 || cx >= w) {
          dst[dp] = 16;
          dst[dp + 1] = 16;
          dst[dp + 2] = 16;
          dst[dp + 3] = 255;
        } else {
          const sp = (r0 + cx) << 2;
          dst[dp] = src[sp];
          dst[dp + 1] = src[sp + 1];
          dst[dp + 2] = src[sp + 2];
          dst[dp + 3] = 255;
        }
        continue;
      }
      const xi = sx | 0;
      const fx = sx - xi;
      const omfx = 1 - fx;
      const p00 = (r0 + xi) << 2;
      const p01 = p00 + 4;
      const p10 = (r1 + xi) << 2;
      const p11 = p10 + 4;
      const w00 = omfx * omfy;
      const w01 = fx * omfy;
      const w10 = omfx * fy;
      const w11 = fx * fy;
      dst[dp] = src[p00] * w00 + src[p01] * w01 + src[p10] * w10 + src[p11] * w11;
      dst[dp + 1] = src[p00 + 1] * w00 + src[p01 + 1] * w01 + src[p10 + 1] * w10 + src[p11 + 1] * w11;
      dst[dp + 2] = src[p00 + 2] * w00 + src[p01 + 2] * w01 + src[p10 + 2] * w10 + src[p11 + 2] * w11;
      dst[dp + 3] = 255;
    }
  }

  const groups = runLandmarker(lm, kind, roiCropBuf);
  const out: SemanticEntity[] = [];
  const scaleX = spanPx / w;
  const scaleY = spanPx / h;
  const offX = x0 / w;
  const offY = y0 / h;
  for (const g of groups) {
    if (!g || g.length < 5) continue;
    const pts = new Float32Array(g.length * 2);
    const zPts = new Float32Array(g.length);
    const vis = kind === 'body' ? new Float32Array(g.length) : null;
    for (let i = 0; i < g.length; i++) {
      pts[i * 2] = offX + g[i].x * scaleX;
      pts[i * 2 + 1] = offY + g[i].y * scaleY;
      zPts[i] = (g[i].z ?? 0) * scaleX * aspect;
      if (vis) vis[i] = g[i].visibility ?? 1;
    }
    out.push(describe(kind, pts, vis, aspect, zPts));
  }
  return out;
}

export function landmarkPoint(e: SemanticEntity, def: LandmarkDef): [number, number] {
  let x = 0, y = 0, n = 0;
  for (const i of def.idx) {
    if (i * 2 + 1 >= e.pts.length) continue;
    x += e.pts[i * 2];
    y += e.pts[i * 2 + 1];
    n++;
  }
  return n ? [x / n, y / n] : [e.cx, e.cy];
}

export function nearestEntity(list: SemanticEntity[], x: number, y: number, aspect: number, gate = Infinity): number {
  let best = -1, bd = gate;
  for (let i = 0; i < list.length; i++) {
    const d = Math.hypot((list[i].cx - x) * aspect, list[i].cy - y);
    if (d < bd) {
      bd = d;
      best = i;
    }
  }
  return best;
}

const RIGID: Record<SemanticKind, (n: number) => number[]> = {
  face: (n) => Array.from({ length: Math.floor(Math.min(n, 468) / 6) }, (_, i) => i * 6),
  hands: () => [0, 1, 5, 9, 13, 17],
  body: () => [11, 12, 23, 24],
};

function frameWrap(img: ImageData): TrackerFrame {
  return { w: img.width, h: img.height, gray: EMPTY_GRAY, pyr: [], rgba: img.data, mask: null };
}

export class SemanticTracker {
  private kind: SemanticKind;
  private mode: TrackSelectionMode;
  private def: LandmarkDef;
  private a: number;
  private ref: Float64Array | null = null;
  private refQuad: number[] = [];
  private rigid: Int32Array = new Int32Array(0);
  private last: StepResult | null = null;
  private lastEnt: SemanticEntity | null = null;
  private cx = 0;
  private cy = 0;
  private size = 0.2;
  private searching = 0;
  private fw = 1;
  private fh = 1;

  // Motion prediction, pixel-level camera shake / blur bridging, and jitter-free OneEuro smoothing
  private pixels = new PixelMotion();
  private kalman = new MotionKalman();
  private fQ = Array.from({ length: 8 }, () => new OneEuro(1.6, 0.65, 6.0));
  private fPtX = new OneEuro(1.6, 0.65, 6.0);
  private fPtY = new OneEuro(1.6, 0.65, 6.0);
  private fYaw = new OneEuro(1.4, 0.12, 4.0);
  private fPitch = new OneEuro(1.4, 0.12, 4.0);
  private lmFilters: { fx: OneEuro; fy: OneEuro; sx: number; sy: number }[];
  private smoothPtX = 0;
  private smoothPtY = 0;
  private smoothYaw = 0;
  private smoothPitch = 0;
  private initSize = 0.2;
  private initAngle = 0;
  private hasPixelSample = false;

  constructor(kind: SemanticKind, mode: TrackSelectionMode, landmark: string, aspect: number) {
    this.kind = kind;
    this.mode = mode;
    this.def = LANDMARKS[kind].find((l) => l.id === landmark) ?? LANDMARKS[kind][0];
    this.a = aspect;
    this.lmFilters = LANDMARKS[kind].map(() => ({ fx: new OneEuro(1.6, 0.65, 6.0), fy: new OneEuro(1.6, 0.65, 6.0), sx: 0, sy: 0 }));
  }

  private toPx(e: SemanticEntity): Float64Array {
    const out = new Float64Array(e.pts.length);
    for (let i = 0; i < e.pts.length; i += 2) {
      out[i] = e.pts[i] * this.a;
      out[i + 1] = e.pts[i + 1];
    }
    return out;
  }

  private pointQuadAt(x: number, y: number, size: number, angle: number): number[] {
    const half = Math.max(0.012, size * 0.11);
    const c = Math.cos(angle) * half, s = Math.sin(angle) * half;
    const out: number[] = [];
    for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) out.push(x + (sx * c - sy * s) / this.a, y + sx * s + sy * c);
    return out;
  }

  private result(e: SemanticEntity, quad: number[], entityQuad?: number[]): StepResult {
    const marks = LANDMARKS[this.kind];
    const points = new Float32Array(marks.length * 3);
    marks.forEach((_, i) => {
      const f = this.lmFilters[i];
      points.set([f.sx, f.sy, POINT_LANDMARK], i * 3);
    });
    this.cx = e.cx;
    this.cy = e.cy;
    this.size = e.size;
    this.lastEnt = e;
    const tilt: [number, number] = [this.smoothYaw, this.smoothPitch];
    const entQ = (entityQuad ?? (this.mode === 'entity' ? quad : e.quad)).slice();
    return { quad, roi: this.mode === 'area' ? quad : e.quad, conf: 1, state: 0, lost: false, points, tilt, entityQuad: entQ };
  }

  /** `near` chooses which detected entity to follow; `region` is the user-drawn area (area mode). */
  init(entities: SemanticEntity[], near: [number, number], region: number[], frame?: ImageData): { error: string | null; first: StepResult | null } {
    const i = nearestEntity(entities, near[0], near[1], this.a);
    if (i < 0) return { error: 'no-entity', first: null };
    const e = entities[i];
    this.ref = this.toPx(e);
    this.rigid = new Int32Array(RIGID[this.kind](e.pts.length >> 1).filter((k) => k * 2 + 1 < e.pts.length));
    this.refQuad = region.map((v, k) => (k % 2 ? v : v * this.a));
    this.searching = 0;
    const marks = LANDMARKS[this.kind];
    marks.forEach((m, k) => {
      const [lx, ly] = landmarkPoint(e, m);
      const lf = this.lmFilters[k];
      lf.sx = lx;
      lf.sy = ly;
      lf.fx.reset(lx);
      lf.fy.reset(ly);
    });
    const [ptX, ptY] = landmarkPoint(e, this.def);
    this.smoothPtX = ptX;
    this.smoothPtY = ptY;
    this.fPtX.reset(ptX);
    this.fPtY.reset(ptY);

    this.smoothYaw = e.yaw;
    this.smoothPitch = e.pitch;
    this.initSize = e.size;
    this.initAngle = e.angle;
    this.fYaw.reset(e.yaw);
    this.fPitch.reset(e.pitch);
    const quad = this.mode === 'entity' ? e.quad.slice() : this.mode === 'points' ? this.pointQuadAt(ptX, ptY, this.initSize, this.initAngle) : region.slice();
    for (let k = 0; k < 8; k++) this.fQ[k].reset(quad[k]);

    if (frame) {
      this.fw = frame.width;
      this.fh = frame.height;
      const bw = Math.max(18, e.size * this.fh * 0.72);
      const ax = (this.mode === 'points' ? ptX : e.cx) * this.fw;
      const ay = (this.mode === 'points' ? ptY : e.cy) * this.fh;
      this.kalman.reset(ax, ay);
      this.pixels.prime(frameWrap(frame), ax, ay, bw, bw);
    }

    this.last = this.result(e, quad, e.quad);
    return { error: null, first: this.last };
  }

  /**
   * Predict the square ROI around the tracked subject for the next frame using Kalman motion + Phase-Correlation
   * pixel displacement, so camera shake and fast motion never throw the subject out of MediaPipe's window.
   */
  predictCrop(frame: ImageData): SemanticCrop {
    this.fw = frame.width;
    this.fh = frame.height;
    const targetPx = Math.max(18, this.size * this.fh * 0.75);
    this.pixels.update(frameWrap(frame), targetPx);
    this.hasPixelSample = true;

    const kp = this.kalman.predict(targetPx);
    let predX = kp.x;
    let predY = kp.y;
    if (this.pixels.lOk) {
      const lx = (this.mode === 'points' ? this.smoothPtX : this.cx) * this.fw + this.pixels.ldx;
      const ly = (this.mode === 'points' ? this.smoothPtY : this.cy) * this.fh + this.pixels.ldy;
      if (Math.hypot(lx - predX, ly - predY) > Math.max(4, targetPx * 0.12)) {
        predX = lx;
        predY = ly;
      }
      this.kalman.observeVelocity(this.pixels.ldx, this.pixels.ldy, 0.5);
    } else if (this.pixels.gOk && this.pixels.shake) {
      predX += this.pixels.gdx;
      predY += this.pixels.gdy;
    }

    const baseMult = this.kind === 'body' ? 2.15 : this.kind === 'hands' ? 2.25 : 2.05;
    const expand = 1 + Math.min(1.4, this.searching * 0.22 + (kp.sigma / Math.max(20, this.size * this.fh)) * 0.5);
    // Keep crop centred on the entity centre (`cx, cy`) even when tracking a specific point offset from entity centre
    const entPredCx = (this.mode === 'points' ? predX / this.fw + (this.cx - this.smoothPtX) : predX / this.fw);
    const entPredCy = (this.mode === 'points' ? predY / this.fh + (this.cy - this.smoothPtY) : predY / this.fh);
    const spanH = Math.min(1.18, Math.max(0.24, this.size * baseMult * expand));
    return {
      cx: Math.max(0, Math.min(1, entPredCx)),
      cy: Math.max(0, Math.min(1, entPredCy)),
      spanH,
    };
  }

  get missCount(): number {
    return this.searching;
  }

  step(entities: SemanticEntity[], frame?: ImageData): StepResult {
    if (frame && !this.hasPixelSample) {
      this.fw = frame.width;
      this.fh = frame.height;
      this.pixels.update(frameWrap(frame), Math.max(18, this.size * this.fh * 0.75));
      this.kalman.predict(Math.max(18, this.size * this.fh * 0.75));
    }
    this.hasPixelSample = false;

    const gate = Math.max(0.14, this.size * (1.45 + Math.min(1.5, this.searching * 0.25)));
    // Match closest entity to Kalman/pixel predicted entity centre when available
    let searchCx = this.cx;
    let searchCy = this.cy;
    if (frame && (this.pixels.lOk || (this.pixels.gOk && this.pixels.shake))) {
      const dxPx = this.pixels.lOk ? this.pixels.ldx : this.pixels.gdx;
      const dyPx = this.pixels.lOk ? this.pixels.ldy : this.pixels.gdy;
      searchCx += dxPx / this.fw;
      searchCy += dyPx / this.fh;
    }
    let i = nearestEntity(entities, searchCx, searchCy, this.a, gate);
    if (i < 0 && (searchCx !== this.cx || searchCy !== this.cy)) {
      i = nearestEntity(entities, this.cx, this.cy, this.a, gate);
    }

    if (i < 0 || !this.ref || !this.last) {
      this.searching++;
      // Bridge transient motion-blurred / fast dropped frames using pixel motion so pin & lock stay on target
      if (this.last && frame && this.searching <= 16) {
        const dxPx = this.pixels.lOk ? this.pixels.ldx : this.pixels.gOk ? this.pixels.gdx : this.kalman.vx * 0.75;
        const dyPx = this.pixels.lOk ? this.pixels.ldy : this.pixels.gOk ? this.pixels.gdy : this.kalman.vy * 0.75;
        const dxN = dxPx / this.fw;
        const dyN = dyPx / this.fh;
        const q = this.last.quad.map((v, k) => v + (k % 2 ? dyN : dxN));
        const roi = this.last.roi.map((v, k) => v + (k % 2 ? dyN : dxN));
        let pts = this.last.points;
        if (pts) {
          pts = new Float32Array(pts);
          for (let k = 0; k < pts.length; k += 3) {
            pts[k] += dxN;
            pts[k + 1] += dyN;
          }
        }
        if (this.lastEnt) {
          this.lastEnt = {
            ...this.lastEnt,
            cx: this.lastEnt.cx + dxN,
            cy: this.lastEnt.cy + dyN,
            quad: this.lastEnt.quad.map((v, k) => v + (k % 2 ? dyN : dxN)),
          };
        }
        for (const lf of this.lmFilters) {
          lf.sx += dxN;
          lf.sy += dyN;
        }
        this.cx += dxN;
        this.cy += dyN;
        this.smoothPtX += dxN;
        this.smoothPtY += dyN;
        const bridged = this.searching <= 2 && (this.pixels.lOk || this.pixels.gOk);
        const hold: StepResult = {
          quad: q,
          roi,
          conf: bridged ? 0.55 : Math.max(0.1, 0.4 - this.searching * 0.03),
          state: bridged ? 0 : 1,
          lost: false,
          points: pts,
          tilt: [this.smoothYaw, this.smoothPitch],
          entityQuad: this.last.entityQuad ? this.last.entityQuad.map((v, k) => v + (k % 2 ? dyN : dxN)) : undefined,
        };
        this.last = hold;
        const ax = (this.mode === 'points' ? this.smoothPtX : this.cx) * this.fw;
        const ay = (this.mode === 'points' ? this.smoothPtY : this.cy) * this.fh;
        this.pixels.setLocal(ax, ay, Math.max(18, this.size * this.fh * 0.75), Math.max(18, this.size * this.fh * 0.75), Math.hypot(dxPx, dyPx));
        return hold;
      }

      const held = this.last ?? { quad: [0, 0, 1, 0, 1, 1, 0, 1], roi: [0, 0, 1, 0, 1, 1, 0, 1], conf: 0, state: 1 as const, lost: true, points: null };
      return { ...held, conf: 0, state: 1, lost: this.searching > 90, points: null };
    }

    const wasSearching = this.searching > 0;
    this.searching = 0;
    const e = entities[i];
    const [rawPtX, rawPtY] = landmarkPoint(e, this.def);
    let rawQuad: number[];
    if (this.mode === 'entity') {
      rawQuad = e.quad.slice();
    } else if (this.mode === 'points') {
      rawQuad = this.pointQuadAt(rawPtX, rawPtY, this.initSize, this.initAngle);
    } else {
      const S = fitModel('similarity', this.ref, this.toPx(e), this.rigid, this.rigid.length);
      if (S) {
        rawQuad = [];
        for (let k = 0; k < 4; k++) {
          const x = this.refQuad[k * 2], y = this.refQuad[k * 2 + 1];
          rawQuad.push((S[0] * x + S[1] * y + S[2]) / this.a, S[3] * x + S[4] * y + S[5]);
        }
      } else {
        const dx = e.cx - quadCx(this.last.quad), dy = e.cy - quadCy(this.last.quad);
        rawQuad = this.last.quad.map((v, k) => v + (k % 2 ? dy : dx));
      }
    }

    // Smooth OneEuro filtering (only snap on genuine scene-cut teleports so landmark dots never pop or stair-step)
    const fastJump = frame ? Math.hypot((e.cx - this.cx) * this.fw, (e.cy - this.cy) * this.fh) > Math.max(36, this.size * this.fh * 0.65) : false;
    const marks = LANDMARKS[this.kind];
    marks.forEach((m, k) => {
      const [rx, ry] = landmarkPoint(e, m);
      const lf = this.lmFilters[k];
      const dz = frame ? Math.hypot((rx - lf.sx) * this.fw, (ry - lf.sy) * this.fh) < 0.08 : false;
      if (wasSearching || fastJump) {
        lf.sx = rx;
        lf.sy = ry;
        lf.fx.reset(rx);
        lf.fy.reset(ry);
      } else if (!dz) {
        lf.sx = lf.fx.filter(rx);
        lf.sy = lf.fy.filter(ry);
      }
    });

    let quad: number[];
    let smoothedEntityQuad: number[] = e.quad.slice();
    if (this.mode === 'points') {
      const deadzone = frame ? Math.hypot((rawPtX - this.smoothPtX) * this.fw, (rawPtY - this.smoothPtY) * this.fh) < 0.08 : false;
      if (wasSearching || fastJump) {
        this.smoothPtX = rawPtX;
        this.smoothPtY = rawPtY;
        this.fPtX.reset(rawPtX);
        this.fPtY.reset(rawPtY);
        smoothedEntityQuad = e.quad.slice();
        for (let k = 0; k < 8; k++) this.fQ[k].reset(smoothedEntityQuad[k]);
      } else {
        if (!deadzone) {
          this.smoothPtX = this.fPtX.filter(rawPtX);
          this.smoothPtY = this.fPtY.filter(rawPtY);
        }
        smoothedEntityQuad = e.quad.map((v, k) => this.fQ[k].filter(v));
      }
      quad = this.pointQuadAt(this.smoothPtX, this.smoothPtY, this.initSize, this.initAngle);
    } else if (wasSearching || fastJump) {
      quad = rawQuad;
      for (let k = 0; k < 8; k++) this.fQ[k].reset(quad[k]);
      this.smoothPtX = rawPtX;
      this.smoothPtY = rawPtY;
      this.fPtX.reset(rawPtX);
      this.fPtY.reset(rawPtY);
      smoothedEntityQuad = e.quad.slice();
    } else {
      quad = rawQuad.map((v, k) => this.fQ[k].filter(v));
      this.smoothPtX = this.fPtX.filter(rawPtX);
      this.smoothPtY = this.fPtY.filter(rawPtY);
      smoothedEntityQuad = this.mode === 'entity' ? quad.slice() : e.quad.slice();
    }

    if (wasSearching || fastJump) {
      this.smoothYaw = e.yaw;
      this.smoothPitch = e.pitch;
      this.fYaw.reset(e.yaw);
      this.fPitch.reset(e.pitch);
    } else {
      this.smoothYaw = this.fYaw.filter(e.yaw);
      this.smoothPitch = this.fPitch.filter(e.pitch);
    }

    if (frame) {
      const ax = (this.mode === 'points' ? this.smoothPtX : e.cx) * this.fw;
      const ay = (this.mode === 'points' ? this.smoothPtY : e.cy) * this.fh;
      const bw = Math.max(18, e.size * this.fh * 0.75);
      if (wasSearching) this.kalman.reset(ax, ay);
      else this.kalman.update(ax, ay, 0.9, bw);
      this.pixels.setLocal(ax, ay, bw, bw, Math.hypot(this.kalman.vx, this.kalman.vy) + Math.hypot(this.pixels.ldx, this.pixels.ldy));
    }

    this.last = this.result(e, quad, smoothedEntityQuad);
    return this.last;
  }
}
