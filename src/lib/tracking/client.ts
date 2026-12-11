// Main-thread handle on the tracking worker.
import type { TrackSettings } from '../../types';

export interface StepResult {
  /** recorded motion quad, normalised source coordinates */
  quad: number[];
  /** selector region as it follows the target */
  roi: number[];
  conf: number;
  state: 0 | 1;
  lost: boolean;
  /** x, y, status triples, normalised */
  points: Float32Array | null;
  /** optional 3D perspective tilt [yawDeg, pitchDeg] */
  tilt?: [number, number];
  /** optional whole-entity quad saved alongside point-only mode so Default + Perspective needs no re-tracking */
  entityQuad?: number[];
}

export interface MaskPayload {
  data: Uint8Array;
  w: number;
  h: number;
}

export interface WorkerAlignSpec {
  refData: ArrayBuffer;
  refW: number;
  refH: number;
  aroundSec: number;
  anchorSec: number;
  roi?: [number, number, number, number];
}

export interface WorkerClipProgress {
  init?: boolean;
  t0?: number;
  t?: number[];
  q?: number[];
  c?: number[];
  s?: (0 | 1)[];
  p?: number[];
  roi?: number[];
  points?: Float32Array | null;
  state?: 0 | 1;
  fps?: number;
  progress?: number;
  previewRgba?: ArrayBuffer;
}

export interface WorkerClipResult {
  edgeInitFailed?: boolean;
  t: number[];
  q: number[];
  c: number[];
  s: (0 | 1)[];
  p: number[];
  roi: number[];
  points: Float32Array | null;
  state: 0 | 1;
  frameDuration: number;
  lost: boolean;
  canceled: boolean;
}

export interface WorkerClipParams {
  file: Blob;
  w: number;
  h: number;
  srcStart: number;
  limit: number;
  settings: TrackSettings;
  quad: number[];
  align?: WorkerAlignSpec;
}

export const MODEL_BASE = '/models/tracking/';

let worker: Worker | null = null;
let seq = 0;
const pending = new Map<
  number,
  {
    resolve: (v: Record<string, unknown>) => void;
    reject: (e: Error) => void;
    onProgress?: (msg: WorkerClipProgress) => void;
  }
>();

function getWorker(): Worker {
  if (!worker) {
    worker = new Worker(new URL('../../workers/tracking.worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (e: MessageEvent) => {
      const p = pending.get(e.data.id);
      if (!p) return;
      if (e.data.type === 'clipProgress') {
        p.onProgress?.(e.data as WorkerClipProgress);
        return;
      }
      pending.delete(e.data.id);
      p.resolve(e.data);
    };
    worker.onerror = (e) => {
      for (const p of pending.values()) p.reject(new Error(e.message || 'The tracking worker stopped unexpectedly'));
      pending.clear();
      worker = null;
    };
  }
  return worker;
}

function call(
  msg: Record<string, unknown>,
  transfer: Transferable[] = [],
  onProgress?: (msg: WorkerClipProgress) => void,
): Promise<Record<string, unknown>> {
  return new Promise((resolve, reject) => {
    const id = ++seq;
    pending.set(id, { resolve, reject, onProgress });
    getWorker().postMessage({ id, ...msg }, transfer);
  });
}

const base = () => location.origin + MODEL_BASE;

/** Pre-load the object-tracking network so the first frame is not held up by it. */
export async function warmObjectTracker(): Promise<void> {
  const r = await call({ type: 'warm', modelBase: base() });
  if (!r.ok) throw new Error(String(r.error));
}

export interface InitResult {
  error: string | null;
  points?: Float32Array | null;
}

function extractBuffer(frame: ImageData): ArrayBuffer {
  const b = frame.data.buffer as ArrayBuffer;
  return frame.data.byteOffset === 0 && frame.data.byteLength === b.byteLength
    ? b
    : b.slice(frame.data.byteOffset, frame.data.byteOffset + frame.data.byteLength);
}

/** Returns `{ error: null, points }` on success, or `{ error: 'low-detail' | ... }` on failure. */
export async function initTracker(settings: TrackSettings, quad: number[], frame: ImageData, mask?: MaskPayload | null): Promise<InitResult> {
  const data = extractBuffer(frame);
  const r = await call({ type: 'init', settings, quad, frame: { data, w: frame.width, h: frame.height }, mask: mask ?? null, modelBase: base() }, [data]);
  return r.ok ? { error: null, points: (r.points as Float32Array | null | undefined) ?? null } : { error: String(r.error) };
}

export async function stepTracker(frame: ImageData, mask?: MaskPayload | null): Promise<StepResult> {
  const data = extractBuffer(frame);
  const msg: Record<string, unknown> = { type: 'step', frame: { data, w: frame.width, h: frame.height } };
  if (mask !== undefined) msg.mask = mask;
  const r = await call(msg, [data]);
  if (!r.ok) throw new Error(String(r.error));
  return r.result as StepResult;
}

/** Run the full non-semantic clip decode + tracking pipeline natively inside the worker with zero per-frame IPC. */
export async function runClipInWorker(
  params: WorkerClipParams,
  onProgress?: (msg: WorkerClipProgress) => void,
): Promise<WorkerClipResult> {
  const transfer: Transferable[] = [];
  if (params.align?.refData) transfer.push(params.align.refData);
  const r = await call(
    {
      type: 'runClip',
      file: params.file,
      w: params.w,
      h: params.h,
      srcStart: params.srcStart,
      limit: params.limit,
      settings: params.settings,
      quad: params.quad,
      align: params.align,
      modelBase: base(),
    },
    transfer,
    onProgress,
  );
  if (!r.ok) {
    const err = new Error(String(r.error || 'Worker clip tracking failed')) as Error & { code?: string };
    if (r.code) err.code = String(r.code);
    throw err;
  }
  return r.result as WorkerClipResult;
}

export function cancelWorkerClip() {
  if (worker) worker.postMessage({ id: 0, type: 'cancel' });
}

export function disposeTracker() {
  if (worker) void call({ type: 'dispose' }).catch(() => undefined);
}
