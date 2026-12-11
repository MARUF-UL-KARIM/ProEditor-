// Sequential, frame-accurate access to a clip's source frames for analysis.
// Prefers direct WebCodecs (EncodedPacketSink + VideoDecoder + CPU YUV/RGBA resampling, bypassing GPU canvas stalls)
// and falls back to VideoSampleSink or stepping a <video> element.
import { ALL_FORMATS, BlobSource, EncodedPacketSink, Input, VideoSampleSink } from 'mediabunny';
import type { Asset } from '../../types';
import { runtime } from '../runtime';
import { once } from '../util';

export interface FrameAlign {
  /** Pixel snapshot of the exact preview frame where the user placed the tracker */
  ref: ImageData;
  /** Source timestamp reported by the preview video element */
  aroundSec: number;
  /** Target tracking timeline start time to anchor sample 0 onto */
  anchorSec: number;
  /** Optional normalised target ROI [cx, cy, rw, rh] around the placed + reticle */
  roi?: [number, number, number, number];
}

export interface FrameSource {
  w: number;
  h: number;
  /** the current frame, drawn at analysis resolution */
  canvas: HTMLCanvasElement;
  /** advance to the next frame; resolves to its source time in seconds, or null at the end */
  next(): Promise<number | null>;
  read(): ImageData;
  /** ensure `canvas` reflects the current frame (called for preview/masking without slowing every analysis frame) */
  syncCanvas?: () => void;
  /** approximate frame interval of the source, seconds */
  frameDuration: number;
  dispose(): void;
}

let snapCanvas: HTMLCanvasElement | null = null;
let snapCtx: CanvasRenderingContext2D | null = null;

/** Grab the exact video frame currently painted on screen at analysis resolution (~2 ms, called once at track start). */
export function snapshotVideoFrame(el: HTMLVideoElement, w: number, h: number): ImageData | null {
  if (!el || el.readyState < 2 || el.videoWidth <= 0 || el.videoHeight <= 0) return null;
  try {
    if (!snapCanvas || snapCanvas.width !== w || snapCanvas.height !== h) {
      snapCanvas = document.createElement('canvas');
      snapCanvas.width = w;
      snapCanvas.height = h;
      snapCtx = snapCanvas.getContext('2d', { willReadFrequently: true, alpha: false });
    }
    if (!snapCtx) return null;
    snapCtx.globalCompositeOperation = 'copy';
    snapCtx.imageSmoothingQuality = 'high';
    snapCtx.drawImage(el, 0, 0, w, h);
    return snapCtx.getImageData(0, 0, w, h);
  } catch {
    return null;
  }
}

export const G_W = 32;
export const G_H = 18;
export const R_W = 16;
export const R_H = 16;

export interface GridSig {
  luma: Float32Array;
  meanL: number;
  cb: Float32Array;
  cr: Float32Array;
  sx: Int32Array;
  sy: Int32Array;
}

export function buildGridSig(
  img: { width: number; height: number; data: Uint8ClampedArray | Uint8Array },
  gw: number,
  gh: number,
  x0Norm: number,
  y0Norm: number,
  x1Norm: number,
  y1Norm: number,
): GridSig {
  const { width: w, height: h, data } = img;
  const n = gw * gh;
  const luma = new Float32Array(n);
  const cb = new Float32Array(n);
  const cr = new Float32Array(n);
  const sx = new Int32Array(gw);
  const sy = new Int32Array(gh);
  for (let gx = 0; gx < gw; gx++) {
    const u = x0Norm + ((gx + 0.5) / gw) * (x1Norm - x0Norm);
    sx[gx] = Math.max(0, Math.min(w - 1, Math.floor(u * w)));
  }
  for (let gy = 0; gy < gh; gy++) {
    const v = y0Norm + ((gy + 0.5) / gh) * (y1Norm - y0Norm);
    sy[gy] = Math.max(0, Math.min(h - 1, Math.floor(v * h)));
  }
  let k = 0;
  let sumL = 0;
  for (let gy = 0; gy < gh; gy++) {
    const row = sy[gy] * w;
    for (let gx = 0; gx < gw; gx++) {
      const p = (row + sx[gx]) << 2;
      const r = data[p];
      const g = data[p + 1];
      const b = data[p + 2];
      const l = 0.299 * r + 0.587 * g + 0.114 * b;
      luma[k] = l;
      cb[k] = b - l;
      cr[k] = r - l;
      sumL += l;
      k++;
    }
  }
  return { luma, meanL: sumL / n, cb, cr, sx, sy };
}

export function gridDiff(img: { width: number; data: Uint8ClampedArray | Uint8Array }, ref: GridSig): number {
  const { width: w, data } = img;
  const gw = ref.sx.length;
  const gh = ref.sy.length;
  const n = gw * gh;
  let sumL = 0;
  // First pass: mean luminance at the exact same grid coordinates
  for (let gy = 0; gy < gh; gy++) {
    const row = ref.sy[gy] * w;
    for (let gx = 0; gx < gw; gx++) {
      const p = (row + ref.sx[gx]) << 2;
      sumL += 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    }
  }
  const deltaMean = sumL / n - ref.meanL;
  let errSum = 0;
  let k = 0;
  for (let gy = 0; gy < gh; gy++) {
    const row = ref.sy[gy] * w;
    for (let gx = 0; gx < gw; gx++) {
      const p = (row + ref.sx[gx]) << 2;
      const r = data[p];
      const g = data[p + 1];
      const b = data[p + 2];
      const l = 0.299 * r + 0.587 * g + 0.114 * b;
      const dl = Math.abs(l - ref.luma[k] - deltaMean);
      const dc = Math.abs((b - l) - ref.cb[k]) + Math.abs((r - l) - ref.cr[k]);
      errSum += dl + 0.25 * dc;
      k++;
    }
  }
  return errSum / n;
}

async function wrapAlignedSource(src: FrameSource, align: FrameAlign): Promise<FrameSource> {
  const gSig = buildGridSig(align.ref, G_W, G_H, 0, 0, 1, 1);
  let rSig: GridSig | null = null;
  if (align.roi) {
    const [cx, cy, rw, rh] = align.roi;
    const hw = Math.max(0.08, Math.min(0.26, rw * 0.85));
    const hh = Math.max(0.08, Math.min(0.26, rh * 0.85));
    const x0 = Math.max(0, Math.min(0.84, cx - hw));
    const y0 = Math.max(0, Math.min(0.84, cy - hh));
    const x1 = Math.min(1, Math.max(x0 + 0.12, cx + hw));
    const y1 = Math.min(1, Math.max(y0 + 0.12, cy + hh));
    rSig = buildGridSig(align.ref, R_W, R_H, x0, y0, x1, y1);
  }
  const minStopT = Math.max(align.aroundSec, align.anchorSec) + 0.08;
  const maxT = Math.max(align.anchorSec, align.aroundSec) + 0.38;
  const cand: { t: number; img: ImageData; err: number }[] = [];
  let bestIdx = 0;
  let bestScore = Infinity;

  for (let i = 0; i < 96; i++) {
    const t = await src.next();
    if (t === null) break;
    const img = src.read();
    const gErr = gridDiff(img, gSig);
    const err = rSig ? 0.45 * gErr + 0.55 * gridDiff(img, rSig) : gErr;
    const score = err + Math.abs(t - align.aroundSec) * 2.2;
    cand.push({ t, img, err });
    if (score < bestScore) {
      bestScore = score;
      bestIdx = cand.length - 1;
    }
    if (t > maxT) break;
    // Only allow early break AFTER passing the target timestamp region cleanly
    if (t >= minStopT && cand[bestIdx].err < 3.5 && cand.length - 1 > bestIdx && err > cand[bestIdx].err * 1.8 + 2.0) break;
  }

  if (cand.length === 0) return src;
  const bestT = cand[bestIdx].t;
  const tShift = Math.abs(align.anchorSec - bestT) <= 1.5 ? align.anchorSec - bestT : 0;
  const buffered = cand.slice(bestIdx);
  const ctx = src.canvas.getContext('2d', { willReadFrequently: true, alpha: false })!;
  let bufCursor = 0;
  let activeImg: ImageData | null = null;
  let previewImg: ImageData | null = null;
  let synced = false;

  return {
    w: src.w,
    h: src.h,
    canvas: src.canvas,
    get frameDuration() {
      return src.frameDuration;
    },
    async next() {
      if (bufCursor < buffered.length) {
        const item = buffered[bufCursor++];
        activeImg = item.img;
        previewImg = item.img;
        synced = false;
        return item.t + tShift;
      }
      activeImg = null;
      previewImg = null;
      const t = await src.next();
      return t === null ? null : t + tShift;
    },
    read() {
      if (activeImg) {
        const out = activeImg;
        activeImg = null;
        previewImg = null;
        return out;
      }
      return src.read();
    },
    syncCanvas() {
      if (previewImg) {
        if (!synced) {
          ctx.putImageData(previewImg, 0, 0);
          synced = true;
        }
        return;
      }
      src.syncCanvas?.();
    },
    dispose() {
      buffered.length = 0;
      activeImg = null;
      previewImg = null;
      src.dispose();
    },
  };
}

export function analysisSize(asset: Pick<Asset, 'width' | 'height'>, longSide: number): { w: number; h: number } {
  const aw = asset.width || 1280, ah = asset.height || 720;
  const k = Math.min(1, longSide / Math.max(aw, ah));
  const even = (v: number) => Math.max(16, Math.round((v * k) / 2) * 2);
  return { w: even(aw), h: even(ah) };
}

export type PlaneLayout = { offset: number; stride: number };

export const SUPPORTED_COPY_FORMATS = new Set(['I420', 'I420A', 'NV12', 'RGBA', 'RGBX', 'BGRA', 'BGRX']);

/** Draw a VideoFrame into an analysis-sized 2D canvas applying container rotation and horizontal flip. */
function drawVideoFrame(ctx: CanvasRenderingContext2D, vf: VideoFrame, w: number, h: number, rotation: number, flip: boolean) {
  const aspectRatioChange = rotation % 180 === 0 ? 1 : w / h;
  ctx.save();
  ctx.translate(w * 0.5, h * 0.5);
  if (flip) ctx.scale(-1, 1);
  if (rotation) ctx.rotate((rotation * Math.PI) / 180);
  if (aspectRatioChange !== 1) ctx.scale(1 / aspectRatioChange, aspectRatioChange);
  ctx.translate(-w * 0.5, -h * 0.5);
  ctx.drawImage(vf, 0, 0, w, h);
  ctx.restore();
}

const sampleLutCache = {
  key: '',
  oneTap: false,
  xCoords0: new Int32Array(0),
  xCoords1: new Int32Array(0),
  yCoords0: new Int32Array(0),
  yCoords1: new Int32Array(0),
};

function getSampleCoords(vw: number, vh: number, vx: number, vy: number, rot: number, flip: boolean, w: number, h: number) {
  const key = `${vw},${vh},${vx},${vy},${rot},${flip ? 1 : 0},${w},${h}`;
  if (sampleLutCache.key === key) return sampleLutCache;
  if (sampleLutCache.xCoords0.length < w) {
    sampleLutCache.xCoords0 = new Int32Array(w);
    sampleLutCache.xCoords1 = new Int32Array(w);
  }
  if (sampleLutCache.yCoords0.length < h) {
    sampleLutCache.yCoords0 = new Int32Array(h);
    sampleLutCache.yCoords1 = new Int32Array(h);
  }
  const xCoords0 = sampleLutCache.xCoords0;
  const xCoords1 = sampleLutCache.xCoords1;
  const yCoords0 = sampleLutCache.yCoords0;
  const yCoords1 = sampleLutCache.yCoords1;
  const swapXY = rot === 90 || rot === 270;
  const rotW = swapXY ? vh : vw;
  const rotH = swapXY ? vw : vh;
  const stepX = rotW / w;
  const stepY = rotH / h;
  const maxX = vx + vw - 1;
  const maxY = vy + vh - 1;
  const dX = stepX > 1.85 ? stepX * 0.25 : 0;
  const dY = stepY > 1.85 ? stepY * 0.25 : 0;
  sampleLutCache.oneTap = dX === 0 && dY === 0;

  if (!swapXY) {
    for (let ox = 0; ox < w; ox++) {
      let rx = ((ox + 0.5) * rotW) / w;
      if (flip) rx = rotW - rx;
      const px = rot === 180 ? vw - rx : rx;
      const sx = vx + px;
      const a = Math.floor(sx - dX);
      const b = Math.floor(sx + dX);
      xCoords0[ox] = a < vx ? vx : a > maxX ? maxX : a;
      xCoords1[ox] = b < vx ? vx : b > maxX ? maxX : b;
    }
    for (let oy = 0; oy < h; oy++) {
      const ry = ((oy + 0.5) * rotH) / h;
      const py = rot === 180 ? vh - ry : ry;
      const sy = vy + py;
      const a = Math.floor(sy - dY);
      const b = Math.floor(sy + dY);
      yCoords0[oy] = a < vy ? vy : a > maxY ? maxY : a;
      yCoords1[oy] = b < vy ? vy : b > maxY ? maxY : b;
    }
  } else {
    for (let ox = 0; ox < w; ox++) {
      let rx = ((ox + 0.5) * rotW) / w;
      if (flip) rx = rotW - rx;
      const py = rot === 90 ? vh - rx : rx;
      const sy = vy + py;
      const a = Math.floor(sy - dX);
      const b = Math.floor(sy + dX);
      xCoords0[ox] = a < vy ? vy : a > maxY ? maxY : a;
      xCoords1[ox] = b < vy ? vy : b > maxY ? maxY : b;
    }
    for (let oy = 0; oy < h; oy++) {
      const ry = ((oy + 0.5) * rotH) / h;
      const px = rot === 90 ? ry : vw - ry;
      const sx = vx + px;
      const a = Math.floor(sx - dY);
      const b = Math.floor(sx + dY);
      yCoords0[oy] = a < vx ? vx : a > maxX ? maxX : a;
      yCoords1[oy] = b < vx ? vx : b > maxX ? maxX : b;
    }
  }
  sampleLutCache.key = key;
  return sampleLutCache;
}

/**
 * Directly resample ONLY the luma (Y plane for I420/I420A/NV12, or luminance for RGBA/BGRA) into preallocated `out`
 * (0..255 float luma matching `grayFromRGBA`), skipping all chroma conversion (~0.2ms @ 540p).
 */
export function sampleRawToGray(
  raw: Uint8Array,
  layouts: PlaneLayout[],
  fmt: string,
  vw: number,
  vh: number,
  vx: number,
  vy: number,
  rot: number,
  flip: boolean,
  fullRange: boolean,
  w: number,
  h: number,
  out: Float32Array,
): Float32Array {
  const swapXY = rot === 90 || rot === 270;
  const { oneTap, xCoords0, xCoords1, yCoords0, yCoords1 } = getSampleCoords(vw, vh, vx, vy, rot, flip, w, h);

  if (fmt === 'RGBA' || fmt === 'RGBX' || fmt === 'BGRA' || fmt === 'BGRX') {
    const off0 = layouts[0].offset;
    const str0 = layouts[0].stride;
    const bgr = fmt === 'BGRA' || fmt === 'BGRX';
    const rCh = bgr ? 2 : 0;
    const bCh = bgr ? 0 : 2;
    let di = 0;
    if (!swapXY && oneTap) {
      for (let oy = 0; oy < h; oy++) {
        const row0 = off0 + yCoords0[oy] * str0;
        for (let ox = 0; ox < w; ox++) {
          const p00 = row0 + (xCoords0[ox] << 2);
          out[di++] = (77 * raw[p00 + rCh] + 150 * raw[p00 + 1] + 29 * raw[p00 + bCh]) * 0.00390625;
        }
      }
    } else if (!swapXY) {
      const inv = 0.00390625 * 0.25;
      for (let oy = 0; oy < h; oy++) {
        const row0 = off0 + yCoords0[oy] * str0;
        const row1 = off0 + yCoords1[oy] * str0;
        for (let ox = 0; ox < w; ox++) {
          const c0 = xCoords0[ox] << 2;
          const c1 = xCoords1[ox] << 2;
          const p00 = row0 + c0, p01 = row0 + c1, p10 = row1 + c0, p11 = row1 + c1;
          const rs = raw[p00 + rCh] + raw[p01 + rCh] + raw[p10 + rCh] + raw[p11 + rCh];
          const gs = raw[p00 + 1] + raw[p01 + 1] + raw[p10 + 1] + raw[p11 + 1];
          const bs = raw[p00 + bCh] + raw[p01 + bCh] + raw[p10 + bCh] + raw[p11 + bCh];
          out[di++] = (77 * rs + 150 * gs + 29 * bs) * inv;
        }
      }
    } else {
      const inv = 0.00390625 * 0.25;
      for (let oy = 0; oy < h; oy++) {
        const sx0 = yCoords0[oy] << 2;
        const sx1 = yCoords1[oy] << 2;
        for (let ox = 0; ox < w; ox++) {
          const row0 = off0 + xCoords0[ox] * str0;
          const row1 = off0 + xCoords1[ox] * str0;
          const p00 = row0 + sx0, p01 = row0 + sx1, p10 = row1 + sx0, p11 = row1 + sx1;
          const rs = raw[p00 + rCh] + raw[p01 + rCh] + raw[p10 + rCh] + raw[p11 + rCh];
          const gs = raw[p00 + 1] + raw[p01 + 1] + raw[p10 + 1] + raw[p11 + 1];
          const bs = raw[p00 + bCh] + raw[p01 + bCh] + raw[p10 + bCh] + raw[p11 + bCh];
          out[di++] = (77 * rs + 150 * gs + 29 * bs) * inv;
        }
      }
    }
    return out;
  }

  // Planar / semi-planar YUV -> read Y plane only!
  const yOff = layouts[0].offset;
  const yStr = layouts[0].stride;
  const scale = fullRange ? 1 : 255 / 219;
  const bias = fullRange ? 0 : 16;
  let di = 0;
  if (!swapXY && oneTap) {
    for (let oy = 0; oy < h; oy++) {
      const yRow = yOff + yCoords0[oy] * yStr;
      for (let ox = 0; ox < w; ox++) {
        const v = (raw[yRow + xCoords0[ox]] - bias) * scale;
        out[di++] = v < 0 ? 0 : v > 255 ? 255 : v;
      }
    }
  } else if (!swapXY) {
    const qScale = scale * 0.25;
    for (let oy = 0; oy < h; oy++) {
      const r0 = yOff + yCoords0[oy] * yStr;
      const r1 = yOff + yCoords1[oy] * yStr;
      for (let ox = 0; ox < w; ox++) {
        const x0 = xCoords0[ox], x1 = xCoords1[ox];
        const v = ((raw[r0 + x0] + raw[r0 + x1] + raw[r1 + x0] + raw[r1 + x1]) * 0.25 - bias) * scale;
        out[di++] = v < 0 ? 0 : v > 255 ? 255 : v;
      }
    }
    void qScale;
  } else {
    for (let oy = 0; oy < h; oy++) {
      const sy0 = yCoords0[oy], sy1 = yCoords1[oy];
      for (let ox = 0; ox < w; ox++) {
        const r0 = yOff + xCoords0[ox] * yStr;
        const r1 = yOff + xCoords1[ox] * yStr;
        const v = ((raw[r0 + sy0] + raw[r0 + sy1] + raw[r1 + sy0] + raw[r1 + sy1]) * 0.25 - bias) * scale;
        out[di++] = v < 0 ? 0 : v > 255 ? 255 : v;
      }
    }
  }
  return out;
}

/**
 * Directly resample + color-convert a WebCodecs VideoFrame (`I420`, `I420A`, `NV12`, `RGBA`, `RGBX`, `BGRA`, `BGRX`)
 * into a `(w, h)` RGBA buffer in pure CPU RAM — bypassing GPU 2D Canvas `getImageData` stalls.
 * Uses 4-tap footprint averaging when downscaling so edge gradients remain crisp and anti-aliased.
 */
export function sampleRawToRgba(
  raw: Uint8Array,
  layouts: PlaneLayout[],
  fmt: string,
  vw: number,
  vh: number,
  vx: number,
  vy: number,
  rot: number,
  flip: boolean,
  matrix: string | null | undefined,
  fullRange: boolean,
  w: number,
  h: number,
  dstBuf?: Uint8ClampedArray,
): Uint8ClampedArray {
  const dst = dstBuf && dstBuf.length >= w * h * 4 ? dstBuf : new Uint8ClampedArray(w * h * 4);
  const swapXY = rot === 90 || rot === 270;
  const { oneTap, xCoords0, xCoords1, yCoords0, yCoords1 } = getSampleCoords(vw, vh, vx, vy, rot, flip, w, h);

  if (fmt === 'RGBA' || fmt === 'RGBX' || fmt === 'BGRA' || fmt === 'BGRX') {
    const off0 = layouts[0].offset;
    const str0 = layouts[0].stride;
    const bgr = fmt === 'BGRA' || fmt === 'BGRX';
    const rCh = bgr ? 2 : 0;
    const bCh = bgr ? 0 : 2;
    let di = 0;
    if (!swapXY && oneTap) {
      for (let oy = 0; oy < h; oy++) {
        const row0 = off0 + yCoords0[oy] * str0;
        for (let ox = 0; ox < w; ox++) {
          const p00 = row0 + (xCoords0[ox] << 2);
          dst[di] = raw[p00 + rCh];
          dst[di + 1] = raw[p00 + 1];
          dst[di + 2] = raw[p00 + bCh];
          dst[di + 3] = 255;
          di += 4;
        }
      }
    } else if (!swapXY) {
      for (let oy = 0; oy < h; oy++) {
        const row0 = off0 + yCoords0[oy] * str0;
        const row1 = off0 + yCoords1[oy] * str0;
        for (let ox = 0; ox < w; ox++) {
          const c0 = xCoords0[ox] << 2;
          const c1 = xCoords1[ox] << 2;
          const p00 = row0 + c0, p01 = row0 + c1, p10 = row1 + c0, p11 = row1 + c1;
          dst[di] = (raw[p00 + rCh] + raw[p01 + rCh] + raw[p10 + rCh] + raw[p11 + rCh]) >> 2;
          dst[di + 1] = (raw[p00 + 1] + raw[p01 + 1] + raw[p10 + 1] + raw[p11 + 1]) >> 2;
          dst[di + 2] = (raw[p00 + bCh] + raw[p01 + bCh] + raw[p10 + bCh] + raw[p11 + bCh]) >> 2;
          dst[di + 3] = 255;
          di += 4;
        }
      }
    } else {
      for (let oy = 0; oy < h; oy++) {
        const sx0 = yCoords0[oy] << 2;
        const sx1 = yCoords1[oy] << 2;
        for (let ox = 0; ox < w; ox++) {
          const row0 = off0 + xCoords0[ox] * str0;
          const row1 = off0 + xCoords1[ox] * str0;
          const p00 = row0 + sx0, p01 = row0 + sx1, p10 = row1 + sx0, p11 = row1 + sx1;
          dst[di] = (raw[p00 + rCh] + raw[p01 + rCh] + raw[p10 + rCh] + raw[p11 + rCh]) >> 2;
          dst[di + 1] = (raw[p00 + 1] + raw[p01 + 1] + raw[p10 + 1] + raw[p11 + 1]) >> 2;
          dst[di + 2] = (raw[p00 + bCh] + raw[p01 + bCh] + raw[p10 + bCh] + raw[p11 + bCh]) >> 2;
          dst[di + 3] = 255;
          di += 4;
        }
      }
    }
    return dst;
  }

  // Planar I420 / I420A or semi-planar NV12 -> fixed-point BT.709 / BT.601 RGB
  const is709 = matrix === 'bt709';
  const cyMul = fullRange ? 256 : 298;
  const yBias = fullRange ? 0 : 16;
  const rvMul = is709 ? (fullRange ? 403 : 459) : (fullRange ? 359 : 409);
  const guMul = is709 ? (fullRange ? 48 : 55) : (fullRange ? 88 : 100);
  const gvMul = is709 ? (fullRange ? 120 : 136) : (fullRange ? 183 : 208);
  const buMul = is709 ? (fullRange ? 475 : 541) : (fullRange ? 454 : 516);

  const yOff = layouts[0].offset, yStr = layouts[0].stride;
  const uOff = layouts[1].offset, uStr = layouts[1].stride;
  const isNv12 = fmt === 'NV12';
  const vOff = isNv12 ? uOff : layouts[2].offset;
  const vStr = isNv12 ? uStr : layouts[2].stride;

  let di = 0;
  if (!swapXY && oneTap) {
    for (let oy = 0; oy < h; oy++) {
      const sy0 = yCoords0[oy];
      const yRow0 = yOff + sy0 * yStr;
      const cy = sy0 >> 1;
      const uRow = uOff + cy * uStr;
      const vRow = vOff + cy * vStr;
      for (let ox = 0; ox < w; ox++) {
        const sx0 = xCoords0[ox];
        const Y = raw[yRow0 + sx0] - yBias;
        const cx = sx0 >> 1;
        const U = (isNv12 ? raw[uRow + (cx << 1)] : raw[uRow + cx]) - 128;
        const V = (isNv12 ? raw[uRow + (cx << 1) + 1] : raw[vRow + cx]) - 128;
        const c = cyMul * Y + 128;
        const r = (c + rvMul * V) >> 8;
        const g = (c - guMul * U - gvMul * V) >> 8;
        const b = (c + buMul * U) >> 8;
        dst[di] = r < 0 ? 0 : r > 255 ? 255 : r;
        dst[di + 1] = g < 0 ? 0 : g > 255 ? 255 : g;
        dst[di + 2] = b < 0 ? 0 : b > 255 ? 255 : b;
        dst[di + 3] = 255;
        di += 4;
      }
    }
  } else if (!swapXY) {
    for (let oy = 0; oy < h; oy++) {
      const sy0 = yCoords0[oy], sy1 = yCoords1[oy];
      const yRow0 = yOff + sy0 * yStr;
      const yRow1 = yOff + sy1 * yStr;
      const cy = ((sy0 + sy1) >> 2);
      const uRow = uOff + cy * uStr;
      const vRow = vOff + cy * vStr;
      for (let ox = 0; ox < w; ox++) {
        const sx0 = xCoords0[ox], sx1 = xCoords1[ox];
        const Y = ((raw[yRow0 + sx0] + raw[yRow0 + sx1] + raw[yRow1 + sx0] + raw[yRow1 + sx1]) >> 2) - yBias;
        const cx = ((sx0 + sx1) >> 2);
        const U = (isNv12 ? raw[uRow + (cx << 1)] : raw[uRow + cx]) - 128;
        const V = (isNv12 ? raw[uRow + (cx << 1) + 1] : raw[vRow + cx]) - 128;
        const c = cyMul * Y + 128;
        const r = (c + rvMul * V) >> 8;
        const g = (c - guMul * U - gvMul * V) >> 8;
        const b = (c + buMul * U) >> 8;
        dst[di] = r < 0 ? 0 : r > 255 ? 255 : r;
        dst[di + 1] = g < 0 ? 0 : g > 255 ? 255 : g;
        dst[di + 2] = b < 0 ? 0 : b > 255 ? 255 : b;
        dst[di + 3] = 255;
        di += 4;
      }
    }
  } else {
    for (let oy = 0; oy < h; oy++) {
      const sx0 = yCoords0[oy], sx1 = yCoords1[oy];
      const cx = ((sx0 + sx1) >> 2);
      const uvIdx = isNv12 ? (cx << 1) : cx;
      for (let ox = 0; ox < w; ox++) {
        const sy0 = xCoords0[ox], sy1 = xCoords1[ox];
        const yRow0 = yOff + sy0 * yStr;
        const yRow1 = yOff + sy1 * yStr;
        const Y = ((raw[yRow0 + sx0] + raw[yRow0 + sx1] + raw[yRow1 + sx0] + raw[yRow1 + sx1]) >> 2) - yBias;
        const cy = ((sy0 + sy1) >> 2);
        const U = (isNv12 ? raw[uOff + cy * uStr + uvIdx] : raw[uOff + cy * uStr + cx]) - 128;
        const V = (isNv12 ? raw[uOff + cy * uStr + uvIdx + 1] : raw[vOff + cy * vStr + cx]) - 128;
        const c = cyMul * Y + 128;
        const r = (c + rvMul * V) >> 8;
        const g = (c - guMul * U - gvMul * V) >> 8;
        const b = (c + buMul * U) >> 8;
        dst[di] = r < 0 ? 0 : r > 255 ? 255 : r;
        dst[di + 1] = g < 0 ? 0 : g > 255 ? 255 : g;
        dst[di + 2] = b < 0 ? 0 : b > 255 ? 255 : b;
        dst[di + 3] = 255;
        di += 4;
      }
    }
  }
  return dst;
}

function sampleToImageData(
  raw: Uint8Array,
  layouts: PlaneLayout[],
  fmt: string,
  vw: number,
  vh: number,
  vx: number,
  vy: number,
  rot: number,
  flip: boolean,
  matrix: string | null | undefined,
  fullRange: boolean,
  w: number,
  h: number,
): ImageData {
  const dst = sampleRawToRgba(raw, layouts, fmt, vw, vh, vx, vy, rot, flip, matrix, fullRange, w, h);
  return new ImageData(dst as Uint8ClampedArray<ArrayBuffer>, w, h);
}

/** Direct WebCodecs decoder over EncodedPacketSink so Android skips mediabunny's full-res GPU canvas copy. */
async function openDirectWebCodecsSource(
  file: Blob,
  w: number,
  h: number,
  canvas: HTMLCanvasElement,
  ctx: CanvasRenderingContext2D,
  startSrc: number,
): Promise<FrameSource> {
  if (typeof VideoDecoder === 'undefined') throw new Error('no VideoDecoder');
  const input = new Input({ formats: ALL_FORMATS, source: new BlobSource(file) });
  try {
    const track = await input.getPrimaryVideoTrack();
    if (!track || !(await track.canDecode())) throw new Error('cannot decode with WebCodecs');
    const rawCfg = await track.getDecoderConfig();
    if (!rawCfg) throw new Error('missing decoder config');
    const cs = rawCfg.colorSpace;
    let decoderConfig: VideoDecoderConfig =
      cs && (!cs.matrix || !cs.primaries || !cs.transfer || cs.fullRange == null)
        ? {
            ...rawCfg,
            colorSpace: {
              primaries: cs.primaries ?? 'bt709',
              matrix: cs.matrix ?? 'bt709',
              transfer: cs.transfer ?? 'bt709',
              fullRange: cs.fullRange ?? false,
            },
          }
        : rawCfg;
    const sup = await VideoDecoder.isConfigSupported(decoderConfig);
    if (!sup.supported) {
      const swCfg: VideoDecoderConfig = { ...decoderConfig, hardwareAcceleration: 'prefer-software' };
      const swSup = await VideoDecoder.isConfigSupported(swCfg);
      if (!swSup.supported) throw new Error('unsupported decoder config');
      decoderConfig = swCfg;
    }

    const [codec, rotation, flip, first] = await Promise.all([
      track.getCodec(),
      track.getRotation(),
      track.getFlip(),
      track.getFirstTimestamp(),
    ]);
    const exactTs = first + startSrc;
    const startTs = Math.max(first, exactTs - 1e-3);
    const packetSink = new EncodedPacketSink(track);
    const startPacket = await packetSink.getPacket(startTs, { verifyKeyPackets: true });
    const preRoll = codec === 'avc' || codec === 'hevc' ? 1 : 0;
    const keyPacket =
      (await packetSink.getKeyPacket((startPacket?.timestamp ?? startTs) - preRoll, { verifyKeyPackets: true })) ??
      (await packetSink.getFirstKeyPacket({ verifyKeyPackets: true }));
    if (!keyPacket || keyPacket.sideData?.alpha) throw new Error('fallback to sample sink');

    const MAX_QUEUE = 24;
    const ready: { t: number; img: ImageData }[] = [];
    let rawScratch: Uint8Array | null = null;
    let opaqueCanvas: HTMLCanvasElement | null = null;
    let opaqueCtx: CanvasRenderingContext2D | null = null;
    let copySupported = true;
    let disposed = false;
    let ended = false;
    let decodeErr: unknown = null;
    let last = -1;
    let frameDuration = 1 / 30;
    let curImg: ImageData | null = null;
    let previewImg: ImageData | null = null;
    let canvasSynced = false;
    let started = false;
    let heldPreFrame: VideoFrame | null = null;
    let heldPreTs = 0;
    let pendingConversions = 0;
    let convertChain: Promise<void> = Promise.resolve();
    let wakeWaiter: (() => void) | null = null;
    let wakePump: (() => void) | null = null;

    const signalWaiter = () => {
      const fn = wakeWaiter;
      wakeWaiter = null;
      fn?.();
    };
    const signalPump = () => {
      const fn = wakePump;
      wakePump = null;
      fn?.();
    };

    const convertFrame = async (vf: VideoFrame, tSec: number) => {
      try {
        if (disposed) return;
        let img: ImageData | null = null;
        if (copySupported && vf.format && SUPPORTED_COPY_FORMATS.has(vf.format)) {
          try {
            const sz = vf.allocationSize();
            if (!rawScratch || rawScratch.length < sz) rawScratch = new Uint8Array(sz);
            const layout = await vf.copyTo(rawScratch);
            if (disposed) return;
            const rect = vf.visibleRect ?? { x: 0, y: 0, width: vf.codedWidth, height: vf.codedHeight };
            img = sampleToImageData(
              rawScratch,
              layout,
              vf.format,
              rect.width,
              rect.height,
              rect.x,
              rect.y,
              rotation,
              flip,
              vf.colorSpace?.matrix ?? decoderConfig.colorSpace?.matrix,
              !!(vf.colorSpace?.fullRange ?? decoderConfig.colorSpace?.fullRange),
              w,
              h,
            );
          } catch {
            copySupported = false;
          }
        }
        if (!img) {
          if (!opaqueCanvas) {
            opaqueCanvas = document.createElement('canvas');
            opaqueCanvas.width = w;
            opaqueCanvas.height = h;
            opaqueCtx = opaqueCanvas.getContext('2d', { willReadFrequently: true, alpha: false })!;
            opaqueCtx.globalCompositeOperation = 'copy';
            opaqueCtx.imageSmoothingQuality = 'high';
          }
          drawVideoFrame(opaqueCtx!, vf, w, h, rotation, flip);
          img = opaqueCtx!.getImageData(0, 0, w, h);
        }
        if (!disposed) {
          ready.push({ t: tSec - first, img });
          signalWaiter();
        }
      } finally {
        vf.close();
      }
    };

    const decoder = new VideoDecoder({
      output: (vf) => {
        if (disposed) {
          vf.close();
          return;
        }
        const tSec = vf.timestamp / 1e6;
        if (!started) {
          if (tSec < startTs) {
            heldPreFrame?.close();
            heldPreFrame = vf;
            heldPreTs = tSec;
            signalPump();
            return;
          }
          started = true;
          const prev = heldPreFrame;
          const prevTs = heldPreTs;
          heldPreFrame = null;
          if (prev) {
            if (tSec - exactTs > 2e-3) {
              pendingConversions++;
              convertChain = convertChain
                .then(() => convertFrame(prev, prevTs))
                .finally(() => {
                  pendingConversions--;
                  signalPump();
                });
            } else {
              prev.close();
            }
          }
        }
        pendingConversions++;
        convertChain = convertChain
          .then(() => convertFrame(vf, tSec))
          .finally(() => {
            pendingConversions--;
            signalPump();
          });
      },
      error: (err) => {
        decodeErr = err;
        ended = true;
        signalWaiter();
        signalPump();
      },
    });
    decoder.addEventListener('dequeue', signalPump);
    decoder.configure(decoderConfig);

    const packetsIt = packetSink.packets(keyPacket, undefined, { verifyKeyPackets: false });
    // Pre-decode the first packet stream cleanly
    (async () => {
      try {
        while (!disposed && !decodeErr) {
          const r = await packetsIt.next();
          if (r.done || disposed || decodeErr) break;
          const pkt = r.value;
          if (pkt.sideData?.alpha) {
            throw new Error('alpha packet requires sample sink');
          }
          while (!disposed && !decodeErr && ready.length + pendingConversions + decoder.decodeQueueSize >= MAX_QUEUE) {
            await new Promise<void>((resolve) => {
              wakePump = resolve;
            });
          }
          if (disposed || decodeErr) break;
          decoder.decode(pkt.toEncodedVideoChunk());
        }
        if (!disposed && !decodeErr && decoder.state === 'configured') {
          await decoder.flush();
          if (!started && heldPreFrame && !disposed) {
            const lastHeld = heldPreFrame;
            const lastHeldTs = heldPreTs;
            heldPreFrame = null;
            started = true;
            pendingConversions++;
            convertChain = convertChain
              .then(() => convertFrame(lastHeld, lastHeldTs))
              .finally(() => {
                pendingConversions--;
                signalPump();
              });
          }
          await convertChain;
        }
      } catch (err) {
        if (!decodeErr) decodeErr = err;
      } finally {
        (heldPreFrame as VideoFrame | null)?.close();
        heldPreFrame = null;
        ended = true;
        void packetsIt.return();
        if (decoder.state !== 'closed') {
          try {
            decoder.close();
          } catch {
            /* already closed */
          }
        }
        signalWaiter();
      }
    })();

    const syncCanvas = () => {
      if (canvasSynced) return;
      if (previewImg) {
        ctx.putImageData(previewImg, 0, 0);
        canvasSynced = true;
      }
    };

    const dispose = () => {
      if (disposed) return;
      disposed = true;
      ready.length = 0;
      rawScratch = null;
      opaqueCanvas = null;
      opaqueCtx = null;
      curImg = null;
      previewImg = null;
      heldPreFrame?.close();
      heldPreFrame = null;
      void packetsIt.return();
      signalPump();
      signalWaiter();
      if (decoder.state !== 'closed') {
        try {
          decoder.close();
        } catch {
          /* ignore */
        }
      }
      input.dispose();
    };

    // Wait briefly or validate first frame in openDirectWebCodecsSource so any immediate codec quirk falls back to VideoSampleSink
    while (ready.length === 0 && !ended && !decodeErr && !disposed) {
      await new Promise<void>((resolve) => {
        wakeWaiter = resolve;
      });
    }
    if (decodeErr || ready.length === 0) {
      const err = decodeErr instanceof Error ? decodeErr : new Error('no initial decoded frame');
      dispose();
      throw err;
    }

    return {
      w,
      h,
      canvas,
      get frameDuration() {
        return frameDuration;
      },
      async next() {
        if (disposed) return null;
        while (ready.length === 0) {
          if (decodeErr) throw decodeErr;
          if (ended) return null;
          await new Promise<void>((resolve) => {
            wakeWaiter = resolve;
          });
          if (disposed) return null;
        }
        const item = ready.shift()!;
        signalPump();
        const t = item.t;
        if (last >= 0 && t > last) frameDuration = frameDuration * 0.8 + (t - last) * 0.2;
        last = t;
        curImg = item.img;
        previewImg = item.img;
        canvasSynced = false;
        return t;
      },
      read() {
        const out = curImg;
        curImg = null;
        previewImg = null;
        return out ?? ctx.getImageData(0, 0, w, h);
      },
      syncCanvas,
      dispose,
    };
  } catch (e) {
    input.dispose();
    throw e;
  }
}

export async function openFrameSource(asset: Asset, startSrc: number, longSide: number, align?: FrameAlign): Promise<FrameSource> {
  const rt = runtime.get(asset.id);
  if (!rt) throw new Error('This clip is offline — re-import its media to track it');
  const { w, h } = analysisSize(asset, longSide);
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true, alpha: false })!;
  ctx.globalCompositeOperation = 'copy';
  ctx.imageSmoothingQuality = 'high';
  const readCanvas = () => ctx.getImageData(0, 0, w, h);
  const openAt = align ? Math.max(0, Math.min(startSrc, align.aroundSec) - 0.35) : startSrc;

  // ── Primary path: direct EncodedPacketSink + WebCodecs VideoDecoder (zero full-res GPU surface copy) ──
  try {
    const src = await openDirectWebCodecsSource(rt.file, w, h, canvas, ctx, openAt);
    return align ? await wrapAlignedSource(src, align) : src;
  } catch {
    // Fall back cleanly to VideoSampleSink for exotic streams (e.g. alpha side data / HEVC RASL)
  }

  // ── Secondary WebCodecs path (VideoSampleSink + direct CPU YUV/RGBA resample) ──
  let input: Input | null = null;
  try {
    input = new Input({ formats: ALL_FORMATS, source: new BlobSource(rt.file) });
    const track = await input.getPrimaryVideoTrack();
    if (!track || !(await track.canDecode())) throw new Error('cannot decode with WebCodecs');
    const first = await track.getFirstTimestamp();
    const sink = new VideoSampleSink(track);
    const it = sink.samples(Math.max(first, first + openAt - 1e-3));
    let done = false;
    let last = -1;
    let frameDuration = 1 / 30;
    const held = input;
    let rawScratch: Uint8Array | null = null;
    let curImg: ImageData | null = null;
    let previewImg: ImageData | null = null;
    let canvasSynced = false;
    let copySupported = true;

    const syncCanvas = () => {
      if (canvasSynced) return;
      if (previewImg) {
        ctx.putImageData(previewImg, 0, 0);
        canvasSynced = true;
      }
    };

    const sampleSrc: FrameSource = {
      w,
      h,
      canvas,
      get frameDuration() {
        return frameDuration;
      },
      async next() {
        if (done) return null;
        const r = await it.next();
        if (r.done) {
          done = true;
          return null;
        }
        const sample = r.value;
        const t = sample.timestamp - first;
        if (last >= 0 && t > last) frameDuration = frameDuration * 0.8 + (t - last) * 0.2;
        last = t;
        curImg = null;
        previewImg = null;
        canvasSynced = false;

        try {
          if (copySupported) {
            const vf = sample.toVideoFrame();
            try {
              const fmt = vf.format;
              if (fmt && SUPPORTED_COPY_FORMATS.has(fmt)) {
                const sz = vf.allocationSize();
                if (!rawScratch || rawScratch.length < sz) rawScratch = new Uint8Array(sz);
                const layout = await vf.copyTo(rawScratch);
                const rect = vf.visibleRect ?? { x: 0, y: 0, width: vf.codedWidth, height: vf.codedHeight };
                const img = sampleToImageData(
                  rawScratch,
                  layout,
                  fmt,
                  rect.width,
                  rect.height,
                  rect.x,
                  rect.y,
                  sample.rotation,
                  sample.flip,
                  vf.colorSpace?.matrix,
                  !!vf.colorSpace?.fullRange,
                  w,
                  h,
                );
                curImg = img;
                previewImg = img;
                return t;
              }
            } catch {
              copySupported = false;
            } finally {
              vf.close();
            }
          }
          // Fallback for opaque GPU hardware surfaces: draw sample directly onto alpha:false willReadFrequently canvas
          sample.drawWithFit(ctx, { fit: 'fill' });
          canvasSynced = true;
          return t;
        } finally {
          sample.close();
        }
      },
      read() {
        if (curImg) {
          const out = curImg;
          curImg = null;
          previewImg = null;
          return out;
        }
        return readCanvas();
      },
      syncCanvas,
      dispose() {
        done = true;
        rawScratch = null;
        curImg = null;
        previewImg = null;
        void it.return();
        held.dispose();
      },
    };
    return align ? await wrapAlignedSource(sampleSrc, align) : sampleSrc;
  } catch {
    input?.dispose();
  }

  // ── <video> fallback: continuous rvfc stream (zero codec pause/play thrashing) with seek fallback ──
  const el = document.createElement('video');
  el.muted = true;
  el.defaultMuted = true;
  el.playsInline = true;
  el.setAttribute('playsinline', '');
  el.setAttribute('webkit-playsinline', '');
  el.preload = 'auto';
  el.src = rt.url;
  let host: HTMLDivElement | null = null;
  if (typeof document !== 'undefined' && document.body) {
    host = document.createElement('div');
    host.setAttribute('aria-hidden', 'true');
    host.style.cssText = 'position:fixed;left:0;top:0;width:1px;height:1px;opacity:0.001;pointer-events:none;overflow:hidden;z-index:-1;';
    host.appendChild(el);
    document.body.appendChild(host);
  }
  await once(el, ['loadeddata', 'error'], 15000);
  if (el.readyState < 2) {
    host?.remove();
    throw new Error('This video could not be decoded for tracking');
  }

  const end = (el.duration || asset.duration || 0) - 0.02;
  const step = 1 / 30;
  let frameDuration = step;
  let disposed = false;

  type RvfcEl = HTMLVideoElement & {
    requestVideoFrameCallback?: (cb: (_now: number, meta?: { mediaTime?: number }) => void) => number;
    cancelVideoFrameCallback?: (id: number) => void;
  };
  const vEl = el as RvfcEl;
  const hasRvfc = typeof vEl.requestVideoFrameCallback === 'function';

  const cleanupVideo = () => {
    disposed = true;
    el.pause();
    el.removeAttribute('src');
    el.load();
    host?.remove();
    host = null;
  };

  const videoTarget = align ? align.aroundSec : startSrc;
  if (hasRvfc) {
    if (videoTarget > 0.005 || el.currentTime > 0.005) {
      el.currentTime = Math.max(0, videoTarget);
      await once(el, ['seeked', 'error'], 4000);
    }
    const capCanvas = document.createElement('canvas');
    capCanvas.width = w;
    capCanvas.height = h;
    const capCtx = capCanvas.getContext('2d', { willReadFrequently: true, alpha: false })!;
    capCtx.globalCompositeOperation = 'copy';
    capCtx.imageSmoothingQuality = 'high';

    const QUEUE_HIGH = 18;
    const QUEUE_LOW = 6;
    const queue: { t: number; img: ImageData }[] = [];
    let waiter: (() => void) | null = null;
    let rvfcId = 0;
    let lastQueued = -1;
    let lastDelivered = -1;
    let curImg: ImageData | null = null;
    let previewImg: ImageData | null = null;
    let canvasSynced = false;
    let eof = false;
    let rvfcBlocked = false;
    const vidTimeOffset = align ? align.anchorSec - videoTarget : 0;
    let seekCursor = Math.max(0, videoTarget) - step;
    let lastConsumeAt = performance.now();
    let avgConsumeMs = 45;
    let avgCaptureMs = 18;

    // Capture the exact seeked frame BEFORE calling play() so play() spin-up can never skip Frame 0!
    if (el.readyState >= 2) {
      capCtx.drawImage(el, 0, 0, w, h);
      const initImg = capCtx.getImageData(0, 0, w, h);
      const initT = align ? align.anchorSec : el.currentTime;
      queue.push({ t: initT, img: initImg });
      lastQueued = Math.max(0, el.currentTime);
    }

    const wake = () => {
      const fn = waiter;
      waiter = null;
      fn?.();
    };

    const tuneRate = () => {
      if (queue.length >= 12) {
        try { el.playbackRate = 0.25; } catch { /* ignore */ }
      } else if (queue.length < 6) {
        try {
          if (Math.abs(el.playbackRate - 1.0) > 0.08) el.playbackRate = 1.0;
        } catch {
          /* ignore */
        }
      } else {
        const paceMs = Math.max(avgConsumeMs, avgCaptureMs * 1.15, 24);
        const targetFps = Math.min(30, Math.max(10, 1000 / paceMs));
        const desired = Math.min(1.0, Math.max(0.45, targetFps * frameDuration));
        try {
          if (Math.abs(el.playbackRate - desired) > 0.08) el.playbackRate = desired;
        } catch {
          /* ignore */
        }
      }
    };

    const pumpPlay = () => {
      if (disposed || eof || rvfcBlocked || queue.length >= QUEUE_HIGH) return;
      tuneRate();
      if (!el.paused) return;
      Promise.resolve(el.play()).catch(() => {
        rvfcBlocked = true;
        wake();
      });
    };

    const onEnded = () => {
      eof = true;
      wake();
    };
    el.addEventListener('ended', onEnded);

    const onFrame = (_now: number, meta?: { mediaTime?: number }) => {
      if (disposed || rvfcBlocked) return;
      const mt = meta && typeof meta.mediaTime === 'number' && Number.isFinite(meta.mediaTime) ? meta.mediaTime : el.currentTime;
      if (mt > end + 1e-4) {
        eof = true;
        if (!el.paused) el.pause();
        wake();
        return;
      }
      if (mt >= videoTarget - 1e-3 && mt > lastQueued + 1e-4) {
        const c0 = performance.now();
        capCtx.drawImage(el, 0, 0, w, h);
        const img = capCtx.getImageData(0, 0, w, h);
        avgCaptureMs = avgCaptureMs * 0.7 + Math.min(400, performance.now() - c0) * 0.3;
        const outT = align ? align.anchorSec + Math.max(0, mt - videoTarget) : mt;
        queue.push({ t: outT, img });
        lastQueued = mt;
        if (queue.length >= QUEUE_HIGH && !el.paused) el.pause();
        else tuneRate();
        wake();
      }
      if (!eof && !disposed) {
        rvfcId = vEl.requestVideoFrameCallback!(onFrame);
      }
    };

    rvfcId = vEl.requestVideoFrameCallback!(onFrame);
    pumpPlay();

    const syncCanvas = () => {
      if (canvasSynced) return;
      if (previewImg) {
        ctx.putImageData(previewImg, 0, 0);
        canvasSynced = true;
      }
    };

    return {
      w,
      h,
      canvas,
      get frameDuration() {
        return frameDuration;
      },
      async next() {
        if (disposed) return null;
        const now = performance.now();
        if (lastDelivered >= 0) {
          avgConsumeMs = avgConsumeMs * 0.85 + Math.min(500, now - lastConsumeAt) * 0.15;
        }
        lastConsumeAt = now;

        if (!rvfcBlocked) {
          if (queue.length === 0 && !eof) {
            pumpPlay();
            const timeoutMs = lastDelivered < 0 ? 3500 : 1800;
            await new Promise<void>((resolve) => {
              let done = false;
              const timer = setTimeout(() => {
                if (done) return;
                done = true;
                if (waiter === finish) waiter = null;
                if (queue.length === 0 && !eof) {
                  rvfcBlocked = true;
                  seekCursor = lastDelivered >= 0 ? lastDelivered - vidTimeOffset : Math.max(0, videoTarget) - step;
                }
                resolve();
              }, timeoutMs);
              const finish = () => {
                if (done) return;
                done = true;
                clearTimeout(timer);
                resolve();
              };
              waiter = finish;
            });
          }
          const item = queue.shift();
          if (item) {
            curImg = item.img;
            previewImg = item.img;
            canvasSynced = false;
            if (lastDelivered >= 0 && item.t > lastDelivered) {
              frameDuration = frameDuration * 0.8 + (item.t - lastDelivered) * 0.2;
            }
            lastDelivered = item.t;
            if (!eof && queue.length <= QUEUE_LOW) pumpPlay();
            return item.t;
          }
          if (eof) return null;
        }
        // Final fallback if play()+rvfc was blocked by WebView policy
        curImg = null;
        previewImg = null;
        seekCursor += step;
        if (seekCursor > end) return null;
        if (!el.paused) el.pause();
        el.currentTime = seekCursor;
        await once(el, ['seeked', 'error'], 4000);
        ctx.drawImage(el, 0, 0, w, h);
        canvasSynced = true;
        lastDelivered = seekCursor + vidTimeOffset;
        return lastDelivered;
      },
      read() {
        if (curImg) {
          const out = curImg;
          curImg = null;
          return out;
        }
        return readCanvas();
      },
      syncCanvas,
      dispose() {
        if (rvfcId && typeof vEl.cancelVideoFrameCallback === 'function') {
          try {
            vEl.cancelVideoFrameCallback(rvfcId);
          } catch {
            /* ignore */
          }
        }
        el.removeEventListener('ended', onEnded);
        cleanupVideo();
        wake();
      },
    };
  }

  let t = Math.max(0, startSrc) - step;
  return {
    w,
    h,
    canvas,
    frameDuration: step,
    async next() {
      t += step;
      if (t > end) return null;
      el.currentTime = t;
      await once(el, ['seeked', 'error'], 4000);
      ctx.drawImage(el, 0, 0, w, h);
      return t;
    },
    read: readCanvas,
    dispose: cleanupVideo,
  };
}
