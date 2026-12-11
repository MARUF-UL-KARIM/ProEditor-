import { ALL_FORMATS, AudioBufferSink, BlobSource, Input } from 'mediabunny';
import type { Clip, Project, VoiceEffect } from '../types';
import { evalSpeedRamp, integrateSpeedRamp } from './defaults';
import { PEAKS_PER_SEC, runtime } from './runtime';
import { evalKeyframes } from './store';
import { clamp } from './util';

let ctx: AudioContext | null = null;
export function getAudioCtx(): AudioContext {
  if (!ctx) {
    const AC: typeof AudioContext = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    ctx = new AC({ latencyHint: 'interactive' });
  }
  return ctx;
}

async function decodeAudioWithMediabunny(blob: Blob): Promise<AudioBuffer | null> {
  let input: Input | null = null;
  try {
    input = new Input({ formats: ALL_FORMATS, source: new BlobSource(blob) });
    const track = await input.getPrimaryAudioTrack();
    if (!track || !(await track.canDecode())) return null;
    const sink = new AudioBufferSink(track);
    const chunks: { buffer: AudioBuffer; timestamp: number }[] = [];
    let sampleRate = 48000;
    let channels = 1;
    let baseTs: number | null = null;
    let totalFrames = 0;
    const MAX_FRAMES = 48000 * 60 * 90; // Cap stitched buffer at 90 mins to prevent OOM

    for await (const { buffer, timestamp } of sink.buffers()) {
      if (!buffer || buffer.length === 0) continue;
      if (baseTs === null) {
        baseTs = timestamp;
        sampleRate = buffer.sampleRate || 48000;
      }
      channels = Math.max(channels, buffer.numberOfChannels);
      const offset = Math.max(0, Math.round((timestamp - baseTs) * sampleRate));
      const end = offset + buffer.length;
      if (end > MAX_FRAMES) break;
      if (end > totalFrames) totalFrames = end;
      chunks.push({ buffer, timestamp });
    }

    if (!chunks.length || totalFrames <= 0 || baseTs === null) return null;
    const out = new AudioBuffer({ length: totalFrames, numberOfChannels: Math.min(2, channels), sampleRate });
    const outChannels = out.numberOfChannels;
    for (const chunk of chunks) {
      const offset = Math.max(0, Math.round((chunk.timestamp - baseTs) * sampleRate));
      const src = chunk.buffer;
      const copyLen = Math.min(src.length, totalFrames - offset);
      if (copyLen <= 0) continue;
      for (let ch = 0; ch < outChannels; ch++) {
        const srcCh = Math.min(ch, src.numberOfChannels - 1);
        const srcData = src.getChannelData(srcCh);
        const dstData = out.getChannelData(ch);
        if (copyLen === src.length) dstData.set(srcData, offset);
        else dstData.set(srcData.subarray(0, copyLen), offset);
      }
    }
    return out;
  } catch {
    return null;
  } finally {
    input?.dispose();
  }
}

const MPEG1_L1 = [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 0];
const MPEG1_L2 = [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 0];
const MPEG1_L3 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0];
const MPEG2_L1 = [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256, 0];
const MPEG2_L23 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0];
const SR_MPEG1 = [44100, 48000, 32000, 0];
const SR_MPEG2 = [22050, 24000, 16000, 0];
const SR_MPEG25 = [11025, 12000, 8000, 0];

function isKnownNonMpegContainer(b: Uint8Array): boolean {
  if (b.length < 4) return true;
  if (b[0] === 0x1a && b[1] === 0x45 && b[2] === 0xdf && b[3] === 0xa3) return true; // EBML / WebM / MKV
  if (b[0] === 0x4f && b[1] === 0x67 && b[2] === 0x67 && b[3] === 0x53) return true; // OggS
  if (b[0] === 0x66 && b[1] === 0x4c && b[2] === 0x61 && b[3] === 0x43) return true; // fLaC
  if (b[0] === 0x52 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x46) return true; // RIFF (WAV/AVI/WEBP)
  if (b[0] === 0x46 && b[1] === 0x4f && b[2] === 0x52 && b[3] === 0x4d) return true; // FORM (AIFF)
  if (b[0] === 0x63 && b[1] === 0x61 && b[2] === 0x66 && b[3] === 0x66) return true; // caff
  if (b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) return true; // PNG
  if (b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return true; // JPEG
  if (b.length >= 12 && b[4] === 0x66 && b[5] === 0x74 && b[6] === 0x79 && b[7] === 0x70) return true; // MP4 / MOV / M4A ftyp
  return false;
}

function mpegFrameSize(bytes: Uint8Array, i: number): number {
  if (i + 3 >= bytes.length) return 0;
  if (bytes[i] !== 0xff || (bytes[i + 1] & 0xe0) !== 0xe0) return 0;
  const ver = (bytes[i + 1] >> 3) & 3;
  const layer = (bytes[i + 1] >> 1) & 3;
  const bitrateIdx = (bytes[i + 2] >> 4) & 0x0f;
  const srIdx = (bytes[i + 2] >> 2) & 0x03;
  const pad = (bytes[i + 2] >> 1) & 1;
  if (ver === 1 || layer === 0 || bitrateIdx === 0 || bitrateIdx === 0x0f || srIdx === 3) return 0;

  const sr = ver === 3 ? SR_MPEG1[srIdx] : ver === 2 ? SR_MPEG2[srIdx] : SR_MPEG25[srIdx];
  if (!sr) return 0;

  let kbps = 0;
  if (ver === 3) {
    kbps = layer === 3 ? MPEG1_L1[bitrateIdx] : layer === 2 ? MPEG1_L2[bitrateIdx] : MPEG1_L3[bitrateIdx];
  } else {
    kbps = layer === 3 ? MPEG2_L1[bitrateIdx] : MPEG2_L23[bitrateIdx];
  }
  if (!kbps) return 0;

  const bps = kbps * 1000;
  if (layer === 3) return Math.floor((12 * bps) / sr + pad) * 4; // Layer I
  const coef = ver === 3 || layer === 2 ? 144 : 72; // 1152/8=144 (MPEG1 L2/3, MPEG2 L2), 576/8=72 (MPEG2/2.5 L3)
  return Math.floor((coef * bps) / sr) + pad;
}

export function findMpegAudioOffset(bytes: Uint8Array): number {
  if (isKnownNonMpegContainer(bytes)) return -1;
  let start = 0;
  let hasId3 = false;
  // Skip ID3v2 header if present (including unsynced/broken lengths bounded cleanly)
  if (bytes.length >= 10 && bytes[0] === 0x49 && bytes[1] === 0x44 && bytes[2] === 0x33) {
    hasId3 = true;
    const id3Size =
      ((bytes[6] & 0x7f) << 21) |
      ((bytes[7] & 0x7f) << 14) |
      ((bytes[8] & 0x7f) << 7) |
      (bytes[9] & 0x7f);
    const hasFooter = (bytes[5] & 0x10) !== 0;
    const candidate = 10 + id3Size + (hasFooter ? 10 : 0);
    if (candidate > 10 && candidate < bytes.length - 4) start = candidate;
  }
  const scanRange = (from: number): number => {
    const limit = Math.min(bytes.length - 4, from + 65536);
    for (let i = from; i < limit; i++) {
      const len1 = mpegFrameSize(bytes, i);
      if (len1 < 21) continue;
      const nextPos = i + len1;
      if (nextPos + 4 <= bytes.length) {
        const len2 = mpegFrameSize(bytes, nextPos);
        if (len2 >= 21 && ((bytes[i + 1] ^ bytes[nextPos + 1]) & 0xfe) === 0) return i;
      } else if (hasId3 && i === from) {
        return i;
      }
    }
    return -1;
  };
  const found = scanRange(start);
  if (found >= 0) return found;
  if (start > 0) return scanRange(0);
  return -1;
}

function trimMpegTrailingTags(data: Uint8Array): Uint8Array {
  let end = data.length;
  // Trim trailing ID3v1 tag ('TAG' at end - 128)
  if (end >= 128 && data[end - 128] === 0x54 && data[end - 127] === 0x41 && data[end - 126] === 0x47) {
    end -= 128;
  }
  // Trim trailing APEv2 tag ('APETAGEX' footer at end - 32)
  if (
    end >= 32 &&
    data[end - 32] === 0x41 &&
    data[end - 31] === 0x50 &&
    data[end - 30] === 0x45 &&
    data[end - 29] === 0x54 &&
    data[end - 28] === 0x41 &&
    data[end - 27] === 0x47 &&
    data[end - 26] === 0x45 &&
    data[end - 25] === 0x58
  ) {
    const dv = new DataView(data.buffer, data.byteOffset + end - 20, 4);
    const apeSize = dv.getUint32(0, true);
    if (apeSize >= 32 && apeSize + 32 <= end) end -= apeSize + 32;
  }
  return end < data.length ? data.subarray(0, end) : data;
}

async function decodeMp3WithWasm(bytes: Uint8Array): Promise<AudioBuffer | null> {
  const syncOff = findMpegAudioOffset(bytes);
  if (syncOff < 0) return null;

  let decoder: { ready: Promise<void>; decode: (d: Uint8Array) => { channelData: Float32Array[]; samplesDecoded: number; sampleRate: number }; free: () => void } | null = null;
  try {
    const { MPEGDecoder } = await import('mpg123-decoder');
    const dec = new MPEGDecoder({ enableGapless: true });
    decoder = dec;
    await dec.ready;

    const data = trimMpegTrailingTags(syncOff > 0 ? bytes.subarray(syncOff) : bytes);
    if (data.length < 24) return null;

    const CHUNK = 512 * 1024;
    const pieces: Float32Array[][] = [];
    let totalSamples = 0;
    let sampleRate = 44100;
    let channels = 0;

    // mpg123-decoder logs synchronous console.error("mpg123-decoder: -1 MPG123_ERR") on minor junk/sync gaps even when recovery succeeds
    const origErr = console.error;
    console.error = (...args: unknown[]) => {
      if (typeof args[0] === 'string' && args[0].startsWith('mpg123-decoder:')) return;
      origErr.apply(console, args);
    };
    try {
      for (let pos = 0; pos < data.length; pos += CHUNK) {
        const slice = data.subarray(pos, Math.min(data.length, pos + CHUNK));
        const res = dec.decode(slice);
        if (res.samplesDecoded > 0 && res.channelData.length > 0) {
          if (!channels) {
            channels = res.channelData.length;
            sampleRate = res.sampleRate || 44100;
          }
          pieces.push(res.channelData.map((ch) => ch.slice()));
          totalSamples += res.samplesDecoded;
        }
      }
    } finally {
      console.error = origErr;
    }

    if (totalSamples <= 0 || !channels) return null;
    const out = new AudioBuffer({ length: totalSamples, numberOfChannels: Math.min(2, channels), sampleRate });
    const outCh = out.numberOfChannels;
    let writeAt = 0;
    for (const p of pieces) {
      const n = p[0]?.length ?? 0;
      if (!n) continue;
      for (let ch = 0; ch < outCh; ch++) {
        const src = p[Math.min(ch, p.length - 1)];
        out.getChannelData(ch).set(src, writeAt);
      }
      writeAt += n;
    }
    return out;
  } catch {
    return null;
  } finally {
    try {
      decoder?.free();
    } catch {
      /* ignore */
    }
  }
}

export async function decodeAudio(blob: Blob): Promise<AudioBuffer | null> {
  let ab: ArrayBuffer | null = null;
  try {
    ab = await blob.arrayBuffer();
  } catch {
    return null;
  }

  try {
    const off = new OfflineAudioContext(2, 48000, 48000);
    return await off.decodeAudioData(ab.slice(0));
  } catch {
    /* try interactive AudioContext */
  }

  try {
    return await getAudioCtx().decodeAudioData(ab.slice(0));
  } catch {
    /* try stripped MP3 / WASM / mediabunny */
  }

  const u8 = new Uint8Array(ab);
  const mpegOff = findMpegAudioOffset(u8);
  if (mpegOff >= 0) {
    if (mpegOff > 0) {
      try {
        const stripped = ab.slice(mpegOff);
        return await new OfflineAudioContext(2, 48000, 48000).decodeAudioData(stripped);
      } catch {
        /* fall through to WASM MP3 decoder */
      }
    }
    const wasmBuf = await decodeMp3WithWasm(u8);
    if (wasmBuf) return wasmBuf;
  }

  return await decodeAudioWithMediabunny(blob);
}

export function computePeaks(buf: AudioBuffer): Float32Array {
  const win = Math.max(1, Math.floor(buf.sampleRate / PEAKS_PER_SEC));
  const n = Math.ceil(buf.length / win);
  const out = new Float32Array(n);
  for (let ch = 0; ch < buf.numberOfChannels; ch++) {
    const d = buf.getChannelData(ch);
    for (let i = 0; i < n; i++) {
      let m = 0;
      const end = Math.min(d.length, (i + 1) * win);
      for (let j = i * win; j < end; j += 3) {
        const v = d[j] < 0 ? -d[j] : d[j];
        if (v > m) m = v;
      }
      if (m > out[i]) out[i] = m;
    }
  }
  return out;
}

/** Gain that brings speech-level audio to roughly -17 dBFS RMS without clipping. */
export function measureNormGain(buf: AudioBuffer): number {
  const d = buf.getChannelData(0);
  const win = Math.floor(buf.sampleRate * 0.05);
  let sum = 0;
  let count = 0;
  let peak = 0;
  for (let i = 0; i + win <= d.length; i += win) {
    let e = 0;
    for (let j = i; j < i + win; j += 2) {
      const v = d[j];
      e += v * v;
      const a = v < 0 ? -v : v;
      if (a > peak) peak = a;
    }
    const rms = Math.sqrt(e / (win / 2));
    if (rms > 0.006) {
      sum += rms * rms;
      count++;
    }
  }
  if (!count || peak <= 0) return 1;
  const rms = Math.sqrt(sum / count);
  const g = 0.14 / rms;
  return Math.max(0.25, Math.min(g, 0.97 / peak, 8));
}

function enhanceChain(ctx: BaseAudioContext, input: AudioNode): AudioNode {
  const hp = ctx.createBiquadFilter();
  hp.type = 'highpass';
  hp.frequency.value = 85;
  hp.Q.value = 0.7;
  const mud = ctx.createBiquadFilter();
  mud.type = 'peaking';
  mud.frequency.value = 260;
  mud.Q.value = 1;
  mud.gain.value = -2.5;
  const presence = ctx.createBiquadFilter();
  presence.type = 'peaking';
  presence.frequency.value = 3600;
  presence.Q.value = 0.9;
  presence.gain.value = 3.5;
  const air = ctx.createBiquadFilter();
  air.type = 'highshelf';
  air.frequency.value = 9500;
  air.gain.value = 2.5;
  const comp = ctx.createDynamicsCompressor();
  comp.threshold.value = -24;
  comp.knee.value = 14;
  comp.ratio.value = 3.5;
  comp.attack.value = 0.004;
  comp.release.value = 0.2;
  const makeup = ctx.createGain();
  makeup.gain.value = 1.35;
  input.connect(hp).connect(mud).connect(presence).connect(air).connect(comp).connect(makeup);
  return makeup;
}

const revAudioCache = new WeakMap<AudioBuffer, AudioBuffer>();
export function getReversedAudio(buf: AudioBuffer): AudioBuffer {
  const cached = revAudioCache.get(buf);
  if (cached) return cached;
  const out = new AudioBuffer({ length: buf.length, numberOfChannels: buf.numberOfChannels, sampleRate: buf.sampleRate });
  for (let ch = 0; ch < buf.numberOfChannels; ch++) {
    const src = buf.getChannelData(ch);
    const dst = out.getChannelData(ch);
    const n = src.length;
    for (let i = 0; i < n; i++) dst[i] = src[n - 1 - i];
  }
  revAudioCache.set(buf, out);
  return out;
}

function makeDistortionCurve(amount: number): Float32Array<ArrayBuffer> {
  const n = 256;
  const curve = new Float32Array(new ArrayBuffer(n * 4));
  for (let i = 0; i < n; i++) {
    const x = (i * 2) / n - 1;
    curve[i] = ((3 + amount) * x * 20 * (Math.PI / 180)) / (Math.PI + amount * Math.abs(x));
  }
  return curve;
}

function applyVoiceEffect(ctx: BaseAudioContext, input: AudioNode, effect: VoiceEffect | undefined, when: number): { out: AudioNode; stopNodes: AudioScheduledSourceNode[] } {
  if (!effect || effect === 'none') return { out: input, stopNodes: [] };
  const stopNodes: AudioScheduledSourceNode[] = [];
  if (effect === 'deep') {
    const low = ctx.createBiquadFilter();
    low.type = 'lowshelf';
    low.frequency.value = 190;
    low.gain.value = 9;
    const mid = ctx.createBiquadFilter();
    mid.type = 'peaking';
    mid.frequency.value = 1400;
    mid.gain.value = -5;
    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.value = 2300;
    input.connect(low).connect(mid).connect(lp);
    return { out: lp, stopNodes };
  }
  if (effect === 'bright') {
    const hp = ctx.createBiquadFilter();
    hp.type = 'highpass';
    hp.frequency.value = 220;
    const pres = ctx.createBiquadFilter();
    pres.type = 'peaking';
    pres.frequency.value = 3400;
    pres.gain.value = 7;
    const hs = ctx.createBiquadFilter();
    hs.type = 'highshelf';
    hs.frequency.value = 6000;
    hs.gain.value = 6;
    input.connect(hp).connect(pres).connect(hs);
    return { out: hs, stopNodes };
  }
  if (effect === 'robot') {
    const mod = ctx.createGain();
    mod.gain.value = 0.55;
    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.value = 54;
    const depth = ctx.createGain();
    depth.gain.value = 0.45;
    osc.connect(depth).connect(mod.gain);
    osc.start(when);
    stopNodes.push(osc);
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.value = 1150;
    bp.Q.value = 1.6;
    const g = ctx.createGain();
    g.gain.value = 1.5;
    input.connect(mod).connect(bp).connect(g);
    return { out: g, stopNodes };
  }
  if (effect === 'phone') {
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.value = 1200;
    bp.Q.value = 1.3;
    const ws = ctx.createWaveShaper();
    ws.curve = makeDistortionCurve(28);
    const g = ctx.createGain();
    g.gain.value = 1.35;
    input.connect(bp).connect(ws).connect(g);
    return { out: g, stopNodes };
  }
  if (effect === 'megaphone') {
    const hp = ctx.createBiquadFilter();
    hp.type = 'highpass';
    hp.frequency.value = 520;
    const peak = ctx.createBiquadFilter();
    peak.type = 'peaking';
    peak.frequency.value = 1950;
    peak.Q.value = 1.4;
    peak.gain.value = 8;
    const ws = ctx.createWaveShaper();
    ws.curve = makeDistortionCurve(55);
    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.value = 3800;
    input.connect(hp).connect(peak).connect(ws).connect(lp);
    return { out: lp, stopNodes };
  }
  if (effect === 'echo') {
    const dry = ctx.createGain();
    dry.gain.value = 0.85;
    const delay = ctx.createDelay(1.0);
    delay.delayTime.value = 0.24;
    const fb = ctx.createGain();
    fb.gain.value = 0.42;
    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.value = 2600;
    const wet = ctx.createGain();
    wet.gain.value = 0.52;
    const sum = ctx.createGain();
    input.connect(dry).connect(sum);
    input.connect(delay);
    delay.connect(lp).connect(fb).connect(delay);
    lp.connect(wet).connect(sum);
    return { out: sum, stopNodes };
  }
  // underwater
  const lp = ctx.createBiquadFilter();
  lp.type = 'lowpass';
  lp.frequency.value = 420;
  lp.Q.value = 2.8;
  const lfo = ctx.createOscillator();
  lfo.frequency.value = 0.85;
  const lfoGain = ctx.createGain();
  lfoGain.gain.value = 130;
  lfo.connect(lfoGain).connect(lp.frequency);
  lfo.start(when);
  stopNodes.push(lfo);
  input.connect(lp);
  return { out: lp, stopNodes };
}

/** Build the Web Audio graph for the timeline from `from` seconds. Used for live playback and offline export alike. */
export function scheduleAudio(ctx: BaseAudioContext, project: Project, dest: AudioNode, from: number, ctxStart: number, filter?: (c: Clip) => boolean): AudioScheduledSourceNode[] {
  const nodes: AudioScheduledSourceNode[] = [];
  const muted = new Set(project.tracks.filter((t) => t.muted).map((t) => t.id));
  const audioSoloIds = new Set(project.tracks.filter((t) => t.kind === 'audio' && !t.muted && t.solo).map((t) => t.id));
  const videoSoloIds = new Set(project.tracks.filter((t) => t.kind === 'video' && !t.hidden && t.solo).map((t) => t.id));
  for (const c of project.clips) {
    if (c.type !== 'video' && c.type !== 'audio') continue;
    if (c.muted || muted.has(c.trackId)) continue;
    if (c.type === 'audio' && audioSoloIds.size > 0 && !audioSoloIds.has(c.trackId)) continue;
    if (c.type === 'video' && videoSoloIds.size > 0 && !videoSoloIds.has(c.trackId)) continue;
    const hasVolKf = (c.keyframes.volume?.length ?? 0) > 0;
    if (!hasVolKf && c.volume <= 0) continue;
    if (filter && !filter(c)) continue;
    if (c.start + c.duration <= from + 1e-3) continue;
    const rt = c.assetId ? runtime.get(c.assetId) : undefined;
    const rawBuf = c.denoise && rt?.denoised ? rt.denoised : rt?.audio;
    if (!rawBuf) continue;
    const buffer = c.reversed ? getReversedAudio(rawBuf) : rawBuf;
    const off = Math.max(0, from - c.start);
    const u0 = c.duration > 0 ? clamp(off / c.duration, 0, 1) : 0;
    const prog0 = integrateSpeedRamp(c.speedRamp, u0);
    const span = c.duration * c.speed;
    const srcOffset = c.reversed
      ? Math.max(0, buffer.duration - (c.inPoint + (1 - prog0) * span))
      : c.inPoint + prog0 * span;
    if (srcOffset >= buffer.duration - 0.005) continue;
    const playSpan = Math.max(0.01, (1 - prog0) * span);
    const when = ctxStart + Math.max(0, c.start - from);
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    if (c.speedRamp && c.speedRamp !== 'none') {
      const rate0 = Math.max(0.1, c.speed * evalSpeedRamp(c.speedRamp, u0));
      src.playbackRate.setValueAtTime(rate0, when);
      const steps = 14;
      for (let i = 1; i <= steps; i++) {
        const u = u0 + ((1 - u0) * i) / steps;
        const lt = u * c.duration;
        const rate = Math.max(0.1, c.speed * evalSpeedRamp(c.speedRamp, u));
        src.playbackRate.linearRampToValueAtTime(rate, when + (lt - off));
      }
    } else {
      src.playbackRate.value = c.speed;
    }

    let node: AudioNode = src;
    if (c.enhance) node = enhanceChain(ctx, node);
    const vfx = applyVoiceEffect(ctx, node, c.voiceEffect, when);
    node = vfx.out;
    nodes.push(...vfx.stopNodes);

    if (c.pan && Math.abs(c.pan) > 0.005 && 'createStereoPanner' in ctx) {
      const panner = ctx.createStereoPanner();
      panner.pan.value = clamp(c.pan, -1, 1);
      node.connect(panner);
      node = panner;
    }

    const g = ctx.createGain();
    const norm = c.normalize ? (rt?.normGain ?? 1) : 1;
    const gainAt = (lt: number) => {
      let v = Math.max(0, evalKeyframes(c.keyframes.volume, lt, c.volume)) * norm;
      if (c.fadeIn > 0 && lt < c.fadeIn) v *= Math.max(0, lt / c.fadeIn);
      if (c.fadeOut > 0 && lt > c.duration - c.fadeOut) v *= Math.max(0, (c.duration - lt) / c.fadeOut);
      return v;
    };
    g.gain.setValueAtTime(gainAt(off), when);
    const rawPts = [c.fadeIn, c.duration - c.fadeOut, c.duration, ...(c.keyframes.volume ?? []).map((k) => k.t)];
    if (hasVolKf) {
      const nSample = 12;
      for (let i = 1; i < nSample; i++) rawPts.push(off + ((c.duration - off) * i) / nSample);
    }
    const pts = [...new Set(rawPts)].filter((p) => p > off + 1e-3 && p <= c.duration + 1e-3).sort((a, b) => a - b);
    for (const p of pts) g.gain.linearRampToValueAtTime(gainAt(p), when + (p - off));
    node.connect(g);
    g.connect(dest);
    src.start(when, srcOffset, playSpan);
    nodes.push(src);
  }
  return nodes;
}

export async function renderMix(project: Project, duration: number, sampleRate: number, channels: number, filter?: (c: Clip) => boolean): Promise<AudioBuffer> {
  const off = new OfflineAudioContext(channels, Math.max(1, Math.ceil(duration * sampleRate)), sampleRate);
  scheduleAudio(off, project, off.destination, 0, 0, filter);
  return off.startRendering();
}

let denoiseWorker: Worker | null = null;
let denoiseSeq = 0;

export function ensureDenoised(assetId: string, onDone?: () => void): Promise<void> {
  const rt = runtime.get(assetId);
  if (!rt || !rt.audio) return Promise.resolve();
  if (rt.denoised) return Promise.resolve();
  if (rt.denoising) return rt.denoising;
  const src = rt.audio;
  rt.denoising = new Promise<void>((resolve, reject) => {
    if (!denoiseWorker) denoiseWorker = new Worker(new URL('../workers/denoise.worker.ts', import.meta.url), { type: 'module' });
    const id = ++denoiseSeq;
    const channels: Float32Array[] = [];
    for (let i = 0; i < src.numberOfChannels; i++) channels.push(src.getChannelData(i).slice());
    const handler = (e: MessageEvent) => {
      if (e.data.id !== id) return;
      denoiseWorker!.removeEventListener('message', handler);
      if (e.data.error) {
        rt.denoising = undefined;
        reject(new Error(e.data.error));
        return;
      }
      const out = new AudioBuffer({ length: src.length, numberOfChannels: src.numberOfChannels, sampleRate: src.sampleRate });
      (e.data.channels as Float32Array[]).forEach((c, i) => out.copyToChannel(c as Float32Array<ArrayBuffer>, i));
      rt.denoised = out;
      rt.denoising = undefined;
      onDone?.();
      resolve();
    };
    denoiseWorker.addEventListener('message', handler);
    denoiseWorker.postMessage({ id, channels, sampleRate: src.sampleRate }, channels.map((c) => c.buffer));
  });
  return rt.denoising;
}

export interface SilenceAnalysisOptions {
  minSilence?: number;
  pad?: number;
  sensitivity?: number;
  thresholdDb?: number;
}

export interface SilenceAnalysis {
  keep: { s: number; e: number }[];
  silences: { s: number; e: number; dur: number }[];
  keptSec: number;
  removedSec: number;
  totalSec: number;
}

/** Analyse speech vs silent regions (source seconds) between `from` and `to`. */
export function analyzeSilences(buf: AudioBuffer, from: number, to: number, opts: SilenceAnalysisOptions = {}): SilenceAnalysis {
  const minSilence = clamp(opts.minSilence ?? 0.45, 0.08, 15);
  const pad = clamp(opts.pad ?? 0.08, 0, 0.5);
  const sensitivity = clamp(opts.sensitivity ?? 0.07, 0.005, 0.5);
  const sr = buf.sampleRate;
  const stepSec = 0.01;
  const win = Math.max(1, Math.floor(sr * stepSec));
  const i0 = Math.max(0, Math.floor(from * sr));
  const i1 = Math.min(buf.length, Math.floor(to * sr));
  const totalSec = Math.max(0, (i1 - i0) / sr);
  const n = Math.floor((i1 - i0) / win);
  if (n < 4) {
    return { keep: [{ s: from, e: to }], silences: [], keptSec: totalSec, removedSec: 0, totalSec };
  }

  const rms = new Float32Array(n);
  for (let ch = 0; ch < buf.numberOfChannels; ch++) {
    const d = buf.getChannelData(ch);
    for (let k = 0; k < n; k++) {
      let e = 0;
      const a = i0 + k * win;
      for (let j = a; j < a + win; j++) e += d[j] * d[j];
      const v = Math.sqrt(e / win);
      if (v > rms[k]) rms[k] = v;
    }
  }

  const sorted = Float32Array.from(rms).sort();
  const loud = sorted[Math.floor(n * 0.95)];
  const dbFloor = opts.thresholdDb !== undefined ? Math.pow(10, clamp(opts.thresholdDb, -70, -6) / 20) : 0.0022;
  if (loud < 1e-4 && dbFloor > 1e-4) {
    return {
      keep: [],
      silences: totalSec >= minSilence ? [{ s: from, e: to, dur: totalSec }] : [],
      keptSec: 0,
      removedSec: totalSec,
      totalSec,
    };
  }
  const thr = opts.thresholdDb !== undefined ? Math.max(dbFloor, loud * sensitivity * 0.45) : Math.max(loud * sensitivity, dbFloor);

  const rawKeep: { s: number; e: number }[] = [];
  let runStart = -1;
  let lastLoud = -1;
  const minWin = minSilence / stepSec;
  for (let k = 0; k < n; k++) {
    if (rms[k] >= thr) {
      if (runStart < 0) runStart = k;
      else if (k - lastLoud > minWin) {
        rawKeep.push({ s: runStart, e: lastLoud + 1 });
        runStart = k;
      }
      lastLoud = k;
    }
  }
  if (runStart >= 0) rawKeep.push({ s: runStart, e: lastLoud + 1 });

  if (!rawKeep.length) {
    return {
      keep: [],
      silences: totalSec >= minSilence ? [{ s: from, e: to, dur: totalSec }] : [],
      keptSec: 0,
      removedSec: totalSec,
      totalSec,
    };
  }

  // Keep edge segments if leading/trailing silence is shorter than minSilence
  if (rawKeep[0].s * stepSec < minSilence) rawKeep[0].s = 0;
  const tailSilence = (n - rawKeep[rawKeep.length - 1].e) * stepSec;
  if (tailSilence < minSilence) rawKeep[rawKeep.length - 1].e = n;

  // Apply padding & merge any newly touching intervals
  const padded = rawKeep
    .map((r) => ({ s: Math.max(from, from + r.s * stepSec - pad), e: Math.min(to, from + r.e * stepSec + pad) }))
    .filter((r) => r.e - r.s > 0.06);

  const keep: { s: number; e: number }[] = [];
  for (const r of padded) {
    const prev = keep[keep.length - 1];
    if (prev && r.s - prev.e < Math.min(0.08, minSilence * 0.5)) prev.e = Math.max(prev.e, r.e);
    else keep.push({ ...r });
  }

  const silences: { s: number; e: number; dur: number }[] = [];
  let cursor = from;
  for (const r of keep) {
    if (r.s - cursor > 0.04) silences.push({ s: cursor, e: r.s, dur: r.s - cursor });
    cursor = Math.max(cursor, r.e);
  }
  if (to - cursor > 0.04) silences.push({ s: cursor, e: to, dur: to - cursor });

  const keptSec = keep.reduce((m, r) => m + (r.e - r.s), 0);
  return {
    keep,
    silences,
    keptSec,
    removedSec: Math.max(0, totalSec - keptSec),
    totalSec,
  };
}

/** Returns the ranges (source seconds) worth keeping between `from` and `to`. */
export function detectSpeechRanges(buf: AudioBuffer, from: number, to: number, minSilence = 0.45, pad = 0.09, sensitivity = 0.07): { s: number; e: number }[] {
  return analyzeSilences(buf, from, to, { minSilence, pad, sensitivity }).keep;
}

export interface BeatPoint {
  t: number;
  strength: number;
  downbeat: boolean;
}

export interface BeatDetectionResult {
  beats: number[];
  points: BeatPoint[];
  bpm: number;
}

/** Multi-band tempo-tracked musical beat & downbeat detector (source seconds) between `from` and `to`. */
export function detectBeats(buf: AudioBuffer, from: number, to: number, sensitivity = 60): BeatDetectionResult {
  const sr = buf.sampleRate;
  const hopSec = 0.01;
  const hop = Math.max(1, Math.floor(sr * hopSec));
  const i0 = Math.max(0, Math.floor(from * sr));
  const i1 = Math.min(buf.length, Math.floor(to * sr));
  const n = Math.floor((i1 - i0) / hop);
  if (n < 30) return { beats: [], points: [], bpm: 0 };

  const lowE = new Float32Array(n);
  const highE = new Float32Array(n);
  const chCount = buf.numberOfChannels;
  const chData: Float32Array[] = [];
  for (let c = 0; c < chCount; c++) chData.push(buf.getChannelData(c));

  // Single-pole IIR split at ~180 Hz to separate kick/bass from snare/hi-hat transients
  const alpha = 1 - Math.exp((-2 * Math.PI * 180) / sr);
  let lp = 0;
  let globalPeak = 0;
  for (let k = 0; k < n; k++) {
    let el = 0;
    let eh = 0;
    const base = i0 + k * hop;
    const stride = sr > 32000 ? 2 : 1;
    let cnt = 0;
    for (let j = base; j < base + hop; j += stride) {
      let x = 0;
      for (let c = 0; c < chCount; c++) x += chData[c][j];
      x /= chCount;
      lp += alpha * (x - lp);
      const hp = x - lp;
      el += lp * lp;
      eh += hp * hp;
      cnt++;
    }
    const rl = Math.sqrt(el / Math.max(1, cnt));
    const rh = Math.sqrt(eh / Math.max(1, cnt));
    if (rl + rh > globalPeak) globalPeak = rl + rh;
    lowE[k] = Math.log1p(14 * rl);
    highE[k] = Math.log1p(14 * rh);
  }
  if (globalPeak < 1e-4) return { beats: [], points: [], bpm: 0 };

  const flux = new Float32Array(n);
  for (let k = 1; k < n; k++) {
    const dl = Math.max(0, lowE[k] - lowE[k - 1]);
    const dh = Math.max(0, highE[k] - highE[k - 1]);
    flux[k] = 0.64 * dl + 0.36 * dh;
  }

  // Adaptive local-mean-subtracted onset detection function
  const odf = new Float32Array(n);
  const halfW = 14;
  for (let k = 0; k < n; k++) {
    let sum = 0;
    let cnt = 0;
    const a = Math.max(0, k - halfW);
    const b = Math.min(n - 1, k + halfW);
    for (let j = a; j <= b; j++) {
      sum += flux[j];
      cnt++;
    }
    odf[k] = Math.max(0, flux[k] - (sum / cnt) * 1.05);
  }

  const odfSorted = Float32Array.from(odf).sort();
  const odfRef = Math.max(1e-4, odfSorted[Math.floor(n * 0.94)]);
  for (let k = 0; k < n; k++) odf[k] = Math.min(3, odf[k] / odfRef);

  // Estimate dominant beat period (64..185 BPM -> 32..94 frames at 100 Hz)
  const minLag = 32;
  const maxLag = Math.min(94, Math.floor(n / 3));
  let bestLag = 50; // 120 BPM default
  if (maxLag > minLag) {
    const ac = new Float32Array(maxLag * 2 + 2);
    const maxCheck = Math.min(n - 1, maxLag * 2);
    for (let lag = Math.floor(minLag / 2); lag <= maxCheck; lag++) {
      let s = 0;
      const lim = n - lag;
      for (let i = 0; i < lim; i++) s += odf[i] * odf[i + lag];
      ac[lag] = s / Math.max(1, lim);
    }
    let bestScore = -1;
    for (let lag = minLag; lag <= maxLag; lag++) {
      const bpmCand = 6000 / lag;
      // Gentle tempo prior peaking around 118 BPM to resolve half/double-time ambiguity
      const prior = Math.exp(-0.5 * Math.pow(Math.log2(bpmCand / 118) / 0.55, 2));
      const comb = ac[lag] + 0.48 * (ac[lag * 2] ?? 0) + 0.32 * (ac[Math.round(lag / 2)] ?? 0);
      const score = comb * (0.7 + 0.3 * prior);
      if (score > bestScore) {
        bestScore = score;
        bestLag = lag;
      }
    }
  }
  const bpm = Math.max(60, Math.min(190, Math.round(6000 / bestLag)));

  // Dynamic-programming tempo-guided beat tracking (Ellis style)
  const dp = new Float32Array(n);
  const back = new Int32Array(n).fill(-1);
  const sensNorm = clamp(sensitivity, 5, 100) / 100;
  const tightness = 3.2 - sensNorm * 1.4; // higher sensitivity lets tracker adapt faster to syncopation
  const loStep = Math.max(18, Math.round(bestLag * 0.58));
  const hiStep = Math.min(n - 1, Math.round(bestLag * 1.55));
  for (let k = 0; k < n; k++) {
    let bestPrev = -1;
    let bestVal = odf[k];
    const dMin = Math.min(k, hiStep);
    for (let d = loStep; d <= dMin; d++) {
      const p = k - d;
      const pen = tightness * Math.pow(Math.log(d / bestLag), 2);
      const val = odf[k] + dp[p] - pen;
      if (val > bestVal) {
        bestVal = val;
        bestPrev = p;
      }
    }
    dp[k] = bestVal;
    back[k] = bestPrev;
  }

  let cur = n - 1;
  let bestEnd = dp[cur];
  for (let k = Math.max(0, n - Math.round(bestLag * 1.4)); k < n; k++) {
    if (dp[k] > bestEnd) {
      bestEnd = dp[k];
      cur = k;
    }
  }

  const gridIdx: number[] = [];
  while (cur >= 0) {
    gridIdx.push(cur);
    cur = back[cur];
  }
  gridIdx.reverse();

  // Snap each tracked beat to sharpest nearby transient peak (±40ms) and discard silent regions
  const minOnset = 0.08 + (1 - sensNorm) * 0.28;
  const snapped: { idx: number; str: number }[] = [];
  for (const g of gridIdx) {
    let peakI = g;
    let peakV = odf[g];
    for (let k = Math.max(1, g - 4); k <= Math.min(n - 2, g + 4); k++) {
      if (odf[k] > peakV) {
        peakV = odf[k];
        peakI = k;
      }
    }
    const energyHere = lowE[peakI] + highE[peakI];
    if (energyHere < 0.025) continue;
    // If very weak and low sensitivity, skip quiet gaps; otherwise keep grid beat if audible
    if (peakV < minOnset * 0.35 && sensNorm < 0.5) continue;
    if (!snapped.length || peakI - snapped[snapped.length - 1].idx >= 18) {
      snapped.push({ idx: peakI, str: peakV });
    }
  }

  // At high sensitivity (>65%), also inject strong off-beat snare/kick transients missed by the main pulse
  if (sensNorm > 0.65) {
    const extraThr = 1.45 - (sensNorm - 0.65) * 1.5;
    for (let k = 2; k < n - 2; k++) {
      if (odf[k] > extraThr && odf[k] >= odf[k - 1] && odf[k] > odf[k + 1]) {
        if (!snapped.some((s) => Math.abs(s.idx - k) < 16)) snapped.push({ idx: k, str: odf[k] });
      }
    }
    snapped.sort((a, b) => a.idx - b.idx);
  }

  if (!snapped.length) return { beats: [], points: [], bpm };

  // Identify 4/4 downbeat phase from low-end + onset accent sum
  const phaseScore = [0, 0, 0, 0];
  for (let i = 0; i < snapped.length; i++) {
    const idx = snapped[i].idx;
    phaseScore[i % 4] += snapped[i].str * 0.7 + lowE[idx] * 0.6;
  }
  let downPhase = 0;
  for (let p = 1; p < 4; p++) if (phaseScore[p] > phaseScore[downPhase]) downPhase = p;

  const strMax = Math.max(0.2, ...snapped.map((s) => s.str));
  const points: BeatPoint[] = snapped.map((s, i) => ({
    t: Number((from + s.idx * hopSec).toFixed(3)),
    strength: clamp(s.str / strMax, 0.1, 1),
    downbeat: i % 4 === downPhase,
  }));

  return {
    beats: points.map((p) => p.t),
    points,
    bpm,
  };
}

export function encodeWav(channels: Float32Array[], sampleRate: number): Blob {
  const n = channels[0].length;
  const nc = channels.length;
  const buf = new ArrayBuffer(44 + n * nc * 2);
  const v = new DataView(buf);
  const str = (o: number, s: string) => {
    for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i));
  };
  str(0, 'RIFF');
  v.setUint32(4, 36 + n * nc * 2, true);
  str(8, 'WAVE');
  str(12, 'fmt ');
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, nc, true);
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * nc * 2, true);
  v.setUint16(32, nc * 2, true);
  v.setUint16(34, 16, true);
  str(36, 'data');
  v.setUint32(40, n * nc * 2, true);
  let o = 44;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < nc; c++) {
      const s = Math.max(-1, Math.min(1, channels[c][i]));
      v.setInt16(o, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      o += 2;
    }
  }
  return new Blob([buf], { type: 'audio/wav' });
}
