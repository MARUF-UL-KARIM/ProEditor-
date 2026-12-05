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

export async function decodeAudio(blob: Blob): Promise<AudioBuffer | null> {
  try {
    const ab = await blob.arrayBuffer();
    const off = new OfflineAudioContext(2, 1, 48000);
    return await off.decodeAudioData(ab);
  } catch {
    return null;
  }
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

/** Returns the ranges (source seconds) worth keeping between `from` and `to`. */
export function detectSpeechRanges(buf: AudioBuffer, from: number, to: number, minSilence = 0.45, pad = 0.09, sensitivity = 0.07): { s: number; e: number }[] {
  const sr = buf.sampleRate;
  const win = Math.floor(sr * 0.01);
  const i0 = Math.max(0, Math.floor(from * sr));
  const i1 = Math.min(buf.length, Math.floor(to * sr));
  const n = Math.floor((i1 - i0) / win);
  if (n < 4) return [{ s: from, e: to }];
  const rms = new Float32Array(n);
  for (let ch = 0; ch < buf.numberOfChannels; ch++) {
    const d = buf.getChannelData(ch);
    for (let k = 0; k < n; k++) {
      let e = 0;
      const a = i0 + k * win;
      for (let j = a; j < a + win; j++) e += d[j] * d[j];
      rms[k] = Math.max(rms[k], Math.sqrt(e / win));
    }
  }
  const sorted = Float32Array.from(rms).sort();
  const loud = sorted[Math.floor(n * 0.95)];
  if (loud < 1e-4) return [];
  const thr = Math.max(loud * sensitivity, 0.0025);
  const ranges: { s: number; e: number }[] = [];
  let runStart = -1;
  let lastLoud = -1;
  const minWin = minSilence / 0.01;
  for (let k = 0; k < n; k++) {
    if (rms[k] >= thr) {
      if (runStart < 0) runStart = k;
      else if (k - lastLoud > minWin) {
        ranges.push({ s: runStart, e: lastLoud + 1 });
        runStart = k;
      }
      lastLoud = k;
    }
  }
  if (runStart >= 0) ranges.push({ s: runStart, e: lastLoud + 1 });
  return ranges
    .map((r) => ({ s: Math.max(from, from + r.s * 0.01 - pad), e: Math.min(to, from + r.e * 0.01 + pad) }))
    .filter((r) => r.e - r.s > 0.08);
}

/** Detect musical beats / energy onsets (source seconds) between `from` and `to`. */
export function detectBeats(buf: AudioBuffer, from: number, to: number): { beats: number[]; bpm: number } {
  const sr = buf.sampleRate;
  const hop = Math.max(1, Math.floor(sr * 0.02));
  const i0 = Math.max(0, Math.floor(from * sr));
  const i1 = Math.min(buf.length, Math.floor(to * sr));
  const n = Math.floor((i1 - i0) / hop);
  if (n < 12) return { beats: [], bpm: 0 };
  const energy = new Float32Array(n);
  for (let ch = 0; ch < buf.numberOfChannels; ch++) {
    const d = buf.getChannelData(ch);
    for (let k = 0; k < n; k++) {
      let e = 0;
      const a = i0 + k * hop;
      for (let j = a; j < a + hop; j += 2) e += d[j] * d[j];
      energy[k] += Math.sqrt(e / Math.max(1, hop / 2));
    }
  }
  const flux = new Float32Array(n);
  for (let k = 1; k < n; k++) flux[k] = Math.max(0, energy[k] - energy[k - 1]);
  const beats: number[] = [];
  const win = 10;
  let lastBeat = -1;
  for (let k = 2; k < n - 1; k++) {
    let mean = 0;
    let cnt = 0;
    for (let w = Math.max(0, k - win); w <= Math.min(n - 1, k + win); w++) {
      mean += flux[w];
      cnt++;
    }
    mean /= cnt;
    const thr = mean * 1.75 + 0.012;
    if (flux[k] > thr && flux[k] >= flux[k - 1] && flux[k] > flux[k + 1]) {
      const t = from + k * 0.02;
      if (lastBeat < 0 || t - lastBeat >= 0.27) {
        beats.push(t);
        lastBeat = t;
      }
    }
  }
  let bpm = 0;
  if (beats.length >= 3) {
    const diffs: number[] = [];
    for (let i = 1; i < beats.length; i++) {
      const dt = beats[i] - beats[i - 1];
      if (dt >= 0.28 && dt <= 1.5) diffs.push(dt);
    }
    if (diffs.length) {
      diffs.sort((a, b) => a - b);
      const med = diffs[Math.floor(diffs.length / 2)];
      bpm = Math.max(60, Math.min(190, Math.round(60 / med)));
    }
  }
  return { beats, bpm };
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
