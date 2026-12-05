import type { Clip, Word } from '../types';
import { callAI } from './ai';
import { encodeWav, renderMix } from './audio';
import { CAPTION_STYLES, DEFAULT_STYLE, WHISPER_MODELS, whisperRepoFor } from './defaults';
import { findFontEntry } from './fonts';
import { importFile } from './media';
import { getState, projectDuration } from './store';

export interface Caption {
  start: number;
  end: number;
  text: string;
  words?: Word[];
}

export function groupWords(words: Word[], maxWords: number, maxChars = 30): Caption[] {
  const caps: Caption[] = [];
  let cur: Word[] = [];
  const flush = () => {
    if (!cur.length) return;
    const s = cur[0].start;
    const e = Math.max(cur[cur.length - 1].end, s + 0.2);
    caps.push({ start: s, end: e, text: cur.map((w) => w.text).join(' '), words: cur });
    cur = [];
  };
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    if (!w.text || !Number.isFinite(w.start) || !Number.isFinite(w.end)) continue;
    const chars = cur.reduce((m, x) => m + x.text.length + 1, 0) + w.text.length;
    if (cur.length && (cur.length >= maxWords || (chars > maxChars && maxWords > 1) || w.start - cur[cur.length - 1].end > 0.55)) flush();
    cur.push(w);
    if (/[.!?।。！？]$/.test(w.text) && cur.length >= Math.min(2, maxWords)) flush();
  }
  flush();
  // let captions linger slightly, but never overlap the next one
  for (let i = 0; i < caps.length; i++) {
    const next = caps[i + 1];
    caps[i].end = next ? Math.max(caps[i].start + 0.12, Math.min(caps[i].end + 0.12, next.start)) : caps[i].end + 0.2;
  }
  return caps;
}

export function captionBase(styleId: string, fontFamily?: string): Partial<Clip> {
  const preset = CAPTION_STYLES.find((s) => s.id === styleId) ?? CAPTION_STYLES[0];
  const p = getState().project;
  const portrait = p.height > p.width;
  const k = Math.min(p.width, p.height) / 1080;
  const style = { ...DEFAULT_STYLE, ...preset.style };
  if (fontFamily && fontFamily !== 'default') {
    style.fontFamily = fontFamily;
    const entry = findFontEntry(fontFamily);
    if (entry && !entry.weights.includes(style.weight)) {
      style.weight = entry.weights.slice(-1)[0] ?? 400;
    }
  }
  style.fontSize = Math.round(style.fontSize * k * (portrait ? 1 : 0.8));
  return { y: portrait ? 0.24 : 0.36, animDur: 0.16, ...preset.clip, style };
}

const MEMORY_ERR_RE =
  /^\s*-?(?:\d{4,}|0x[0-9a-f]+)\s*$|abort|oom|out of memory|memory|wasm|sharedarraybuffer|bad_alloc|failed to allocate|allocate a buffer|allocation failed|can't create a session|cannot create a session|session already started|session.*fail|rangeerror|offset is out of bounds|unreachable|table index|function signature|invalid index|error_code:\s*[1-9]|c\+\+|exception/i;
const NETWORK_ERR_RE = /failed to fetch|networkerror|load failed|err_internet|network|timeout|aborted|http\s*[45]\d\d/i;
const QUOTA_ERR_RE = /quota|storage|cache.*full/i;

let smallOomThisSession = false;

function isMemoryFailure(err: unknown): boolean {
  if (typeof err === 'number') return true;
  const msg = err instanceof Error ? err.message : String(err);
  return !!(err as { fatalWasm?: boolean })?.fatalWasm || MEMORY_ERR_RE.test(msg);
}

function toFriendlyAIError(err: unknown, mode: 'speech' | 'voice'): Error {
  const msg = (err instanceof Error ? err.message : String(err)).trim();
  if (isMemoryFailure(err)) {
    return new Error(
      mode === 'speech'
        ? 'Not enough free phone memory for this speech model. Try closing extra browser tabs and running again.'
        : 'Not enough free phone memory to generate voice right now. Try closing extra browser tabs or using a shorter script.',
    );
  }
  if (QUOTA_ERR_RE.test(msg)) {
    return new Error('Phone browser storage is full — free a little space to download the offline model.');
  }
  if (NETWORK_ERR_RE.test(msg)) {
    return new Error('Could not download the model. Check your internet connection and try again.');
  }
  if (/protobuf|wire type|invalid model|corrupt/i.test(msg)) {
    return new Error('Model download was interrupted or incomplete. Please try again on a steady connection.');
  }
  // Never leak raw numbers, pointers, hex codes, or technical runtime errors to the UI.
  if (err instanceof Error && msg.length > 0 && msg.length < 180 && /[a-z]{3,}/i.test(msg) && !/^\s*[\d\s\-.,:x]+\s*$/i.test(msg) && !/ort|onnx|wasm|emscripten|assertions|exception|error_code/i.test(msg)) {
    return err;
  }
  return new Error(mode === 'speech' ? 'Could not recognize speech on this device. Please try again.' : 'Could not generate voice on this device. Please try again.');
}

function downsampleMono(src: Float32Array, srcRate: number, targetRate: number): Float32Array {
  if (srcRate === targetRate || src.length === 0) return src.slice();
  const ratio = srcRate / targetRate;
  const outLen = Math.max(1, Math.floor(src.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(src.length - 1, i0 + 1);
    const f = pos - i0;
    out[i] = src[i0] + (src[i1] - src[i0]) * f;
  }
  return out;
}

export interface AutoCaptionOptions {
  model: (typeof WHISPER_MODELS)[number]['id'];
  language: string;
  scope: 'timeline' | 'selection';
  maxWords: number;
  style: string;
  fontFamily?: string;
  replace: boolean;
}

export async function autoCaption(o: AutoCaptionOptions): Promise<number> {
  const st = getState();
  const project = st.project;
  const duration = projectDuration(project);
  const sel = new Set(st.selection);
  const filter = o.scope === 'selection' && sel.size ? (c: Clip) => sel.has(c.id) : undefined;
  if (duration <= 0) throw new Error('Add a clip with speech first.');
  st.setJob('captions', 'Mixing audio…', null);
  try {
    let mix: AudioBuffer;
    try {
      mix = await renderMix(project, duration, 16000, 1, filter);
    } catch {
      // Older Android 8.1 WebAudio engines occasionally reject 16 kHz OfflineAudioContext; mix at 48 kHz and resample cleanly.
      mix = await renderMix(project, duration, 48000, 1, filter);
    }
    const audio = downsampleMono(mix.getChannelData(0), mix.sampleRate, 16000);
    let peak = 0;
    for (let i = 0; i < audio.length; i += 16) peak = Math.max(peak, Math.abs(audio[i]));
    if (peak < 0.003) throw new Error('No audible speech found on the timeline. If your clip was just imported, give its audio a moment to finish loading.');
    if (peak < 0.5) for (let i = 0; i < audio.length; i++) audio[i] *= 0.7 / peak;

    const runModel = async (modelId: AutoCaptionOptions['model']) => {
      const repo = whisperRepoFor(modelId, o.language);
      // Always transfer a fresh copy so `audio` is never detached if we need a lower-RAM fallback.
      const copy = audio.slice();
      return callAI<{ words: Word[]; wordLevel: boolean }>('transcribe', { audio: copy, repo, language: o.language }, (p) => getState().setJob('captions', p.stage, p.progress), [copy.buffer]);
    };

    const chain: AutoCaptionOptions['model'][] =
      o.model === 'small' ? (smallOomThisSession ? ['base', 'tiny'] : ['small', 'base', 'tiny']) : o.model === 'base' ? ['base', 'tiny'] : ['tiny'];
    let res: { words: Word[]; wordLevel: boolean } | null = null;
    let usedModel: AutoCaptionOptions['model'] = chain[0];
    for (let i = 0; i < chain.length; i++) {
      const m = chain[i];
      try {
        res = await runModel(m);
        usedModel = m;
        break;
      } catch (err) {
        if (isMemoryFailure(err) && i + 1 < chain.length) {
          if (m === 'small') smallOomThisSession = true;
          const next = chain[i + 1];
          const label = next === 'base' ? 'Balanced' : 'Fast';
          getState().setJob('captions', `Phone memory tight — switching to ${label} model…`, null);
          // Give Android Chrome time to reclaim the terminated worker's WASM linear memory before spawning the fallback worker.
          await new Promise((r) => setTimeout(r, 320));
          continue;
        }
        throw toFriendlyAIError(err, 'speech');
      }
    }

    if (usedModel !== o.model) {
      const chosen = usedModel === 'base' ? 'Balanced (77 MB)' : 'Fast (41 MB)';
      getState().toast(`Phone memory was tight for the larger model — used ${chosen} instead`, 'info');
    }
    if (!res?.words.length) throw new Error('No speech was recognised.');
    const caps = groupWords(res.words, o.maxWords);
    if (!caps.length) throw new Error('No speech was recognised.');
    return getState().addCaptions(caps, captionBase(o.style, o.fontFamily), o.replace);
  } finally {
    getState().clearJob('captions');
  }
}

export async function textToSpeech(text: string, voice: string, speed: number, withCaptions: string | null): Promise<void> {
  const st = getState();
  st.setJob('tts', 'Preparing voice…', null);
  try {
    let res: { audio: Float32Array; sampleRate: number; marks: { text: string; start: number; end: number }[] };
    try {
      res = await callAI<typeof res>('tts', { text, voice, speed }, (p) => getState().setJob('tts', p.stage, p.progress));
    } catch (err) {
      throw toFriendlyAIError(err, 'voice');
    }
    if (!res.audio?.length) throw new Error('Could not generate voice audio.');
    const wav = encodeWav([res.audio], res.sampleRate);
    const label = text.trim().split(/\s+/).slice(0, 4).join(' ').slice(0, 28);
    const asset = await importFile(wav, `Voice — ${label}.wav`);
    if (!asset) throw new Error('Could not add generated audio');
    const at = getState().time;
    getState().addClipFromAsset(asset.id, { at });
    if (withCaptions) {
      // split each spoken sentence into evenly-timed words so captions can highlight along
      const words: Word[] = [];
      for (const m of res.marks) {
        const parts = m.text.split(/\s+/).filter(Boolean);
        const total = parts.reduce((n, w) => n + w.length + 1, 0);
        if (!parts.length || total <= 0) continue;
        let acc = 0;
        for (const w of parts) {
          const a = m.start + ((m.end - m.start) * acc) / total;
          acc += w.length + 1;
          words.push({ text: w, start: at + a, end: at + m.start + ((m.end - m.start) * acc) / total });
        }
      }
      const caps = groupWords(words, 4);
      if (caps.length) getState().addCaptions(caps, captionBase(withCaptions), false);
    }
  } finally {
    getState().clearJob('tts');
  }
}

// ── SRT ──
const srtTime = (t: number) => {
  const ms = Math.round(t * 1000);
  const h = Math.floor(ms / 3600000);
  const m = Math.floor((ms % 3600000) / 60000);
  const s = Math.floor((ms % 60000) / 1000);
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')},${String(ms % 1000).padStart(3, '0')}`;
};

export function toSrt(): string {
  const caps = getState()
    .project.clips.filter((c) => c.type === 'text' && c.caption)
    .sort((a, b) => a.start - b.start);
  return caps.map((c, i) => `${i + 1}\n${srtTime(c.start)} --> ${srtTime(c.start + c.duration)}\n${c.text}\n`).join('\n');
}

export function parseSrt(src: string): Caption[] {
  const out: Caption[] = [];
  const ts = (s: string) => {
    const m = s.trim().match(/(?:(\d+):)?(\d+):(\d+)[,.](\d+)/);
    if (!m) return NaN;
    return (Number(m[1] ?? 0) * 3600) + Number(m[2]) * 60 + Number(m[3]) + Number(m[4].padEnd(3, '0').slice(0, 3)) / 1000;
  };
  for (const block of src.replace(/\r/g, '').replace(/^WEBVTT.*\n/, '').split(/\n{2,}/)) {
    const lines = block.split('\n').filter((l) => l.trim());
    const ti = lines.findIndex((l) => l.includes('-->'));
    if (ti < 0) continue;
    const [a, b] = lines[ti].split('-->');
    const start = ts(a);
    const end = ts(b);
    const text = lines.slice(ti + 1).join('\n').replace(/<[^>]+>/g, '').trim();
    if (Number.isFinite(start) && Number.isFinite(end) && end > start && text) out.push({ start, end, text });
  }
  return out;
}
