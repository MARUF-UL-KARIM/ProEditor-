/// <reference lib="webworker" />
// On-device speech models. Model weights are fetched once from the Hugging Face hub and cached by the browser;
// audio and text are processed here, in this worker, and are never uploaded.
import { env, pipeline } from '@huggingface/transformers';
import { resolveWasmBase } from '../lib/modelUrl';

const nav = typeof navigator !== 'undefined' ? (navigator as Navigator & { deviceMemory?: number }) : undefined;
const isMobileOrTight = /android|iphone|ipad|ipod|mobile/i.test(nav?.userAgent ?? '') || (typeof nav?.deviceMemory === 'number' && nav.deviceMemory <= 4);
const canThread = typeof self !== 'undefined' && Boolean((self as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated) && typeof SharedArrayBuffer !== 'undefined';
const cpuThreads = !isMobileOrTight && canThread ? Math.min(4, Math.max(1, nav?.hardwareConcurrency ?? 2)) : 1;

const ORT_LOCAL = self.location.origin + '/ort/';
const ORT_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0-dev.20250409-89f8206ba4/dist/';
let ortReady: Promise<string> | null = null;
function ensureOrtWasm(): Promise<string> {
  if (!ortReady) {
    ortReady = resolveWasmBase(ORT_LOCAL, 'ort-wasm-simd-threaded.jsep.wasm', ORT_CDN).then((base) => {
      if (env.backends.onnx.wasm) {
        env.backends.onnx.wasm.wasmPaths = base;
        let sameOrigin = true;
        try {
          sameOrigin = new URL(base, self.location.href).origin === self.location.origin;
        } catch {
          sameOrigin = false;
        }
        env.backends.onnx.wasm.numThreads = sameOrigin ? cpuThreads : 1;
      }
      return base;
    });
  }
  return ortReady;
}

env.allowLocalModels = false;
env.useBrowserCache = true;
if (env.backends.onnx.wasm) {
  env.backends.onnx.wasm.wasmPaths = ORT_LOCAL;
  // Multi-threaded WASM only on isolated desktops; keep 1 thread on mobile/Android 8.1+ to prevent SharedArrayBuffer/pthread OOM aborts.
  env.backends.onnx.wasm.numThreads = cpuThreads;
  env.backends.onnx.wasm.proxy = false;
}

type Post = (msg: Record<string, unknown>, transfer?: Transferable[]) => void;
const post: Post = (msg, transfer) => (self as unknown as Worker).postMessage(msg, transfer ?? []);
const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

interface WordOut {
  text: string;
  start: number;
  end: number;
}

function downloadTracker(id: number, label: string) {
  const files = new Map<string, { loaded: number; total: number }>();
  let lastEmit = 0;
  return (p: { status: string; file?: string; loaded?: number; total?: number }) => {
    if (p.status === 'progress' && p.file && p.total) {
      files.set(p.file, { loaded: p.loaded ?? 0, total: p.total });
      const now = Date.now();
      if (now - lastEmit < 120 && (p.loaded ?? 0) < p.total) return;
      lastEmit = now;
      let loaded = 0;
      let total = 0;
      for (const f of files.values()) {
        loaded += f.loaded;
        total += f.total;
      }
      post({ id, type: 'progress', stage: label, progress: total ? loaded / total : 0, bytes: total });
    }
  };
}

// ── speech to text (Whisper) & text to speech (Kokoro) ──
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let asr: any = null;
let asrRepo = '';
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let tts: any = null;
let idleTimer: ReturnType<typeof setTimeout> | null = null;

async function disposeModel(m: unknown) {
  if (!m || typeof m !== 'object') return;
  try {
    const fn = (m as { dispose?: () => Promise<void> | void }).dispose;
    if (typeof fn === 'function') await fn.call(m);
  } catch {
    /* ignore disposal errors */
  }
}

function scheduleIdleUnload(heavy: boolean) {
  if (idleTimer) clearTimeout(idleTimer);
  // Release heavy models from RAM after inactivity; weights stay cached in browser storage for instant offline reload.
  const delay = heavy ? 30_000 : 90_000;
  idleTimer = setTimeout(() => {
    void unloadAll();
  }, delay);
}

async function unloadAll() {
  if (idleTimer) {
    clearTimeout(idleTimer);
    idleTimer = null;
  }
  const a = asr;
  const t = tts;
  asr = null;
  asrRepo = '';
  tts = null;
  await disposeModel(a);
  await disposeModel(t);
}

interface SpeechChunk {
  start: number;
  end: number;
  active: { start: number; end: number }[];
}

function splitFixedChunks(audio: Float32Array, sr: number, maxSec: number, minSec: number): SpeechChunk[] {
  const max = maxSec * sr;
  const minSearch = minSec * sr;
  const win = Math.floor(0.25 * sr);
  const step = Math.floor(0.05 * sr);
  const out: SpeechChunk[] = [];
  let pos = 0;
  while (pos < audio.length) {
    if (audio.length - pos <= max) {
      out.push({ start: pos, end: audio.length, active: [{ start: pos, end: audio.length }] });
      break;
    }
    let best = pos + max;
    let bestE = Infinity;
    for (let i = pos + minSearch; i + win <= pos + max; i += step) {
      let e = 0;
      for (let j = i; j < i + win; j += 4) e += audio[j] * audio[j];
      if (e < bestE) {
        bestE = e;
        best = i + (win >> 1);
      }
    }
    out.push({ start: pos, end: best, active: [{ start: pos, end: best }] });
    pos = best;
  }
  return out;
}

/** Skip silent stretches via fast energy VAD and pack speech into memory-safe chunks. */
function splitSpeechChunks(
  audio: Float32Array,
  sr: number,
  opts: { softMaxSec: number; hardMaxSec: number; minSplitSec: number; maxGapSec: number },
): SpeechChunk[] {
  const frame = Math.max(1, Math.floor(sr * 0.02));
  const n = Math.floor(audio.length / frame);
  if (n < 10) return splitFixedChunks(audio, sr, opts.hardMaxSec, opts.minSplitSec);

  const rms = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    let e = 0;
    const base = k * frame;
    for (let j = 0; j < frame; j += 2) {
      const v = audio[base + j];
      e += v * v;
    }
    rms[k] = Math.sqrt(e / (frame / 2));
  }
  const sorted = Float32Array.from(rms).sort();
  const loud = sorted[Math.floor(n * 0.95)];
  if (loud < 1e-4) return [];

  const thr = Math.max(loud * 0.055, 0.0022);
  const minPauseFrames = Math.round(0.3 / 0.02);
  const padSamples = Math.round(0.15 * sr);

  const rawRanges: { start: number; end: number }[] = [];
  let runStart = -1;
  let lastLoud = -1;
  for (let k = 0; k < n; k++) {
    if (rms[k] >= thr) {
      if (runStart < 0) runStart = k;
      else if (k - lastLoud > minPauseFrames) {
        rawRanges.push({
          start: Math.max(0, runStart * frame - padSamples),
          end: Math.min(audio.length, (lastLoud + 1) * frame + padSamples),
        });
        runStart = k;
      }
      lastLoud = k;
    }
  }
  if (runStart >= 0) {
    rawRanges.push({
      start: Math.max(0, runStart * frame - padSamples),
      end: Math.min(audio.length, (lastLoud + 1) * frame + padSamples),
    });
  }
  if (!rawRanges.length) return splitFixedChunks(audio, sr, opts.hardMaxSec, opts.minSplitSec);

  const merged: { start: number; end: number }[] = [];
  for (const r of rawRanges) {
    const prev = merged[merged.length - 1];
    if (prev && r.start <= prev.end + Math.round(0.08 * sr)) prev.end = Math.max(prev.end, r.end);
    else merged.push({ ...r });
  }

  // Split any unusually long uninterrupted monologue at its quietest breath pauses.
  const hardMax = opts.hardMaxSec * sr;
  const minSplit = opts.minSplitSec * sr;
  const win = Math.floor(0.2 * sr);
  const step = Math.floor(0.04 * sr);
  const bounded: { start: number; end: number }[] = [];
  for (const r of merged) {
    let pos = r.start;
    while (r.end - pos > hardMax) {
      let best = pos + hardMax;
      let bestE = Infinity;
      for (let i = pos + minSplit; i + win <= pos + hardMax; i += step) {
        let e = 0;
        for (let j = i; j < i + win; j += 4) e += audio[j] * audio[j];
        if (e < bestE) {
          bestE = e;
          best = i + (win >> 1);
        }
      }
      bounded.push({ start: pos, end: best });
      pos = best;
    }
    if (r.end - pos > Math.floor(0.12 * sr)) bounded.push({ start: pos, end: r.end });
  }

  const softMax = opts.softMaxSec * sr;
  const maxGap = opts.maxGapSec * sr;
  const out: SpeechChunk[] = [];
  for (const seg of bounded) {
    const cur = out[out.length - 1];
    const gap = cur ? seg.start - cur.end : Infinity;
    const combinedLen = cur ? seg.end - cur.start : Infinity;
    if (cur && gap <= maxGap && combinedLen <= hardMax && (cur.end - cur.start < softMax || gap < Math.round(0.25 * sr))) {
      cur.end = seg.end;
      cur.active.push(seg);
    } else {
      out.push({ start: seg.start, end: seg.end, active: [seg] });
    }
  }
  return out;
}

function pushWordsAcrossActiveRanges(words: WordOut[], rawText: string, active: { start: number; end: number }[], sr: number) {
  const text = rawText.replace(/\uFFFD+/g, '').trim();
  if (!text) return;
  const parts = text.split(/\s+/).filter(Boolean);
  const totalChars = parts.reduce((m, w) => m + w.length + 1, 0);
  if (!parts.length || totalChars <= 0) return;

  const ranges = active.map((r) => ({ s: r.start / sr, e: r.end / sr })).filter((r) => r.e > r.s);
  const totalSec = ranges.reduce((m, r) => m + (r.e - r.s), 0);
  if (!ranges.length || totalSec <= 0) return;

  const mapTime = (frac: number) => {
    let target = Math.max(0, Math.min(1, frac)) * totalSec;
    for (const r of ranges) {
      const len = r.e - r.s;
      if (target <= len || r === ranges[ranges.length - 1]) return Math.min(r.e, r.s + target);
      target -= len;
    }
    return ranges[ranges.length - 1].e;
  };

  let acc = 0;
  for (const w of parts) {
    const start = mapTime(acc / totalChars);
    acc += w.length + 1;
    const end = Math.max(start + 0.06, mapTime(acc / totalChars));
    words.push({ text: w, start, end });
  }
}

const FATAL_WASM_RE =
  /^\s*-?(?:\d{4,}|0x[0-9a-f]+)\s*$|abort|oom|out of memory|memory|wasm|sharedarraybuffer|bad_alloc|failed to allocate|allocate a buffer|allocation failed|can't create a session|cannot create a session|session already started|session.*fail|rangeerror|offset is out of bounds|unreachable|table index|function signature|invalid index|error_code:\s*[1-9]|c\+\+|exception/i;
const CACHE_QUOTA_RE = /quota|storage|cache.*full|domexception.*quota/i;
const CORRUPT_MODEL_RE = /protobuf|wire type|invalid model|corrupt|unexpected token|magic word|json/i;

function errMsg(err: unknown): string {
  if (typeof err === 'number') return `WASM exception (${err})`;
  return err instanceof Error ? err.message : String(err);
}

function isFatalWasm(err: unknown): boolean {
  if (typeof err === 'number') return true;
  if (typeof WebAssembly !== 'undefined' && (err instanceof WebAssembly.RuntimeError || err instanceof WebAssembly.LinkError || err instanceof WebAssembly.CompileError)) return true;
  return FATAL_WASM_RE.test(errMsg(err));
}

async function clearTransformersCache() {
  try {
    if (typeof caches !== 'undefined') {
      await Promise.all([caches.delete('transformers-cache'), caches.delete('kokoro-voices')]);
    }
  } catch {
    /* ignore cache cleanup failures */
  }
}

async function loadAsrPipeline(id: number, repo: string) {
  await ensureOrtWasm();
  const isHeavy = repo.includes('small');
  const threads = isHeavy && isMobileOrTight ? 1 : env.backends.onnx.wasm?.numThreads ?? cpuThreads;
  const build = () =>
    pipeline('automatic-speech-recognition', repo, {
      dtype: 'q8',
      device: 'wasm',
      // Disable ONNX memory arena & pattern caching to reduce peak 32-bit WASM linear memory on mobile browsers.
      session_options: {
        enableCpuMemArena: false,
        enableMemPattern: false,
        executionMode: 'sequential',
        graphOptimizationLevel: isHeavy ? 'basic' : 'all',
        intraOpNumThreads: threads,
        interOpNumThreads: 1,
      },
      progress_callback: downloadTracker(id, 'Downloading speech model (one time)') as never,
    });

  try {
    return await build();
  } catch (err) {
    const msg = errMsg(err);
    if (CACHE_QUOTA_RE.test(msg) && env.useBrowserCache) {
      // Phone storage is nearly full; retry directly in memory without Browser Cache API.
      env.useBrowserCache = false;
      return await build();
    }
    if (CORRUPT_MODEL_RE.test(msg)) {
      // Partial or HTML-corrupted cached weight file; purge cache and retry once.
      await clearTransformersCache();
      return await build();
    }
    throw err;
  }
}

async function transcribe(id: number, p: { audio: Float32Array; repo: string; language: string }) {
  if (idleTimer) {
    clearTimeout(idleTimer);
    idleTimer = null;
  }
  const isHeavy = p.repo.includes('small');
  const isBanglaFineTuned = p.repo.includes('bangla');
  // Never hold TTS and ASR in RAM at the same time on browser/mobile devices.
  if (tts) {
    const oldTts = tts;
    tts = null;
    await disposeModel(oldTts);
  }
  if (!asr || asrRepo !== p.repo) {
    if (asr) {
      const oldAsr = asr;
      asr = null;
      asrRepo = '';
      await disposeModel(oldAsr);
      await sleep(30);
    }
    post({ id, type: 'progress', stage: 'Loading speech model', progress: 0 });
    try {
      asr = await loadAsrPipeline(id, p.repo);
      asrRepo = p.repo;
    } catch (err) {
      const broken = asr;
      asr = null;
      asrRepo = '';
      await disposeModel(broken);
      throw err;
    }
  }

  const sr = 16000;
  post({ id, type: 'progress', stage: 'Transcribing on this device', progress: 0.02 });
  await sleep(0);

  // Bangla fine-tuned Whisper outputs text without timestamp tokens, so split at natural pauses (4–11s) to preserve tight timing.
  const chunks = splitSpeechChunks(
    p.audio,
    sr,
    isBanglaFineTuned
      ? { softMaxSec: 8, hardMaxSec: 11, minSplitSec: 4.5, maxGapSec: 0.85 }
      : { softMaxSec: isHeavy ? 15 : 24, hardMaxSec: isHeavy ? 18 : 28, minSplitSec: isHeavy ? 10 : 16, maxGapSec: 2.0 },
  );
  if (!chunks.length) {
    post({ id, type: 'result', result: { words: [], wordLevel: false } });
    return;
  }

  const words: WordOut[] = [];
  // Word-level attention timestamps force output_attentions=true (huge cross-attention tensor RAM spike); disable on heavy/mobile/Bangla models.
  let wordLevel = !isHeavy && !isMobileOrTight && !isBanglaFineTuned;
  try {
    for (let i = 0; i < chunks.length; i++) {
      const c = chunks[i];
      const baseProg = Math.max(0.03, (i + 0.04) / chunks.length);
      post({ id, type: 'progress', stage: 'Transcribing on this device', progress: baseProg });
      await sleep(0);

      let slice: Float32Array | null = p.audio.slice(c.start, c.end);
      const offset = c.start / sr;
      const span = slice.length / sr;
      const estTokens = Math.max(24, Math.round(span * (isBanglaFineTuned || p.language === 'bengali' ? 18 : 8)));

      let genStep = 0;
      let lastProgAt = 0;
      const streamer = {
        put: (value: unknown) => {
          if (genStep === 0) {
            genStep = 1;
            lastProgAt = Date.now();
            post({ id, type: 'progress', stage: 'Transcribing on this device', progress: Math.min(0.99, (i + 0.28) / chunks.length) });
            return;
          }
          const n = Array.isArray(value) && Array.isArray(value[0]) ? value[0].length : 1;
          genStep += Math.max(1, n);
          const now = Date.now();
          if (now - lastProgAt < 150) return;
          lastProgAt = now;
          const decFrac = 1 - Math.exp(-(genStep - 1) / Math.max(16, estTokens * 0.55));
          const chunkFrac = 0.28 + 0.68 * decFrac;
          post({ id, type: 'progress', stage: 'Transcribing on this device', progress: Math.min(0.99, (i + chunkFrac) / chunks.length) });
        },
        end: () => {},
      };

      const isBangla = isBanglaFineTuned || p.language === 'bengali';
      const base: Record<string, unknown> = {
        chunk_length_s: isBanglaFineTuned ? 30 : isHeavy ? 20 : 30,
        stride_length_s: isBanglaFineTuned ? 0 : isHeavy ? 3 : 5,
        num_beams: 1,
        max_new_tokens: isBangla ? Math.min(320, Math.max(64, Math.round(span * 24))) : 128,
        ...(isBangla ? { repetition_penalty: 1.12 } : {}),
        streamer,
      };
      if (p.language !== 'auto') {
        base.language = p.language;
        base.task = 'transcribe';
      }

      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      let out: any = null;
      if (wordLevel) {
        try {
          out = await asr(slice, { ...base, return_timestamps: 'word' });
        } catch (err) {
          if (isFatalWasm(err)) throw err;
          console.warn('word timestamps unavailable, falling back to segments', err);
          wordLevel = false;
          genStep = 0;
        }
      }
      if (!out) {
        out = await asr(slice, { ...base, return_timestamps: !isBanglaFineTuned });
      }
      slice = null;

      if (isBanglaFineTuned) {
        const text = String((Array.isArray(out) ? out[0] : out)?.text ?? '');
        pushWordsAcrossActiveRanges(words, text, c.active, sr);
      } else {
        const first = Array.isArray(out) ? out[0] : out;
        const list: { text: string; timestamp?: [number | null, number | null] }[] = first?.chunks ?? (first?.text ? [{ text: first.text, timestamp: [0, span] }] : []);
        for (const ch of list) {
          const text = (ch?.text ?? '').replace(/\uFFFD+/g, '').trim();
          if (!text) continue;
          const rawStart = ch.timestamp?.[0];
          const rawEnd = ch.timestamp?.[1];
          const s = Number.isFinite(rawStart) ? Math.max(0, Math.min(span, rawStart as number)) : 0;
          let en = Number.isFinite(rawEnd) ? (rawEnd as number) : null;
          if (en === null || !(en > s)) en = Math.min(span, s + 0.35);
          en = Math.min(span, Math.max(s + 0.05, en));
          if (wordLevel) {
            words.push({ text, start: offset + s, end: offset + en });
          } else {
            // spread a sentence-level segment over its words, weighted by length
            const parts = text.split(/\s+/).filter(Boolean);
            const total = parts.reduce((m, w) => m + w.length + 1, 0);
            if (!parts.length || total <= 0) continue;
            let acc = 0;
            for (const w of parts) {
              const a = offset + s + ((en - s) * acc) / total;
              acc += w.length + 1;
              words.push({ text: w, start: a, end: offset + s + ((en - s) * acc) / total });
            }
          }
        }
      }
      post({ id, type: 'progress', stage: 'Transcribing on this device', progress: Math.min(0.99, (i + 1) / chunks.length) });
      // Yield briefly between chunks so browser GC can reclaim temporary tensors and UI stays smooth.
      if (i + 1 < chunks.length) await sleep(isHeavy ? 25 : 8);
    }
    // drop bracketed non-speech tags like [MUSIC] / (applause)
    const clean = words.filter((w) => Number.isFinite(w.start) && Number.isFinite(w.end) && w.end > w.start && !/^[(|[].*[)|\]]$/.test(w.text) && !/^\[|\]$/.test(w.text));
    post({ id, type: 'result', result: { words: clean, wordLevel } });
  } catch (err) {
    if (isFatalWasm(err)) {
      const broken = asr;
      asr = null;
      asrRepo = '';
      await disposeModel(broken);
    }
    throw err;
  } finally {
    scheduleIdleUnload(isHeavy);
  }
}

function splitText(text: string): string[] {
  const out: string[] = [];
  for (const s of text.replace(/\r/g, '').match(/[^.!?\n…]+[.!?…]*|\n+/g) ?? []) {
    const t = s.trim();
    if (!t) continue;
    if (t.length <= 260) out.push(t);
    else {
      let cur = '';
      for (const part of t.split(/(?<=[,;:])\s+|\s+(?=—)/)) {
        if ((cur + ' ' + part).length > 240 && cur) {
          out.push(cur);
          cur = part;
        } else cur = cur ? cur + ' ' + part : part;
      }
      if (cur) out.push(cur);
    }
  }
  return out;
}

async function loadTtsModel(id: number) {
  const wasmBase = await ensureOrtWasm();
  const kokoro = await import('kokoro-js');
  try {
    const kenv = (kokoro as unknown as { env: { wasmPaths: string; numThreads?: number; useBrowserCache?: boolean } }).env;
    kenv.wasmPaths = wasmBase;
    kenv.numThreads = 1;
  } catch {
    /* older builds have no env export */
  }
  const build = () => kokoro.KokoroTTS.from_pretrained('onnx-community/Kokoro-82M-v1.0-ONNX', { dtype: 'q8', device: 'wasm', progress_callback: downloadTracker(id, 'Downloading voice model (one time)') as never });
  try {
    return await build();
  } catch (err) {
    const msg = errMsg(err);
    if (CACHE_QUOTA_RE.test(msg) && env.useBrowserCache) {
      env.useBrowserCache = false;
      return await build();
    }
    if (CORRUPT_MODEL_RE.test(msg)) {
      await clearTransformersCache();
      return await build();
    }
    throw err;
  }
}

async function speak(id: number, p: { text: string; voice: string; speed: number }) {
  if (idleTimer) {
    clearTimeout(idleTimer);
    idleTimer = null;
  }
  if (asr) {
    const oldAsr = asr;
    asr = null;
    asrRepo = '';
    await disposeModel(oldAsr);
    await sleep(20);
  }
  if (!tts) {
    post({ id, type: 'progress', stage: 'Loading voice model', progress: 0 });
    try {
      tts = await loadTtsModel(id);
    } catch (err) {
      const broken = tts;
      tts = null;
      await disposeModel(broken);
      throw err;
    }
  }
  try {
    const parts = splitText(p.text);
    if (!parts.length) throw new Error('Nothing to say');
    const pieces: Float32Array[] = [];
    const marks: { text: string; start: number; end: number }[] = [];
    let sr = 24000;
    let pos = 0;
    for (let i = 0; i < parts.length; i++) {
      post({ id, type: 'progress', stage: 'Generating speech on this device', progress: i / parts.length });
      const audio = await tts.generate(parts[i], { voice: p.voice, speed: p.speed });
      sr = audio.sampling_rate;
      const data: Float32Array = audio.audio;
      pieces.push(data);
      marks.push({ text: parts[i], start: pos / sr, end: (pos + data.length) / sr });
      pos += data.length;
      if (i < parts.length - 1) {
        const gap = new Float32Array(Math.floor(sr * 0.16));
        pieces.push(gap);
        pos += gap.length;
      }
    }
    const out = new Float32Array(pos);
    let o = 0;
    for (const piece of pieces) {
      out.set(piece, o);
      o += piece.length;
    }
    post({ id, type: 'result', result: { audio: out, sampleRate: sr, marks } }, [out.buffer]);
  } catch (err) {
    if (isFatalWasm(err)) {
      const broken = tts;
      tts = null;
      await disposeModel(broken);
    }
    throw err;
  } finally {
    scheduleIdleUnload(false);
  }
}

self.onmessage = async (e: MessageEvent) => {
  const { id, type, payload } = e.data;
  try {
    if (type === 'transcribe') await transcribe(id, payload);
    else if (type === 'tts') await speak(id, payload);
    else if (type === 'unload') {
      await unloadAll();
      post({ id, type: 'result', result: true });
    } else throw new Error('unknown task ' + type);
  } catch (err) {
    const msg = errMsg(err);
    const fatal = isFatalWasm(err);
    post({ id, type: 'error', error: msg, fatal });
  }
};
