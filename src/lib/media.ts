import { ALL_FORMATS, BlobSource, CanvasSink, Input } from 'mediabunny';
import type { Asset, Project } from '../types';
import { computePeaks, decodeAudio, ensureDenoised, findMpegAudioOffset, measureNormGain } from './audio';
import { idbDel, idbGet, idbKeys, idbSet } from './db';
import { runtime, type Runtime } from './runtime';
import { getState, useStore } from './store';
import { once, uid } from './util';

const bump = () => useStore.setState((s) => ({ mediaTick: s.mediaTick + 1 }));

const VIDEO_EXT = /\.(mp4|m4v|mov|webm|mkv|ogv|avi|ts|mts|m2ts|3gp|3g2|flv|wmv|mpg|mpeg)$/i;
const AUDIO_EXT =
  /\.(mp3|wav|wave|m4a|m4b|m4r|m4p|aac|adts|ogg|oga|opus|spx|flac|weba|amr|awb|3ga|mka|wma|aif|aiff|aifc|caf|mp1|mp2|mpa|mpga|ac3|eac3|dts|alac|snd|au|ra)$/i;
const IMAGE_EXT = /\.(png|jpe?g|webp|gif|avif|bmp|svg|ico|heic|heif)$/i;

const AUDIO_MIMES = new Set([
  'application/mp3',
  'application/x-mp3',
  'application/mpeg',
  'application/x-mpeg',
  'application/ogg',
  'application/x-ogg',
  'application/m4a',
  'application/x-m4a',
  'application/flac',
  'application/x-flac',
  'application/aac',
  'application/x-aac',
  'application/vnd.apple.mpegurl',
]);

function detectKind(mime: string, name: string): Asset['kind'] | null {
  const m = (mime || '').split(';')[0].trim().toLowerCase();
  // Check extension first for ambiguous container MIMEs (e.g. audio saved as video/webm or video/mp4)
  if (AUDIO_EXT.test(name)) return 'audio';
  if (IMAGE_EXT.test(name)) return 'image';
  if (m.startsWith('audio/') || AUDIO_MIMES.has(m)) return 'audio';
  if (m.startsWith('image/')) return 'image';
  if (m.startsWith('video/')) return 'video';
  if (VIDEO_EXT.test(name)) return 'video';
  return null;
}

async function sniffMediaKind(blob: Blob): Promise<Asset['kind'] | null> {
  try {
    const head = new Uint8Array(await blob.slice(0, 16384).arrayBuffer());
    if (head.length < 4) return null;
    const ascii = (start: number, len: number) =>
      String.fromCharCode(...head.subarray(start, Math.min(head.length, start + len)));

    // Images first so JPEG FF D8 FF never collides with audio sync
    if (head[0] === 0x89 && ascii(1, 3) === 'PNG') return 'image';
    if (head[0] === 0xff && head[1] === 0xd8 && head[2] === 0xff) return 'image';
    if (ascii(0, 4) === 'GIF8') return 'image';
    if (head[0] === 0x42 && head[1] === 0x4d) return 'image';

    // Audio signatures
    if (ascii(0, 3) === 'ID3' || ascii(0, 4) === 'fLaC' || ascii(0, 4) === 'OggS' || ascii(0, 4) === 'caff' || ascii(0, 4) === '.snd' || ascii(0, 5) === '#!AMR') {
      return 'audio';
    }
    if (ascii(0, 4) === 'RIFF' && head.length >= 12) {
      const sub = ascii(8, 4);
      if (sub === 'WAVE') return 'audio';
      if (sub === 'WEBP') return 'image';
      if (sub === 'AVI ') return 'video';
    }
    if (ascii(0, 4) === 'FORM' && head.length >= 12 && (ascii(8, 4) === 'AIFF' || ascii(8, 4) === 'AIFC')) {
      return 'audio';
    }
    // ASF / WMA
    if (head[0] === 0x30 && head[1] === 0x26 && head[2] === 0xb2 && head[3] === 0x75) {
      return 'audio';
    }
    // ISO BMFF (MP4, M4A, MOV, 3GP)
    if (head.length >= 12 && ascii(4, 4) === 'ftyp') {
      const brand = ascii(8, 4);
      if (brand === 'M4A ' || brand === 'M4B ' || brand === 'M4P ' || brand === 'M4R ' || brand === 'mp4a') return 'audio';
      return 'video';
    }
    // Matroska / WebM EBML
    if (head[0] === 0x1a && head[1] === 0x45 && head[2] === 0xdf && head[3] === 0xa3) {
      return 'video';
    }
    // ADTS AAC (layer === 0) or chained MP3 frame sync (after ruling out structured containers)
    if ((head[0] === 0xff && (head[1] & 0xf6) === 0xf0) || findMpegAudioOffset(head) >= 0) {
      return 'audio';
    }
    const textHead = ascii(0, 64).trimStart().toLowerCase();
    if (textHead.startsWith('<svg') || (textHead.startsWith('<?xml') && textHead.includes('<svg'))) return 'image';
  } catch {
    /* ignore sniff error */
  }
  return null;
}

function thumbFrom(src: CanvasImageSource, sw: number, sh: number): string {
  const c = document.createElement('canvas');
  const w = 240;
  c.width = w;
  c.height = Math.max(2, Math.round((w * sh) / Math.max(1, sw)));
  const ctx = c.getContext('2d')!;
  ctx.drawImage(src, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', 0.72);
}

async function probeVideo(url: string, file: Blob): Promise<Pick<Asset, 'duration' | 'width' | 'height' | 'thumb'> | null> {
  const v = document.createElement('video');
  v.muted = true;
  v.playsInline = true;
  v.preload = 'auto';
  v.src = url;
  const ev = await once(v, ['loadedmetadata', 'error'], 20000);
  if (!ev || ev.type === 'error' || !v.videoWidth) return null;
  let duration = v.duration;
  if (!Number.isFinite(duration) || duration <= 0) {
    try {
      const input = new Input({ formats: ALL_FORMATS, source: new BlobSource(file) });
      duration = await input.computeDuration();
      input.dispose();
    } catch {
      duration = NaN;
    }
  }
  if (!Number.isFinite(duration) || duration <= 0) {
    v.currentTime = 1e7;
    await once(v, ['seeked', 'error'], 8000);
    duration = Number.isFinite(v.duration) && v.duration > 0 ? v.duration : v.currentTime;
  }
  if (!Number.isFinite(duration) || duration <= 0) return null;
  let thumb = '';
  try {
    v.currentTime = Math.min(duration * 0.15, 1.5);
    await once(v, ['seeked', 'error'], 8000);
    if (v.readyState < 2) await once(v, ['loadeddata', 'canplay'], 4000);
    thumb = thumbFrom(v, v.videoWidth, v.videoHeight);
  } catch {
    /* no thumbnail */
  }
  const res = { duration, width: v.videoWidth, height: v.videoHeight, thumb };
  v.removeAttribute('src');
  v.load();
  return res;
}

async function loadImage(file: Blob): Promise<{ image: TexImageSource; width: number; height: number; thumb: string } | null> {
  try {
    let src: ImageBitmap | HTMLImageElement;
    try {
      src = await createImageBitmap(file);
    } catch {
      const img = new Image();
      img.src = URL.createObjectURL(file);
      await img.decode();
      src = img;
    }
    const sw = 'naturalWidth' in src ? src.naturalWidth || 1024 : src.width;
    const sh = 'naturalHeight' in src ? src.naturalHeight || 1024 : src.height;
    const MAX = 4096;
    let image: TexImageSource = src;
    let width = sw;
    let height = sh;
    if (sw > MAX || sh > MAX || 'naturalWidth' in src) {
      const k = Math.min(1, MAX / Math.max(sw, sh));
      const c = document.createElement('canvas');
      c.width = Math.round(sw * k);
      c.height = Math.round(sh * k);
      c.getContext('2d')!.drawImage(src, 0, 0, c.width, c.height);
      image = c;
      width = c.width;
      height = c.height;
    }
    return { image, width, height, thumb: thumbFrom(src, sw, sh) };
  } catch {
    return null;
  }
}

async function buildFilmstrip(id: string, asset: Pick<Asset, 'duration' | 'width' | 'height'>) {
  const rt = runtime.get(id);
  if (!rt) return;
  let input: Input | null = null;
  try {
    input = new Input({ formats: ALL_FORMATS, source: new BlobSource(rt.file) });
    const track = await input.getPrimaryVideoTrack();
    if (!track || !(await track.canDecode())) return;
    const th = 56;
    const tw = Math.max(24, Math.round((th * asset.width) / Math.max(1, asset.height)));
    const n = Math.min(48, Math.max(6, Math.ceil(asset.duration / 1.5)));
    const first = await track.getFirstTimestamp();
    const sink = new CanvasSink(track, { width: tw, height: th, fit: 'cover', poolSize: 1 });
    const sprite = document.createElement('canvas');
    sprite.width = tw * n;
    sprite.height = th;
    const ctx = sprite.getContext('2d')!;
    const times = Array.from({ length: n }, (_, i) => first + ((i + 0.5) * asset.duration) / n);
    let i = 0;
    const publish = async () => {
      const blob = await new Promise<Blob | null>((r) => sprite.toBlob(r, 'image/jpeg', 0.7));
      if (!blob || !runtime.has(id)) return;
      const old = rt.strip?.url;
      rt.strip = { url: URL.createObjectURL(blob), n, tw, th };
      if (old) setTimeout(() => URL.revokeObjectURL(old), 2000);
      bump();
    };
    for await (const wc of sink.canvasesAtTimestamps(times)) {
      if (!runtime.has(id)) break;
      if (wc) ctx.drawImage(wc.canvas, i * tw, 0, tw, th);
      else if (i > 0) ctx.drawImage(sprite, (i - 1) * tw, 0, tw, th, i * tw, 0, tw, th);
      i++;
      if (i === 6 || i === 20) await publish();
    }
    await publish();
  } catch (e) {
    console.warn('filmstrip failed', e);
  } finally {
    input?.dispose();
  }
}

async function prepareAudio(id: string, known?: AudioBuffer | null) {
  const rt = runtime.get(id);
  if (!rt) return;
  const buf = known !== undefined ? known : await decodeAudio(rt.file);
  rt.audio = buf;
  if (buf) {
    rt.peaks = computePeaks(buf);
    rt.normGain = measureNormGain(buf);
  }
  const st = getState();
  const asset = st.project.assets.find((a) => a.id === id);
  if (asset && asset.hasAudio !== !!buf) st.patchAsset(id, { hasAudio: !!buf });
  bump();
  if (buf && st.project.clips.some((c) => c.assetId === id && c.denoise)) void ensureDenoised(id, bump);
}

export async function importFile(file: Blob, name?: string, quiet = false): Promise<Asset | null> {
  const st = getState();
  const fname = name ?? (file as File).name ?? 'clip';
  let kind = detectKind(file.type, fname) ?? (await sniffMediaKind(file));

  const missing = st.project.assets.find((a) => !runtime.has(a.id) && a.name === fname && a.size === file.size);
  const id = missing?.id ?? uid('a_');
  const url = URL.createObjectURL(file);
  const rt: Runtime = { file, url };
  const meta: Asset = { id, name: fname, kind: kind ?? 'audio', size: file.size, mime: file.type, duration: 0, width: 0, height: 0, hasAudio: kind !== 'image', thumb: '' };
  let audio: AudioBuffer | null | undefined;

  if (!kind) {
    // Unknown MIME & extension: probe audio first, then video, then image before rejecting.
    const probedAudio = await decodeAudio(file);
    if (probedAudio) {
      kind = 'audio';
      meta.kind = 'audio';
      meta.hasAudio = true;
      meta.duration = probedAudio.duration;
      audio = probedAudio;
    } else {
      const probedVideo = await probeVideo(url, file);
      if (probedVideo) {
        kind = 'video';
        meta.kind = 'video';
        meta.hasAudio = true;
        Object.assign(meta, probedVideo);
      } else {
        const probedImg = await loadImage(file);
        if (probedImg) {
          kind = 'image';
          meta.kind = 'image';
          meta.hasAudio = false;
          rt.image = probedImg.image;
          Object.assign(meta, { width: probedImg.width, height: probedImg.height, thumb: probedImg.thumb, duration: 0 });
        }
      }
    }
    if (!kind) {
      URL.revokeObjectURL(url);
      st.toast(`Can't import “${fname}” — unsupported file type`, 'error');
      return null;
    }
  } else if (kind === 'video') {
    const info = await probeVideo(url, file);
    if (info) {
      Object.assign(meta, info);
    } else {
      // Audio-only container (.webm, .mp4, .mkv, .3gp, .mov, .ogg) without a video stream
      const fallbackAudio = await decodeAudio(file);
      if (fallbackAudio) {
        kind = 'audio';
        meta.kind = 'audio';
        meta.hasAudio = true;
        meta.duration = fallbackAudio.duration;
        audio = fallbackAudio;
      } else {
        URL.revokeObjectURL(url);
        st.toast(`This browser can't decode “${fname}”. Try MP4 (H.264) or WebM.`, 'error');
        return null;
      }
    }
  } else if (kind === 'image') {
    const img = await loadImage(file);
    if (!img) {
      URL.revokeObjectURL(url);
      st.toast(`Couldn't read image “${fname}”`, 'error');
      return null;
    }
    rt.image = img.image;
    Object.assign(meta, { width: img.width, height: img.height, thumb: img.thumb, duration: 0 });
  } else {
    audio = await decodeAudio(file);
    if (!audio) {
      // If a misnamed file (e.g. .ogg/.mp4) is actually a video, try video probe before giving up.
      const fallbackVideo = await probeVideo(url, file);
      if (fallbackVideo) {
        kind = 'video';
        meta.kind = 'video';
        meta.hasAudio = true;
        Object.assign(meta, fallbackVideo);
      } else {
        URL.revokeObjectURL(url);
        st.toast(`Couldn't decode audio “${fname}”`, 'error');
        return null;
      }
    } else {
      meta.duration = audio.duration;
    }
  }

  runtime.set(id, rt);
  idbSet('media', id, file).catch(() => !quiet && getState().toast('Storage is full — this clip will not survive a reload', 'error'));
  if (missing) getState().patchAsset(id, meta);
  else getState().addAsset(meta);
  if (kind === 'video') {
    void prepareAudio(id);
    void buildFilmstrip(id, meta);
  } else if (kind === 'audio') void prepareAudio(id, audio);
  bump();
  return meta;
}

export async function importFiles(files: Iterable<File>, addToTimeline = false): Promise<Asset[]> {
  const out: Asset[] = [];
  const list = [...files];
  if (!list.length) return out;
  const st = getState();
  st.setJob('import', `Importing ${list.length} file${list.length > 1 ? 's' : ''}…`, 0);
  try {
    for (let i = 0; i < list.length; i++) {
      const a = await importFile(list[i]);
      if (a) {
        out.push(a);
        if (addToTimeline) getState().addClipFromAsset(a.id);
      }
      getState().setJob('import', `Importing ${list.length} file${list.length > 1 ? 's' : ''}…`, (i + 1) / list.length);
    }
  } finally {
    getState().clearJob('import');
  }
  return out;
}

/** Re-attach media blobs from IndexedDB after a reload. */
export async function restoreMedia(project: Project, gc = false) {
  const keep = new Set(project.assets.map((a) => a.id));
  for (const asset of project.assets) {
    if (runtime.has(asset.id)) continue;
    try {
      const file = await idbGet<Blob>('media', asset.id);
      if (!file) continue;
      const rt: Runtime = { file, url: URL.createObjectURL(file) };
      runtime.set(asset.id, rt);
      if (asset.kind === 'image') {
        const img = await loadImage(file);
        if (img) rt.image = img.image;
      } else if (asset.kind === 'video') {
        void prepareAudio(asset.id);
        void buildFilmstrip(asset.id, asset);
      } else void prepareAudio(asset.id);
      bump();
    } catch (e) {
      console.warn('restore failed', asset.name, e);
    }
  }
  if (gc) {
    try {
      for (const k of await idbKeys('media')) if (!keep.has(String(k))) void idbDel('media', String(k));
    } catch {
      /* ignore */
    }
  }
  bump();
}

export function forgetMedia(id: string) {
  const rt = runtime.get(id);
  if (rt) {
    URL.revokeObjectURL(rt.url);
    if (rt.strip) URL.revokeObjectURL(rt.strip.url);
    runtime.delete(id);
  }
  void idbDel('media', id);
  bump();
}

export { bump as bumpMedia };
