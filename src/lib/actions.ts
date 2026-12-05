import type { AnimProp, Clip, Keyframe, TransitionType, VideoEffectType } from '../types';
import { clipSourceTime, previousAdjacent } from './anim';
import { detectBeats, detectSpeechRanges, ensureDenoised } from './audio';
import { DEFAULT_CROP, DEFAULT_EFFECT, DEFAULT_FILTERS, LOOKS } from './defaults';
import { engine } from './engine';
import { bumpMedia, importFile } from './media';
import { runtime } from './runtime';
import { clipEnd, clipValue, getState } from './store';
import { clamp, uid } from './util';

export function cutSilences(clipId: string, minSilence = 0.45) {
  const st = getState();
  const clip = st.project.clips.find((c) => c.id === clipId);
  const audio = clip?.assetId ? runtime.get(clip.assetId)?.audio : null;
  if (!clip || !audio) {
    st.toast('This clip has no audio to analyse (it may still be loading)', 'error');
    return;
  }
  const from = clip.inPoint;
  const to = clip.inPoint + clip.duration * clip.speed;
  const ranges = detectSpeechRanges(audio, from, to, minSilence);
  if (!ranges.length) {
    st.toast('This clip is silent — nothing to keep');
    return;
  }
  const kept = ranges.reduce((m, r) => m + (r.e - r.s), 0);
  const removed = (to - from - kept) / clip.speed;
  if (removed < 0.15) {
    st.toast(`No pauses longer than ${minSilence.toFixed(2)}s found`);
    return;
  }
  let cursor = clip.start;
  const last = ranges.length - 1;
  const parts: Clip[] = ranges.map((r, i) => {
    const d = (r.e - r.s) / clip.speed;
    const part: Clip = {
      ...clip,
      id: i === 0 ? clip.id : uid('c_'),
      start: cursor,
      inPoint: r.s,
      duration: d,
      keyframes: {},
      fadeIn: i === 0 ? clip.fadeIn : 0,
      fadeOut: i === last ? clip.fadeOut : 0,
      transitionIn: i === 0 ? clip.transitionIn : null,
      animIn: i === 0 ? clip.animIn : 'none',
      animOut: i === last ? clip.animOut : 'none',
    };
    cursor += d;
    return part;
  });
  st.replaceClipWith(clipId, parts);
  st.toast(`Cut ${ranges.length - 1 || 1} pause${ranges.length > 2 ? 's' : ''} · ${removed.toFixed(1)}s shorter`, 'ok');
}

export function detachAudio(clipId: string) {
  const st = getState();
  const clip = st.project.clips.find((c) => c.id === clipId);
  if (!clip || clip.type !== 'video' || !clip.assetId) return;
  if (!runtime.get(clip.assetId)?.audio) {
    st.toast('No audio track found in this clip', 'error');
    return;
  }
  st.updateClip(clipId, { muted: true });
  getState().addClipFromAsset(clip.assetId, {
    at: clip.start,
    patch: {
      type: 'audio',
      name: clip.name,
      inPoint: clip.inPoint,
      duration: clip.duration,
      speed: clip.speed,
      speedRamp: clip.speedRamp,
      reversed: clip.reversed,
      volume: clip.volume,
      pan: clip.pan,
      denoise: clip.denoise,
      enhance: clip.enhance,
      normalize: clip.normalize,
      voiceEffect: clip.voiceEffect,
      fadeIn: clip.fadeIn,
      fadeOut: clip.fadeOut,
    },
  });
}

export function setDenoise(clip: Clip, on: boolean) {
  const st = getState();
  st.updateClip(clip.id, { denoise: on });
  if (!on || !clip.assetId) return;
  const rt = runtime.get(clip.assetId);
  if (!rt?.audio || rt.denoised) return;
  st.setJob('denoise', 'Reducing noise on this device…', null);
  ensureDenoised(clip.assetId, bumpMedia)
    .catch((e) => getState().toast('Noise reduction failed: ' + e.message, 'error'))
    .finally(() => getState().clearJob('denoise'));
}

export function applyLook(lookId: string, ids: string[]) {
  const look = LOOKS.find((l) => l.id === lookId);
  if (!look || !ids.length) return;
  getState().updateClips(ids, () => ({ filters: { ...DEFAULT_FILTERS, ...look.f }, look: lookId }));
}

export function applyEffectToTargets(type: VideoEffectType, intensity = 60, speed = 50, ids?: string[]) {
  const targets = ids ?? visualOrAdjTargets();
  if (!targets.length) {
    getState().toast('Select a clip or move the playhead over one first');
    return;
  }
  getState().updateClips(targets, () => ({ effect: { type, intensity, speed } }));
}

export function visualTargets(): string[] {
  const st = getState();
  const sel = st.project.clips.filter((c) => st.selection.includes(c.id) && (c.type === 'video' || c.type === 'image'));
  if (sel.length) return sel.map((c) => c.id);
  const under = st.project.clips.filter((c) => (c.type === 'video' || c.type === 'image') && st.time >= c.start && st.time < clipEnd(c));
  return under.length ? [under[under.length - 1].id] : [];
}

export function visualOrAdjTargets(): string[] {
  const st = getState();
  const sel = st.project.clips.filter((c) => st.selection.includes(c.id) && (c.type === 'video' || c.type === 'image' || c.type === 'adjustment'));
  if (sel.length) return sel.map((c) => c.id);
  const under = st.project.clips.filter((c) => (c.type === 'video' || c.type === 'image' || c.type === 'adjustment') && st.time >= c.start && st.time < clipEnd(c));
  return under.length ? [under[under.length - 1].id] : [];
}

export function applyTransition(type: TransitionType | null, duration: number, all = false): number {
  const st = getState();
  let ids: string[];
  if (all) ids = st.project.clips.filter((c) => (c.type === 'video' || c.type === 'image') && previousAdjacent(st.project, c)).map((c) => c.id);
  else {
    ids = st.project.clips.filter((c) => st.selection.includes(c.id) && c.type !== 'audio' && c.type !== 'adjustment').map((c) => c.id);
    if (!ids.length) {
      const cuts = st.project.clips.filter((c) => (c.type === 'video' || c.type === 'image') && previousAdjacent(st.project, c));
      cuts.sort((a, b) => Math.abs(a.start - st.time) - Math.abs(b.start - st.time));
      if (cuts[0]) ids = [cuts[0].id];
    }
  }
  if (!ids.length) {
    st.toast(all ? 'No cuts found — place two clips next to each other first' : 'Select the clip the transition should lead into');
    return 0;
  }
  st.updateClips(ids, () => ({ transitionIn: type ? { type, duration } : null }));
  return ids.length;
}

export type MotionPreset = 'zoomIn' | 'zoomOut' | 'panLeft' | 'panRight' | 'drift';

export function applyMotion(clipId: string, preset: MotionPreset) {
  const st = getState();
  const c = st.project.clips.find((x) => x.id === clipId);
  if (!c) return;
  const lt = st.time - c.start;
  const s = clipValue(c, 'scale', lt);
  const x = clipValue(c, 'x', lt);
  const kf = (a: number, b: number): Keyframe[] => [
    { t: 0, v: a, ease: 'easeInOut' },
    { t: c.duration, v: b, ease: 'linear' },
  ];
  const keyframes: Partial<Record<AnimProp, Keyframe[]>> = { ...c.keyframes };
  if (preset === 'zoomIn') keyframes.scale = kf(s, s * 1.22);
  if (preset === 'zoomOut') keyframes.scale = kf(s * 1.22, s);
  if (preset === 'panLeft' || preset === 'panRight') {
    keyframes.scale = kf(s * 1.16, s * 1.16);
    keyframes.x = preset === 'panLeft' ? kf(x + 0.07, x - 0.07) : kf(x - 0.07, x + 0.07);
  }
  if (preset === 'drift') {
    keyframes.scale = kf(s * 1.08, s * 1.16);
    keyframes.rotation = kf(-1.2, 1.2);
  }
  st.updateClip(clipId, { keyframes });
}

export type PipPreset = 'tl' | 'tr' | 'bl' | 'br' | 'splitTop' | 'splitBottom' | 'splitLeft' | 'splitRight' | 'reset';

export function applyPipPreset(clipId: string, preset: PipPreset) {
  const st = getState();
  const patch: Partial<Clip> =
    preset === 'tl'
      ? { x: -0.28, y: -0.28, scale: 0.36, crop: { ...DEFAULT_CROP }, radius: 14 }
      : preset === 'tr'
        ? { x: 0.28, y: -0.28, scale: 0.36, crop: { ...DEFAULT_CROP }, radius: 14 }
        : preset === 'bl'
          ? { x: -0.28, y: 0.28, scale: 0.36, crop: { ...DEFAULT_CROP }, radius: 14 }
          : preset === 'br'
            ? { x: 0.28, y: 0.28, scale: 0.36, crop: { ...DEFAULT_CROP }, radius: 14 }
            : preset === 'splitTop'
              ? { x: 0, y: -0.25, scale: 1, fit: 'cover', crop: { l: 0, r: 0, t: 0, b: 0.5 }, radius: 0 }
              : preset === 'splitBottom'
                ? { x: 0, y: 0.25, scale: 1, fit: 'cover', crop: { l: 0, r: 0, t: 0.5, b: 0 }, radius: 0 }
                : preset === 'splitLeft'
                  ? { x: -0.25, y: 0, scale: 1, fit: 'cover', crop: { l: 0, r: 0.5, t: 0, b: 0 }, radius: 0 }
                  : preset === 'splitRight'
                    ? { x: 0.25, y: 0, scale: 1, fit: 'cover', crop: { l: 0.5, r: 0, t: 0, b: 0 }, radius: 0 }
                    : { x: 0, y: 0, scale: 1, fit: 'contain', crop: { ...DEFAULT_CROP }, radius: 0 };
  st.updateClip(clipId, patch);
}

export function copyClipAttributes(clipId: string) {
  const st = getState();
  const c = st.project.clips.find((x) => x.id === clipId);
  if (!c) return;
  st.setCopiedAttrs({
    scale: c.scale,
    rotation: c.rotation,
    perspX: c.perspX ?? 0,
    perspY: c.perspY ?? 0,
    opacity: c.opacity,
    flipH: c.flipH,
    flipV: c.flipV,
    fit: c.fit,
    crop: c.crop ? { ...c.crop } : undefined,
    radius: c.radius,
    blend: c.blend,
    filters: { ...c.filters },
    look: c.look,
    chroma: { ...c.chroma },
    shapeMask: c.shapeMask ? { ...c.shapeMask } : undefined,
    effect: c.effect ? { ...c.effect } : { ...DEFAULT_EFFECT },
    border: c.border ? { ...c.border } : undefined,
    shadow: c.shadow ? { ...c.shadow } : undefined,
    animIn: c.animIn,
    animOut: c.animOut,
    animLoop: c.animLoop,
    animDur: c.animDur,
    style: c.type === 'text' ? { ...c.style } : undefined,
  });
  st.toast('Attributes copied', 'ok');
}

export function pasteClipAttributes(targetIds: string[]) {
  const st = getState();
  const attrs = st.copiedAttrs;
  if (!attrs || !targetIds.length) {
    st.toast('Copy attributes from a clip first');
    return;
  }
  st.updateClips(targetIds, (c) => {
    const base: Partial<Clip> = {
      opacity: attrs.opacity,
      perspX: attrs.perspX ?? c.perspX,
      perspY: attrs.perspY ?? c.perspY,
      blend: attrs.blend,
      filters: attrs.filters ? { ...attrs.filters } : c.filters,
      look: attrs.look ?? c.look,
      animIn: attrs.animIn ?? c.animIn,
      animOut: attrs.animOut ?? c.animOut,
      animLoop: attrs.animLoop ?? c.animLoop,
      animDur: attrs.animDur ?? c.animDur,
      effect: attrs.effect ? { ...attrs.effect } : c.effect,
      shapeMask: attrs.shapeMask ? { ...attrs.shapeMask } : c.shapeMask,
    };
    if (c.type === 'text' && attrs.style) base.style = { ...c.style, ...attrs.style };
    if (c.type === 'video' || c.type === 'image') {
      Object.assign(base, {
        scale: attrs.scale ?? c.scale,
        rotation: attrs.rotation ?? c.rotation,
        flipH: attrs.flipH ?? c.flipH,
        flipV: attrs.flipV ?? c.flipV,
        fit: attrs.fit ?? c.fit,
        crop: attrs.crop ? { ...attrs.crop } : c.crop,
        radius: attrs.radius ?? c.radius,
        chroma: attrs.chroma ? { ...attrs.chroma } : c.chroma,
        border: attrs.border ? { ...attrs.border } : c.border,
        shadow: attrs.shadow ? { ...attrs.shadow } : c.shadow,
      });
    }
    return base;
  });
  st.toast(`Pasted attributes to ${targetIds.length} clip${targetIds.length > 1 ? 's' : ''}`, 'ok');
}

export function replaceClipMedia(clipId: string, assetId: string) {
  const st = getState();
  const c = st.project.clips.find((x) => x.id === clipId);
  const a = st.project.assets.find((x) => x.id === assetId);
  if (!c || !a) return;
  if (c.type === 'audio' && a.kind !== 'audio' && !a.hasAudio) {
    st.toast('Select an audio or video asset with audio', 'error');
    return;
  }
  if ((c.type === 'video' || c.type === 'image') && a.kind === 'audio') {
    st.toast('Select a video or image to replace this visual clip', 'error');
    return;
  }
  const patch: Partial<Clip> = { assetId: a.id, name: a.name };
  if (c.type !== 'audio') patch.type = a.kind === 'audio' ? c.type : a.kind;
  if (a.kind !== 'image' && a.duration > 0) {
    const maxSpan = a.duration;
    const inP = Math.min(c.inPoint, Math.max(0, maxSpan - 0.1 * c.speed));
    patch.inPoint = inP;
    patch.duration = Math.min(c.duration, Math.max(0.1, (maxSpan - inP) / c.speed));
  } else {
    patch.inPoint = 0;
  }
  st.updateClip(clipId, patch);
  st.toast(`Replaced with “${a.name}”`, 'ok');
}

export async function freezeFrameAtPlayhead(clipId: string) {
  const st = getState();
  const c = st.project.clips.find((x) => x.id === clipId);
  if (!c || (c.type !== 'video' && c.type !== 'image') || !c.assetId) return;
  const rt = runtime.get(c.assetId);
  if (!rt) return;
  const inside = st.time > c.start + 0.08 && st.time < clipEnd(c) - 0.08;
  const insertAt = inside ? st.time : clipEnd(c);
  const localT = clamp(insertAt - c.start, 0, c.duration);

  let blob: Blob | null = null;
  if (c.type === 'image' && rt.image) {
    const asset = st.project.assets.find((a) => a.id === c.assetId);
    const w = asset?.width || 1080;
    const h = asset?.height || 1920;
    const cv = document.createElement('canvas');
    cv.width = w;
    cv.height = h;
    cv.getContext('2d')!.drawImage(rt.image as CanvasImageSource, 0, 0, w, h);
    blob = await new Promise<Blob | null>((r) => cv.toBlob(r, 'image/png'));
  } else {
    const srcT = clipSourceTime(c, localT);
    const v = engine.videoFor(c.id);
    if (v && v.readyState >= 2 && v.videoWidth > 0 && Math.abs(v.currentTime - srcT) < 0.25) {
      const cv = document.createElement('canvas');
      cv.width = v.videoWidth;
      cv.height = v.videoHeight;
      cv.getContext('2d')!.drawImage(v, 0, 0);
      blob = await new Promise<Blob | null>((r) => cv.toBlob(r, 'image/png'));
    } else {
      const temp = document.createElement('video');
      temp.muted = true;
      temp.playsInline = true;
      temp.preload = 'auto';
      temp.src = rt.url;
      await new Promise<void>((res) => {
        temp.onloadeddata = () => res();
        temp.onerror = () => res();
      });
      temp.currentTime = clamp(srcT, 0, Math.max(0, (temp.duration || 10) - 0.02));
      await new Promise<void>((res) => {
        temp.onseeked = () => res();
        temp.onerror = () => res();
        setTimeout(res, 2500);
      });
      if (temp.videoWidth > 0) {
        const cv = document.createElement('canvas');
        cv.width = temp.videoWidth;
        cv.height = temp.videoHeight;
        cv.getContext('2d')!.drawImage(temp, 0, 0);
        blob = await new Promise<Blob | null>((r) => cv.toBlob(r, 'image/png'));
      }
      temp.removeAttribute('src');
      temp.load();
    }
  }
  if (!blob) {
    st.toast('Could not capture frame for freeze', 'error');
    return;
  }
  const asset = await importFile(blob, `Freeze · ${c.name}.png`, true);
  if (!asset) return;
  const freezeDur = 2.5;
  if (inside) {
    const cur = getState();
    cur.setTime(insertAt);
    cur.splitAtPlayhead();
    const after = getState();
    const right = after.project.clips.find((x) => x.trackId === c.trackId && Math.abs(x.start - insertAt) < 0.05 && x.id !== c.id);
    if (right) {
      after.commit((p) => ({
        ...p,
        clips: p.clips.map((x) => (x.trackId === c.trackId && x.start >= insertAt - 0.01 ? { ...x, start: x.start + freezeDur } : x)),
      }));
    }
  }
  getState().addClipFromAsset(asset.id, {
    at: insertAt,
    trackId: c.trackId,
    patch: {
      name: 'Freeze',
      duration: freezeDur,
      x: c.x,
      y: c.y,
      scale: c.scale,
      rotation: c.rotation,
      perspX: c.perspX ?? 0,
      perspY: c.perspY ?? 0,
      fit: c.fit,
      flipH: c.flipH,
      flipV: c.flipV,
      crop: c.crop ? { ...c.crop } : undefined,
      filters: { ...c.filters },
      look: c.look,
      radius: c.radius,
    },
  });
  getState().toast('Inserted 2.5s freeze frame', 'ok');
}

function srcToTimelineTime(c: Clip, srcTime: number): number {
  const span = c.duration * c.speed;
  if (!c.speedRamp || c.speedRamp === 'none') {
    const off = c.reversed ? c.inPoint + span - srcTime : srcTime - c.inPoint;
    return c.start + clamp(off / c.speed, 0, c.duration);
  }
  let lo = 0;
  let hi = c.duration;
  for (let i = 0; i < 16; i++) {
    const mid = (lo + hi) * 0.5;
    const s = clipSourceTime(c, mid);
    if (c.reversed ? s > srcTime : s < srcTime) lo = mid;
    else hi = mid;
  }
  return c.start + (lo + hi) * 0.5;
}

export function detectClipBeats(clipId: string): number[] {
  const st = getState();
  const c = st.project.clips.find((x) => x.id === clipId);
  const audio = c?.assetId ? runtime.get(c.assetId)?.audio : null;
  if (!c || !audio) {
    st.toast('No audio found on this clip for beat detection', 'error');
    return [];
  }
  const from = c.inPoint;
  const to = Math.min(audio.duration, c.inPoint + c.duration * c.speed);
  const { beats, bpm } = detectBeats(audio, from, to);
  if (!beats.length) {
    st.toast('No clear rhythmic beats detected in this clip');
    return [];
  }
  const markersT = beats.map((b) => Number(srcToTimelineTime(c, b).toFixed(3)));
  st.commit((p) => {
    const merged = [...(p.markers ?? [])];
    for (const m of markersT) {
      if (!merged.some((x) => Math.abs(x - m) < 0.12)) merged.push(m);
    }
    merged.sort((a, b) => a - b);
    return { ...p, markers: merged };
  });
  st.toast(`Added ${markersT.length} beat markers${bpm ? ` (~${bpm} BPM)` : ''}`, 'ok');
  return markersT;
}

export function sliceClipAtBeats(clipId: string) {
  const st = getState();
  const c = st.project.clips.find((x) => x.id === clipId);
  if (!c) return;
  let cuts = (st.project.markers ?? []).filter((m) => m > c.start + 0.12 && m < clipEnd(c) - 0.12);
  if (!cuts.length) {
    cuts = detectClipBeats(clipId).filter((m) => m > c.start + 0.12 && m < clipEnd(c) - 0.12);
  }
  if (!cuts.length) {
    st.toast('Place markers or run Beat Detect inside this clip first');
    return;
  }
  cuts.sort((a, b) => a - b);
  let targetId = clipId;
  for (const cutT of cuts) {
    const cur = getState();
    const target = cur.project.clips.find((x) => x.id === targetId);
    if (!target || cutT <= target.start + 0.08 || cutT >= clipEnd(target) - 0.08) continue;
    cur.select([targetId]);
    cur.setTime(cutT);
    cur.splitAtPlayhead();
    const after = getState();
    if (after.selection[0]) targetId = after.selection[0];
  }
  getState().toast(`Sliced clip at ${cuts.length} beat${cuts.length > 1 ? 's' : ''}`, 'ok');
}

export function autoDuckMusic(musicClipId: string) {
  const st = getState();
  const music = st.project.clips.find((c) => c.id === musicClipId);
  if (!music) return;
  const intervals: [number, number][] = [];
  for (const other of st.project.clips) {
    if (other.id === music.id || (other.type !== 'video' && other.type !== 'audio') || other.muted) continue;
    if (other.start >= clipEnd(music) || clipEnd(other) <= music.start) continue;
    const audio = other.assetId ? runtime.get(other.assetId)?.audio : null;
    if (!audio) continue;
    const from = other.inPoint;
    const to = Math.min(audio.duration, other.inPoint + other.duration * other.speed);
    const ranges = detectSpeechRanges(audio, from, to, 0.35, 0.12, 0.08);
    for (const r of ranges) {
      const a = srcToTimelineTime(other, r.s);
      const b = srcToTimelineTime(other, r.e);
      intervals.push([Math.min(a, b), Math.max(a, b)]);
    }
  }
  if (!intervals.length) {
    st.toast('No overlapping dialogue found to duck under');
    return;
  }
  intervals.sort((a, b) => a[0] - b[0]);
  const merged: [number, number][] = [];
  for (const iv of intervals) {
    const last = merged[merged.length - 1];
    if (last && iv[0] - last[1] <= 0.45) last[1] = Math.max(last[1], iv[1]);
    else merged.push([...iv]);
  }
  const hi = music.volume || 1;
  const lo = hi * 0.25;
  const kfs: Keyframe[] = [];
  for (const [ts, te] of merged) {
    const l0 = clamp(ts - music.start, 0, music.duration);
    const l1 = clamp(te - music.start, 0, music.duration);
    if (l1 - l0 < 0.08) continue;
    kfs.push({ t: Math.max(0, l0 - 0.22), v: hi, ease: 'easeInOut' });
    kfs.push({ t: l0, v: lo, ease: 'linear' });
    kfs.push({ t: l1, v: lo, ease: 'easeInOut' });
    kfs.push({ t: Math.min(music.duration, l1 + 0.32), v: hi, ease: 'linear' });
  }
  if (!kfs.length) return;
  kfs.sort((a, b) => a.t - b.t);
  st.updateClip(musicClipId, { keyframes: { ...music.keyframes, volume: kfs } });
  st.toast(`Auto-ducked under ${merged.length} speech segment${merged.length > 1 ? 's' : ''}`, 'ok');
}

export async function saveFrameSnapshot() {
  const st = getState();
  const blob = await engine.captureSnapshot();
  if (!blob) {
    st.toast('Could not capture frame', 'error');
    return;
  }
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${st.project.name || 'frame'}-${st.time.toFixed(2)}s.png`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
  st.toast('Saved PNG frame snapshot', 'ok');
}

export async function addColorMatte(color: string, name = 'Color Matte', overlay = false) {
  const st = getState();
  const cv = document.createElement('canvas');
  cv.width = Math.max(32, Math.round(st.project.width / 2));
  cv.height = Math.max(32, Math.round(st.project.height / 2));
  const ctx = cv.getContext('2d')!;
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, cv.width, cv.height);
  const blob = await new Promise<Blob | null>((r) => cv.toBlob(r, 'image/png'));
  if (!blob) return;
  const asset = await importFile(blob, `${name} (${color}).png`, true);
  if (!asset) return;
  getState().addClipFromAsset(asset.id, { at: getState().time, overlay, patch: { name, fit: 'cover', scale: 1, duration: 3 } });
}
