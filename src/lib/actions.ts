import type { AnimProp, Clip, Ease, Keyframe, Project, Track, TransitionType, VideoEffectType } from '../types';
import { clipSourceTime, previousAdjacent } from './anim';
import { analyzeSilences, detectBeats, detectSpeechRanges, ensureDenoised, getReversedAudio, type BeatPoint, type SilenceAnalysisOptions } from './audio';
import { DEFAULT_CROP, DEFAULT_EFFECT, DEFAULT_FILTERS, DEFAULT_STYLE, findLookPreset } from './defaults';
import { engine } from './engine';
import { bumpMedia, importFile } from './media';
import { runtime } from './runtime';
import { clipEnd, clipValue, evalKeyframes, getState, MIN_CLIP, projectDuration } from './store';
import { clamp, EPS, uid } from './util';

export type SilenceRemovalMode = 'sync' | 'clip' | 'all';
export type BeatDensity = 'all' | 'every2' | 'downbeat' | 'strong';
export type BeatTargetScope = 'selected' | 'main' | 'allVideo' | 'audio';

export interface TimelineSilenceAnalysis {
  clipId: string;
  silences: { s: number; e: number; dur: number }[];
  keep: { s: number; e: number }[];
  keptSec: number;
  removedSec: number;
  totalSec: number;
}

export interface TimelineBeatAnalysis {
  clipId: string;
  bpm: number;
  points: BeatPoint[];
  clipStart: number;
  clipEnd: number;
}

function getEffectiveAudio(clip: Clip): AudioBuffer | null {
  if (!clip.assetId) return null;
  const rt = runtime.get(clip.assetId);
  const raw = clip.denoise && rt?.denoised ? rt.denoised : rt?.audio;
  if (!raw) return null;
  return clip.reversed ? getReversedAudio(raw) : raw;
}

function sliceClipInterval(clip: Clip, tlStart: number, tlEnd: number, newStart: number, isFirst: boolean, isLast: boolean, keepId: boolean): Clip {
  const l0 = clamp(tlStart - clip.start, 0, clip.duration);
  const l1 = clamp(tlEnd - clip.start, 0, clip.duration);
  const dur = Math.max(MIN_CLIP, l1 - l0);
  const isMed = clip.type === 'video' || clip.type === 'audio';
  const nextKf: Clip['keyframes'] = {};
  for (const prop of Object.keys(clip.keyframes) as AnimProp[]) {
    const kfs = clip.keyframes[prop];
    if (!kfs?.length) continue;
    const v0 = evalKeyframes(kfs, l0, clip[prop] ?? 0);
    const v1 = evalKeyframes(kfs, l1, clip[prop] ?? 0);
    const mid = kfs.filter((k) => k.t > l0 + EPS && k.t < l1 - EPS).map((k) => ({ ...k, t: k.t - l0 }));
    const ease0 = kfs.filter((k) => k.t <= l0).pop()?.ease ?? 'linear';
    nextKf[prop] = [{ t: 0, v: v0, ease: ease0 }, ...mid, { t: dur, v: v1, ease: 'linear' as Ease }];
  }
  const part: Clip = {
    ...clip,
    id: keepId ? clip.id : uid('c_'),
    start: newStart,
    duration: dur,
    inPoint: isMed ? (clip.reversed ? clip.inPoint + (clip.duration - l1) * clip.speed : clip.inPoint + l0 * clip.speed) : 0,
    keyframes: nextKf,
    fadeIn: isFirst ? clip.fadeIn : 0,
    fadeOut: isLast ? clip.fadeOut : 0,
    transitionIn: isFirst ? clip.transitionIn : null,
    animIn: isFirst ? clip.animIn : 'none',
    animOut: isLast ? clip.animOut : 'none',
  };
  if (clip.words?.length) {
    const wSub = clip.words.filter((w) => (w.start + w.end) * 0.5 >= l0 - 0.02 && (w.start + w.end) * 0.5 <= l1 + 0.02);
    part.words = wSub.map((w) => ({ ...w, start: Math.max(0, w.start - l0), end: Math.min(dur, w.end - l0) }));
    if (part.words.length) part.text = part.words.map((w) => w.text).join(' ');
  }
  return part;
}

/** Split one clip into multiple non-overlapping pieces at the sorted timeline cut times in one step. */
function splitClipAtMany(c: Clip, cutTimes: number[]): Clip[] {
  const cuts = cutTimes.filter((t) => t > c.start + MIN_CLIP && t < clipEnd(c) - MIN_CLIP).sort((a, b) => a - b);
  if (!cuts.length) return [c];
  const bounds: number[] = [c.start];
  for (const t of cuts) {
    if (t - bounds[bounds.length - 1] >= MIN_CLIP) bounds.push(t);
  }
  if (clipEnd(c) - bounds[bounds.length - 1] < MIN_CLIP) bounds.pop();
  bounds.push(clipEnd(c));
  if (bounds.length <= 2) return [c];
  const last = bounds.length - 2;
  const out: Clip[] = [];
  for (let i = 0; i < bounds.length - 1; i++) {
    out.push(sliceClipInterval(c, bounds[i], bounds[i + 1], bounds[i], i === 0, i === last, i === 0));
  }
  return out;
}

/** Subtract sorted silent intervals from `[a, b]` -> remaining timeline intervals. */
function subtractSilences(a: number, b: number, silences: { s: number; e: number }[]): { s: number; e: number }[] {
  let rem: { s: number; e: number }[] = [{ s: a, e: b }];
  for (const sil of silences) {
    if (sil.e <= a + EPS || sil.s >= b - EPS) continue;
    const next: { s: number; e: number }[] = [];
    for (const r of rem) {
      if (sil.e <= r.s + EPS || sil.s >= r.e - EPS) {
        next.push(r);
        continue;
      }
      if (sil.s - r.s >= MIN_CLIP) next.push({ s: r.s, e: sil.s });
      if (r.e - sil.e >= MIN_CLIP) next.push({ s: sil.e, e: r.e });
    }
    rem = next;
  }
  return rem;
}

export function analyzeClipSilences(clipId: string, opts: SilenceAnalysisOptions = {}): TimelineSilenceAnalysis | null {
  const st = getState();
  const clip = st.project.clips.find((c) => c.id === clipId);
  if (!clip) return null;
  const buf = getEffectiveAudio(clip);
  if (!buf) return null;

  const minSil = clamp(opts.minSilence ?? 0.45, 0.08, 15);
  const pad = clamp(opts.pad ?? 0.08, 0, 0.5);
  const span = clip.duration * clip.speed;
  const from = clip.reversed ? Math.max(0, buf.duration - (clip.inPoint + span)) : clip.inPoint;
  const to = clip.reversed ? Math.min(buf.duration, buf.duration - clip.inPoint) : Math.min(buf.duration, clip.inPoint + span);

  const raw = analyzeSilences(buf, from, to, {
    ...opts,
    minSilence: minSil * clip.speed,
    pad: pad * clip.speed,
  });

  const toTl = (srcT: number) => srcToTimelineTime(clip, clip.reversed ? buf.duration - srcT : srcT);
  const keep = raw.keep
    .map((r) => {
      const a = toTl(r.s);
      const b = toTl(r.e);
      return { s: Math.min(a, b), e: Math.max(a, b) };
    })
    .filter((r) => r.e - r.s >= MIN_CLIP)
    .sort((a, b) => a.s - b.s);

  const silences: { s: number; e: number; dur: number }[] = [];
  let cursor = clip.start;
  for (const k of keep) {
    if (k.s - cursor >= 0.05) silences.push({ s: cursor, e: k.s, dur: k.s - cursor });
    cursor = Math.max(cursor, k.e);
  }
  const endT = clipEnd(clip);
  if (endT - cursor >= 0.05) silences.push({ s: cursor, e: endT, dur: endT - cursor });

  const keptSec = keep.reduce((m, r) => m + (r.e - r.s), 0);
  const removedSec = Math.max(0, clip.duration - keptSec);
  return {
    clipId,
    silences,
    keep,
    keptSec,
    removedSec,
    totalSec: clip.duration,
  };
}

export interface RemoveSilenceParams extends SilenceAnalysisOptions {
  refClipId?: string;
  mode?: SilenceRemovalMode;
}

/**
 * Remove silences for Video, Audio, or synchronized Video + Audio.
 * In `sync` mode, slices BOTH visual and audio clips overlapping the speech clip together and ripples all affected tracks in sync.
 */
export function removeSilencesSmart(params: RemoveSilenceParams = {}) {
  const st = getState();
  const minSil = clamp(params.minSilence ?? 0.45, 0.08, 15);
  const mode: SilenceRemovalMode = params.mode ?? 'sync';

  const pickRefClip = (): Clip | undefined => {
    if (params.refClipId) return st.project.clips.find((c) => c.id === params.refClipId);
    const selAudio = st.project.clips.find((c) => st.selection.includes(c.id) && (c.type === 'video' || c.type === 'audio') && !c.muted && getEffectiveAudio(c));
    if (selAudio) return selAudio;
    const anyUnder = st.project.clips.find((c) => (c.type === 'video' || c.type === 'audio') && !c.muted && st.time >= c.start && st.time < clipEnd(c) && getEffectiveAudio(c));
    if (anyUnder) return anyUnder;
    return st.project.clips.find((c) => (c.type === 'video' || c.type === 'audio') && !c.muted && getEffectiveAudio(c));
  };

  if (mode === 'all') {
    const targets = st.project.clips
      .filter((c) => (c.type === 'video' || c.type === 'audio') && !c.muted && getEffectiveAudio(c))
      .sort((a, b) => b.start - a.start);
    if (!targets.length) {
      st.toast('No audio-bearing clips ready to analyse', 'error');
      return 0;
    }
    let totalCutCount = 0;
    let totalRemoved = 0;
    const locked = new Set(st.project.tracks.filter((t) => t.locked).map((t) => t.id));
    const analyses = new Map<string, TimelineSilenceAnalysis>();
    for (const c of targets) {
      if (locked.has(c.trackId)) continue;
      const a = analyzeClipSilences(c.id, params);
      if (a && a.silences.length && a.removedSec >= 0.08) analyses.set(c.id, a);
    }
    if (!analyses.size) {
      st.toast(`No silences >= ${minSil.toFixed(2)}s found`);
      return 0;
    }
    // Apply per track from right to left inside one undoable commit
    st.commit((p) => {
      let clips = [...p.clips];
      const byTrack = new Map<string, TimelineSilenceAnalysis[]>();
      for (const a of analyses.values()) {
        const c = clips.find((x) => x.id === a.clipId);
        if (!c) continue;
        const arr = byTrack.get(c.trackId) ?? [];
        arr.push(a);
        byTrack.set(c.trackId, arr);
      }
      for (const [trackId, list] of byTrack.entries()) {
        list.sort((a, b) => {
          const ca = clips.find((x) => x.id === a.clipId)!;
          const cb = clips.find((x) => x.id === b.clipId)!;
          return cb.start - ca.start;
        });
        for (const a of list) {
          const old = clips.find((x) => x.id === a.clipId);
          if (!old || !a.keep.length) continue;
          let cursor = old.start;
          const last = a.keep.length - 1;
          const parts = a.keep.map((r, i) => {
            const pClip = sliceClipInterval(old, r.s, r.e, cursor, i === 0, i === last, i === 0);
            cursor += pClip.duration;
            return pClip;
          });
          const removed = old.duration - parts.reduce((m, k) => m + k.duration, 0);
          totalRemoved += removed;
          totalCutCount += a.silences.length;
          clips = clips
            .filter((c) => c.id !== old.id)
            .map((c) => (c.trackId === trackId && c.start >= clipEnd(old) - EPS ? { ...c, start: Math.max(0, c.start - removed) } : c));
          clips.push(...parts);
        }
      }
      return { ...p, clips };
    });
    getState().toast(`Removed ${totalCutCount} pause${totalCutCount > 1 ? 's' : ''} · ${totalRemoved.toFixed(1)}s shorter`, 'ok');
    return totalCutCount;
  }

  const ref = pickRefClip();
  if (!ref || !getEffectiveAudio(ref)) {
    st.toast('Select a video or audio clip with audio (or wait for decoding)', 'error');
    return 0;
  }

  const analysis = analyzeClipSilences(ref.id, params);
  if (!analysis) {
    st.toast('No audio found to analyse', 'error');
    return 0;
  }
  if (!analysis.keep.length) {
    st.toast('This clip is completely silent — nothing to keep');
    return 0;
  }
  if (!analysis.silences.length || analysis.removedSec < 0.06) {
    st.toast(`No pauses >= ${minSil.toFixed(2)}s found`);
    return 0;
  }

  if (mode === 'clip') {
    let cursor = ref.start;
    const last = analysis.keep.length - 1;
    const parts = analysis.keep.map((r, i) => {
      const part = sliceClipInterval(ref, r.s, r.e, cursor, i === 0, i === last, i === 0);
      cursor += part.duration;
      return part;
    });
    st.replaceClipWith(ref.id, parts);
    st.toast(`Cut ${analysis.silences.length} pause${analysis.silences.length > 1 ? 's' : ''} · ${analysis.removedSec.toFixed(1)}s shorter`, 'ok');
    return analysis.silences.length;
  }

  // mode === 'sync': warp Video + Audio (+ overlapping layers) synchronously across the silence intervals
  const winStart = ref.start;
  const winEnd = clipEnd(ref);
  const sils = analysis.silences;
  const totalRemoved = sils.reduce((m, s) => m + (s.e - s.s), 0);
  const warp = (t: number): number => {
    let del = 0;
    for (const s of sils) {
      if (t <= s.s) break;
      del += Math.min(t, s.e) - s.s;
    }
    return Math.max(0, t - del);
  };

  const locked = new Set(st.project.tracks.filter((t) => t.locked).map((t) => t.id));
  const newSel: string[] = [];

  st.commit((p) => {
    const affectedTracks = new Set<string>([ref.trackId]);
    for (const c of p.clips) {
      if (locked.has(c.trackId)) continue;
      if (c.start < winEnd - 0.02 && clipEnd(c) > winStart + 0.02) affectedTracks.add(c.trackId);
    }

    const nextClips: Clip[] = [];
    for (const c of p.clips) {
      if (locked.has(c.trackId) || !affectedTracks.has(c.trackId)) {
        nextClips.push(c);
        continue;
      }
      const cEnd = clipEnd(c);
      if (cEnd <= winStart + EPS) {
        nextClips.push(c);
      } else if (c.start >= winEnd - EPS) {
        nextClips.push({ ...c, start: Math.max(0, c.start - totalRemoved) });
      } else {
        const kept = subtractSilences(c.start, cEnd, sils);
        if (!kept.length) continue;
        const last = kept.length - 1;
        kept.forEach((iv, i) => {
          const piece = sliceClipInterval(c, iv.s, iv.e, warp(iv.s), i === 0, i === last, i === 0);
          nextClips.push(piece);
          if (c.id === ref.id && i === 0) newSel.push(piece.id);
        });
      }
    }

    const markers = (p.markers ?? []).map((m) => (m >= winEnd ? Math.max(0, m - totalRemoved) : warp(m)));
    return { ...p, clips: nextClips, markers };
  });

  if (newSel.length) getState().select(newSel);
  getState().toast(`Synced Video + Audio: cut ${sils.length} pause${sils.length > 1 ? 's' : ''} · ${totalRemoved.toFixed(1)}s shorter`, 'ok');
  return sils.length;
}

export function cutSilences(clipId: string, minSilence = 0.45, opts: SilenceAnalysisOptions = {}) {
  return removeSilencesSmart({ ...opts, refClipId: clipId, minSilence, mode: 'clip' });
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

/** Non-destructive CapCut filter assignment: sets `look` & `lookIntensity` while preserving manual `filters` adjustments. */
export function applyLook(lookId: string, ids: string[], intensity?: number) {
  if (!ids.length) return;
  if (lookId === 'none') {
    getState().updateClips(ids, () => ({ look: 'none', lookIntensity: 100 }));
    return;
  }
  const preset = findLookPreset(lookId);
  if (!preset) return;
  getState().updateClips(ids, (c) => ({
    look: lookId,
    lookIntensity: intensity !== undefined ? clamp(intensity, 0, 100) : c.look && c.look !== 'none' && c.look !== 'custom' ? (c.lookIntensity ?? 100) : 100,
  }));
}

export function setLookIntensity(intensity: number, ids: string[], coalesce = true) {
  if (!ids.length) return;
  const v = clamp(intensity, 0, 100);
  getState().updateClips(ids, () => ({ lookIntensity: v }), coalesce ? { coalesce: 'lookint:' + ids[0] } : undefined);
}

export function resetLook(ids: string[]) {
  if (!ids.length) return;
  getState().updateClips(ids, () => ({ look: 'none', lookIntensity: 100 }));
}

export function applyEffectToTargets(type: VideoEffectType, intensity = 60, speed = 50, ids?: string[]) {
  const targets = ids ?? visualOrAdjTargets();
  if (!targets.length) {
    getState().toast('Select a clip or move the playhead over one first');
    return;
  }
  getState().updateClips(targets, (c) => {
    const prev = c.effect;
    const isGlow = type === 'glow';
    const nextIntensity = isGlow && prev?.type !== 'glow' ? 85 : intensity;
    return {
      effect: {
        ...(prev ?? DEFAULT_EFFECT),
        type,
        intensity: nextIntensity,
        speed,
        scattering: prev?.scattering ?? 55,
        threshold: prev?.threshold ?? 45,
        glowColor: prev?.glowColor ?? '#ffffff',
        preserveAlpha: prev?.preserveAlpha ?? true,
      },
    };
  });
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
    lookIntensity: c.lookIntensity ?? 100,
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
      lookIntensity: attrs.lookIntensity ?? c.lookIntensity,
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
      lookIntensity: c.lookIntensity ?? 100,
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

export function analyzeClipBeats(clipId: string, sensitivity = 60): TimelineBeatAnalysis | null {
  const st = getState();
  const c = st.project.clips.find((x) => x.id === clipId);
  if (!c) return null;
  const buf = getEffectiveAudio(c);
  if (!buf) return null;

  const span = c.duration * c.speed;
  const from = c.reversed ? Math.max(0, buf.duration - (c.inPoint + span)) : c.inPoint;
  const to = c.reversed ? Math.min(buf.duration, buf.duration - c.inPoint) : Math.min(buf.duration, c.inPoint + span);

  const res = detectBeats(buf, from, to, sensitivity);
  const mapped: BeatPoint[] = [];
  const rawPts = res.points
    .map((pt) => ({
      ...pt,
      t: Number(srcToTimelineTime(c, c.reversed ? buf.duration - pt.t : pt.t).toFixed(3)),
    }))
    .sort((a, b) => a.t - b.t);

  for (const pt of rawPts) {
    const prev = mapped[mapped.length - 1];
    if (!prev || pt.t - prev.t >= 0.08) mapped.push(pt);
    else if (pt.strength > prev.strength) mapped[mapped.length - 1] = pt;
  }

  return {
    clipId,
    bpm: res.bpm,
    points: mapped,
    clipStart: c.start,
    clipEnd: clipEnd(c),
  };
}

export function pickBeatTimes(points: BeatPoint[], density: BeatDensity): number[] {
  if (!points.length) return [];
  if (density === 'all') return points.map((p) => p.t);
  if (density === 'every2') return points.filter((_, i) => i % 2 === 0).map((p) => p.t);
  if (density === 'downbeat') {
    const db = points.filter((p) => p.downbeat).map((p) => p.t);
    return db.length ? db : points.filter((_, i) => i % 4 === 0).map((p) => p.t);
  }
  const strong = points.filter((p) => p.strength >= 0.62).map((p) => p.t);
  return strong.length ? strong : points.filter((_, i) => i % 2 === 0).map((p) => p.t);
}

function resolveBeatTargets(p: Project, selection: string[], scope: BeatTargetScope): Clip[] {
  const locked = new Set(p.tracks.filter((t) => t.locked).map((t) => t.id));
  const videoTracks = p.tracks.filter((t) => t.kind === 'video');
  const mainTrack = videoTracks.find((t) => t.name === 'Main') ?? videoTracks[videoTracks.length - 1];

  if (scope === 'selected') {
    const sel = p.clips.filter((c) => selection.includes(c.id) && !locked.has(c.trackId));
    if (sel.length) return sel;
  }
  if (scope === 'audio') {
    return p.clips.filter((c) => c.type === 'audio' && !locked.has(c.trackId));
  }
  if (scope === 'allVideo') {
    return p.clips.filter((c) => (c.type === 'video' || c.type === 'image') && !locked.has(c.trackId));
  }
  if (mainTrack && !locked.has(mainTrack.id)) {
    const onMain = p.clips.filter((c) => c.trackId === mainTrack.id && (c.type === 'video' || c.type === 'image'));
    if (onMain.length) return onMain;
  }
  return p.clips.filter((c) => (c.type === 'video' || c.type === 'image') && !locked.has(c.trackId));
}

function ensureFreeOverlayTrack(p: Project, spans: { start: number; duration: number }[]): [Project, Track] {
  const locked = new Set(p.tracks.filter((t) => t.locked).map((t) => t.id));
  const videoTracks = p.tracks.filter((t) => t.kind === 'video');
  const mainTrack = videoTracks.find((t) => t.name === 'Main') ?? videoTracks[videoTracks.length - 1];
  const overlays = videoTracks.filter((t) => t.id !== mainTrack?.id && !locked.has(t.id));

  for (const tr of [...overlays].reverse()) {
    const onTr = p.clips.filter((c) => c.trackId === tr.id);
    const conflict = spans.some((sp) => onTr.some((c) => sp.start < clipEnd(c) - EPS && sp.start + sp.duration > c.start + EPS));
    if (!conflict) return [p, tr];
  }

  let idx = 1;
  while (p.tracks.some((t) => t.name === `Overlay ${idx}`)) idx++;
  const track: Track = { id: uid('t_'), kind: 'video', name: `Overlay ${idx}`, muted: false, hidden: false, locked: false };
  const tracks = [...p.tracks];
  const insertIdx = tracks.findIndex((t) => t.kind === 'video');
  tracks.splice(insertIdx >= 0 ? insertIdx : 0, 0, track);
  return [{ ...p, tracks }, track];
}

export function setBeatMarkers(beatTimes: number[], replace = true) {
  const st = getState();
  const clean = [...beatTimes].map((t) => Number(t.toFixed(3))).sort((a, b) => a - b);
  st.commit((p) => {
    const merged = replace ? [] : [...(p.markers ?? [])];
    for (const m of clean) {
      if (!merged.some((x) => Math.abs(x - m) < 0.08)) merged.push(m);
    }
    merged.sort((a, b) => a - b);
    return { ...p, markers: merged };
  });
  st.toast(clean.length ? `Placed ${clean.length} beat marker${clean.length > 1 ? 's' : ''}` : 'Cleared beat markers', 'ok');
}

export function jumpBeat(beatTimes: number[], dir: -1 | 1) {
  const times = beatTimes.length ? [...beatTimes].sort((a, b) => a - b) : [...(getState().project.markers ?? [])].sort((a, b) => a - b);
  if (!times.length) {
    getState().toast('Detect beats first');
    return;
  }
  const now = getState().time;
  const hit = dir > 0 ? times.find((t) => t > now + 0.025) : [...times].reverse().find((t) => t < now - 0.025);
  if (hit !== undefined) engine.seek(hit);
}

/** Slice target clips cleanly across all provided beat timestamps in a single undoable commit. */
export function sliceAtBeatTimes(beatTimes: number[], scope: BeatTargetScope = 'main'): number {
  const st = getState();
  const sorted = [...beatTimes].sort((a, b) => a - b);
  if (!sorted.length) {
    st.toast('Detect beats first');
    return 0;
  }
  let cutCount = 0;
  const newSel: string[] = [];
  st.commit((p) => {
    const targets = resolveBeatTargets(p, st.selection, scope);
    const targetIds = new Set(targets.map((c) => c.id));
    if (!targetIds.size) return p;
    const nextClips: Clip[] = [];
    for (const c of p.clips) {
      if (!targetIds.has(c.id)) {
        nextClips.push(c);
        continue;
      }
      const parts = splitClipAtMany(c, sorted);
      if (parts.length > 1) {
        cutCount += parts.length - 1;
        newSel.push(parts[0].id);
      }
      nextClips.push(...parts);
    }
    if (!cutCount) return p;
    return { ...p, clips: nextClips };
  });
  if (!cutCount) {
    st.toast('No target clips crossed the beat timestamps');
    return 0;
  }
  if (newSel.length) st.select([newSel[0]]);
  st.toast(`Cut at ${cutCount} beat${cutCount > 1 ? 's' : ''}`, 'ok');
  return cutCount;
}

/** Cycle CapCut Filter presets across beat segments — either directly on sliced visual clips or via an Overlay Filter track. */
export function applyFiltersAtBeats(
  beatTimes: number[],
  opts: { lookIds: string[]; mode?: 'cycle' | 'adjLayers'; intensity?: number; scope?: BeatTargetScope },
): number {
  const st = getState();
  const sorted = [...beatTimes].sort((a, b) => a - b);
  const lookIds = opts.lookIds.filter((id) => id === 'none' || !!findLookPreset(id));
  if (!sorted.length || !lookIds.length) {
    st.toast('Detect beats and select at least one filter');
    return 0;
  }
  const intensity = clamp(opts.intensity ?? 100, 5, 100);
  const mode = opts.mode ?? 'cycle';

  if (mode === 'adjLayers') {
    const tlEnd = Math.max(projectDuration(st.project), sorted[sorted.length - 1] + 0.5);
    const gaps: number[] = [];
    for (let i = 1; i < sorted.length; i++) gaps.push(sorted[i] - sorted[i - 1]);
    gaps.sort((a, b) => a - b);
    const medGap = gaps.length ? gaps[Math.floor(gaps.length / 2)] : 0.5;

    const spans: { start: number; duration: number; lookId: string }[] = [];
    for (let i = 0; i < sorted.length; i++) {
      const a = sorted[i];
      const b = i < sorted.length - 1 ? sorted[i + 1] : Math.min(tlEnd, a + medGap);
      const dur = Math.max(MIN_CLIP, b - a);
      spans.push({ start: a, duration: dur, lookId: lookIds[i % lookIds.length] });
    }
    if (!spans.length) return 0;

    st.commit((p) => {
      const [np, tr] = ensureFreeOverlayTrack(p, spans);
      const made: Clip[] = spans.map((sp) => {
        const preset = findLookPreset(sp.lookId);
        return {
          id: uid('c_'),
          trackId: tr.id,
          type: 'adjustment',
          name: `Beat · ${preset?.name ?? sp.lookId}`,
          start: sp.start,
          duration: sp.duration,
          inPoint: 0,
          speed: 1,
          x: 0,
          y: 0,
          scale: 1,
          rotation: 0,
          perspX: 0,
          perspY: 0,
          opacity: 1,
          fit: 'contain',
          flipH: false,
          flipV: false,
          radius: 0,
          blend: 'normal',
          look: sp.lookId,
          lookIntensity: intensity,
          removeBg: false,
          transitionIn: null,
          animIn: 'none',
          animOut: 'none',
          animLoop: 'none',
          animDur: 0.2,
          volume: 1,
          pan: 0,
          muted: false,
          fadeIn: 0,
          fadeOut: 0,
          denoise: false,
          enhance: false,
          normalize: false,
          voiceEffect: 'none',
          speedRamp: 'none',
          reversed: false,
          text: '',
          filters: { ...DEFAULT_FILTERS },
          chroma: { enabled: false, color: '#00d639', similarity: 0.22, smoothness: 0.1 },
          crop: { ...DEFAULT_CROP },
          effect: { ...DEFAULT_EFFECT },
          keyframes: {},
          style: { ...DEFAULT_STYLE },
        } as Clip;
      });
      return { ...np, clips: [...np.clips, ...made] };
    });
    st.toast(`Added ${spans.length} beat filter layers`, 'ok');
    return spans.length;
  }

  // 'cycle' mode: slice visual clips on beats and assign consecutive CapCut filters
  let segCount = 0;
  st.commit((p) => {
    const targets = resolveBeatTargets(p, st.selection, opts.scope ?? 'main').filter((c) => c.type === 'video' || c.type === 'image');
    const targetIds = new Set(targets.map((c) => c.id));
    if (!targetIds.size) return p;

    const splitResult = new Map<string, Clip[]>();
    const allSegments: Clip[] = [];
    for (const c of p.clips) {
      if (!targetIds.has(c.id)) continue;
      const parts = splitClipAtMany(c, sorted);
      splitResult.set(c.id, parts);
      allSegments.push(...parts);
    }
    allSegments.sort((a, b) => a.start - b.start);
    const assigned = new Map<string, string>();
    allSegments.forEach((seg, idx) => {
      // Only assign looks to clips touched by the beat range
      const lastBeat = sorted[sorted.length - 1];
      if (clipEnd(seg) >= sorted[0] - 0.05 && seg.start <= lastBeat + 1.5) {
        assigned.set(seg.id, lookIds[idx % lookIds.length]);
      }
    });
    segCount = assigned.size;
    if (!segCount) return p;

    const nextClips: Clip[] = [];
    for (const c of p.clips) {
      const parts = splitResult.get(c.id);
      if (!parts) {
        nextClips.push(c);
        continue;
      }
      for (const part of parts) {
        const lid = assigned.get(part.id);
        nextClips.push(lid ? { ...part, look: lid, lookIntensity: intensity } : part);
      }
    }
    return { ...p, clips: nextClips };
  });
  if (!segCount) {
    st.toast('No video clips found under those beat positions');
    return 0;
  }
  st.toast(`Applied CapCut filters across ${segCount} beat clips`, 'ok');
  return segCount;
}

/** Add punchy scale pulse keyframes at every beat timestamp on target visual clips. */
export function applyBeatZoom(beatTimes: number[], opts: { scope?: BeatTargetScope; amount?: number; decay?: number } = {}): number {
  const st = getState();
  const sorted = [...beatTimes].sort((a, b) => a - b);
  if (!sorted.length) {
    st.toast('Detect beats first');
    return 0;
  }
  const amount = clamp(opts.amount ?? 0.14, 0.03, 0.45);
  const decay = clamp(opts.decay ?? 0.18, 0.06, 0.6);
  let pulsed = 0;

  st.commit((p) => {
    const targets = resolveBeatTargets(p, st.selection, opts.scope ?? 'main').filter((c) => c.type === 'video' || c.type === 'image');
    if (!targets.length) return p;
    const ids = new Set(targets.map((c) => c.id));
    const clips = p.clips.map((c) => {
      if (!ids.has(c.id)) return c;
      const inClip = sorted.filter((b) => b >= c.start + 0.02 && b <= clipEnd(c) - 0.03);
      if (!inClip.length) return c;
      const base = c.scale || 1;
      const kfs: Keyframe[] = [{ t: 0, v: base, ease: 'linear' }];
      for (let i = 0; i < inClip.length; i++) {
        const lt = inClip[i] - c.start;
        const nextBeatLt = i < inClip.length - 1 ? inClip[i + 1] - c.start : c.duration;
        const pre = Math.max(kfs[kfs.length - 1].t + 0.01, lt - 0.02);
        const peak = Math.min(c.duration - 0.01, lt + 0.015);
        const end = Math.min(nextBeatLt - 0.025, lt + decay, c.duration);
        if (peak > pre + 0.005) {
          kfs.push({ t: pre, v: base, ease: 'easeOut' });
          kfs.push({ t: peak, v: base * (1 + amount), ease: 'easeOut' });
          if (end > peak + 0.02) kfs.push({ t: end, v: base, ease: 'linear' });
          pulsed++;
        }
      }
      return { ...c, keyframes: { ...c.keyframes, scale: kfs } };
    });
    return pulsed ? { ...p, clips } : p;
  });

  if (!pulsed) {
    st.toast('No video clips intersect those beats');
    return 0;
  }
  st.toast(`Added zoom pulse on ${pulsed} beat${pulsed > 1 ? 's' : ''}`, 'ok');
  return pulsed;
}

/** Add transitions cleanly at beat cuts (optionally cutting at beats first). */
export function applyBeatTransitions(
  beatTimes: number[],
  opts: { transition: TransitionType; duration?: number; scope?: BeatTargetScope; cutFirst?: boolean },
): number {
  const st = getState();
  const sorted = [...beatTimes].sort((a, b) => a - b);
  if (!sorted.length) {
    st.toast('Detect beats first');
    return 0;
  }
  const reqDur = clamp(opts.duration ?? 0.25, 0.1, 1.5);
  let applied = 0;

  st.commit((p) => {
    const targets = resolveBeatTargets(p, st.selection, opts.scope ?? 'main').filter((c) => c.type === 'video' || c.type === 'image');
    const targetIds = new Set(targets.map((c) => c.id));
    if (!targetIds.size) return p;

    let clips: Clip[] = [];
    for (const c of p.clips) {
      if (targetIds.has(c.id) && opts.cutFirst !== false) {
        clips.push(...splitClipAtMany(c, sorted));
      } else {
        clips.push(c);
      }
    }

    const byTrack = new Map<string, Clip[]>();
    for (const c of clips) {
      if (c.type !== 'video' && c.type !== 'image') continue;
      const arr = byTrack.get(c.trackId) ?? [];
      arr.push(c);
      byTrack.set(c.trackId, arr);
    }

    const patchIds = new Map<string, number>();
    for (const arr of byTrack.values()) {
      arr.sort((a, b) => a.start - b.start);
      for (let i = 1; i < arr.length; i++) {
        const prev = arr[i - 1];
        const cur = arr[i];
        if (Math.abs(clipEnd(prev) - cur.start) > 0.05) continue;
        if (sorted.some((b) => Math.abs(b - cur.start) <= 0.07)) {
          const maxSafe = Math.max(0.08, Math.min(prev.duration * 0.45, cur.duration * 0.45));
          patchIds.set(cur.id, Math.min(reqDur, maxSafe));
          applied++;
        }
      }
    }
    if (!applied) return p;
    clips = clips.map((c) => (patchIds.has(c.id) ? { ...c, transitionIn: { type: opts.transition, duration: patchIds.get(c.id)! } } : c));
    return { ...p, clips };
  });

  if (!applied) {
    st.toast('No beat cuts found to attach transitions');
    return 0;
  }
  st.toast(`Added ${applied} beat transition${applied > 1 ? 's' : ''}`, 'ok');
  return applied;
}

/** Place short beat-synced VFX adjustment pulses (flash, shake, glitch, zoomPulse, edgeGlow) on beats. */
export function applyBeatVfx(beatTimes: number[], opts: { effect: VideoEffectType; intensity?: number; duration?: number }): number {
  const st = getState();
  const sorted = [...beatTimes].sort((a, b) => a - b);
  if (!sorted.length || opts.effect === 'none') {
    st.toast('Detect beats and pick an effect');
    return 0;
  }
  const intensity = clamp(opts.intensity ?? 70, 10, 100);
  const reqDur = clamp(opts.duration ?? 0.22, 0.08, 0.6);

  const spans: { start: number; duration: number }[] = [];
  for (let i = 0; i < sorted.length; i++) {
    const gap = i < sorted.length - 1 ? sorted[i + 1] - sorted[i] : reqDur + 0.1;
    const dur = Math.max(MIN_CLIP, Math.min(reqDur, gap * 0.85));
    spans.push({ start: sorted[i], duration: dur });
  }
  if (!spans.length) return 0;

  st.commit((p) => {
    const [np, tr] = ensureFreeOverlayTrack(p, spans);
    const made: Clip[] = spans.map((sp) => ({
      id: uid('c_'),
      trackId: tr.id,
      type: 'adjustment',
      name: `Beat · ${opts.effect}`,
      start: sp.start,
      duration: sp.duration,
      inPoint: 0,
      speed: 1,
      x: 0,
      y: 0,
      scale: 1,
      rotation: 0,
      perspX: 0,
      perspY: 0,
      opacity: 1,
      fit: 'contain',
      flipH: false,
      flipV: false,
      radius: 0,
      blend: 'normal',
      look: 'none',
      lookIntensity: 100,
      removeBg: false,
      transitionIn: null,
      animIn: 'fade',
      animOut: 'fade',
      animLoop: 'none',
      animDur: Math.min(0.08, sp.duration * 0.35),
      volume: 1,
      pan: 0,
      muted: false,
      fadeIn: 0,
      fadeOut: 0,
      denoise: false,
      enhance: false,
      normalize: false,
      voiceEffect: 'none',
      speedRamp: 'none',
      reversed: false,
      text: '',
      filters: { ...DEFAULT_FILTERS },
      chroma: { enabled: false, color: '#00d639', similarity: 0.22, smoothness: 0.1 },
      crop: { ...DEFAULT_CROP },
      effect: {
        type: opts.effect,
        intensity,
        speed: 75,
        scattering: 62,
        threshold: 38,
        glowColor: '#ffffff',
        preserveAlpha: true,
      },
      keyframes: {},
      style: { ...DEFAULT_STYLE },
    } as Clip));
    return { ...np, clips: [...np.clips, ...made] };
  });
  st.toast(`Added ${spans.length} beat FX pulses`, 'ok');
  return spans.length;
}

export function detectClipBeats(clipId: string, sensitivity = 60): number[] {
  const st = getState();
  const res = analyzeClipBeats(clipId, sensitivity);
  if (!res) {
    st.toast('No audio found on this clip for beat detection', 'error');
    return [];
  }
  if (!res.points.length) {
    st.toast('No clear rhythmic beats detected in this clip');
    return [];
  }
  const markersT = res.points.map((p) => p.t);
  st.commit((p) => {
    const merged = [...(p.markers ?? [])];
    for (const m of markersT) {
      if (!merged.some((x) => Math.abs(x - m) < 0.08)) merged.push(m);
    }
    merged.sort((a, b) => a - b);
    return { ...p, markers: merged };
  });
  st.toast(`Added ${markersT.length} beat markers${res.bpm ? ` (~${res.bpm} BPM)` : ''}`, 'ok');
  return markersT;
}

export function sliceClipAtBeats(clipId: string) {
  const st = getState();
  const c = st.project.clips.find((x) => x.id === clipId);
  if (!c) return;
  let cuts = (st.project.markers ?? []).filter((m) => m > c.start + 0.08 && m < clipEnd(c) - 0.08);
  if (!cuts.length) {
    cuts = detectClipBeats(clipId).filter((m) => m > c.start + 0.08 && m < clipEnd(c) - 0.08);
  }
  if (!cuts.length) {
    st.toast('Place markers or run Beat Detect inside this clip first');
    return;
  }
  cuts.sort((a, b) => a - b);
  let cutCount = 0;
  let firstId = clipId;
  st.commit((p) => {
    const target = p.clips.find((x) => x.id === clipId);
    if (!target) return p;
    const parts = splitClipAtMany(target, cuts);
    if (parts.length <= 1) return p;
    cutCount = parts.length - 1;
    firstId = parts[0].id;
    return { ...p, clips: p.clips.flatMap((x) => (x.id === clipId ? parts : [x])) };
  });
  if (cutCount) {
    getState().select([firstId]);
    getState().toast(`Sliced clip at ${cutCount} beat${cutCount > 1 ? 's' : ''}`, 'ok');
  }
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
