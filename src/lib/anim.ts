import type { Clip, ClipAnim, LoopAnim, Project, Track, Transition } from '../types';
import { integrateSpeedRamp } from './defaults';
import { clipEnd, clipValue } from './store';
import { applyTracking } from './tracking/resolve';
import { backOut, bounceOut, clamp, EASE } from './util';

export interface Layer {
  clip: Clip;
  track: Track;
  localT: number;
  srcTime: number;
  x: number;
  y: number;
  scale: number;
  rotation: number;
  perspX: number;
  perspY: number;
  opacity: number;
  blurAdd: number;
  rgbAdd?: number;
  wipe: [number, number, number] | null;
  fade: [number, number, number, number];
  activeWord: number;
  reveal: number;
  /** true when this clip is only visible as the outgoing half of a transition */
  tail: boolean;
  /** corner pin: the layer's four corners on the canvas (TL, TR, BR, BL, project px) */
  quad?: number[];
}

export const wordCount = (text: string) => (text.trim() ? text.trim().split(/\s+/).length : 0);

function applyAnim(l: Layer, anim: ClipAnim, p: number, isText: boolean) {
  if (anim === 'none' || p >= 1) return;
  const clamped = clamp(p, 0, 1);
  const e = EASE.easeOut(clamped);
  switch (anim) {
    case 'fade':
      l.opacity *= clamped;
      break;
    case 'pop':
      l.scale *= 0.55 + 0.45 * backOut(clamped);
      l.opacity *= Math.min(1, clamped * 3);
      break;
    case 'bounce':
      l.scale *= 0.4 + 0.6 * bounceOut(clamped);
      l.opacity *= Math.min(1, clamped * 3);
      break;
    case 'shakeIn': {
      const env = 1 - e;
      l.x += Math.sin(clamped * 34) * 0.032 * env;
      l.y += Math.cos(clamped * 27) * 0.024 * env;
      l.rotation += Math.sin(clamped * 29) * 5.5 * env;
      l.scale *= 1.12 - 0.12 * e;
      l.opacity *= Math.min(1, clamped * 4);
      break;
    }
    case 'swing': {
      const env = 1 - e;
      l.rotation += Math.sin(clamped * Math.PI * 3.5) * 16 * env;
      l.scale *= 0.92 + 0.08 * e;
      l.opacity *= Math.min(1, clamped * 3);
      break;
    }
    case 'flip':
      l.perspY += (1 - e) * 65;
      l.scale *= 0.85 + 0.15 * e;
      l.opacity *= Math.min(1, clamped * 2.5);
      break;
    case 'slideUp':
      l.y += (1 - e) * 0.08;
      l.opacity *= Math.min(1, clamped * 1.6);
      break;
    case 'slideDown':
      l.y -= (1 - e) * 0.08;
      l.opacity *= Math.min(1, clamped * 1.6);
      break;
    case 'slideLeft':
      l.x += (1 - e) * 0.14;
      l.opacity *= Math.min(1, clamped * 1.6);
      break;
    case 'slideRight':
      l.x -= (1 - e) * 0.14;
      l.opacity *= Math.min(1, clamped * 1.6);
      break;
    case 'wipeRight':
      l.wipe = [1, 0, e];
      break;
    case 'zoom':
      l.scale *= 1.5 - 0.5 * e;
      l.opacity *= Math.min(1, clamped * 2);
      break;
    case 'spin':
      l.rotation += (1 - e) * -180;
      l.scale *= 0.4 + 0.6 * e;
      l.opacity *= Math.min(1, clamped * 2);
      break;
    case 'blur':
      l.blurAdd += (1 - e) * 45;
      l.opacity *= clamped;
      break;
    case 'typewriter':
      if (isText) l.reveal = Math.min(l.reveal, clamped);
      else l.opacity *= clamped;
      break;
  }
}

function applyLoopAnim(l: Layer, loop: LoopAnim | undefined, localT: number) {
  if (!loop || loop === 'none') return;
  const w = localT * Math.PI * 2;
  switch (loop) {
    case 'pulse':
      l.scale *= 1 + 0.06 * Math.sin(w * 1.6);
      break;
    case 'float':
      l.y += 0.018 * Math.sin(w * 0.8);
      break;
    case 'swing':
      l.rotation += 6 * Math.sin(w * 1.1);
      break;
    case 'wobble':
      l.scale *= 1 + 0.045 * Math.sin(w * 2.2);
      l.rotation += 3.5 * Math.cos(w * 1.7);
      l.x += 0.008 * Math.sin(w * 1.7);
      break;
    case 'spin':
      l.rotation += (localT * 90) % 360;
      break;
    case 'shake':
      l.x += 0.012 * Math.sin(w * 6.5);
      l.y += 0.01 * Math.cos(w * 8.1);
      l.rotation += 1.4 * Math.sin(w * 5.2);
      break;
    case 'shakeH':
      l.x += 0.016 * Math.sin(w * 7.2);
      break;
    case 'shakeV':
      l.y += 0.016 * Math.sin(w * 7.2);
      break;
    case 'glitch': {
      const burst = Math.sin(w * 2.5) > 0.78 ? 1 : 0;
      if (burst) {
        l.x += 0.02 * Math.sin(w * 19);
        l.rgbAdd = (l.rgbAdd ?? 0) + 28;
      }
      break;
    }
    case 'blink':
      l.opacity *= 0.45 + 0.55 * (0.5 + 0.5 * Math.sin(w * 2.2));
      break;
  }
}

function applyTransition(l: Layer, tr: Transition, pRaw: number, role: 'in' | 'out') {
  const c = clamp(pRaw, 0, 1);
  const p = EASE.easeInOut(c);
  const isIn = role === 'in';
  switch (tr.type) {
    case 'crossfade':
      if (isIn) l.opacity *= p;
      break;
    case 'dipBlack':
    case 'dipWhite': {
      const col = tr.type === 'dipBlack' ? 0 : 1;
      if (isIn) {
        if (pRaw < 0.5) l.opacity = 0;
        else l.fade = [col, col, col, 2 - 2 * pRaw];
      } else {
        if (pRaw >= 0.5) l.opacity = 0;
        else l.fade = [col, col, col, pRaw * 2];
      }
      break;
    }
    case 'flash': {
      const bell = Math.sin(c * Math.PI);
      const flashAmt = Math.pow(bell, 2.2) * 0.92;
      l.fade = [1, 1, 1, flashAmt];
      if (isIn) {
        if (c < 0.42) l.opacity = 0;
        else l.scale *= 1.06 - 0.06 * EASE.easeOut((c - 0.42) / 0.58);
      } else {
        if (c >= 0.58) l.opacity = 0;
      }
      break;
    }
    case 'shake': {
      const bell = Math.pow(Math.sin(c * Math.PI), 1.3);
      l.x += Math.sin(c * 34) * 0.036 * bell;
      l.y += Math.cos(c * 29) * 0.028 * bell;
      l.rotation += Math.sin(c * 26) * 3.8 * bell;
      l.scale *= 1 + 0.08 * bell;
      l.blurAdd += 12 * bell;
      if (isIn) l.opacity *= Math.min(1, c * 3.2);
      else if (c > 0.62) l.opacity *= 1 - (c - 0.62) / 0.38;
      break;
    }
    case 'shakeH': {
      const bell = Math.pow(Math.sin(c * Math.PI), 1.25);
      l.x += Math.sin(c * 36) * 0.052 * bell;
      l.blurAdd += 16 * bell;
      if (isIn) l.opacity *= Math.min(1, c * 3);
      else if (c > 0.62) l.opacity *= 1 - (c - 0.62) / 0.38;
      break;
    }
    case 'shakeV': {
      const bell = Math.pow(Math.sin(c * Math.PI), 1.25);
      l.y += Math.sin(c * 36) * 0.052 * bell;
      l.blurAdd += 16 * bell;
      if (isIn) l.opacity *= Math.min(1, c * 3);
      else if (c > 0.62) l.opacity *= 1 - (c - 0.62) / 0.38;
      break;
    }
    case 'camShake': {
      const bell = Math.sin(c * Math.PI);
      l.x += (Math.sin(c * 27) + 0.5 * Math.cos(c * 43)) * 0.032 * bell;
      l.y += (Math.cos(c * 31) + 0.5 * Math.sin(c * 39)) * 0.026 * bell;
      l.rotation += Math.sin(c * 22) * 5.2 * bell;
      l.scale *= 1 + 0.1 * bell;
      l.blurAdd += 14 * bell;
      if (isIn) l.opacity *= p;
      break;
    }
    case 'flashShake': {
      const bell = Math.sin(c * Math.PI);
      l.x += Math.sin(c * 36) * 0.04 * bell;
      l.y += Math.cos(c * 31) * 0.03 * bell;
      l.rotation += Math.sin(c * 28) * 4 * bell;
      l.scale *= 1 + 0.12 * bell;
      l.fade = [1, 1, 1, Math.pow(bell, 2.4) * 0.85];
      if (isIn) {
        if (c < 0.35) l.opacity = 0;
      } else if (c >= 0.65) {
        l.opacity = 0;
      }
      break;
    }
    case 'zoomShake': {
      const bell = Math.sin(c * Math.PI);
      l.x += Math.sin(c * 34) * 0.032 * bell;
      l.y += Math.cos(c * 28) * 0.025 * bell;
      l.blurAdd += 18 * bell;
      if (isIn) {
        l.scale *= 0.62 + 0.38 * EASE.easeOut(c);
        l.opacity *= Math.min(1, c * 3);
      } else {
        l.scale *= 1 + 0.65 * EASE.easeIn(c);
        if (c > 0.7) l.opacity *= 1 - (c - 0.7) / 0.3;
      }
      break;
    }
    case 'rotateShake': {
      const bell = Math.sin(c * Math.PI);
      l.x += Math.sin(c * 30) * 0.028 * bell;
      l.y += Math.cos(c * 24) * 0.022 * bell;
      l.blurAdd += 14 * bell;
      if (isIn) {
        l.rotation += (1 - EASE.easeOut(c)) * -32 + Math.sin(c * 28) * 6 * bell;
        l.scale *= 0.78 + 0.22 * p;
        l.opacity *= p;
      } else {
        l.rotation += EASE.easeIn(c) * 32 + Math.sin(c * 28) * 6 * bell;
        l.scale *= 1 + 0.28 * p;
      }
      break;
    }
    case 'glitchShake': {
      const bell = Math.sin(c * Math.PI);
      const step = Math.sin(Math.floor(c * 14) * 9.7);
      l.x += step * 0.048 * bell;
      l.y += Math.cos(Math.floor(c * 11) * 5.3) * 0.022 * bell;
      l.rgbAdd = (l.rgbAdd ?? 0) + 52 * bell;
      l.scale *= 1 + 0.06 * bell;
      if (isIn) l.opacity *= Math.min(1, c * 3.5);
      else if (c > 0.65) l.opacity *= 1 - (c - 0.65) / 0.35;
      break;
    }
    case 'pullIn': {
      const bell = Math.sin(c * Math.PI);
      l.blurAdd += 24 * bell;
      if (isIn) {
        const z = 0.28 + 0.72 * EASE.easeOut(c);
        l.scale *= z;
        l.opacity *= Math.min(1, c * 3.5);
      } else {
        l.scale *= 1 + 1.15 * EASE.easeIn(c);
        if (c > 0.6) l.opacity *= 1 - (c - 0.6) / 0.4;
      }
      break;
    }
    case 'pullOut': {
      const bell = Math.sin(c * Math.PI);
      l.blurAdd += 22 * bell;
      if (isIn) {
        l.scale *= 1.85 - 0.85 * EASE.easeOut(c);
        l.opacity *= Math.min(1, c * 3.2);
      } else {
        l.scale *= 1 - 0.36 * EASE.easeIn(c);
        if (c > 0.62) l.opacity *= 1 - (c - 0.62) / 0.38;
      }
      break;
    }
    case 'whipLeft': {
      const bell = Math.sin(c * Math.PI);
      l.x += isIn ? 1 - p : -p;
      l.blurAdd += 32 * bell;
      break;
    }
    case 'whipRight': {
      const bell = Math.sin(c * Math.PI);
      l.x += isIn ? -(1 - p) : p;
      l.blurAdd += 32 * bell;
      break;
    }
    case 'rotateIn': {
      const bell = Math.sin(c * Math.PI);
      l.blurAdd += 14 * bell;
      if (isIn) {
        l.rotation += (1 - EASE.easeOut(c)) * -90;
        l.scale *= 0.72 + 0.28 * EASE.easeOut(c);
        l.opacity *= p;
      } else {
        l.rotation += EASE.easeIn(c) * 45;
        l.scale *= 1 + 0.22 * p;
      }
      break;
    }
    case 'slideLeft':
      l.x += isIn ? 1 - p : -p;
      break;
    case 'slideRight':
      l.x += isIn ? -(1 - p) : p;
      break;
    case 'slideUp':
      l.y += isIn ? 1 - p : -p;
      break;
    case 'slideDown':
      l.y += isIn ? -(1 - p) : p;
      break;
    case 'wipeRight':
      if (isIn) l.wipe = [1, 0, p];
      break;
    case 'wipeLeft':
      if (isIn) l.wipe = [-1, 0, p];
      break;
    case 'wipeDown':
      if (isIn) l.wipe = [0, 1, p];
      break;
    case 'wipeUp':
      if (isIn) l.wipe = [0, -1, p];
      break;
    case 'zoomIn':
      if (isIn) {
        l.scale *= 0.6 + 0.4 * p;
        l.opacity *= p;
      } else l.scale *= 1 + 0.6 * p;
      break;
    case 'zoomOut':
      if (isIn) {
        l.scale *= 1.5 - 0.5 * p;
        l.opacity *= p;
      } else l.scale *= 1 - 0.25 * p;
      break;
    case 'blur':
      if (isIn) {
        l.blurAdd += (1 - p) * 60;
        l.opacity *= p;
      } else l.blurAdd += p * 60;
      break;
    case 'spin':
      if (isIn) {
        l.rotation += (1 - p) * -120;
        l.scale *= 0.3 + 0.7 * p;
        l.opacity *= p;
      } else {
        l.rotation += p * 120;
        l.scale *= 1 + 0.4 * p;
      }
      break;
  }
}

export function clipSourceTime(clip: Clip, localT: number): number {
  const span = clip.duration * clip.speed;
  const u = clip.duration > 0 ? clamp(localT / clip.duration, 0, 1) : 0;
  const prog = integrateSpeedRamp(clip.speedRamp, u);
  const off = clip.reversed ? (1 - prog) * span : prog * span;
  return clip.inPoint + off;
}

function makeLayer(clip: Clip, track: Track, t: number, tail: boolean): Layer {
  const localT = t - clip.start;
  const kt = clamp(localT, 0, clip.duration);
  const l: Layer = {
    clip,
    track,
    localT,
    srcTime: clipSourceTime(clip, localT),
    x: clipValue(clip, 'x', kt),
    y: clipValue(clip, 'y', kt),
    scale: clipValue(clip, 'scale', kt),
    rotation: clipValue(clip, 'rotation', kt),
    perspX: clipValue(clip, 'perspX', kt),
    perspY: clipValue(clip, 'perspY', kt),
    opacity: clipValue(clip, 'opacity', kt),
    blurAdd: 0,
    rgbAdd: 0,
    wipe: null,
    fade: [0, 0, 0, 0],
    activeWord: -1,
    reveal: 1,
    tail,
  };
  if (!tail) {
    const d = Math.min(clip.animDur, clip.duration / 2);
    if (d > 0) {
      const isText = clip.type === 'text';
      if (clip.animIn !== 'none') {
        const dur = clip.animIn === 'typewriter' && isText ? Math.min(clip.duration * 0.7, Math.max(d, clip.text.length * 0.045)) : d;
        applyAnim(l, clip.animIn, localT / dur, isText);
      }
      if (clip.animOut !== 'none') applyAnim(l, clip.animOut === 'typewriter' ? 'fade' : clip.animOut, (clip.duration - localT) / d, isText);
    }
    applyLoopAnim(l, clip.animLoop, Math.max(0, localT));
    if (clip.type === 'text' && clip.style.highlight !== 'none') {
      const n = wordCount(clip.text);
      if (clip.words && clip.words.length === n) {
        for (let i = 0; i < clip.words.length; i++) if (localT >= clip.words[i].start - 0.02) l.activeWord = i;
      } else if (n > 0) l.activeWord = clamp(Math.floor((localT / clip.duration) * n), 0, n - 1);
    }
  }
  return l;
}

export function transitionDuration(clip: Clip, prev?: Clip): number {
  if (!clip.transitionIn) return 0;
  return Math.max(0.05, Math.min(clip.transitionIn.duration, clip.duration * 0.9, prev ? prev.duration * 0.9 : Infinity));
}

/** Returns the clip immediately before `clip` on the same track (touching), if any. */
export function previousAdjacent(project: Project, clip: Clip): Clip | undefined {
  const tol = 1.5 / project.fps;
  return project.clips.find((c) => c.trackId === clip.trackId && c.id !== clip.id && c.type !== 'audio' && c.type !== 'adjustment' && Math.abs(clipEnd(c) - clip.start) < tol);
}

/** Everything visible at time t, bottom layer first. */
export function collectLayers(project: Project, t: number, videoSrcTime?: (clipId: string) => number | undefined): Layer[] {
  const out: Layer[] = [];
  const soloKinds = new Set(project.tracks.filter((tr) => tr.kind !== 'audio' && !tr.hidden && tr.solo).map((tr) => tr.kind));
  for (let ti = project.tracks.length - 1; ti >= 0; ti--) {
    const track = project.tracks[ti];
    if (track.kind === 'audio' || track.hidden) continue;
    if (soloKinds.has(track.kind) && !track.solo) continue;
    const clips = project.clips.filter((c) => c.trackId === track.id && t >= c.start - 1e-6 && t < clipEnd(c) + 2.5).sort((a, b) => a.start - b.start);
    const active = clips.filter((c) => t < clipEnd(c) - 1e-6);
    for (const clip of active) {
      const layer = makeLayer(clip, track, t, false);
      if (clip.transitionIn && clip.type !== 'adjustment') {
        const prev = previousAdjacent(project, clip);
        const d = transitionDuration(clip, prev);
        const p = (t - clip.start) / d;
        if (p < 1) {
          if (prev && !active.includes(prev)) {
            const outgoing = makeLayer(prev, track, t, true);
            applyTransition(outgoing, clip.transitionIn, p, 'out');
            if (outgoing.opacity > 0.001) out.push(outgoing);
          }
          applyTransition(layer, clip.transitionIn, p, 'in');
        }
      }
      if (layer.opacity > 0.001) out.push(layer);
    }
  }
  // motion tracking: lock-on for tracked clips, then layers attached to them
  applyTracking(project, out, t, videoSrcTime);
  return out;
}
