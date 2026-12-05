// Point-lock stabilizer. One reticle chooses where the tracker middle should sit; turning Lock on
// freezes that point and the picture is counter-moved so the middle never leaves it.
import type { Clip, ClipTracking, Project, TrackLock } from '../../types';
import { engine } from '../engine';
import { getState } from '../store';
import { segmentAt } from './motion';
import { assetAspect, pointLockOf, previewOriginSource, sourcePointToCanvasNorm, trackerCentreCanvas } from './resolve';
import { effectiveSettings, isSemantic, trackState, useTrack } from './state';

export type LockDraft = TrackLock & { clipId: string };

const clampP = (v: number) => Math.min(0.48, Math.max(-0.48, v));

export function lockOf(clip: Clip): TrackLock | null {
  return pointLockOf(clip);
}

function previewOriginCanvas(project: Project, clip: Clip, t: number): { x: number; y: number } | null {
  const aspect = assetAspect(project, clip);
  const srcTime = clip.inPoint + Math.min(clip.duration, Math.max(0, t - clip.start)) * clip.speed;
  const pt = previewOriginSource(clip, srcTime, aspect);
  return pt ? sourcePointToCanvasNorm(project, clip, t, pt.cx, pt.cy) : null;
}

function write(clipId: string, next: TrackLock, history?: boolean) {
  const st = getState();
  const clip = st.project.clips.find((c) => c.id === clipId);
  if (!clip) return;
  if (clip.tracking?.segments.length) {
    st.updateClip(clipId, { tracking: { ...clip.tracking, lock: next } }, history === false ? { history: false } : undefined);
    if (trackState().lockDraft?.clipId === clipId) trackState().patch({ lockDraft: null });
    return;
  }
  trackState().patch({ lockDraft: { clipId, ...next } });
  // draft is not project data, so nudge the preview ourselves
  if (!st.playing) engine.seek(st.time);
}

function activeLockLandmark(clip: Clip, fallback?: string): string | undefined {
  const s = effectiveSettings(trackState().settings);
  if (!isSemantic(s.tracker)) return fallback;
  const st = getState();
  const srcTime = clip.inPoint + Math.min(clip.duration, Math.max(0, st.time - clip.start)) * clip.speed;
  const seg = segmentAt(clip.tracking, srcTime)?.seg;
  if (seg && seg.settings.tracker === s.tracker) {
    if (s.selection === 'entity' && (seg.settings.selection === 'entity' || seg.eq?.length)) return '__default__';
    if (s.selection === 'points' && seg.lm?.[s.landmark]) return s.landmark;
    return fallback;
  }
  if (!clip.tracking?.segments.length) {
    if (s.selection === 'entity') return '__default__';
    if (s.selection === 'points') return s.landmark;
  }
  return fallback;
}

/** Update which landmark dot (or '__default__') the lock holds on an already-tracked clip without re-tracking. */
export function setLockLandmark(clipId: string, landmark: string) {
  const st = getState();
  const clip = st.project.clips.find((c) => c.id === clipId);
  if (!clip) return;
  const prev = lockOf(clip);
  if (!prev && !clip.tracking?.segments.length) return;
  write(clipId, { enabled: prev?.enabled ?? false, x: prev?.x ?? 0, y: prev?.y ?? 0, placed: prev?.placed ?? false, landmark }, false);
  engine.invalidate();
}

/** Move the lock point. Marks it as placed so it no longer follows the tracker. */
export function placeLock(clipId: string, x: number, y: number, opts?: { history?: boolean; snap?: boolean; enable?: boolean }) {
  const st = getState();
  const clip = st.project.clips.find((c) => c.id === clipId);
  if (!clip) return;
  let nx = x;
  let ny = y;
  if (opts?.snap) {
    if (Math.abs(nx) < 0.012) nx = 0;
    if (Math.abs(ny) < 0.012) ny = 0;
  }
  const prev = lockOf(clip);
  const landmark = prev?.landmark ?? activeLockLandmark(clip);
  write(clipId, { enabled: opts?.enable ? true : (prev?.enabled ?? false), x: clampP(nx), y: clampP(ny), placed: true, ...(landmark ? { landmark } : {}) }, opts?.history);
}

/** Snap an unplaced pre-track lock draft onto a tapped origin landmark point in source coordinates. */
export function snapLockToSourcePoint(clipId: string, sx: number, sy: number) {
  const st = getState();
  const clip = st.project.clips.find((c) => c.id === clipId);
  if (!clip || clip.tracking?.segments.length) return;
  const draft = trackState().lockDraft;
  if (!draft || draft.clipId !== clipId || !draft.enabled || draft.placed) return;
  const pos = sourcePointToCanvasNorm(st.project, clip, st.time, sx, sy);
  const landmark = activeLockLandmark(clip, draft.landmark);
  write(clipId, { enabled: true, x: clampP(pos.x), y: clampP(pos.y), placed: true, ...(landmark ? { landmark } : {}) }, false);
}

/**
 * Turn Lock on or off. Enabling sets the main point: a point you already placed is kept,
 * otherwise the tracker middle (or chosen semantic dot in preview) is captured so the shot does not jump.
 */
export function toggleLock(clipId: string, on: boolean) {
  const st = getState();
  const clip = st.project.clips.find((c) => c.id === clipId);
  if (!clip) return;
  const prev = lockOf(clip);
  const landmark = activeLockLandmark(clip, prev?.landmark);
  let x = prev?.x ?? 0;
  let y = prev?.y ?? 0;
  let placed = !!prev?.placed;
  if (on && !placed) {
    const at = trackerCentreCanvas(st.project, clip, st.time) ?? previewOriginCanvas(st.project, clip, st.time);
    if (at) {
      x = at.x;
      y = at.y;
    }
    placed = true;
  }
  write(clipId, { enabled: on, x: clampP(x), y: clampP(y), placed, ...(landmark ? { landmark } : {}) });
  if (on) {
    const tracked = !!clip.tracking?.segments.length || trackState().live?.clipId === clipId;
    st.toast(tracked ? 'Lock on — origin point held' : 'Lock point set on origin — previewing live; track to follow motion.', 'ok');
  }
}

/** Put the lock point on the tracker middle (or selected origin dot in preview) of the current frame. */
export function anchorToTracker(clipId: string) {
  const st = getState();
  const clip = st.project.clips.find((c) => c.id === clipId);
  if (!clip) return;
  const prev = lockOf(clip);
  const landmark = activeLockLandmark(clip, prev?.landmark);
  const at = trackerCentreCanvas(st.project, clip, st.time) ?? previewOriginCanvas(st.project, clip, st.time);
  if (!at) {
    st.toast('Nothing tracked at the playhead yet');
    return;
  }
  write(clipId, { enabled: true, x: clampP(at.x), y: clampP(at.y), placed: true, ...(landmark ? { landmark } : {}) });
}

/** Put the lock point at the frame centre and hold the tracked/origin point there. */
export function anchorToCentre(clipId: string) {
  const st = getState();
  const clip = st.project.clips.find((c) => c.id === clipId);
  if (!clip) return;
  const prev = lockOf(clip);
  const landmark = activeLockLandmark(clip, prev?.landmark);
  write(clipId, { enabled: true, x: 0, y: 0, placed: true, ...(landmark ? { landmark } : {}) });
  const srcTime = clip.inPoint + Math.min(clip.duration, Math.max(0, st.time - clip.start)) * clip.speed;
  const seg = segmentAt(clip.tracking, srcTime)?.seg;
  const s = effectiveSettings(trackState().settings);
  const canSwitch =
    !!seg &&
    isSemantic(s.tracker) &&
    seg.settings.tracker === s.tracker &&
    ((s.selection === 'points' && !!seg.lm?.[s.landmark]) || (s.selection === 'entity' && (seg.settings.selection === 'entity' || !!seg.eq?.length)));
  if (seg && isSemantic(s.tracker) && seg.settings.tracker === s.tracker && !canSwitch && (seg.settings.selection !== s.selection || (s.selection === 'points' && seg.settings.landmark !== s.landmark))) {
    st.toast('Origin dot changed since tracking — tap Retrack to center & hold the new dot.', 'info');
  }
}

/** Fold a pre-track lock point into a tracking object that is about to be saved. */
export function absorbLockDraft(clipId: string, tracking: ClipTracking): ClipTracking {
  const draft = trackState().lockDraft;
  if (!draft || draft.clipId !== clipId) return tracking;
  useTrack.getState().patch({ lockDraft: null });
  if (tracking.lock) return tracking;
  return { ...tracking, lock: { enabled: draft.enabled, x: draft.x, y: draft.y, placed: draft.placed, ...(draft.landmark ? { landmark: draft.landmark } : {}) } };
}

/** Keep the lock point when tracking data itself is cleared. */
export function stashLock(clip: Clip) {
  const lock = clip.tracking?.lock;
  if (!lock) return;
  trackState().patch({ lockDraft: { clipId: clip.id, ...lock } });
}
