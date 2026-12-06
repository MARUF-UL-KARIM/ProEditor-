import type { Clip, Project } from '../types';
import { collectLayers, type Layer } from './anim';
import { getAudioCtx, scheduleAudio } from './audio';
import { Compositor } from './compositor';
import { runtime } from './runtime';
import { buildDrawItems, layerBaseSize } from './scene';
import { segmentFrame, setSegmenterListener } from './segmenter';
import { projectDuration, useStore } from './store';
import { setFontListener } from './textRender';
import { pointInQuad, projectPerspectiveQuad } from './tracking/math';
import { clamp } from './util';

interface VideoSlot {
  el: HTMLVideoElement;
  assetId: string;
  used: number;
  playPending: boolean;
  playFailed: boolean;
  lastSeekAt: number;
  lastTimeAt: number;
  lastElTime: number;
  lastReady: number;
  mediaTime: number;
}

const MAX_VIDEOS = 6;

class Engine {
  canvas: HTMLCanvasElement | null = null;
  private comp: Compositor | null = null;
  private videos = new Map<string, VideoSlot>();
  private videoHost: HTMLDivElement | null = null;
  private dirty = true;
  private raf = 0;
  private tickNo = 0;
  private lastRenderFrame = -1;
  private playT0 = 0;
  private playC0 = 0;
  private audioCheckWall = 0;
  private audioCheckCtx = 0;
  private playGen = 0;
  private useAudioClock = true;
  private nodes: AudioScheduledSourceNode[] = [];
  private master: GainNode | null = null;
  private lastProject: Project | null = null;
  private reschedulePending = false;
  /** set while exporting so preview stops competing for decoders */
  suspended = false;
  /** live canvases supplied by the tracker so preview renders without seeking a competing <video> element */
  private trackingFrames = new Map<string, HTMLCanvasElement>();
  error: string | null = null;

  constructor() {
    useStore.subscribe((s, prev) => {
      if (s.project !== prev.project || s.time !== prev.time || s.mediaTick !== prev.mediaTick || s.compareOriginal !== prev.compareOriginal) this.dirty = true;
      if (s.playing && (s.project.clips !== prev.project.clips || s.project.tracks !== prev.project.tracks || s.mediaTick !== prev.mediaTick)) this.queueReschedule();
    });
    setFontListener(() => (this.dirty = true));
    setSegmenterListener(() => {
      this.dirty = true;
      useStore.setState((s) => ({ mediaTick: s.mediaTick + 1 }));
    });
  }

  attach(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    try {
      this.comp = new Compositor(canvas);
      this.error = null;
    } catch (e) {
      this.error = (e as Error).message;
      this.comp = null;
    }
    this.dirty = true;
    if (!this.raf) this.raf = requestAnimationFrame(this.loop);
  }

  detach() {
    cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.comp = null;
    this.canvas = null;
  }

  resize(w: number, h: number) {
    this.comp?.resize(w, h);
    this.dirty = true;
  }

  invalidate() {
    this.dirty = true;
  }

  /** Supply or clear a live canvas frame while tracking a clip so preview stops competing for video decoders. */
  setTrackingFrame(clipId: string, canvas: HTMLCanvasElement | null) {
    if (canvas) {
      this.trackingFrames.set(clipId, canvas);
      const slot = this.videos.get(clipId);
      if (slot && !slot.el.paused) slot.el.pause();
    } else {
      this.trackingFrames.delete(clipId);
    }
    this.dirty = true;
  }

  /** Live source frame for a clip (video element, tracking canvas, or image) for real-time filter thumbnails. */
  previewSourceFor(clipId?: string, assetId?: string): TexImageSource | null {
    if (clipId) {
      const tr = this.trackingFrames.get(clipId);
      if (tr) return tr;
      const vid = this.videos.get(clipId)?.el;
      if (vid && vid.readyState >= 2 && vid.videoWidth > 0) return vid;
    }
    if (assetId) {
      const img = runtime.get(assetId)?.image;
      if (img) return img;
    }
    return null;
  }

  private safeAudioCtx(): AudioContext | null {
    try {
      return getAudioCtx();
    } catch {
      return null;
    }
  }

  private now(): number {
    if (this.useAudioClock) {
      const ctx = this.safeAudioCtx();
      if (ctx) return ctx.currentTime;
    }
    return performance.now() / 1000;
  }

  private ensureVideoHost(): HTMLDivElement | null {
    if (typeof document === 'undefined' || !document.body) return null;
    if (!this.videoHost || !this.videoHost.isConnected) {
      const host = document.createElement('div');
      host.setAttribute('aria-hidden', 'true');
      host.style.cssText = 'position:fixed;left:0;top:0;width:2px;height:2px;opacity:0.02;pointer-events:none;overflow:hidden;z-index:20;';
      document.body.appendChild(host);
      this.videoHost = host;
    }
    return this.videoHost;
  }

  play() {
    const s = useStore.getState();
    const dur = projectDuration(s.project);
    if (dur <= 0 || s.playing) return;
    let t = s.time;
    if (t >= dur - 0.03) t = 0;
    const gen = ++this.playGen;
    const ctx = this.safeAudioCtx();
    if (ctx && !this.master) {
      this.master = ctx.createGain();
      this.master.connect(ctx.destination);
    }
    const audioRunning = !!ctx && ctx.state === 'running';
    const wallNow = performance.now() / 1000;
    this.useAudioClock = audioRunning;
    this.playT0 = t;
    this.playC0 = audioRunning ? ctx!.currentTime + 0.02 : wallNow;
    this.audioCheckWall = wallNow;
    this.audioCheckCtx = ctx ? ctx.currentTime : 0;
    for (const v of this.videos.values()) {
      v.playFailed = false;
      v.lastTimeAt = performance.now();
    }
    useStore.setState({ playing: true, time: t });
    // Start active video elements synchronously inside the user gesture so Android/WebView allows playback.
    this.syncVideos(s.project, collectLayers(s.project, t), t, true);
    if (audioRunning) {
      this.startAudio(t);
    } else if (ctx) {
      ctx
        .resume()
        .then(() => {
          if (this.playGen !== gen || !useStore.getState().playing) return;
          if (ctx.state === 'running') {
            const curT = this.currentPlayTime();
            const wn = performance.now() / 1000;
            this.useAudioClock = true;
            this.playT0 = curT;
            this.playC0 = ctx.currentTime + 0.02;
            this.audioCheckWall = wn;
            this.audioCheckCtx = ctx.currentTime;
            this.stopAudio();
            this.startAudio(curT);
          }
        })
        .catch(() => undefined);
    }
  }

  pause() {
    if (!useStore.getState().playing) return;
    this.playGen++;
    this.stopAudio();
    for (const v of this.videos.values()) {
      v.playPending = false;
      v.playFailed = false;
      if (!v.el.paused) v.el.pause();
    }
    useStore.setState({ playing: false });
    this.dirty = true;
  }

  toggle() {
    if (useStore.getState().playing) this.pause();
    else this.play();
  }

  seek(t: number) {
    const s = useStore.getState();
    t = clamp(t, 0, Math.max(projectDuration(s.project), 0));
    if (s.playing) {
      const ctx = this.safeAudioCtx();
      this.playT0 = t;
      this.playC0 = this.now() + (this.useAudioClock ? 0.02 : 0);
      this.audioCheckWall = performance.now() / 1000;
      this.audioCheckCtx = ctx ? ctx.currentTime : 0;
      for (const v of this.videos.values()) {
        v.lastSeekAt = 0;
        v.lastTimeAt = performance.now();
      }
      this.stopAudio();
      this.startAudio(t);
    }
    s.setTime(t);
    this.dirty = true;
  }

  private startAudio(t: number) {
    if (!this.useAudioClock || !this.master) return;
    const ctx = this.safeAudioCtx();
    if (!ctx) return;
    this.nodes = scheduleAudio(ctx, useStore.getState().project, this.master, t, this.playC0);
  }

  private stopAudio() {
    for (const n of this.nodes) {
      try {
        n.stop();
      } catch {
        /* not started */
      }
      n.disconnect();
    }
    this.nodes = [];
  }

  private queueReschedule() {
    if (this.reschedulePending) return;
    this.reschedulePending = true;
    queueMicrotask(() => {
      this.reschedulePending = false;
      const s = useStore.getState();
      if (!s.playing) return;
      const t = this.currentPlayTime();
      const ctx = this.safeAudioCtx();
      this.playT0 = t;
      this.playC0 = this.now() + (this.useAudioClock ? 0.02 : 0);
      this.audioCheckWall = performance.now() / 1000;
      this.audioCheckCtx = ctx ? ctx.currentTime : 0;
      this.stopAudio();
      this.startAudio(t);
    });
  }

  private currentPlayTime() {
    const wallNow = performance.now() / 1000;
    if (this.useAudioClock) {
      const ctx = this.safeAudioCtx();
      const ctxT = ctx ? ctx.currentTime : 0;
      if (wallNow - this.audioCheckWall > 0.25) {
        if (ctxT - this.audioCheckCtx < 0.02) {
          const curT = Math.max(this.playT0, this.playT0 + (ctxT - this.playC0));
          this.useAudioClock = false;
          this.playT0 = curT;
          this.playC0 = wallNow;
          this.stopAudio();
          return curT;
        }
        this.audioCheckWall = wallNow;
        this.audioCheckCtx = ctxT;
      }
      return Math.max(this.playT0, this.playT0 + (ctxT - this.playC0));
    }
    return Math.max(this.playT0, this.playT0 + (wallNow - this.playC0));
  }

  private slotFor(clip: Clip): VideoSlot | null {
    const slot = this.videos.get(clip.id);
    if (slot && slot.assetId === clip.assetId) {
      const host = this.ensureVideoHost();
      if (host && !slot.el.isConnected) host.appendChild(slot.el);
      return slot;
    }
    if (slot) this.dropSlot(clip.id);
    const rt = clip.assetId ? runtime.get(clip.assetId) : undefined;
    if (!rt) return null;
    const el = document.createElement('video');
    el.muted = true;
    el.defaultMuted = true;
    el.playsInline = true;
    el.setAttribute('playsinline', '');
    el.setAttribute('webkit-playsinline', '');
    el.preload = 'auto';
    el.src = rt.url;
    const host = this.ensureVideoHost();
    if (host) host.appendChild(el);
    const newSlot: VideoSlot = {
      el,
      assetId: clip.assetId!,
      used: this.tickNo,
      playPending: false,
      playFailed: false,
      lastSeekAt: 0,
      lastTimeAt: performance.now(),
      lastElTime: el.currentTime,
      lastReady: el.readyState,
      mediaTime: -1,
    };
    const mark = () => {
      newSlot.lastTimeAt = performance.now();
      newSlot.mediaTime = el.currentTime;
      this.dirty = true;
    };
    el.addEventListener('seeked', mark);
    el.addEventListener('loadedmetadata', mark);
    el.addEventListener('loadeddata', mark);
    el.addEventListener('canplay', mark);
    el.addEventListener('playing', mark);
    el.addEventListener('timeupdate', mark);
    const rvfc = (el as HTMLVideoElement & { requestVideoFrameCallback?: (cb: (_now: number, meta?: { mediaTime?: number }) => void) => number }).requestVideoFrameCallback;
    if (typeof rvfc === 'function') {
      const onFrame = (_now: number, meta?: { mediaTime?: number }) => {
        if (this.videos.get(clip.id) !== newSlot) return;
        newSlot.lastTimeAt = performance.now();
        if (meta && typeof meta.mediaTime === 'number' && Number.isFinite(meta.mediaTime)) newSlot.mediaTime = meta.mediaTime;
        else newSlot.mediaTime = el.currentTime;
        this.dirty = true;
        rvfc.call(el, onFrame);
      };
      rvfc.call(el, onFrame);
    }
    this.videos.set(clip.id, newSlot);
    return newSlot;
  }

  private dropSlot(id: string) {
    const slot = this.videos.get(id);
    if (!slot) return;
    slot.playPending = false;
    slot.el.pause();
    slot.el.removeAttribute('src');
    slot.el.load();
    slot.el.remove();
    this.videos.delete(id);
  }

  private syncVideos(project: Project, layers: Layer[], t: number, playing: boolean) {
    const fps = project.fps;
    const want = new Map<string, { clip: Clip; src: number; active: boolean }>();
    for (const l of layers) if (l.clip.type === 'video') want.set(l.clip.id, { clip: l.clip, src: l.srcTime, active: true });
    // warm up clips that are about to start
    const ahead = playing ? 0.9 : 0.4;
    for (const c of project.clips) {
      if (c.type !== 'video' || want.has(c.id)) continue;
      if (c.start > t && c.start - t < ahead && want.size < MAX_VIDEOS) want.set(c.id, { clip: c, src: c.inPoint, active: false });
    }
    const nowMs = performance.now();
    for (const [id, w] of want) {
      if (this.trackingFrames.has(id)) {
        const existing = this.videos.get(id);
        if (existing && !existing.el.paused) existing.el.pause();
        continue;
      }
      const slot = this.slotFor(w.clip);
      if (!slot) continue;
      slot.used = this.tickNo;
      const el = slot.el;
      const asset = project.assets.find((a) => a.id === w.clip.assetId);
      const elDur = Number.isFinite(el.duration) && el.duration > 0 ? el.duration : 1e9;
      const maxT = Math.max(0, Math.min(asset?.duration ?? 1e9, elDur) - 0.5 / fps);
      const target = clamp(w.src, 0, maxT);
      const atEnd = target >= maxT - 0.03;
      if (el.readyState !== slot.lastReady) {
        slot.lastReady = el.readyState;
        if (el.readyState >= 2) this.dirty = true;
      }
      if (Math.abs(el.currentTime - slot.lastElTime) > 1e-4) {
        slot.lastElTime = el.currentTime;
        slot.lastTimeAt = nowMs;
        this.dirty = true;
      }
      const manualSeek = !!(w.clip.reversed || (w.clip.speedRamp && w.clip.speedRamp !== 'none'));
      if (playing && w.active && !atEnd && !manualSeek) {
        const signedErr = target - el.currentTime;
        const drift = Math.abs(signedErr);
        if (el.paused || el.ended) {
          if (Math.abs(el.playbackRate - w.clip.speed) > 0.001) {
            try {
              el.playbackRate = w.clip.speed;
            } catch {
              /* ignore unsupported rate */
            }
          }
          if (el.readyState >= 1 && drift > 0.06 && !el.seeking && !slot.playPending && nowMs - slot.lastSeekAt > 120) {
            el.currentTime = target;
            slot.lastSeekAt = nowMs;
          }
          if (!slot.playPending && !slot.playFailed) {
            slot.playPending = true;
            Promise.resolve(el.play())
              .then(() => {
                slot.playPending = false;
                slot.playFailed = false;
                slot.lastTimeAt = performance.now();
                this.dirty = true;
              })
              .catch((err) => {
                slot.playPending = false;
                if ((err as DOMException)?.name !== 'AbortError') slot.playFailed = true;
              });
          } else if (el.readyState >= 1 && (slot.playFailed || nowMs - slot.lastTimeAt > 350) && !el.seeking && drift > 0.6 / fps && nowMs - slot.lastSeekAt > Math.max(66, 900 / fps)) {
            // Fallback for WebViews/devices where video.play() is blocked or stalled: step frames smoothly via seek.
            el.currentTime = target;
            slot.lastSeekAt = nowMs;
          }
        } else {
          slot.playFailed = false;
          const stalled = nowMs - slot.lastTimeAt > 900 && drift > 0.25;
          if (el.readyState >= 1 && !el.seeking && ((drift > 0.6 && nowMs - slot.lastSeekAt > 800) || (stalled && nowMs - slot.lastSeekAt > 500))) {
            el.currentTime = target;
            slot.lastSeekAt = nowMs;
          } else {
            const wantRate = drift > 0.05 ? clamp(w.clip.speed * (1 + signedErr * 1.4), Math.max(0.25, w.clip.speed * 0.75), Math.min(4, w.clip.speed * 1.35)) : w.clip.speed;
            if (Math.abs(el.playbackRate - wantRate) > 0.02) {
              try {
                el.playbackRate = wantRate;
              } catch {
                /* ignore unsupported rate */
              }
            }
          }
        }
      } else {
        slot.playFailed = false;
        if (!el.paused) el.pause();
        if (Math.abs(el.playbackRate - w.clip.speed) > 0.001) {
          try {
            el.playbackRate = w.clip.speed;
          } catch {
            /* ignore unsupported rate */
          }
        }
        if (el.readyState >= 1 && !el.seeking && Math.abs(el.currentTime - target) > 0.4 / fps && nowMs - slot.lastSeekAt > 30) {
          el.currentTime = target;
          slot.lastSeekAt = nowMs;
        }
      }
      void id;
    }
    for (const [id, slot] of this.videos) {
      if (want.has(id)) continue;
      if (!slot.el.paused) slot.el.pause();
    }
    if (this.videos.size > MAX_VIDEOS) {
      const idle = [...this.videos.entries()].filter(([id]) => !want.has(id)).sort((a, b) => a[1].used - b[1].used);
      while (this.videos.size > MAX_VIDEOS && idle.length) this.dropSlot(idle.shift()![0]);
    }
    if (this.tickNo % 180 === 0) {
      const ids = new Set(project.clips.map((c) => c.id));
      for (const [id, slot] of [...this.videos.entries()]) {
        if (!ids.has(id) || (!want.has(id) && this.tickNo - slot.used > 180 && this.videos.size > 2)) this.dropSlot(id);
      }
    }
  }

  /** Exact source timestamp currently presented for a clip's video element (prevents pin jitter during playback). */
  private videoSrcTime = (clipId: string): number | undefined => {
    const slot = this.videos.get(clipId);
    if (!slot || slot.el.readyState < 2 || slot.el.seeking) return undefined;
    return slot.mediaTime >= 0 ? slot.mediaTime : slot.el.currentTime;
  };

  /** The <video> element currently showing a clip in the preview (used by the tracker to read the frame under the playhead). */
  videoFor(clipId: string): HTMLVideoElement | null {
    return this.videos.get(clipId)?.el ?? null;
  }

  get pixelScale() {
    const p = useStore.getState().project;
    return this.canvas ? this.canvas.width / p.width : 1;
  }

  private loop = () => {
    this.raf = requestAnimationFrame(this.loop);
    if (this.suspended) return;
    this.tickNo++;
    const s = useStore.getState();
    const project = s.project;
    let t = s.time;
    if (s.playing) {
      t = this.currentPlayTime();
      const dur = projectDuration(project);
      if (t >= dur) {
        t = dur;
        this.pause();
      }
      // The timeline and inspectors subscribe to time; publishing at 60/120 Hz forces
      // expensive UI work even when the project is 24/30 fps. Publish once per frame.
      if (Math.floor(t * project.fps) !== Math.floor(s.time * project.fps)) useStore.setState({ time: t });
    }
    if (project !== this.lastProject) {
      this.lastProject = project;
      this.dirty = true;
    }
    const playingNow = useStore.getState().playing;
    const layers = collectLayers(project, t, playingNow ? this.videoSrcTime : undefined);
    this.syncVideos(project, layers, t, playingNow);
    if (!this.comp) return;
    const seeking = layers.some((l) => l.clip.type === 'video' && !this.trackingFrames.has(l.clip.id) && this.videos.get(l.clip.id)?.el.seeking);
    // Rendering every display refresh needlessly re-uploads every video texture and reruns
    // all fragment effects. Render at project frame cadence instead (and immediately whenever
    // a video frame updates, seeks, or edits occur).
    const renderFrame = Math.floor(t * project.fps + 1e-4);
    if (this.dirty || (playingNow && renderFrame !== this.lastRenderFrame) || seeking) {
      this.dirty = false;
      this.lastRenderFrame = renderFrame;
      const items = buildDrawItems(project, layers, {
        video: (c) => this.trackingFrames.get(c.id) ?? this.videos.get(c.id)?.el ?? null,
        stamp: (c) => (this.trackingFrames.has(c.id) ? t : (this.videos.get(c.id)?.el.currentTime ?? 0)),
        segment: segmentFrame,
        pixelScale: this.pixelScale,
        ungraded: useStore.getState().compareOriginal,
      });
      this.comp.render(items, project.width, project.height, project.background, t, { mode: project.bgMode, color2: project.bgColor2, angle: project.bgAngle });
    }
  };

  /** Capture current preview frame as a PNG blob (renders synchronously so WebGL drawing buffer is populated). */
  captureSnapshot(): Promise<Blob | null> {
    const canvas = this.canvas;
    if (!this.comp || !canvas) return Promise.resolve(null);
    const s = useStore.getState();
    const project = s.project;
    const t = s.time;
    const layers = collectLayers(project, t);
    const items = buildDrawItems(project, layers, {
      video: (c) => this.trackingFrames.get(c.id) ?? this.videos.get(c.id)?.el ?? null,
      stamp: (c) => (this.trackingFrames.has(c.id) ? t : (this.videos.get(c.id)?.el.currentTime ?? 0)),
      segment: segmentFrame,
      pixelScale: this.pixelScale,
    });
    this.comp.render(items, project.width, project.height, project.background, t, { mode: project.bgMode, color2: project.bgColor2, angle: project.bgAngle });
    return new Promise((resolve) => canvas.toBlob((b) => resolve(b), 'image/png'));
  }

  /** Bounding box (project px) of a clip at the current time, for on-canvas handles. */
  boxOf(clipId: string): { cx: number; cy: number; w: number; h: number; rotation: number; layer: Layer } | null {
    const s = useStore.getState();
    const layers = collectLayers(s.project, s.time);
    const layer = layers.find((l) => l.clip.id === clipId && !l.tail);
    if (!layer) return null;
    const base = layerBaseSize(s.project, layer, this.pixelScale);
    return { cx: s.project.width / 2 + layer.x * s.project.width, cy: s.project.height / 2 + layer.y * s.project.height, w: base.w * layer.scale, h: base.h * layer.scale, rotation: layer.rotation, layer };
  }

  /** Topmost clip under a point given in project pixels. */
  hitTest(px: number, py: number): string | null {
    const s = useStore.getState();
    const layers = collectLayers(s.project, s.time);
    for (let i = layers.length - 1; i >= 0; i--) {
      const l = layers[i];
      if (l.tail || l.track.locked || l.clip.type === 'adjustment') continue;
      const base = layerBaseSize(s.project, l, this.pixelScale);
      const cx = s.project.width / 2 + l.x * s.project.width;
      const cy = s.project.height / 2 + l.y * s.project.height;
      const quad =
        l.quad ??
        (Math.abs(l.perspX) > 0.05 || Math.abs(l.perspY) > 0.05
          ? projectPerspectiveQuad(cx, cy, base.w * l.scale, base.h * l.scale, l.rotation, l.perspX, l.perspY)
          : undefined);
      if (quad) {
        if (pointInQuad(quad, px, py)) return l.clip.id;
        continue;
      }
      const th = (-l.rotation * Math.PI) / 180;
      const dx = px - cx;
      const dy = py - cy;
      const lx = dx * Math.cos(th) - dy * Math.sin(th);
      const ly = dx * Math.sin(th) + dy * Math.cos(th);
      if (Math.abs(lx) <= (base.w * l.scale) / 2 && Math.abs(ly) <= (base.h * l.scale) / 2) return l.clip.id;
    }
    return null;
  }
}

export const engine = new Engine();
