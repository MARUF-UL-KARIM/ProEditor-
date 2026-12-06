import type { Clip, Project } from '../types';
import type { Layer } from './anim';
import type { DrawItem, MaskData } from './compositor';
import { DEFAULT_BORDER, DEFAULT_CROP, DEFAULT_EFFECT, DEFAULT_FILTERS, DEFAULT_SHADOW, DEFAULT_SHAPE_MASK, resolveClipGrade } from './defaults';
import { runtime } from './runtime';
import { renderText } from './textRender';
import { projectPerspectiveQuad } from './tracking/math';
import { clamp } from './util';

export interface SceneIO {
  /** current frame for a video clip (element, canvas or VideoFrame) */
  video: (clip: Clip) => TexImageSource | null;
  /** stamp identifying the current video frame, used to cache segmentation */
  stamp: (clip: Clip, layer: Layer) => number;
  segment: (key: string, source: TexImageSource, stamp: string | number) => MaskData | null;
  /** output pixels per project pixel */
  pixelScale: number;
  /** Preview-only Before/After Original compare mode */
  ungraded?: boolean;
}

export function mediaBaseSize(project: Project, clip: Clip): { w: number; h: number } {
  const a = project.assets.find((x) => x.id === clip.assetId);
  const aw = a?.width || project.width;
  const ah = a?.height || project.height;
  const s = clip.fit === 'cover' ? Math.max(project.width / aw, project.height / ah) : Math.min(project.width / aw, project.height / ah);
  return { w: aw * s, h: ah * s };
}

const textQuality = (pixelScale: number, scale: number) => Math.min(3, Math.max(0.25, pixelScale * Math.min(Math.max(scale, 0.5), 3)));

export function layerBaseSize(project: Project, layer: Layer, pixelScale: number): { w: number; h: number } {
  const c = layer.clip;
  if (c.type === 'adjustment') return { w: project.width, h: project.height };
  if (c.type === 'text') {
    const r = renderText(c, project.width, layer.activeWord, 1, textQuality(pixelScale, layer.scale));
    return { w: r.w, h: r.h };
  }
  const base = mediaBaseSize(project, c);
  const crop = c.crop ?? DEFAULT_CROP;
  return {
    w: base.w * Math.max(0.05, 1 - crop.l - crop.r),
    h: base.h * Math.max(0.05, 1 - crop.t - crop.b),
  };
}

export function buildDrawItems(project: Project, layers: Layer[], io: SceneIO): DrawItem[] {
  const items: DrawItem[] = [];
  const W = project.width;
  const H = project.height;

  if (project.bgMode === 'blur') {
    const primary = layers.find((l) => !l.tail && (l.clip.type === 'video' || l.clip.type === 'image'));
    if (primary) {
      const pc = primary.clip;
      const src = pc.type === 'video' ? io.video(pc) : ((pc.assetId && runtime.get(pc.assetId)?.image) || null);
      if (src) {
        const a = project.assets.find((x) => x.id === pc.assetId);
        const aw = a?.width || W;
        const ah = a?.height || H;
        const cov = Math.max(W / aw, H / ah);
        items.push({
          key: pc.type === 'image' ? 'bgimg:' + pc.assetId : 'bgvid:' + pc.id,
          source: src,
          dynamic: pc.type === 'video',
          version: 1,
          w: aw * cov,
          h: ah * cov,
          cx: W / 2,
          cy: H / 2,
          scale: 1.06,
          rotation: primary.rotation,
          opacity: 1,
          flipH: pc.flipH,
          flipV: pc.flipV,
          filters: { ...DEFAULT_FILTERS, blur: clamp(project.bgBlur ?? 45, 5, 100), brightness: -22 },
          blurAdd: 0,
          chroma: { enabled: false, color: '#00d639', similarity: 0.22, smoothness: 0.1 },
          mask: null,
          wipe: null,
          fade: [0, 0, 0, 0],
          radius: 0,
          blend: 'normal',
        });
      }
    }
  }

  for (const l of layers) {
    const c = l.clip;
    if (c.type === 'adjustment') {
      if (io.ungraded) continue;
      items.push({
        key: 'adj:' + c.id,
        source: null,
        dynamic: false,
        version: 1,
        w: W,
        h: H,
        cx: W / 2,
        cy: H / 2,
        scale: 1,
        rotation: 0,
        opacity: clamp(l.opacity, 0, 1),
        flipH: false,
        filters: c.filters,
        grade: resolveClipGrade(c.look, c.lookIntensity, c.filters),
        blurAdd: l.blurAdd,
        chroma: c.chroma,
        mask: null,
        wipe: null,
        fade: l.fade,
        radius: 0,
        blend: 'normal',
        effect: c.effect ?? DEFAULT_EFFECT,
        shapeMask: c.shapeMask ?? DEFAULT_SHAPE_MASK,
        isAdjustment: true,
      });
      continue;
    }

    let source: TexImageSource | null = null;
    let w = 0;
    let h = 0;
    let dynamic = false;
    let version: string | number = 0;
    let key = c.id;
    if (c.type === 'text') {
      if (!c.text.trim()) continue;
      const r = renderText(c, W, l.activeWord, l.reveal, textQuality(io.pixelScale, l.scale));
      source = r.canvas;
      w = r.w;
      h = r.h;
      version = r.key;
    } else if (c.type === 'video') {
      source = io.video(c);
      ({ w, h } = mediaBaseSize(project, c));
      dynamic = true;
    } else if (c.type === 'image') {
      source = (c.assetId && runtime.get(c.assetId)?.image) || null;
      ({ w, h } = mediaBaseSize(project, c));
      key = 'img:' + c.assetId;
      version = 1;
    } else continue;

    let mask: MaskData | null = null;
    if (c.removeBg && source && c.type !== 'text') {
      const ready = !(typeof HTMLVideoElement !== 'undefined' && source instanceof HTMLVideoElement) || (source.readyState >= 2 && source.videoWidth > 0);
      if (ready) mask = io.segment(c.id, source, c.type === 'image' ? 'still' : io.stamp(c, l));
    }
    const crop = c.type === 'text' ? DEFAULT_CROP : (c.crop ?? DEFAULT_CROP);
    const visW = w * Math.max(0.05, 1 - crop.l - crop.r);
    const visH = h * Math.max(0.05, 1 - crop.t - crop.b);
    const sw = visW * l.scale;
    const sh = visH * l.scale;
    const border = c.border ?? DEFAULT_BORDER;
    const shadow = c.shadow ?? DEFAULT_SHADOW;
    const cx = W / 2 + l.x * W;
    const cy = H / 2 + l.y * H;
    const quad =
      l.quad ??
      (Math.abs(l.perspX) > 0.05 || Math.abs(l.perspY) > 0.05
        ? projectPerspectiveQuad(cx, cy, sw, sh, l.rotation, l.perspX, l.perspY)
        : undefined);
    const rgbSplitAdd = l.rgbAdd ?? 0;
    const effFilters = rgbSplitAdd > 0 ? { ...c.filters, rgbSplit: clamp((c.filters.rgbSplit ?? 0) + rgbSplitAdd, 0, 100) } : c.filters;
    items.push({
      key,
      source,
      dynamic,
      version,
      w,
      h,
      cx,
      cy,
      scale: l.scale,
      rotation: l.rotation,
      opacity: clamp(l.opacity, 0, 1),
      flipH: c.flipH,
      flipV: c.flipV,
      crop: c.type === 'text' ? undefined : crop,
      filters: io.ungraded ? DEFAULT_FILTERS : effFilters,
      grade: io.ungraded ? undefined : resolveClipGrade(c.look, c.lookIntensity, effFilters),
      blurAdd: l.blurAdd,
      chroma: c.chroma,
      mask: mask && c.type === 'image' ? { ...mask } : mask,
      shapeMask: c.type === 'text' ? undefined : c.shapeMask,
      effect: c.type === 'text' ? undefined : c.effect,
      border: c.type === 'text' || border.width <= 0 ? undefined : border,
      shadow: c.type === 'text' || shadow.opacity <= 0.005 ? undefined : shadow,
      wipe: l.wipe,
      fade: l.fade,
      radius: c.type === 'text' ? 0 : (c.radius / 100) * Math.min(sw, sh) * 0.5,
      blend: c.blend,
      quad,
    });
    // image masks are keyed per clip so several clips of one asset do not fight over a texture
    if (mask && c.type === 'image') items[items.length - 1].key = 'img:' + c.assetId + ':' + c.id;
  }
  return items;
}
