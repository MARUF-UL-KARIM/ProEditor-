import {
  AlignCenter,
  AlignLeft,
  AlignRight,
  ArrowDown,
  ArrowUp,
  AudioLines,
  AudioWaveform,
  CaseUpper,
  ClipboardPaste,
  Copy,
  Crop,
  Eraser,
  Eye,
  FlipHorizontal2,
  FlipVertical2,
  Italic,
  MousePointerClick,
  RefreshCw,
  RotateCw,
  Scissors,
  Snowflake,
  Sparkles,
  Trash2,
  Unlink2,
  Upload,
} from 'lucide-react';
import { useRef, useState } from 'react';
import {
  analyzeClipSilences,
  applyLook,
  applyMotion,
  applyPipPreset,
  autoDuckMusic,
  copyClipAttributes,
  detachAudio,
  detectClipBeats,
  freezeFrameAtPlayhead,
  pasteClipAttributes,
  removeSilencesSmart,
  replaceClipMedia,
  resetLook,
  setDenoise,
  setLookIntensity,
  sliceClipAtBeats,
  type MotionPreset,
  type PipPreset,
} from '../lib/actions';
import { previousAdjacent } from '../lib/anim';
import {
  ADJUST_FIELDS,
  CANVAS_PRESETS,
  DEFAULT_BORDER,
  DEFAULT_CROP,
  DEFAULT_EFFECT,
  DEFAULT_FILTERS,
  DEFAULT_SHADOW,
  DEFAULT_SHAPE_MASK,
  findLookPreset,
  FONTS,
  LOOKS,
  SPEED_RAMPS,
  VOICE_EFFECTS,
} from '../lib/defaults';
import { findFontEntry, removeCustomFont, uploadCustomFonts, useCustomFonts } from '../lib/fonts';
import { runtime } from '../lib/runtime';
import { segmenterState } from '../lib/segmenter';
import { clipValue, getState, useStore } from '../lib/store';
import { clamp, formatClock } from '../lib/util';
import type {
  AnimProp,
  BlendMode,
  Clip,
  Ease,
  Filters,
  ShapeMaskType,
  TextStyle,
  VoiceEffect,
} from '../types';
import { Btn, Color, cx, Field, IconBtn, Note, Section, Segmented, Select, Slider, Toggle } from './ui';
import { ClipAnimPicker, EffectControls, LoopAnimPicker, TransitionPicker, VideoEffectPicker } from './VisualPickers';

function KfButton({ clip, prop }: { clip: Clip; prop: AnimProp }) {
  const time = useStore((s) => s.time);
  const fps = useStore((s) => s.project.fps);
  const lt = time - clip.start;
  const kfs = clip.keyframes[prop];
  const onKey = !!kfs?.some((k) => Math.abs(k.t - clamp(lt, 0, clip.duration)) <= 0.5 / fps);
  return (
    <button
      type="button"
      title={onKey ? 'Remove keyframe' : 'Add keyframe at playhead'}
      aria-label={`Keyframe ${prop}`}
      onClick={() => getState().toggleKeyframe(clip.id, prop)}
      className="flex h-5 w-5 shrink-0 items-center justify-center rounded hover:bg-hover"
    >
      <span className={cx('kf-diamond block border-[1.5px]', onKey ? 'border-accent bg-accent' : kfs?.length ? 'border-accent' : 'border-faint')} />
    </button>
  );
}

function AnimSlider(p: { clip: Clip; prop: AnimProp; label: string; min: number; max: number; step?: number; k?: number; def: number; unit?: string }) {
  const time = useStore((s) => s.time);
  const k = p.k ?? 1;
  const v = clipValue(p.clip, p.prop, clamp(time - p.clip.start, 0, p.clip.duration)) * k;
  return (
    <Slider
      label={p.label}
      left={<KfButton clip={p.clip} prop={p.prop} />}
      value={v}
      min={p.min}
      max={p.max}
      step={p.step ?? 1}
      def={p.def}
      format={(x) => `${Math.round(x * 10) / 10}${p.unit ?? ''}`}
      onChange={(u) => getState().setAnimated(p.clip.id, p.prop, u / k, { coalesce: `${p.prop}:${p.clip.id}` })}
    />
  );
}

const PIP_LAYOUTS: { id: PipPreset; label: string }[] = [
  { id: 'tl', label: 'PiP ↖' },
  { id: 'tr', label: 'PiP ↗' },
  { id: 'bl', label: 'PiP ↙' },
  { id: 'br', label: 'PiP ↘' },
  { id: 'splitTop', label: 'Top ½' },
  { id: 'splitBottom', label: 'Bot ½' },
  { id: 'splitLeft', label: 'Left ½' },
  { id: 'splitRight', label: 'Right ½' },
  { id: 'reset', label: 'Full' },
];

function TransformSection({ clip }: { clip: Clip }) {
  const time = useStore((s) => s.time);
  const fps = useStore((s) => s.project.fps);
  const assets = useStore((s) => s.project.assets);
  const trackName = useStore((s) => s.project.tracks.find((t) => t.id === clip.trackId)?.name ?? 'Layer');
  const copiedAttrs = useStore((s) => s.copiedAttrs);
  const [replaceOpen, setReplaceOpen] = useState(false);
  const upd = (patch: Partial<Clip>, key = 'misc') => getState().updateClip(clip.id, patch, { coalesce: key + clip.id });
  const lt = clamp(time - clip.start, 0, clip.duration);
  const hasKf = Object.keys(clip.keyframes).length > 0;
  const onKeyProps = (Object.keys(clip.keyframes) as AnimProp[]).filter((k) => clip.keyframes[k]!.some((f) => Math.abs(f.t - lt) <= 0.5 / fps));
  const ease = onKeyProps.length ? clip.keyframes[onKeyProps[0]]!.find((f) => Math.abs(f.t - lt) <= 0.5 / fps)!.ease : null;
  const crop = clip.crop ?? DEFAULT_CROP;
  const border = clip.border ?? DEFAULT_BORDER;
  const shadow = clip.shadow ?? DEFAULT_SHADOW;
  const asset = assets.find((a) => a.id === clip.assetId);
  const replacers = assets.filter((a) => a.id !== clip.assetId && a.kind !== 'audio');

  const applyAspectCrop = (targetRatio: number | null) => {
    if (!targetRatio) {
      upd({ crop: { ...DEFAULT_CROP } });
      return;
    }
    const sw = asset?.width || 1080;
    const sh = asset?.height || 1920;
    const srcRatio = sw / Math.max(1, sh);
    if (Math.abs(srcRatio - targetRatio) < 0.01) {
      upd({ crop: { ...DEFAULT_CROP } });
    } else if (srcRatio > targetRatio) {
      const keep = targetRatio / srcRatio;
      const side = (1 - keep) * 0.5;
      upd({ crop: { l: side, r: side, t: 0, b: 0 } });
    } else {
      const keep = srcRatio / targetRatio;
      const tb = (1 - keep) * 0.5;
      upd({ crop: { l: 0, r: 0, t: tb, b: tb } });
    }
  };

  return (
    <>
      <Section
        title="Transform"
        right={
          <button type="button" className="text-[11px] text-faint hover:text-fg" onClick={() => getState().updateClip(clip.id, { x: 0, y: 0, scale: 1, rotation: 0, perspX: 0, perspY: 0, opacity: 1, flipH: false, flipV: false, keyframes: {} })}>
            Reset
          </button>
        }
      >
        <div className="flex flex-wrap gap-1">
          <Btn size="sm" onClick={() => upd({ flipH: !clip.flipH })} active={clip.flipH} title="Flip horizontally">
            <FlipHorizontal2 size={12} /> Flip H
          </Btn>
          <Btn size="sm" onClick={() => upd({ flipV: !clip.flipV })} active={!!clip.flipV} title="Flip vertically">
            <FlipVertical2 size={12} /> Flip V
          </Btn>
          <Btn
            size="sm"
            onClick={() => {
              const r = ((((clipValue(clip, 'rotation', lt) + 90 + 180) % 360) + 360) % 360) - 180;
              getState().setAnimated(clip.id, 'rotation', r);
            }}
            title="Rotate +90°"
          >
            <RotateCw size={12} /> 90°
          </Btn>
          {clip.type !== 'text' && (
            <Btn size="sm" onClick={() => void freezeFrameAtPlayhead(clip.id)} title="Freeze frame at playhead">
              <Snowflake size={12} /> Freeze
            </Btn>
          )}
          <Btn size="sm" onClick={() => copyClipAttributes(clip.id)} title="Copy visual & FX attributes">
            <Copy size={12} /> Copy FX
          </Btn>
          <Btn size="sm" disabled={!copiedAttrs} onClick={() => pasteClipAttributes([clip.id])} title="Paste copied attributes">
            <ClipboardPaste size={12} /> Paste FX
          </Btn>
          {clip.type !== 'text' && replacers.length > 0 && (
            <Btn size="sm" active={replaceOpen} onClick={() => setReplaceOpen((v) => !v)} title="Replace clip media while keeping edits">
              <RefreshCw size={12} /> Replace
            </Btn>
          )}
        </div>
        <Field label={`Layer (${trackName})`}>
          <Btn size="sm" onClick={() => getState().moveClipLayer(clip.id, -1)} title="Move layer up (render above other layers)">
            <ArrowUp size={12} /> Up
          </Btn>
          <Btn size="sm" onClick={() => getState().moveClipLayer(clip.id, 1)} title="Move layer down (render below other layers)">
            <ArrowDown size={12} /> Down
          </Btn>
        </Field>
        {replaceOpen && replacers.length > 0 && (
          <div className="space-y-1 rounded-lg border border-line bg-ink p-2">
            <div className="text-[10.5px] font-medium text-muted">Choose replacement media:</div>
            <div className="max-h-28 space-y-1 overflow-y-auto">
              {replacers.map((a) => (
                <button
                  key={a.id}
                  type="button"
                  onClick={() => {
                    replaceClipMedia(clip.id, a.id);
                    setReplaceOpen(false);
                  }}
                  className="block w-full truncate rounded px-2 py-1 text-left text-[11.5px] hover:bg-hover"
                >
                  {a.name}
                </button>
              ))}
            </div>
          </div>
        )}
        <AnimSlider clip={clip} prop="scale" label="Scale" min={5} max={400} k={100} def={100} unit="%" />
        <AnimSlider clip={clip} prop="x" label="Position X" min={-100} max={100} k={100} step={0.5} def={0} />
        <AnimSlider clip={clip} prop="y" label="Position Y" min={-100} max={100} k={100} step={0.5} def={0} />
        <AnimSlider clip={clip} prop="rotation" label="Rotation" min={-180} max={180} def={0} unit="°" />
        <AnimSlider clip={clip} prop="opacity" label="Opacity" min={0} max={100} k={100} def={100} unit="%" />
        {hasKf ? (
          <div className="flex items-center justify-between gap-2 rounded-lg bg-ink/60 px-2 py-1.5">
            <span className="text-[11.5px] text-muted">{ease ? 'Ease out of this keyframe' : 'Keyframes active — move the playhead and change a value'}</span>
            {ease && (
              <Select<Ease> value={ease} onChange={(e) => onKeyProps.forEach((k) => getState().setKeyframeEase(clip.id, k, e))} className="w-28 shrink-0">
                <option value="linear">Linear</option>
                <option value="easeInOut">Smooth</option>
                <option value="easeIn">Ease in</option>
                <option value="easeOut">Ease out</option>
                <option value="backOut">Overshoot</option>
                <option value="bounce">Bounce</option>
                <option value="elastic">Elastic</option>
                <option value="hold">Hold</option>
              </Select>
            )}
            {!ease && (
              <button type="button" className="shrink-0 text-[11.5px] text-accent hover:underline" onClick={() => getState().clearKeyframes(clip.id)}>
                Clear
              </button>
            )}
          </div>
        ) : (
          <p className="text-[11px] leading-snug text-faint">Tap a ◇ to drop a keyframe at the playhead, then move the playhead and change the value to animate.</p>
        )}
        {clip.type !== 'text' && (
          <>
            <Field label="Fit">
              <Segmented value={clip.fit} onChange={(v) => upd({ fit: v })} options={[{ value: 'contain', label: 'Fit' }, { value: 'cover', label: 'Fill' }]} className="w-32" />
            </Field>
            <Slider label="Corner radius" value={clip.radius} min={0} max={100} def={0} onChange={(v) => upd({ radius: v }, 'radius')} />
          </>
        )}
      </Section>

      <Section
        title="3D Perspective & Blend"
        defaultOpen={Math.abs(clip.perspX ?? 0) > 0.01 || Math.abs(clip.perspY ?? 0) > 0.01 || (clip.type !== 'text' && clip.blend !== 'normal')}
      >
        <AnimSlider clip={clip} prop="perspX" label="Perspective X" min={-75} max={75} def={0} unit="°" />
        <AnimSlider clip={clip} prop="perspY" label="Perspective Y" min={-75} max={75} def={0} unit="°" />
        {clip.type !== 'text' && (
          <Field label="Blend">
            <Select<BlendMode> value={clip.blend} onChange={(v) => upd({ blend: v })} className="w-36">
              <option value="normal">Normal</option>
              <option value="screen">Screen</option>
              <option value="add">Add / Linear</option>
              <option value="multiply">Multiply</option>
              <option value="overlay">Overlay</option>
              <option value="softLight">Soft Light</option>
              <option value="darken">Darken</option>
              <option value="lighten">Lighten</option>
              <option value="difference">Difference</option>
              <option value="exclusion">Exclusion</option>
            </Select>
          </Field>
        )}
      </Section>

      {clip.type !== 'text' && (
        <>
          <Section title="PiP & Split Layout" defaultOpen={false}>
            <div className="grid grid-cols-3 gap-1">
              {PIP_LAYOUTS.map((p) => (
                <Btn key={p.id} size="sm" onClick={() => applyPipPreset(clip.id, p.id)}>
                  {p.label}
                </Btn>
              ))}
            </div>
          </Section>

          <Section
            title={
              <span className="flex items-center gap-1.5">
                <Crop size={11} /> Crop
              </span>
            }
            defaultOpen={crop.l > 0 || crop.r > 0 || crop.t > 0 || crop.b > 0}
            right={
              <button type="button" className="text-[11px] text-faint hover:text-fg" onClick={() => upd({ crop: { ...DEFAULT_CROP } })}>
                Reset
              </button>
            }
          >
            <div className="flex flex-wrap gap-1">
              <Btn size="sm" onClick={() => applyAspectCrop(null)}>Free</Btn>
              <Btn size="sm" onClick={() => applyAspectCrop(1)}>1:1</Btn>
              <Btn size="sm" onClick={() => applyAspectCrop(4 / 5)}>4:5</Btn>
              <Btn size="sm" onClick={() => applyAspectCrop(9 / 16)}>9:16</Btn>
              <Btn size="sm" onClick={() => applyAspectCrop(16 / 9)}>16:9</Btn>
            </div>
            <Slider label="Left" value={Math.round(crop.l * 100)} min={0} max={45} def={0} format={(v) => `${v}%`} onChange={(v) => upd({ crop: { ...crop, l: Math.min(0.9 - crop.r, v / 100) } }, 'crp')} />
            <Slider label="Right" value={Math.round(crop.r * 100)} min={0} max={45} def={0} format={(v) => `${v}%`} onChange={(v) => upd({ crop: { ...crop, r: Math.min(0.9 - crop.l, v / 100) } }, 'crp')} />
            <Slider label="Top" value={Math.round(crop.t * 100)} min={0} max={45} def={0} format={(v) => `${v}%`} onChange={(v) => upd({ crop: { ...crop, t: Math.min(0.9 - crop.b, v / 100) } }, 'crp')} />
            <Slider label="Bottom" value={Math.round(crop.b * 100)} min={0} max={45} def={0} format={(v) => `${v}%`} onChange={(v) => upd({ crop: { ...crop, b: Math.min(0.9 - crop.t, v / 100) } }, 'crp')} />
          </Section>

          <Section title="Border & Drop Shadow" defaultOpen={border.width > 0 || shadow.opacity > 0}>
            <Slider
              label="Border width"
              value={border.width}
              min={0}
              max={30}
              def={0}
              left={<Color value={border.color} onChange={(v) => upd({ border: { ...border, color: v } }, 'bcol')} label="Border colour" />}
              onChange={(v) => upd({ border: { ...border, width: v } }, 'bw')}
            />
            <Slider
              label="Shadow opacity"
              value={Math.round(shadow.opacity * 100)}
              min={0}
              max={100}
              def={0}
              format={(v) => `${v}%`}
              left={<Color value={shadow.color} onChange={(v) => upd({ shadow: { ...shadow, color: v } }, 'shcol')} label="Shadow colour" />}
              onChange={(v) => upd({ shadow: { ...shadow, opacity: v / 100 } }, 'shop')}
            />
            {shadow.opacity > 0.005 && (
              <>
                <Slider label="Shadow blur" value={shadow.blur} min={0} max={60} def={18} onChange={(v) => upd({ shadow: { ...shadow, blur: v } }, 'shb')} />
                <Slider label="Shadow X" value={shadow.x} min={-40} max={40} def={0} onChange={(v) => upd({ shadow: { ...shadow, x: v } }, 'shx')} />
                <Slider label="Shadow Y" value={shadow.y} min={-40} max={40} def={8} onChange={(v) => upd({ shadow: { ...shadow, y: v } }, 'shy')} />
              </>
            )}
          </Section>
        </>
      )}
    </>
  );
}

function SpeedSection({ clip }: { clip: Clip }) {
  const ramp = clip.speedRamp ?? 'none';
  return (
    <Section title="Speed & Reverse">
      <Slider label="Playback speed" value={clip.speed} min={0.25} max={4} step={0.05} def={1} format={(v) => `${v.toFixed(2)}×`} onChange={(v) => getState().setSpeed(clip.id, v)} />
      <div className="flex gap-1">
        {[0.5, 1, 1.5, 2, 3].map((v) => (
          <Btn key={v} size="sm" className="flex-1 px-0" active={Math.abs(clip.speed - v) < 0.01} onClick={() => getState().setSpeed(clip.id, v)}>
            {v}×
          </Btn>
        ))}
      </div>
      <div className="pt-1">
        <span className="mb-1 block text-[11.5px] text-muted">Speed curve (Ramp)</span>
        <div className="grid grid-cols-3 gap-1">
          {SPEED_RAMPS.map((r) => (
            <Btn key={r.id} size="sm" active={ramp === r.id} onClick={() => getState().updateClip(clip.id, { speedRamp: r.id })} className="px-1 text-[11px]">
              {r.name}
            </Btn>
          ))}
        </div>
      </div>
      <Toggle label="Reverse playback" hint="Plays video frames & audio backwards." value={!!clip.reversed} onChange={(v) => getState().updateClip(clip.id, { reversed: v })} />
      <p className="text-[11px] text-faint">Clip length on timeline: {formatClock(clip.duration)}.</p>
    </Section>
  );
}

function AdjustTab({ clip }: { clip: Clip }) {
  const tick = useStore((s) => s.mediaTick);
  const compareOriginal = useStore((s) => s.compareOriginal);
  // Keep clip.look + clip.lookIntensity intact so manual Adjust stacks on top of the active CapCut Filter
  const setF = (key: keyof Filters, v: number) => getState().updateClip(clip.id, { filters: { ...clip.filters, [key]: v } }, { coalesce: `f:${key}:${clip.id}` });
  const upd = (patch: Partial<Clip>, key = 'bg') => getState().updateClip(clip.id, patch, { coalesce: key + clip.id });
  const seg = tick >= 0 ? segmenterState() : 'idle';
  const activePreset = findLookPreset(clip.look);
  const quickLooks = LOOKS.filter((l) => l.popular || l.id === clip.look);
  return (
    <>
      <Section
        title="CapCut Filter"
        right={
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => getState().setCompareOriginal(!compareOriginal)}
              title="Compare with original"
              className={cx('inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10.5px] font-medium', compareOriginal ? 'bg-accent text-accent-ink' : 'text-muted hover:text-fg')}
            >
              <Eye size={11} /> {compareOriginal ? 'Original' : 'Compare'}
            </button>
            {activePreset && (
              <button type="button" className="text-[11px] text-faint hover:text-fg" onClick={() => resetLook([clip.id])}>
                Clear
              </button>
            )}
            <button type="button" className="text-[11px] text-accent hover:underline" onClick={() => getState().setPanel('looks')}>
              All ({LOOKS.length - 1})
            </button>
          </div>
        }
      >
        <div className="scroll-thin -mx-1 flex gap-1.5 overflow-x-auto px-1 pb-1">
          {quickLooks.map((l) => (
            <button
              key={l.id}
              type="button"
              onClick={() => applyLook(l.id, [clip.id])}
              className={cx(
                'shrink-0 rounded-lg px-2.5 py-1.5 text-[11.5px]',
                clip.look === l.id || (l.id === 'none' && (!clip.look || clip.look === 'none')) ? 'bg-accent text-accent-ink' : 'bg-ink text-muted hover:text-fg',
              )}
            >
              {l.name}
            </button>
          ))}
        </div>
        {activePreset && (
          <Slider
            label="Filter intensity"
            value={clip.lookIntensity ?? 100}
            min={0}
            max={100}
            def={100}
            format={(v) => `${Math.round(v)}%`}
            onChange={(v) => setLookIntensity(v, [clip.id])}
          />
        )}
      </Section>
      <Section
        title="Adjust"
        right={
          <button type="button" className="text-[11px] text-faint hover:text-fg" onClick={() => getState().updateClip(clip.id, { filters: { ...DEFAULT_FILTERS } })}>
            Reset
          </button>
        }
      >
        {ADJUST_FIELDS.map((a) => (
          <Slider key={a.key} label={a.label} value={clip.filters[a.key] ?? 0} min={a.min} max={a.max} def={0} onChange={(v) => setF(a.key, v)} />
        ))}
      </Section>
      {clip.type !== 'adjustment' && (
        <Section title="Background">
          <Toggle
            label="Remove background"
            hint={clip.removeBg ? (seg === 'ready' ? 'Person cut-out is running on this device.' : seg === 'failed' ? 'Could not start the segmentation model in this browser.' : 'Loading the on-device model…') : 'Cuts out people — works offline, no upload.'}
            value={clip.removeBg}
            busy={clip.removeBg && seg === 'loading'}
            onChange={(v) => upd({ removeBg: v })}
          />
          <Toggle label="Chroma key" hint="Remove a green/blue screen colour." value={clip.chroma.enabled} onChange={(v) => upd({ chroma: { ...clip.chroma, enabled: v } })} />
          {clip.chroma.enabled && (
            <>
              <Field label="Key colour">
                <Color value={clip.chroma.color} onChange={(v) => upd({ chroma: { ...clip.chroma, color: v } }, 'ck')} />
                {['#00d639', '#1947ff', '#ffffff', '#000000'].map((c) => (
                  <button key={c} type="button" aria-label={`Key ${c}`} className="h-5 w-5 rounded-full border border-line-strong" style={{ background: c }} onClick={() => upd({ chroma: { ...clip.chroma, color: c } })} />
                ))}
              </Field>
              <Slider label="Tolerance" value={clip.chroma.similarity * 100} min={1} max={70} def={22} onChange={(v) => upd({ chroma: { ...clip.chroma, similarity: v / 100 } }, 'cks')} />
              <Slider label="Edge softness" value={clip.chroma.smoothness * 100} min={0} max={40} def={10} onChange={(v) => upd({ chroma: { ...clip.chroma, smoothness: v / 100 } }, 'ckm')} />
            </>
          )}
        </Section>
      )}
    </>
  );
}

const SHAPES: { id: ShapeMaskType; name: string }[] = [
  { id: 'none', name: 'None' },
  { id: 'circle', name: 'Circle' },
  { id: 'rect', name: 'Rect' },
  { id: 'linear', name: 'Split' },
  { id: 'mirror', name: 'Mirror' },
];

function FxMaskTab({ clip }: { clip: Clip }) {
  const ef = clip.effect ?? DEFAULT_EFFECT;
  const sm = clip.shapeMask ?? DEFAULT_SHAPE_MASK;
  const upd = (patch: Partial<Clip>, key = 'fx') => getState().updateClip(clip.id, patch, { coalesce: key + clip.id });
  return (
    <>
      <Section title="Video Effect">
        <VideoEffectPicker
          compact
          value={ef.type}
          onSelect={(v) =>
            upd({
              effect: {
                ...ef,
                type: v,
                intensity: v === 'glow' && ef.type !== 'glow' ? 85 : ef.intensity,
                scattering: ef.scattering ?? 55,
                threshold: ef.threshold ?? 45,
                glowColor: ef.glowColor ?? '#ffffff',
                preserveAlpha: ef.preserveAlpha ?? true,
              },
            })
          }
        />
        <EffectControls compact effect={ef} onChange={(patch, key) => upd({ effect: { ...ef, ...patch } }, key ?? 'fx')} />
      </Section>
      <Section
        title="Shape Mask"
        right={
          sm.shape !== 'none' && (
            <button type="button" className="text-[11px] text-faint hover:text-fg" onClick={() => upd({ shapeMask: { ...DEFAULT_SHAPE_MASK } })}>
              Reset
            </button>
          )
        }
      >
        <div className="grid grid-cols-5 gap-1">
          {SHAPES.map((sh) => (
            <Btn key={sh.id} size="sm" active={sm.shape === sh.id} onClick={() => upd({ shapeMask: { ...sm, shape: sh.id } })} className="px-1 text-[11px]">
              {sh.name}
            </Btn>
          ))}
        </div>
        {sm.shape !== 'none' && (
          <>
            <Slider label="Center X" value={Math.round(sm.x * 100)} min={-50} max={50} def={0} format={(v) => `${v}%`} onChange={(v) => upd({ shapeMask: { ...sm, x: v / 100 } }, 'mx')} />
            <Slider label="Center Y" value={Math.round(sm.y * 100)} min={-50} max={50} def={0} format={(v) => `${v}%`} onChange={(v) => upd({ shapeMask: { ...sm, y: v / 100 } }, 'my')} />
            {(sm.shape === 'circle' || sm.shape === 'rect') && <Slider label="Width" value={Math.round(sm.w * 100)} min={10} max={150} def={65} format={(v) => `${v}%`} onChange={(v) => upd({ shapeMask: { ...sm, w: v / 100 } }, 'mw')} />}
            {sm.shape !== 'linear' && <Slider label="Height" value={Math.round(sm.h * 100)} min={10} max={150} def={65} format={(v) => `${v}%`} onChange={(v) => upd({ shapeMask: { ...sm, h: v / 100 } }, 'mh')} />}
            <Slider label="Rotation" value={sm.rotation} min={-180} max={180} def={0} format={(v) => `${v}°`} onChange={(v) => upd({ shapeMask: { ...sm, rotation: v } }, 'mr')} />
            <Slider label="Feather" value={Math.round(sm.feather * 100)} min={0} max={40} def={8} format={(v) => `${v}%`} onChange={(v) => upd({ shapeMask: { ...sm, feather: v / 100 } }, 'mf')} />
            {sm.shape === 'rect' && <Slider label="Corner" value={Math.round(sm.radius * 100)} min={0} max={45} def={12} format={(v) => `${v}%`} onChange={(v) => upd({ shapeMask: { ...sm, radius: v / 100 } }, 'mrad')} />}
            <Toggle label="Invert mask" value={sm.invert} onChange={(v) => upd({ shapeMask: { ...sm, invert: v } })} />
          </>
        )}
      </Section>
    </>
  );
}

function AudioSection({ clip }: { clip: Clip }) {
  const tick = useStore((s) => s.mediaTick);
  const [minSilence, setMinSilence] = useState(0.5);
  const [syncVideoAudio, setSyncVideoAudio] = useState(true);
  const rt = clip.assetId && tick >= 0 ? runtime.get(clip.assetId) : undefined;
  const upd = (patch: Partial<Clip>, key: string) => getState().updateClip(clip.id, patch, { coalesce: key + clip.id });
  if (rt && rt.audio === null) return <div className="p-4 text-[12px] text-muted">This clip has no audio track.</div>;
  const loading = !rt || rt.audio === undefined;
  const panPct = Math.round((clip.pan ?? 0) * 100);
  const silPreview = !loading ? analyzeClipSilences(clip.id, { minSilence, thresholdDb: -34 }) : null;
  return (
    <>
      <Section title="Volume & Pan">
        {loading && <Note>Decoding audio…</Note>}
        <AnimSlider clip={clip} prop="volume" label="Volume" min={0} max={300} k={100} def={100} unit="%" />
        <Slider
          label="Stereo pan"
          value={panPct}
          min={-100}
          max={100}
          def={0}
          format={(v) => (v === 0 ? 'Center' : v < 0 ? `L ${-v}` : `R ${v}`)}
          onChange={(v) => upd({ pan: v / 100 }, 'pan')}
        />
        <Slider label="Fade in" value={clip.fadeIn} min={0} max={Math.min(5, clip.duration)} step={0.05} def={0} format={(v) => `${v.toFixed(2)}s`} onChange={(v) => upd({ fadeIn: v }, 'fi')} />
        <Slider label="Fade out" value={clip.fadeOut} min={0} max={Math.min(5, clip.duration)} step={0.05} def={0} format={(v) => `${v.toFixed(2)}s`} onChange={(v) => upd({ fadeOut: v }, 'fo')} />
        <Toggle label="Mute clip" value={clip.muted} onChange={(v) => upd({ muted: v }, 'mute')} />
      </Section>
      <Section title="Voice Effects & Clean-up">
        <Field label="Voice changer">
          <Select<VoiceEffect> value={clip.voiceEffect ?? 'none'} onChange={(v) => upd({ voiceEffect: v }, 'vfx')} className="w-36">
            {VOICE_EFFECTS.map((v) => (
              <option key={v.id} value={v.id}>
                {v.name}
              </option>
            ))}
          </Select>
        </Field>
        <Toggle label="Reduce noise" hint="Learns the room hiss from quiet moments and gates it out." value={clip.denoise} busy={clip.denoise && !rt?.denoised} disabled={loading} onChange={(v) => setDenoise(clip, v)} />
        <Toggle label="Enhance voice" hint="Rumble filter, presence lift and gentle compression." value={clip.enhance} onChange={(v) => upd({ enhance: v }, 'enh')} />
        <Toggle label="Normalise loudness" hint={rt?.normGain ? `Applies ${(20 * Math.log10(rt.normGain)).toFixed(1)} dB to hit speech level.` : 'Evens out quiet recordings.'} value={clip.normalize} onChange={(v) => upd({ normalize: v }, 'norm')} />
      </Section>
      <Section title="Silence Removal & Beats" defaultOpen={false}>
        <div className="flex items-center justify-between gap-2">
          <span className="text-[12px] text-muted">Min silence (sec)</span>
          <div className="flex items-center gap-1">
            <input
              type="number"
              min={0.1}
              max={15}
              step={0.05}
              value={minSilence}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (!Number.isNaN(v)) setMinSilence(clamp(v, 0.1, 15));
              }}
              aria-label="Minimum silence seconds"
              className="h-6 w-14 rounded border border-line bg-ink px-1.5 text-right font-mono text-[11.5px] text-fg focus:border-accent focus:outline-none"
            />
            <span className="text-[11px] text-faint">s</span>
          </div>
        </div>
        <Slider value={Math.min(5, minSilence)} min={0.15} max={5} step={0.05} def={0.5} onChange={setMinSilence} />
        <div className="flex gap-1">
          {[0.3, 0.5, 1.0, 1.5, 2.0].map((v) => (
            <Btn key={v} size="sm" className="h-6 flex-1 px-0 text-[10.5px]" active={Math.abs(minSilence - v) < 0.01} onClick={() => setMinSilence(v)}>
              {v}s
            </Btn>
          ))}
        </div>
        <Toggle
          label="Sync Video + Audio"
          hint="Keep detached/layered video and audio tracks locked together."
          value={syncVideoAudio}
          onChange={setSyncVideoAudio}
        />
        {silPreview && (
          <div className="text-[11px] text-muted">
            {silPreview.silences.length
              ? `Found ${silPreview.silences.length} pause${silPreview.silences.length > 1 ? 's' : ''} · saves ${silPreview.removedSec.toFixed(1)}s`
              : `No silences ≥ ${minSilence.toFixed(2)}s detected`}
          </div>
        )}
        <Btn
          className="w-full"
          disabled={loading || !silPreview?.silences.length}
          onClick={() => removeSilencesSmart({ refClipId: clip.id, mode: syncVideoAudio ? 'sync' : 'clip', minSilence, thresholdDb: -34 })}
        >
          <Scissors size={14} /> Remove silences
        </Btn>
        <div className="grid grid-cols-2 gap-1.5">
          <Btn size="sm" disabled={loading} onClick={() => detectClipBeats(clip.id)}>
            Detect beats
          </Btn>
          <Btn size="sm" disabled={loading} onClick={() => sliceClipAtBeats(clip.id)}>
            Slice at beats
          </Btn>
        </div>
        <Btn size="sm" className="w-full" onClick={() => getState().setPanel('beats')}>
          <AudioWaveform size={13} /> Open Audio Studio…
        </Btn>
        <Btn className="w-full" disabled={loading} onClick={() => autoDuckMusic(clip.id)}>
          Auto-duck under voiceover
        </Btn>
        {clip.type === 'video' && (
          <Btn className="w-full" disabled={loading} onClick={() => detachAudio(clip.id)}>
            <Unlink2 size={14} /> Detach audio to its own track
          </Btn>
        )}
      </Section>
    </>
  );
}

const MOTIONS: { id: MotionPreset; name: string }[] = [
  { id: 'zoomIn', name: 'Slow zoom in' },
  { id: 'zoomOut', name: 'Slow zoom out' },
  { id: 'panLeft', name: 'Pan left' },
  { id: 'panRight', name: 'Pan right' },
  { id: 'drift', name: 'Handheld drift' },
];

function AnimateTab({ clip }: { clip: Clip }) {
  const project = useStore((s) => s.project);
  const [animTab, setAnimTab] = useState<'in' | 'out' | 'loop' | 'cut'>('in');
  const upd = (patch: Partial<Clip>, key = 'anim') => getState().updateClip(clip.id, patch, { coalesce: key + clip.id });
  const prev = previousAdjacent(project, clip);
  const nKf = Object.values(clip.keyframes).reduce((m, k) => m + (k?.length ?? 0), 0);
  const activeTab = clip.type === 'text' && animTab === 'cut' ? 'in' : animTab;

  if (clip.type === 'adjustment') {
    return (
      <Section title="Adjustment Strength">
        <AnimSlider clip={clip} prop="opacity" label="Opacity / Mix" min={0} max={100} k={100} def={100} unit="%" />
        <div className="space-y-1">
          <div className="text-[11.5px] text-muted">Fade In / Out</div>
          <div className="grid grid-cols-2 gap-1.5">
            {(
              [
                ['none', 'Hard Cut'],
                ['fade', 'Smooth Fade'],
              ] as const
            ).map(([val, label]) => (
              <Btn key={val} size="sm" active={clip.animIn === val} onClick={() => upd({ animIn: val, animOut: val })}>
                {label}
              </Btn>
            ))}
          </div>
        </div>
        <Slider label="Duration" value={clip.animDur} min={0.05} max={1.5} step={0.05} def={0.35} format={(v) => `${v.toFixed(2)}s`} onChange={(v) => upd({ animDur: v }, 'animdur')} />
      </Section>
    );
  }
  return (
    <>
      <Section title="Animation & Transition">
        <Segmented
          value={activeTab}
          onChange={setAnimTab}
          options={
            clip.type === 'text'
              ? [
                  { value: 'in', label: clip.animIn !== 'none' ? 'In •' : 'In' },
                  { value: 'out', label: clip.animOut !== 'none' ? 'Out •' : 'Out' },
                  { value: 'loop', label: clip.animLoop && clip.animLoop !== 'none' ? 'Loop •' : 'Loop' },
                ]
              : [
                  { value: 'in', label: clip.animIn !== 'none' ? 'In •' : 'In' },
                  { value: 'out', label: clip.animOut !== 'none' ? 'Out •' : 'Out' },
                  { value: 'loop', label: clip.animLoop && clip.animLoop !== 'none' ? 'Loop •' : 'Loop' },
                  { value: 'cut', label: clip.transitionIn ? 'Cut •' : 'Cut' },
                ]
          }
        />

        {activeTab === 'in' && (
          <div className="space-y-2.5 pt-1">
            <Slider label="In length" value={clip.animDur} min={0.05} max={1.5} step={0.05} def={0.35} format={(v) => `${v.toFixed(2)}s`} onChange={(v) => upd({ animDur: v }, 'animdur')} />
            <ClipAnimPicker compact mode="in" includeTypewriter={clip.type === 'text'} value={clip.animIn} onSelect={(v) => upd({ animIn: v })} />
          </div>
        )}

        {activeTab === 'out' && (
          <div className="space-y-2.5 pt-1">
            <Slider label="Out length" value={clip.animDur} min={0.05} max={1.5} step={0.05} def={0.35} format={(v) => `${v.toFixed(2)}s`} onChange={(v) => upd({ animDur: v }, 'animdur')} />
            <ClipAnimPicker compact mode="out" includeTypewriter={false} value={clip.animOut} onSelect={(v) => upd({ animOut: v })} />
          </div>
        )}

        {activeTab === 'loop' && (
          <div className="pt-1">
            <LoopAnimPicker compact value={clip.animLoop ?? 'none'} onSelect={(v) => upd({ animLoop: v })} />
          </div>
        )}

        {activeTab === 'cut' && clip.type !== 'text' && (
          <div className="space-y-2.5 pt-1">
            {clip.transitionIn && (
              <Slider
                label="Transition length"
                value={clip.transitionIn.duration}
                min={0.1}
                max={2}
                step={0.05}
                def={0.5}
                format={(v) => `${v.toFixed(2)}s`}
                onChange={(v) => upd({ transitionIn: { ...clip.transitionIn!, duration: v } }, 'trd')}
              />
            )}
            <TransitionPicker
              compact
              allowNone
              value={clip.transitionIn?.type ?? null}
              onSelect={(v) => upd({ transitionIn: v ? { type: v, duration: clip.transitionIn?.duration ?? 0.5 } : null })}
            />
            {!prev && <p className="text-[11px] leading-snug text-faint">No clip touches this one on the left, so the transition plays against the background.</p>}
          </div>
        )}
      </Section>
      <Section title="Motion presets">
        <div className="grid grid-cols-2 gap-1.5">
          {MOTIONS.map((m) => (
            <Btn key={m.id} size="sm" onClick={() => applyMotion(clip.id, m.id)}>
              {m.name}
            </Btn>
          ))}
          <Btn size="sm" variant="ghost" disabled={!nKf} onClick={() => getState().clearKeyframes(clip.id)}>
            <Eraser size={13} /> Clear ({nKf})
          </Btn>
        </div>
        <p className="text-[11px] leading-snug text-faint">Presets write ordinary keyframes — fine-tune them from the Transform section.</p>
      </Section>
    </>
  );
}

function TextTab({ clip }: { clip: Clip }) {
  const s = clip.style;
  const customFonts = useCustomFonts();
  const fontFile = useRef<HTMLInputElement>(null);
  const set = (patch: Partial<TextStyle>, key = 'st') => getState().updateClip(clip.id, { style: { ...s, ...patch } }, { coalesce: key + clip.id });
  const font = findFontEntry(s.fontFamily) ?? FONTS[0];
  const isCustomSelected = customFonts.find((f) => f.family === s.fontFamily);
  const banglaFonts = FONTS.filter((f) => f.group === 'bangla');
  const latinFonts = FONTS.filter((f) => f.group !== 'bangla');
  const captions = useStore((st) => st.project.clips.filter((c) => c.caption).length);
  return (
    <>
      <Section title="Text">
        <textarea
          value={clip.text}
          onChange={(e) => getState().updateClip(clip.id, { text: e.target.value }, { coalesce: 'text' + clip.id })}
          rows={3}
          placeholder="Type here…"
          className="scroll-thin block w-full resize-y rounded-lg border border-line bg-ink px-2.5 py-2 text-[13px] leading-snug text-fg placeholder:text-faint focus:border-accent focus:outline-none"
        />
        <div className="flex items-center gap-1.5">
          <Select
            value={s.fontFamily}
            onChange={(v) => {
              const target = findFontEntry(v) ?? font;
              set({ fontFamily: v, weight: target.weights.includes(s.weight) ? s.weight : target.weights.slice(-1)[0] });
            }}
            label="Font"
            className="min-w-0 flex-1"
          >
            {customFonts.length > 0 && (
              <optgroup label="Uploaded fonts">
                {customFonts.map((f) => (
                  <option key={f.id} value={f.family}>
                    {f.label}
                  </option>
                ))}
              </optgroup>
            )}
            <optgroup label="Bangla fonts (বাংলা)">
              {banglaFonts.map((f) => (
                <option key={f.family} value={f.family}>
                  {f.label}
                </option>
              ))}
            </optgroup>
            <optgroup label="English / Display fonts">
              {latinFonts.map((f) => (
                <option key={f.family} value={f.family}>
                  {f.label}
                </option>
              ))}
            </optgroup>
          </Select>
          <Btn size="sm" onClick={() => fontFile.current?.click()} title="Upload custom font (.ttf, .otf, .woff, .woff2)">
            <Upload size={12} /> Font
          </Btn>
          {isCustomSelected && (
            <IconBtn
              label="Remove uploaded font"
              className="h-7 w-7 text-faint hover:text-danger"
              onClick={async () => {
                await removeCustomFont(isCustomSelected.id);
                set({ fontFamily: FONTS[0].family, weight: FONTS[0].weights[0] });
                getState().toast(`Removed ${isCustomSelected.label}`, 'info');
              }}
            >
              <Trash2 size={13} />
            </IconBtn>
          )}
          <input
            ref={fontFile}
            type="file"
            accept=".ttf,.otf,.woff,.woff2"
            multiple
            hidden
            onChange={async (e) => {
              const files = e.target.files ? [...e.target.files] : [];
              e.target.value = '';
              if (!files.length) return;
              const added = await uploadCustomFonts(files);
              if (!added.length) return getState().toast('Could not load font file (.ttf/.otf/.woff2)', 'error');
              set({ fontFamily: added[0].family, weight: 400 });
              getState().toast(`Loaded font “${added[0].label}”`, 'ok');
            }}
          />
        </div>
        <div className="flex items-center gap-1.5">
          {font.weights.length > 1 && <Segmented value={s.weight} onChange={(v) => set({ weight: v })} options={font.weights.map((w) => ({ value: w, label: String(w) }))} className="flex-1" />}
          <IconBtn label="Italic" active={s.italic} onClick={() => set({ italic: !s.italic })}>
            <Italic size={15} />
          </IconBtn>
          <IconBtn label="Uppercase" active={s.uppercase} onClick={() => set({ uppercase: !s.uppercase })}>
            <CaseUpper size={16} />
          </IconBtn>
          <Color value={s.color} onChange={(v) => set({ color: v }, 'col')} label="Text colour" />
        </div>
        <Toggle
          label="Gradient fill"
          value={!!s.gradientColor}
          onChange={(on) => set({ gradientColor: on ? (s.gradientColor || '#ff6a3d') : '' })}
        />
        {s.gradientColor && (
          <div className="space-y-1.5">
            <Field label="End colour">
              <Color value={s.gradientColor} onChange={(v) => set({ gradientColor: v }, 'gcol')} label="Gradient colour" />
            </Field>
            <Slider label="Gradient angle" value={s.gradientAngle ?? 90} min={0} max={360} def={90} format={(v) => `${v}°`} onChange={(v) => set({ gradientAngle: v }, 'gang')} />
          </div>
        )}
        <Slider label="Size" value={s.fontSize} min={16} max={400} def={96} onChange={(v) => set({ fontSize: v }, 'fs')} />
        <Slider label="Curve / Arc" value={s.curve ?? 0} min={-100} max={100} def={0} onChange={(v) => set({ curve: v }, 'crv')} />
        <Field label="Align">
          <Segmented
            value={s.align}
            onChange={(v) => set({ align: v })}
            className="w-32"
            options={[
              { value: 'left', label: <AlignLeft size={14} /> },
              { value: 'center', label: <AlignCenter size={14} /> },
              { value: 'right', label: <AlignRight size={14} /> },
            ]}
          />
        </Field>
        <Slider label="Letter spacing" value={s.letterSpacing} min={-6} max={40} step={0.5} def={0} onChange={(v) => set({ letterSpacing: v }, 'ls')} />
        <Slider label="Line height" value={s.lineHeight} min={0.8} max={2} step={0.02} def={1.12} onChange={(v) => set({ lineHeight: v }, 'lh')} />
        <Slider label="Wrap width" value={Math.round(s.maxWidth * 100)} min={20} max={100} def={86} format={(v) => `${v}%`} onChange={(v) => set({ maxWidth: v / 100 }, 'mw')} />
      </Section>
      <Section title="Outline & shadow">
        <Slider label="Outline" value={s.strokeWidth} min={0} max={40} def={0} left={<Color value={s.strokeColor} onChange={(v) => set({ strokeColor: v }, 'sc')} label="Outline colour" />} onChange={(v) => set({ strokeWidth: v }, 'sw')} />
        <Slider label="Shadow blur" value={s.shadowBlur} min={0} max={60} def={0} left={<Color value={s.shadowColor} onChange={(v) => set({ shadowColor: v }, 'shc')} label="Shadow colour" />} onChange={(v) => set({ shadowBlur: v }, 'shb')} />
        <Slider label="Shadow offset" value={s.shadowY} min={0} max={30} def={0} onChange={(v) => set({ shadowY: v }, 'shy')} />
      </Section>
      <Section title="Background box" defaultOpen={s.bgOpacity > 0}>
        <Slider label="Opacity" value={Math.round(s.bgOpacity * 100)} min={0} max={100} def={0} left={<Color value={s.bgColor} onChange={(v) => set({ bgColor: v }, 'bgc')} label="Box colour" />} format={(v) => `${v}%`} onChange={(v) => set({ bgOpacity: v / 100 }, 'bgo')} />
        <Slider label="Padding" value={s.bgPadding} min={0} max={80} def={22} onChange={(v) => set({ bgPadding: v }, 'bgp')} />
        <Slider label="Roundness" value={s.bgRadius} min={0} max={80} def={18} onChange={(v) => set({ bgRadius: v }, 'bgr')} />
      </Section>
      <Section title="Word highlight">
        <Field label="Style">
          <Segmented value={s.highlight} onChange={(v) => set({ highlight: v })} className="w-44" options={[{ value: 'none', label: 'Off' }, { value: 'color', label: 'Colour' }, { value: 'box', label: 'Box' }]} />
          <Color value={s.highlightColor} onChange={(v) => set({ highlightColor: v }, 'hlc')} label="Highlight colour" />
        </Field>
        <p className="text-[11px] leading-snug text-faint">Highlights the word being spoken. Auto captions carry exact word timing; other text is spread evenly.</p>
        {clip.caption && captions > 1 && (
          <Btn
            className="w-full"
            onClick={() => {
              const st = getState();
              const ids = st.project.clips.filter((c) => c.caption && c.id !== clip.id).map((c) => c.id);
              st.updateClips(ids, () => ({ style: { ...clip.style }, x: clip.x, y: clip.y, scale: clip.scale, rotation: clip.rotation, animIn: clip.animIn, animOut: clip.animOut, animDur: clip.animDur }));
              st.toast(`Style applied to ${ids.length + 1} captions`, 'ok');
            }}
          >
            <Sparkles size={14} /> Apply style to all {captions} captions
          </Btn>
        )}
      </Section>
    </>
  );
}

export function Inspector({ tab: controlledTab, onTabChange }: { tab?: string; onTabChange?: (tab: string) => void } = {}) {
  const selection = useStore((s) => s.selection);
  const copiedAttrs = useStore((s) => s.copiedAttrs);
  const width = useStore((s) => s.project.width);
  const height = useStore((s) => s.project.height);
  const background = useStore((s) => s.project.background);
  const clip = useStore((s) => (s.selection.length === 1 ? s.project.clips.find((c) => c.id === s.selection[0]) : undefined));
  const [innerTab, setInnerTab] = useState<string>('main');
  const tab = controlledTab ?? innerTab;
  const setTab = onTabChange ?? setInnerTab;

  if (!clip) {
    return (
      <div className="flex h-full flex-col">
        {selection.length > 1 ? (
          <div className="flex flex-1 flex-col items-center justify-center gap-3 p-6 text-center">
            <p className="text-[13px] font-medium text-fg">{selection.length} clips selected</p>
            <div className="flex flex-wrap justify-center gap-2">
              <Btn onClick={() => getState().duplicateSelected()}>
                <Copy size={14} /> Duplicate
              </Btn>
              {copiedAttrs && (
                <Btn onClick={() => pasteClipAttributes(getState().selection)}>
                  <ClipboardPaste size={14} /> Paste FX
                </Btn>
              )}
              <Btn variant="danger" onClick={() => getState().removeClips(getState().selection)}>
                <Trash2 size={14} /> Delete
              </Btn>
            </div>
          </div>
        ) : (
          <div className="scroll-thin flex-1 overflow-y-auto">
            <div className="border-b border-line px-3.5 py-3">
              <h2 className="font-display text-[13.5px] font-semibold tracking-tight text-fg">Canvas Setup</h2>
              <p className="mt-0.5 text-[11px] text-muted">Project aspect ratio & background</p>
            </div>
            <Section title="Aspect Ratio">
              <div className="grid grid-cols-2 gap-1.5">
                {CANVAS_PRESETS.map((p) => {
                  const active = p.w === width && p.h === height;
                  return (
                    <Btn
                      key={p.id}
                      size="sm"
                      active={active}
                      className="justify-between px-2.5"
                      onClick={() => getState().setCanvas(p.w, p.h)}
                    >
                      <span className="font-mono text-[11px]">{p.label}</span>
                      <span className="truncate text-[10.5px] opacity-75">{p.hint}</span>
                    </Btn>
                  );
                })}
              </div>
              <Field label="Background color">
                <Color value={background} onChange={(v) => getState().patchProject({ background: v })} label="Canvas background colour" />
              </Field>
            </Section>
            <div className="flex flex-col items-center gap-2 px-5 py-7 text-center">
              <span className="flex h-10 w-10 items-center justify-center rounded-xl border border-line bg-raised text-muted">
                <MousePointerClick size={18} />
              </span>
              <p className="max-w-[210px] text-[11.5px] leading-relaxed text-muted">
                Select any clip on the timeline or stage to adjust transform, color, FX, audio & animation.
              </p>
            </div>
          </div>
        )}
      </div>
    );
  }

  const tabs: { id: string; label: string }[] =
    clip.type === 'text'
      ? [
          { id: 'main', label: 'Text' },
          { id: 'transform', label: 'Layout' },
          { id: 'animate', label: 'Anim' },
        ]
      : clip.type === 'audio'
        ? [
            { id: 'main', label: 'Audio' },
            { id: 'speed', label: 'Speed' },
          ]
        : clip.type === 'adjustment'
          ? [
              { id: 'adjust', label: 'Color' },
              { id: 'fx', label: 'FX' },
              { id: 'animate', label: 'Fade' },
            ]
          : clip.type === 'image'
            ? [
                { id: 'main', label: 'Basic' },
                { id: 'adjust', label: 'Color' },
                { id: 'fx', label: 'FX' },
                { id: 'animate', label: 'Anim' },
              ]
            : [
                { id: 'main', label: 'Basic' },
                { id: 'speed', label: 'Speed' },
                { id: 'adjust', label: 'Color' },
                { id: 'fx', label: 'FX' },
                { id: 'audio', label: 'Audio' },
                { id: 'animate', label: 'Anim' },
              ];
  const cur = tabs.some((t) => t.id === tab) ? tab : tabs[0].id;

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex shrink-0 items-center gap-2 border-b border-line px-3 py-2">
        <span
          className={cx(
            'h-2.5 w-2.5 shrink-0 rounded-sm',
            clip.type === 'video'
              ? 'bg-clip-video'
              : clip.type === 'image'
                ? 'bg-clip-image'
                : clip.type === 'audio'
                  ? 'bg-clip-audio'
                  : clip.type === 'adjustment'
                    ? 'bg-clip-adjustment'
                    : clip.caption
                      ? 'bg-clip-caption'
                      : 'bg-clip-text',
          )}
        />
        <span className="min-w-0 flex-1 truncate text-[12.5px] font-medium">{clip.type === 'text' ? (clip.caption ? 'Caption' : 'Text') : clip.name || 'Adjustment'}</span>
        <span className="shrink-0 font-mono text-[11px] tabular-nums text-faint">{formatClock(clip.duration)}</span>
        <IconBtn label="Delete clip" className="h-7 w-7" onClick={() => getState().removeClips([clip.id])}>
          <Trash2 size={14} />
        </IconBtn>
      </div>
      {tabs.length > 1 && (
        <div className="shrink-0 border-b border-line px-2 py-1.5">
          <Segmented value={cur} onChange={setTab} options={tabs.map((t) => ({ value: t.id, label: t.label }))} className="w-full" />
        </div>
      )}
      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto overscroll-contain pb-6">
        {clip.type === 'audio' && cur === 'main' && <AudioSection clip={clip} />}
        {clip.type === 'text' && cur === 'main' && <TextTab clip={clip} />}
        {clip.type === 'text' && cur === 'transform' && <TransformSection clip={clip} />}
        {(clip.type === 'video' || clip.type === 'image') && cur === 'main' && <TransformSection clip={clip} />}
        {(clip.type === 'video' || clip.type === 'audio') && cur === 'speed' && <SpeedSection clip={clip} />}
        {cur === 'adjust' && clip.type !== 'text' && clip.type !== 'audio' && <AdjustTab clip={clip} />}
        {cur === 'fx' && clip.type !== 'text' && clip.type !== 'audio' && <FxMaskTab clip={clip} />}
        {cur === 'audio' && clip.type === 'video' && <AudioSection clip={clip} />}
        {cur === 'animate' && clip.type !== 'audio' && <AnimateTab clip={clip} />}
        {clip.type === 'audio' && cur === 'main' && (
          <div className="flex items-center gap-2 px-3 pt-3 text-[11px] text-faint">
            <AudioLines size={13} /> Everything here is processed locally with Web Audio.
          </div>
        )}
      </div>
    </div>
  );
}
