import { Check, Sparkles } from 'lucide-react';
import { useState, type CSSProperties } from 'react';
import {
  CLIP_ANIMS,
  EFFECT_CATEGORIES,
  LOOP_ANIMS,
  TRANSITION_CATEGORIES,
  TRANSITIONS,
  VIDEO_EFFECTS,
  type EffectCategory,
  type TransitionCategory,
} from '../lib/defaults';
import type { ClipAnim, LoopAnim, TransitionType, VideoEffect, VideoEffectType } from '../types';
import { Btn, Color, cx, Field, Slider, Toggle } from './ui';

const TR_STAGE_STYLE: Record<TransitionType, CSSProperties> = {
  crossfade: { animation: 'oc-tr-crossfade 1.7s ease-in-out infinite' },
  dipBlack: { animation: 'oc-tr-black 1.7s ease-in-out infinite' },
  dipWhite: { animation: 'oc-tr-white 1.7s ease-in-out infinite' },
  shake: { animation: 'oc-tr-shake 1.3s ease-in-out infinite' },
  shakeH: { animation: 'oc-tr-shakeH 1.25s ease-in-out infinite' },
  shakeV: { animation: 'oc-tr-shakeV 1.25s ease-in-out infinite' },
  camShake: { animation: 'oc-tr-shake 1.15s ease-in-out infinite' },
  flashShake: { animation: 'oc-tr-flashShake 1.35s ease-in-out infinite' },
  zoomShake: { animation: 'oc-tr-zoomShake 1.35s ease-in-out infinite' },
  rotateShake: { animation: 'oc-tr-rotateShake 1.4s ease-in-out infinite' },
  glitchShake: { animation: 'oc-tr-glitchShake 1.3s steps(3) infinite' },
  pullIn: { animation: 'oc-tr-pullIn 1.45s cubic-bezier(0.2, 0.7, 0.2, 1) infinite' },
  pullOut: { animation: 'oc-tr-pullOut 1.45s cubic-bezier(0.2, 0.7, 0.2, 1) infinite' },
  whipLeft: { animation: 'oc-tr-slideL 1.1s cubic-bezier(0.2, 0.85, 0.2, 1) infinite', filter: 'blur(0.6px)' },
  whipRight: { animation: 'oc-tr-slideR 1.1s cubic-bezier(0.2, 0.85, 0.2, 1) infinite', filter: 'blur(0.6px)' },
  flash: { animation: 'oc-tr-white 1.35s ease-in-out infinite' },
  zoomIn: { animation: 'oc-tr-pullIn 1.65s ease-in-out infinite' },
  zoomOut: { animation: 'oc-tr-pullOut 1.65s ease-in-out infinite' },
  blur: { animation: 'oc-tr-blur 1.6s ease-in-out infinite' },
  spin: { animation: 'oc-tr-spin 1.55s ease-in-out infinite' },
  rotateIn: { animation: 'oc-tr-rotateIn 1.5s ease-in-out infinite' },
  slideLeft: { animation: 'oc-tr-slideL 1.55s ease-in-out infinite' },
  slideRight: { animation: 'oc-tr-slideR 1.55s ease-in-out infinite' },
  slideUp: { animation: 'oc-tr-slideU 1.55s ease-in-out infinite' },
  slideDown: { animation: 'oc-tr-slideD 1.55s ease-in-out infinite' },
  wipeRight: { animation: 'oc-tr-wipeR 1.6s ease-in-out infinite' },
  wipeLeft: { animation: 'oc-tr-wipeL 1.6s ease-in-out infinite' },
  wipeUp: { animation: 'oc-tr-wipeU 1.6s ease-in-out infinite' },
  wipeDown: { animation: 'oc-tr-wipeD 1.6s ease-in-out infinite' },
};

const ANIM_STAGE_STYLE: Record<ClipAnim, CSSProperties> = {
  none: {},
  fade: { animation: 'oc-tr-crossfade 1.6s ease-in-out infinite' },
  pop: { animation: 'oc-anim-pop 1.55s ease-out infinite' },
  bounce: { animation: 'oc-anim-bounce 1.65s ease-out infinite' },
  shakeIn: { animation: 'oc-tr-shake 1.3s ease-in-out infinite' },
  swing: { animation: 'oc-anim-swing 1.6s ease-in-out infinite' },
  flip: { animation: 'oc-anim-flip 1.65s ease-in-out infinite' },
  slideUp: { animation: 'oc-tr-slideU 1.55s ease-out infinite' },
  slideDown: { animation: 'oc-tr-slideD 1.55s ease-out infinite' },
  slideLeft: { animation: 'oc-tr-slideL 1.55s ease-out infinite' },
  slideRight: { animation: 'oc-tr-slideR 1.55s ease-out infinite' },
  wipeRight: { animation: 'oc-tr-wipeR 1.55s ease-out infinite' },
  zoom: { animation: 'oc-tr-pullOut 1.55s ease-out infinite' },
  spin: { animation: 'oc-tr-spin 1.6s ease-out infinite' },
  blur: { animation: 'oc-tr-blur 1.6s ease-out infinite' },
  typewriter: { animation: 'oc-tr-wipeR 1.65s steps(6) infinite' },
};

const LOOP_STAGE_STYLE: Record<LoopAnim, CSSProperties> = {
  none: {},
  pulse: { animation: 'oc-loop-pulse 1.1s ease-in-out infinite' },
  float: { animation: 'oc-loop-float 1.6s ease-in-out infinite' },
  swing: { animation: 'oc-loop-swing 1.4s ease-in-out infinite' },
  wobble: { animation: 'oc-loop-wobble 1.2s ease-in-out infinite' },
  spin: { animation: 'oc-loop-spin 2.1s linear infinite' },
  shake: { animation: 'oc-loop-shake 0.55s linear infinite' },
  shakeH: { animation: 'oc-loop-shakeH 0.45s linear infinite' },
  shakeV: { animation: 'oc-loop-shakeV 0.45s linear infinite' },
  glitch: { animation: 'oc-tr-glitchShake 0.85s steps(2) infinite' },
  blink: { animation: 'oc-loop-blink 0.9s ease-in-out infinite' },
};

const FX_STAGE_STYLE: Record<VideoEffectType, CSSProperties> = {
  none: {},
  shake: { animation: 'oc-loop-shake 0.6s linear infinite' },
  shakeH: { animation: 'oc-loop-shakeH 0.48s linear infinite' },
  shakeV: { animation: 'oc-loop-shakeV 0.48s linear infinite' },
  shakeHard: { animation: 'oc-fx-shakeHard 0.42s linear infinite' },
  shakeSlow: { animation: 'oc-fx-shakeSlow 2.1s ease-in-out infinite' },
  flash: { animation: 'oc-fx-flash 1.0s ease-in-out infinite' },
  strobe: { animation: 'oc-fx-strobe 0.55s linear infinite' },
  zoomPulse: { animation: 'oc-loop-pulse 0.9s ease-in-out infinite' },
  glitch: { animation: 'oc-tr-glitchShake 0.85s steps(2) infinite' },
  chromatic: { animation: 'oc-fx-chromatic 1.3s ease-in-out infinite' },
  vhs: { animation: 'oc-fx-vhs 1.35s linear infinite' },
  retroCam: { animation: 'oc-fx-shakeSlow 2.2s ease-in-out infinite', filter: 'sepia(0.35) contrast(1.1) saturate(1.15)' },
  edgeGlow: { filter: 'invert(0.85) hue-rotate(155deg) saturate(2.2) contrast(1.6)' },
  blurPulse: { animation: 'oc-fx-blurPulse 1.25s ease-in-out infinite' },
  pixelate: { imageRendering: 'pixelated' },
  mirror2: {},
  mirror4: {},
  kaleido: { animation: 'oc-loop-spin 5s linear infinite' },
  halftone: {},
  fisheye: {},
  glow: { animation: 'oc-fx-glow 1.4s ease-in-out infinite' },
};

function MiniTransitionBox({ id, glyph, active }: { id: TransitionType | 'none'; glyph: string; active: boolean }) {
  if (id === 'none') {
    return (
      <span className="relative flex h-9 w-full items-center justify-center overflow-hidden rounded-lg bg-ink/90">
        <span className="h-5 w-px bg-line-strong" />
        <span className="ml-1.5 text-[10px] font-medium text-faint">Cut</span>
      </span>
    );
  }
  const animStyle = TR_STAGE_STYLE[id];
  const darkBase = id === 'dipBlack';
  const brightBase = id === 'dipWhite' || id === 'flash' || id === 'flashShake';
  return (
    <span className="relative block h-9 w-full overflow-hidden rounded-lg bg-ink">
      {/* Clip A */}
      <span
        className={cx(
          'absolute inset-0 block',
          darkBase ? 'bg-[#090a09]' : brightBase ? 'bg-[#2a3b47]' : 'bg-gradient-to-br from-[#235d6b] via-[#1c404b] to-[#122026]',
        )}
      >
        <span className="absolute left-2 top-1.5 text-[8.5px] font-bold tracking-wider text-white/45">A</span>
      </span>
      {/* Animated incoming Clip B */}
      <span
        className="oc-pv absolute inset-0 flex items-center justify-center bg-gradient-to-br from-accent/95 via-[#ff8352] to-[#d94d26]"
        style={animStyle}
      >
        <span className="absolute right-1.5 bottom-1 text-[8.5px] font-bold tracking-wider text-black/45">B</span>
        <span className={cx('text-[12px] leading-none drop-shadow-sm', active ? 'text-white' : 'text-white/95')}>{glyph}</span>
      </span>
    </span>
  );
}

function MiniAnimBox({ anim, mode, compact }: { anim: ClipAnim; mode: 'in' | 'out'; compact?: boolean }) {
  const baseStyle = ANIM_STAGE_STYLE[anim];
  const style: CSSProperties =
    anim === 'none'
      ? {}
      : {
          ...baseStyle,
          animationDirection: mode === 'out' && anim !== 'shakeIn' && anim !== 'swing' ? 'reverse' : 'normal',
        };
  return (
    <span className={cx('relative flex w-full items-center justify-center overflow-hidden rounded-lg bg-ink', compact ? 'h-8' : 'h-9')}>
      <span className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_50%_40%,rgba(255,255,255,0.06),transparent_70%)]" />
      {anim === 'none' ? (
        <span className="h-4 w-6 rounded-[4px] border border-dashed border-line-strong" />
      ) : (
        <span
          className="oc-pv flex h-5 w-7 items-center justify-center rounded-[5px] bg-gradient-to-br from-accent to-accent-soft text-[9px] font-bold text-accent-ink shadow-sm"
          style={style}
        >
          {anim === 'typewriter' ? 'Aa' : '■'}
        </span>
      )}
    </span>
  );
}

function MiniLoopBox({ anim, compact }: { anim: LoopAnim; compact?: boolean }) {
  return (
    <span className={cx('relative flex w-full items-center justify-center overflow-hidden rounded-lg bg-ink', compact ? 'h-8' : 'h-9')}>
      <span className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_50%_40%,rgba(255,255,255,0.06),transparent_70%)]" />
      {anim === 'none' ? (
        <span className="h-4 w-6 rounded-[4px] border border-dashed border-line-strong" />
      ) : (
        <span
          className="oc-pv flex h-5 w-7 items-center justify-center rounded-[5px] bg-gradient-to-br from-[#3594a8] to-[#56c3b6] text-[9px] font-bold text-ink shadow-sm"
          style={LOOP_STAGE_STYLE[anim]}
        >
          ◆
        </span>
      )}
    </span>
  );
}

function MiniEffectBox({ id, glyph, compact }: { id: VideoEffectType; glyph: string; compact?: boolean }) {
  const hCls = compact ? 'h-8' : 'h-10';
  if (id === 'none') {
    return (
      <span className={cx('relative flex w-full items-center justify-center overflow-hidden rounded-lg bg-ink', hCls)}>
        <span className="h-4 w-4 rounded-full border border-line-strong" />
      </span>
    );
  }

  return (
    <span className={cx('relative block w-full overflow-hidden rounded-lg bg-ink', hCls)}>
      <span
        className="oc-pv relative block h-full w-full overflow-hidden"
        style={FX_STAGE_STYLE[id]}
      >
        {/* Reference miniature landscape / portrait orb */}
        <span className="absolute inset-0 bg-gradient-to-b from-[#234d7a] via-[#5e8dad] to-[#1a3e38]" />
        {id === 'glow' && (
          <span
            className="pointer-events-none absolute inset-0"
            style={{
              background: 'radial-gradient(circle at 50% 50%, rgba(255, 232, 185, 0.85) 0%, rgba(255, 168, 92, 0.35) 38%, transparent 72%)',
            }}
          />
        )}
        <span
          className={cx(
            'absolute left-1/2 top-1/2 h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full bg-gradient-to-br from-[#ffd6a5] to-[#e07a5f] shadow-sm',
            id === 'fisheye' && 'scale-125 rounded-[45%]',
            id === 'glow' && 'shadow-[0_0_10px_3px_rgba(255,228,175,0.95)]',
          )}
        />
        {id === 'mirror2' && <span className="absolute inset-y-0 left-1/2 w-px bg-white/65" />}
        {id === 'mirror4' && (
          <>
            <span className="absolute inset-y-0 left-1/2 w-px bg-white/65" />
            <span className="absolute inset-x-0 top-1/2 h-px bg-white/65" />
          </>
        )}
        {id === 'pixelate' && (
          <span
            className="absolute inset-0 opacity-65"
            style={{
              backgroundImage:
                'linear-gradient(to right, rgba(0,0,0,0.45) 1px, transparent 1px), linear-gradient(to bottom, rgba(0,0,0,0.45) 1px, transparent 1px)',
              backgroundSize: '6px 6px',
            }}
          />
        )}
        {id === 'halftone' && (
          <span
            className="absolute inset-0 opacity-65"
            style={{
              backgroundImage: 'radial-gradient(circle, rgba(10,10,10,0.8) 1.5px, transparent 1.6px)',
              backgroundSize: '5px 5px',
            }}
          />
        )}
        {id === 'vhs' && (
          <span
            className="absolute inset-0 opacity-50"
            style={{
              backgroundImage: 'repeating-linear-gradient(to bottom, transparent 0 2px, rgba(0,0,0,0.55) 2px 3px)',
            }}
          />
        )}
        {id === 'kaleido' && (
          <span
            className="absolute inset-0 opacity-45"
            style={{
              backgroundImage:
                'conic-gradient(from 0deg at 50% 50%, rgba(255,106,61,0.5) 0 45deg, transparent 45deg 90deg, rgba(127,208,138,0.5) 90deg 135deg, transparent 135deg 180deg, rgba(255,106,61,0.5) 180deg 225deg, transparent 225deg 270deg, rgba(127,208,138,0.5) 270deg 315deg, transparent 315deg 360deg)',
            }}
          />
        )}
        <span className="absolute bottom-0.5 right-1 text-[9.5px] leading-none text-white/85 drop-shadow">{glyph}</span>
      </span>
    </span>
  );
}

export function TransitionPicker({
  value,
  onSelect,
  allowNone = false,
  compact = false,
  defaultCategory = 'All',
}: {
  value: TransitionType | null;
  onSelect: (type: TransitionType | null) => void;
  allowNone?: boolean;
  compact?: boolean;
  defaultCategory?: 'All' | TransitionCategory;
}) {
  const [cat, setCat] = useState<'All' | TransitionCategory>(defaultCategory);

  const items = TRANSITIONS.filter((t) => {
    if (cat === 'All') return true;
    if (cat === 'Popular') return !!t.popular;
    return t.category === cat;
  });

  return (
    <div className="space-y-2">
      <div className="scroll-thin -mx-0.5 flex gap-1 overflow-x-auto px-0.5 pb-0.5">
        {TRANSITION_CATEGORIES.map((c) => (
          <button
            key={c}
            type="button"
            onClick={() => setCat(c)}
            className={cx(
              'shrink-0 whitespace-nowrap rounded-lg px-2 py-1 text-[10.5px] font-medium transition-colors',
              cat === c ? 'bg-accent text-accent-ink' : 'bg-raised text-muted hover:text-fg',
            )}
          >
            {c}
          </button>
        ))}
      </div>

      <div className={cx('grid grid-cols-3', compact ? 'gap-1.5' : 'gap-2')}>
        {allowNone && (cat === 'All' || cat === 'Popular') && (
          <button
            type="button"
            onClick={() => onSelect(null)}
            className={cx(
              'group relative flex flex-col gap-1 rounded-xl bg-raised p-1.5 text-left transition-shadow',
              value === null
                ? 'shadow-[0_0_0_2px_var(--color-accent)]'
                : 'shadow-[inset_0_0_0_1px_var(--color-line)] hover:shadow-[inset_0_0_0_1px_var(--color-line-strong)]',
            )}
          >
            <MiniTransitionBox id="none" glyph="—" active={value === null} />
            <span className={cx('truncate text-center text-[10px] leading-tight', value === null ? 'font-semibold text-fg' : 'text-muted group-hover:text-fg')}>
              None
            </span>
          </button>
        )}

        {items.map((t) => {
          const on = value === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => onSelect(t.id)}
              className={cx(
                'group relative flex flex-col gap-1 rounded-xl bg-raised p-1.5 text-left transition-shadow',
                on
                  ? 'shadow-[0_0_0_2px_var(--color-accent)]'
                  : 'shadow-[inset_0_0_0_1px_var(--color-line)] hover:shadow-[inset_0_0_0_1px_var(--color-line-strong)]',
              )}
            >
              <MiniTransitionBox id={t.id} glyph={t.glyph} active={on} />
              <span className={cx('truncate text-center text-[10px] leading-tight', on ? 'font-semibold text-fg' : 'text-muted group-hover:text-fg')}>
                {t.name}
              </span>
              {on && (
                <span className="absolute right-2 top-2 flex h-3.5 w-3.5 items-center justify-center rounded-full bg-accent text-accent-ink shadow">
                  <Check size={9} strokeWidth={3} />
                </span>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
}

export function ClipAnimPicker({
  value,
  onSelect,
  mode = 'in',
  includeTypewriter = false,
  compact = false,
}: {
  value: ClipAnim;
  onSelect: (anim: ClipAnim) => void;
  mode?: 'in' | 'out';
  includeTypewriter?: boolean;
  compact?: boolean;
}) {
  const list = includeTypewriter ? CLIP_ANIMS : CLIP_ANIMS.filter((a) => a.id !== 'typewriter');
  return (
    <div className={cx('grid grid-cols-3', compact ? 'gap-1.5' : 'gap-2')}>
      {list.map((a) => {
        const on = value === a.id;
        return (
          <button
            key={a.id}
            type="button"
            onClick={() => onSelect(a.id)}
            className={cx(
              'group relative flex flex-col gap-1 rounded-xl bg-raised p-1.5 text-left transition-shadow',
              on
                ? 'shadow-[0_0_0_2px_var(--color-accent)]'
                : 'shadow-[inset_0_0_0_1px_var(--color-line)] hover:shadow-[inset_0_0_0_1px_var(--color-line-strong)]',
            )}
          >
            <MiniAnimBox anim={a.id} mode={mode} compact={compact} />
            <span className={cx('truncate text-center text-[10px] leading-tight', on ? 'font-semibold text-fg' : 'text-muted group-hover:text-fg')}>
              {a.name}
            </span>
            {on && (
              <span className="absolute right-2 top-2 flex h-3.5 w-3.5 items-center justify-center rounded-full bg-accent text-accent-ink shadow">
                <Check size={9} strokeWidth={3} />
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}

export function LoopAnimPicker({
  value,
  onSelect,
  compact = false,
}: {
  value: LoopAnim;
  onSelect: (anim: LoopAnim) => void;
  compact?: boolean;
}) {
  return (
    <div className={cx('grid grid-cols-3', compact ? 'gap-1.5' : 'gap-2')}>
      {LOOP_ANIMS.map((a) => {
        const on = value === a.id;
        return (
          <button
            key={a.id}
            type="button"
            onClick={() => onSelect(a.id)}
            className={cx(
              'group relative flex flex-col gap-1 rounded-xl bg-raised p-1.5 text-left transition-shadow',
              on
                ? 'shadow-[0_0_0_2px_var(--color-accent)]'
                : 'shadow-[inset_0_0_0_1px_var(--color-line)] hover:shadow-[inset_0_0_0_1px_var(--color-line-strong)]',
            )}
          >
            <MiniLoopBox anim={a.id} compact={compact} />
            <span className={cx('truncate text-center text-[10px] leading-tight', on ? 'font-semibold text-fg' : 'text-muted group-hover:text-fg')}>
              {a.name}
            </span>
            {on && (
              <span className="absolute right-2 top-2 flex h-3.5 w-3.5 items-center justify-center rounded-full bg-accent text-accent-ink shadow">
                <Check size={9} strokeWidth={3} />
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}

export function VideoEffectPicker({
  value,
  onSelect,
  disabled = false,
  allowNone = true,
  compact = false,
  defaultCategory = 'All',
}: {
  value: VideoEffectType;
  onSelect: (ef: VideoEffectType) => void;
  disabled?: boolean;
  allowNone?: boolean;
  compact?: boolean;
  defaultCategory?: 'All' | EffectCategory;
}) {
  const [cat, setCat] = useState<'All' | EffectCategory>(defaultCategory);

  const items = VIDEO_EFFECTS.filter((e) => {
    if (!allowNone && e.id === 'none') return false;
    if (cat === 'All') return true;
    return e.id === 'none' ? allowNone : e.category === cat;
  });

  return (
    <div className="space-y-2">
      <div className="scroll-thin -mx-0.5 flex gap-1 overflow-x-auto px-0.5 pb-0.5">
        {EFFECT_CATEGORIES.map((c) => (
          <button
            key={c}
            type="button"
            onClick={() => setCat(c)}
            className={cx(
              'shrink-0 whitespace-nowrap rounded-lg px-2 py-1 text-[10.5px] font-medium transition-colors',
              cat === c ? 'bg-accent text-accent-ink' : 'bg-raised text-muted hover:text-fg',
            )}
          >
            {c}
          </button>
        ))}
      </div>

      <div className={cx('grid grid-cols-3', compact ? 'gap-1.5' : 'gap-2')}>
        {items.map((ef) => {
          const on = value === ef.id;
          return (
            <button
              key={ef.id}
              type="button"
              disabled={disabled}
              onClick={() => onSelect(ef.id)}
              className={cx(
                'group relative flex flex-col gap-1 rounded-xl bg-raised p-1.5 text-left transition-shadow disabled:opacity-40',
                on
                  ? 'shadow-[0_0_0_2px_var(--color-accent)]'
                  : 'shadow-[inset_0_0_0_1px_var(--color-line)] hover:shadow-[inset_0_0_0_1px_var(--color-line-strong)]',
              )}
            >
              <MiniEffectBox id={ef.id} glyph={ef.glyph} compact={compact} />
              <span className={cx('truncate text-center text-[10px] leading-tight', on ? 'font-semibold text-fg' : 'text-muted group-hover:text-fg')}>
                {ef.name}
              </span>
              {ef.badge && !on && (
                <span className="pointer-events-none absolute left-2 top-2 rounded bg-ink/80 px-1 py-[1px] text-[8px] font-semibold uppercase tracking-wide text-accent">
                  {ef.badge}
                </span>
              )}
              {on && (
                <span className="absolute right-2 top-2 flex h-3.5 w-3.5 items-center justify-center rounded-full bg-accent text-accent-ink shadow">
                  {ef.id === 'none' ? <Check size={9} strokeWidth={3} /> : <Sparkles size={9} />}
                </span>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
}

export function VisualSelectionButton({
  kind,
  value,
  open,
  onToggle,
}: {
  kind: 'transition' | 'effect';
  value: string;
  open: boolean;
  onToggle: () => void;
}) {
  const tr = kind === 'transition' ? TRANSITIONS.find((t) => t.id === value) : undefined;
  const fx = kind === 'effect' ? VIDEO_EFFECTS.find((e) => e.id === value) : undefined;
  const label = tr?.name ?? fx?.name ?? value;

  return (
    <button
      type="button"
      onClick={onToggle}
      className={cx(
        'flex min-w-0 flex-1 items-center gap-2 rounded-lg bg-ink px-2 py-1 text-left transition-shadow',
        open ? 'shadow-[0_0_0_1.5px_var(--color-accent)]' : 'shadow-[inset_0_0_0_1px_var(--color-line)] hover:shadow-[inset_0_0_0_1px_var(--color-line-strong)]',
      )}
    >
      <span className="h-6 w-9 shrink-0 overflow-hidden rounded">
        {tr ? <MiniTransitionBox id={tr.id} glyph={tr.glyph} active={open} /> : fx ? <MiniEffectBox id={fx.id} glyph={fx.glyph} compact /> : null}
      </span>
      <span className="min-w-0 flex-1 truncate text-[11.5px] font-medium text-fg">{label}</span>
      <span className="shrink-0 text-[10px] text-faint">{open ? '▲' : '▼'}</span>
    </button>
  );
}

const GLOW_SWATCHES = ['#ffffff', '#38bdf8', '#ff6a3d', '#facc15', '#f43f5e', '#a855f7'];

export function EffectControls({
  effect,
  compact = false,
  onChange,
}: {
  effect: VideoEffect;
  compact?: boolean;
  onChange: (patch: Partial<VideoEffect>, coalesceKey?: string) => void;
}) {
  if (effect.type === 'none') return null;

  if (effect.type === 'glow') {
    const glowColor = effect.glowColor ?? '#ffffff';
    return (
      <div className={cx('space-y-2 rounded-xl bg-raised shadow-[inset_0_0_0_1px_var(--color-line)]', compact ? 'mt-2 p-2' : 'mb-3 p-2.5')}>
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <span className="text-[11.5px] font-semibold text-fg">Node Glow</span>
            <span className="rounded bg-accent/15 px-1.5 py-[1px] text-[9.5px] font-medium text-accent">Bloom</span>
          </div>
          <Btn
            size="sm"
            variant="ghost"
            onClick={() =>
              onChange({
                intensity: 85,
                scattering: 55,
                threshold: 45,
                glowColor: '#ffffff',
                preserveAlpha: true,
              })
            }
          >
            Reset
          </Btn>
        </div>

        <Slider
          label="Scattering"
          value={effect.scattering ?? 55}
          min={0}
          max={100}
          def={55}
          format={(v) => `${Math.round(v)}%`}
          onChange={(v) => onChange({ scattering: v }, 'efxscat')}
        />
        <Slider
          label="Threshold"
          value={effect.threshold ?? 45}
          min={0}
          max={100}
          def={45}
          format={(v) => `${Math.round(v)}%`}
          onChange={(v) => onChange({ threshold: v }, 'efxthr')}
        />
        <Slider
          label="Intensity"
          value={effect.intensity}
          min={0}
          max={200}
          def={85}
          format={(v) => `${Math.round(v)}%`}
          onChange={(v) => onChange({ intensity: v }, 'efxi')}
        />

        <Field label="Glow Color">
          <div className="flex items-center gap-1">
            {GLOW_SWATCHES.map((hex) => {
              const active = glowColor.toLowerCase() === hex;
              return (
                <button
                  key={hex}
                  type="button"
                  aria-label={`Glow color ${hex}`}
                  onClick={() => onChange({ glowColor: hex })}
                  className={cx(
                    'h-4 w-4 rounded-full border transition-transform',
                    active ? 'scale-110 border-accent ring-1 ring-accent' : 'border-line-strong hover:scale-105',
                  )}
                  style={{ background: hex }}
                />
              );
            })}
          </div>
          <Color label="Glow color" value={glowColor} onChange={(v) => onChange({ glowColor: v }, 'efxcol')} />
        </Field>

        <Toggle
          label="HDR Exposure Blend"
          hint="Soft screen roll-off like Node Video (off = raw additive)."
          value={effect.preserveAlpha ?? true}
          onChange={(v) => onChange({ preserveAlpha: v })}
        />
      </div>
    );
  }

  return (
    <div className={cx('space-y-2 rounded-xl bg-raised shadow-[inset_0_0_0_1px_var(--color-line)]', compact ? 'mt-2 p-2' : 'mb-3 p-2.5')}>
      <Slider
        label="Intensity"
        value={effect.intensity}
        min={5}
        max={100}
        def={60}
        format={(v) => `${Math.round(v)}%`}
        onChange={(v) => onChange({ intensity: v }, 'efxi')}
      />
      <Slider
        label="Speed"
        value={effect.speed}
        min={5}
        max={100}
        def={50}
        format={(v) => `${Math.round(v)}%`}
        onChange={(v) => onChange({ speed: v }, 'efxs')}
      />
    </div>
  );
}

