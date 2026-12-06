export type TrackKind = 'video' | 'text' | 'audio';
export interface Track {
  id: string;
  kind: TrackKind;
  name: string;
  muted: boolean;
  hidden: boolean;
  locked: boolean;
  solo?: boolean;
}

export type ClipType = 'video' | 'image' | 'audio' | 'text' | 'adjustment';
export type AnimProp = 'x' | 'y' | 'scale' | 'rotation' | 'perspX' | 'perspY' | 'opacity' | 'volume';
export type Ease = 'linear' | 'easeIn' | 'easeOut' | 'easeInOut' | 'backOut' | 'bounce' | 'elastic' | 'hold';
export interface Keyframe {
  t: number;
  v: number;
  ease: Ease;
}

export interface Filters {
  brightness: number;
  contrast: number;
  saturation: number;
  temperature: number;
  tint: number;
  hue: number;
  fade: number;
  blur: number;
  sharpen: number;
  vignette: number;
  grain: number;
  rgbSplit: number;
  exposure: number;
  highlights: number;
  shadows: number;
  vibrance: number;
  brilliance?: number;
  clarity?: number;
  blacks?: number;
  whites?: number;
  halation?: number;
}

export interface LookTone {
  shadowTint?: [number, number, number];
  highlightTint?: [number, number, number];
  midTint?: [number, number, number];
  fadeColor?: [number, number, number];
  sCurve?: number;
  tealOrange?: number;
  monoStrength?: number;
  bwMix?: [number, number, number];
  goldPop?: number;
  greenShift?: number;
  warmGlow?: number;
  coolTint?: number;
}

export interface Chroma {
  enabled: boolean;
  color: string;
  similarity: number;
  smoothness: number;
}

export interface CropRect {
  l: number;
  r: number;
  t: number;
  b: number;
}

export type ShapeMaskType = 'none' | 'circle' | 'rect' | 'linear' | 'mirror';
export interface ShapeMask {
  shape: ShapeMaskType;
  x: number;
  y: number;
  w: number;
  h: number;
  rotation: number;
  feather: number;
  radius: number;
  invert: boolean;
}

export type VideoEffectType =
  | 'none'
  | 'glow'
  | 'shake'
  | 'shakeH'
  | 'shakeV'
  | 'shakeHard'
  | 'shakeSlow'
  | 'flash'
  | 'strobe'
  | 'zoomPulse'
  | 'glitch'
  | 'chromatic'
  | 'vhs'
  | 'retroCam'
  | 'edgeGlow'
  | 'blurPulse'
  | 'pixelate'
  | 'mirror2'
  | 'mirror4'
  | 'kaleido'
  | 'halftone'
  | 'fisheye';

export interface VideoEffect {
  type: VideoEffectType;
  intensity: number;
  speed: number;
  scattering?: number;
  threshold?: number;
  glowColor?: string;
  preserveAlpha?: boolean;
}

export interface ClipBorder {
  width: number;
  color: string;
}

export interface ClipShadow {
  opacity: number;
  blur: number;
  x: number;
  y: number;
  color: string;
}

export type VoiceEffect = 'none' | 'deep' | 'bright' | 'robot' | 'phone' | 'megaphone' | 'echo' | 'underwater';
export type SpeedRampPreset = 'none' | 'montage' | 'hero' | 'bullet' | 'jumpCut' | 'rampUp' | 'rampDown';

export type TransitionType =
  | 'crossfade'
  | 'shake'
  | 'shakeH'
  | 'shakeV'
  | 'camShake'
  | 'flashShake'
  | 'zoomShake'
  | 'rotateShake'
  | 'glitchShake'
  | 'pullIn'
  | 'pullOut'
  | 'whipLeft'
  | 'whipRight'
  | 'flash'
  | 'blur'
  | 'zoomIn'
  | 'zoomOut'
  | 'spin'
  | 'rotateIn'
  | 'dipBlack'
  | 'dipWhite'
  | 'slideLeft'
  | 'slideRight'
  | 'slideUp'
  | 'slideDown'
  | 'wipeLeft'
  | 'wipeRight'
  | 'wipeUp'
  | 'wipeDown';

export interface Transition {
  type: TransitionType;
  duration: number;
}

export type ClipAnim =
  | 'none'
  | 'fade'
  | 'pop'
  | 'bounce'
  | 'shakeIn'
  | 'swing'
  | 'flip'
  | 'slideUp'
  | 'slideDown'
  | 'slideLeft'
  | 'slideRight'
  | 'wipeRight'
  | 'zoom'
  | 'spin'
  | 'blur'
  | 'typewriter';
export type LoopAnim = 'none' | 'pulse' | 'float' | 'swing' | 'wobble' | 'spin' | 'shake' | 'shakeV' | 'shakeH' | 'glitch' | 'blink';
export type BlendMode = 'normal' | 'screen' | 'multiply' | 'add' | 'overlay' | 'darken' | 'lighten' | 'softLight' | 'difference' | 'exclusion';

export interface Word {
  text: string;
  start: number;
  end: number;
}

export interface TextStyle {
  fontFamily: string;
  fontSize: number;
  weight: number;
  italic: boolean;
  uppercase: boolean;
  color: string;
  gradientColor?: string;
  gradientAngle?: number;
  curve?: number;
  align: 'left' | 'center' | 'right';
  lineHeight: number;
  letterSpacing: number;
  strokeColor: string;
  strokeWidth: number;
  shadowColor: string;
  shadowBlur: number;
  shadowY: number;
  bgColor: string;
  bgOpacity: number;
  bgPadding: number;
  bgRadius: number;
  maxWidth: number;
  highlight: 'none' | 'color' | 'box';
  highlightColor: string;
}

export interface Clip {
  id: string;
  trackId: string;
  type: ClipType;
  assetId?: string;
  name: string;
  start: number;
  duration: number;
  inPoint: number;
  speed: number;
  speedRamp?: SpeedRampPreset;
  reversed?: boolean;
  // visual
  x: number;
  y: number;
  scale: number;
  rotation: number;
  perspX?: number;
  perspY?: number;
  opacity: number;
  fit: 'contain' | 'cover';
  flipH: boolean;
  flipV?: boolean;
  crop?: CropRect;
  radius: number;
  blend: BlendMode;
  filters: Filters;
  look: string;
  lookIntensity?: number;
  chroma: Chroma;
  shapeMask?: ShapeMask;
  effect?: VideoEffect;
  border?: ClipBorder;
  shadow?: ClipShadow;
  removeBg: boolean;
  transitionIn: Transition | null;
  keyframes: Partial<Record<AnimProp, Keyframe[]>>;
  animIn: ClipAnim;
  animOut: ClipAnim;
  animLoop?: LoopAnim;
  animDur: number;
  // audio
  volume: number;
  pan?: number;
  muted: boolean;
  fadeIn: number;
  fadeOut: number;
  denoise: boolean;
  enhance: boolean;
  normalize: boolean;
  voiceEffect?: VoiceEffect;
  // text
  text: string;
  style: TextStyle;
  words?: Word[];
  caption?: boolean;
  // motion tracking
  tracking?: ClipTracking;
  attach?: ClipAttach;
}

// ───────────────────────────── motion tracking ─────────────────────────────

/** Which engine follows the target. */
export type TrackerKind = 'object' | 'flow' | 'features' | 'frame' | 'dual' | 'face' | 'hands' | 'body';
export type TrackRegionShape = 'circle' | 'rectangle' | 'quad';
export type TrackMotionModel = 'translation' | 'similarity' | 'affine' | 'perspective';
/** How a semantic tracker (face / hands / body) picks its target. */
export type TrackSelectionMode = 'entity' | 'points' | 'area';
export type TrackMask = 'none' | 'subject' | 'background';
export type TrackFlowMode = 'fast' | 'advanced';
export type MotionComponent = 'horizontal' | 'vertical' | 'scale' | 'rotation' | 'affine' | 'perspective';
export type MotionFilter = 'off' | 'lock' | 'smooth' | 'follow' | 'stabilize';
export type TrackMoveMode = 'current' | 'forward' | 'both';

export interface TrackSettings {
  tracker: TrackerKind;
  shape: TrackRegionShape;
  model: TrackMotionModel;
  flowMode: TrackFlowMode;
  followSize: boolean;
  followRotation: boolean;
  cornerPin: boolean;
  mask: TrackMask;
  /** long side of the frames handed to the tracker, px */
  resolution: number;
  selection: TrackSelectionMode;
  /** landmark id used when `selection` is 'points' */
  landmark: string;
  /** Edge Track: detect edges inside the tracking circle and place tracking dots along them */
  edgeTrack?: boolean;
  /** Edge-detection filter sensitivity, 10–100 */
  edgeSensitivity?: number;
  /** Target number of tracking dots distributed along detected edges */
  edgeDots?: number;
  /** Show the live detected-edge contour overlay inside the tracking circle */
  edgePreview?: boolean;
  /**
   * Strong tracker (Edge Track only): fuses dot colour, a depth cue, the edge dots and the object tracker inside the
   * tracking circle, and re-detects a target that left the picture or went behind something when it comes back.
   * Colour and depth work runs only while this is on, and only inside the circle.
   */
  strongTracker?: boolean;
}

export interface MotionAdjust {
  components: Record<MotionComponent, boolean>;
  filter: MotionFilter;
  /** 0–100 */
  strength: number;
}

/**
 * One continuous run of tracked motion. Samples are keyed by *source* time, so trimming, moving, splitting or
 * re-timing the clip never desynchronises them. Geometry is normalised to the source frame (0–1 on both axes).
 */
export interface TrackSegment {
  id: string;
  settings: TrackSettings;
  /** source time of each sample, seconds, ascending */
  t: number[];
  /** tracked quad per sample: TL, TR, BR, BL → 8 numbers each */
  q: number[];
  /** confidence per sample, 0–1 */
  c: number[];
  /** continuity per sample: 0 tracked, 1 searching (held / bridged) */
  s: number[];
  /** optional 3D perspective tilt (deg) per sample: yawDeg, pitchDeg interleaved */
  p?: number[];
  /** optional all-landmark tracks for semantic trackers: landmarkId -> interleaved [x0, y0, ...] */
  lm?: Record<string, number[]>;
  /** optional whole-entity quad track when recorded alongside a single-dot track */
  eq?: number[];
  adjust: MotionAdjust;
}

/**
 * Point-lock stabilizer. `x` / `y` are the canvas position the tracker middle is held on,
 * in the same units as `clip.x` / `clip.y` (0 = frame centre).
 */
export interface TrackLock {
  enabled: boolean;
  x: number;
  y: number;
  /** the user placed this point; otherwise turning Lock on captures the tracker centre */
  placed: boolean;
  /** optional semantic landmark id (or '__default__' for whole entity) to lock using saved segment landmarks */
  landmark?: string;
}

export interface ClipTracking {
  id: string;
  segments: TrackSegment[];
  /** zoom in just enough that lock-on never reveals the edges of the frame */
  autoFit: boolean;
  /** hold the tracker middle on one canvas point so the picture stays stable */
  lock?: TrackLock;
}

/** Makes a layer ride on another clip's tracked motion. */
export interface ClipAttach {
  targetId: string;
  trackingId: string;
  /** where the target was on the canvas when the layer was attached (same units as clip.x / clip.y) */
  ax: number;
  ay: number;
  /** on-screen scale and rotation (deg) of the target at that moment */
  k0: number;
  r0: number;
  position: boolean;
  scale: boolean;
  rotation: boolean;
  /** map the layer's four corners onto the tracked quad */
  cornerPin: boolean;
  /** apply target's 3D perspective tilt (yaw / pitch) onto the attached layer */
  perspective?: boolean;
  /** target yaw / pitch (deg) when the layer was attached */
  y0?: number;
  p0?: number;
  /** optional landmark id ('nose', 'chin', etc.) or '__default__' (whole face/body) on a multi-landmark track */
  landmark?: string;
}

export interface Asset {
  id: string;
  name: string;
  kind: 'video' | 'image' | 'audio';
  size: number;
  mime: string;
  duration: number;
  width: number;
  height: number;
  hasAudio: boolean;
  thumb: string;
}

export interface Project {
  version: 1;
  id: string;
  name: string;
  width: number;
  height: number;
  fps: number;
  background: string;
  bgMode?: 'solid' | 'gradient' | 'blur';
  bgColor2?: string;
  bgAngle?: number;
  bgBlur?: number;
  markers?: number[];
  tracks: Track[];
  clips: Clip[];
  assets: Asset[];
}

export type PanelId = 'media' | 'overlay' | 'text' | 'captions' | 'voice' | 'beats' | 'looks' | 'effects' | 'stickers' | 'transitions' | 'script' | 'tracking' | 'inspector' | null;
