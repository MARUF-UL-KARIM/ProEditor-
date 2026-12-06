import type {
  Clip,
  ClipAnim,
  ClipBorder,
  ClipShadow,
  CropRect,
  Filters,
  LoopAnim,
  ShapeMask,
  SpeedRampPreset,
  TextStyle,
  TransitionType,
  VideoEffect,
  VideoEffectType,
  VoiceEffect,
} from '../types';

export const DEFAULT_FILTERS: Filters = {
  brightness: 0,
  contrast: 0,
  saturation: 0,
  temperature: 0,
  tint: 0,
  hue: 0,
  fade: 0,
  blur: 0,
  sharpen: 0,
  vignette: 0,
  grain: 0,
  rgbSplit: 0,
  exposure: 0,
  highlights: 0,
  shadows: 0,
  vibrance: 0,
  brilliance: 0,
  clarity: 0,
  blacks: 0,
  whites: 0,
  halation: 0,
};

export const DEFAULT_CROP: CropRect = { l: 0, r: 0, t: 0, b: 0 };

export const DEFAULT_SHAPE_MASK: ShapeMask = {
  shape: 'none',
  x: 0,
  y: 0,
  w: 0.65,
  h: 0.65,
  rotation: 0,
  feather: 0.08,
  radius: 0.12,
  invert: false,
};

export const DEFAULT_EFFECT: VideoEffect = {
  type: 'none',
  intensity: 60,
  speed: 50,
  scattering: 55,
  threshold: 45,
  glowColor: '#ffffff',
  preserveAlpha: true,
};
export const DEFAULT_BORDER: ClipBorder = { width: 0, color: '#ffffff' };
export const DEFAULT_SHADOW: ClipShadow = { opacity: 0, blur: 18, x: 0, y: 8, color: '#000000' };

export type EffectCategory = 'Shake' | 'Trending' | 'Retro' | 'Lens';
export const EFFECT_CATEGORIES: ('All' | EffectCategory)[] = ['All', 'Shake', 'Trending', 'Retro', 'Lens'];

export const VIDEO_EFFECTS: { id: VideoEffectType; name: string; glyph: string; category: EffectCategory; badge?: string }[] = [
  { id: 'none', name: 'Original', glyph: '○', category: 'Trending' },
  { id: 'glow', name: 'Node Glow', glyph: '✦', category: 'Trending', badge: 'Hot' },
  { id: 'shake', name: 'Cam Shake', glyph: '≋', category: 'Shake', badge: 'Hot' },
  { id: 'shakeH', name: 'Horiz Shake', glyph: '⇄', category: 'Shake' },
  { id: 'shakeV', name: 'Vert Shake', glyph: '⇅', category: 'Shake' },
  { id: 'shakeHard', name: 'Hard Shake', glyph: '⚡', category: 'Shake', badge: 'Hot' },
  { id: 'shakeSlow', name: 'Handheld Drift', glyph: '〰', category: 'Shake' },
  { id: 'flash', name: 'Beat Flash', glyph: '☀', category: 'Trending', badge: 'Hot' },
  { id: 'strobe', name: 'Strobe Flash', glyph: '✦', category: 'Trending' },
  { id: 'zoomPulse', name: 'Zoom Pulse', glyph: '◎', category: 'Trending', badge: 'Hot' },
  { id: 'glitch', name: 'Glitch', glyph: '⚡', category: 'Trending', badge: 'Hot' },
  { id: 'chromatic', name: 'Chromatic', glyph: '◈', category: 'Trending' },
  { id: 'blurPulse', name: 'Blur Pulse', glyph: '◉', category: 'Trending' },
  { id: 'vhs', name: 'VHS Tape', glyph: '▤', category: 'Retro', badge: 'Hot' },
  { id: 'retroCam', name: 'Retro DV', glyph: '▦', category: 'Retro' },
  { id: 'edgeGlow', name: 'Neon Edge', glyph: '◈', category: 'Retro' },
  { id: 'halftone', name: 'Halftone', glyph: '◌', category: 'Retro' },
  { id: 'pixelate', name: 'Mosaic', glyph: '▦', category: 'Lens' },
  { id: 'mirror2', name: 'Mirror 2×', glyph: '◫', category: 'Lens' },
  { id: 'mirror4', name: 'Mirror 4×', glyph: '⊞', category: 'Lens' },
  { id: 'kaleido', name: 'Kaleidoscope', glyph: '✦', category: 'Lens' },
  { id: 'fisheye', name: 'Fisheye', glyph: '◉', category: 'Lens' },
];

export const VOICE_EFFECTS: { id: VoiceEffect; name: string }[] = [
  { id: 'none', name: 'Normal' },
  { id: 'deep', name: 'Deep Bass' },
  { id: 'bright', name: 'Bright / High' },
  { id: 'robot', name: 'Robot' },
  { id: 'phone', name: 'Phone Call' },
  { id: 'megaphone', name: 'Megaphone' },
  { id: 'echo', name: 'Hall Echo' },
  { id: 'underwater', name: 'Underwater' },
];

export interface SpeedRampDef {
  id: SpeedRampPreset;
  name: string;
  pts: [number, number][];
}

function normalizeCurve(raw: [number, number][]): [number, number][] {
  let area = 0;
  for (let i = 0; i < raw.length - 1; i++) {
    area += ((raw[i][1] + raw[i + 1][1]) * 0.5) * (raw[i + 1][0] - raw[i][0]);
  }
  const k = area > 1e-6 ? 1 / area : 1;
  return raw.map(([t, v]) => [t, v * k]);
}

export const SPEED_RAMPS: SpeedRampDef[] = [
  { id: 'none', name: 'Uniform', pts: [[0, 1], [1, 1]] },
  { id: 'montage', name: 'Montage', pts: normalizeCurve([[0, 2.2], [0.22, 0.42], [0.78, 0.42], [1, 2.2]]) },
  { id: 'hero', name: 'Hero', pts: normalizeCurve([[0, 1.8], [0.3, 0.32], [0.65, 0.32], [1, 1.9]]) },
  { id: 'bullet', name: 'Bullet', pts: normalizeCurve([[0, 2.4], [0.18, 2.4], [0.35, 0.3], [0.72, 0.3], [1, 2.1]]) },
  { id: 'jumpCut', name: 'Jump Cut', pts: normalizeCurve([[0, 0.55], [0.2, 2.2], [0.4, 0.55], [0.6, 2.2], [0.8, 0.55], [1, 2.2]]) },
  { id: 'rampUp', name: 'Ramp Up', pts: normalizeCurve([[0, 0.4], [0.45, 0.75], [1, 2.1]]) },
  { id: 'rampDown', name: 'Ramp Down', pts: normalizeCurve([[0, 2.1], [0.55, 0.75], [1, 0.4]]) },
];

export function evalSpeedRamp(preset: SpeedRampPreset | undefined, u: number): number {
  if (!preset || preset === 'none') return 1;
  const def = SPEED_RAMPS.find((r) => r.id === preset);
  if (!def) return 1;
  const x = Math.max(0, Math.min(1, u));
  const pts = def.pts;
  for (let i = 0; i < pts.length - 1; i++) {
    const [t0, v0] = pts[i];
    const [t1, v1] = pts[i + 1];
    if (x <= t1 || i === pts.length - 2) {
      const f = t1 > t0 ? (x - t0) / (t1 - t0) : 0;
      return v0 + (v1 - v0) * Math.max(0, Math.min(1, f));
    }
  }
  return 1;
}

export function integrateSpeedRamp(preset: SpeedRampPreset | undefined, u: number): number {
  if (!preset || preset === 'none') return Math.max(0, Math.min(1, u));
  const def = SPEED_RAMPS.find((r) => r.id === preset);
  if (!def) return Math.max(0, Math.min(1, u));
  const x = Math.max(0, Math.min(1, u));
  const pts = def.pts;
  let acc = 0;
  for (let i = 0; i < pts.length - 1; i++) {
    const [t0, v0] = pts[i];
    const [t1, v1] = pts[i + 1];
    if (x >= t1) {
      acc += ((v0 + v1) * 0.5) * (t1 - t0);
    } else if (x > t0) {
      const f = (x - t0) / (t1 - t0);
      const vx = v0 + (v1 - v0) * f;
      acc += ((v0 + vx) * 0.5) * (x - t0);
      break;
    } else break;
  }
  return acc;
}

export const DEFAULT_STYLE: TextStyle = {
  fontFamily: 'Montserrat Variable',
  fontSize: 96,
  weight: 800,
  italic: false,
  uppercase: false,
  color: '#ffffff',
  gradientColor: '',
  gradientAngle: 90,
  curve: 0,
  align: 'center',
  lineHeight: 1.12,
  letterSpacing: 0,
  strokeColor: '#000000',
  strokeWidth: 0,
  shadowColor: '#000000',
  shadowBlur: 0,
  shadowY: 0,
  bgColor: '#000000',
  bgOpacity: 0,
  bgPadding: 22,
  bgRadius: 18,
  maxWidth: 0.86,
  highlight: 'none',
  highlightColor: '#ffe14a',
};

export interface FontEntry {
  family: string;
  label: string;
  weights: number[];
  group?: 'latin' | 'bangla' | 'custom';
}

export const FONTS: FontEntry[] = [
  { family: 'Montserrat Variable', label: 'Montserrat', weights: [400, 600, 800, 900], group: 'latin' },
  { family: 'Instrument Sans Variable', label: 'Instrument Sans', weights: [400, 500, 600, 700], group: 'latin' },
  { family: 'Anton', label: 'Anton', weights: [400], group: 'latin' },
  { family: 'Bebas Neue', label: 'Bebas Neue', weights: [400], group: 'latin' },
  { family: 'Archivo Black', label: 'Archivo Black', weights: [400], group: 'latin' },
  { family: 'Bangers', label: 'Bangers', weights: [400], group: 'latin' },
  { family: 'Permanent Marker', label: 'Permanent Marker', weights: [400], group: 'latin' },
  { family: 'Caveat Variable', label: 'Caveat', weights: [400, 600, 700], group: 'latin' },
  { family: 'Playfair Display Variable', label: 'Playfair Display', weights: [400, 600, 800], group: 'latin' },
  { family: 'JetBrains Mono Variable', label: 'JetBrains Mono', weights: [400, 600, 800], group: 'latin' },
  { family: 'Hind Siliguri', label: 'Hind Siliguri (হিন্দ শিলিগুড়ি)', weights: [400, 600, 700], group: 'bangla' },
  { family: 'Baloo Da 2 Variable', label: 'Baloo Da 2 (বালু দা ২)', weights: [400, 600, 700, 800], group: 'bangla' },
  { family: 'Anek Bangla Variable', label: 'Anek Bangla (অনেক বাংলা)', weights: [400, 600, 700, 800], group: 'bangla' },
  { family: 'Noto Sans Bengali Variable', label: 'Noto Sans Bengali (নোটো স্যান্স)', weights: [400, 600, 700, 800], group: 'bangla' },
  { family: 'Noto Serif Bengali Variable', label: 'Noto Serif Bengali (নোটো সেরিফ)', weights: [400, 600, 700, 800], group: 'bangla' },
  { family: 'Galada', label: 'Galada (গালাদা ক্যালিগ্রাফি)', weights: [400], group: 'bangla' },
  { family: 'Atma', label: 'Atma (আত্মা কমিক)', weights: [400, 600, 700], group: 'bangla' },
  { family: 'Mina', label: 'Mina (মীনা)', weights: [400, 700], group: 'bangla' },
  { family: 'Tiro Bangla', label: 'Tiro Bangla (তিরো বাংলা)', weights: [400], group: 'bangla' },
];

export interface TextPreset {
  id: string;
  name: string;
  sample: string;
  style: Partial<TextStyle>;
  clip?: Partial<Clip>;
}

export const TEXT_PRESETS: TextPreset[] = [
  { id: 'title', name: 'Big Title', sample: 'BIG TITLE', style: { fontFamily: 'Anton', weight: 400, fontSize: 170, uppercase: true, shadowBlur: 24, shadowY: 8 }, clip: { animIn: 'pop' } },
  { id: 'outline', name: 'Bold Outline', sample: 'Bold Outline', style: { fontFamily: 'Montserrat Variable', weight: 900, fontSize: 104, strokeWidth: 14, strokeColor: '#0b0b0b' }, clip: { animIn: 'pop' } },
  { id: 'sub', name: 'Subtitle', sample: 'Clean subtitle', style: { fontFamily: 'Instrument Sans Variable', weight: 600, fontSize: 58, bgOpacity: 0.72, bgPadding: 20, bgRadius: 14 }, clip: { y: 0.34, animIn: 'fade' } },
  { id: 'label', name: 'Label', sample: 'STEP 01', style: { fontFamily: 'JetBrains Mono Variable', weight: 700, fontSize: 48, color: '#16110d', bgColor: '#ff6a3d', bgOpacity: 1, bgPadding: 20, bgRadius: 10, letterSpacing: 3, uppercase: true }, clip: { y: -0.36, animIn: 'slideDown' } },
  { id: 'hand', name: 'Handwritten', sample: 'just a thought…', style: { fontFamily: 'Caveat Variable', weight: 700, fontSize: 132, color: '#fff7df', shadowBlur: 12, shadowY: 4 }, clip: { rotation: -4, animIn: 'typewriter' } },
  { id: 'comic', name: 'Comic', sample: 'WOW!', style: { fontFamily: 'Bangers', weight: 400, fontSize: 190, color: '#ffe14a', strokeWidth: 16, strokeColor: '#111111', letterSpacing: 4 }, clip: { rotation: -6, animIn: 'pop' } },
  { id: 'marker', name: 'Marker', sample: 'Note to self', style: { fontFamily: 'Permanent Marker', weight: 400, fontSize: 112, color: '#ffffff', shadowBlur: 0, shadowY: 6, shadowColor: '#ff6a3d' }, clip: { animIn: 'slideUp' } },
  { id: 'serif', name: 'Editorial', sample: 'An elegant line', style: { fontFamily: 'Playfair Display Variable', weight: 600, italic: true, fontSize: 104, shadowBlur: 18, shadowY: 4 }, clip: { animIn: 'fade', animOut: 'fade' } },
  { id: 'bebas', name: 'Poster', sample: 'COMING SOON', style: { fontFamily: 'Bebas Neue', weight: 400, fontSize: 180, letterSpacing: 8, uppercase: true, color: '#ffffff' }, clip: { animIn: 'zoom' } },
  { id: 'bn_head', name: 'বাংলা হেডলাইন', sample: 'নতুন গল্প', style: { fontFamily: 'Hind Siliguri', weight: 700, fontSize: 128, color: '#ffffff', strokeWidth: 12, strokeColor: '#0b0b0b', shadowBlur: 18, shadowY: 6 }, clip: { animIn: 'pop' } },
  { id: 'bn_pop', name: 'বাংলা পপ', sample: 'দারুণ মুহূর্ত!', style: { fontFamily: 'Baloo Da 2 Variable', weight: 800, fontSize: 124, color: '#ffe14a', strokeWidth: 14, strokeColor: '#111111' }, clip: { animIn: 'pop' } },
  { id: 'bn_brush', name: 'বাংলা ক্যালিগ্রাফি', sample: 'ভালোবাসা', style: { fontFamily: 'Galada', weight: 400, fontSize: 142, color: '#fff3d6', shadowBlur: 20, shadowY: 6, shadowColor: '#000000' }, clip: { animIn: 'fade' } },
  { id: 'bn_serif', name: 'বাংলা সাহিত্য', sample: 'শান্ত সকাল', style: { fontFamily: 'Noto Serif Bengali Variable', weight: 700, fontSize: 102, color: '#f5f2ea', bgColor: '#111311', bgOpacity: 0.72, bgPadding: 22, bgRadius: 14 }, clip: { animIn: 'fade' } },
];

export interface CaptionStyle {
  id: string;
  name: string;
  preview?: [string, string];
  style: Partial<TextStyle>;
  clip?: Partial<Clip>;
}

export const CAPTION_STYLES: CaptionStyle[] = [
  { id: 'pop', name: 'Bold Pop', style: { fontFamily: 'Montserrat Variable', weight: 900, fontSize: 86, uppercase: true, strokeWidth: 12, strokeColor: '#000000', highlight: 'color', highlightColor: '#ffe14a' }, clip: { animIn: 'pop', animDur: 0.14 } },
  { id: 'hormozi', name: 'Viral Box', style: { fontFamily: 'Archivo Black', weight: 400, fontSize: 84, uppercase: true, color: '#ffffff', strokeWidth: 12, strokeColor: '#080808', shadowBlur: 12, shadowY: 4, highlight: 'box', highlightColor: '#16a34a' }, clip: { animIn: 'pop', animDur: 0.12 } },
  { id: 'box', name: 'Karaoke Box', style: { fontFamily: 'Montserrat Variable', weight: 800, fontSize: 78, strokeWidth: 0, shadowBlur: 14, shadowY: 4, highlight: 'box', highlightColor: '#ff6a3d' }, clip: { animIn: 'pop', animDur: 0.14 } },
  { id: 'neonCyan', name: 'Neon Cyan', style: { fontFamily: 'Montserrat Variable', weight: 800, fontSize: 80, uppercase: true, color: '#e6ffff', strokeWidth: 6, strokeColor: '#05262b', shadowColor: '#00f0ff', shadowBlur: 26, shadowY: 0, highlight: 'color', highlightColor: '#00f5d4' }, clip: { animIn: 'fade', animDur: 0.14 } },
  { id: 'neonPink', name: 'Neon Pink', style: { fontFamily: 'Montserrat Variable', weight: 900, fontSize: 82, uppercase: true, color: '#ffffff', strokeWidth: 6, strokeColor: '#29061a', shadowColor: '#ff2a85', shadowBlur: 28, shadowY: 0, highlight: 'box', highlightColor: '#ff2a85' }, clip: { animIn: 'pop', animDur: 0.14 } },
  { id: 'goldGlow', name: 'Gold Glow', style: { fontFamily: 'Montserrat Variable', weight: 800, fontSize: 82, color: '#fff9e6', strokeWidth: 8, strokeColor: '#1a1204', shadowColor: '#f59e0b', shadowBlur: 22, shadowY: 2, highlight: 'color', highlightColor: '#ffd447' }, clip: { animIn: 'pop', animDur: 0.14 } },
  { id: 'limePunch', name: 'Lime Punch', style: { fontFamily: 'Montserrat Variable', weight: 900, fontSize: 84, uppercase: true, color: '#ffffff', strokeWidth: 12, strokeColor: '#090a09', highlight: 'color', highlightColor: '#b8ff3b' }, clip: { animIn: 'pop', animDur: 0.12 } },
  { id: 'redAlert', name: 'Breaking Red', style: { fontFamily: 'Archivo Black', weight: 400, fontSize: 80, uppercase: true, color: '#ffffff', strokeWidth: 8, strokeColor: '#000000', highlight: 'box', highlightColor: '#ef233c' }, clip: { animIn: 'slideUp', animDur: 0.14 } },
  { id: 'sunset3d', name: 'Sunset 3D', style: { fontFamily: 'Anton', weight: 400, fontSize: 96, uppercase: true, color: '#fff5d6', strokeWidth: 8, strokeColor: '#1b0d06', shadowColor: '#ff6a3d', shadowBlur: 0, shadowY: 9, highlight: 'color', highlightColor: '#ff9f1c' }, clip: { animIn: 'pop', animDur: 0.14 } },
  { id: 'pillWhite', name: 'Paper Pill', style: { fontFamily: 'Instrument Sans Variable', weight: 700, fontSize: 56, color: '#111210', bgColor: '#f7f5ef', bgOpacity: 0.96, bgPadding: 18, bgRadius: 24, highlight: 'color', highlightColor: '#ff5722' }, clip: { animIn: 'slideUp', animDur: 0.14 } },
  { id: 'clean', name: 'Clean Bar', style: { fontFamily: 'Instrument Sans Variable', weight: 600, fontSize: 56, bgOpacity: 0.76, bgPadding: 18, bgRadius: 12, highlight: 'none' } },
  { id: 'cinema', name: 'Cinema Sub', style: { fontFamily: 'Instrument Sans Variable', weight: 500, fontSize: 54, color: '#fff3c4', strokeWidth: 5, strokeColor: '#0a0a0a', shadowBlur: 12, shadowY: 3, highlight: 'none' }, clip: { animIn: 'fade', animDur: 0.18 } },
  { id: 'comic', name: 'Comic', style: { fontFamily: 'Bangers', weight: 400, fontSize: 104, color: '#ffffff', strokeWidth: 12, strokeColor: '#111111', letterSpacing: 2, highlight: 'color', highlightColor: '#5cf2c2' }, clip: { animIn: 'pop', animDur: 0.14 } },
  { id: 'mono', name: 'Tutorial Mono', style: { fontFamily: 'JetBrains Mono Variable', weight: 600, fontSize: 46, color: '#eaffea', bgColor: '#0c120c', bgOpacity: 0.88, bgPadding: 18, bgRadius: 8, highlight: 'color', highlightColor: '#8dff7a' } },
  { id: 'serif', name: 'Soft Serif', style: { fontFamily: 'Playfair Display Variable', weight: 600, italic: true, fontSize: 74, shadowBlur: 16, shadowY: 3, highlight: 'none' }, clip: { animIn: 'fade', animDur: 0.2 } },
  { id: 'bnBold', name: 'বাংলা বোল্ড', preview: ['সহজ', 'ক্যাপশন'], style: { fontFamily: 'Hind Siliguri', weight: 700, fontSize: 78, color: '#ffffff', strokeWidth: 11, strokeColor: '#0a0a0a', shadowBlur: 10, shadowY: 3, highlight: 'color', highlightColor: '#ffe14a' }, clip: { animIn: 'pop', animDur: 0.14 } },
  { id: 'bnPopBox', name: 'বাংলা পপ বক্স', preview: ['সুন্দর', 'ভিডিও'], style: { fontFamily: 'Baloo Da 2 Variable', weight: 800, fontSize: 78, color: '#ffffff', strokeWidth: 8, strokeColor: '#101010', highlight: 'box', highlightColor: '#ff6a3d' }, clip: { animIn: 'pop', animDur: 0.14 } },
  { id: 'bnNeon', name: 'বাংলা নিয়ন', preview: ['দারুণ', 'গল্প'], style: { fontFamily: 'Anek Bangla Variable', weight: 700, fontSize: 76, color: '#f0ffff', strokeWidth: 6, strokeColor: '#041f24', shadowColor: '#38e8d0', shadowBlur: 24, shadowY: 0, highlight: 'color', highlightColor: '#5cf2c2' }, clip: { animIn: 'fade', animDur: 0.15 } },
  { id: 'bnBrush', name: 'বাংলা তুলি', preview: ['মনের', 'কথা'], style: { fontFamily: 'Galada', weight: 400, fontSize: 90, color: '#fff7df', strokeWidth: 8, strokeColor: '#181006', shadowBlur: 16, shadowY: 4, highlight: 'color', highlightColor: '#ffb703' }, clip: { animIn: 'fade', animDur: 0.18 } },
  { id: 'bnCard', name: 'বাংলা কার্ড', preview: ['পরিষ্কার', 'লেখা'], style: { fontFamily: 'Noto Sans Bengali Variable', weight: 700, fontSize: 58, color: '#ffffff', bgColor: '#0e1110', bgOpacity: 0.84, bgPadding: 20, bgRadius: 16, highlight: 'color', highlightColor: '#7fd08a' }, clip: { animIn: 'slideUp', animDur: 0.15 } },
  { id: 'bnComic', name: 'বাংলা কমিক', preview: ['মজার', 'শর্টস'], style: { fontFamily: 'Atma', weight: 700, fontSize: 80, color: '#fff6cc', strokeWidth: 10, strokeColor: '#14110b', shadowColor: '#ff6a3d', shadowBlur: 0, shadowY: 6, highlight: 'color', highlightColor: '#4cc9f0' }, clip: { animIn: 'pop', animDur: 0.14 } },
  { id: 'bnEditorial', name: 'বাংলা সাহিত্য', preview: ['শান্ত', 'সকাল'], style: { fontFamily: 'Noto Serif Bengali Variable', weight: 700, fontSize: 66, color: '#f4efe6', bgColor: '#12110e', bgOpacity: 0.72, bgPadding: 18, bgRadius: 12, highlight: 'color', highlightColor: '#f2c14e' }, clip: { animIn: 'fade', animDur: 0.18 } },
];

export type FilterCategory =
  | 'Popular'
  | 'Portrait'
  | 'Life'
  | 'Movies'
  | 'Retro'
  | 'Food'
  | 'Nature'
  | 'Night'
  | 'B&W';

export const FILTER_CATEGORIES: ('All' | FilterCategory)[] = [
  'Popular',
  'All',
  'Portrait',
  'Life',
  'Movies',
  'Retro',
  'Food',
  'Nature',
  'Night',
  'B&W',
];

export interface LookPreset {
  id: string;
  name: string;
  category: FilterCategory;
  popular?: boolean;
  tags?: string[];
  f: Partial<Filters>;
  tone?: import('../types').LookTone;
}

export const ADJUST_FIELDS: { key: keyof Filters; label: string; min: number; max: number; group: 'light' | 'color' | 'detail' }[] = [
  { key: 'exposure', label: 'Exposure', min: -100, max: 100, group: 'light' },
  { key: 'brilliance', label: 'Brilliance', min: -100, max: 100, group: 'light' },
  { key: 'brightness', label: 'Brightness', min: -100, max: 100, group: 'light' },
  { key: 'contrast', label: 'Contrast', min: -100, max: 100, group: 'light' },
  { key: 'highlights', label: 'Highlights', min: -100, max: 100, group: 'light' },
  { key: 'shadows', label: 'Shadows', min: -100, max: 100, group: 'light' },
  { key: 'whites', label: 'Whites', min: -100, max: 100, group: 'light' },
  { key: 'blacks', label: 'Blacks', min: -100, max: 100, group: 'light' },
  { key: 'saturation', label: 'Saturation', min: -100, max: 100, group: 'color' },
  { key: 'vibrance', label: 'Vibrance', min: -100, max: 100, group: 'color' },
  { key: 'temperature', label: 'Temp (Warmth)', min: -100, max: 100, group: 'color' },
  { key: 'tint', label: 'Tint', min: -100, max: 100, group: 'color' },
  { key: 'hue', label: 'Hue shift', min: -180, max: 180, group: 'color' },
  { key: 'clarity', label: 'Clarity', min: -100, max: 100, group: 'detail' },
  { key: 'sharpen', label: 'Sharpen', min: 0, max: 100, group: 'detail' },
  { key: 'halation', label: 'Glow / Halation', min: 0, max: 100, group: 'detail' },
  { key: 'fade', label: 'Fade', min: 0, max: 100, group: 'detail' },
  { key: 'vignette', label: 'Vignette', min: 0, max: 100, group: 'detail' },
  { key: 'grain', label: 'Film grain', min: 0, max: 100, group: 'detail' },
  { key: 'rgbSplit', label: 'Chromatic / RGB', min: 0, max: 100, group: 'detail' },
  { key: 'blur', label: 'Blur', min: 0, max: 100, group: 'detail' },
];

export const LOOKS: LookPreset[] = [
  { id: 'none', name: 'Original', category: 'Popular', popular: true, f: {} },

  // ── Popular Trending CapCut Filters ──
  {
    id: 'clear',
    name: 'Clear',
    category: 'Popular',
    popular: true,
    tags: ['crisp', 'hd', 'clean', 'vlog'],
    f: { brilliance: 26, clarity: 30, sharpen: 26, contrast: 10, whites: 10, shadows: 14, vibrance: 16, temperature: -3 },
    tone: { sCurve: 0.18, highlightTint: [0.02, 0.03, 0.04], shadowTint: [-0.01, 0.01, 0.03] },
  },
  {
    id: 'clear2',
    name: 'Clear II',
    category: 'Popular',
    popular: true,
    tags: ['hd', 'uhd', '4k', 'sharp'],
    f: { brilliance: 36, clarity: 42, sharpen: 38, contrast: 16, whites: 14, blacks: -10, vibrance: 22, saturation: 8 },
    tone: { sCurve: 0.25, greenShift: 0.18, highlightTint: [0.02, 0.02, 0.04], shadowTint: [-0.02, 0.01, 0.04] },
  },
  {
    id: 'uhd_crisp',
    name: 'UHD Crisp',
    category: 'Popular',
    popular: true,
    tags: ['4k', 'quality', 'detail', 'sharp'],
    f: { brilliance: 28, clarity: 50, sharpen: 48, contrast: 18, blacks: -12, whites: 14, vibrance: 18 },
    tone: { sCurve: 0.28, coolTint: 0.18 },
  },
  {
    id: 'black_gold',
    name: 'Black Gold',
    category: 'Movies',
    popular: true,
    tags: ['dark', 'gold', 'luxury', 'trending', 'obsidian'],
    f: { contrast: 28, exposure: -8, blacks: -24, shadows: -10, clarity: 26, sharpen: 20, temperature: 14, vignette: 32 },
    tone: { sCurve: 0.36, goldPop: 0.92, shadowTint: [-0.03, -0.02, 0.01], highlightTint: [0.16, 0.10, -0.06], midTint: [0.03, 0.01, -0.04] },
  },
  {
    id: 'teal_orange',
    name: 'Teal & Orange',
    category: 'Movies',
    popular: true,
    tags: ['cinema', 'blockbuster', 'lut'],
    f: { contrast: 18, vibrance: 26, saturation: 10, clarity: 18, blacks: -12, highlights: -8, vignette: 18 },
    tone: { sCurve: 0.28, tealOrange: 0.9, greenShift: 0.35, shadowTint: [-0.14, 0.05, 0.13], highlightTint: [0.15, 0.05, -0.09] },
  },
  {
    id: 'oppenheimer',
    name: 'Oppenheimer',
    category: 'Movies',
    popular: true,
    tags: ['cinema', 'viral', 'dark', 'imax'],
    f: { contrast: 26, exposure: -8, blacks: -20, highlights: 8, saturation: -18, vibrance: 16, clarity: 24, grain: 22, vignette: 32 },
    tone: { sCurve: 0.38, tealOrange: 0.55, shadowTint: [-0.11, -0.01, 0.1], highlightTint: [0.16, 0.06, -0.07], midTint: [0.03, 0.0, -0.02] },
  },
  {
    id: 'creamy',
    name: 'Creamy',
    category: 'Portrait',
    popular: true,
    tags: ['soft', 'milky', 'skin', 'aesthetic'],
    f: { brightness: 12, exposure: 8, contrast: -12, shadows: 26, highlights: -12, fade: 22, saturation: -6, vibrance: 14, temperature: 10, tint: 6, halation: 24 },
    tone: { sCurve: -0.08, warmGlow: 0.45, fadeColor: [0.08, 0.06, 0.05], shadowTint: [0.04, 0.02, 0.01], highlightTint: [0.07, 0.05, 0.02] },
  },
  {
    id: 'koi',
    name: 'Koi',
    category: 'Portrait',
    popular: true,
    tags: ['rosy', 'glow', 'girl', 'beauty', 'soft'],
    f: { exposure: 8, brightness: 8, contrast: -6, shadows: 18, temperature: 12, tint: 16, vibrance: 22, halation: 26, fade: 10 },
    tone: { warmGlow: 0.72, sCurve: 0.08, shadowTint: [0.03, 0.01, 0.04], highlightTint: [0.12, 0.04, 0.04] },
  },
  {
    id: 'moody_fall',
    name: 'Moody Fall',
    category: 'Nature',
    popular: true,
    tags: ['autumn', 'brown', 'amber', 'aesthetic'],
    f: { contrast: 16, blacks: -12, shadows: -6, saturation: -18, vibrance: 16, temperature: 22, fade: 18, vignette: 26, clarity: 14 },
    tone: { sCurve: 0.24, greenShift: -0.65, tealOrange: 0.3, fadeColor: [0.06, 0.04, 0.03], shadowTint: [-0.04, -0.02, 0.02], highlightTint: [0.13, 0.06, -0.06], midTint: [0.05, 0.01, -0.04] },
  },
  {
    id: 'sunkissed',
    name: 'Sunkissed',
    category: 'Life',
    popular: true,
    tags: ['sun', 'summer', 'warm', 'beach', 'tan'],
    f: { exposure: 6, contrast: 12, temperature: 32, tint: 10, vibrance: 28, saturation: 12, shadows: 14, halation: 30, vignette: 14 },
    tone: { sCurve: 0.16, warmGlow: 0.65, shadowTint: [0.04, 0.01, -0.04], highlightTint: [0.16, 0.08, -0.05] },
  },
  {
    id: 'golden_hour',
    name: 'Golden Hour',
    category: 'Life',
    popular: true,
    tags: ['sunset', 'warm', 'glow'],
    f: { exposure: 8, temperature: 38, tint: 8, contrast: 10, saturation: 16, vibrance: 24, highlights: 12, shadows: 16, halation: 34, vignette: 18 },
    tone: { sCurve: 0.15, warmGlow: 0.5, shadowTint: [0.05, 0.01, -0.04], highlightTint: [0.18, 0.09, -0.06] },
  },
  {
    id: 'miami',
    name: 'Miami',
    category: 'Night',
    popular: true,
    tags: ['neon', 'summer', 'teal', 'pink'],
    f: { contrast: 20, saturation: 26, vibrance: 30, brilliance: 16, blacks: -10, clarity: 16 },
    tone: { sCurve: 0.24, tealOrange: 0.45, shadowTint: [-0.12, 0.1, 0.15], highlightTint: [0.16, -0.02, 0.09] },
  },
  {
    id: 'cyberpunk',
    name: 'Cyberpunk',
    category: 'Night',
    popular: true,
    tags: ['sci-fi', 'neon', 'violet', 'cyan'],
    f: { contrast: 30, saturation: 34, vibrance: 28, blacks: -20, clarity: 26, rgbSplit: 18, vignette: 28, halation: 20 },
    tone: { sCurve: 0.34, shadowTint: [-0.14, 0.09, 0.19], highlightTint: [0.19, -0.05, 0.17], midTint: [0.02, -0.04, 0.06] },
  },
  {
    id: 'kodak_portra',
    name: 'Portra 400',
    category: 'Retro',
    popular: true,
    tags: ['film', 'analog', 'kodak', 'skin'],
    f: { exposure: 4, contrast: 8, shadows: 18, highlights: -8, saturation: -4, vibrance: 18, temperature: 12, fade: 18, grain: 22, halation: 18 },
    tone: { sCurve: 0.14, warmGlow: 0.25, fadeColor: [0.04, 0.05, 0.04], shadowTint: [-0.03, 0.03, 0.02], highlightTint: [0.09, 0.05, -0.02] },
  },
  {
    id: 'vhs',
    name: 'VHS / DV',
    category: 'Retro',
    popular: true,
    tags: ['90s', 'tape', 'camcorder', 'retro'],
    f: { rgbSplit: 40, grain: 42, fade: 26, contrast: -6, saturation: 14, blur: 3, halation: 16 },
    tone: { sCurve: 0.05, fadeColor: [0.06, 0.05, 0.09], shadowTint: [-0.04, 0.02, 0.08], highlightTint: [0.06, 0.04, -0.03] },
  },
  {
    id: 'noir',
    name: 'Noir',
    category: 'B&W',
    popular: true,
    tags: ['bw', 'cinema', 'dark', 'monochrome'],
    f: { contrast: 40, blacks: -20, whites: 18, clarity: 26, vignette: 48, grain: 26 },
    tone: { sCurve: 0.42, monoStrength: 1, bwMix: [0.32, 0.56, 0.12] },
  },

  // ── Portrait ──
  {
    id: 'sakura',
    name: 'Sakura',
    category: 'Portrait',
    tags: ['pink', 'cherry', 'spring', 'aesthetic'],
    f: { exposure: 10, brightness: 8, contrast: -8, tint: 24, saturation: -4, vibrance: 18, fade: 16, halation: 28 },
    tone: { warmGlow: 0.55, fadeColor: [0.09, 0.05, 0.07], shadowTint: [0.02, 0.02, 0.06], highlightTint: [0.14, 0.05, 0.09] },
  },
  {
    id: 'peach',
    name: 'Peach',
    category: 'Portrait',
    f: { brightness: 8, contrast: -4, shadows: 16, temperature: 14, tint: 14, vibrance: 18, fade: 12, halation: 20 },
    tone: { warmGlow: 0.45, shadowTint: [0.05, 0.01, 0.02], highlightTint: [0.1, 0.04, 0.02], fadeColor: [0.07, 0.04, 0.04] },
  },
  {
    id: 'ivory',
    name: 'Ivory',
    category: 'Portrait',
    f: { exposure: 10, brightness: 6, contrast: -6, whites: 14, shadows: 18, saturation: -10, vibrance: 10, temperature: -4, clarity: 8 },
    tone: { coolTint: 0.15, shadowTint: [0.01, 0.02, 0.04], highlightTint: [0.05, 0.05, 0.06] },
  },
  {
    id: 'soda',
    name: 'Soda',
    category: 'Portrait',
    f: { exposure: 6, brilliance: 20, contrast: 4, vibrance: 22, temperature: -10, tint: 8, clarity: 16 },
    tone: { coolTint: 0.2, shadowTint: [-0.05, 0.04, 0.08], highlightTint: [0.08, 0.03, 0.06] },
  },
  {
    id: 'milk_tea',
    name: 'Milk Tea',
    category: 'Portrait',
    tags: ['soft', 'beige', 'cafe', 'korea'],
    f: { brightness: 6, contrast: -10, saturation: -20, temperature: 18, fade: 26, shadows: 16, halation: 14 },
    tone: { fadeColor: [0.09, 0.07, 0.05], shadowTint: [0.04, 0.02, 0.0], highlightTint: [0.09, 0.06, 0.03] },
  },
  {
    id: 'velvet',
    name: 'Velvet',
    category: 'Portrait',
    f: { contrast: 14, blacks: -12, shadows: 8, saturation: -8, vibrance: 16, tint: 10, vignette: 24, fade: 14 },
    tone: { sCurve: 0.2, fadeColor: [0.07, 0.03, 0.04], shadowTint: [0.04, -0.02, 0.03], highlightTint: [0.09, 0.04, 0.01] },
  },
  {
    id: 'bronze',
    name: 'Bronze',
    category: 'Portrait',
    f: { contrast: 12, temperature: 26, tint: 6, vibrance: 14, saturation: 6, shadows: 10, blacks: -8, vignette: 18 },
    tone: { sCurve: 0.16, warmGlow: 0.35, shadowTint: [0.04, 0.0, -0.05], highlightTint: [0.12, 0.07, -0.04] },
  },

  // ── Life ──
  {
    id: 'natural',
    name: 'Natural',
    category: 'Life',
    f: { brilliance: 16, contrast: 8, vibrance: 18, saturation: 6, temperature: 6, clarity: 12, shadows: 10 },
    tone: { sCurve: 0.12 },
  },
  {
    id: 'fresh',
    name: 'Fresh',
    category: 'Life',
    f: { exposure: 8, brilliance: 22, vibrance: 26, saturation: 12, temperature: -8, shadows: 14, clarity: 18 },
    tone: { greenShift: 0.25, shadowTint: [-0.04, 0.03, 0.05], highlightTint: [0.03, 0.05, 0.04] },
  },
  {
    id: 'paris',
    name: 'Paris',
    category: 'Life',
    tags: ['chic', 'editorial', 'soft', 'clean'],
    f: { contrast: -4, saturation: -14, vibrance: 12, temperature: 6, fade: 16, clarity: 12, shadows: 12 },
    tone: { fadeColor: [0.05, 0.05, 0.06], shadowTint: [-0.02, 0.01, 0.03], highlightTint: [0.06, 0.04, 0.02] },
  },
  {
    id: 'warm_cozy',
    name: 'Warm Cozy',
    category: 'Life',
    f: { exposure: 4, temperature: 24, contrast: 8, shadows: 14, fade: 14, halation: 24, vignette: 14 },
    tone: { sCurve: 0.1, warmGlow: 0.35, fadeColor: [0.06, 0.04, 0.02] },
  },
  {
    id: 'carmel',
    name: 'Carmel',
    category: 'Life',
    f: { contrast: 10, temperature: 24, saturation: -6, vibrance: 16, fade: 18, shadows: 10, vignette: 16 },
    tone: { sCurve: 0.15, fadeColor: [0.07, 0.04, 0.02], shadowTint: [0.03, 0.0, -0.03], highlightTint: [0.12, 0.06, -0.04] },
  },
  {
    id: 'latte',
    name: 'Latte',
    category: 'Life',
    f: { brightness: 4, contrast: -6, saturation: -18, vibrance: 10, temperature: 20, fade: 28, shadows: 14 },
    tone: { fadeColor: [0.08, 0.06, 0.04], shadowTint: [0.04, 0.02, -0.01], highlightTint: [0.09, 0.06, 0.01] },
  },
  {
    id: 'nordic',
    name: 'Nordic',
    category: 'Life',
    f: { contrast: 10, saturation: -24, vibrance: 8, temperature: -18, clarity: 20, fade: 14, blacks: -6 },
    tone: { sCurve: 0.14, coolTint: 0.35, fadeColor: [0.03, 0.04, 0.06], shadowTint: [-0.06, 0.0, 0.06], highlightTint: [0.02, 0.03, 0.05] },
  },
  {
    id: 'bloom',
    name: 'Bloom',
    category: 'Life',
    f: { brightness: 8, contrast: -8, saturation: 10, vibrance: 18, highlights: 14, fade: 16, halation: 50, vignette: 12 },
    tone: { warmGlow: 0.25, highlightTint: [0.1, 0.06, 0.05], shadowTint: [0.02, 0.01, 0.04] },
  },

  // ── Movies ──
  {
    id: 'dune',
    name: 'Dune',
    category: 'Movies',
    f: { contrast: 20, saturation: -24, vibrance: 14, temperature: 32, blacks: -14, clarity: 20, grain: 16, vignette: 24 },
    tone: { sCurve: 0.26, greenShift: -0.45, shadowTint: [0.03, -0.01, -0.05], highlightTint: [0.16, 0.09, -0.06] },
  },
  {
    id: 'neo_tokyo',
    name: 'Neo Tokyo',
    category: 'Movies',
    f: { contrast: 24, blacks: -16, saturation: 12, vibrance: 24, clarity: 20, halation: 28, vignette: 24 },
    tone: { sCurve: 0.3, tealOrange: 0.65, greenShift: 0.4, shadowTint: [-0.14, 0.07, 0.13], highlightTint: [0.15, 0.06, -0.05] },
  },
  {
    id: 'hk90',
    name: 'Hong Kong 90s',
    category: 'Movies',
    f: { contrast: 16, blacks: -10, saturation: 8, vibrance: 18, tint: -16, fade: 18, grain: 26, halation: 36, vignette: 28 },
    tone: { sCurve: 0.22, greenShift: 0.4, fadeColor: [0.02, 0.05, 0.04], shadowTint: [-0.1, 0.08, 0.05], highlightTint: [0.14, 0.08, -0.06] },
  },
  {
    id: 'gotham',
    name: 'Gotham',
    category: 'Movies',
    tags: ['dark', 'batman', 'gritty', 'thriller'],
    f: { exposure: -10, contrast: 32, blacks: -22, saturation: -30, temperature: -16, clarity: 28, grain: 22, vignette: 36 },
    tone: { sCurve: 0.38, coolTint: 0.4, shadowTint: [-0.08, -0.02, 0.08], highlightTint: [0.04, 0.05, 0.07] },
  },
  {
    id: 'blockbuster',
    name: 'Blockbuster',
    category: 'Movies',
    f: { contrast: 28, brilliance: 14, blacks: -16, whites: 10, clarity: 26, vibrance: 18, vignette: 24 },
    tone: { sCurve: 0.32, tealOrange: 0.6, shadowTint: [-0.1, 0.02, 0.09], highlightTint: [0.1, 0.05, -0.03] },
  },
  {
    id: 'dreamland',
    name: 'Dreamland',
    category: 'Movies',
    f: { contrast: 12, saturation: 24, vibrance: 24, halation: 40, shadows: 12, vignette: 20 },
    tone: { sCurve: 0.16, warmGlow: 0.35, shadowTint: [0.04, -0.03, 0.14], highlightTint: [0.13, 0.07, -0.04] },
  },

  // ── Retro ──
  {
    id: 'kodak_gold',
    name: 'Kodak Gold',
    category: 'Retro',
    f: { contrast: 12, temperature: 24, tint: -4, saturation: 10, vibrance: 18, fade: 18, grain: 24, halation: 22 },
    tone: { sCurve: 0.16, warmGlow: 0.35, fadeColor: [0.06, 0.05, 0.02], shadowTint: [-0.02, 0.02, -0.02], highlightTint: [0.14, 0.09, -0.05] },
  },
  {
    id: 'film_1998',
    name: 'Film 1998',
    category: 'Retro',
    tags: ['35mm', 'nostalgic', 'analog', '90s'],
    f: { contrast: 10, temperature: 16, saturation: -10, vibrance: 16, fade: 26, grain: 30, halation: 24, vignette: 24 },
    tone: { sCurve: 0.14, greenShift: 0.2, fadeColor: [0.05, 0.06, 0.04], shadowTint: [-0.04, 0.04, 0.02], highlightTint: [0.12, 0.07, -0.04] },
  },
  {
    id: 'fuji_velvia',
    name: 'Fuji Velvia',
    category: 'Retro',
    f: { contrast: 24, saturation: 28, vibrance: 24, blacks: -14, clarity: 18, grain: 14 },
    tone: { sCurve: 0.28, greenShift: 0.25, shadowTint: [-0.04, 0.03, 0.07], highlightTint: [0.09, 0.03, -0.02] },
  },
  {
    id: 'ccd_2000',
    name: '2000s CCD',
    category: 'Retro',
    f: { contrast: 18, saturation: -4, vibrance: 16, temperature: -10, tint: -8, highlights: 14, fade: 12, grain: 20, halation: 28 },
    tone: { sCurve: 0.18, coolTint: 0.2, fadeColor: [0.03, 0.06, 0.06], shadowTint: [-0.07, 0.04, 0.07], highlightTint: [0.06, 0.07, 0.03] },
  },
  {
    id: 'sepia_90s',
    name: '90s Sepia',
    category: 'Retro',
    f: { contrast: 8, saturation: -52, temperature: 38, tint: 6, fade: 28, grain: 28, vignette: 32 },
    tone: { sCurve: 0.12, fadeColor: [0.09, 0.06, 0.03], shadowTint: [0.06, 0.02, -0.04], highlightTint: [0.12, 0.08, 0.01] },
  },
  {
    id: 'polaroid',
    name: 'Instant',
    category: 'Retro',
    f: { contrast: 4, saturation: -14, vibrance: 12, fade: 34, shadows: 14, grain: 22, vignette: 22 },
    tone: { fadeColor: [0.07, 0.07, 0.05], shadowTint: [-0.05, 0.04, 0.05], highlightTint: [0.1, 0.07, -0.02] },
  },

  // ── Food ──
  {
    id: 'delicious',
    name: 'Delicious',
    category: 'Food',
    f: { brilliance: 20, contrast: 12, saturation: 24, vibrance: 24, temperature: 16, clarity: 24, sharpen: 26, shadows: 12 },
    tone: { sCurve: 0.16, warmGlow: 0.3, highlightTint: [0.09, 0.05, -0.03] },
  },
  {
    id: 'warm_table',
    name: 'Warm Table',
    category: 'Food',
    f: { exposure: 6, temperature: 28, tint: 4, contrast: 8, saturation: 14, shadows: 14, halation: 20, vignette: 14 },
    tone: { sCurve: 0.12, warmGlow: 0.3, shadowTint: [0.04, 0.01, -0.03], highlightTint: [0.12, 0.07, -0.04] },
  },
  {
    id: 'crisp_bites',
    name: 'Crisp Bites',
    category: 'Food',
    f: { brilliance: 28, clarity: 34, sharpen: 32, contrast: 14, vibrance: 26, whites: 10 },
    tone: { sCurve: 0.2 },
  },
  {
    id: 'matcha',
    name: 'Matcha',
    category: 'Food',
    f: { brightness: 6, contrast: 4, saturation: -4, vibrance: 22, tint: -16, fade: 14, shadows: 16 },
    tone: { greenShift: 0.3, fadeColor: [0.04, 0.06, 0.04], shadowTint: [-0.04, 0.05, 0.0], highlightTint: [0.05, 0.07, 0.02] },
  },

  // ── Nature ──
  {
    id: 'autumn_maple',
    name: 'Autumn Maple',
    category: 'Nature',
    tags: ['fall', 'orange', 'foliage', 'forest'],
    f: { contrast: 18, temperature: 28, saturation: 12, vibrance: 22, clarity: 16, blacks: -10, vignette: 20 },
    tone: { sCurve: 0.2, greenShift: -0.95, warmGlow: 0.35, highlightTint: [0.15, 0.06, -0.05] },
  },
  {
    id: 'tuscany',
    name: 'Tuscany',
    category: 'Nature',
    tags: ['italy', 'travel', 'sun', 'blue sky'],
    f: { exposure: 4, contrast: 14, brilliance: 16, temperature: 16, vibrance: 26, clarity: 18, shadows: 12 },
    tone: { sCurve: 0.18, greenShift: -0.35, tealOrange: 0.35, highlightTint: [0.12, 0.07, -0.04] },
  },
  {
    id: 'emerald',
    name: 'Emerald',
    category: 'Nature',
    f: { contrast: 16, vibrance: 24, saturation: 10, tint: -12, clarity: 22, blacks: -10, vignette: 18 },
    tone: { sCurve: 0.22, greenShift: 0.75, shadowTint: [-0.08, 0.04, 0.04], highlightTint: [0.06, 0.07, -0.02] },
  },
  {
    id: 'alpine',
    name: 'Alpine',
    category: 'Nature',
    f: { brilliance: 20, clarity: 30, sharpen: 24, contrast: 14, temperature: -18, whites: 12, vibrance: 18 },
    tone: { sCurve: 0.18, coolTint: 0.35, shadowTint: [-0.07, 0.01, 0.09], highlightTint: [0.03, 0.05, 0.07] },
  },
  {
    id: 'sunset',
    name: 'Sunset',
    category: 'Nature',
    f: { contrast: 14, temperature: 32, tint: 16, saturation: 22, vibrance: 24, halation: 30, vignette: 20 },
    tone: { sCurve: 0.2, warmGlow: 0.45, shadowTint: [0.06, -0.03, 0.08], highlightTint: [0.18, 0.06, -0.04] },
  },
  {
    id: 'mist',
    name: 'Mist',
    category: 'Nature',
    f: { contrast: -10, saturation: -22, temperature: -12, fade: 30, shadows: 18, highlights: -10, halation: 24 },
    tone: { coolTint: 0.2, fadeColor: [0.06, 0.07, 0.09], shadowTint: [-0.05, 0.01, 0.07], highlightTint: [0.04, 0.05, 0.07] },
  },

  // ── Night ──
  {
    id: 'neon_night',
    name: 'Neon Night',
    category: 'Night',
    f: { hue: -14, contrast: 22, saturation: 36, vibrance: 28, blacks: -14, rgbSplit: 14, halation: 26 },
    tone: { sCurve: 0.26, shadowTint: [-0.08, 0.02, 0.15], highlightTint: [0.16, -0.02, 0.12] },
  },
  {
    id: 'midnight',
    name: 'Midnight',
    category: 'Night',
    f: { exposure: -8, contrast: 22, blacks: -16, saturation: -14, temperature: -24, clarity: 20, vignette: 34 },
    tone: { sCurve: 0.3, coolTint: 0.45, shadowTint: [-0.1, -0.02, 0.14], highlightTint: [0.02, 0.04, 0.09] },
  },
  {
    id: 'vapor',
    name: 'Vaporwave',
    category: 'Night',
    f: { contrast: 14, saturation: 28, tint: 24, fade: 18, rgbSplit: 14, halation: 24 },
    tone: { fadeColor: [0.06, 0.02, 0.1], shadowTint: [-0.1, 0.08, 0.16], highlightTint: [0.18, 0.02, 0.14] },
  },
  {
    id: 'cyber_matrix',
    name: 'Cyber Matrix',
    category: 'Night',
    tags: ['green', 'dark', 'scifi', 'hacker'],
    f: { contrast: 26, blacks: -18, saturation: -12, tint: -28, clarity: 24, grain: 16, vignette: 30 },
    tone: { sCurve: 0.32, greenShift: 0.85, shadowTint: [-0.08, 0.12, 0.02], highlightTint: [0.02, 0.14, 0.03] },
  },

  // ── B&W ──
  {
    id: 'mono',
    name: 'Classic B&W',
    category: 'B&W',
    f: { contrast: 18, clarity: 16 },
    tone: { sCurve: 0.18, monoStrength: 1, bwMix: [0.299, 0.587, 0.114] },
  },
  {
    id: 'leica_bw',
    name: 'Leica Mono',
    category: 'B&W',
    f: { contrast: 32, blacks: -16, whites: 16, clarity: 32, sharpen: 22, grain: 14 },
    tone: { sCurve: 0.36, monoStrength: 1, bwMix: [0.36, 0.52, 0.12] },
  },
  {
    id: 'faded_bw',
    name: 'Faded Ink',
    category: 'B&W',
    f: { contrast: 10, fade: 34, shadows: 12, grain: 30, vignette: 24 },
    tone: { sCurve: 0.12, monoStrength: 1, bwMix: [0.28, 0.58, 0.14], fadeColor: [0.08, 0.08, 0.08] },
  },
];

// Legacy aliases so projects saved before CapCut filter expansion still render identically
const LEGACY_LOOK_MAP: Record<string, Partial<LookPreset>> = {
  vivid: { f: { contrast: 14, saturation: 30, sharpen: 20, vibrance: 25 } },
  film: { f: { temperature: 24, contrast: 8, fade: 30, grain: 24, saturation: -8, shadows: 10 } },
  golden: { f: { temperature: 38, tint: 6, saturation: 14, brightness: 4, vignette: 22, highlights: 12 } },
  cool: { f: { temperature: -30, contrast: 10, saturation: -6 } },
  matte: { f: { fade: 48, contrast: -8, saturation: -16, shadows: 14 } },
  punch: { f: { contrast: 30, saturation: 12, vignette: 32, sharpen: 30, exposure: 8 } },
  neon: { f: { hue: -18, saturation: 42, contrast: 16, temperature: -12, rgbSplit: 12 } },
  dream: { f: { blur: 5, brightness: 8, saturation: 14, fade: 24, vignette: 18, highlights: 18, halation: 30 } },
};

const CUSTOM_LOOKS_KEY = 'offcut.customLooks.v1';
let customLooksCache: LookPreset[] | null = null;

export function getCustomLooks(): LookPreset[] {
  if (customLooksCache) return customLooksCache;
  try {
    const raw = localStorage.getItem(CUSTOM_LOOKS_KEY);
    const parsed = raw ? (JSON.parse(raw) as LookPreset[]) : [];
    customLooksCache = Array.isArray(parsed) ? parsed : [];
  } catch {
    customLooksCache = [];
  }
  return customLooksCache;
}

export function saveCustomLook(name: string, f: Partial<Filters>, baseLookId?: string): LookPreset {
  const base = findLookPreset(baseLookId);
  const preset: LookPreset = {
    id: `cust_${Date.now().toString(36)}`,
    name: name.trim() || 'Custom Look',
    category: 'Popular',
    f: { ...f },
    tone: base?.tone ? { ...base.tone } : undefined,
  };
  const next = [preset, ...getCustomLooks()].slice(0, 32);
  customLooksCache = next;
  try {
    localStorage.setItem(CUSTOM_LOOKS_KEY, JSON.stringify(next));
  } catch {
    /* ignore */
  }
  return preset;
}

export function deleteCustomLook(id: string): LookPreset[] {
  const next = getCustomLooks().filter((l) => l.id !== id);
  customLooksCache = next;
  try {
    localStorage.setItem(CUSTOM_LOOKS_KEY, JSON.stringify(next));
  } catch {
    /* ignore */
  }
  return next;
}

export function findLookPreset(lookId: string | undefined): LookPreset | undefined {
  if (!lookId || lookId === 'none' || lookId === 'custom') return undefined;
  const hit = LOOKS.find((l) => l.id === lookId);
  if (hit) return hit;
  const custom = getCustomLooks().find((l) => l.id === lookId);
  if (custom) return custom;
  const leg = LEGACY_LOOK_MAP[lookId];
  if (leg) return { id: lookId, name: lookId, category: 'Popular', f: leg.f ?? {}, tone: leg.tone };
  return undefined;
}

export interface ResolvedGrade {
  filters: Filters;
  shadowTint: [number, number, number];
  highlightTint: [number, number, number];
  midTint: [number, number, number];
  fadeColor: [number, number, number];
  sCurve: number;
  tealOrange: number;
  monoStrength: number;
  bwMix: [number, number, number];
  goldPop: number;
  greenShift: number;
  warmGlow: number;
  coolTint: number;
}

/** Combine CapCut Filter preset (scaled by lookIntensity 0..100) + manual Adjust sliders cleanly. */
export function resolveClipGrade(lookId: string | undefined, lookIntensity: number | undefined, manual: Filters): ResolvedGrade {
  const preset = findLookPreset(lookId);
  const k = preset ? Math.max(0, Math.min(1, (lookIntensity ?? 100) / 100)) : 0;
  const pf = preset?.f ?? {};
  const tone = preset?.tone ?? {};
  const add = (key: keyof Filters) => (manual[key] ?? 0) + (pf[key] ?? 0) * k;
  const filters: Filters = {
    brightness: add('brightness'),
    contrast: add('contrast'),
    saturation: add('saturation'),
    temperature: add('temperature'),
    tint: add('tint'),
    hue: add('hue'),
    fade: add('fade'),
    blur: add('blur'),
    sharpen: add('sharpen'),
    vignette: add('vignette'),
    grain: add('grain'),
    rgbSplit: add('rgbSplit'),
    exposure: add('exposure'),
    highlights: add('highlights'),
    shadows: add('shadows'),
    vibrance: add('vibrance'),
    brilliance: add('brilliance'),
    clarity: add('clarity'),
    blacks: add('blacks'),
    whites: add('whites'),
    halation: add('halation'),
  };
  const scale3 = (v?: [number, number, number]): [number, number, number] => (v ? [v[0] * k, v[1] * k, v[2] * k] : [0, 0, 0]);
  const fc = tone.fadeColor ?? [0.13, 0.13, 0.13];
  const baseFade = [0.13, 0.13, 0.13] as const;
  return {
    filters,
    shadowTint: scale3(tone.shadowTint),
    highlightTint: scale3(tone.highlightTint),
    midTint: scale3(tone.midTint),
    fadeColor: [baseFade[0] + (fc[0] - baseFade[0]) * k, baseFade[1] + (fc[1] - baseFade[1]) * k, baseFade[2] + (fc[2] - baseFade[2]) * k],
    sCurve: (tone.sCurve ?? 0) * k,
    tealOrange: (tone.tealOrange ?? 0) * k,
    monoStrength: (tone.monoStrength ?? 0) * k,
    bwMix: tone.bwMix ?? [0.299, 0.587, 0.114],
    goldPop: (tone.goldPop ?? 0) * k,
    greenShift: (tone.greenShift ?? 0) * k,
    warmGlow: (tone.warmGlow ?? 0) * k,
    coolTint: (tone.coolTint ?? 0) * k,
  };
}

export type TransitionCategory = 'Popular' | 'Shake' | 'Camera' | 'Wipe' | 'Basic';
export const TRANSITION_CATEGORIES: ('All' | TransitionCategory)[] = ['All', 'Popular', 'Shake', 'Camera', 'Wipe', 'Basic'];

export const TRANSITIONS: { id: TransitionType; name: string; glyph: string; category: TransitionCategory; popular?: boolean }[] = [
  { id: 'pullIn', name: 'Pull In', glyph: '⊕', category: 'Camera', popular: true },
  { id: 'pullOut', name: 'Pull Out', glyph: '⊖', category: 'Camera', popular: true },
  { id: 'shake', name: 'Shake', glyph: '≋', category: 'Shake', popular: true },
  { id: 'flashShake', name: 'Flash Shake', glyph: '⚡', category: 'Shake', popular: true },
  { id: 'zoomShake', name: 'Zoom Shake', glyph: '◎', category: 'Shake', popular: true },
  { id: 'glitchShake', name: 'Glitch Shake', glyph: '❖', category: 'Shake', popular: true },
  { id: 'camShake', name: 'Cam Shake', glyph: '〰', category: 'Shake' },
  { id: 'shakeH', name: 'Horiz Shake', glyph: '⇄', category: 'Shake' },
  { id: 'shakeV', name: 'Vert Shake', glyph: '⇅', category: 'Shake' },
  { id: 'rotateShake', name: 'Rotate Shake', glyph: '↻', category: 'Shake' },
  { id: 'whipLeft', name: 'Whip Left', glyph: '⇠', category: 'Camera', popular: true },
  { id: 'whipRight', name: 'Whip Right', glyph: '⇢', category: 'Camera', popular: true },
  { id: 'flash', name: 'Camera Flash', glyph: '☀', category: 'Camera', popular: true },
  { id: 'zoomIn', name: 'Zoom In', glyph: '⊕', category: 'Camera' },
  { id: 'zoomOut', name: 'Zoom Out', glyph: '⊖', category: 'Camera' },
  { id: 'blur', name: 'Blur Mix', glyph: '≋', category: 'Camera', popular: true },
  { id: 'spin', name: 'Spin', glyph: '↻', category: 'Camera' },
  { id: 'rotateIn', name: 'Rotate In', glyph: '⟲', category: 'Camera' },
  { id: 'crossfade', name: 'Cross Dissolve', glyph: '◐', category: 'Basic', popular: true },
  { id: 'dipBlack', name: 'Mix Black', glyph: '●', category: 'Basic' },
  { id: 'dipWhite', name: 'Mix White', glyph: '○', category: 'Basic' },
  { id: 'slideLeft', name: 'Push Left', glyph: '⇠', category: 'Wipe' },
  { id: 'slideRight', name: 'Push Right', glyph: '⇢', category: 'Wipe' },
  { id: 'slideUp', name: 'Push Up', glyph: '⇡', category: 'Wipe' },
  { id: 'slideDown', name: 'Push Down', glyph: '⇣', category: 'Wipe' },
  { id: 'wipeRight', name: 'Wipe Right', glyph: '▶', category: 'Wipe' },
  { id: 'wipeLeft', name: 'Wipe Left', glyph: '◀', category: 'Wipe' },
  { id: 'wipeUp', name: 'Wipe Up', glyph: '▲', category: 'Wipe' },
  { id: 'wipeDown', name: 'Wipe Down', glyph: '▼', category: 'Wipe' },
];

export const CLIP_ANIMS: { id: ClipAnim; name: string }[] = [
  { id: 'none', name: 'None' },
  { id: 'fade', name: 'Fade' },
  { id: 'pop', name: 'Pop Up' },
  { id: 'bounce', name: 'Bounce' },
  { id: 'shakeIn', name: 'Shake' },
  { id: 'swing', name: 'Swing' },
  { id: 'flip', name: '3D Flip' },
  { id: 'zoom', name: 'Zoom In' },
  { id: 'spin', name: 'Spin' },
  { id: 'blur', name: 'Focus Blur' },
  { id: 'slideUp', name: 'Slide Up' },
  { id: 'slideDown', name: 'Slide Down' },
  { id: 'slideLeft', name: 'Slide Left' },
  { id: 'slideRight', name: 'Slide Right' },
  { id: 'wipeRight', name: 'Wipe Right' },
  { id: 'typewriter', name: 'Typewriter' },
];

export const LOOP_ANIMS: { id: LoopAnim; name: string }[] = [
  { id: 'none', name: 'None' },
  { id: 'shake', name: 'Cam Shake' },
  { id: 'shakeH', name: 'Horiz Shake' },
  { id: 'shakeV', name: 'Vert Shake' },
  { id: 'wobble', name: 'Wobble' },
  { id: 'glitch', name: 'Glitch Jitter' },
  { id: 'pulse', name: 'Beat Pulse' },
  { id: 'swing', name: 'Pendulum' },
  { id: 'float', name: 'Float' },
  { id: 'spin', name: 'Spin 360°' },
  { id: 'blink', name: 'Flash Blink' },
];

export const CANVAS_PRESETS: { id: string; label: string; hint: string; w: number; h: number }[] = [
  { id: '9:16', label: '9:16', hint: 'Reels · Shorts · TikTok', w: 1080, h: 1920 },
  { id: '16:9', label: '16:9', hint: 'YouTube · tutorials', w: 1920, h: 1080 },
  { id: '1:1', label: '1:1', hint: 'Square feed', w: 1080, h: 1080 },
  { id: '4:5', label: '4:5', hint: 'Portrait feed', w: 1080, h: 1350 },
  { id: '4:3', label: '4:3', hint: 'Classic', w: 1440, h: 1080 },
  { id: '21:9', label: '21:9', hint: 'Cinematic', w: 2520, h: 1080 },
];

export const KOKORO_VOICES: { id: string; name: string; group: string }[] = [
  { id: 'af_heart', name: 'Heart', group: 'American · female' },
  { id: 'af_bella', name: 'Bella', group: 'American · female' },
  { id: 'af_nicole', name: 'Nicole', group: 'American · female' },
  { id: 'af_sarah', name: 'Sarah', group: 'American · female' },
  { id: 'af_nova', name: 'Nova', group: 'American · female' },
  { id: 'af_sky', name: 'Sky', group: 'American · female' },
  { id: 'am_michael', name: 'Michael', group: 'American · male' },
  { id: 'am_adam', name: 'Adam', group: 'American · male' },
  { id: 'am_eric', name: 'Eric', group: 'American · male' },
  { id: 'am_liam', name: 'Liam', group: 'American · male' },
  { id: 'am_fenrir', name: 'Fenrir', group: 'American · male' },
  { id: 'am_puck', name: 'Puck', group: 'American · male' },
  { id: 'bf_emma', name: 'Emma', group: 'British · female' },
  { id: 'bf_isabella', name: 'Isabella', group: 'British · female' },
  { id: 'bf_alice', name: 'Alice', group: 'British · female' },
  { id: 'bf_lily', name: 'Lily', group: 'British · female' },
  { id: 'bm_george', name: 'George', group: 'British · male' },
  { id: 'bm_lewis', name: 'Lewis', group: 'British · male' },
  { id: 'bm_daniel', name: 'Daniel', group: 'British · male' },
  { id: 'bm_fable', name: 'Fable', group: 'British · male' },
];

export const WHISPER_MODELS = [
  { id: 'tiny', repo: 'onnx-community/whisper-tiny_timestamped', name: 'Fast', size: '≈ 41 MB' },
  { id: 'base', repo: 'onnx-community/whisper-base_timestamped', name: 'Balanced', size: '≈ 77 MB' },
  { id: 'small', repo: 'onnx-community/whisper-small_timestamped', name: 'Accurate', size: '≈ 249 MB' },
] as const;

export const BANGLA_WHISPER_REPO = 'shamim1122/whisper-small-bangla-onnx';

export function whisperRepoFor(modelId: (typeof WHISPER_MODELS)[number]['id'], language: string): string {
  if (modelId === 'small' && language === 'bengali') return BANGLA_WHISPER_REPO;
  return (WHISPER_MODELS.find((m) => m.id === modelId) ?? WHISPER_MODELS[1]).repo;
}

export const LANGUAGES: [string, string][] = [
  ['auto', 'Auto (English default)'],
  ['bengali', 'Bangla (বাংলা)'],
  ['english', 'English'],
  ['spanish', 'Spanish'],
  ['french', 'French'],
  ['german', 'German'],
  ['portuguese', 'Portuguese'],
  ['italian', 'Italian'],
  ['dutch', 'Dutch'],
  ['polish', 'Polish'],
  ['turkish', 'Turkish'],
  ['russian', 'Russian'],
  ['ukrainian', 'Ukrainian'],
  ['hindi', 'Hindi'],
  ['indonesian', 'Indonesian'],
  ['vietnamese', 'Vietnamese'],
  ['arabic', 'Arabic'],
  ['japanese', 'Japanese'],
  ['korean', 'Korean'],
  ['chinese', 'Chinese'],
];
