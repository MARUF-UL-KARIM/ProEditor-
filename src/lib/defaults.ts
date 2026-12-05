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

export const DEFAULT_EFFECT: VideoEffect = { type: 'none', intensity: 60, speed: 50 };
export const DEFAULT_BORDER: ClipBorder = { width: 0, color: '#ffffff' };
export const DEFAULT_SHADOW: ClipShadow = { opacity: 0, blur: 18, x: 0, y: 8, color: '#000000' };

export const VIDEO_EFFECTS: { id: VideoEffectType; name: string; glyph: string }[] = [
  { id: 'none', name: 'Original', glyph: '○' },
  { id: 'glitch', name: 'Glitch', glyph: '⚡' },
  { id: 'vhs', name: 'VHS Tape', glyph: '▤' },
  { id: 'pixelate', name: 'Mosaic', glyph: '▦' },
  { id: 'mirror2', name: 'Mirror 2×', glyph: '◫' },
  { id: 'mirror4', name: 'Mirror 4×', glyph: '⊞' },
  { id: 'kaleido', name: 'Kaleidoscope', glyph: '✦' },
  { id: 'edgeGlow', name: 'Neon Edge', glyph: '◈' },
  { id: 'shake', name: 'Cam Shake', glyph: '≋' },
  { id: 'flash', name: 'Beat Flash', glyph: '☀' },
  { id: 'zoomPulse', name: 'Zoom Pulse', glyph: '◎' },
  { id: 'halftone', name: 'Halftone', glyph: '◌' },
  { id: 'fisheye', name: 'Fisheye', glyph: '◉' },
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

export const LOOKS: { id: string; name: string; f: Partial<Filters> }[] = [
  { id: 'none', name: 'Original', f: {} },
  { id: 'vivid', name: 'Vivid', f: { contrast: 14, saturation: 30, sharpen: 20, vibrance: 25 } },
  { id: 'film', name: 'Warm Film', f: { temperature: 24, contrast: 8, fade: 30, grain: 24, saturation: -8, shadows: 10 } },
  { id: 'golden', name: 'Golden Hour', f: { temperature: 38, tint: 6, saturation: 14, brightness: 4, vignette: 22, highlights: 12 } },
  { id: 'cool', name: 'Arctic', f: { temperature: -30, contrast: 10, saturation: -6 } },
  { id: 'matte', name: 'Matte', f: { fade: 48, contrast: -8, saturation: -16, shadows: 14 } },
  { id: 'punch', name: 'Punch', f: { contrast: 30, saturation: 12, vignette: 32, sharpen: 30, exposure: 8 } },
  { id: 'mono', name: 'Mono', f: { saturation: -100, contrast: 18 } },
  { id: 'noir', name: 'Noir', f: { saturation: -100, contrast: 44, vignette: 58, grain: 20, brightness: -6 } },
  { id: 'vhs', name: 'VHS', f: { rgbSplit: 38, grain: 42, saturation: 18, fade: 22, contrast: -6 } },
  { id: 'neon', name: 'Neon Night', f: { hue: -18, saturation: 42, contrast: 16, temperature: -12, rgbSplit: 12 } },
  { id: 'dream', name: 'Dream', f: { blur: 5, brightness: 8, saturation: 14, fade: 24, vignette: 18, highlights: 18 } },
];

export const TRANSITIONS: { id: TransitionType; name: string; glyph: string }[] = [
  { id: 'crossfade', name: 'Cross dissolve', glyph: '◐' },
  { id: 'dipBlack', name: 'Dip to black', glyph: '●' },
  { id: 'dipWhite', name: 'Dip to white', glyph: '○' },
  { id: 'slideLeft', name: 'Push left', glyph: '⇠' },
  { id: 'slideRight', name: 'Push right', glyph: '⇢' },
  { id: 'slideUp', name: 'Push up', glyph: '⇡' },
  { id: 'slideDown', name: 'Push down', glyph: '⇣' },
  { id: 'wipeRight', name: 'Wipe right', glyph: '▶' },
  { id: 'wipeLeft', name: 'Wipe left', glyph: '◀' },
  { id: 'wipeUp', name: 'Wipe up', glyph: '▲' },
  { id: 'wipeDown', name: 'Wipe down', glyph: '▼' },
  { id: 'zoomIn', name: 'Zoom in', glyph: '⊕' },
  { id: 'zoomOut', name: 'Zoom out', glyph: '⊖' },
  { id: 'blur', name: 'Blur', glyph: '≋' },
  { id: 'spin', name: 'Spin', glyph: '↻' },
];

export const CLIP_ANIMS: { id: ClipAnim; name: string }[] = [
  { id: 'none', name: 'None' },
  { id: 'fade', name: 'Fade' },
  { id: 'pop', name: 'Pop' },
  { id: 'bounce', name: 'Bounce' },
  { id: 'slideUp', name: 'Slide up' },
  { id: 'slideDown', name: 'Slide down' },
  { id: 'slideLeft', name: 'Slide left' },
  { id: 'slideRight', name: 'Slide right' },
  { id: 'zoom', name: 'Zoom' },
  { id: 'spin', name: 'Spin' },
  { id: 'blur', name: 'Blur' },
  { id: 'typewriter', name: 'Typewriter' },
];

export const LOOP_ANIMS: { id: LoopAnim; name: string }[] = [
  { id: 'none', name: 'None' },
  { id: 'pulse', name: 'Pulse' },
  { id: 'float', name: 'Float' },
  { id: 'swing', name: 'Swing' },
  { id: 'spin', name: 'Spin 360°' },
  { id: 'shake', name: 'Shake' },
  { id: 'blink', name: 'Blink' },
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
