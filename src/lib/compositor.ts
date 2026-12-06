import type { BlendMode, Chroma, ClipBorder, ClipShadow, CropRect, Filters, ShapeMask, VideoEffect, VideoEffectType } from '../types';
import { quadToQuad } from './tracking/math';
import { hexToRgb } from './util';

const UNIT_QUAD = [0, 0, 1, 0, 1, 1, 0, 1];

export interface MaskData {
  data: Uint8Array;
  w: number;
  h: number;
  version: number;
}

export interface BgOptions {
  mode?: 'solid' | 'gradient' | 'blur';
  color2?: string;
  angle?: number;
}

import type { ResolvedGrade } from './defaults';

export interface DrawItem {
  key: string;
  source: TexImageSource | null;
  /** re-upload every frame (video) */
  dynamic: boolean;
  version: string | number;
  w: number;
  h: number;
  cx: number;
  cy: number;
  scale: number;
  rotation: number;
  opacity: number;
  flipH: boolean;
  flipV?: boolean;
  crop?: CropRect;
  filters: Filters;
  grade?: ResolvedGrade;
  blurAdd: number;
  chroma: Chroma;
  mask: MaskData | null;
  shapeMask?: ShapeMask;
  effect?: VideoEffect;
  border?: ClipBorder;
  shadow?: ClipShadow;
  wipe: [number, number, number] | null;
  fade: [number, number, number, number];
  radius: number;
  blend: BlendMode;
  /** corner pin: draw the layer into this quad (TL, TR, BR, BL in project px) instead of its own box */
  quad?: number[];
  isAdjustment?: boolean;
}

const EFFECT_IDX: Record<VideoEffectType, number> = {
  none: 0,
  glitch: 1,
  vhs: 2,
  pixelate: 3,
  mirror2: 4,
  mirror4: 5,
  kaleido: 6,
  edgeGlow: 7,
  shake: 8,
  flash: 9,
  zoomPulse: 10,
  halftone: 11,
  fisheye: 12,
  shakeH: 13,
  shakeV: 14,
  shakeHard: 15,
  shakeSlow: 16,
  chromatic: 17,
  strobe: 18,
  retroCam: 19,
  blurPulse: 20,
  glow: 21,
};

const ADV_BLEND_IDX: Partial<Record<BlendMode, number>> = {
  overlay: 1,
  darken: 2,
  lighten: 3,
  softLight: 4,
  difference: 5,
  exclusion: 6,
};

const SHAPE_IDX: Record<ShapeMask['shape'], number> = {
  none: 0,
  circle: 1,
  rect: 2,
  linear: 3,
  mirror: 4,
};

const VERT = `#version 300 es
in vec2 aPos;
uniform mat3 uMat;
uniform vec2 uFlip;
uniform vec4 uCrop;
out vec2 vUv;
out vec2 vPos;
void main() {
  vPos = aPos;
  vec2 baseUv = vec2(mix(aPos.x, 1.0 - aPos.x, uFlip.x), mix(aPos.y, 1.0 - aPos.y, uFlip.y));
  vUv = vec2(uCrop.x + baseUv.x * uCrop.z, uCrop.y + baseUv.y * uCrop.w);
  vec3 p = uMat * vec3(aPos, 1.0);
  gl_Position = vec4(p.xy, 0.0, p.z);
}`;

const FRAG = `#version 300 es
precision highp float;
in vec2 vUv;
in vec2 vPos;
out vec4 outColor;
uniform sampler2D uTex;
uniform sampler2D uMask;
uniform sampler2D uBg;
uniform vec2 uTexel;
uniform vec2 uSize;
uniform vec2 uCanvas;
uniform vec2 uBlur;
uniform float uOpacity, uSharpen, uBrightness, uContrast, uSaturation, uTemp, uTint, uHue, uFadeLook, uVignette, uGrain, uSplit, uRadius, uTime;
uniform vec4 uGrade; // exposure, highlights, shadows, vibrance
uniform vec4 uGrade2; // brilliance, clarity, blacks, whites
uniform vec4 uTone1; // sCurve, tealOrange, monoStrength, halation
uniform vec4 uTone2; // goldPop, greenShift, warmGlow, coolTint
uniform vec3 uShadowTint, uHighTint, uMidTint, uFadeColor, uBwMix;
uniform int uUseMask;
uniform int uSpecial; // 0 normal, 1 adjustment, 2 gradient bg, 3 drop shadow
uniform int uBlendMode; // 0 HW, 1 overlay, 2 darken, 3 lighten, 4 softLight, 5 diff, 6 excl
uniform vec4 uChroma;
uniform vec2 uChromaP;
uniform vec4 uWipe;
uniform vec4 uFade;
uniform vec3 uEffect; // type, intensity, speed
uniform vec4 uGlowParams; // scattering (0..1), threshold (0..1), preserveAlpha (0|1), 0
uniform vec3 uGlowColor; // rgb tint
uniform vec4 uMaskGeo; // x, y, w, h
uniform vec4 uMaskOpt; // shape, rot, feather, radius
uniform float uMaskInv;
uniform vec4 uBorder; // r, g, b, widthPx
uniform vec4 uGradA; // rgb, angle
uniform vec4 uGradB; // rgb, 1
uniform vec4 uShadow; // rgb, blurPx
uniform vec4 uShadowSize; // innerW, innerH, innerRadius, opacity

float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
vec2 cbcr(vec3 c) { return vec2(-0.168736 * c.r - 0.331264 * c.g + 0.5 * c.b, 0.5 * c.r - 0.418688 * c.g - 0.081312 * c.b); }

vec2 effectUv(vec2 uv) {
  int et = int(uEffect.x + 0.5);
  float ei = uEffect.y;
  float spd = max(0.15, uEffect.z * 2.0);
  if (et == 0 || ei <= 0.001) return uv;
  if (et == 1) {
    float row = floor(uv.y * 28.0);
    float tBucket = floor(uTime * 18.0 * spd);
    float n = hash(vec2(row, tBucket));
    float tear = step(0.84 - ei * 0.28, n) * (hash(vec2(row + 7.0, tBucket)) - 0.5) * 0.16 * ei;
    return clamp(vec2(uv.x + tear, uv.y), 0.0, 1.0);
  }
  if (et == 2) {
    float wave = sin(uv.y * 55.0 + uTime * 9.0 * spd) * 0.004 * ei;
    float bar = smoothstep(0.06, 0.0, abs(fract(uv.y - uTime * 0.25 * spd) - 0.5)) * 0.015 * ei;
    return clamp(vec2(uv.x + wave + bar, uv.y), 0.0, 1.0);
  }
  if (et == 3) {
    float cells = mix(140.0, 12.0, ei);
    vec2 grid = vec2(cells, cells * (uSize.y / max(1.0, uSize.x)));
    return (floor(uv * grid) + 0.5) / grid;
  }
  if (et == 4) {
    vec2 m = vec2(uv.x < 0.5 ? uv.x : 1.0 - uv.x, uv.y);
    return mix(uv, m, clamp(ei * 1.4, 0.0, 1.0));
  }
  if (et == 5) {
    vec2 m = vec2(uv.x < 0.5 ? uv.x : 1.0 - uv.x, uv.y < 0.5 ? uv.y : 1.0 - uv.y);
    return mix(uv, m, clamp(ei * 1.4, 0.0, 1.0));
  }
  if (et == 6) {
    vec2 d = uv - 0.5;
    float r = length(d);
    float a = atan(d.y, d.x) + uTime * 0.5 * spd;
    float seg = 6.2831853 / 8.0;
    a = abs(mod(a, seg) - seg * 0.5);
    vec2 ku = vec2(cos(a), sin(a)) * r + 0.5;
    return clamp(mix(uv, ku, ei), 0.0, 1.0);
  }
  if (et == 8) {
    float jx = sin(uTime * 29.0 * spd) * cos(uTime * 13.0 * spd) * 0.025 * ei;
    float jy = cos(uTime * 23.0 * spd) * sin(uTime * 17.0 * spd) * 0.025 * ei;
    vec2 zu = (uv - 0.5) * (1.0 - 0.08 * ei) + 0.5 + vec2(jx, jy);
    return clamp(zu, 0.0, 1.0);
  }
  if (et == 10) {
    float z = 1.0 - (0.5 + 0.5 * sin(uTime * 8.5 * spd)) * 0.22 * ei;
    return clamp((uv - 0.5) * z + 0.5, 0.0, 1.0);
  }
  if (et == 12) {
    vec2 d = uv - 0.5;
    float r = length(d);
    float pwr = 1.0 + ei * 1.6;
    float nr = pow(min(1.0, r * 1.414), pwr) / 1.414;
    vec2 fu = r > 0.0001 ? 0.5 + d * (nr / r) : uv;
    return clamp(fu, 0.0, 1.0);
  }
  if (et == 13) {
    float jx = sin(uTime * 34.0 * spd) * 0.036 * ei;
    vec2 zu = (uv - 0.5) * (1.0 - 0.08 * ei) + 0.5 + vec2(jx, 0.0);
    return clamp(zu, 0.0, 1.0);
  }
  if (et == 14) {
    float jy = sin(uTime * 34.0 * spd) * 0.036 * ei;
    vec2 zu = (uv - 0.5) * (1.0 - 0.08 * ei) + 0.5 + vec2(0.0, jy);
    return clamp(zu, 0.0, 1.0);
  }
  if (et == 15) {
    float tB = floor(uTime * 32.0 * spd);
    float jx = (hash(vec2(tB, 1.7)) - 0.5) * 0.09 * ei;
    float jy = (hash(vec2(tB, 4.3)) - 0.5) * 0.075 * ei;
    float a = (hash(vec2(tB, 9.1)) - 0.5) * 0.09 * ei;
    float cs = cos(a), sn = sin(a);
    vec2 d = (uv - 0.5) * (1.0 - 0.14 * ei);
    vec2 r = vec2(d.x * cs - d.y * sn, d.x * sn + d.y * cs) + 0.5 + vec2(jx, jy);
    return clamp(r, 0.0, 1.0);
  }
  if (et == 16) {
    float jx = (sin(uTime * 3.8 * spd) * 0.65 + cos(uTime * 6.3 * spd) * 0.35) * 0.022 * ei;
    float jy = (cos(uTime * 4.4 * spd) * 0.65 + sin(uTime * 7.1 * spd) * 0.35) * 0.018 * ei;
    vec2 zu = (uv - 0.5) * (1.0 - 0.06 * ei) + 0.5 + vec2(jx, jy);
    return clamp(zu, 0.0, 1.0);
  }
  if (et == 19) {
    float jx = sin(uTime * 7.0 * spd) * 0.004 * ei;
    float jy = cos(uTime * 5.0 * spd) * 0.004 * ei;
    return clamp(uv + vec2(jx, jy), 0.0, 1.0);
  }
  return uv;
}

vec4 sampleSrc(vec2 uv) {
  if (uSpecial == 1) return texture(uBg, uv);
  return texture(uTex, uv);
}

vec4 fetch(vec2 rawUv) {
  vec2 uv = effectUv(rawUv);
  int et = int(uEffect.x + 0.5);
  float ei = uEffect.y;
  float spd = max(0.15, uEffect.z * 2.0);
  if (uBlur.x > 0.00001) {
    vec4 acc = vec4(0.0);
    float jitter = hash(uv * 911.0) * 6.2831;
    for (int i = 0; i < 24; i++) {
      float fi = float(i);
      float r = sqrt((fi + 0.5) / 24.0);
      float a = fi * 2.39996323 + jitter;
      acc += sampleSrc(clamp(uv + vec2(cos(a), sin(a)) * r * uBlur, 0.0, 1.0));
    }
    return acc / 24.0;
  }
  vec4 c = sampleSrc(uv);
  if (et == 20 && ei > 0.001) {
    float bp = pow(0.5 + 0.5 * sin(uTime * 8.0 * spd), 2.0) * 0.014 * ei;
    if (bp > 0.0005) {
      vec4 bAcc = c;
      bAcc += sampleSrc(clamp(uv + vec2(bp, 0.0), 0.0, 1.0));
      bAcc += sampleSrc(clamp(uv - vec2(bp, 0.0), 0.0, 1.0));
      bAcc += sampleSrc(clamp(uv + vec2(0.0, bp), 0.0, 1.0));
      bAcc += sampleSrc(clamp(uv - vec2(0.0, bp), 0.0, 1.0));
      bAcc += sampleSrc(clamp(uv + vec2(bp * 0.7, bp * 0.7), 0.0, 1.0));
      bAcc += sampleSrc(clamp(uv - vec2(bp * 0.7, bp * 0.7), 0.0, 1.0));
      bAcc += sampleSrc(clamp(uv + vec2(bp * 0.7, -bp * 0.7), 0.0, 1.0));
      bAcc += sampleSrc(clamp(uv - vec2(bp * 0.7, -bp * 0.7), 0.0, 1.0));
      c = bAcc / 9.0;
    }
  }
  float split = uSplit
    + (et == 1 ? 0.015 * ei * (0.5 + 0.5 * sin(uTime * 31.0 * spd))
    : (et == 2 ? 0.006 * ei
    : (et == 15 ? 0.012 * ei
    : (et == 17 ? (0.014 + 0.012 * sin(uTime * 11.0 * spd)) * ei
    : (et == 19 ? 0.007 * ei : 0.0)))));
  if (split > 0.0001) {
    vec2 d = vec2(split, 0.0);
    c.r = sampleSrc(clamp(uv + d, 0.0, 1.0)).r;
    c.b = sampleSrc(clamp(uv - d, 0.0, 1.0)).b;
  }
  if (uSharpen > 0.001 || abs(uGrade2.y) > 0.001 || uTone1.w > 0.001) {
    vec2 tx = uSpecial == 1 ? 1.0 / max(vec2(1.0), uCanvas) : uTexel;
    if (uSharpen > 0.001) {
      vec3 n = sampleSrc(clamp(uv + vec2(tx.x, 0.0), 0.0, 1.0)).rgb + sampleSrc(clamp(uv - vec2(tx.x, 0.0), 0.0, 1.0)).rgb
             + sampleSrc(clamp(uv + vec2(0.0, tx.y), 0.0, 1.0)).rgb + sampleSrc(clamp(uv - vec2(0.0, tx.y), 0.0, 1.0)).rgb;
      c.rgb += (c.rgb - n * 0.25) * uSharpen;
    }
    if (abs(uGrade2.y) > 0.001) {
      vec2 r1 = tx * 3.0;
      vec2 r2 = tx * 9.5;
      vec3 b1 = (sampleSrc(clamp(uv + vec2(r1.x, 0.0), 0.0, 1.0)).rgb + sampleSrc(clamp(uv - vec2(r1.x, 0.0), 0.0, 1.0)).rgb
               + sampleSrc(clamp(uv + vec2(0.0, r1.y), 0.0, 1.0)).rgb + sampleSrc(clamp(uv - vec2(0.0, r1.y), 0.0, 1.0)).rgb) * 0.25;
      vec3 b2 = (sampleSrc(clamp(uv + vec2(r2.x, r2.y), 0.0, 1.0)).rgb + sampleSrc(clamp(uv - vec2(r2.x, r2.y), 0.0, 1.0)).rgb
               + sampleSrc(clamp(uv + vec2(r2.x, -r2.y), 0.0, 1.0)).rgb + sampleSrc(clamp(uv + vec2(-r2.x, r2.y), 0.0, 1.0)).rgb) * 0.25;
      vec3 localAvg = b1 * 0.38 + b2 * 0.62;
      float lumC = dot(clamp(c.rgb, 0.0, 1.0), vec3(0.2126, 0.7152, 0.0722));
      float midW = 4.0 * lumC * (1.0 - lumC);
      c.rgb += (c.rgb - localAvg) * (uGrade2.y * 0.85 * (0.35 + 0.65 * midW));
    }
    if (uTone1.w > 0.001) {
      vec2 g1 = tx * 5.0;
      vec2 g2 = tx * 13.0;
      vec2 g3 = tx * 24.0;
      vec3 h1 = (sampleSrc(clamp(uv + vec2(g1.x, 0.0), 0.0, 1.0)).rgb + sampleSrc(clamp(uv - vec2(g1.x, 0.0), 0.0, 1.0)).rgb
               + sampleSrc(clamp(uv + vec2(0.0, g1.y), 0.0, 1.0)).rgb + sampleSrc(clamp(uv - vec2(0.0, g1.y), 0.0, 1.0)).rgb) * 0.25;
      vec3 h2 = (sampleSrc(clamp(uv + vec2(g2.x, g2.y), 0.0, 1.0)).rgb + sampleSrc(clamp(uv - vec2(g2.x, g2.y), 0.0, 1.0)).rgb
               + sampleSrc(clamp(uv + vec2(g2.x, -g2.y), 0.0, 1.0)).rgb + sampleSrc(clamp(uv + vec2(-g2.x, g2.y), 0.0, 1.0)).rgb) * 0.25;
      vec3 h3 = (sampleSrc(clamp(uv + vec2(g3.x, 0.0), 0.0, 1.0)).rgb + sampleSrc(clamp(uv - vec2(g3.x, 0.0), 0.0, 1.0)).rgb
               + sampleSrc(clamp(uv + vec2(0.0, g3.y), 0.0, 1.0)).rgb + sampleSrc(clamp(uv - vec2(0.0, g3.y), 0.0, 1.0)).rgb) * 0.25;
      vec3 glowCol = h1 * 0.45 + h2 * 0.35 + h3 * 0.20;
      float bloom = smoothstep(0.42, 0.98, dot(glowCol, vec3(0.299, 0.587, 0.114)));
      c.rgb += glowCol * bloom * uTone1.w * 0.52 * vec3(1.06, 0.99, 0.92);
    }
  }
  if (et == 7 && ei > 0.001) {
    vec2 tx = (uSpecial == 1 ? 1.0 / max(vec2(1.0), uCanvas) : uTexel) * 1.5;
    float cL = dot(sampleSrc(uv - vec2(tx.x, 0.0)).rgb, vec3(0.3, 0.59, 0.11));
    float cR = dot(sampleSrc(uv + vec2(tx.x, 0.0)).rgb, vec3(0.3, 0.59, 0.11));
    float cU = dot(sampleSrc(uv - vec2(0.0, tx.y)).rgb, vec3(0.3, 0.59, 0.11));
    float cD = dot(sampleSrc(uv + vec2(0.0, tx.y)).rgb, vec3(0.3, 0.59, 0.11));
    float edge = clamp(abs(cR - cL) + abs(cD - cU), 0.0, 1.0) * (2.0 + ei * 3.0);
    vec3 neon = 0.5 + 0.5 * cos(uTime * 2.5 * spd + uv.xyx * 5.0 + vec3(0.0, 2.1, 4.2));
    c.rgb = mix(c.rgb * 0.25, neon * edge, clamp(ei, 0.0, 1.0));
  } else if (et == 2 && ei > 0.001) {
    float scan = 0.92 + 0.08 * sin(uv.y * 420.0);
    c.rgb *= scan;
  } else if (et == 9 && ei > 0.001) {
    float fl = pow(0.5 + 0.5 * sin(uTime * 14.0 * spd), 5.0) * ei * 0.85;
    c.rgb += vec3(fl);
  } else if (et == 18 && ei > 0.001) {
    float st = step(0.55, fract(uTime * 9.0 * spd)) * ei * 0.75;
    c.rgb = mix(c.rgb, vec3(1.0), st);
  } else if (et == 19 && ei > 0.001) {
    float vig = 1.0 - smoothstep(0.32, 0.82, length(uv - 0.5)) * 0.55 * ei;
    float gr = (hash(uv * uSize + fract(uTime) * 211.3) - 0.5) * 0.16 * ei;
    c.rgb = c.rgb * vig + vec3(gr * 1.04, gr * 0.98, gr * 0.9) + vec3(0.03 * ei, 0.02 * ei, 0.0);
  } else if (et == 11 && ei > 0.001) {
    float freq = mix(110.0, 36.0, ei);
    vec2 cell = fract(uv * vec2(freq, freq * (uSize.y / max(1.0, uSize.x)))) - 0.5;
    float lum = dot(c.rgb, vec3(0.299, 0.587, 0.114));
    float dotM = step(length(cell), sqrt(lum) * 0.62);
    c.rgb = mix(c.rgb, c.rgb * dotM * 1.25, ei);
  } else if (et == 21 && ei > 0.001) {
    // Node Video Editor exact Glow: soft-knee Threshold + Fibonacci Gaussian Scattering + Tint + HDR Screen/Add
    float scat = clamp(uGlowParams.x, 0.0, 1.0);
    float thresh = clamp(uGlowParams.y, 0.0, 0.98);
    float softBlend = uGlowParams.z;
    float minDim = max(1.0, min(uSize.x, uSize.y));
    float maxRad = mix(0.015, 0.145, scat * scat * 0.45 + scat * 0.55);
    vec2 radScale = vec2(minDim / max(1.0, uSize.x), minDim / max(1.0, uSize.y));
    float knee = 0.14;
    vec3 coreAcc = vec3(0.0);
    vec3 wideAcc = vec3(0.0);
    float coreW = 0.0;
    float wideW = 0.0;
    for (int i = 0; i < 24; i++) {
      float fi = float(i);
      float frac = (fi + 0.5) / 24.0;
      float r = sqrt(frac);
      float ang = fi * 2.39996323;
      vec2 suv = clamp(uv + vec2(cos(ang), sin(ang)) * r * maxRad * radScale, 0.0, 1.0);
      vec3 sc = sampleSrc(suv).rgb;
      float slum = dot(sc, vec3(0.2126, 0.7152, 0.0722));
      float rq = clamp(slum - thresh + knee, 0.0, 2.0 * knee);
      rq = (rq * rq) / (4.0 * knee + 0.0001);
      float contrib = max(rq, slum - thresh) / max(slum, 0.001);
      vec3 extracted = sc * clamp(contrib, 0.0, 2.5);
      float wInner = exp(-r * r * 5.2);
      float wOuter = exp(-r * r * 1.45);
      coreAcc += extracted * wInner;
      wideAcc += extracted * wOuter;
      coreW += wInner;
      wideW += wOuter;
    }
    vec3 bloomRgb = (coreAcc / max(coreW, 0.001)) * 0.52 + (wideAcc / max(wideW, 0.001)) * 0.48;
    float gLum = dot(bloomRgb, vec3(0.2126, 0.7152, 0.0722));
    vec3 tinted = mix(bloomRgb * uGlowColor, uGlowColor * (gLum * 1.15), 0.42);
    vec3 glowOut = tinted * (ei * 1.75);
    if (softBlend > 0.5) {
      c.rgb = 1.0 - (1.0 - clamp(c.rgb, 0.0, 1.0)) * exp(-glowOut);
    } else {
      c.rgb = clamp(c.rgb + glowOut, 0.0, 1.0);
    }
  }
  return c;
}

vec3 blendRgb(vec3 dst, vec3 src, int mode) {
  if (mode == 1) return mix(2.0 * dst * src, 1.0 - 2.0 * (1.0 - dst) * (1.0 - src), step(0.5, dst));
  if (mode == 2) return min(dst, src);
  if (mode == 3) return max(dst, src);
  if (mode == 4) return (1.0 - 2.0 * src) * dst * dst + 2.0 * src * dst;
  if (mode == 5) return abs(dst - src);
  if (mode == 6) return dst + src - 2.0 * dst * src;
  return src;
}

float sdRoundedBox(vec2 p, vec2 b, float r) {
  vec2 q = abs(p) - b + r;
  return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}

void main() {
  if (uSpecial == 2) {
    float a = uGradA.a;
    vec2 dir = vec2(cos(a), sin(a));
    float t = clamp(dot(vPos - 0.5, dir) + 0.5, 0.0, 1.0);
    outColor = vec4(mix(uGradA.rgb, uGradB.rgb, t), 1.0);
    return;
  }
  if (uSpecial == 3) {
    vec2 p = (vPos - 0.5) * uSize;
    float d = sdRoundedBox(p, uShadowSize.xy * 0.5, uShadowSize.z);
    float b = max(1.0, uShadow.a);
    float sa = (1.0 - smoothstep(-b * 0.35, b * 0.65, d)) * uShadowSize.w;
    outColor = vec4(uShadow.rgb * sa, sa);
    return;
  }

  vec2 srcCoord = uSpecial == 1 ? (gl_FragCoord.xy / max(vec2(1.0), uCanvas)) : vUv;
  vec4 c = fetch(srcCoord);
  float a = uSpecial == 1 ? 1.0 : c.a;
  vec3 rgb = uSpecial == 1 ? c.rgb : (a > 0.0005 ? c.rgb / a : vec3(0.0));

  if (uSpecial == 0 && uChroma.a > 0.5) {
    float d = distance(cbcr(uChroma.rgb), cbcr(rgb));
    float m = smoothstep(uChromaP.x, uChromaP.x + uChromaP.y + 0.0001, d);
    a *= m;
    if (uChroma.g > uChroma.r && uChroma.g > uChroma.b) rgb.g = min(rgb.g, mix(max(rgb.r, rgb.b), rgb.g, smoothstep(0.0, 0.35, d - uChromaP.x)));
  }
  if (uSpecial == 0 && uUseMask == 1) {
    float m = texture(uMask, vUv).r;
    a *= smoothstep(0.32, 0.68, m);
  }

  // Pro Color Grading + CapCut Selective Look Engine
  if (abs(uGrade.x) > 0.001) {
    rgb *= exp2(uGrade.x);
    rgb = rgb / (1.0 + max(vec3(0.0), rgb - 0.85) * 0.22);
  }
  rgb += uBrightness;
  if (abs(uGrade2.x) > 0.001) {
    float bl = dot(clamp(rgb, 0.0, 1.0), vec3(0.2126, 0.7152, 0.0722));
    rgb += uGrade2.x * ((1.0 - bl) * 0.22 - bl * 0.07 + 0.04);
    rgb = (rgb - 0.5) * (1.0 + uGrade2.x * 0.16) + 0.5;
  }
  rgb = (rgb - 0.5) * (1.0 + uContrast) + 0.5;
  if (abs(uTone1.x) > 0.001) {
    vec3 cl = clamp(rgb, 0.0, 1.0);
    vec3 sc = cl * cl * (3.0 - 2.0 * cl);
    rgb += (sc - cl) * uTone1.x;
  }
  float l = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
  if (abs(uGrade.z) > 0.001) rgb += uGrade.z * (1.0 - smoothstep(0.0, 0.58, l)) * (1.0 - clamp(rgb, 0.0, 1.0)) * 0.46;
  if (abs(uGrade.y) > 0.001) rgb += uGrade.y * smoothstep(0.45, 1.0, l) * (0.2 + 0.8 * clamp(rgb, 0.0, 1.0)) * 0.36;
  if (abs(uGrade2.z) > 0.001) rgb += uGrade2.z * 0.24 * (1.0 - smoothstep(0.0, 0.36, l));
  if (abs(uGrade2.w) > 0.001) rgb += uGrade2.w * 0.22 * smoothstep(0.62, 1.0, l);

  // Selective CapCut Tone Channels
  if (uTone1.y > 0.001) {
    float l0 = clamp(dot(rgb, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    float warmMask = clamp((rgb.r - rgb.b) * 1.85, 0.0, 1.0);
    vec3 toTarget = mix(vec3(rgb.r * 0.76, rgb.g * 1.02 + 0.02, rgb.b * 1.12 + 0.05), vec3(rgb.r * 1.09 + 0.03, rgb.g * 1.01, rgb.b * 0.76), warmMask * smoothstep(0.14, 0.85, l0));
    rgb = mix(rgb, toTarget, uTone1.y * 0.58);
  }
  if (uTone2.x > 0.001) {
    // Black Gold: retain/enrich warm golds & skin while cooling non-gold tones to deep obsidian
    float lG = dot(rgb, vec3(0.299, 0.587, 0.114));
    float warmth = clamp((max(rgb.r, rgb.g * 0.92) - rgb.b) * 2.4, 0.0, 1.0);
    float goldMask = smoothstep(0.15, 0.65, warmth) * smoothstep(0.08, 0.85, lG);
    vec3 obsidian = vec3(lG * 0.86) + vec3(-0.01, 0.0, 0.015);
    vec3 gold = vec3(rgb.r * 1.12 + 0.03, rgb.g * 1.03 + 0.01, rgb.b * 0.65);
    rgb = mix(rgb, mix(obsidian, gold, goldMask), uTone2.x);
  }
  if (abs(uTone2.y) > 0.001) {
    // Green Shift: negative -> autumn maple/amber, positive -> rich teal/emerald
    float gDom = clamp((rgb.g - max(rgb.r, rgb.b)) * 3.4, 0.0, 1.0);
    vec3 gTarget = uTone2.y < 0.0
      ? vec3(rgb.r * 1.24 + rgb.g * 0.34, rgb.g * 0.76, rgb.b * 0.55)
      : vec3(rgb.r * 0.68, rgb.g * 1.08, rgb.b * 1.14);
    rgb = mix(rgb, gTarget, abs(uTone2.y) * gDom * 0.82);
  }
  if (uTone2.z > 0.001) {
    // Warm Glow (Koi / Sakura / Sunkissed skin warmth)
    float lW = clamp(dot(rgb, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    float skinMask = clamp((rgb.r - rgb.b) * 1.5, 0.0, 1.0) * smoothstep(0.15, 0.9, lW);
    vec3 rose = vec3(rgb.r * 1.08 + 0.025, rgb.g * 1.01 + 0.005, rgb.b * 0.98 + 0.015);
    rgb = mix(rgb, rose, uTone2.z * (0.35 + 0.65 * skinMask));
  }
  if (uTone2.w > 0.001) {
    // Cool crisp highlight / shadow balance
    vec3 coolC = vec3(rgb.r * 0.94, rgb.g * 0.99, rgb.b * 1.07 + 0.02);
    rgb = mix(rgb, coolC, uTone2.w);
  }

  l = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
  rgb = mix(vec3(l), rgb, 1.0 + uSaturation);
  if (abs(uGrade.w) > 0.001) {
    float mx = max(rgb.r, max(rgb.g, rgb.b));
    float mn = min(rgb.r, min(rgb.g, rgb.b));
    float sat = mx - mn;
    rgb = mix(vec3(dot(rgb, vec3(0.2126, 0.7152, 0.0722))), rgb, 1.0 + uGrade.w * (1.0 - sat));
  }
  if (uTone1.z > 0.001) {
    float bw = dot(rgb, uBwMix);
    rgb = mix(rgb, vec3(bw), clamp(uTone1.z, 0.0, 1.0));
  }
  {
    float wbW = 0.25 + 0.75 * smoothstep(0.0, 0.5, clamp(dot(rgb, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.0));
    rgb.r += uTemp * 0.14 * wbW;
    rgb.b -= uTemp * 0.14 * wbW;
    rgb.g -= uTint * 0.1 * wbW;
    rgb.r += uTint * 0.05 * wbW;
    rgb.b += uTint * 0.05 * wbW;
  }
  if (abs(uHue) > 0.001) {
    float cs = cos(uHue), sn = sin(uHue);
    vec3 k = vec3(0.57735);
    rgb = rgb * cs + cross(k, rgb) * sn + k * dot(k, rgb) * (1.0 - cs);
  }
  {
    float lumT = clamp(dot(rgb, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    float shW = pow(1.0 - lumT, 1.6);
    float hiW = pow(lumT, 1.6);
    float mdW = 4.0 * lumT * (1.0 - lumT);
    rgb += uShadowTint * shW + uMidTint * mdW + uHighTint * hiW;
  }
  rgb = mix(rgb, rgb * (1.0 - uFadeColor * 1.2) + uFadeColor, clamp(uFadeLook, 0.0, 1.0));
  if (uVignette > 0.001) {
    float asp = uSize.x / max(1.0, uSize.y);
    vec2 vd = (vPos - 0.5) * vec2(asp > 1.0 ? 1.0 : asp, asp > 1.0 ? 1.0 / asp : 1.0);
    rgb *= 1.0 - uVignette * smoothstep(0.24, 0.84, length(vd));
  }
  if (uGrain > 0.001) {
    float lGr = clamp(dot(rgb, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    float midG = 0.35 + 0.65 * (4.0 * lGr * (1.0 - lGr));
    float gN = (hash(vPos * uSize + fract(uTime) * 311.7) - 0.5) * 0.7 + (hash(vPos * uSize * 0.5 + fract(uTime) * 173.3) - 0.5) * 0.3;
    rgb += gN * uGrain * midG;
  }
  rgb = clamp(rgb, 0.0, 1.0);
  rgb = mix(rgb, uFade.rgb, uFade.a);

  // Geometric Shape Mask
  int sm = int(uMaskOpt.x + 0.5);
  if (sm > 0) {
    float aspect = uSize.x / max(1.0, uSize.y);
    vec2 p = (vPos - 0.5 - uMaskGeo.xy) * vec2(aspect, 1.0);
    float cs = cos(uMaskOpt.y), sn = sin(uMaskOpt.y);
    p = vec2(p.x * cs - p.y * sn, p.x * sn + p.y * cs);
    float fth = max(0.003, uMaskOpt.z);
    float dMask = 0.0;
    if (sm == 1) {
      vec2 rad = max(vec2(0.02), vec2(uMaskGeo.z * aspect, uMaskGeo.w) * 0.5);
      dMask = (length(p / rad) - 1.0) * min(rad.x, rad.y);
    } else if (sm == 2) {
      vec2 hb = max(vec2(0.02), vec2(uMaskGeo.z * aspect, uMaskGeo.w) * 0.5);
      float rr = clamp(uMaskOpt.w, 0.0, min(hb.x, hb.y));
      dMask = sdRoundedBox(p, hb, rr);
    } else if (sm == 3) {
      dMask = p.y;
    } else if (sm == 4) {
      dMask = abs(p.y) - max(0.02, uMaskGeo.w * 0.5);
    }
    float mf = 1.0 - smoothstep(-fth, fth, dMask);
    if (uMaskInv > 0.5) mf = 1.0 - mf;
    a *= mf;
  }

  // Corner radius & Border
  if (uSpecial == 0 && (uRadius > 0.0 || uBorder.a > 0.0)) {
    vec2 p = (vPos - 0.5) * uSize;
    float d = sdRoundedBox(p, uSize * 0.5, uRadius);
    if (uRadius > 0.0) a *= 1.0 - smoothstep(-1.5, 0.5, d);
    if (uBorder.a > 0.0) {
      float bw = uBorder.a;
      float bm = smoothstep(-bw - 1.2, -bw, d) * (1.0 - smoothstep(-0.8, 0.8, d));
      rgb = mix(rgb, uBorder.rgb, bm);
    }
  }
  if (uSpecial == 0 && uWipe.w > 0.5) {
    float along = dot(vPos - 0.5, uWipe.xy) + 0.5;
    float s = 0.06;
    float edge = uWipe.z * (1.0 + s);
    a *= 1.0 - smoothstep(edge - s, edge, along);
  }
  a *= uOpacity;

  if (uSpecial == 1 || uBlendMode > 0) {
    vec3 dst = texture(uBg, gl_FragCoord.xy / max(vec2(1.0), uCanvas)).rgb;
    vec3 blended = uSpecial == 1 ? rgb : blendRgb(dst, rgb, uBlendMode);
    outColor = vec4(mix(dst, blended, clamp(a, 0.0, 1.0)), 1.0);
  } else {
    outColor = vec4(rgb * a, a);
  }
}`;

interface TexRec {
  tex: WebGLTexture;
  version: string | number;
  w: number;
  h: number;
  used: number;
}

function sourceSize(src: TexImageSource): [number, number] {
  if (typeof HTMLVideoElement !== 'undefined' && src instanceof HTMLVideoElement) return [src.videoWidth, src.videoHeight];
  if (typeof VideoFrame !== 'undefined' && src instanceof VideoFrame) return [src.displayWidth, src.displayHeight];
  if (typeof HTMLImageElement !== 'undefined' && src instanceof HTMLImageElement) return [src.naturalWidth, src.naturalHeight];
  const s = src as { width: number; height: number };
  return [s.width, s.height];
}
function sourceReady(src: TexImageSource): boolean {
  if (typeof HTMLVideoElement !== 'undefined' && src instanceof HTMLVideoElement) return src.readyState >= 2 && src.videoWidth > 0;
  const [w, h] = sourceSize(src);
  return w > 0 && h > 0;
}

export class Compositor {
  canvas: HTMLCanvasElement | OffscreenCanvas;
  gl: WebGL2RenderingContext;
  private prog!: WebGLProgram;
  private u: Record<string, WebGLUniformLocation | null> = {};
  private vao!: WebGLVertexArrayObject;
  private tex = new Map<string, TexRec>();
  private frame = 0;
  private white!: WebGLTexture;
  private backdropTex: WebGLTexture | null = null;
  private backdropW = 0;
  private backdropH = 0;
  ok = true;

  constructor(canvas: HTMLCanvasElement | OffscreenCanvas, opts?: { preserveDrawingBuffer?: boolean }) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', { alpha: false, antialias: true, premultipliedAlpha: true, preserveDrawingBuffer: opts?.preserveDrawingBuffer ?? false, powerPreference: 'high-performance' }) as WebGL2RenderingContext | null;
    if (!gl) {
      this.ok = false;
      throw new Error('WebGL2 is not available in this browser');
    }
    this.gl = gl;
    this.init();
    if ('addEventListener' in canvas) {
      (canvas as HTMLCanvasElement).addEventListener('webglcontextlost', (e) => {
        e.preventDefault();
        this.ok = false;
      });
      (canvas as HTMLCanvasElement).addEventListener('webglcontextrestored', () => {
        this.tex.clear();
        this.backdropTex = null;
        this.backdropW = 0;
        this.backdropH = 0;
        this.init();
        this.ok = true;
      });
    }
  }

  private init() {
    const gl = this.gl;
    const compile = (type: number, src: string) => {
      const sh = gl.createShader(type)!;
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error('Shader: ' + gl.getShaderInfoLog(sh));
      return sh;
    };
    const prog = gl.createProgram()!;
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, VERT));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FRAG));
    gl.bindAttribLocation(prog, 0, 'aPos');
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error('Program: ' + gl.getProgramInfoLog(prog));
    this.prog = prog;
    this.u = {};
    const n = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS) as number;
    for (let i = 0; i < n; i++) {
      const info = gl.getActiveUniform(prog, i)!;
      this.u[info.name] = gl.getUniformLocation(prog, info.name);
    }
    this.vao = gl.createVertexArray()!;
    gl.bindVertexArray(this.vao);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.white = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.white);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 1, 1, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array([255]));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  }

  resize(w: number, h: number) {
    w = Math.max(2, Math.round(w));
    h = Math.max(2, Math.round(h));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  private captureBackdrop() {
    const gl = this.gl;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    if (!this.backdropTex) {
      this.backdropTex = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, this.backdropTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      this.backdropW = 0;
      this.backdropH = 0;
    } else {
      gl.bindTexture(gl.TEXTURE_2D, this.backdropTex);
    }
    if (this.backdropW !== cw || this.backdropH !== ch) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, cw, ch, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      this.backdropW = cw;
      this.backdropH = ch;
    }
    gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, cw, ch);
  }

  private texFor(key: string, source: TexImageSource | null, dynamic: boolean, version: string | number): TexRec | null {
    const gl = this.gl;
    let rec = this.tex.get(key);
    const ready = !!source && sourceReady(source);
    if (!rec) {
      if (!ready) return null;
      const tex = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      rec = { tex, version: '\u0000none', w: 1, h: 1, used: this.frame };
      this.tex.set(key, rec);
    }
    if (ready && (dynamic || rec.version !== version)) {
      gl.bindTexture(gl.TEXTURE_2D, rec.tex);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      try {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source!);
        [rec.w, rec.h] = sourceSize(source!);
        rec.version = version;
        if (!dynamic) {
          gl.generateMipmap(gl.TEXTURE_2D);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        }
      } catch {
        /* frame not available yet — keep previous texture */
      }
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    }
    rec.used = this.frame;
    return rec.version === '\u0000none' ? null : rec;
  }

  private maskFor(key: string, mask: MaskData): TexRec {
    const gl = this.gl;
    let rec = this.tex.get(key);
    if (!rec) {
      const tex = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      rec = { tex, version: -1, w: 1, h: 1, used: this.frame };
      this.tex.set(key, rec);
    }
    if (rec.version !== mask.version) {
      gl.bindTexture(gl.TEXTURE_2D, rec.tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, mask.w, mask.h, 0, gl.RED, gl.UNSIGNED_BYTE, mask.data);
      rec.version = mask.version;
    }
    rec.used = this.frame;
    return rec;
  }

  render(items: DrawItem[], W: number, H: number, background: string, time: number, bgOpt?: BgOptions) {
    if (!this.ok) return;
    const gl = this.gl;
    const u = this.u;
    this.frame++;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    const [br, bg, bb] = hexToRgb(background);
    gl.clearColor(br, bg, bb, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(this.prog);
    gl.bindVertexArray(this.vao);
    gl.uniform1i(u.uTex, 0);
    gl.uniform1i(u.uMask, 1);
    gl.uniform1i(u.uBg, 2);
    gl.uniform1f(u.uTime, time);
    gl.uniform2f(u.uCanvas, this.canvas.width, this.canvas.height);

    if (bgOpt?.mode === 'gradient') {
      const [r2, g2, b2] = hexToRgb(bgOpt.color2 ?? '#1a1b24');
      const ang = ((bgOpt.angle ?? 135) * Math.PI) / 180;
      gl.disable(gl.BLEND);
      gl.uniform1i(u.uSpecial, 2);
      gl.uniform1i(u.uBlendMode, 0);
      gl.uniformMatrix3fv(u.uMat, false, [2, 0, 0, 0, -2, 0, -1, 1, 1]);
      gl.uniform2f(u.uFlip, 0, 0);
      gl.uniform4f(u.uCrop, 0, 0, 1, 1);
      gl.uniform4f(u.uGradA, br, bg, bb, ang);
      gl.uniform4f(u.uGradB, r2, g2, b2, 1);
      gl.uniform4f(u.uMaskOpt, 0, 0, 0, 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    gl.enable(gl.BLEND);

    for (const it of items) {
      const blendIdx = ADV_BLEND_IDX[it.blend] ?? 0;
      const needsBg = !!it.isAdjustment || blendIdx > 0;
      const rec = it.isAdjustment ? null : this.texFor(it.key, it.source, it.dynamic, it.version);
      if (!it.isAdjustment && !rec) continue;

      if (needsBg) {
        this.captureBackdrop();
        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, this.backdropTex);
      }

      const crop = it.crop;
      const cl = crop?.l ?? 0;
      const cr = crop?.r ?? 0;
      const ct = crop?.t ?? 0;
      const cb = crop?.b ?? 0;
      const cwf = Math.max(0.05, 1 - cl - cr);
      const chf = Math.max(0.05, 1 - ct - cb);
      const sw = it.w * cwf * it.scale;
      const sh = it.h * chf * it.scale;
      const th = (it.rotation * Math.PI) / 180;
      const cs = Math.cos(th);
      const sn = Math.sin(th);

      // Optional drop shadow pass before the layer
      if (!it.isAdjustment && !it.quad && it.shadow && it.shadow.opacity > 0.005) {
        const shw = it.shadow;
        const pad = Math.max(4, shw.blur * 1.6);
        const ew = sw + pad * 2;
        const eh = sh + pad * 2;
        const scx = it.cx + shw.x;
        const scy = it.cy + shw.y;
        const stx = ((scx - 0.5 * ew * cs + 0.5 * eh * sn) * 2) / W - 1;
        const sty = 1 - ((scy - 0.5 * ew * sn - 0.5 * eh * cs) * 2) / H;
        const [sr, sg, sb] = hexToRgb(shw.color);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        gl.uniform1i(u.uSpecial, 3);
        gl.uniform1i(u.uBlendMode, 0);
        gl.uniformMatrix3fv(u.uMat, false, [(ew * cs * 2) / W, (-ew * sn * 2) / H, 0, (-eh * sn * 2) / W, (-eh * cs * 2) / H, 0, stx, sty, 1]);
        gl.uniform2f(u.uFlip, 0, 0);
        gl.uniform4f(u.uCrop, 0, 0, 1, 1);
        gl.uniform2f(u.uSize, ew, eh);
        gl.uniform4f(u.uShadow, sr, sg, sb, shw.blur);
        gl.uniform4f(u.uShadowSize, sw, sh, it.radius, shw.opacity * it.opacity);
        gl.uniform4f(u.uMaskOpt, 0, 0, 0, 0);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }

      const mask = !it.isAdjustment && it.mask ? this.maskFor(it.key + ':mask', it.mask) : null;
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, mask ? mask.tex : this.white);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, rec ? rec.tex : this.white);

      if (it.isAdjustment) {
        gl.uniform1i(u.uSpecial, 1);
        gl.uniform1i(u.uBlendMode, 0);
        gl.uniformMatrix3fv(u.uMat, false, [2, 0, 0, 0, -2, 0, -1, 1, 1]);
        gl.uniform2f(u.uFlip, 0, 0);
        gl.uniform4f(u.uCrop, 0, 0, 1, 1);
        gl.uniform2f(u.uTexel, 1 / Math.max(1, this.canvas.width), 1 / Math.max(1, this.canvas.height));
        gl.uniform2f(u.uSize, W, H);
      } else {
        gl.uniform1i(u.uSpecial, 0);
        gl.uniform1i(u.uBlendMode, blendIdx);
        const tx = ((it.cx - 0.5 * sw * cs + 0.5 * sh * sn) * 2) / W - 1;
        const ty = 1 - ((it.cy - 0.5 * sw * sn - 0.5 * sh * cs) * 2) / H;
        let pinned = false;
        if (it.quad) {
          const q = it.quad;
          const dst = [0, 0, 0, 0, 0, 0, 0, 0];
          for (let i = 0; i < 4; i++) {
            dst[i * 2] = (q[i * 2] * 2) / W - 1;
            dst[i * 2 + 1] = 1 - (q[i * 2 + 1] * 2) / H;
          }
          const hm = quadToQuad(UNIT_QUAD, dst);
          if (hm) {
            const sgn = hm[6] * 0.5 + hm[7] * 0.5 + hm[8] < 0 ? -1 : 1;
            gl.uniformMatrix3fv(u.uMat, false, [hm[0] * sgn, hm[3] * sgn, hm[6] * sgn, hm[1] * sgn, hm[4] * sgn, hm[7] * sgn, hm[2] * sgn, hm[5] * sgn, hm[8] * sgn]);
            pinned = true;
          }
        }
        if (!pinned) gl.uniformMatrix3fv(u.uMat, false, [(sw * cs * 2) / W, (-sw * sn * 2) / H, 0, (-sh * sn * 2) / W, (-sh * cs * 2) / H, 0, tx, ty, 1]);
        gl.uniform2f(u.uFlip, it.flipH ? 1 : 0, it.flipV ? 1 : 0);
        gl.uniform4f(u.uCrop, cl, ct, cwf, chf);
        gl.uniform2f(u.uTexel, 1 / rec!.w, 1 / rec!.h);
        gl.uniform2f(u.uSize, sw, sh);
      }

      const g = it.grade;
      const f = g ? g.filters : it.filters;
      const bwRef = it.isAdjustment ? W : Math.max(1, sw);
      const bhRef = it.isAdjustment ? H : Math.max(1, sh);
      const blurPx = (f.blur / 100) * W * 0.04 + it.blurAdd * (W / 1080);
      gl.uniform2f(u.uBlur, blurPx / bwRef, blurPx / bhRef);
      gl.uniform1f(u.uOpacity, it.opacity);
      gl.uniform1f(u.uSharpen, (f.sharpen / 100) * 1.6);
      gl.uniform1f(u.uBrightness, (f.brightness / 100) * 0.45);
      gl.uniform1f(u.uContrast, f.contrast / 100);
      gl.uniform1f(u.uSaturation, f.saturation / 100);
      gl.uniform1f(u.uTemp, f.temperature / 100);
      gl.uniform1f(u.uTint, f.tint / 100);
      gl.uniform1f(u.uHue, (f.hue * Math.PI) / 180);
      gl.uniform1f(u.uFadeLook, f.fade / 100);
      gl.uniform1f(u.uVignette, (f.vignette / 100) * 0.95);
      gl.uniform1f(u.uGrain, (f.grain / 100) * 0.32);
      gl.uniform1f(u.uSplit, (f.rgbSplit / 100) * 0.018);
      gl.uniform4f(u.uGrade, (f.exposure ?? 0) / 50, (f.highlights ?? 0) / 100, (f.shadows ?? 0) / 100, (f.vibrance ?? 0) / 100);
      gl.uniform4f(u.uGrade2, (f.brilliance ?? 0) / 100, (f.clarity ?? 0) / 100, (f.blacks ?? 0) / 100, (f.whites ?? 0) / 100);
      gl.uniform4f(u.uTone1, g?.sCurve ?? 0, g?.tealOrange ?? 0, g?.monoStrength ?? 0, (f.halation ?? 0) / 100);
      gl.uniform4f(u.uTone2, g?.goldPop ?? 0, g?.greenShift ?? 0, g?.warmGlow ?? 0, g?.coolTint ?? 0);
      const shT = g?.shadowTint ?? [0, 0, 0];
      const hiT = g?.highlightTint ?? [0, 0, 0];
      const mdT = g?.midTint ?? [0, 0, 0];
      const fcT = g?.fadeColor ?? [0.13, 0.13, 0.13];
      const bwT = g?.bwMix ?? [0.299, 0.587, 0.114];
      gl.uniform3f(u.uShadowTint, shT[0], shT[1], shT[2]);
      gl.uniform3f(u.uHighTint, hiT[0], hiT[1], hiT[2]);
      gl.uniform3f(u.uMidTint, mdT[0], mdT[1], mdT[2]);
      gl.uniform3f(u.uFadeColor, fcT[0], fcT[1], fcT[2]);
      gl.uniform3f(u.uBwMix, bwT[0], bwT[1], bwT[2]);
      gl.uniform1f(u.uRadius, it.radius);
      gl.uniform1i(u.uUseMask, mask ? 1 : 0);
      const [kr, kg, kb] = hexToRgb(it.chroma.color);
      gl.uniform4f(u.uChroma, kr, kg, kb, it.chroma.enabled ? 1 : 0);
      gl.uniform2f(u.uChromaP, it.chroma.similarity, it.chroma.smoothness);
      if (it.wipe) gl.uniform4f(u.uWipe, it.wipe[0], it.wipe[1], it.wipe[2], 1);
      else gl.uniform4f(u.uWipe, 0, 0, 0, 0);
      gl.uniform4f(u.uFade, it.fade[0], it.fade[1], it.fade[2], it.fade[3]);

      const ef = it.effect;
      const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
      gl.uniform3f(u.uEffect, ef ? (EFFECT_IDX[ef.type] ?? 0) : 0, ef ? ef.intensity / 100 : 0, ef ? ef.speed / 100 : 0.5);
      gl.uniform4f(u.uGlowParams, ef ? clamp01((ef.scattering ?? 55) / 100) : 0.55, ef ? clamp01((ef.threshold ?? 45) / 100) : 0.45, ef?.preserveAlpha === false ? 0 : 1, 0);
      const [gcr, gcg, gcb] = hexToRgb(ef?.glowColor ?? '#ffffff');
      gl.uniform3f(u.uGlowColor, gcr, gcg, gcb);

      const sm = it.shapeMask;
      if (sm && sm.shape !== 'none') {
        gl.uniform4f(u.uMaskGeo, sm.x, sm.y, sm.w, sm.h);
        gl.uniform4f(u.uMaskOpt, SHAPE_IDX[sm.shape] ?? 0, (sm.rotation * Math.PI) / 180, sm.feather, sm.radius);
        gl.uniform1f(u.uMaskInv, sm.invert ? 1 : 0);
      } else {
        gl.uniform4f(u.uMaskGeo, 0, 0, 0.5, 0.5);
        gl.uniform4f(u.uMaskOpt, 0, 0, 0.05, 0);
        gl.uniform1f(u.uMaskInv, 0);
      }

      if (it.border && it.border.width > 0) {
        const [brC, bgC, bbC] = hexToRgb(it.border.color);
        gl.uniform4f(u.uBorder, brC, bgC, bbC, it.border.width);
      } else {
        gl.uniform4f(u.uBorder, 1, 1, 1, 0);
      }

      if (needsBg) {
        gl.disable(gl.BLEND);
      } else {
        gl.enable(gl.BLEND);
        if (it.blend === 'screen') gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_COLOR);
        else if (it.blend === 'add') gl.blendFunc(gl.ONE, gl.ONE);
        else if (it.blend === 'multiply') gl.blendFunc(gl.DST_COLOR, gl.ONE_MINUS_SRC_ALPHA);
        else gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      }
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    if (this.frame % 180 === 0) {
      for (const [k, r] of this.tex) {
        if (this.frame - r.used > 400) {
          gl.deleteTexture(r.tex);
          this.tex.delete(k);
        }
      }
    }
  }

  dispose() {
    for (const r of this.tex.values()) this.gl.deleteTexture(r.tex);
    this.tex.clear();
    if (this.backdropTex) {
      this.gl.deleteTexture(this.backdropTex);
      this.backdropTex = null;
    }
    this.gl.getExtension('WEBGL_lose_context')?.loseContext();
    this.ok = false;
  }
}
