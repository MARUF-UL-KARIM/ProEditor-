import { importFile } from './media';
import { getState } from './store';
import { runtime } from './runtime';

export interface StickerDef {
  id: string;
  name: string;
  cat: 'Callouts' | 'Arrows' | 'Badges' | 'Shapes';
  draw: (ctx: CanvasRenderingContext2D, s: number) => void;
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  r = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function drawBadge(ctx: CanvasRenderingContext2D, s: number, bg: string, fg: string, label: string, sub?: string) {
  ctx.save();
  ctx.shadowColor = 'rgba(0,0,0,0.45)';
  ctx.shadowBlur = 18;
  ctx.shadowOffsetY = 8;
  ctx.fillStyle = bg;
  roundRect(ctx, 28, s * 0.3, s - 56, s * 0.4, 38);
  ctx.fill();
  ctx.shadowColor = 'transparent';
  ctx.fillStyle = fg;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = `900 ${sub ? 58 : 72}px system-ui, sans-serif`;
  ctx.fillText(label, s / 2, s * (sub ? 0.44 : 0.51));
  if (sub) {
    ctx.font = '700 32px system-ui, sans-serif';
    ctx.globalAlpha = 0.85;
    ctx.fillText(sub, s / 2, s * 0.61);
  }
  ctx.restore();
}

export const STICKERS: StickerDef[] = [
  {
    id: 'sub',
    name: 'Subscribe',
    cat: 'Callouts',
    draw: (ctx, s) => drawBadge(ctx, s, '#e62117', '#ffffff', 'SUBSCRIBE', '▶ TAP THE BELL'),
  },
  {
    id: 'follow',
    name: 'Follow',
    cat: 'Callouts',
    draw: (ctx, s) => drawBadge(ctx, s, '#ff4d6d', '#ffffff', '+ FOLLOW'),
  },
  {
    id: 'like',
    name: 'Like',
    cat: 'Callouts',
    draw: (ctx, s) => drawBadge(ctx, s, '#2563eb', '#ffffff', 'LIKE 👍'),
  },
  {
    id: 'share',
    name: 'Share',
    cat: 'Callouts',
    draw: (ctx, s) => drawBadge(ctx, s, '#10b981', '#071a12', 'SHARE ↗'),
  },
  {
    id: 'link',
    name: 'Link In Bio',
    cat: 'Callouts',
    draw: (ctx, s) => drawBadge(ctx, s, '#f59e0b', '#140c02', 'LINK IN BIO'),
  },
  {
    id: 'arrow_r',
    name: 'Arrow Right',
    cat: 'Arrows',
    draw: (ctx, s) => {
      ctx.strokeStyle = '#ff5a3c';
      ctx.fillStyle = '#ff5a3c';
      ctx.lineWidth = 34;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(68, s / 2);
      ctx.lineTo(s - 108, s / 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(s - 56, s / 2);
      ctx.lineTo(s - 178, s / 2 - 105);
      ctx.lineTo(s - 178, s / 2 + 105);
      ctx.closePath();
      ctx.fill();
    },
  },
  {
    id: 'arrow_curve',
    name: 'Curved Arrow',
    cat: 'Arrows',
    draw: (ctx, s) => {
      ctx.strokeStyle = '#ffe14a';
      ctx.fillStyle = '#ffe14a';
      ctx.lineWidth = 28;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(76, s * 0.72);
      ctx.quadraticCurveTo(s * 0.32, s * 0.16, s * 0.78, s * 0.36);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(s * 0.85, s * 0.42);
      ctx.lineTo(s * 0.65, s * 0.2);
      ctx.lineTo(s * 0.59, s * 0.48);
      ctx.closePath();
      ctx.fill();
    },
  },
  {
    id: 'arrow_up',
    name: 'Swipe Up',
    cat: 'Arrows',
    draw: (ctx, s) => {
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 32;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      for (const dy of [0, 120]) {
        ctx.beginPath();
        ctx.moveTo(s * 0.25, s * 0.44 + dy);
        ctx.lineTo(s * 0.5, s * 0.22 + dy);
        ctx.lineTo(s * 0.75, s * 0.44 + dy);
        ctx.stroke();
      }
    },
  },
  {
    id: 'rec',
    name: 'REC Dot',
    cat: 'Badges',
    draw: (ctx, s) => {
      ctx.fillStyle = 'rgba(12,12,14,0.82)';
      roundRect(ctx, 56, s * 0.34, s - 112, s * 0.32, 30);
      ctx.fill();
      ctx.fillStyle = '#ef233c';
      ctx.beginPath();
      ctx.arc(138, s / 2, 34, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.font = '800 88px monospace';
      ctx.textBaseline = 'middle';
      ctx.fillText('REC', 200, s / 2 + 4);
    },
  },
  {
    id: 'live',
    name: 'LIVE',
    cat: 'Badges',
    draw: (ctx, s) => drawBadge(ctx, s, '#dc2626', '#ffffff', '● LIVE'),
  },
  {
    id: 'new',
    name: 'NEW!',
    cat: 'Badges',
    draw: (ctx, s) => drawBadge(ctx, s, '#ffe14a', '#111111', '★ NEW ★'),
  },
  {
    id: 'bangla_hit',
    name: 'দারুণ!',
    cat: 'Badges',
    draw: (ctx, s) => drawBadge(ctx, s, '#ff6a3d', '#140b06', 'দারুণ! 🔥'),
  },
  {
    id: 'circle_hl',
    name: 'Highlight Ring',
    cat: 'Shapes',
    draw: (ctx, s) => {
      ctx.strokeStyle = '#ff3b30';
      ctx.lineWidth = 26;
      ctx.beginPath();
      ctx.ellipse(s / 2, s / 2, s * 0.41, s * 0.34, -0.1, 0, Math.PI * 2);
      ctx.stroke();
    },
  },
  {
    id: 'neon_box',
    name: 'Neon Frame',
    cat: 'Shapes',
    draw: (ctx, s) => {
      ctx.shadowColor = '#00f5d4';
      ctx.shadowBlur = 24;
      ctx.strokeStyle = '#00f5d4';
      ctx.lineWidth = 18;
      roundRect(ctx, 42, 42, s - 84, s - 84, 36);
      ctx.stroke();
    },
  },
  {
    id: 'starburst',
    name: 'Starburst',
    cat: 'Shapes',
    draw: (ctx, s) => {
      const spikes = 14;
      ctx.fillStyle = '#ffe14a';
      ctx.strokeStyle = '#111111';
      ctx.lineWidth = 14;
      ctx.beginPath();
      for (let i = 0; i < spikes * 2; i++) {
        const r = i % 2 === 0 ? s * 0.44 : s * 0.31;
        const a = (i * Math.PI) / spikes;
        const x = s / 2 + Math.cos(a) * r;
        const y = s / 2 + Math.sin(a) * r;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    },
  },
  {
    id: 'censor',
    name: 'Censor Bar',
    cat: 'Shapes',
    draw: (ctx, s) => {
      ctx.fillStyle = '#09090b';
      roundRect(ctx, 24, s * 0.33, s - 48, s * 0.34, 14);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.font = '900 66px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('CENSORED', s / 2, s / 2);
    },
  },
];

export async function addStickerToTimeline(def: StickerDef): Promise<string | null> {
  const st = getState();
  const assetName = `Sticker · ${def.name}.png`;
  const existing = st.project.assets.find((a) => a.name === assetName && a.kind === 'image' && runtime.has(a.id));
  if (existing) {
    return st.addClipFromAsset(existing.id, { overlay: true, at: st.time, patch: { name: def.name, scale: 0.34, animIn: 'pop', duration: 3 } });
  }
  const size = 512;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  def.draw(ctx, size);
  const blob = await new Promise<Blob | null>((r) => c.toBlob(r, 'image/png'));
  if (!blob) return null;
  const asset = await importFile(blob, assetName, true);
  if (!asset) return null;
  return getState().addClipFromAsset(asset.id, { overlay: true, at: getState().time, patch: { name: def.name, scale: 0.34, animIn: 'pop', duration: 3 } });
}
