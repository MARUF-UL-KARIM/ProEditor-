import { useMemo, useState } from 'react';
import { addStickerToTimeline, STICKERS, type StickerDef } from '../../lib/stickers';
import { getState } from '../../lib/store';
import { cx, PanelHeader } from '../ui';

const CATS = ['All', 'Callouts', 'Arrows', 'Badges', 'Shapes'] as const;

function StickerThumb({ def }: { def: StickerDef }) {
  const src = useMemo(() => {
    const c = document.createElement('canvas');
    c.width = 160;
    c.height = 160;
    const ctx = c.getContext('2d')!;
    ctx.scale(160 / 512, 160 / 512);
    def.draw(ctx, 512);
    return c.toDataURL('image/png');
  }, [def]);
  return <img src={src} alt={def.name} draggable={false} className="h-14 w-14 object-contain" />;
}

export function StickersPanel({ embedded }: { embedded?: boolean } = {}) {
  const [cat, setCat] = useState<(typeof CATS)[number]>('All');
  const [busyId, setBusyId] = useState<string | null>(null);
  const items = cat === 'All' ? STICKERS : STICKERS.filter((s) => s.cat === cat);
  return (
    <div className="flex h-full min-h-0 flex-col">
      {!embedded && <PanelHeader title="Stickers & Shapes" sub="Tap any badge, arrow or frame to drop it onto an overlay track." />}
      <div className="scroll-thin mb-2 flex shrink-0 gap-1 overflow-x-auto px-3 pb-1">
        {CATS.map((c) => (
          <button
            key={c}
            type="button"
            onClick={() => setCat(c)}
            className={cx('shrink-0 rounded-lg px-2.5 py-1 text-[11.5px]', cat === c ? 'bg-accent font-medium text-accent-ink' : 'bg-raised text-muted hover:text-fg')}
          >
            {c}
          </button>
        ))}
      </div>
      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto overscroll-contain px-3 pb-4">
        <div className="grid grid-cols-3 gap-2">
          {items.map((def) => (
            <button
              key={def.id}
              type="button"
              disabled={busyId === def.id}
              onClick={async () => {
                setBusyId(def.id);
                try {
                  const id = await addStickerToTimeline(def);
                  if (id) getState().toast(`Added “${def.name}” overlay`, 'ok');
                } finally {
                  setBusyId(null);
                }
              }}
              className="group flex aspect-square flex-col items-center justify-center gap-1 rounded-xl bg-raised p-1.5 shadow-[inset_0_0_0_1px_var(--color-line)] transition-shadow hover:shadow-[inset_0_0_0_1px_var(--color-line-strong)] disabled:opacity-50"
            >
              <StickerThumb def={def} />
              <span className="max-w-full truncate text-[10.5px] text-muted group-hover:text-fg">{def.name}</span>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
