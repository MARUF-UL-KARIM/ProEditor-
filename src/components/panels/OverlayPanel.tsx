import { Film, Image as ImageIcon, Layers, Plus, Sticker, Type, Upload } from 'lucide-react';
import { addColorMatte } from '../../lib/actions';
import { runtime } from '../../lib/runtime';
import { getState, useStore } from '../../lib/store';
import { formatClock } from '../../lib/util';
import type { PanelId } from '../../types';
import { Btn, cx, PanelHeader } from '../ui';

const MATTE_SWATCHES = ['#000000', '#ffffff', '#1d4ed8', '#dc2626', '#16a34a'];

export function OverlayPanel({
  onImportOverlay,
  onOpenPanel,
  onDone,
  embedded,
}: {
  onImportOverlay: () => void;
  onOpenPanel: (p: Exclude<PanelId, null>) => void;
  onDone?: () => void;
  embedded?: boolean;
}) {
  const assets = useStore((s) => s.project.assets.filter((a) => a.kind !== 'audio'));
  const tick = useStore((s) => s.mediaTick);

  const addOverlayAsset = (assetId: string) => {
    const id = getState().addClipFromAsset(assetId, { overlay: true });
    if (id) {
      getState().toast('Added overlay at playhead — drag or resize on preview', 'ok');
      onDone?.();
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-col">
      {!embedded && (
        <PanelHeader
          title="Overlay"
          sub="Layer another video, image or text over your main clip."
          right={
            <Btn variant="primary" size="sm" onClick={onImportOverlay}>
              <Upload size={13} /> Add Media
            </Btn>
          }
        />
      )}
      <div className="mb-2.5 grid shrink-0 grid-cols-3 gap-1.5 px-3">
        <button
          type="button"
          onClick={onImportOverlay}
          className="flex flex-col items-center justify-center gap-1 rounded-xl bg-accent/15 px-2 py-2.5 text-[11px] font-semibold text-accent shadow-[inset_0_0_0_1px_rgba(255,255,255,0.08)] transition-colors hover:bg-accent/25 active:scale-[0.98]"
        >
          <Layers size={16} />
          <span>Video / Photo</span>
        </button>
        <button
          type="button"
          onClick={() => {
            getState().addTextClip();
            getState().toast('Added text overlay at playhead', 'ok');
            onDone?.();
          }}
          className="flex flex-col items-center justify-center gap-1 rounded-xl bg-raised px-2 py-2.5 text-[11px] font-medium text-fg shadow-[inset_0_0_0_1px_var(--color-line)] transition-colors hover:bg-hover active:scale-[0.98]"
        >
          <Type size={16} />
          <span>Text Overlay</span>
        </button>
        <button
          type="button"
          onClick={() => onOpenPanel('stickers')}
          className="flex flex-col items-center justify-center gap-1 rounded-xl bg-raised px-2 py-2.5 text-[11px] font-medium text-fg shadow-[inset_0_0_0_1px_var(--color-line)] transition-colors hover:bg-hover active:scale-[0.98]"
        >
          <Sticker size={16} />
          <span>Stickers</span>
        </button>
      </div>

      <div className="mb-2 flex shrink-0 items-center justify-between gap-2 px-3">
        <span className="text-[11px] font-medium text-muted">Color Overlay Matte</span>
        <div className="flex items-center gap-1.5">
          {MATTE_SWATCHES.map((col) => (
            <button
              key={col}
              type="button"
              aria-label={`Add ${col} overlay matte`}
              className="h-4 w-4 rounded-full border border-line-strong transition-transform active:scale-90"
              style={{ background: col }}
              onClick={() => {
                void addColorMatte(col, 'Overlay Matte', true).then(() => onDone?.());
              }}
            />
          ))}
        </div>
      </div>

      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto overscroll-contain px-3 pb-4">
        <div className="mb-1.5 text-[11px] font-medium text-muted">Tap project media to layer over Main</div>
        {assets.length === 0 ? (
          <button
            type="button"
            onClick={onImportOverlay}
            className="flex w-full flex-col items-center gap-2 rounded-2xl border border-dashed border-line-strong px-4 py-7 text-center transition-colors hover:border-accent"
          >
            <span className="flex h-10 w-10 items-center justify-center rounded-2xl bg-accent/15 text-accent">
              <Plus size={18} />
            </span>
            <span className="text-[13px] font-medium text-fg">Import Video or Image Overlay</span>
            <span className="text-[11px] leading-snug text-muted">Placed directly on an Overlay track above your main video</span>
          </button>
        ) : (
          <div className="grid grid-cols-2 gap-2">
            {assets.map((asset) => {
              const missing = tick >= 0 && !runtime.has(asset.id);
              const Icon = asset.kind === 'video' ? Film : ImageIcon;
              return (
                <button
                  key={asset.id}
                  type="button"
                  disabled={missing}
                  onClick={() => addOverlayAsset(asset.id)}
                  className={cx(
                    'group relative overflow-hidden rounded-xl bg-raised text-left shadow-[inset_0_0_0_1px_var(--color-line)] transition-shadow hover:shadow-[inset_0_0_0_1px_var(--color-accent)]',
                    missing && 'opacity-50',
                  )}
                >
                  <div className="relative aspect-[4/3] w-full overflow-hidden bg-ink">
                    {asset.thumb && <img src={asset.thumb} alt="" draggable={false} className="h-full w-full object-cover" />}
                    <span className="absolute bottom-1 left-1 flex items-center gap-1 rounded-md bg-black/70 px-1.5 py-0.5 font-mono text-[10px] text-white">
                      <Icon size={10} /> {asset.kind === 'image' ? `${asset.width}×${asset.height}` : formatClock(asset.duration)}
                    </span>
                    <span className="absolute bottom-1 right-1 flex h-7 items-center gap-0.5 rounded-full bg-accent px-2 text-[10.5px] font-semibold text-accent-ink shadow-lg">
                      <Plus size={13} strokeWidth={2.5} /> Overlay
                    </span>
                  </div>
                  <div className="truncate px-2 py-1.5 text-[11.5px] text-fg">{asset.name}</div>
                </button>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
