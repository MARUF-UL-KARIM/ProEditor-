import { Plus, Trash2, Upload } from 'lucide-react';
import { useRef } from 'react';
import { DEFAULT_STYLE, TEXT_PRESETS, type TextPreset } from '../../lib/defaults';
import { removeCustomFont, uploadCustomFonts, useCustomFonts } from '../../lib/fonts';
import { getState, useStore } from '../../lib/store';
import { rgba } from '../../lib/util';
import { Btn, PanelHeader } from '../ui';

function addPreset(p: TextPreset | null) {
  const st = getState();
  const k = Math.min(st.project.width, st.project.height) / 1080;
  const style = { ...DEFAULT_STYLE, ...(p?.style ?? {}) };
  style.fontSize = Math.round(style.fontSize * k);
  st.addTextClip({ text: p ? p.sample : 'Your text', name: p?.name ?? 'Text', style, ...(p?.clip ?? {}) });
}

function addWithFont(family: string, label: string) {
  const st = getState();
  const k = Math.min(st.project.width, st.project.height) / 1080;
  const style = { ...DEFAULT_STYLE, fontFamily: family, weight: 400, fontSize: Math.round(112 * k) };
  st.addTextClip({ text: 'আপনার লেখা', name: label, style });
}

export function TextPanel({ embedded }: { embedded?: boolean } = {}) {
  useStore((s) => s.project.width);
  const customFonts = useCustomFonts();
  const fontFile = useRef<HTMLInputElement>(null);

  const actionBtns = (
    <div className="flex shrink-0 items-center gap-1.5">
      <Btn size="sm" onClick={() => fontFile.current?.click()} title="Upload .ttf, .otf, .woff or .woff2 font">
        <Upload size={12} /> Font
      </Btn>
      <Btn variant="primary" size="sm" onClick={() => addPreset(null)}>
        <Plus size={13} /> Add text
      </Btn>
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
          getState().toast(`Loaded font “${added[0].label}”`, 'ok');
        }}
      />
    </div>
  );

  return (
    <div className="flex h-full min-h-0 flex-col">
      {embedded ? (
        <div className="flex shrink-0 items-center justify-between gap-2 px-3 pb-2">
          <span className="text-[11px] text-muted">Tap a style to add at playhead</span>
          {actionBtns}
        </div>
      ) : (
        <PanelHeader title="Text" sub="Added at the playhead. Drag it on the preview to place it." right={actionBtns} />
      )}
      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto overscroll-contain px-3 pb-4">
        {customFonts.length > 0 && (
          <div className="mb-3 space-y-1.5">
            <div className="text-[10.5px] font-semibold uppercase tracking-[0.08em] text-muted">Uploaded fonts</div>
            <div className="flex flex-wrap gap-1.5">
              {customFonts.map((f) => (
                <div key={f.id} className="inline-flex items-center overflow-hidden rounded-lg border border-line bg-raised">
                  <button
                    type="button"
                    onClick={() => addWithFont(f.family, f.label)}
                    className="px-2.5 py-1.5 text-[12px] text-fg hover:bg-hover"
                    style={{ fontFamily: `"${f.family}"` }}
                  >
                    {f.label}
                  </button>
                  <button
                    type="button"
                    aria-label={`Delete ${f.label}`}
                    onClick={async () => {
                      await removeCustomFont(f.id);
                      getState().toast(`Removed ${f.label}`, 'info');
                    }}
                    className="border-l border-line px-1.5 py-1.5 text-faint hover:bg-hover hover:text-danger"
                  >
                    <Trash2 size={11} />
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}
        <div className="grid grid-cols-2 gap-2">
          {TEXT_PRESETS.map((p) => {
            const s = { ...DEFAULT_STYLE, ...p.style };
            const size = Math.max(13, Math.min(26, s.fontSize / 6.2));
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => addPreset(p)}
                className="group flex aspect-[4/3] flex-col overflow-hidden rounded-xl bg-[#1f211d] text-left shadow-[inset_0_0_0_1px_var(--color-line)] transition-shadow hover:shadow-[inset_0_0_0_1px_var(--color-accent)]"
              >
                <span className="flex min-h-0 flex-1 items-center justify-center overflow-hidden bg-[radial-gradient(circle_at_30%_20%,#3b4a44,#191b18_70%)] px-2">
                  <span
                    className="max-w-full text-center leading-tight"
                    style={{
                      fontFamily: `"${s.fontFamily}"`,
                      fontWeight: s.weight,
                      fontStyle: s.italic ? 'italic' : 'normal',
                      fontSize: size,
                      color: s.color,
                      letterSpacing: s.letterSpacing / 6,
                      textTransform: s.uppercase ? 'uppercase' : 'none',
                      WebkitTextStroke: s.strokeWidth ? `${Math.max(1, s.strokeWidth / 7)}px ${s.strokeColor}` : undefined,
                      paintOrder: 'stroke fill',
                      background: s.bgOpacity > 0 ? rgba(s.bgColor, s.bgOpacity) : undefined,
                      padding: s.bgOpacity > 0 ? '3px 7px' : undefined,
                      borderRadius: 5,
                      textShadow: s.shadowBlur || s.shadowY ? `0 ${s.shadowY / 4}px ${s.shadowBlur / 3}px ${rgba(s.shadowColor, 0.8)}` : undefined,
                      transform: p.clip?.rotation ? `rotate(${p.clip.rotation}deg)` : undefined,
                    }}
                  >
                    {p.sample}
                  </span>
                </span>
                <span className="flex items-center justify-between px-2 py-1.5 text-[11.5px] text-muted group-hover:text-fg">
                  {p.name}
                  <Plus size={12} />
                </span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
