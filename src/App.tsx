import { AnimatePresence, motion } from 'framer-motion';
import {
  AudioWaveform,
  ChevronDown,
  ChevronLeft,
  Copy,
  Crosshair,
  Film,
  Gauge,
  Palette,
  Scissors,
  SlidersHorizontal,
  Sparkles,
  SunMedium,
  Trash2,
  Type,
  Upload,
  Volume2,
  Wand2,
} from 'lucide-react';
import { useCallback, useEffect, useRef, useState, type ComponentType } from 'react';
import { ExportDialog } from './components/ExportDialog';
import { Inspector } from './components/Inspector';
import { LooksPanel } from './components/panels/EffectsPanels';
import { ScriptPanel } from './components/panels/ScriptPanel';
import { AudioHubPanel, EffectsHubPanel, MediaHubPanel, TextHubPanel } from './components/panels/StudioHubs';
import { TrackingPanel } from './components/panels/TrackingPanel';
import { Preview, Transport } from './components/Preview';
import { Timeline } from './components/Timeline';
import { TopBar } from './components/TopBar';
import { cx } from './components/ui';
import { installApi } from './lib/api';
import { engine } from './lib/engine';
import { importFiles } from './lib/media';
import { flushPersistence, initPersistence } from './lib/persist';
import { getState, projectDuration, useStore } from './lib/store';
import { trackState } from './lib/tracking/state';
import type { Clip, PanelId } from './types';

type PillarId = 'media' | 'beats' | 'text' | 'looks' | 'effects' | 'tracking';

const TABS: { id: PillarId; label: string; icon: ComponentType<{ size?: number; strokeWidth?: number }> }[] = [
  { id: 'media', label: 'Media', icon: Film },
  { id: 'beats', label: 'Audio', icon: AudioWaveform },
  { id: 'text', label: 'Text', icon: Type },
  { id: 'looks', label: 'Color', icon: Palette },
  { id: 'effects', label: 'Effects', icon: Sparkles },
  { id: 'tracking', label: 'Track', icon: Crosshair },
];

function pillarOf(id: PanelId): PillarId | null {
  switch (id) {
    case 'media':
    case 'overlay':
      return 'media';
    case 'beats':
    case 'voice':
      return 'beats';
    case 'text':
    case 'captions':
    case 'stickers':
      return 'text';
    case 'looks':
      return 'looks';
    case 'effects':
    case 'transitions':
      return 'effects';
    case 'tracking':
      return 'tracking';
    default:
      return null;
  }
}

type ClipEditBtn = {
  id: string;
  label: string;
  icon: ComponentType<{ size?: number; strokeWidth?: number }>;
  kind: 'inspector' | 'tracking' | 'split' | 'delete';
  danger?: boolean;
};

function clipEditButtons(clip: Clip): ClipEditBtn[] {
  const tail: ClipEditBtn[] = [
    { id: 'split', label: 'Split', icon: Scissors, kind: 'split' },
    { id: 'delete', label: 'Delete', icon: Trash2, kind: 'delete', danger: true },
  ];
  if (clip.type === 'text') {
    return [
      { id: 'main', label: 'Text', icon: Type, kind: 'inspector' },
      { id: 'transform', label: 'Layout', icon: SlidersHorizontal, kind: 'inspector' },
      { id: 'tracking', label: 'Track', icon: Crosshair, kind: 'tracking' },
      { id: 'animate', label: 'Animate', icon: Wand2, kind: 'inspector' },
      ...tail,
    ];
  }
  if (clip.type === 'audio') {
    return [
      { id: 'main', label: 'Audio', icon: Volume2, kind: 'inspector' },
      { id: 'speed', label: 'Speed', icon: Gauge, kind: 'inspector' },
      ...tail,
    ];
  }
  if (clip.type === 'adjustment') {
    return [
      { id: 'adjust', label: 'Adjust', icon: SunMedium, kind: 'inspector' },
      { id: 'fx', label: 'FX & Mask', icon: Sparkles, kind: 'inspector' },
      { id: 'animate', label: 'Fade', icon: Wand2, kind: 'inspector' },
      ...tail,
    ];
  }
  if (clip.type === 'image') {
    return [
      { id: 'main', label: 'Transform', icon: SlidersHorizontal, kind: 'inspector' },
      { id: 'tracking', label: 'Track', icon: Crosshair, kind: 'tracking' },
      { id: 'adjust', label: 'Adjust', icon: SunMedium, kind: 'inspector' },
      { id: 'fx', label: 'FX & Mask', icon: Sparkles, kind: 'inspector' },
      { id: 'animate', label: 'Animate', icon: Wand2, kind: 'inspector' },
      ...tail,
    ];
  }
  return [
    { id: 'main', label: 'Transform', icon: SlidersHorizontal, kind: 'inspector' },
    { id: 'speed', label: 'Speed', icon: Gauge, kind: 'inspector' },
    { id: 'tracking', label: 'Track', icon: Crosshair, kind: 'tracking' },
    { id: 'adjust', label: 'Adjust', icon: SunMedium, kind: 'inspector' },
    { id: 'fx', label: 'FX & Mask', icon: Sparkles, kind: 'inspector' },
    { id: 'audio', label: 'Audio', icon: Volume2, kind: 'inspector' },
    { id: 'animate', label: 'Animate', icon: Wand2, kind: 'inspector' },
    ...tail,
  ];
}

function useCompact() {
  const q = '(max-width: 860px)';
  const [c, setC] = useState(() => matchMedia(q).matches);
  useEffect(() => {
    const m = matchMedia(q);
    const on = () => setC(m.matches);
    m.addEventListener('change', on);
    return () => m.removeEventListener('change', on);
  }, []);
  return c;
}

function PanelBody({
  id,
  onImport,
  onImportOverlay,
  onImportAudio,
  onOpenPanel,
  onDone,
  inspectorTab,
  onInspectorTabChange,
}: {
  id: PanelId;
  onImport: () => void;
  onImportOverlay: () => void;
  onImportAudio: () => void;
  onOpenPanel: (p: Exclude<PanelId, null>) => void;
  onDone?: () => void;
  inspectorTab?: string;
  onInspectorTabChange?: (t: string) => void;
}) {
  switch (id) {
    case 'media':
    case 'overlay':
      return (
        <MediaHubPanel
          tab={id}
          onImport={onImport}
          onImportOverlay={onImportOverlay}
          onOpenPanel={onOpenPanel}
          onDone={onDone}
        />
      );
    case 'beats':
    case 'voice':
      return <AudioHubPanel tab={id} onImportAudio={onImportAudio} onOpenPanel={onOpenPanel} />;
    case 'text':
    case 'captions':
    case 'stickers':
      return <TextHubPanel tab={id} onOpenPanel={onOpenPanel} />;
    case 'effects':
    case 'transitions':
      return <EffectsHubPanel tab={id} onOpenPanel={onOpenPanel} />;
    case 'looks':
      return <LooksPanel />;
    case 'script':
      return <ScriptPanel onClose={onDone ?? (() => onOpenPanel('media'))} />;
    case 'tracking':
      return <TrackingPanel />;
    case 'inspector':
      return <Inspector tab={inspectorTab} onTabChange={onInspectorTabChange} />;
    default:
      return null;
  }
}

function Toasts() {
  const toasts = useStore((s) => s.toasts);
  return (
    <div className="pointer-events-none fixed inset-x-0 top-14 z-[90] flex flex-col items-center gap-1.5 px-3">
      <AnimatePresence>
        {toasts.map((t) => (
          <motion.div
            key={t.id}
            initial={{ opacity: 0, y: -8, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -6 }}
            role="status"
            className={cx('max-w-[92vw] rounded-xl border px-3.5 py-2 text-[12.5px] shadow-2xl sm:max-w-md', t.kind === 'error' ? 'border-danger/50 bg-[#2a1414] text-[#ffc9c9]' : t.kind === 'ok' ? 'border-ok/40 bg-[#14231a] text-[#c9f3d0]' : 'border-line-strong bg-raised text-fg')}
          >
            {t.msg}
          </motion.div>
        ))}
      </AnimatePresence>
    </div>
  );
}

function isTyping(e: KeyboardEvent) {
  const el = e.target as HTMLElement | null;
  if (!el) return false;
  const tag = el.tagName;
  return tag === 'TEXTAREA' || tag === 'SELECT' || el.isContentEditable || (tag === 'INPUT' && !['range', 'checkbox', 'color', 'button'].includes((el as HTMLInputElement).type));
}

export default function App() {
  const compact = useCompact();
  const loaded = useStore((s) => s.loaded);
  const panel = useStore((s) => s.panel);
  const exportOpen = useStore((s) => s.exportOpen);
  const selection = useStore((s) => s.selection);
  const selectedClip = useStore((s) => (s.selection.length === 1 ? s.project.clips.find((c) => c.id === s.selection[0]) : undefined));
  const hasSelection = selection.length > 0;
  const [sheet, setSheet] = useState<PanelId>(null);

  useEffect(() => {
    if (!compact) return;
    return useStore.subscribe((s, prev) => {
      if (s.panelTick !== prev.panelTick) setSheet(s.panel);
    });
  }, [compact]);
  const [inspectorTab, setInspectorTab] = useState('main');
  const [dragging, setDragging] = useState(false);
  const [tlH, setTlH] = useState(() => Math.round(Math.min(360, Math.max(240, window.innerHeight * 0.36))));
  const fileInput = useRef<HTMLInputElement>(null);
  const importTarget = useRef<{ mode: 'media' | 'overlay' | 'video' | 'audio'; trackId?: string } | null>(null);
  const dragDepth = useRef(0);
  const openImport = useCallback((target?: { mode: 'media' | 'overlay' | 'video' | 'audio'; trackId?: string }) => {
    importTarget.current = target ?? null;
    const inp = fileInput.current;
    if (!inp) return;
    inp.accept =
      target?.mode === 'overlay' || target?.mode === 'video'
        ? 'video/*,image/*,.mkv,.mov,.3gp,.avi,.ts'
        : target?.mode === 'audio'
          ? 'audio/*,video/*,.mp3,.wav,.wave,.m4a,.m4b,.m4r,.aac,.flac,.ogg,.oga,.opus,.weba,.wma,.amr,.awb,.3gp,.3ga,.aif,.aiff,.mka,.caf,.mp2,.mkv,.mov,.mp4,.webm'
          : 'video/*,audio/*,image/*,.mkv,.mov,.m4a,.m4b,.flac,.aac,.ogg,.oga,.opus,.weba,.wma,.amr,.3gp,.aif,.aiff,.mka,.caf';
    inp.click();
  }, []);
  const onImport = useCallback(() => openImport(), [openImport]);
  const onImportOverlay = useCallback((trackId?: string) => openImport({ mode: 'overlay', trackId }), [openImport]);
  const onImportAudio = useCallback(() => openImport({ mode: 'audio' }), [openImport]);

  const takeFiles = useCallback(async (files: FileList | File[]) => {
    const target = importTarget.current;
    importTarget.current = null;
    if (target) {
      const added = await importFiles([...files], false);
      let cursor = getState().time;
      let count = 0;
      for (const a of added) {
        if (target.mode === 'overlay') {
          if (a.kind === 'audio') {
            getState().addClipFromAsset(a.id, { at: cursor });
          } else {
            getState().addClipFromAsset(a.id, { overlay: true, trackId: target.trackId, at: cursor });
            cursor += a.kind === 'image' ? 4 : a.duration;
          }
          count++;
        } else if (target.mode === 'video') {
          getState().addClipFromAsset(a.id, { trackId: target.trackId });
          count++;
        } else if (target.mode === 'audio') {
          if (a.kind === 'image') continue;
          getState().addClipFromAsset(a.id, { trackId: target.trackId, at: cursor, patch: a.kind === 'video' ? { type: 'audio' } : undefined });
          cursor += a.duration;
          count++;
        }
      }
      if (count) {
        setSheet(null);
        getState().toast(target.mode === 'overlay' ? `Added ${count} overlay${count > 1 ? 's' : ''} at playhead` : `Added ${count} clip${count > 1 ? 's' : ''}`, 'ok');
      }
      return;
    }
    const empty = getState().project.clips.length === 0;
    const added = await importFiles([...files], empty);
    if (added.length && !empty) getState().toast(`Imported ${added.length} file${added.length > 1 ? 's' : ''} — tap one in Media or Overlay to add it`, 'ok');
  }, []);

  const [updateReady, setUpdateReady] = useState(false);

  const reloadToLatest = useCallback(async () => {
    setUpdateReady(false);
    await flushPersistence();
    if ('serviceWorker' in navigator) {
      try {
        const reg = await navigator.serviceWorker.getRegistration();
        reg?.waiting?.postMessage({ type: 'SKIP_WAITING' });
      } catch {
        /* ignore */
      }
    }
    location.reload();
  }, []);

  useEffect(() => {
    installApi();
    void initPersistence();
    const cap = (window as { Capacitor?: { isNativePlatform?: () => boolean } }).Capacitor;
    if (!('serviceWorker' in navigator) || !import.meta.env.PROD || cap?.isNativePlatform?.()) return;

    let controlled = !!navigator.serviceWorker.controller;
    let regRef: ServiceWorkerRegistration | null = null;
    let disposed = false;
    let reloadTimer: number | null = null;
    let lastVersionCheck = 0;

    const tryAutoReload = async (reason: 'update' | 'isolate') => {
      if (disposed) return;
      const st = getState();
      const trackingBusy = trackState().phase !== 'idle';
      if (st.past.length > 0 || st.future.length > 0 || st.jobs.length > 0 || trackingBusy) {
        if (reason === 'update') setUpdateReady(true);
        return;
      }
      try {
        const prev = Number(sessionStorage.getItem('offcut_sw_reloaded') || '0');
        if (Date.now() - prev < 15_000) return;
        sessionStorage.setItem('offcut_sw_reloaded', String(Date.now()));
      } catch {
        /* ignore sessionStorage errors */
      }
      await flushPersistence();
      if (!disposed) location.reload();
    };

    const onControllerChange = () => {
      const wasControlled = controlled;
      controlled = true;
      if (!wasControlled) {
        // Activate COOP/COEP isolation on the first top-level load so multi-threaded WASM works immediately.
        if (window.self === window.top && !self.crossOriginIsolated) {
          void tryAutoReload('isolate');
        }
        return;
      }
      void tryAutoReload('update');
    };
    navigator.serviceWorker.addEventListener('controllerchange', onControllerChange);

    const checkForBuildMismatch = async () => {
      const now = Date.now();
      if (now - lastVersionCheck < 8_000) return;
      lastVersionCheck = now;
      try {
        void regRef?.update().catch(() => undefined);
        if (regRef?.waiting && navigator.serviceWorker.controller) {
          regRef.waiting.postMessage({ type: 'SKIP_WAITING' });
        }
        const res = await fetch('/precache.json', { cache: 'no-store' });
        if (!res.ok) return;
        const data = (await res.json()) as { buildId?: string };
        const liveId = typeof data?.buildId === 'string' ? data.buildId : '';
        if (liveId && typeof __OFFCUT_BUILD__ === 'string' && __OFFCUT_BUILD__ !== 'dev' && liveId !== __OFFCUT_BUILD__) {
          await regRef?.update().catch(() => undefined);
          if (regRef?.waiting) {
            regRef.waiting.postMessage({ type: 'SKIP_WAITING' });
          } else if (reloadTimer === null) {
            reloadTimer = window.setTimeout(() => {
              reloadTimer = null;
              void tryAutoReload('update');
            }, 2200);
          }
        }
      } catch {
        /* offline or transient error */
      }
    };

    const onVisible = () => {
      if (document.visibilityState === 'visible') void checkForBuildMismatch();
    };
    document.addEventListener('visibilitychange', onVisible);

    navigator.serviceWorker
      .register('/sw.js', { updateViaCache: 'none' })
      .then((reg) => {
        regRef = reg;
        if (reg.waiting && navigator.serviceWorker.controller) {
          reg.waiting.postMessage({ type: 'SKIP_WAITING' });
        }
        reg.addEventListener('updatefound', () => {
          const worker = reg.installing;
          if (!worker) return;
          worker.addEventListener('statechange', () => {
            if (worker.state === 'installed' && navigator.serviceWorker.controller) {
              worker.postMessage({ type: 'SKIP_WAITING' });
            }
          });
        });
        return reg.update();
      })
      .then(() => checkForBuildMismatch())
      .catch(() => undefined);

    return () => {
      disposed = true;
      if (reloadTimer !== null) clearTimeout(reloadTimer);
      navigator.serviceWorker.removeEventListener('controllerchange', onControllerChange);
      document.removeEventListener('visibilitychange', onVisible);
    };
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTyping(e)) {
        if (e.key === 'Escape') (e.target as HTMLElement).blur();
        return;
      }
      const st = getState();
      if (st.exportOpen) {
        return;
      }
      const mod = e.metaKey || e.ctrlKey;
      const fps = st.project.fps;
      const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
      let handled = true;
      if (k === ' ') engine.toggle();
      else if (mod && k === 'z') {
        if (e.shiftKey) st.redo();
        else st.undo();
      } else if (mod && k === 'y') st.redo();
      else if (mod && k === 'b') st.splitAtPlayhead();
      else if (mod && k === 'd') st.duplicateSelected();
      else if (mod && k === 'c') st.copy();
      else if (mod && k === 'v') st.paste();
      else if (mod && k === 'a') st.select(st.project.clips.map((c) => c.id));
      else if (mod && k === 'e') useStore.setState({ exportOpen: true });
      else if (mod) handled = false;
      else if (k === 's') st.splitAtPlayhead();
      else if (k === 'q') st.trimToPlayhead('start');
      else if (k === 'w') st.trimToPlayhead('end');
      else if (k === 'Delete' || k === 'Backspace') st.removeClips(st.selection, e.shiftKey);
      else if (k === 'ArrowLeft' || k === 'ArrowRight') {
        engine.pause();
        const dir = k === 'ArrowLeft' ? -1 : 1;
        engine.seek(e.shiftKey ? st.time + dir : Math.round(st.time * fps + dir) / fps);
      } else if (k === 'Home') engine.seek(0);
      else if (k === 'End') engine.seek(projectDuration(st.project));
      else if (k === '=' || k === '+') st.setZoom(st.zoom * 1.3);
      else if (k === '-' || k === '_') st.setZoom(st.zoom / 1.3);
      else if (k === 'Escape') st.select([]);
      else if (k === '?') window.dispatchEvent(new Event('offcut:shortcuts'));
      else handled = false;
      if (handled) e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const startResize = (e: React.PointerEvent) => {
    const y0 = e.clientY;
    const h0 = tlH;
    const el = e.currentTarget as HTMLElement;
    el.setPointerCapture(e.pointerId);
    const move = (ev: PointerEvent) => setTlH(Math.round(Math.min(window.innerHeight * 0.7, Math.max(150, h0 + (y0 - ev.clientY)))));
    const up = () => {
      el.removeEventListener('pointermove', move);
      el.removeEventListener('pointerup', up);
      el.removeEventListener('pointercancel', up);
    };
    el.addEventListener('pointermove', move);
    el.addEventListener('pointerup', up);
    el.addEventListener('pointercancel', up);
  };

  const desktopPanel = panel && panel !== 'inspector' ? panel : 'media';
  const activePillar = pillarOf(desktopPanel);
  const activeSheet = !hasSelection && sheet === 'inspector' ? null : sheet;
  const activeSheetPillar = pillarOf(activeSheet);

  return (
    <div
      className="flex h-dvh flex-col overflow-hidden bg-ink text-fg"
      onDragEnter={(e) => {
        if (!e.dataTransfer.types.includes('Files')) return;
        dragDepth.current++;
        setDragging(true);
      }}
      onDragLeave={() => {
        dragDepth.current = Math.max(0, dragDepth.current - 1);
        if (!dragDepth.current) setDragging(false);
      }}
      onDragOver={(e) => {
        if (e.dataTransfer.types.includes('Files')) e.preventDefault();
      }}
      onDrop={(e) => {
        dragDepth.current = 0;
        setDragging(false);
        if (!e.dataTransfer.files.length) return;
        e.preventDefault();
        void takeFiles(e.dataTransfer.files);
      }}
    >
      <TopBar compact={compact} />

      {compact ? (
        <>
          <div className="flex min-h-0 flex-[0_0_41%] flex-col">
            <Preview onImport={onImport} />
            <Transport compact />
          </div>
          <div className="min-h-0 flex-1 border-t border-line">
            <Timeline compact onImport={onImport} onQuickImport={openImport} />
          </div>
          <nav className="scroll-thin flex shrink-0 items-stretch gap-0.5 overflow-x-auto border-t border-line bg-panel px-1 pb-[env(safe-area-inset-bottom)]" aria-label={hasSelection ? 'Layer tools' : 'Tools'}>
            {selectedClip ? (
              <>
                <button
                  type="button"
                  aria-label="Back to tools"
                  onClick={() => {
                    getState().select([]);
                    setSheet(null);
                  }}
                  className="flex min-w-[44px] shrink-0 flex-col items-center justify-center gap-0.5 border-r border-line pr-1 py-2 text-[10px] text-muted active:text-fg"
                >
                  <ChevronLeft size={19} />
                  Back
                </button>
                {clipEditButtons(selectedClip).map((b) => {
                  const active = (b.kind === 'inspector' && activeSheet === 'inspector' && inspectorTab === b.id) || (b.kind === 'tracking' && activeSheet === 'tracking');
                  return (
                    <button
                      key={b.id}
                      type="button"
                      onClick={() => {
                        if (b.kind === 'split') {
                          getState().splitAtPlayhead();
                        } else if (b.kind === 'delete') {
                          getState().removeClips([selectedClip.id]);
                          setSheet(null);
                        } else if (b.kind === 'tracking') {
                          setSheet('tracking');
                        } else {
                          setInspectorTab(b.id);
                          setSheet('inspector');
                        }
                      }}
                      className={cx(
                        'flex min-w-[58px] flex-1 shrink-0 flex-col items-center gap-0.5 py-2 text-[10px]',
                        b.danger ? 'text-danger active:opacity-80' : active ? 'text-accent' : 'text-muted active:text-fg',
                      )}
                    >
                      <b.icon size={19} />
                      {b.label}
                    </button>
                  );
                })}
              </>
            ) : hasSelection ? (
              <>
                <button
                  type="button"
                  aria-label="Back to tools"
                  onClick={() => {
                    getState().select([]);
                    setSheet(null);
                  }}
                  className="flex min-w-[44px] shrink-0 flex-col items-center justify-center gap-0.5 border-r border-line pr-1 py-2 text-[10px] text-muted active:text-fg"
                >
                  <ChevronLeft size={19} />
                  Back
                </button>
                <button type="button" onClick={() => getState().duplicateSelected()} className="flex min-w-[64px] flex-1 flex-col items-center gap-0.5 py-2 text-[10px] text-muted active:text-fg">
                  <Copy size={19} />
                  Duplicate
                </button>
                <button type="button" onClick={() => setSheet('inspector')} className={cx('flex min-w-[64px] flex-1 flex-col items-center gap-0.5 py-2 text-[10px]', activeSheet === 'inspector' ? 'text-accent' : 'text-muted active:text-fg')}>
                  <SlidersHorizontal size={19} />
                  Batch FX
                </button>
                <button
                  type="button"
                  onClick={() => {
                    getState().removeClips(selection);
                    setSheet(null);
                  }}
                  className="flex min-w-[64px] flex-1 flex-col items-center gap-0.5 py-2 text-[10px] text-danger active:opacity-80"
                >
                  <Trash2 size={19} />
                  Delete
                </button>
              </>
            ) : (
              TABS.map((t) => (
                <button key={t.id} type="button" onClick={() => setSheet(t.id)} className={cx('flex min-w-[56px] flex-1 shrink-0 flex-col items-center gap-0.5 py-2 text-[10px] font-medium', activeSheetPillar === t.id ? 'text-accent' : 'text-muted active:text-fg')}>
                  <t.icon size={19} />
                  {t.label}
                </button>
              ))
            )}
          </nav>
          <AnimatePresence>
            {activeSheet && (
              <motion.div
                key="sheet"
                initial={{ y: '100%' }}
                animate={{ y: 0 }}
                exit={{ y: '100%' }}
                transition={{ type: 'spring', stiffness: 420, damping: 40 }}
                className="fixed inset-x-0 bottom-0 z-50 flex h-[57dvh] flex-col overflow-hidden rounded-t-2xl border-t border-line-strong bg-panel pb-[env(safe-area-inset-bottom)] shadow-[0_-20px_60px_rgba(0,0,0,0.6)]"
              >
                <button type="button" aria-label="Close panel" onClick={() => setSheet(null)} className="flex h-7 w-full shrink-0 items-center justify-center text-faint">
                  <ChevronDown size={18} />
                </button>
                <div className="min-h-0 flex-1">
                  <PanelBody
                    id={activeSheet}
                    onImport={onImport}
                    onImportOverlay={() => onImportOverlay()}
                    onImportAudio={onImportAudio}
                    onOpenPanel={(p) => setSheet(p)}
                    onDone={() => setSheet(null)}
                    inspectorTab={inspectorTab}
                    onInspectorTabChange={setInspectorTab}
                  />
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </>
      ) : (
        <>
          <div className="flex min-h-0 flex-1">
            <nav className="scroll-thin flex w-[68px] shrink-0 flex-col items-center gap-1 overflow-y-auto border-r border-line bg-panel py-2.5" aria-label="Tools">
              {TABS.map((t) => {
                const active = activePillar === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => getState().setPanel(t.id)}
                    className={cx('relative flex w-[56px] flex-col items-center gap-1 rounded-xl py-2.5 text-[10.5px] font-medium transition-colors', active ? 'bg-hover text-fg' : 'text-muted hover:bg-raised hover:text-fg')}
                  >
                    {active && <span className="absolute -left-[6px] top-3 h-5 w-[3px] rounded-r bg-accent" />}
                    <t.icon size={18} strokeWidth={active ? 2.1 : 1.75} />
                    {t.label}
                  </button>
                );
              })}
            </nav>
            <aside className="w-[296px] shrink-0 border-r border-line bg-panel xl:w-[322px]">
              <PanelBody id={desktopPanel} onImport={onImport} onImportOverlay={() => onImportOverlay()} onImportAudio={onImportAudio} onOpenPanel={(p) => getState().setPanel(p)} />
            </aside>
            <main className="flex min-w-0 flex-1 flex-col">
              <Preview onImport={onImport} />
              <Transport compact={false} />
            </main>
            <aside className="w-[288px] shrink-0 border-l border-line bg-panel xl:w-[316px]">
              <Inspector />
            </aside>
          </div>
          <div className="relative shrink-0 border-t border-line" style={{ height: tlH }}>
            <div onPointerDown={startResize} className="absolute inset-x-0 -top-1 z-30 h-2 cursor-row-resize hover:bg-accent/40" style={{ touchAction: 'none' }} aria-hidden />
            <Timeline compact={false} onImport={onImport} onQuickImport={openImport} />
          </div>
        </>
      )}

      <input
        ref={fileInput}
        type="file"
        multiple
        hidden
        accept="video/*,audio/*,image/*,.mp3,.wav,.mkv,.mov,.m4a,.m4b,.flac,.aac,.ogg,.oga,.opus,.weba,.wma,.amr,.3gp,.aif,.aiff,.mka,.caf"
        onChange={(e) => {
          const files = e.target.files ? [...e.target.files] : [];
          e.target.value = '';
          if (files.length) void takeFiles(files);
        }}
      />

      {dragging && (
        <div className="pointer-events-none fixed inset-0 z-[70] flex items-center justify-center bg-ink/80 backdrop-blur-sm">
          <div className="flex flex-col items-center gap-3 rounded-3xl border-2 border-dashed border-accent px-12 py-10 text-center">
            <span className="flex h-14 w-14 items-center justify-center rounded-2xl bg-accent text-accent-ink">
              <Upload size={26} />
            </span>
            <span className="text-[18px] font-semibold tracking-tight">Drop to import</span>
            <span className="text-[12.5px] text-muted">Files are opened locally — they never leave this device.</span>
          </div>
        </div>
      )}
      {exportOpen && <ExportDialog />}
      {updateReady && (
        <div className="fixed bottom-16 right-3 z-[85] flex items-center gap-2.5 rounded-xl border border-accent/50 bg-raised px-3 py-2 text-[12px] text-fg shadow-2xl">
          <span>A newer version of Offcut is ready</span>
          <button
            type="button"
            onClick={() => void reloadToLatest()}
            className="rounded-md bg-accent px-2.5 py-1 text-[11.5px] font-medium text-accent-ink hover:opacity-90"
          >
            Reload
          </button>
        </div>
      )}
      <Toasts />
      {!loaded && <div className="fixed inset-0 z-[100] bg-ink" />}
    </div>
  );
}
