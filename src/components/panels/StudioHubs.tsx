import { Upload } from 'lucide-react';
import { getState } from '../../lib/store';
import type { PanelId } from '../../types';
import { Btn, PanelHeader, Segmented } from '../ui';
import { BeatsSilencePanel } from './BeatsSilencePanel';
import { CaptionsPanel } from './CaptionsPanel';
import { EffectsPanel, TransitionsPanel } from './EffectsPanels';
import { MediaPanel } from './MediaPanel';
import { OverlayPanel } from './OverlayPanel';
import { StickersPanel } from './StickersPanel';
import { TextPanel } from './TextPanel';
import { VoicePanel } from './VoicePanel';

export function MediaHubPanel({
  tab,
  onImport,
  onImportOverlay,
  onOpenPanel,
  onDone,
}: {
  tab: 'media' | 'overlay';
  onImport: () => void;
  onImportOverlay: () => void;
  onOpenPanel: (p: Exclude<PanelId, null>) => void;
  onDone?: () => void;
}) {
  return (
    <div className="flex h-full min-h-0 flex-col">
      <PanelHeader
        title="Media"
        sub={tab === 'media' ? 'Import video, audio or photos locally.' : 'Layer media, text or mattes over main clip.'}
        right={
          <Btn variant="primary" size="sm" onClick={tab === 'media' ? onImport : onImportOverlay}>
            <Upload size={13} /> Import
          </Btn>
        }
      />
      <div className="shrink-0 px-3 pb-2.5">
        <Segmented
          value={tab}
          onChange={(v) => onOpenPanel(v)}
          options={[
            { value: 'media', label: 'Library' },
            { value: 'overlay', label: 'Overlay & PiP' },
          ]}
        />
      </div>
      <div className="min-h-0 flex-1">
        {tab === 'media' ? (
          <MediaPanel onImport={onImport} embedded />
        ) : (
          <OverlayPanel onImportOverlay={onImportOverlay} onOpenPanel={onOpenPanel} onDone={onDone} embedded />
        )}
      </div>
    </div>
  );
}

export function AudioHubPanel({
  tab,
  onImportAudio,
  onOpenPanel,
}: {
  tab: 'beats' | 'voice';
  onImportAudio?: () => void;
  onOpenPanel: (p: Exclude<PanelId, null>) => void;
}) {
  return (
    <div className="flex h-full min-h-0 flex-col">
      <PanelHeader
        title="Audio Studio"
        sub={tab === 'beats' ? 'Auto beat-sync cuts & silence removal.' : 'Record voiceover or generate local speech.'}
        right={
          onImportAudio ? (
            <Btn size="sm" onClick={onImportAudio}>
              <Upload size={12} /> Add Audio
            </Btn>
          ) : undefined
        }
      />
      <div className="shrink-0 px-3 pb-2.5">
        <Segmented
          value={tab}
          onChange={(v) => onOpenPanel(v)}
          options={[
            { value: 'beats', label: 'Beats & Silence' },
            { value: 'voice', label: 'Voice & TTS' },
          ]}
        />
      </div>
      <div className="min-h-0 flex-1">
        {tab === 'beats' ? <BeatsSilencePanel embedded /> : <VoicePanel embedded />}
      </div>
    </div>
  );
}

export function TextHubPanel({
  tab,
  onOpenPanel,
}: {
  tab: 'text' | 'captions' | 'stickers';
  onOpenPanel: (p: Exclude<PanelId, null>) => void;
}) {
  return (
    <div className="flex h-full min-h-0 flex-col">
      <PanelHeader
        title="Text & Graphics"
        sub={tab === 'text' ? 'Styled titles & custom fonts.' : tab === 'captions' ? 'On-device auto captions & SRT.' : 'Badges, arrows & vector shapes.'}
      />
      <div className="shrink-0 px-3 pb-2.5">
        <Segmented
          value={tab}
          onChange={(v) => onOpenPanel(v)}
          options={[
            { value: 'text', label: 'Titles' },
            { value: 'captions', label: 'Captions' },
            { value: 'stickers', label: 'Stickers' },
          ]}
        />
      </div>
      <div className="min-h-0 flex-1">
        {tab === 'text' ? <TextPanel embedded /> : tab === 'captions' ? <CaptionsPanel embedded /> : <StickersPanel embedded />}
      </div>
    </div>
  );
}

export function EffectsHubPanel({
  tab,
  onOpenPanel,
}: {
  tab: 'effects' | 'transitions';
  onOpenPanel: (p: Exclude<PanelId, null>) => void;
}) {
  return (
    <div className="flex h-full min-h-0 flex-col">
      <PanelHeader
        title="Effects"
        sub={tab === 'effects' ? 'Apply stylized FX to clips or adjustment layers.' : 'Smooth cut transitions between clips.'}
        right={
          tab === 'effects' ? (
            <Btn
              size="sm"
              onClick={() => {
                const id = getState().addAdjustmentClip();
                if (id) getState().toast('Adjustment layer added', 'ok');
              }}
            >
              + Adj Layer
            </Btn>
          ) : undefined
        }
      />
      <div className="shrink-0 px-3 pb-2.5">
        <Segmented
          value={tab}
          onChange={(v) => onOpenPanel(v)}
          options={[
            { value: 'effects', label: 'Video FX' },
            { value: 'transitions', label: 'Transitions' },
          ]}
        />
      </div>
      <div className="min-h-0 flex-1">
        {tab === 'effects' ? <EffectsPanel embedded /> : <TransitionsPanel embedded />}
      </div>
    </div>
  );
}
