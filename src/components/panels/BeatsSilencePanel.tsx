import {
  Activity,
  AudioWaveform,
  ChevronLeft,
  ChevronRight,
  Flag,
  Layers,
  Palette,
  Scissors,
  Sparkles,
  Trash2,
  Zap,
  ZoomIn,
} from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import {
  analyzeClipBeats,
  analyzeClipSilences,
  applyBeatTransitions,
  applyBeatVfx,
  applyBeatZoom,
  applyFiltersAtBeats,
  jumpBeat,
  pickBeatTimes,
  removeSilencesSmart,
  setBeatMarkers,
  sliceAtBeatTimes,
  type BeatDensity,
  type BeatTargetScope,
  type SilenceRemovalMode,
  type TimelineBeatAnalysis,
} from '../../lib/actions';
import { engine } from '../../lib/engine';
import { PEAKS_PER_SEC, runtime } from '../../lib/runtime';
import { clipEnd, getState, useStore } from '../../lib/store';
import { clamp, formatClock } from '../../lib/util';
import type { Clip, TransitionType, VideoEffectType } from '../../types';
import { Btn, Field, Note, PanelHeader, Segmented, Select, Slider } from '../ui';
import { TransitionPicker, VideoEffectPicker, VisualSelectionButton } from '../VisualPickers';

const BEAT_FILTER_PACKS: { id: string; label: string; looks: string[] }[] = [
  { id: 'popular', label: 'Popular Viral Mix', looks: ['teal_orange', 'oppenheimer', 'creamy', 'golden_hour', 'miami', 'cyberpunk', 'kodak_portra'] },
  { id: 'cinema', label: 'Cinema & Moody', looks: ['teal_orange', 'oppenheimer', 'dune', 'neo_tokyo', 'blockbuster', 'hk90'] },
  { id: 'retro', label: 'Retro Film', looks: ['kodak_portra', 'kodak_gold', 'fuji_velvia', 'ccd_2000', 'polaroid', 'vhs'] },
  { id: 'night', label: 'Neon Night', looks: ['miami', 'cyberpunk', 'neon_night', 'vapor', 'midnight'] },
  { id: 'bw', label: 'B&W Contrast', looks: ['noir', 'leica_bw', 'faded_bw'] },
  { id: 'portrait', label: 'Portrait Glow', looks: ['creamy', 'peach', 'ivory', 'soda', 'velvet'] },
];

const SILENCE_PRESETS = [0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0];

function WaveformCanvas({
  clip,
  playheadTime,
  mode,
  beats,
  silences,
}: {
  clip?: Clip;
  playheadTime: number;
  mode: 'beats' | 'silence';
  beats: { t: number; strength: number; downbeat: boolean }[];
  silences: { s: number; e: number }[];
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const mediaTick = useStore((s) => s.mediaTick);

  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(120, cv.clientWidth || 260);
    const h = 64;
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
    const c = cv.getContext('2d');
    if (!c) return;
    c.scale(dpr, dpr);
    c.clearRect(0, 0, w, h);
    c.fillStyle = '#0e0f0e';
    c.fillRect(0, 0, w, h);

    if (!clip || clip.duration <= 0) return;

    // Silence highlight overlay
    if (mode === 'silence') {
      for (const sil of silences) {
        const x0 = clamp((sil.s - clip.start) / clip.duration, 0, 1) * w;
        const x1 = clamp((sil.e - clip.start) / clip.duration, 0, 1) * w;
        c.fillStyle = 'rgba(255, 92, 92, 0.24)';
        c.fillRect(x0, 0, Math.max(1, x1 - x0), h);
      }
    }

    const rt = clip.assetId && mediaTick >= 0 ? runtime.get(clip.assetId) : undefined;
    const peaks = rt?.peaks;
    if (peaks?.length) {
      const nBars = Math.max(40, Math.floor(w / 2.5));
      const barW = w / nBars;
      const span = clip.duration * clip.speed;
      for (let i = 0; i < nBars; i++) {
        const u = i / nBars;
        const srcT = clip.reversed ? clip.inPoint + (1 - u) * span : clip.inPoint + u * span;
        const pi = Math.min(peaks.length - 1, Math.max(0, Math.floor(srcT * PEAKS_PER_SEC)));
        const pk = peaks[pi] ?? 0;
        const bh = Math.max(2, pk * (h - 14));
        const tlT = clip.start + u * clip.duration;
        const inSil = mode === 'silence' && silences.some((s) => tlT >= s.s && tlT <= s.e);
        c.fillStyle = inSil ? 'rgba(255,105,105,0.45)' : 'rgba(130, 198, 224, 0.65)';
        c.fillRect(i * barW, (h - bh) * 0.5, Math.max(1, barW - 0.8), bh);
      }
    }

    if (mode === 'beats') {
      for (const b of beats) {
        const x = clamp((b.t - clip.start) / clip.duration, 0, 1) * w;
        c.strokeStyle = b.downbeat ? '#ffb703' : 'rgba(255, 220, 120, 0.6)';
        c.lineWidth = b.downbeat ? 2 : 1;
        c.beginPath();
        c.moveTo(x, b.downbeat ? 2 : h * 0.18);
        c.lineTo(x, b.downbeat ? h - 2 : h * 0.82);
        c.stroke();
      }
    }

    if (playheadTime >= clip.start && playheadTime <= clipEnd(clip)) {
      const px = ((playheadTime - clip.start) / clip.duration) * w;
      c.strokeStyle = '#ffffff';
      c.lineWidth = 1.5;
      c.beginPath();
      c.moveTo(px, 0);
      c.lineTo(px, h);
      c.stroke();
    }
  }, [clip, playheadTime, mode, beats, silences, mediaTick]);

  return (
    <canvas
      ref={ref}
      onClick={(e) => {
        if (!clip || !ref.current) return;
        const rect = ref.current.getBoundingClientRect();
        const u = clamp((e.clientX - rect.left) / Math.max(1, rect.width), 0, 1);
        engine.seek(clip.start + u * clip.duration);
      }}
      title="Click waveform to jump playhead"
      className="block h-16 w-full cursor-pointer rounded-xl border border-line bg-ink"
    />
  );
}

export function BeatsSilencePanel({ embedded }: { embedded?: boolean } = {}) {
  const project = useStore((s) => s.project);
  const selection = useStore((s) => s.selection);
  const time = useStore((s) => s.time);
  const mediaTick = useStore((s) => s.mediaTick);

  const [tab, setTab] = useState<'beats' | 'silence'>('beats');
  const [sourceId, setSourceId] = useState<string>('');

  // Beat sync state
  const [sensitivity, setSensitivity] = useState(60);
  const [density, setDensity] = useState<BeatDensity>('all');
  const [beatResult, setBeatResult] = useState<TimelineBeatAnalysis | null>(null);
  const [cutScope, setCutScope] = useState<BeatTargetScope>('main');
  const [packId, setPackId] = useState<string>('popular');
  const [filterMode, setFilterMode] = useState<'cycle' | 'adjLayers'>('cycle');
  const [filterIntensity, setFilterIntensity] = useState(90);
  const [zoomAmount, setZoomAmount] = useState(14);
  const [beatTransition, setBeatTransition] = useState<TransitionType>('shake');
  const [beatVfx, setBeatVfx] = useState<VideoEffectType>('flash');
  const [beatPicker, setBeatPicker] = useState<'transition' | 'vfx' | null>(null);

  // Silence cut state
  const [silMode, setSilMode] = useState<SilenceRemovalMode>('sync');
  const [minSilence, setMinSilence] = useState(0.5);
  const [thresholdDb, setThresholdDb] = useState(-34);
  const [padSec, setPadSec] = useState(0.08);

  const audioCandidates = useMemo(() => {
    void mediaTick;
    return project.clips.filter((c) => {
      if (c.type !== 'audio' && c.type !== 'video') return false;
      const rt = c.assetId ? runtime.get(c.assetId) : undefined;
      return rt?.audio !== null;
    });
  }, [project.clips, mediaTick]);

  const effectiveClip = useMemo(() => {
    const manual = sourceId ? audioCandidates.find((c) => c.id === sourceId) : undefined;
    if (manual) return manual;
    const sel = audioCandidates.find((c) => selection.includes(c.id));
    if (sel) return sel;
    if (tab === 'silence') {
      const vid = audioCandidates.find((c) => c.type === 'video');
      if (vid) return vid;
    }
    const aud = audioCandidates.find((c) => c.type === 'audio');
    return aud ?? audioCandidates[0];
  }, [audioCandidates, sourceId, selection, tab]);

  const rt = effectiveClip?.assetId && mediaTick >= 0 ? runtime.get(effectiveClip.assetId) : undefined;
  const audioReady = !!rt?.audio;

  // Keep beatResult aligned when source clip changes or is edited
  const activeBeatAnalysis = useMemo(() => {
    if (!beatResult || !effectiveClip || beatResult.clipId !== effectiveClip.id) return null;
    return beatResult;
  }, [beatResult, effectiveClip]);

  const pickedBeats = useMemo(() => {
    if (!activeBeatAnalysis) return [];
    return pickBeatTimes(activeBeatAnalysis.points, density);
  }, [activeBeatAnalysis, density]);

  const silAnalysis = useMemo(() => {
    void mediaTick;
    if (tab !== 'silence' || !effectiveClip || !audioReady) return null;
    return analyzeClipSilences(effectiveClip.id, {
      minSilence,
      pad: padSec,
      thresholdDb,
    });
  }, [tab, effectiveClip, audioReady, minSilence, padSec, thresholdDb, mediaTick]);

  const runDetect = (sens = sensitivity) => {
    if (!effectiveClip) {
      getState().toast('Add a song or video with audio first');
      return;
    }
    const res = analyzeClipBeats(effectiveClip.id, sens);
    if (!res || !res.points.length) {
      getState().toast('No clear beats detected — try increasing sensitivity');
      setBeatResult(res);
      return;
    }
    setBeatResult(res);
    setBeatMarkers(pickBeatTimes(res.points, density), true);
  };

  const selectedPack = BEAT_FILTER_PACKS.find((p) => p.id === packId) ?? BEAT_FILTER_PACKS[0];

  const hasOverlapVideoAndAudio = useMemo(() => {
    if (!effectiveClip) return false;
    const e0 = effectiveClip.start;
    const e1 = clipEnd(effectiveClip);
    const otherKind = effectiveClip.type === 'audio' ? 'video' : 'audio';
    return project.clips.some((c) => c.type === otherKind && c.start < e1 - 0.05 && clipEnd(c) > e0 + 0.05);
  }, [project.clips, effectiveClip]);

  return (
    <div className="flex h-full min-h-0 flex-col">
      {!embedded && (
        <PanelHeader
          title="Beats & Silence"
          sub="Auto-detect song beats for cuts/filters, or remove silences from Video + Audio."
        />
      )}
      <div className="shrink-0 space-y-2 px-3 pb-2">
        <Segmented
          value={tab}
          onChange={setTab}
          options={[
            { value: 'beats', label: 'Beat Sync' },
            { value: 'silence', label: 'Silence Cut' },
          ]}
        />

        {audioCandidates.length > 0 && (
          <Field label="Audio source">
            <Select<string>
              value={effectiveClip?.id ?? ''}
              onChange={(id) => setSourceId(id)}
              className="w-44"
              label="Audio source clip"
            >
              {audioCandidates.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.type === 'audio' ? '🎵 ' : '🎬 '}
                  {c.name} ({formatClock(c.duration)})
                </option>
              ))}
            </Select>
          </Field>
        )}
      </div>

      <div className="scroll-thin min-h-0 flex-1 space-y-3 overflow-y-auto overscroll-contain px-3 pb-5">
        {!effectiveClip ? (
          <Note>Import a video or audio track first to detect beats or remove silences.</Note>
        ) : !audioReady ? (
          <Note>Decoding audio waveform…</Note>
        ) : tab === 'beats' ? (
          <>
            <WaveformCanvas
              clip={effectiveClip}
              playheadTime={time}
              mode="beats"
              beats={activeBeatAnalysis?.points ?? []}
              silences={[]}
            />

            <div className="space-y-2 rounded-xl bg-raised p-2.5 shadow-[inset_0_0_0_1px_var(--color-line)]">
              <div className="flex items-center justify-between gap-2">
                <Btn variant="primary" className="flex-1" onClick={() => runDetect(sensitivity)}>
                  <AudioWaveform size={14} /> {activeBeatAnalysis ? 'Re-detect Beats' : 'Auto Detect Beats'}
                </Btn>
                {activeBeatAnalysis && activeBeatAnalysis.bpm > 0 && (
                  <span className="shrink-0 rounded-lg bg-ink px-2 py-1 font-mono text-[11px] font-semibold text-accent">
                    ~{activeBeatAnalysis.bpm} BPM
                  </span>
                )}
              </div>

              <Slider
                label="Beat sensitivity"
                value={sensitivity}
                min={10}
                max={100}
                def={60}
                format={(v) => `${Math.round(v)}%`}
                onChange={(v) => {
                  setSensitivity(v);
                  if (activeBeatAnalysis) {
                    const res = analyzeClipBeats(effectiveClip.id, v);
                    setBeatResult(res);
                  }
                }}
              />

              {activeBeatAnalysis && activeBeatAnalysis.points.length > 0 && (
                <>
                  <div className="grid grid-cols-4 gap-1">
                    {(
                      [
                        ['all', 'All'],
                        ['every2', 'Every 2'],
                        ['downbeat', 'Bars'],
                        ['strong', 'Strong'],
                      ] as [BeatDensity, string][]
                    ).map(([id, label]) => (
                      <Btn
                        key={id}
                        size="sm"
                        active={density === id}
                        onClick={() => {
                          setDensity(id);
                          setBeatMarkers(pickBeatTimes(activeBeatAnalysis.points, id), true);
                        }}
                        className="px-1 text-[11px]"
                      >
                        {label}
                      </Btn>
                    ))}
                  </div>
                  <div className="flex items-center justify-between text-[11px] text-muted">
                    <span>{pickedBeats.length} beats active (click wave to seek)</span>
                    <div className="flex items-center gap-1">
                      <Btn size="sm" onClick={() => jumpBeat(pickedBeats, -1)} title="Previous beat" className="h-6 px-1.5">
                        <ChevronLeft size={12} />
                      </Btn>
                      <Btn size="sm" onClick={() => jumpBeat(pickedBeats, 1)} title="Next beat" className="h-6 px-1.5">
                        <ChevronRight size={12} />
                      </Btn>
                    </div>
                  </div>
                </>
              )}
            </div>

            {/* 1. Cut at Beats */}
            <div className="space-y-2 rounded-xl bg-raised p-2.5 shadow-[inset_0_0_0_1px_var(--color-line)]">
              <div className="flex items-center gap-1.5 text-[11.5px] font-semibold text-fg">
                <Scissors size={13} className="text-accent" /> Cut at Beats
              </div>
              <Field label="Target">
                <Select<BeatTargetScope> value={cutScope} onChange={setCutScope} className="w-36">
                  <option value="main">Main Video Track</option>
                  <option value="selected">Selected Clips</option>
                  <option value="allVideo">All Video Clips</option>
                  <option value="audio">Audio Clips</option>
                </Select>
              </Field>
              <Btn className="w-full" disabled={!pickedBeats.length} onClick={() => sliceAtBeatTimes(pickedBeats, cutScope)}>
                <Scissors size={13} /> Cut Clips at {pickedBeats.length || 0} Beats
              </Btn>
            </div>

            {/* 2. Apply CapCut Filters at Beats */}
            <div className="space-y-2 rounded-xl bg-raised p-2.5 shadow-[inset_0_0_0_1px_var(--color-line)]">
              <div className="flex items-center gap-1.5 text-[11.5px] font-semibold text-fg">
                <Palette size={13} className="text-accent" /> Apply CapCut Filters at Beats
              </div>
              <Field label="Filter Pack">
                <Select<string> value={packId} onChange={setPackId} className="w-40">
                  {BEAT_FILTER_PACKS.map((pk) => (
                    <option key={pk.id} value={pk.id}>
                      {pk.label}
                    </option>
                  ))}
                </Select>
              </Field>
              <Segmented
                value={filterMode}
                onChange={setFilterMode}
                options={[
                  { value: 'cycle', label: 'Cut + Cycle Filters' },
                  { value: 'adjLayers', label: 'Filter Layers' },
                ]}
              />
              <Slider
                label="Filter intensity"
                value={filterIntensity}
                min={10}
                max={100}
                def={90}
                format={(v) => `${Math.round(v)}%`}
                onChange={setFilterIntensity}
              />
              <Btn
                className="w-full"
                disabled={!pickedBeats.length}
                onClick={() =>
                  applyFiltersAtBeats(pickedBeats, {
                    lookIds: selectedPack.looks,
                    mode: filterMode,
                    intensity: filterIntensity,
                    scope: cutScope === 'audio' ? 'main' : cutScope,
                  })
                }
              >
                <Layers size={13} /> Apply Filters on Beats
              </Btn>
            </div>

            {/* 3. Beat Zoom, Transitions, VFX & Markers */}
            <div className="space-y-2.5 rounded-xl bg-raised p-2.5 shadow-[inset_0_0_0_1px_var(--color-line)]">
              <div className="flex items-center gap-1.5 text-[11.5px] font-semibold text-fg">
                <Sparkles size={13} className="text-accent" /> Beat Effects & Motion
              </div>

              <Slider
                label="Zoom punch"
                value={zoomAmount}
                min={4}
                max={35}
                def={14}
                format={(v) => `+${Math.round(v)}%`}
                onChange={setZoomAmount}
              />
              <Btn
                size="sm"
                className="w-full"
                disabled={!pickedBeats.length}
                onClick={() => applyBeatZoom(pickedBeats, { scope: cutScope === 'audio' ? 'main' : cutScope, amount: zoomAmount / 100 })}
              >
                <ZoomIn size={13} /> Add Beat Zoom Pulse
              </Btn>

              <div className="space-y-2 pt-1">
                <div className="flex items-center gap-1.5">
                  <VisualSelectionButton
                    kind="transition"
                    value={beatTransition}
                    open={beatPicker === 'transition'}
                    onToggle={() => setBeatPicker((p) => (p === 'transition' ? null : 'transition'))}
                  />
                  <Btn
                    size="sm"
                    disabled={!pickedBeats.length}
                    onClick={() => applyBeatTransitions(pickedBeats, { transition: beatTransition, scope: cutScope === 'audio' ? 'main' : cutScope })}
                  >
                    <Zap size={12} /> Transitions
                  </Btn>
                </div>
                {beatPicker === 'transition' && (
                  <div className="rounded-xl border border-line bg-ink/80 p-2">
                    <TransitionPicker
                      compact
                      value={beatTransition}
                      onSelect={(v) => {
                        if (v) setBeatTransition(v);
                        setBeatPicker(null);
                      }}
                    />
                  </div>
                )}

                <div className="flex items-center gap-1.5">
                  <VisualSelectionButton
                    kind="effect"
                    value={beatVfx}
                    open={beatPicker === 'vfx'}
                    onToggle={() => setBeatPicker((p) => (p === 'vfx' ? null : 'vfx'))}
                  />
                  <Btn size="sm" disabled={!pickedBeats.length} onClick={() => applyBeatVfx(pickedBeats, { effect: beatVfx })}>
                    <Activity size={12} /> Beat FX
                  </Btn>
                </div>
                {beatPicker === 'vfx' && (
                  <div className="rounded-xl border border-line bg-ink/80 p-2">
                    <VideoEffectPicker
                      compact
                      allowNone={false}
                      value={beatVfx}
                      onSelect={(v) => {
                        setBeatVfx(v);
                        setBeatPicker(null);
                      }}
                    />
                  </div>
                )}
              </div>

              <div className="grid grid-cols-2 gap-1.5 pt-1">
                <Btn size="sm" disabled={!pickedBeats.length} onClick={() => setBeatMarkers(pickedBeats, true)}>
                  <Flag size={12} /> Set Markers
                </Btn>
                <Btn size="sm" variant="ghost" onClick={() => getState().clearMarkers()}>
                  <Trash2 size={12} /> Clear Markers
                </Btn>
              </div>
            </div>
          </>
        ) : (
          /* ─────────────── Silence Removal Tab ─────────────── */
          <>
            <WaveformCanvas
              clip={effectiveClip}
              playheadTime={time}
              mode="silence"
              beats={[]}
              silences={silAnalysis?.silences ?? []}
            />

            <div className="space-y-2.5 rounded-xl bg-raised p-2.5 shadow-[inset_0_0_0_1px_var(--color-line)]">
              <Field label="Mode">
                <Select<SilenceRemovalMode> value={silMode} onChange={setSilMode} className="w-44" label="Silence removal mode">
                  <option value="sync">Video + Audio (Sync)</option>
                  <option value="clip">Selected Clip Only</option>
                  <option value="all">All Clips on Timeline</option>
                </Select>
              </Field>
              {silMode === 'sync' && (
                <p className="text-[11px] leading-snug text-faint">
                  {hasOverlapVideoAndAudio
                    ? 'Cuts matching silence from both Video & Audio tracks together so lip-sync stays locked.'
                    : 'Cuts pauses on this clip and shifts overlapping Video/Audio layers together.'}
                </p>
              )}

              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[12px] text-muted">Min silence (sec)</span>
                  <div className="flex items-center gap-1">
                    <input
                      type="number"
                      min={0.1}
                      max={15}
                      step={0.05}
                      value={minSilence}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        if (!Number.isNaN(val)) setMinSilence(clamp(val, 0.1, 15));
                      }}
                      aria-label="Minimum silence duration in seconds"
                      className="h-7 w-16 rounded-md border border-line bg-ink px-1.5 text-right font-mono text-[12px] text-fg focus:border-accent focus:outline-none"
                    />
                    <span className="text-[11px] text-faint">s</span>
                  </div>
                </div>
                <Slider
                  value={Math.min(5, minSilence)}
                  min={0.15}
                  max={5}
                  step={0.05}
                  def={0.5}
                  onChange={setMinSilence}
                />
                <div className="flex flex-wrap gap-1">
                  {SILENCE_PRESETS.map((s) => (
                    <Btn
                      key={s}
                      size="sm"
                      active={Math.abs(minSilence - s) < 0.01}
                      onClick={() => setMinSilence(s)}
                      className="h-6 flex-1 px-1 text-[10.5px]"
                    >
                      {s}s
                    </Btn>
                  ))}
                </div>
              </div>

              <Slider
                label="Silence threshold"
                value={thresholdDb}
                min={-55}
                max={-15}
                step={1}
                def={-34}
                format={(v) => `${Math.round(v)} dB`}
                onChange={setThresholdDb}
              />

              <Slider
                label="Keep speech padding"
                value={padSec}
                min={0}
                max={0.25}
                step={0.01}
                def={0.08}
                format={(v) => `${v.toFixed(2)}s`}
                onChange={setPadSec}
              />
            </div>

            {silAnalysis && (
              <div className="space-y-1 rounded-xl border border-line bg-ink/60 px-3 py-2.5 text-[11.5px]">
                <div className="flex items-center justify-between">
                  <span className="text-muted">Detected pauses ≥ {minSilence.toFixed(2)}s</span>
                  <span className="font-mono font-semibold text-fg">{silAnalysis.silences.length}</span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-muted">Time removed</span>
                  <span className="font-mono font-semibold text-accent">-{silAnalysis.removedSec.toFixed(2)}s</span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-muted">Result duration</span>
                  <span className="font-mono text-fg">
                    {silAnalysis.totalSec.toFixed(1)}s → {silAnalysis.keptSec.toFixed(1)}s
                  </span>
                </div>
              </div>
            )}

            <Btn
              variant="primary"
              className="w-full"
              disabled={!silAnalysis || silAnalysis.silences.length === 0}
              onClick={() =>
                removeSilencesSmart({
                  refClipId: effectiveClip.id,
                  mode: silMode,
                  minSilence,
                  pad: padSec,
                  thresholdDb,
                })
              }
            >
              <Scissors size={14} /> Remove Silences ({silAnalysis?.silences.length ?? 0})
            </Btn>
          </>
        )}
      </div>
    </div>
  );
}
