# AGENTS

Always read this at the start of the conversation.

Self-Improving Agent

Whenever user corrects you, put them in RULES section below in Never/Always do X because X format.

RULES
- Always ensure MP4 video export uses AVC / H.264 codec (never VP9 in MP4) so Android Gallery apps can properly play the exported video.
- Always ensure app is compatible with Android 8.1+ and fits 720x1520 viewport.
- Always update only the requested part without refactoring unrelated code.
- Never enable multi-threaded WASM (`numThreads > 1`) without checking `crossOriginIsolated` or load heavy ONNX models (`whisper-small`) with `enableCpuMemArena: true` / `output_attentions: true` in mobile browsers because it causes `Aborted()` OOM/pthread crashes.
- Always treat ONNX `Can't create a session` / `failed to allocate a buffer` / `RangeError` / `Abort` errors as fatal WASM OOM failures that terminate/reset the AI worker, never transfer an uncloned master audio `ArrayBuffer` before retries, and cascade `small -> base -> tiny` automatically so mobile devices never surface raw WASM/allocation errors.
- Always treat raw numeric/hex Emscripten C++ exception pointers (e.g. `422405840`) and `WebAssembly.RuntimeError` as fatal WASM OOM failures, wait briefly after worker termination before spawning a fallback model, and disable `return_timestamps: 'word'` (`output_attentions: true`) on mobile/low-RAM devices so attention tensors don't overflow mobile WASM memory.
- Always route Bangla (`bengali`) Accurate transcription to `shamim1122/whisper-small-bangla-onnx` with `return_timestamps: false` and no `no_repeat_ngram_size` (because stock OpenAI `whisper-small` outputs garbled Tibetan/Telugu text on Bangla and `no_repeat_ngram_size` corrupts UTF-8 Bengali tokens), use energy-VAD silence skipping + active-range word timing alignment, and stream live token progress via `streamer` so UI progress never gets stuck at `0%`.
- Always validate NanoTrack object locks with PSR + RGB/Luma histogram gates (`isPlausibleLock`), frame-0 bias + ZNCC stillness calibration, `383x383` dynamic slice escalation, and a class-agnostic multi-view exemplar gallery, and never skip neural frames for fake FPS or hard-abort mid-clip (`lost = true`) when an object temporarily exits or rotates.
- Always keep Strong tracker's colour + depth work inside the tracking circle and only while Strong tracker is on (`strongTracker` is forced off whenever Edge Track is off); never show a synthetic FPS — the tracking HUD reports frames/second measured from completed tracker steps, paced towards ≈ 10 fps.
- Always run the object tracker with every frame genuinely evaluated (velocity + acceleration led search window, blur-gated refinement/gallery updates, budgeted 383 escalation) and never hard-abort mid-clip when a target temporarily leaves the picture: re-detect it with the remembered colour + depth + structure signature, confirm it on two consecutive frames, and blacklist spots where a re-lock failed again so the same tracking mistake never repeats.
- Always lead the object tracker's search window with the phase-correlation pixel-motion sensor (`phasecorr.ts`: global camera motion at 64×64 + the target's own neighbourhood at 32×32) only when it disagrees with the tracker's own velocity history by more than `max(3px, 12% of the target)` and the frame is not blurred — never let a smear or a low-confidence peak move the window, and never replace the velocity + acceleration lead that already works.
- Always re-register the exact selection with the anchor (`anchor.ts`: immutable frame-0 patch, ~1 px lattice, coarse-to-fine ZNCC, margin over the second peak, per-frame drift budget, forward-backward round-trip check) and keep it silent unless the frame is crisp (`blur < 0.25`), the lock is confident (`score ≥ 0.55`), and at least 3 frames have passed since the last re-acquisition — the anchor may only correct the network, never override it.
- Always go straight to the wide 383 window (skipping the 255 pass) when the predicted displacement or the motion filter's uncertainty exceeds what the 255 window can see, and keep the 255 pass as the fallback when the wide pass is not plausible; one 383 pass must stay cheaper than 255 + 383.
