// Shared MediaPipe WASM task initialization helper.
// Serializes task creation (because @mediapipe/tasks-vision uses global self.Module / self.ModuleFactory)
// and routes TFLite/Abseil stderr INFO/WARNING lines away from console.error.

let initQueue: Promise<unknown> = Promise.resolve();

function createPrintErr(isFallbackPending: () => boolean) {
  return (msg: unknown) => {
    const text = typeof msg === 'string' ? msg : String(msg ?? '');
    const trimmed = text.trimStart();
    if (!trimmed) return;
    if (/^(INFO:|I\d{4}\b)/i.test(trimmed)) {
      console.debug(text);
      return;
    }
    if (/^(WARNING:|WARN:|W\d{4}\b)/i.test(trimmed) || isFallbackPending()) {
      console.warn(text);
      return;
    }
    console.error(text);
  };
}

/**
 * Create a MediaPipe task trying the GPU delegate first and falling back to CPU,
 * while ensuring Emscripten's `Module.printErr` does not emit TFLite INFO/WARNING
 * messages as `console.error`.
 */
export function createMediaPipeTask<T>(make: (delegate: 'GPU' | 'CPU') => Promise<T>): Promise<T> {
  const run = initQueue.then(async () => {
    const g = globalThis as { Module?: Record<string, unknown> };
    let fallbackPending = true;
    const printErr = createPrintErr(() => fallbackPending);

    const runWithModule = async (delegate: 'GPU' | 'CPU'): Promise<T> => {
      const prevModule = g.Module;
      g.Module = { ...(prevModule && typeof prevModule === 'object' ? prevModule : {}), printErr };
      try {
        return await make(delegate);
      } finally {
        if (g.Module && (g.Module as { printErr?: unknown }).printErr === printErr) {
          if (prevModule === undefined) delete g.Module;
          else g.Module = prevModule;
        }
      }
    };

    try {
      const task = await runWithModule('GPU');
      fallbackPending = false;
      return task;
    } catch {
      fallbackPending = false;
      return await runWithModule('CPU');
    }
  });

  initQueue = run.catch(() => undefined);
  return run;
}
