// Thin client for the on-device AI worker (speech-to-text + text-to-speech).
export interface AIProgress {
  stage: string;
  progress: number;
}

let worker: Worker | null = null;
let seq = 0;
const pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void; onProgress?: (p: AIProgress) => void }>();

export function resetAIWorker() {
  if (worker) {
    worker.terminate();
    worker = null;
  }
  for (const p of pending.values()) p.reject(new Error('AI worker restarted'));
  pending.clear();
}

const FATAL_WASM_RE =
  /^\s*-?(?:\d{4,}|0x[0-9a-f]+)\s*$|abort|oom|out of memory|memory|wasm|sharedarraybuffer|bad_alloc|failed to allocate|allocate a buffer|allocation failed|can't create a session|cannot create a session|session already started|session.*fail|rangeerror|offset is out of bounds|unreachable|table index|function signature|invalid index|error_code:\s*[1-9]|c\+\+|exception/i;

function getWorker(): Worker {
  if (!worker) {
    worker = new Worker(new URL('../workers/ai.worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (e: MessageEvent) => {
      const { id, type } = e.data;
      const p = pending.get(id);
      if (!p) return;
      if (type === 'progress') p.onProgress?.({ stage: e.data.stage, progress: e.data.progress });
      else if (type === 'result') {
        pending.delete(id);
        p.resolve(e.data.result);
      } else if (type === 'error') {
        pending.delete(id);
        const msg = String(e.data.error || 'AI worker error');
        const isFatal = !!e.data.fatal || FATAL_WASM_RE.test(msg);
        if (isFatal && worker) {
          // Emscripten/ONNX session allocation failure can poison wasmInitPromise; terminate so next run gets fresh WASM memory.
          worker.terminate();
          worker = null;
        }
        const err = new Error(msg);
        if (isFatal) (err as Error & { fatalWasm?: boolean }).fatalWasm = true;
        p.reject(err);
      }
    };
    const crash = (msg: string) => {
      for (const p of pending.values()) {
        const err = new Error(msg);
        (err as Error & { fatalWasm?: boolean }).fatalWasm = true;
        p.reject(err);
      }
      pending.clear();
      worker?.terminate();
      worker = null;
    };
    worker.onerror = (e) => crash(e.message || 'AI worker crashed');
    worker.onmessageerror = () => crash('AI worker failed to transfer data');
  }
  return worker;
}

export function callAI<T>(type: 'transcribe' | 'tts' | 'unload', payload: unknown, onProgress?: (p: AIProgress) => void, transfer: Transferable[] = []): Promise<T> {
  if (type === 'unload' && !worker) return Promise.resolve(true as unknown as T);
  return new Promise<T>((resolve, reject) => {
    const id = ++seq;
    pending.set(id, { resolve: resolve as (v: unknown) => void, reject, onProgress });
    try {
      getWorker().postMessage({ id, type, payload }, transfer);
    } catch (err) {
      pending.delete(id);
      reject(err instanceof Error ? err : new Error(String(err)));
    }
  });
}
