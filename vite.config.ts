import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { createHash } from 'node:crypto'
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'

function ensureRuntimeCopies(distRoot: string) {
  const cwd = process.cwd();
  const copies: [string, string][] = [
    [join(cwd, 'node_modules', 'onnxruntime-web', 'dist', 'ort-wasm-simd-threaded.jsep.wasm'), join(distRoot, 'ort', 'ort-wasm-simd-threaded.jsep.wasm')],
    [join(cwd, 'node_modules', 'onnxruntime-web', 'dist', 'ort-wasm-simd-threaded.jsep.mjs'), join(distRoot, 'ort', 'ort-wasm-simd-threaded.jsep.mjs')],
    [join(cwd, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm', 'vision_wasm_internal.wasm'), join(distRoot, 'mediapipe', 'wasm', 'vision_wasm_internal.wasm')],
    [join(cwd, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm', 'vision_wasm_internal.js'), join(distRoot, 'mediapipe', 'wasm', 'vision_wasm_internal.js')],
  ];
  for (const [from, to] of copies) {
    if (!existsSync(from)) continue;
    if (existsSync(to) && statSync(to).size === statSync(from).size) continue;
    mkdirSync(dirname(to), { recursive: true });
    copyFileSync(from, to);
  }
}

/** Writes dist/precache.json and stamps dist/sw.js so every published build invalidates stale caches. */
function offlineManifest(buildId: string) {
  return {
    name: 'offcut-offline-manifest',
    apply: 'build' as const,
    closeBundle() {
      const root = join(process.cwd(), 'dist');
      rmSync(join(root, 'assets', 'aistudio'), { recursive: true, force: true });
      ensureRuntimeCopies(root);
      const hasOrtWasm = (() => {
        const p = join(root, 'ort', 'ort-wasm-simd-threaded.jsep.wasm');
        return existsSync(p) && statSync(p).size >= 1_000_000;
      })();
      const walk = (dir: string): string[] =>
        readdirSync(dir).flatMap((f) => {
          const p = join(dir, f);
          return statSync(p).isDirectory() ? walk(p) : [p];
        });
      let files: string[] = [];
      try {
        files = walk(root);
      } catch {
        return;
      }
      const shell: string[] = ['/'];
      const heavy: { url: string; size: number }[] = [];
      for (const abs of files) {
        const url = abs.slice(root.length).replace(/\\/g, '/');
        const size = statSync(abs).size;
        if (/\.(map|woff)$/.test(url) || /^\/(sw\.js|precache\.json|index\.html)$/.test(url) || url.startsWith('/sample/') || url.startsWith('/uploads/') || url.startsWith('/assets/aistudio/')) continue;
        if (hasOrtWasm && /^\/assets\/.*\.wasm$/.test(url)) {
          // duplicate of /ort/ (both workers point wasmPaths there), never requested: keep it out of the deployment
          rmSync(abs, { force: true });
          continue;
        }
        if (/^\/(ort|mediapipe|models)\//.test(url) || /^\/assets\/(kokoro|ai\.worker|tracking\.worker|ort\.|vision_bundle|mediabunny-aac|denoise)/.test(url) || size > 1_500_000) heavy.push({ url, size });
        else shell.push(url);
      }
      const manifest = JSON.stringify({ buildId, shell, heavy });
      writeFileSync(join(root, 'precache.json'), manifest);

      const swPath = join(root, 'sw.js');
      if (existsSync(swPath)) {
        const sw = readFileSync(swPath, 'utf8').replaceAll('__OFFCUT_BUILD__', buildId);
        writeFileSync(swPath, sw);
      }
    },
  };
}

// https://vite.dev/config/
export default defineConfig(async ({ command, mode }) => {
  const isBuild = command === 'build';
  if (isBuild) {
    process.env.NODE_ENV = 'production';
  }
  const effectiveMode = isBuild ? 'production' : mode;
  const buildId =
    !isBuild
      ? 'dev'
      : `${Date.now().toString(36)}-${createHash('sha256').update(String(process.hrtime.bigint())).digest('hex').slice(0, 8)}`;
  const plugins = [react(), tailwindcss(), offlineManifest(buildId)];
  try {
    // @ts-expect-error optional studio source-tags plugin may be absent locally
    const m = await import('./.vite-source-tags.js');
    plugins.push(m.sourceTags());
  } catch {
    /* optional plugin not present */
  }

  const env = loadEnv(effectiveMode, process.cwd(), ['VITE_', 'NEXT_PUBLIC_']);
  const processEnvDefines: Record<string, string> = {
    __OFFCUT_BUILD__: JSON.stringify(buildId),
  };
  for (const [key, value] of Object.entries(env)) {
    processEnvDefines[`process.env.${key}`] = JSON.stringify(value);
  }

  return {
    ...(isBuild ? { mode: 'production' } : {}),
    plugins,
    envPrefix: ['VITE_', 'NEXT_PUBLIC_'],
    define: processEnvDefines,
    worker: { format: 'es' as const },
    // Same isolation headers as production (vercel.json) so WASM threads are available locally too.
    server: { headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'credentialless' } },
    preview: { headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'credentialless' } },
    build: { target: 'es2022', chunkSizeWarningLimit: 4000 },
    optimizeDeps: { exclude: ['@huggingface/transformers', 'kokoro-js', 'onnxruntime-web'] },
  };
})
