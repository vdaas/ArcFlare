import { createRuntime, type ArcFlareWasmRuntime } from "./runtime.js";
import type { InitOptions, WasmModule } from "./types.js";

export * from "./index.js";

export async function initArcFlareThreads(opts?: Omit<InitOptions, "threads">): Promise<ArcFlareWasmRuntime> {
  const args: Record<string, unknown> = {};
  if (opts?.wasmBinary) args.wasmBinary = opts.wasmBinary;
  if (opts?.locateFile) args.locateFile = opts.locateFile;
  // @ts-expect-error Emscripten generates dist/wasm-threads/arcflare-threads.mjs at build time.
  const mod = (await import("./wasm-threads/arcflare-threads.mjs")) as {
    default: (a?: Record<string, unknown>) => Promise<WasmModule>;
  };
  return createRuntime(await mod.default(args));
}
