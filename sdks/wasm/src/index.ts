import { Filter } from "./filter.js";
import { createRuntime, type ArcFlareWasmRuntime, type SearchOptions, type SetIndexConfig } from "./runtime.js";
import {
  Metric,
  Quantization,
  ReorderMode,
  type AdvancedConfig,
  type AdvancedSearchConfig,
  type BitsetFilter,
  type Config,
  type FilterValue,
  type InitOptions,
  type SearchConfig,
  type SearchResult,
  type WasmModule,
} from "./types.js";

export {
  Filter,
  Metric,
  Quantization,
  ReorderMode,
  createRuntime,
  type AdvancedConfig,
  type AdvancedSearchConfig,
  type ArcFlareWasmRuntime,
  type BitsetFilter,
  type Config,
  type FilterValue,
  type InitOptions,
  type SearchConfig,
  type SearchOptions,
  type SearchResult,
  type SetIndexConfig,
  type WasmModule,
};

function canUseThreads(): boolean {
  return typeof SharedArrayBuffer !== "undefined";
}

function buildEmscriptenArgs(opts?: InitOptions): Record<string, unknown> {
  const args: Record<string, unknown> = {};
  if (opts?.wasmBinary) args.wasmBinary = opts.wasmBinary;
  if (opts?.locateFile) args.locateFile = opts.locateFile;
  return args;
}

export async function initArcFlare(opts?: InitOptions): Promise<ArcFlareWasmRuntime> {
  const wantThreads = opts?.threads === true || (opts?.threads === "auto" && canUseThreads());
  const args = buildEmscriptenArgs(opts);
  if (wantThreads) {
    // @ts-expect-error Emscripten generates dist/wasm-threads/arcflare-threads.mjs at build time.
    const mod = (await import("./wasm-threads/arcflare-threads.mjs")) as {
      default: (a?: Record<string, unknown>) => Promise<WasmModule>;
    };
    return createRuntime(await mod.default(args));
  }
  // @ts-expect-error Emscripten generates dist/wasm/arcflare.mjs at build time.
  const mod = (await import("./wasm/arcflare.mjs")) as {
    default: (a?: Record<string, unknown>) => Promise<WasmModule>;
  };
  return createRuntime(await mod.default(args));
}
