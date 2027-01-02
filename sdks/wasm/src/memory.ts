import type { WasmModule } from "./types.js";

/**
 * Helper scope that tracks temporary WASM allocations and frees all of them on exit.
 * Never caches HEAP views across `_malloc` calls because ALLOW_MEMORY_GROWTH may detach buffers.
 */
export class WasmScope {
  private readonly ptrs: number[] = [];

  constructor(private readonly mod: WasmModule) {}

  alloc(bytes: number): number {
    if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > 0x7fffffff) {
      throw new RangeError(`arcflare-wasm: invalid allocation size ${bytes}`);
    }
    const n = Math.max(1, bytes);
    const p = this.mod._malloc(n);
    if (p === 0) throw new Error(`arcflare-wasm: out of memory allocating ${n} bytes`);
    const uptr = p >>> 0;
    this.ptrs.push(uptr);
    return uptr;
  }

  allocU8(src: Uint8Array): number {
    if (src.length === 0) return 0;
    const p = this.alloc(src.byteLength);
    this.mod.HEAPU8.set(src, p);
    return p;
  }

  allocF32(src: Float32Array): number {
    if (src.length === 0) return 0;
    const p = this.alloc(src.byteLength);
    this.mod.HEAPU8.set(new Uint8Array(src.buffer, src.byteOffset, src.byteLength), p);
    return p;
  }

  allocI32(src: Int32Array): number {
    if (src.length === 0) return 0;
    const p = this.alloc(src.byteLength);
    this.mod.HEAPU8.set(new Uint8Array(src.buffer, src.byteOffset, src.byteLength), p);
    return p;
  }

  allocU32(src: Uint32Array): number {
    if (src.length === 0) return 0;
    const p = this.alloc(src.byteLength);
    this.mod.HEAPU8.set(new Uint8Array(src.buffer, src.byteOffset, src.byteLength), p);
    return p;
  }

  allocF64(src: Float64Array): number {
    if (src.length === 0) return 0;
    const p = this.alloc(src.byteLength);
    this.mod.HEAPU8.set(new Uint8Array(src.buffer, src.byteOffset, src.byteLength), p);
    return p;
  }

  allocI64(src: BigInt64Array): number {
    if (src.length === 0) return 0;
    const p = this.alloc(src.byteLength);
    this.mod.HEAPU8.set(new Uint8Array(src.buffer, src.byteOffset, src.byteLength), p);
    return p;
  }

  allocU64(src: BigUint64Array): number {
    if (src.length === 0) return 0;
    const p = this.alloc(src.byteLength);
    this.mod.HEAPU8.set(new Uint8Array(src.buffer, src.byteOffset, src.byteLength), p);
    return p;
  }

  allocCString(str: string): number {
    const len = this.mod.lengthBytesUTF8(str) + 1;
    const p = this.alloc(len);
    this.mod.stringToUTF8(str, p, len);
    return p;
  }

  dispose(): void {
    for (let i = this.ptrs.length - 1; i >= 0; i--) {
      this.mod._free(this.ptrs[i]!);
    }
    this.ptrs.length = 0;
  }
}

export function withScope<T>(mod: WasmModule, fn: (scope: WasmScope) => T): T {
  const scope = new WasmScope(mod);
  try {
    return fn(scope);
  } finally {
    scope.dispose();
  }
}

export function lastError(mod: WasmModule): Error {
  const p = mod._af_wasm_last_error();
  const msg = p ? mod.UTF8ToString(p) : "unknown error";
  return new Error(`arcflare-wasm: ${msg || "unknown error"}`);
}
