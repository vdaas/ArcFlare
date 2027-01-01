import { CString, FFIType, dlopen, ptr, suffix, type Pointer } from "bun:ffi";
import { existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

function resolveLibraryPath(): string {
  const envPath = process.env.ARCFLARE_LIB_PATH;
  if (envPath && existsSync(envPath)) return envPath;

  const here = dirname(fileURLToPath(import.meta.url));
  const candidates = [
    resolve(here, `../lib/libarcflare_c.${suffix}`),
    resolve(here, `../../c/build/libarcflare_c.${suffix}`),
    resolve(here, `../../c/_build/libarcflare_c.${suffix}`),
  ];
  for (const c of candidates) {
    if (existsSync(c)) return c;
  }
  return `libarcflare_c.${suffix}`;
}

export const lib = dlopen(resolveLibraryPath(), {
  arcflare_last_error: { args: [], returns: FFIType.ptr },
  arcflare_create: { args: [FFIType.ptr], returns: FFIType.ptr },
  arcflare_free: { args: [FFIType.ptr], returns: FFIType.void },

  arcflare_build_f32: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64], returns: FFIType.i32 },
  arcflare_build_u8: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64], returns: FFIType.i32 },
  arcflare_build_binary: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64], returns: FFIType.i32 },
  arcflare_build_ood_f32: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.i32],
    returns: FFIType.i32,
  },
  arcflare_build_ood_u8: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.i32],
    returns: FFIType.i32,
  },

  arcflare_insert: { args: [FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  arcflare_insert_batch: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.i32], returns: FFIType.i32 },
  arcflare_insert_binary: { args: [FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  arcflare_update: { args: [FFIType.ptr, FFIType.u32, FFIType.ptr], returns: FFIType.i32 },
  arcflare_update_binary: { args: [FFIType.ptr, FFIType.u32, FFIType.ptr], returns: FFIType.i32 },
  arcflare_remove: { args: [FFIType.ptr, FFIType.u32], returns: FFIType.i32 },
  arcflare_flush: { args: [FFIType.ptr], returns: FFIType.i32 },
  arcflare_flush_to: { args: [FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },

  arcflare_query: { args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  arcflare_query_batch: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr],
    returns: FFIType.i32,
  },
  arcflare_query_binary: { args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  arcflare_query_binary_batch: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr],
    returns: FFIType.i32,
  },

  arcflare_query_filtered_flat: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr],
    returns: FFIType.i32,
  },
  arcflare_query_batch_filtered_flat: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.ptr],
    returns: FFIType.i32,
  },
  arcflare_query_binary_filtered_flat: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr],
    returns: FFIType.i32,
  },
  arcflare_query_binary_batch_filtered_flat: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.ptr],
    returns: FFIType.i32,
  },

  arcflare_set_attr_int: { args: [FFIType.ptr, FFIType.u32, FFIType.ptr, FFIType.i64], returns: FFIType.i32 },
  arcflare_set_attr_double: { args: [FFIType.ptr, FFIType.u32, FFIType.ptr, FFIType.f64], returns: FFIType.i32 },
  arcflare_set_attr_str: { args: [FFIType.ptr, FFIType.u32, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  arcflare_remove_attrs: { args: [FFIType.ptr, FFIType.u32], returns: FFIType.i32 },

  arcflare_filter_free: { args: [FFIType.ptr], returns: FFIType.void },
  arcflare_filter_eq_int: { args: [FFIType.ptr, FFIType.i64], returns: FFIType.ptr },
  arcflare_filter_eq_double: { args: [FFIType.ptr, FFIType.f64], returns: FFIType.ptr },
  arcflare_filter_eq_str: { args: [FFIType.ptr, FFIType.ptr], returns: FFIType.ptr },
  arcflare_filter_ne_int: { args: [FFIType.ptr, FFIType.i64], returns: FFIType.ptr },
  arcflare_filter_ne_double: { args: [FFIType.ptr, FFIType.f64], returns: FFIType.ptr },
  arcflare_filter_ne_str: { args: [FFIType.ptr, FFIType.ptr], returns: FFIType.ptr },
  arcflare_filter_lt_int: { args: [FFIType.ptr, FFIType.i64], returns: FFIType.ptr },
  arcflare_filter_lt_double: { args: [FFIType.ptr, FFIType.f64], returns: FFIType.ptr },
  arcflare_filter_le_int: { args: [FFIType.ptr, FFIType.i64], returns: FFIType.ptr },
  arcflare_filter_le_double: { args: [FFIType.ptr, FFIType.f64], returns: FFIType.ptr },
  arcflare_filter_gt_int: { args: [FFIType.ptr, FFIType.i64], returns: FFIType.ptr },
  arcflare_filter_gt_double: { args: [FFIType.ptr, FFIType.f64], returns: FFIType.ptr },
  arcflare_filter_ge_int: { args: [FFIType.ptr, FFIType.i64], returns: FFIType.ptr },
  arcflare_filter_ge_double: { args: [FFIType.ptr, FFIType.f64], returns: FFIType.ptr },
  arcflare_filter_between_int: { args: [FFIType.ptr, FFIType.i64, FFIType.i64], returns: FFIType.ptr },
  arcflare_filter_between_double: { args: [FFIType.ptr, FFIType.f64, FFIType.f64], returns: FFIType.ptr },
  arcflare_filter_in_int: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64], returns: FFIType.ptr },
  arcflare_filter_in_double: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64], returns: FFIType.ptr },
  arcflare_filter_in_str: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64], returns: FFIType.ptr },
  arcflare_filter_and: { args: [FFIType.ptr, FFIType.ptr], returns: FFIType.ptr },
  arcflare_filter_or: { args: [FFIType.ptr, FFIType.ptr], returns: FFIType.ptr },
  arcflare_filter_not: { args: [FFIType.ptr], returns: FFIType.ptr },

  arcflare_query_filter: { args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  arcflare_query_batch_filter: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr],
    returns: FFIType.i32,
  },
  arcflare_query_binary_filter: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr],
    returns: FFIType.i32,
  },
  arcflare_query_binary_batch_filter: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr],
    returns: FFIType.i32,
  },

  arcflare_save: { args: [FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  arcflare_load: { args: [FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  arcflare_size: { args: [FFIType.ptr], returns: FFIType.u64 },
  arcflare_dim: { args: [FFIType.ptr], returns: FFIType.i32 },
});

export function cstr(s: string): Buffer {
  return Buffer.from(`${s}\0`, "utf8");
}

export function lastError(): Error {
  const p = lib.symbols.arcflare_last_error();
  if (!p) return new Error("arcflare: unknown error");
  return new Error(`arcflare: ${new CString(p).toString()}`);
}

export function ptrOrNull(arr: ArrayBufferView | null | undefined): Pointer | 0 {
  if (!arr || arr.byteLength === 0) return 0;
  return ptr(arr);
}
