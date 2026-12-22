import { ptr, type Pointer } from "bun:ffi";
import { cstr, lastError, lib } from "./ffi.ts";

export interface BitsetFilter {
  words: BigUint64Array;
  nBits?: number;
  invert?: boolean;
}

export type FilterValue = number | bigint | string;

type FilterNode =
  | { op: "eq" | "ne" | "lt" | "le" | "gt" | "ge"; field: string; val: FilterValue }
  | { op: "between"; field: string; lo: number | bigint; hi: number | bigint }
  | { op: "in"; field: string; vals: FilterValue[] }
  | { op: "and" | "or"; left: Filter; right: Filter }
  | { op: "not"; inner: Filter };

function classifyValue(v: FilterValue): { kind: "int"; i: bigint } | { kind: "float"; f: number } | { kind: "str"; s: string } {
  if (typeof v === "string") return { kind: "str", s: v };
  if (typeof v === "bigint") return { kind: "int", i: v };
  if (typeof v === "number") {
    if (Number.isInteger(v)) return { kind: "int", i: BigInt(v) };
    return { kind: "float", f: v };
  }
  throw new TypeError(`Unsupported filter value type: ${typeof v}`);
}

export class Filter {
  private readonly node: FilterNode;

  private constructor(node: FilterNode) {
    this.node = node;
  }

  static eq(field: string, val: FilterValue): Filter {
    return new Filter({ op: "eq", field, val });
  }
  static ne(field: string, val: FilterValue): Filter {
    return new Filter({ op: "ne", field, val });
  }
  static lt(field: string, val: number | bigint): Filter {
    return new Filter({ op: "lt", field, val });
  }
  static le(field: string, val: number | bigint): Filter {
    return new Filter({ op: "le", field, val });
  }
  static gt(field: string, val: number | bigint): Filter {
    return new Filter({ op: "gt", field, val });
  }
  static ge(field: string, val: number | bigint): Filter {
    return new Filter({ op: "ge", field, val });
  }
  static between(field: string, lo: number | bigint, hi: number | bigint): Filter {
    return new Filter({ op: "between", field, lo, hi });
  }
  static in(field: string, vals: readonly FilterValue[]): Filter {
    return new Filter({ op: "in", field, vals: [...vals] });
  }

  and(other: Filter): Filter {
    return new Filter({ op: "and", left: this, right: other });
  }
  or(other: Filter): Filter {
    return new Filter({ op: "or", left: this, right: other });
  }
  not(): Filter {
    return new Filter({ op: "not", inner: this });
  }

  /** @internal */
  toC(): Pointer {
    const n = this.node;
    if (n.op === "and" || n.op === "or") {
      const l = n.left.toC();
      let r: Pointer | null = null;
      try {
        r = n.right.toC();
        const out = n.op === "and" ? lib.symbols.arcflare_filter_and(l, r) : lib.symbols.arcflare_filter_or(l, r);
        if (!out) throw lastError();
        return out;
      } finally {
        lib.symbols.arcflare_filter_free(l);
        if (r) lib.symbols.arcflare_filter_free(r);
      }
    }
    if (n.op === "not") {
      const inner = n.inner.toC();
      try {
        const out = lib.symbols.arcflare_filter_not(inner);
        if (!out) throw lastError();
        return out;
      } finally {
        lib.symbols.arcflare_filter_free(inner);
      }
    }

    const fBuf = cstr(n.field);
    const fPtr = ptr(fBuf);
    if (n.op === "between") {
      const c1 = classifyValue(n.lo);
      const c2 = classifyValue(n.hi);
      let out: Pointer | null;
      if (c1.kind === "int" && c2.kind === "int") {
        out = lib.symbols.arcflare_filter_between_int(fPtr, c1.i, c2.i);
      } else if (c1.kind !== "str" && c2.kind !== "str") {
        const d1 = c1.kind === "int" ? Number(c1.i) : c1.f;
        const d2 = c2.kind === "int" ? Number(c2.i) : c2.f;
        out = lib.symbols.arcflare_filter_between_double(fPtr, d1, d2);
      } else {
        throw new TypeError("Filter.between requires numeric bounds");
      }
      if (!out) throw lastError();
      return out;
    }

    if (n.op === "in") {
      if (n.vals.length === 0) {
        const out = lib.symbols.arcflare_filter_in_int(fPtr, 0, 0n);
        if (!out) throw lastError();
        return out;
      }
      const first = classifyValue(n.vals[0]!);
      if (first.kind === "int") {
        const arr = new BigInt64Array(n.vals.length);
        for (let i = 0; i < n.vals.length; i++) {
          const c = classifyValue(n.vals[i]!);
          if (c.kind !== "int") throw new TypeError("Mixed types in Filter.in");
          arr[i] = c.i;
        }
        const out = lib.symbols.arcflare_filter_in_int(fPtr, ptr(arr), BigInt(arr.length));
        if (!out) throw lastError();
        return out;
      }
      if (first.kind === "float") {
        const arr = new Float64Array(n.vals.length);
        for (let i = 0; i < n.vals.length; i++) {
          const c = classifyValue(n.vals[i]!);
          if (c.kind === "str") throw new TypeError("Mixed types in Filter.in");
          arr[i] = c.kind === "int" ? Number(c.i) : c.f;
        }
        const out = lib.symbols.arcflare_filter_in_double(fPtr, ptr(arr), BigInt(arr.length));
        if (!out) throw lastError();
        return out;
      }
      const bufs = n.vals.map((v) => {
        const c = classifyValue(v);
        if (c.kind !== "str") throw new TypeError("Mixed types in Filter.in");
        return cstr(c.s);
      });
      const ptrs = new BigUint64Array(bufs.length);
      for (let i = 0; i < bufs.length; i++) ptrs[i] = BigInt(ptr(bufs[i]!));
      const out = lib.symbols.arcflare_filter_in_str(fPtr, ptr(ptrs), BigInt(bufs.length));
      if (!out) throw lastError();
      return out;
    }

    const c = classifyValue(n.val);
    let out: Pointer | null = null;
    if (c.kind === "int") {
      switch (n.op) {
        case "eq": out = lib.symbols.arcflare_filter_eq_int(fPtr, c.i); break;
        case "ne": out = lib.symbols.arcflare_filter_ne_int(fPtr, c.i); break;
        case "lt": out = lib.symbols.arcflare_filter_lt_int(fPtr, c.i); break;
        case "le": out = lib.symbols.arcflare_filter_le_int(fPtr, c.i); break;
        case "gt": out = lib.symbols.arcflare_filter_gt_int(fPtr, c.i); break;
        case "ge": out = lib.symbols.arcflare_filter_ge_int(fPtr, c.i); break;
      }
    } else if (c.kind === "float") {
      switch (n.op) {
        case "eq": out = lib.symbols.arcflare_filter_eq_double(fPtr, c.f); break;
        case "ne": out = lib.symbols.arcflare_filter_ne_double(fPtr, c.f); break;
        case "lt": out = lib.symbols.arcflare_filter_lt_double(fPtr, c.f); break;
        case "le": out = lib.symbols.arcflare_filter_le_double(fPtr, c.f); break;
        case "gt": out = lib.symbols.arcflare_filter_gt_double(fPtr, c.f); break;
        case "ge": out = lib.symbols.arcflare_filter_ge_double(fPtr, c.f); break;
      }
    } else {
      const vBuf = cstr(c.s);
      const vPtr = ptr(vBuf);
      if (n.op === "eq") out = lib.symbols.arcflare_filter_eq_str(fPtr, vPtr);
      else if (n.op === "ne") out = lib.symbols.arcflare_filter_ne_str(fPtr, vPtr);
      else throw new TypeError(`Range operator '${n.op}' is not supported on strings`);
    }
    if (!out) throw lastError();
    return out;
  }
}

export function encodeBitsetView(filter: BitsetFilter): Uint8Array {
  const buf = new Uint8Array(40);
  const dv = new DataView(buf.buffer);
  const maxBits = filter.words.length * 64;
  const nBits = filter.nBits !== undefined && filter.nBits > 0 && filter.nBits <= maxBits ? filter.nBits : maxBits;
  dv.setInt32(0, 1, true); // ARCFLARE_FILTER_BITMASK
  dv.setInt32(4, 1, true); // ARCFLARE_FILTER_EXTERNAL
  dv.setInt32(8, filter.invert ? 1 : 0, true);
  dv.setBigUint64(16, filter.words.length > 0 ? BigInt(ptr(filter.words)) : 0n, true);
  dv.setBigUint64(24, BigInt(nBits), true);
  dv.setBigUint64(32, 0n, true);
  return buf;
}
