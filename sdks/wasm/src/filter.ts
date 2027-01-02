import { lastError, withScope } from "./memory.js";
import type { FilterValue, WasmModule } from "./types.js";

type FilterNode =
  | { op: "eq" | "ne" | "lt" | "le" | "gt" | "ge"; field: string; val: FilterValue }
  | { op: "between"; field: string; lo: number | bigint; hi: number | bigint }
  | { op: "in"; field: string; vals: FilterValue[] }
  | { op: "and" | "or"; left: Filter; right: Filter }
  | { op: "not"; inner: Filter };

function classifyValue(
  v: FilterValue,
): { kind: "int"; i: bigint } | { kind: "float"; f: number } | { kind: "str"; s: string } {
  if (typeof v === "string") return { kind: "str", s: v };
  if (typeof v === "bigint") return { kind: "int", i: v };
  if (typeof v === "number") {
    if (Number.isSafeInteger(v)) return { kind: "int", i: BigInt(v) };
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
  toWasm(mod: WasmModule, depth = 0): number {
    if (depth > 64) {
      throw new RangeError("arcflare-wasm: maximum Filter nesting depth (64) exceeded");
    }
    const n = this.node;
    if ("left" in n) {
      const op = n.op;
      const l = n.left.toWasm(mod, depth + 1);
      let r = 0;
      try {
        r = n.right.toWasm(mod, depth + 1);
        const out = op === "and" ? mod._af_wasm_filter_and(l, r) : mod._af_wasm_filter_or(l, r);
        if (!out) throw lastError(mod);
        return out;
      } finally {
        mod._af_wasm_filter_free(l);
        if (r) mod._af_wasm_filter_free(r);
      }
    } else if ("inner" in n) {
      const inner = n.inner.toWasm(mod, depth + 1);
      try {
        const out = mod._af_wasm_filter_not(inner);
        if (!out) throw lastError(mod);
        return out;
      } finally {
        mod._af_wasm_filter_free(inner);
      }
    } else {
      const leaf = n;
      return withScope(mod, (s) => {
        const fPtr = s.allocCString(leaf.field);
        if (leaf.op === "between") {
          const c1 = classifyValue(leaf.lo);
          const c2 = classifyValue(leaf.hi);
          let out = 0;
          if (c1.kind === "int" && c2.kind === "int") {
            out = mod._af_wasm_filter_between_int(fPtr, c1.i, c2.i);
          } else if (c1.kind !== "str" && c2.kind !== "str") {
            const d1 = c1.kind === "int" ? Number(c1.i) : c1.f;
            const d2 = c2.kind === "int" ? Number(c2.i) : c2.f;
            out = mod._af_wasm_filter_between_double(fPtr, d1, d2);
          } else {
            throw new TypeError("Filter.between requires numeric bounds");
          }
          if (!out) throw lastError(mod);
          return out;
        }

        if (leaf.op === "in") {
          if (leaf.vals.length === 0) {
            const out = mod._af_wasm_filter_in_int(fPtr, 0, 0);
            if (!out) throw lastError(mod);
            return out;
          }
          const first = classifyValue(leaf.vals[0]!);
          if (first.kind === "int") {
            const arr = new BigInt64Array(leaf.vals.length);
            for (let i = 0; i < leaf.vals.length; i++) {
              const c = classifyValue(leaf.vals[i]!);
              if (c.kind !== "int") throw new TypeError("Mixed types in Filter.in");
              arr[i] = c.i;
            }
            const out = mod._af_wasm_filter_in_int(fPtr, s.allocI64(arr), arr.length);
            if (!out) throw lastError(mod);
            return out;
          }
          if (first.kind === "float") {
            const arr = new Float64Array(leaf.vals.length);
            for (let i = 0; i < leaf.vals.length; i++) {
              const c = classifyValue(leaf.vals[i]!);
              if (c.kind === "str") throw new TypeError("Mixed types in Filter.in");
              arr[i] = c.kind === "int" ? Number(c.i) : c.f;
            }
            const out = mod._af_wasm_filter_in_double(fPtr, s.allocF64(arr), arr.length);
            if (!out) throw lastError(mod);
            return out;
          }
          const ptrs = new Uint32Array(leaf.vals.length);
          for (let i = 0; i < leaf.vals.length; i++) {
            const c = classifyValue(leaf.vals[i]!);
            if (c.kind !== "str") throw new TypeError("Mixed types in Filter.in");
            ptrs[i] = s.allocCString(c.s);
          }
          const out = mod._af_wasm_filter_in_str(fPtr, s.allocU32(ptrs), ptrs.length);
          if (!out) throw lastError(mod);
          return out;
        }

        const c = classifyValue(leaf.val);
        let out = 0;
        if (c.kind === "int") {
          switch (leaf.op) {
            case "eq": out = mod._af_wasm_filter_eq_int(fPtr, c.i); break;
            case "ne": out = mod._af_wasm_filter_ne_int(fPtr, c.i); break;
            case "lt": out = mod._af_wasm_filter_lt_int(fPtr, c.i); break;
            case "le": out = mod._af_wasm_filter_le_int(fPtr, c.i); break;
            case "gt": out = mod._af_wasm_filter_gt_int(fPtr, c.i); break;
            case "ge": out = mod._af_wasm_filter_ge_int(fPtr, c.i); break;
          }
        } else if (c.kind === "float") {
          switch (leaf.op) {
            case "eq": out = mod._af_wasm_filter_eq_double(fPtr, c.f); break;
            case "ne": out = mod._af_wasm_filter_ne_double(fPtr, c.f); break;
            case "lt": out = mod._af_wasm_filter_lt_double(fPtr, c.f); break;
            case "le": out = mod._af_wasm_filter_le_double(fPtr, c.f); break;
            case "gt": out = mod._af_wasm_filter_gt_double(fPtr, c.f); break;
            case "ge": out = mod._af_wasm_filter_ge_double(fPtr, c.f); break;
          }
        } else {
          const vPtr = s.allocCString(c.s);
          if (leaf.op === "eq") out = mod._af_wasm_filter_eq_str(fPtr, vPtr);
          else if (leaf.op === "ne") out = mod._af_wasm_filter_ne_str(fPtr, vPtr);
          else throw new TypeError(`Range operator '${leaf.op}' is not supported on strings`);
        }
        if (!out) throw lastError(mod);
        return out;
      });
    }
  }
}
