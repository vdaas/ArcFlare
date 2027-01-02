import { Filter } from "./filter.js";
import { lastError, withScope } from "./memory.js";
import {
  Metric,
  Quantization,
  ReorderMode,
  type BitsetFilter,
  type Config,
  type FilterValue,
  type SearchConfig,
  type SearchResult,
  type WasmModule,
} from "./types.js";

export interface SearchOptions extends SearchConfig {
  filter?: Filter;
  bitset?: BitsetFilter;
}

export interface SetIndexConfig {
  R?: number;
  nnK?: number;
  alpha?: number;
  sigBits?: number;
  nLandmark?: number;
  seed?: number | bigint;
}

function splitU64(v: number | bigint): [number, number] {
  const b = BigInt(v);
  return [Number(b & 0xffffffffn), Number((b >> 32n) & 0xffffffffn)];
}

function unpackSearchCfg(opts?: SearchConfig): {
  k: number;
  ef: number;
  nThreads: number;
  rerankN: number;
  termEps: number;
  adaptiveStop: number;
} {
  const k = Math.max(1, (opts?.k ?? 10) | 0);
  const adv = opts?.advanced;
  return {
    k,
    ef: (opts?.ef ?? 0) | 0,
    nThreads: (opts?.nThreads ?? 0) | 0,
    rerankN: (adv?.rerankN ?? 0) | 0,
    termEps: adv?.termEps ?? -1.0,
    adaptiveStop: adv?.adaptiveStop ?? 0.0,
  };
}

function checkedByteSize(count: number, elemBytes: number, label: string): number {
  if (!Number.isSafeInteger(count) || count < 0 || count * elemBytes > 0x7fffffff) {
    throw new RangeError(`arcflare-wasm: ${label} exceeds WASM allocation limit`);
  }
  return count * elemBytes;
}

function checkedBitsetBits(bitset: BitsetFilter): number {
  const maxBits = bitset.words.length * 64;
  const nBits = bitset.nBits === undefined ? maxBits : bitset.nBits;
  if (!Number.isSafeInteger(nBits) || nBits <= 0 || nBits > maxBits || nBits > 0xffffffff) {
    throw new RangeError(`arcflare-wasm: invalid bitset nBits ${nBits} (maxBits=${maxBits})`);
  }
  return nBits;
}

function readI64At(mod: WasmModule, bytePtr: number, count: number): BigInt64Array {
  const ptr = bytePtr >>> 0;
  if (mod.HEAP64) {
    return mod.HEAP64.slice(ptr >>> 3, (ptr >>> 3) + count);
  }
  const dv = new DataView(mod.HEAPU8.buffer, ptr, count * 8);
  const out = new BigInt64Array(count);
  for (let i = 0; i < count; i++) out[i] = dv.getBigInt64(i * 8, true);
  return out;
}

export interface ArcFlareWasmRuntime {
  readonly hasSimd128: boolean;
  readonly hasPthreads: boolean;
  readonly module: WasmModule;
  readonly Index: {
    new (cfg: Config): WasmIndex;
    fromBytes(bytes: Uint8Array): WasmIndex;
  };
  readonly SetIndex: {
    new (cfg?: SetIndexConfig): WasmSetIndex;
  };
}

export class WasmIndex {
  private handle: number;
  readonly dimension: number;
  readonly metric: Metric;

  /** @internal */
  constructor(
    private readonly mod: WasmModule,
    cfg: Config,
    existingHandle?: number,
  ) {
    if (existingHandle !== undefined) {
      this.handle = existingHandle;
      this.dimension = mod._af_wasm_dim(existingHandle);
      this.metric = mod._af_wasm_metric(existingHandle) as Metric;
      return;
    }
    if (!Number.isInteger(cfg.dimension) || cfg.dimension <= 0) {
      throw new RangeError(`arcflare-wasm: invalid dimension ${cfg.dimension}`);
    }
    const metric = cfg.metric ?? Metric.L2;
    if (metric === Metric.Hamming && cfg.dimension % 8 !== 0) {
      throw new RangeError(`arcflare-wasm: Hamming dimension ${cfg.dimension} must be a multiple of 8`);
    }
    const adv = cfg.advanced ?? {};
    const [seedLo, seedHi] = splitU64(adv.seed ?? 42);
    const h = mod._af_wasm_create(
      cfg.dimension | 0,
      metric | 0,
      (cfg.m ?? 24) | 0,
      (cfg.efConstruction ?? 200) | 0,
      (cfg.quantization ?? Quantization.Auto) | 0,
      adv.alpha ?? 1.0,
      (adv.m0 ?? 0) | 0,
      adv.keepPruned ? 1 : 0,
      (adv.pcaDim ?? -1) | 0,
      adv.reorder === false ? 0 : 1,
      (adv.reorderMode ?? ReorderMode.Auto) | 0,
      seedLo,
      seedHi,
      (adv.nThreads ?? 0) | 0,
    );
    if (!h) throw lastError(mod);
    this.handle = h;
    this.dimension = cfg.dimension;
    this.metric = metric;
  }

  private ensureOpen(): number {
    if (!this.handle) throw new Error("arcflare-wasm: index is closed");
    return this.handle;
  }

  get size(): number {
    if (!this.handle) return 0;
    return this.mod._af_wasm_size(this.handle);
  }

  get resolvedQuantization(): Quantization {
    return this.mod._af_wasm_resolved_quantization(this.ensureOpen()) as Quantization;
  }

  build(data: Float32Array): this {
    const h = this.ensureOpen();
    if (data.length === 0) return this;
    if (data.length % this.dimension !== 0) {
      throw new RangeError(`arcflare-wasm: data length ${data.length} is not a multiple of dim ${this.dimension}`);
    }
    const n = data.length / this.dimension;
    withScope(this.mod, (s) => {
      const p = s.allocF32(data);
      if (this.mod._af_wasm_build_f32(h, p, n) !== 0) throw lastError(this.mod);
    });
    return this;
  }

  buildUint8(data: Uint8Array): this {
    const h = this.ensureOpen();
    if (data.length === 0) return this;
    if (data.length % this.dimension !== 0) {
      throw new RangeError(`arcflare-wasm: data length ${data.length} is not a multiple of dim ${this.dimension}`);
    }
    const n = data.length / this.dimension;
    withScope(this.mod, (s) => {
      const p = s.allocU8(data);
      if (this.mod._af_wasm_build_u8(h, p, n) !== 0) throw lastError(this.mod);
    });
    return this;
  }

  buildBinary(data: Uint8Array): this {
    const h = this.ensureOpen();
    if (data.length === 0) return this;
    const rowBytes = this.dimension >> 3;
    if (rowBytes <= 0 || data.length % rowBytes !== 0) {
      throw new RangeError(`arcflare-wasm: binary data length ${data.length} is not a multiple of ${rowBytes}`);
    }
    const n = data.length / rowBytes;
    withScope(this.mod, (s) => {
      const p = s.allocU8(data);
      if (this.mod._af_wasm_build_binary(h, p, n) !== 0) throw lastError(this.mod);
    });
    return this;
  }

  buildOod(data: Float32Array | Uint8Array, learn: Float32Array, learnNbrs: Int32Array, kNbrs: number): this {
    const h = this.ensureOpen();
    if (data.length === 0 || data.length % this.dimension !== 0) {
      throw new RangeError(`arcflare-wasm: invalid data length ${data.length} for dim ${this.dimension}`);
    }
    if (!Number.isInteger(kNbrs) || kNbrs < 0) {
      throw new RangeError(`arcflare-wasm: invalid kNbrs ${kNbrs}`);
    }
    if (learn.length % this.dimension !== 0) {
      throw new RangeError(`arcflare-wasm: learn length ${learn.length} is not a multiple of dim ${this.dimension}`);
    }
    const n = data.length / this.dimension;
    const nLearn = learn.length > 0 && kNbrs > 0 ? learn.length / this.dimension : 0;
    if (nLearn > 0 && learnNbrs.length < nLearn * kNbrs) {
      throw new RangeError(`arcflare-wasm: learnNbrs length ${learnNbrs.length} < ${nLearn * kNbrs}`);
    }
    withScope(this.mod, (s) => {
      const lPtr = nLearn > 0 ? s.allocF32(learn) : 0;
      const nPtr = nLearn > 0 ? s.allocI32(learnNbrs) : 0;
      const rc =
        data instanceof Uint8Array
          ? this.mod._af_wasm_build_ood_u8(h, s.allocU8(data), n, lPtr, nLearn, nPtr, kNbrs | 0)
          : this.mod._af_wasm_build_ood_f32(h, s.allocF32(data), n, lPtr, nLearn, nPtr, kNbrs | 0);
      if (rc !== 0) throw lastError(this.mod);
    });
    return this;
  }

  insert(vec: Float32Array): number {
    const h = this.ensureOpen();
    if (vec.length !== this.dimension) {
      throw new RangeError(`arcflare-wasm: vector length ${vec.length} != dim ${this.dimension}`);
    }
    return withScope(this.mod, (s) => {
      const vp = s.allocF32(vec);
      const idp = s.alloc(4);
      if (this.mod._af_wasm_insert(h, vp, idp) !== 0) throw lastError(this.mod);
      return this.mod.HEAPU32[idp >>> 2]!;
    });
  }

  insertBatch(data: Float32Array, nThreads = 0): void {
    const h = this.ensureOpen();
    if (data.length === 0) return;
    if (data.length % this.dimension !== 0) {
      throw new RangeError(`arcflare-wasm: data length ${data.length} is not a multiple of dim ${this.dimension}`);
    }
    const n = data.length / this.dimension;
    withScope(this.mod, (s) => {
      if (this.mod._af_wasm_insert_batch(h, s.allocF32(data), n, nThreads | 0) !== 0) throw lastError(this.mod);
    });
  }

  insertBinary(vec: Uint8Array): number {
    const h = this.ensureOpen();
    const rowBytes = this.dimension >> 3;
    if (vec.length < rowBytes) {
      throw new RangeError(`arcflare-wasm: binary vec length ${vec.length} < ${rowBytes}`);
    }
    return withScope(this.mod, (s) => {
      const vp = s.allocU8(vec);
      const idp = s.alloc(4);
      if (this.mod._af_wasm_insert_binary(h, vp, idp) !== 0) throw lastError(this.mod);
      return this.mod.HEAPU32[idp >>> 2]!;
    });
  }

  update(id: number, vec: Float32Array): void {
    const h = this.ensureOpen();
    if (vec.length !== this.dimension) {
      throw new RangeError(`arcflare-wasm: vector length ${vec.length} != dim ${this.dimension}`);
    }
    withScope(this.mod, (s) => {
      if (this.mod._af_wasm_update(h, id >>> 0, s.allocF32(vec)) !== 0) throw lastError(this.mod);
    });
  }

  updateBinary(id: number, vec: Uint8Array): void {
    const h = this.ensureOpen();
    const rowBytes = this.dimension >> 3;
    if (vec.length < rowBytes) {
      throw new RangeError(`arcflare-wasm: binary vec length ${vec.length} < ${rowBytes}`);
    }
    withScope(this.mod, (s) => {
      if (this.mod._af_wasm_update_binary(h, id >>> 0, s.allocU8(vec)) !== 0) throw lastError(this.mod);
    });
  }

  remove(id: number): void {
    const h = this.ensureOpen();
    if (this.mod._af_wasm_remove(h, id >>> 0) !== 0) throw lastError(this.mod);
  }

  flush(): void {
    const h = this.ensureOpen();
    if (this.mod._af_wasm_flush(h) !== 0) throw lastError(this.mod);
  }

  rebalance(newM = 0, newEfConstruction = 0): void {
    const h = this.ensureOpen();
    if (this.mod._af_wasm_rebalance(h, newM >>> 0, newEfConstruction >>> 0) !== 0) throw lastError(this.mod);
  }

  setAttrInt(id: number, field: string, val: number | bigint): void {
    const h = this.ensureOpen();
    withScope(this.mod, (s) => {
      if (this.mod._af_wasm_set_attr_int(h, id >>> 0, s.allocCString(field), BigInt(val)) !== 0) {
        throw lastError(this.mod);
      }
    });
  }

  setAttrFloat(id: number, field: string, val: number): void {
    const h = this.ensureOpen();
    withScope(this.mod, (s) => {
      if (this.mod._af_wasm_set_attr_double(h, id >>> 0, s.allocCString(field), val) !== 0) {
        throw lastError(this.mod);
      }
    });
  }

  setAttrString(id: number, field: string, val: string): void {
    const h = this.ensureOpen();
    withScope(this.mod, (s) => {
      if (this.mod._af_wasm_set_attr_str(h, id >>> 0, s.allocCString(field), s.allocCString(val)) !== 0) {
        throw lastError(this.mod);
      }
    });
  }

  setAttr(id: number, field: string, val: FilterValue): void {
    if (typeof val === "string") this.setAttrString(id, field, val);
    else if (typeof val === "bigint" || (typeof val === "number" && Number.isSafeInteger(val))) {
      this.setAttrInt(id, field, val);
    } else if (typeof val === "number") {
      this.setAttrFloat(id, field, val);
    } else {
      throw new TypeError(`Unsupported attribute type: ${typeof val}`);
    }
  }

  setAttrs(id: number, attrs: Record<string, FilterValue>): void {
    for (const [k, v] of Object.entries(attrs)) this.setAttr(id, k, v);
  }

  removeAttrs(id: number): void {
    const h = this.ensureOpen();
    if (this.mod._af_wasm_remove_attrs(h, id >>> 0) !== 0) throw lastError(this.mod);
  }

  search(query: Float32Array, opts?: SearchOptions): SearchResult[] {
    const h = this.ensureOpen();
    if (query.length < this.dimension) {
      throw new RangeError(`arcflare-wasm: query length ${query.length} < dim ${this.dimension}`);
    }
    const cfg = unpackSearchCfg(opts);
    const idBytes = checkedByteSize(cfg.k, 4, "search ids buffer");
    const distBytes = checkedByteSize(cfg.k, 4, "search dists buffer");
    return withScope(this.mod, (s) => {
      const qp = s.allocF32(query);
      const idsp = s.alloc(idBytes);
      const distsp = s.alloc(distBytes);
      if (opts?.filter) {
        const fp = opts.filter.toWasm(this.mod);
        try {
          const rc = this.mod._af_wasm_query_filter_flat(
            h,
            qp,
            fp,
            cfg.k,
            cfg.ef,
            cfg.nThreads,
            cfg.rerankN,
            cfg.termEps,
            cfg.adaptiveStop,
            idsp,
            distsp,
          );
          if (rc !== 0) throw lastError(this.mod);
        } finally {
          this.mod._af_wasm_filter_free(fp);
        }
      } else if (opts?.bitset) {
        const nBits = checkedBitsetBits(opts.bitset);
        const wp = s.allocU64(opts.bitset.words);
        const rc = this.mod._af_wasm_query_bitset_flat(
          h,
          qp,
          wp,
          nBits,
          opts.bitset.invert ? 1 : 0,
          cfg.k,
          cfg.ef,
          cfg.nThreads,
          cfg.rerankN,
          cfg.termEps,
          cfg.adaptiveStop,
          idsp,
          distsp,
        );
        if (rc !== 0) throw lastError(this.mod);
      } else {
        const rc = this.mod._af_wasm_query_flat(
          h,
          qp,
          cfg.k,
          cfg.ef,
          cfg.nThreads,
          cfg.rerankN,
          cfg.termEps,
          cfg.adaptiveStop,
          idsp,
          distsp,
        );
        if (rc !== 0) throw lastError(this.mod);
      }
      const ids = this.mod.HEAPU32.slice(idsp >>> 2, (idsp >>> 2) + cfg.k);
      const dists = this.mod.HEAPF32.slice(distsp >>> 2, (distsp >>> 2) + cfg.k);
      const out: SearchResult[] = [];
      for (let i = 0; i < cfg.k; i++) {
        if (ids[i]! === 0xffffffff) break;
        out.push({ id: ids[i]!, distance: dists[i]! });
      }
      return out;
    });
  }

  searchBatch(queries: Float32Array, nq: number, opts?: SearchOptions): SearchResult[][] {
    const h = this.ensureOpen();
    if (!Number.isInteger(nq) || nq < 0 || nq > 0xffffffff) {
      throw new RangeError(`arcflare-wasm: invalid nq ${nq}`);
    }
    if (nq === 0) return [];
    if (queries.length < nq * this.dimension) {
      throw new RangeError(`arcflare-wasm: queries length ${queries.length} < ${nq * this.dimension}`);
    }
    const cfg = unpackSearchCfg(opts);
    const total = nq * cfg.k;
    const idBytes = checkedByteSize(total, 4, "searchBatch ids buffer");
    const distBytes = checkedByteSize(total, 4, "searchBatch dists buffer");
    return withScope(this.mod, (s) => {
      const qp = s.allocF32(queries);
      const idsp = s.alloc(idBytes);
      const distsp = s.alloc(distBytes);
      if (opts?.filter) {
        const fp = opts.filter.toWasm(this.mod);
        try {
          const rc = this.mod._af_wasm_query_batch_filter_flat(
            h,
            qp,
            nq,
            fp,
            cfg.k,
            cfg.ef,
            cfg.nThreads,
            cfg.rerankN,
            cfg.termEps,
            cfg.adaptiveStop,
            idsp,
            distsp,
          );
          if (rc !== 0) throw lastError(this.mod);
        } finally {
          this.mod._af_wasm_filter_free(fp);
        }
      } else if (opts?.bitset) {
        const nBits = checkedBitsetBits(opts.bitset);
        const wp = s.allocU64(opts.bitset.words);
        const rc = this.mod._af_wasm_query_batch_bitset_flat(
          h,
          qp,
          nq,
          wp,
          nBits,
          opts.bitset.invert ? 1 : 0,
          cfg.k,
          cfg.ef,
          cfg.nThreads,
          cfg.rerankN,
          cfg.termEps,
          cfg.adaptiveStop,
          idsp,
          distsp,
        );
        if (rc !== 0) throw lastError(this.mod);
      } else {
        const rc = this.mod._af_wasm_query_batch_flat(
          h,
          qp,
          nq,
          cfg.k,
          cfg.ef,
          cfg.nThreads,
          cfg.rerankN,
          cfg.termEps,
          cfg.adaptiveStop,
          idsp,
          distsp,
        );
        if (rc !== 0) throw lastError(this.mod);
      }
      const ids = this.mod.HEAPU32.slice(idsp >>> 2, (idsp >>> 2) + total);
      const dists = this.mod.HEAPF32.slice(distsp >>> 2, (distsp >>> 2) + total);
      const res: SearchResult[][] = new Array(nq);
      for (let i = 0; i < nq; i++) {
        const row: SearchResult[] = [];
        const base = i * cfg.k;
        for (let j = 0; j < cfg.k; j++) {
          const id = ids[base + j]!;
          if (id === 0xffffffff) break;
          row.push({ id, distance: dists[base + j]! });
        }
        res[i] = row;
      }
      return res;
    });
  }

  searchBinary(query: Uint8Array, opts?: SearchOptions): SearchResult[] {
    const h = this.ensureOpen();
    const rowBytes = this.dimension >> 3;
    if (query.length < rowBytes) {
      throw new RangeError(`arcflare-wasm: binary query length ${query.length} < ${rowBytes}`);
    }
    const cfg = unpackSearchCfg(opts);
    const idBytes = checkedByteSize(cfg.k, 8, "searchBinary ids buffer");
    const distBytes = checkedByteSize(cfg.k, 4, "searchBinary dists buffer");
    return withScope(this.mod, (s) => {
      const qp = s.allocU8(query);
      const idsp = s.alloc(idBytes);
      const distsp = s.alloc(distBytes);
      if (opts?.filter) {
        const fp = opts.filter.toWasm(this.mod);
        try {
          const rc = this.mod._af_wasm_query_binary_filter_flat(
            h,
            qp,
            fp,
            cfg.k,
            cfg.ef,
            cfg.nThreads,
            cfg.rerankN,
            cfg.termEps,
            cfg.adaptiveStop,
            idsp,
            distsp,
          );
          if (rc !== 0) throw lastError(this.mod);
        } finally {
          this.mod._af_wasm_filter_free(fp);
        }
      } else if (opts?.bitset) {
        const nBits = checkedBitsetBits(opts.bitset);
        const wp = s.allocU64(opts.bitset.words);
        const rc = this.mod._af_wasm_query_binary_bitset_flat(
          h,
          qp,
          wp,
          nBits,
          opts.bitset.invert ? 1 : 0,
          cfg.k,
          cfg.ef,
          cfg.nThreads,
          cfg.rerankN,
          cfg.termEps,
          cfg.adaptiveStop,
          idsp,
          distsp,
        );
        if (rc !== 0) throw lastError(this.mod);
      } else {
        const rc = this.mod._af_wasm_query_binary_flat(
          h,
          qp,
          cfg.k,
          cfg.ef,
          cfg.nThreads,
          cfg.rerankN,
          cfg.termEps,
          cfg.adaptiveStop,
          idsp,
          distsp,
        );
        if (rc !== 0) throw lastError(this.mod);
      }
      const ids = readI64At(this.mod, idsp, cfg.k);
      const dists = this.mod.HEAPU32.slice(distsp >>> 2, (distsp >>> 2) + cfg.k);
      const out: SearchResult[] = [];
      for (let i = 0; i < cfg.k; i++) {
        if (ids[i]! < 0n) break;
        out.push({ id: Number(ids[i]!), distance: dists[i]! });
      }
      return out;
    });
  }

  searchBinaryBatch(queries: Uint8Array, nq: number, opts?: SearchOptions): SearchResult[][] {
    const h = this.ensureOpen();
    if (!Number.isInteger(nq) || nq < 0 || nq > 0xffffffff) {
      throw new RangeError(`arcflare-wasm: invalid nq ${nq}`);
    }
    if (nq === 0) return [];
    const rowBytes = this.dimension >> 3;
    if (queries.length < nq * rowBytes) {
      throw new RangeError(`arcflare-wasm: binary queries length ${queries.length} < ${nq * rowBytes}`);
    }
    const cfg = unpackSearchCfg(opts);
    const total = nq * cfg.k;
    const idBytes = checkedByteSize(total, 8, "searchBinaryBatch ids buffer");
    const distBytes = checkedByteSize(total, 4, "searchBinaryBatch dists buffer");
    return withScope(this.mod, (s) => {
      const qp = s.allocU8(queries);
      const idsp = s.alloc(idBytes);
      const distsp = s.alloc(distBytes);
      if (opts?.filter) {
        const fp = opts.filter.toWasm(this.mod);
        try {
          const rc = this.mod._af_wasm_query_binary_batch_filter_flat(
            h,
            qp,
            nq,
            fp,
            cfg.k,
            cfg.ef,
            cfg.nThreads,
            cfg.rerankN,
            cfg.termEps,
            cfg.adaptiveStop,
            idsp,
            distsp,
          );
          if (rc !== 0) throw lastError(this.mod);
        } finally {
          this.mod._af_wasm_filter_free(fp);
        }
      } else if (opts?.bitset) {
        const nBits = checkedBitsetBits(opts.bitset);
        const wp = s.allocU64(opts.bitset.words);
        const rc = this.mod._af_wasm_query_binary_batch_bitset_flat(
          h,
          qp,
          nq,
          wp,
          nBits,
          opts.bitset.invert ? 1 : 0,
          cfg.k,
          cfg.ef,
          cfg.nThreads,
          cfg.rerankN,
          cfg.termEps,
          cfg.adaptiveStop,
          idsp,
          distsp,
        );
        if (rc !== 0) throw lastError(this.mod);
      } else {
        const rc = this.mod._af_wasm_query_binary_batch_flat(
          h,
          qp,
          nq,
          cfg.k,
          cfg.ef,
          cfg.nThreads,
          cfg.rerankN,
          cfg.termEps,
          cfg.adaptiveStop,
          idsp,
          distsp,
        );
        if (rc !== 0) throw lastError(this.mod);
      }
      const ids = readI64At(this.mod, idsp, total);
      const dists = this.mod.HEAPU32.slice(distsp >>> 2, (distsp >>> 2) + total);
      const res: SearchResult[][] = new Array(nq);
      for (let i = 0; i < nq; i++) {
        const row: SearchResult[] = [];
        const base = i * cfg.k;
        for (let j = 0; j < cfg.k; j++) {
          const id = ids[base + j]!;
          if (id < 0n) break;
          row.push({ id: Number(id), distance: dists[base + j]! });
        }
        res[i] = row;
      }
      return res;
    });
  }

  saveToBytes(): Uint8Array {
    const h = this.ensureOpen();
    return withScope(this.mod, (s) => {
      const ptrPtr = s.alloc(4);
      const lenPtr = s.alloc(4);
      if (this.mod._af_wasm_save_bytes(h, ptrPtr, lenPtr) !== 0) throw lastError(this.mod);
      const dataPtr = this.mod.HEAPU32[ptrPtr >>> 2]! >>> 0;
      const dataLen = this.mod.HEAPU32[lenPtr >>> 2]! >>> 0;
      try {
        return this.mod.HEAPU8.slice(dataPtr, dataPtr + dataLen);
      } finally {
        if (dataPtr) this.mod._free(dataPtr);
      }
    });
  }

  close(): void {
    if (this.handle) {
      this.mod._af_wasm_free(this.handle);
      this.handle = 0;
    }
  }

  [Symbol.dispose](): void {
    this.close();
  }
}

export class WasmSetIndex {
  private handle: number;

  /** @internal */
  constructor(
    private readonly mod: WasmModule,
    cfg: SetIndexConfig = {},
  ) {
    const [seedLo, seedHi] = splitU64(cfg.seed ?? 42);
    const h = mod._af_wasm_set_new(
      (cfg.R ?? 32) | 0,
      (cfg.nnK ?? 20) | 0,
      cfg.alpha ?? 1.2,
      (cfg.sigBits ?? 128) | 0,
      (cfg.nLandmark ?? 64) | 0,
      seedLo,
      seedHi,
    );
    if (!h) throw lastError(mod);
    this.handle = h;
  }

  private ensureOpen(): number {
    if (!this.handle) throw new Error("arcflare-wasm: set index is closed");
    return this.handle;
  }

  get size(): number {
    if (!this.handle) return 0;
    return this.mod._af_wasm_set_size(this.handle);
  }

  build(offsets: BigUint64Array, items: Uint32Array, nThreads = 0): this {
    const h = this.ensureOpen();
    if (offsets.length === 0) return this;
    const n = offsets.length - 1;
    if (offsets[0] !== 0n) {
      throw new RangeError(`arcflare-wasm: offsets[0] must be 0n, got ${offsets[0]}`);
    }
    for (let i = 0; i < n; i++) {
      if (offsets[i]! > offsets[i + 1]!) {
        throw new RangeError(`arcflare-wasm: offsets must be non-decreasing at index ${i}`);
      }
    }
    if (offsets[n]! > BigInt(items.length)) {
      throw new RangeError(`arcflare-wasm: offsets[${n}] (${offsets[n]}) exceeds items length (${items.length})`);
    }
    withScope(this.mod, (s) => {
      const op = s.allocU64(offsets);
      const ip = s.allocU32(items);
      if (this.mod._af_wasm_set_build(h, op, ip, n, items.length, nThreads | 0) !== 0) throw lastError(this.mod);
    });
    return this;
  }

  search(query: Uint32Array, k = 10, ef = 64, rerank = 64, nEntry = 4): SearchResult[] {
    const h = this.ensureOpen();
    const kk = Math.max(1, k | 0);
    const idBytes = checkedByteSize(kk, 4, "SetIndex.search ids buffer");
    const distBytes = checkedByteSize(kk, 4, "SetIndex.search dists buffer");
    return withScope(this.mod, (s) => {
      const qp = s.allocU32(query);
      const idsp = s.alloc(idBytes);
      const distsp = s.alloc(distBytes);
      const got = this.mod._af_wasm_set_search(
        h,
        qp,
        query.length,
        kk,
        ef | 0,
        rerank | 0,
        nEntry | 0,
        idsp,
        distsp,
      );
      if (got < 0) throw lastError(this.mod);
      const ids = this.mod.HEAPU32.slice(idsp >>> 2, (idsp >>> 2) + got);
      const dists = this.mod.HEAPF32.slice(distsp >>> 2, (distsp >>> 2) + got);
      const out: SearchResult[] = new Array(got);
      for (let i = 0; i < got; i++) {
        out[i] = { id: ids[i]!, distance: dists[i]! };
      }
      return out;
    });
  }

  close(): void {
    if (this.handle) {
      this.mod._af_wasm_set_free(this.handle);
      this.handle = 0;
    }
  }

  [Symbol.dispose](): void {
    this.close();
  }
}

export function createRuntime(mod: WasmModule): ArcFlareWasmRuntime {
  const BoundIndex = class extends WasmIndex {
    constructor(cfg: Config, existingHandle?: number) {
      super(mod, cfg, existingHandle);
    }
    static fromBytes(bytes: Uint8Array): WasmIndex {
      if (bytes.byteLength === 0) throw new RangeError("arcflare-wasm: empty archive buffer");
      return withScope(mod, (s) => {
        const p = s.allocU8(bytes);
        const h = mod._af_wasm_load_bytes(p, bytes.byteLength);
        if (!h) throw lastError(mod);
        return new WasmIndex(mod, { dimension: mod._af_wasm_dim(h) }, h);
      });
    }
  };

  const BoundSetIndex = class extends WasmSetIndex {
    constructor(cfg: SetIndexConfig = {}) {
      super(mod, cfg);
    }
  };

  return {
    hasSimd128: mod._af_wasm_has_simd128() !== 0,
    hasPthreads: mod._af_wasm_has_pthreads() !== 0,
    module: mod,
    Index: BoundIndex,
    SetIndex: BoundSetIndex,
  };
}
