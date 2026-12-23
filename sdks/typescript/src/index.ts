import { ptr, type Pointer } from "bun:ffi";
import { cstr, lastError, lib, ptrOrNull } from "./ffi.ts";
import { encodeBitsetView, Filter, type BitsetFilter, type FilterValue } from "./filter.ts";

export { Filter, type BitsetFilter, type FilterValue };

export enum Metric {
  L2 = 0,
  Cosine = 1,
  InnerProduct = 2,
  Hamming = 3,
}

export enum Quantization {
  Auto = 0,
  Sq4u = 1,
  PerDimSq8 = 2,
  Fp16 = 3,
  RaBitQ1 = 4,
  RaBitQ4 = 5,
  Uint7 = 6,
}

export enum ReorderMode {
  Auto = 0,
  None = 1,
  Bfs = 2,
  Rcm = 3,
  Gorder = 4,
}

export interface AdvancedConfig {
  alpha?: number;
  m0?: number;
  upperM?: number;
  keepPruned?: boolean;
  pcaDim?: number;
  reorder?: boolean;
  reorderMode?: ReorderMode;
  seed?: number | bigint;
  nThreads?: number;
  batchSize?: number;
  kClusters?: number;
  nEntryPoints?: number;
  nClusterSeeds?: number;
  oodKUse?: number;
  oodMaxExtraDeg?: number;
  oodMaxTotalDeg?: number;
}

export interface Config {
  dimension: number;
  metric?: Metric;
  m?: number;
  efConstruction?: number;
  quantization?: Quantization;
  advanced?: AdvancedConfig;
}

export interface AdvancedSearchConfig {
  rerankN?: number;
  termEps?: number;
  hnswSeed?: boolean;
  pf2hop?: boolean;
  nProbe?: number;
  maxVisits?: number;
  rerankFactor?: number;
  nClusterProbe?: number;
  nClusterSeeds?: number;
  capClusterMembers?: number;
  adaptiveProbeRatio?: number;
  presortSeedMult?: number;
  scanReorder?: number;
}

export interface SearchConfig {
  k?: number;
  ef?: number;
  nThreads?: number;
  advanced?: AdvancedSearchConfig;
}

export interface SearchOptions extends SearchConfig {
  filter?: Filter;
  bitset?: BitsetFilter;
}

export interface SearchResult {
  id: number;
  distance: number;
}

function encodeConfig(cfg: Config): Uint8Array {
  const buf = new Uint8Array(96);
  const dv = new DataView(buf.buffer);
  const adv = cfg.advanced ?? {};
  dv.setInt32(0, cfg.dimension | 0, true);
  dv.setInt32(4, (cfg.metric ?? Metric.L2) | 0, true);
  dv.setInt32(8, (cfg.m ?? 24) | 0, true);
  dv.setInt32(12, (cfg.efConstruction ?? 200) | 0, true);
  dv.setInt32(16, (cfg.quantization ?? Quantization.Auto) | 0, true);

  const base = 24;
  dv.setFloat32(base + 0, adv.alpha ?? 1.0, true);
  dv.setInt32(base + 4, (adv.m0 ?? 0) | 0, true);
  dv.setInt32(base + 8, (adv.upperM ?? 16) | 0, true);
  dv.setInt32(base + 12, adv.keepPruned ? 1 : 0, true);
  dv.setInt32(base + 16, (adv.pcaDim ?? -1) | 0, true);
  dv.setInt32(base + 20, adv.reorder === false ? 0 : 1, true);
  dv.setInt32(base + 24, (adv.reorderMode ?? ReorderMode.Auto) | 0, true);
  dv.setBigUint64(base + 32, BigInt(adv.seed ?? 42), true);
  dv.setInt32(base + 40, (adv.nThreads ?? 0) | 0, true);
  dv.setInt32(base + 44, (adv.batchSize ?? 50000) | 0, true);
  dv.setInt32(base + 48, (adv.kClusters ?? 32) | 0, true);
  dv.setInt32(base + 52, (adv.nEntryPoints ?? 8) | 0, true);
  dv.setInt32(base + 56, (adv.nClusterSeeds ?? 32) | 0, true);
  dv.setInt32(base + 60, (adv.oodKUse ?? 0) | 0, true);
  dv.setInt32(base + 64, (adv.oodMaxExtraDeg ?? 0) | 0, true);
  dv.setInt32(base + 68, (adv.oodMaxTotalDeg ?? 0) | 0, true);
  return buf;
}

function encodeSearchConfig(sc?: SearchConfig): { buf: Uint8Array; k: number } {
  const k = Math.max(1, (sc?.k ?? 10) | 0);
  const buf = new Uint8Array(64);
  const dv = new DataView(buf.buffer);
  const adv = sc?.advanced ?? {};
  dv.setInt32(0, k, true);
  dv.setInt32(4, (sc?.ef ?? 0) | 0, true);
  dv.setInt32(8, (sc?.nThreads ?? 0) | 0, true);

  const base = 12;
  dv.setInt32(base + 0, (adv.rerankN ?? 0) | 0, true);
  dv.setFloat32(base + 4, adv.termEps ?? -1.0, true);
  dv.setInt32(base + 8, adv.hnswSeed === false ? 0 : 1, true);
  dv.setInt32(base + 12, adv.pf2hop === false ? 0 : 1, true);
  dv.setInt32(base + 16, (adv.nProbe ?? 1) | 0, true);
  dv.setInt32(base + 20, (adv.maxVisits ?? 0) | 0, true);
  dv.setInt32(base + 24, (adv.rerankFactor ?? 0) | 0, true);
  dv.setInt32(base + 28, (adv.nClusterProbe ?? 0) | 0, true);
  dv.setInt32(base + 32, (adv.nClusterSeeds ?? 0) | 0, true);
  dv.setInt32(base + 36, (adv.capClusterMembers ?? 0) | 0, true);
  dv.setFloat32(base + 40, adv.adaptiveProbeRatio ?? 0.0, true);
  dv.setInt32(base + 44, (adv.presortSeedMult ?? 0) | 0, true);
  dv.setInt32(base + 48, (adv.scanReorder ?? -1) | 0, true);
  return { buf, k };
}

function decodeResults(buf: Uint8Array, count: number): SearchResult[] {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const out: SearchResult[] = new Array(count);
  for (let i = 0; i < count; i++) {
    out[i] = { id: dv.getUint32(i * 8, true), distance: dv.getFloat32(i * 8 + 4, true) };
  }
  return out;
}

export class Index implements Disposable {
  private handle: Pointer | null;
  readonly dimension: number;

  constructor(cfg: Config);
  /** @internal */
  constructor(cfg: Config, handle: Pointer);
  constructor(cfg: Config, handle?: Pointer) {
    if (handle !== undefined) {
      this.handle = handle;
      this.dimension = cfg.dimension;
      return;
    }
    if (!Number.isInteger(cfg.dimension) || cfg.dimension <= 0) {
      throw new RangeError(`arcflare: invalid dimension ${cfg.dimension}`);
    }
    const raw = encodeConfig(cfg);
    const p = lib.symbols.arcflare_create(ptr(raw));
    if (!p) throw lastError();
    this.handle = p;
    this.dimension = cfg.dimension;
  }

  static load(dir: string): Index {
    const outPtr = new BigUint64Array(1);
    const dBuf = cstr(dir);
    if (lib.symbols.arcflare_load(ptr(outPtr), ptr(dBuf)) !== 0 || outPtr[0] === 0n) {
      throw lastError();
    }
    const h = Number(outPtr[0]) as Pointer;
    const dim = lib.symbols.arcflare_dim(h);
    return new Index({ dimension: dim }, h);
  }

  private ensureOpen(): Pointer {
    if (!this.handle) throw new Error("arcflare: index is closed");
    return this.handle;
  }

  get size(): number {
    if (!this.handle) return 0;
    return Number(lib.symbols.arcflare_size(this.handle));
  }

  build(data: Float32Array): this {
    const h = this.ensureOpen();
    if (data.length === 0) return this;
    if (data.length % this.dimension !== 0) {
      throw new RangeError(`arcflare: data length ${data.length} is not a multiple of dim ${this.dimension}`);
    }
    const n = BigInt(data.length / this.dimension);
    if (lib.symbols.arcflare_build_f32(h, ptr(data), n) !== 0) throw lastError();
    return this;
  }

  buildUint8(data: Uint8Array): this {
    const h = this.ensureOpen();
    if (data.length === 0) return this;
    if (data.length % this.dimension !== 0) {
      throw new RangeError(`arcflare: data length ${data.length} is not a multiple of dim ${this.dimension}`);
    }
    const n = BigInt(data.length / this.dimension);
    if (lib.symbols.arcflare_build_u8(h, ptr(data), n) !== 0) throw lastError();
    return this;
  }

  buildBinary(data: Uint8Array): this {
    const h = this.ensureOpen();
    if (data.length === 0) return this;
    const rowBytes = this.dimension >> 3;
    if (rowBytes <= 0 || data.length % rowBytes !== 0) {
      throw new RangeError(`arcflare: binary data length ${data.length} is not a multiple of ${rowBytes}`);
    }
    const n = BigInt(data.length / rowBytes);
    if (lib.symbols.arcflare_build_binary(h, ptr(data), n) !== 0) throw lastError();
    return this;
  }

  buildOod(data: Float32Array | Uint8Array, learn: Float32Array, learnNbrs: Int32Array, kNbrs: number): this {
    const h = this.ensureOpen();
    if (data.length === 0 || data.length % this.dimension !== 0) {
      throw new RangeError(`arcflare: invalid data length ${data.length} for dim ${this.dimension}`);
    }
    const n = BigInt(data.length / this.dimension);
    const nLearn = learn.length > 0 && kNbrs > 0 ? BigInt(Math.floor(learn.length / this.dimension)) : 0n;
    const lPtr = nLearn > 0n ? ptr(learn) : 0;
    const nPtr = nLearn > 0n ? ptr(learnNbrs) : 0;
    const rc =
      data instanceof Uint8Array
        ? lib.symbols.arcflare_build_ood_u8(h, ptr(data), n, lPtr, nLearn, nPtr, kNbrs | 0)
        : lib.symbols.arcflare_build_ood_f32(h, ptr(data), n, lPtr, nLearn, nPtr, kNbrs | 0);
    if (rc !== 0) throw lastError();
    return this;
  }

  insert(vec: Float32Array): number {
    const h = this.ensureOpen();
    if (vec.length !== this.dimension) {
      throw new RangeError(`arcflare: vector length ${vec.length} != dim ${this.dimension}`);
    }
    const idOut = new Uint32Array(1);
    if (lib.symbols.arcflare_insert(h, ptr(vec), ptr(idOut)) !== 0) throw lastError();
    return idOut[0]!;
  }

  insertBatch(data: Float32Array, nThreads = 0): void {
    const h = this.ensureOpen();
    if (data.length === 0) return;
    if (data.length % this.dimension !== 0) {
      throw new RangeError(`arcflare: data length ${data.length} is not a multiple of dim ${this.dimension}`);
    }
    const n = BigInt(data.length / this.dimension);
    if (lib.symbols.arcflare_insert_batch(h, ptr(data), n, nThreads | 0) !== 0) throw lastError();
  }

  insertBinary(vec: Uint8Array): number {
    const h = this.ensureOpen();
    const rowBytes = this.dimension >> 3;
    if (vec.length < rowBytes) {
      throw new RangeError(`arcflare: binary vec length ${vec.length} < ${rowBytes}`);
    }
    const idOut = new Uint32Array(1);
    if (lib.symbols.arcflare_insert_binary(h, ptr(vec), ptr(idOut)) !== 0) throw lastError();
    return idOut[0]!;
  }

  remove(id: number): void {
    const h = this.ensureOpen();
    if (lib.symbols.arcflare_remove(h, id >>> 0) !== 0) throw lastError();
  }

  setAttrInt(id: number, field: string, val: number | bigint): void {
    const h = this.ensureOpen();
    const fBuf = cstr(field);
    if (lib.symbols.arcflare_set_attr_int(h, id >>> 0, ptr(fBuf), BigInt(val)) !== 0) throw lastError();
  }

  setAttrFloat(id: number, field: string, val: number): void {
    const h = this.ensureOpen();
    const fBuf = cstr(field);
    if (lib.symbols.arcflare_set_attr_double(h, id >>> 0, ptr(fBuf), val) !== 0) throw lastError();
  }

  setAttrString(id: number, field: string, val: string): void {
    const h = this.ensureOpen();
    const fBuf = cstr(field);
    const vBuf = cstr(val);
    if (lib.symbols.arcflare_set_attr_str(h, id >>> 0, ptr(fBuf), ptr(vBuf)) !== 0) throw lastError();
  }

  setAttr(id: number, field: string, val: FilterValue): void {
    if (typeof val === "string") this.setAttrString(id, field, val);
    else if (typeof val === "bigint" || (typeof val === "number" && Number.isInteger(val))) this.setAttrInt(id, field, val);
    else if (typeof val === "number") this.setAttrFloat(id, field, val);
    else throw new TypeError(`Unsupported attribute type: ${typeof val}`);
  }

  setAttrs(id: number, attrs: Record<string, FilterValue>): void {
    for (const [k, v] of Object.entries(attrs)) this.setAttr(id, k, v);
  }

  removeAttrs(id: number): void {
    const h = this.ensureOpen();
    if (lib.symbols.arcflare_remove_attrs(h, id >>> 0) !== 0) throw lastError();
  }

  search(query: Float32Array, opts?: SearchOptions): SearchResult[] {
    const h = this.ensureOpen();
    if (query.length < this.dimension) {
      throw new RangeError(`arcflare: query length ${query.length} < dim ${this.dimension}`);
    }
    const { buf: scBuf, k } = encodeSearchConfig(opts);

    if (opts?.filter) {
      const cf = opts.filter.toC();
      try {
        const out = new Uint8Array(k * 8);
        const got = lib.symbols.arcflare_query_filter(h, ptr(query), cf, ptr(scBuf), ptr(out));
        if (got < 0) throw lastError();
        return decodeResults(out, got);
      } finally {
        lib.symbols.arcflare_filter_free(cf);
      }
    }

    if (opts?.bitset) {
      const fv = encodeBitsetView(opts.bitset);
      const ids = new Uint32Array(k);
      const dists = new Float32Array(k);
      if (lib.symbols.arcflare_query_filtered_flat(h, ptr(query), ptr(fv), ptr(scBuf), ptr(ids), ptr(dists)) !== 0) {
        throw lastError();
      }
      const res: SearchResult[] = [];
      for (let i = 0; i < k; i++) {
        if (ids[i]! === 0xffffffff) break;
        res.push({ id: ids[i]!, distance: dists[i]! });
      }
      return res;
    }

    const out = new Uint8Array(k * 8);
    const got = lib.symbols.arcflare_query(h, ptr(query), ptr(scBuf), ptr(out));
    if (got < 0) throw lastError();
    return decodeResults(out, got);
  }

  searchBatch(queries: Float32Array, nq: number, opts?: SearchOptions): SearchResult[][] {
    const h = this.ensureOpen();
    if (nq <= 0) return [];
    if (queries.length < nq * this.dimension) {
      throw new RangeError(`arcflare: queries length ${queries.length} < ${nq * this.dimension}`);
    }
    const { buf: scBuf, k } = encodeSearchConfig(opts);

    if (opts?.filter || opts?.bitset) {
      const ids = new Uint32Array(nq * k);
      const dists = new Float32Array(nq * k);
      if (opts.filter) {
        const cf = opts.filter.toC();
        try {
          if (lib.symbols.arcflare_query_batch_filter(h, ptr(queries), BigInt(nq), cf, ptr(scBuf), ptr(ids), ptr(dists)) !== 0) {
            throw lastError();
          }
        } finally {
          lib.symbols.arcflare_filter_free(cf);
        }
      } else if (opts.bitset) {
        const fv = encodeBitsetView(opts.bitset);
        if (
          lib.symbols.arcflare_query_batch_filtered_flat(
            h,
            ptr(queries),
            BigInt(nq),
            ptr(fv),
            1n,
            ptr(scBuf),
            ptr(ids),
            ptr(dists)
          ) !== 0
        ) {
          throw lastError();
        }
      }
      const res: SearchResult[][] = new Array(nq);
      for (let i = 0; i < nq; i++) {
        const row: SearchResult[] = [];
        const base = i * k;
        for (let j = 0; j < k; j++) {
          const id = ids[base + j]!;
          if (id === 0xffffffff) break;
          row.push({ id, distance: dists[base + j]! });
        }
        res[i] = row;
      }
      return res;
    }

    const out = new Uint8Array(nq * k * 8);
    if (lib.symbols.arcflare_query_batch(h, ptr(queries), BigInt(nq), ptr(scBuf), ptr(out)) !== 0) {
      throw lastError();
    }
    const dv = new DataView(out.buffer);
    const res: SearchResult[][] = new Array(nq);
    for (let i = 0; i < nq; i++) {
      const row: SearchResult[] = [];
      const base = i * k;
      for (let j = 0; j < k; j++) {
        const off = (base + j) * 8;
        const id = dv.getUint32(off, true);
        if (id === 0xffffffff) break;
        row.push({ id, distance: dv.getFloat32(off + 4, true) });
      }
      res[i] = row;
    }
    return res;
  }

  searchBinary(query: Uint8Array, opts?: SearchOptions): SearchResult[] {
    const h = this.ensureOpen();
    const rowBytes = this.dimension >> 3;
    if (query.length < rowBytes) {
      throw new RangeError(`arcflare: binary query length ${query.length} < ${rowBytes}`);
    }
    const { buf: scBuf, k } = encodeSearchConfig(opts);

    if (opts?.filter) {
      const cf = opts.filter.toC();
      try {
        const out = new Uint8Array(k * 8);
        const got = lib.symbols.arcflare_query_binary_filter(h, ptr(query), cf, ptr(scBuf), ptr(out));
        if (got < 0) throw lastError();
        return decodeResults(out, got);
      } finally {
        lib.symbols.arcflare_filter_free(cf);
      }
    }

    if (opts?.bitset) {
      const fv = encodeBitsetView(opts.bitset);
      const ids = new BigInt64Array(k);
      const dists = new Uint32Array(k);
      if (
        lib.symbols.arcflare_query_binary_filtered_flat(h, ptr(query), ptr(fv), ptr(scBuf), ptr(ids), ptr(dists)) !== 0
      ) {
        throw lastError();
      }
      const res: SearchResult[] = [];
      for (let i = 0; i < k; i++) {
        if (ids[i]! < 0n) break;
        res.push({ id: Number(ids[i]!), distance: dists[i]! });
      }
      return res;
    }

    const out = new Uint8Array(k * 8);
    const got = lib.symbols.arcflare_query_binary(h, ptr(query), ptr(scBuf), ptr(out));
    if (got < 0) throw lastError();
    return decodeResults(out, got);
  }

  searchBinaryBatch(queries: Uint8Array, nq: number, opts?: SearchOptions): SearchResult[][] {
    const h = this.ensureOpen();
    if (nq <= 0) return [];
    const rowBytes = this.dimension >> 3;
    if (queries.length < nq * rowBytes) {
      throw new RangeError(`arcflare: binary queries length ${queries.length} < ${nq * rowBytes}`);
    }
    const { buf: scBuf, k } = encodeSearchConfig(opts);

    if (opts?.filter || opts?.bitset) {
      const ids = new BigInt64Array(nq * k);
      const dists = new Uint32Array(nq * k);
      if (opts.filter) {
        const cf = opts.filter.toC();
        try {
          if (
            lib.symbols.arcflare_query_binary_batch_filter(
              h,
              ptr(queries),
              BigInt(nq),
              cf,
              ptr(scBuf),
              ptr(ids),
              ptr(dists)
            ) !== 0
          ) {
            throw lastError();
          }
        } finally {
          lib.symbols.arcflare_filter_free(cf);
        }
      } else if (opts.bitset) {
        const fv = encodeBitsetView(opts.bitset);
        if (
          lib.symbols.arcflare_query_binary_batch_filtered_flat(
            h,
            ptr(queries),
            BigInt(nq),
            ptr(fv),
            1n,
            ptr(scBuf),
            ptr(ids),
            ptr(dists)
          ) !== 0
        ) {
          throw lastError();
        }
      }
      const res: SearchResult[][] = new Array(nq);
      for (let i = 0; i < nq; i++) {
        const row: SearchResult[] = [];
        const base = i * k;
        for (let j = 0; j < k; j++) {
          const id = ids[base + j]!;
          if (id < 0n) break;
          row.push({ id: Number(id), distance: dists[base + j]! });
        }
        res[i] = row;
      }
      return res;
    }

    const out = new Uint8Array(nq * k * 8);
    if (lib.symbols.arcflare_query_binary_batch(h, ptr(queries), BigInt(nq), ptr(scBuf), ptr(out)) !== 0) {
      throw lastError();
    }
    const dv = new DataView(out.buffer);
    const res: SearchResult[][] = new Array(nq);
    for (let i = 0; i < nq; i++) {
      const row: SearchResult[] = [];
      const base = i * k;
      for (let j = 0; j < k; j++) {
        const off = (base + j) * 8;
        const id = dv.getUint32(off, true);
        if (id === 0xffffffff) break;
        row.push({ id, distance: dv.getFloat32(off + 4, true) });
      }
      res[i] = row;
    }
    return res;
  }

  save(dir: string): void {
    const h = this.ensureOpen();
    const dBuf = cstr(dir);
    if (lib.symbols.arcflare_save(h, ptr(dBuf)) !== 0) throw lastError();
  }

  close(): void {
    if (this.handle) {
      lib.symbols.arcflare_free(this.handle);
      this.handle = null;
    }
  }

  [Symbol.dispose](): void {
    this.close();
  }
}
