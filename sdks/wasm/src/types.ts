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
  RaBitQFS = 7,
}

export enum ReorderMode {
  Auto = 0,
  None = 1,
  Bfs = 2,
  Gorder = 4,
}

export interface AdvancedConfig {
  alpha?: number;
  m0?: number;
  keepPruned?: boolean;
  pcaDim?: number;
  reorder?: boolean;
  reorderMode?: ReorderMode;
  seed?: number | bigint;
  nThreads?: number;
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
  adaptiveStop?: number;
}

export interface SearchConfig {
  k?: number;
  ef?: number;
  nThreads?: number;
  advanced?: AdvancedSearchConfig;
}

export interface BitsetFilter {
  words: BigUint64Array;
  nBits?: number;
  invert?: boolean;
}

export type FilterValue = number | bigint | string;

export interface SearchResult {
  id: number;
  distance: number;
}

export interface InitOptions {
  /** Use Emscripten pthreads build (`SharedArrayBuffer` required). Default: false. */
  threads?: boolean | "auto";
  /** Optional override URL/path for the .wasm binary. */
  wasmBinary?: ArrayBuffer | Uint8Array;
  /** Optional custom Emscripten locateFile callback. */
  locateFile?: (path: string, scriptDirectory: string) => string;
}

export interface WasmModule {
  HEAP8: Int8Array;
  HEAPU8: Uint8Array;
  HEAP32: Int32Array;
  HEAPU32: Uint32Array;
  HEAPF32: Float32Array;
  HEAPF64: Float64Array;
  HEAP64?: BigInt64Array;
  HEAPU64?: BigUint64Array;
  _malloc(size: number): number;
  _free(ptr: number): void;
  UTF8ToString(ptr: number): string;
  stringToUTF8(str: string, outPtr: number, maxBytesToWrite: number): void;
  lengthBytesUTF8(str: string): number;

  _af_wasm_last_error(): number;
  _af_wasm_has_simd128(): number;
  _af_wasm_has_pthreads(): number;

  _af_wasm_create(
    dim: number,
    metric: number,
    m: number,
    efConstruction: number,
    quant: number,
    alpha: number,
    m0: number,
    keepPruned: number,
    pcaDim: number,
    reorder: number,
    reorderMode: number,
    seedLo: number,
    seedHi: number,
    nThreads: number,
  ): number;
  _af_wasm_free(handle: number): void;
  _af_wasm_size(handle: number): number;
  _af_wasm_dim(handle: number): number;
  _af_wasm_metric(handle: number): number;
  _af_wasm_resolved_quantization(handle: number): number;

  _af_wasm_build_f32(handle: number, dataPtr: number, n: number): number;
  _af_wasm_build_u8(handle: number, dataPtr: number, n: number): number;
  _af_wasm_build_binary(handle: number, dataPtr: number, n: number): number;
  _af_wasm_build_ood_f32(
    handle: number,
    dataPtr: number,
    n: number,
    learnPtr: number,
    nLearn: number,
    nbrsPtr: number,
    kNbrs: number,
  ): number;
  _af_wasm_build_ood_u8(
    handle: number,
    dataPtr: number,
    n: number,
    learnPtr: number,
    nLearn: number,
    nbrsPtr: number,
    kNbrs: number,
  ): number;

  _af_wasm_insert(handle: number, vecPtr: number, idOutPtr: number): number;
  _af_wasm_insert_batch(handle: number, dataPtr: number, n: number, nThreads: number): number;
  _af_wasm_insert_binary(handle: number, vecPtr: number, idOutPtr: number): number;
  _af_wasm_update(handle: number, id: number, vecPtr: number): number;
  _af_wasm_update_binary(handle: number, id: number, vecPtr: number): number;
  _af_wasm_remove(handle: number, id: number): number;
  _af_wasm_flush(handle: number): number;
  _af_wasm_rebalance(handle: number, newM: number, newEfc: number): number;

  _af_wasm_query_flat(
    handle: number,
    queryPtr: number,
    k: number,
    ef: number,
    nThreads: number,
    rerankN: number,
    termEps: number,
    adaptiveStop: number,
    idsOutPtr: number,
    distsOutPtr: number,
  ): number;
  _af_wasm_query_batch_flat(
    handle: number,
    queriesPtr: number,
    nq: number,
    k: number,
    ef: number,
    nThreads: number,
    rerankN: number,
    termEps: number,
    adaptiveStop: number,
    idsOutPtr: number,
    distsOutPtr: number,
  ): number;
  _af_wasm_query_binary_flat(
    handle: number,
    queryPtr: number,
    k: number,
    ef: number,
    nThreads: number,
    rerankN: number,
    termEps: number,
    adaptiveStop: number,
    idsOutPtr: number,
    distsOutPtr: number,
  ): number;
  _af_wasm_query_binary_batch_flat(
    handle: number,
    queriesPtr: number,
    nq: number,
    k: number,
    ef: number,
    nThreads: number,
    rerankN: number,
    termEps: number,
    adaptiveStop: number,
    idsOutPtr: number,
    distsOutPtr: number,
  ): number;

  _af_wasm_set_attr_int(handle: number, id: number, fieldPtr: number, val: bigint): number;
  _af_wasm_set_attr_double(handle: number, id: number, fieldPtr: number, val: number): number;
  _af_wasm_set_attr_str(handle: number, id: number, fieldPtr: number, valPtr: number): number;
  _af_wasm_remove_attrs(handle: number, id: number): number;

  _af_wasm_filter_free(fPtr: number): void;
  _af_wasm_filter_eq_int(fieldPtr: number, v: bigint): number;
  _af_wasm_filter_eq_double(fieldPtr: number, v: number): number;
  _af_wasm_filter_eq_str(fieldPtr: number, vPtr: number): number;
  _af_wasm_filter_ne_int(fieldPtr: number, v: bigint): number;
  _af_wasm_filter_ne_double(fieldPtr: number, v: number): number;
  _af_wasm_filter_ne_str(fieldPtr: number, vPtr: number): number;
  _af_wasm_filter_lt_int(fieldPtr: number, v: bigint): number;
  _af_wasm_filter_lt_double(fieldPtr: number, v: number): number;
  _af_wasm_filter_le_int(fieldPtr: number, v: bigint): number;
  _af_wasm_filter_le_double(fieldPtr: number, v: number): number;
  _af_wasm_filter_gt_int(fieldPtr: number, v: bigint): number;
  _af_wasm_filter_gt_double(fieldPtr: number, v: number): number;
  _af_wasm_filter_ge_int(fieldPtr: number, v: bigint): number;
  _af_wasm_filter_ge_double(fieldPtr: number, v: number): number;
  _af_wasm_filter_between_int(fieldPtr: number, lo: bigint, hi: bigint): number;
  _af_wasm_filter_between_double(fieldPtr: number, lo: number, hi: number): number;
  _af_wasm_filter_in_int(fieldPtr: number, valsPtr: number, n: number): number;
  _af_wasm_filter_in_double(fieldPtr: number, valsPtr: number, n: number): number;
  _af_wasm_filter_in_str(fieldPtr: number, valsPtr: number, n: number): number;
  _af_wasm_filter_and(aPtr: number, bPtr: number): number;
  _af_wasm_filter_or(aPtr: number, bPtr: number): number;
  _af_wasm_filter_not(aPtr: number): number;

  _af_wasm_query_filter_flat(
    handle: number,
    queryPtr: number,
    filterPtr: number,
    k: number,
    ef: number,
    nThreads: number,
    rerankN: number,
    termEps: number,
    adaptiveStop: number,
    idsOutPtr: number,
    distsOutPtr: number,
  ): number;
  _af_wasm_query_batch_filter_flat(
    handle: number,
    queriesPtr: number,
    nq: number,
    filterPtr: number,
    k: number,
    ef: number,
    nThreads: number,
    rerankN: number,
    termEps: number,
    adaptiveStop: number,
    idsOutPtr: number,
    distsOutPtr: number,
  ): number;
  _af_wasm_query_binary_filter_flat(
    handle: number,
    queryPtr: number,
    filterPtr: number,
    k: number,
    ef: number,
    nThreads: number,
    rerankN: number,
    termEps: number,
    adaptiveStop: number,
    idsOutPtr: number,
    distsOutPtr: number,
  ): number;
  _af_wasm_query_binary_batch_filter_flat(
    handle: number,
    queriesPtr: number,
    nq: number,
    filterPtr: number,
    k: number,
    ef: number,
    nThreads: number,
    rerankN: number,
    termEps: number,
    adaptiveStop: number,
    idsOutPtr: number,
    distsOutPtr: number,
  ): number;

  _af_wasm_query_bitset_flat(
    handle: number,
    queryPtr: number,
    wordsPtr: number,
    nBits: number,
    invert: number,
    k: number,
    ef: number,
    nThreads: number,
    rerankN: number,
    termEps: number,
    adaptiveStop: number,
    idsOutPtr: number,
    distsOutPtr: number,
  ): number;
  _af_wasm_query_batch_bitset_flat(
    handle: number,
    queriesPtr: number,
    nq: number,
    wordsPtr: number,
    nBits: number,
    invert: number,
    k: number,
    ef: number,
    nThreads: number,
    rerankN: number,
    termEps: number,
    adaptiveStop: number,
    idsOutPtr: number,
    distsOutPtr: number,
  ): number;
  _af_wasm_query_binary_bitset_flat(
    handle: number,
    queryPtr: number,
    wordsPtr: number,
    nBits: number,
    invert: number,
    k: number,
    ef: number,
    nThreads: number,
    rerankN: number,
    termEps: number,
    adaptiveStop: number,
    idsOutPtr: number,
    distsOutPtr: number,
  ): number;
  _af_wasm_query_binary_batch_bitset_flat(
    handle: number,
    queriesPtr: number,
    nq: number,
    wordsPtr: number,
    nBits: number,
    invert: number,
    k: number,
    ef: number,
    nThreads: number,
    rerankN: number,
    termEps: number,
    adaptiveStop: number,
    idsOutPtr: number,
    distsOutPtr: number,
  ): number;

  _af_wasm_save_bytes(handle: number, outPtrPtr: number, outLenPtr: number): number;
  _af_wasm_load_bytes(bufPtr: number, len: number): number;

  _af_wasm_set_new(
    R: number,
    nnK: number,
    alpha: number,
    sigBits: number,
    nLandmark: number,
    seedLo: number,
    seedHi: number,
  ): number;
  _af_wasm_set_free(handle: number): void;
  _af_wasm_set_build(
    handle: number,
    offsetsPtr: number,
    itemsPtr: number,
    n: number,
    itemsLen: number,
    nThreads: number,
  ): number;
  _af_wasm_set_search(
    handle: number,
    qPtr: number,
    qlen: number,
    k: number,
    ef: number,
    rerank: number,
    nEntry: number,
    idsOutPtr: number,
    distOutPtr: number,
  ): number;
  _af_wasm_set_size(handle: number): number;
}
