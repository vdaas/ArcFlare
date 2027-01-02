// sdks/wasm/src/arcflare_wasm.cpp
// Emscripten C++23 WASM ABI for ArcFlare (unified Index + Filter + SetIndex + in-memory save/load).

#include "arcflare/ArcFlare.hpp"
#include "arcflare/SetIndex.hpp"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#else
#define EMSCRIPTEN_KEEPALIVE
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#ifdef __EMSCRIPTEN_PTHREADS__
#include <mutex>
#include <shared_mutex>
#define AF_THREAD_LOCAL thread_local
#else
#define AF_THREAD_LOCAL
#endif

namespace {

AF_THREAD_LOCAL std::string tl_last_error;

void set_error(const std::exception& e) noexcept {
    try {
        tl_last_error = e.what();
    } catch (...) {
    }
}

void set_error(const char* msg) noexcept {
    try {
        tl_last_error = msg;
    } catch (...) {
    }
}

// Archive format for in-memory save/load (MEMFS-backed, checksums preserved).
// Header: "AFWM0001" (8 bytes) + uint32_t file_count (LE)
// Entry:  uint32_t name_len + name[name_len] + uint64_t data_len + data[data_len]
constexpr char kArchiveMagic[8] = {'A', 'F', 'W', 'M', '0', '0', '0', '1'};
constexpr size_t kMaxArchiveFiles = 256;
constexpr size_t kMaxFileNameLen = 128;

bool is_safe_archive_name(std::string_view name) noexcept {
    if (name.empty() || name.size() > kMaxFileNameLen) return false;
    if (name == "." || name == "..") return false;
    for (char c : name) {
        if (c == '/' || c == '\\' || c == '\0') return false;
    }
    return true;
}

void write_u32(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void write_u64(uint8_t* dst, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
}

bool read_u32(const uint8_t* data, size_t len, size_t& pos, uint32_t& out) noexcept {
    if (len - pos < 4) return false;
    out = static_cast<uint32_t>(data[pos]) | (static_cast<uint32_t>(data[pos + 1]) << 8) |
          (static_cast<uint32_t>(data[pos + 2]) << 16) | (static_cast<uint32_t>(data[pos + 3]) << 24);
    pos += 4;
    return true;
}

bool read_u64(const uint8_t* data, size_t len, size_t& pos, uint64_t& out) noexcept {
    if (len - pos < 8) return false;
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(data[pos + i]) << (i * 8);
    out = v;
    pos += 8;
    return true;
}

struct ScopedTempDir {
    std::filesystem::path path;
    explicit ScopedTempDir(const char* prefix) {
        static std::atomic<uint64_t> seq{0};
        const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
        path = std::filesystem::path("/tmp") / (std::string(prefix) + "_" + std::to_string(id));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
        if (ec) throw std::runtime_error("failed to create temp dir: " + ec.message());
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

struct WasmIndex {
    std::unique_ptr<ArcFlare::Index> unified;
#ifdef __EMSCRIPTEN_PTHREADS__
    mutable std::shared_mutex mu;
#endif
};

struct WasmFilter {
    ArcFlare::Filter filter;
};

struct WasmSetIndex {
    ArcFlare::SetIndex index;
#ifdef __EMSCRIPTEN_PTHREADS__
    mutable std::shared_mutex mu;
#endif
    WasmSetIndex(int R, int nn_k, float alpha, int sig_bits, int n_landmark, uint64_t seed)
        : index([&] {
              ArcFlare::SetIndexParams p;
              p.R = static_cast<uint32_t>(R);
              p.nn_k = static_cast<uint32_t>(nn_k);
              p.alpha = alpha;
              p.sig_bits = static_cast<uint32_t>(sig_bits);
              p.n_landmark = static_cast<uint32_t>(n_landmark);
              p.seed = seed;
              return p;
          }()) {}
};

#ifdef __EMSCRIPTEN_PTHREADS__
using SharedLock = std::shared_lock<std::shared_mutex>;
using UniqueLock = std::unique_lock<std::shared_mutex>;
#define AF_RLOCK(h) SharedLock _lk((h)->mu)
#define AF_WLOCK(h) UniqueLock _lk((h)->mu)
#else
#define AF_RLOCK(h) ((void)0)
#define AF_WLOCK(h) ((void)0)
#endif

ArcFlare::SearchConfig make_search_cfg(int k, int ef, int n_threads, int rerank_n, float term_eps,
                                       float adaptive_stop) {
    ArcFlare::SearchConfig sc;
    sc.k = k;
    sc.ef = ef;
    sc.n_threads = n_threads;
    sc.advanced.rerank_n = rerank_n;
    sc.advanced.term_eps = term_eps;
    sc.advanced.adaptive_stop = adaptive_stop;
    return sc;
}

ArcFlare::FilterView make_bitset_view(const uint64_t* words, size_t n_bits, int invert) {
    if (!words || n_bits == 0) return ArcFlare::FilterView::none();
    return ArcFlare::FilterView::fromBitset(words, n_bits, ArcFlare::FilterScope::External, invert != 0);
}

} // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE const char* af_wasm_last_error(void) {
    return tl_last_error.c_str();
}

EMSCRIPTEN_KEEPALIVE int af_wasm_has_simd128(void) {
#if defined(__wasm_simd128__) && !defined(ARCFLARE_DISABLE_SIMD)
    return 1;
#else
    return 0;
#endif
}

EMSCRIPTEN_KEEPALIVE int af_wasm_has_pthreads(void) {
#ifdef __EMSCRIPTEN_PTHREADS__
    return 1;
#else
    return 0;
#endif
}

EMSCRIPTEN_KEEPALIVE void* af_wasm_create(int dimension, int metric, int m, int ef_construction, int quantization,
                                          float alpha, int m0, int keep_pruned, int pca_dim, int reorder,
                                          int reorder_mode, uint32_t seed_lo, uint32_t seed_hi, int n_threads) {
    try {
        ArcFlare::Config cfg;
        cfg.dimension = dimension;
        cfg.metric = static_cast<ArcFlare::Metric>(metric);
        cfg.m = m;
        cfg.ef_construction = ef_construction;
        cfg.quantization = static_cast<ArcFlare::Quantization>(quantization);
        cfg.advanced.alpha = alpha;
        cfg.advanced.m0 = m0;
        cfg.advanced.keep_pruned = (keep_pruned != 0);
        cfg.advanced.pca_dim = pca_dim;
        cfg.advanced.reorder = (reorder != 0);
        cfg.advanced.reorder_mode = static_cast<ArcFlare::ReorderMode>(reorder_mode);
        cfg.advanced.seed = static_cast<uint64_t>(seed_lo) | (static_cast<uint64_t>(seed_hi) << 32);
        cfg.advanced.n_threads = n_threads;
        auto h = std::make_unique<WasmIndex>();
        h->unified = std::make_unique<ArcFlare::Index>(cfg);
        return h.release();
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    } catch (...) {
        set_error("unknown exception");
        return nullptr;
    }
}

EMSCRIPTEN_KEEPALIVE void af_wasm_free(void* handle) {
    delete static_cast<WasmIndex*>(handle);
}

EMSCRIPTEN_KEEPALIVE uint32_t af_wasm_size(const void* handle) {
    const auto* h = static_cast<const WasmIndex*>(handle);
    if (!h || !h->unified) return 0;
    try {
        AF_RLOCK(h);
        return static_cast<uint32_t>(h->unified->size());
    } catch (...) {
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_dim(const void* handle) {
    const auto* h = static_cast<const WasmIndex*>(handle);
    if (!h || !h->unified) return 0;
    try {
        AF_RLOCK(h);
        return h->unified->dimension();
    } catch (...) {
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_metric(const void* handle) {
    const auto* h = static_cast<const WasmIndex*>(handle);
    if (!h || !h->unified) return 0;
    try {
        AF_RLOCK(h);
        return static_cast<int>(h->unified->metric());
    } catch (...) {
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_resolved_quantization(const void* handle) {
    const auto* h = static_cast<const WasmIndex*>(handle);
    if (!h || !h->unified) return 0;
    try {
        AF_RLOCK(h);
        return static_cast<int>(h->unified->resolvedQuantization());
    } catch (...) {
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_build_f32(void* handle, const float* data, uint32_t n) {
    auto* h = static_cast<WasmIndex*>(handle);
    if (!h || !h->unified || (!data && n > 0)) {
        set_error("null argument");
        return -1;
    }
    try {
        AF_WLOCK(h);
        h->unified->build(data, n);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_build_u8(void* handle, const uint8_t* data, uint32_t n) {
    auto* h = static_cast<WasmIndex*>(handle);
    if (!h || !h->unified || (!data && n > 0)) {
        set_error("null argument");
        return -1;
    }
    try {
        AF_WLOCK(h);
        h->unified->buildUint8(data, n);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_build_binary(void* handle, const uint8_t* data, uint32_t n) {
    auto* h = static_cast<WasmIndex*>(handle);
    if (!h || !h->unified || (!data && n > 0)) {
        set_error("null argument");
        return -1;
    }
    try {
        AF_WLOCK(h);
        h->unified->buildBinary(data, n);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_build_ood_f32(void* handle, const float* data, uint32_t n, const float* learn_data,
                                               uint32_t n_learn, const int32_t* learn_nbrs, int k_nbrs) {
    auto* h = static_cast<WasmIndex*>(handle);
    if (!h || !h->unified || (!data && n > 0) || k_nbrs < 0 ||
        (n_learn > 0 && (!learn_data || (k_nbrs > 0 && !learn_nbrs)))) {
        set_error("invalid argument");
        return -1;
    }
    try {
        AF_WLOCK(h);
        h->unified->buildOod(data, n, learn_data, n_learn, learn_nbrs, k_nbrs);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_build_ood_u8(void* handle, const uint8_t* data, uint32_t n, const float* learn_data,
                                              uint32_t n_learn, const int32_t* learn_nbrs, int k_nbrs) {
    auto* h = static_cast<WasmIndex*>(handle);
    if (!h || !h->unified || (!data && n > 0) || k_nbrs < 0 ||
        (n_learn > 0 && (!learn_data || (k_nbrs > 0 && !learn_nbrs)))) {
        set_error("invalid argument");
        return -1;
    }
    try {
        AF_WLOCK(h);
        h->unified->buildOodUint8(data, n, learn_data, n_learn, learn_nbrs, k_nbrs);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_insert(void* handle, const float* vec, uint32_t* id_out) {
    auto* h = static_cast<WasmIndex*>(handle);
    if (!h || !h->unified || !vec) {
        set_error("null argument");
        return -1;
    }
    try {
        AF_WLOCK(h);
        const uint32_t id = h->unified->insert(vec);
        if (id_out) *id_out = id;
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_insert_batch(void* handle, const float* data, uint32_t n, int n_threads) {
    if (n == 0) return 0;
    auto* h = static_cast<WasmIndex*>(handle);
    if (!h || !h->unified || !data) {
        set_error("null argument");
        return -1;
    }
    try {
        AF_WLOCK(h);
        h->unified->insertBatch(data, n, n_threads);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_insert_binary(void* handle, const uint8_t* vec, uint32_t* id_out) {
    auto* h = static_cast<WasmIndex*>(handle);
    if (!h || !h->unified || !vec) {
        set_error("null argument");
        return -1;
    }
    try {
        AF_WLOCK(h);
        const uint32_t id = h->unified->insertBinary(vec);
        if (id_out) *id_out = id;
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_update(void* handle, uint32_t id, const float* vec) {
    auto* h = static_cast<WasmIndex*>(handle);
    if (!h || !h->unified || !vec) {
        set_error("null argument");
        return -1;
    }
    try {
        AF_WLOCK(h);
        if (!h->unified->update(id, vec)) {
            set_error("update: invalid or removed id");
            return -1;
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_update_binary(void* handle, uint32_t id, const uint8_t* vec) {
    auto* h = static_cast<WasmIndex*>(handle);
    if (!h || !h->unified || !vec) {
        set_error("null argument");
        return -1;
    }
    try {
        AF_WLOCK(h);
        if (!h->unified->updateBinary(id, vec)) {
            set_error("updateBinary: invalid or removed id");
            return -1;
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_remove(void* handle, uint32_t id) {
    auto* h = static_cast<WasmIndex*>(handle);
    if (!h || !h->unified) {
        set_error("null argument");
        return -1;
    }
    try {
        AF_WLOCK(h);
        if (!h->unified->remove(id)) {
            set_error("remove: invalid or already removed id");
            return -1;
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_flush(void* handle) {
    auto* h = static_cast<WasmIndex*>(handle);
    if (!h || !h->unified) {
        set_error("null argument");
        return -1;
    }
    try {
        AF_WLOCK(h);
        h->unified->flush();
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_rebalance(void* handle, uint32_t new_m, uint32_t new_efc) {
    auto* h = static_cast<WasmIndex*>(handle);
    if (!h || !h->unified) {
        set_error("null argument");
        return -1;
    }
    try {
        AF_WLOCK(h);
        h->unified->rebalance(new_m, new_efc);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_query_flat(const void* handle, const float* query, int k, int ef, int n_threads,
                                            int rerank_n, float term_eps, float adaptive_stop, uint32_t* ids_out,
                                            float* dists_out) {
    const auto* h = static_cast<const WasmIndex*>(handle);
    if (!h || !h->unified || !query || !ids_out || k <= 0) {
        set_error("invalid argument");
        return -1;
    }
    try {
        AF_RLOCK(h);
        const auto sc = make_search_cfg(k, ef, n_threads, rerank_n, term_eps, adaptive_stop);
        ArcFlare::SearchContext ctx;
        h->unified->searchInto(query, sc, ctx, ids_out, dists_out);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_query_batch_flat(const void* handle, const float* queries, uint32_t nq, int k, int ef,
                                                  int n_threads, int rerank_n, float term_eps, float adaptive_stop,
                                                  uint32_t* ids_out, float* dists_out) {
    if (nq == 0) return 0;
    const auto* h = static_cast<const WasmIndex*>(handle);
    if (!h || !h->unified || !queries || !ids_out || k <= 0) {
        set_error("invalid argument");
        return -1;
    }
    try {
        AF_RLOCK(h);
        const auto sc = make_search_cfg(k, ef, n_threads, rerank_n, term_eps, adaptive_stop);
        h->unified->searchBatch(queries, nq, sc, ids_out, dists_out);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_query_binary_flat(const void* handle, const uint8_t* query, int k, int ef,
                                                   int n_threads, int rerank_n, float term_eps, float adaptive_stop,
                                                   int64_t* ids_out, uint32_t* dists_out) {
    const auto* h = static_cast<const WasmIndex*>(handle);
    if (!h || !h->unified || !query || !ids_out || k <= 0) {
        set_error("invalid argument");
        return -1;
    }
    try {
        AF_RLOCK(h);
        const auto sc = make_search_cfg(k, ef, n_threads, rerank_n, term_eps, adaptive_stop);
        h->unified->searchBinaryInto(query, sc, ids_out, dists_out);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_query_binary_batch_flat(const void* handle, const uint8_t* queries, uint32_t nq, int k,
                                                         int ef, int n_threads, int rerank_n, float term_eps,
                                                         float adaptive_stop, int64_t* ids_out, uint32_t* dists_out) {
    if (nq == 0) return 0;
    const auto* h = static_cast<const WasmIndex*>(handle);
    if (!h || !h->unified || !queries || !ids_out || k <= 0) {
        set_error("invalid argument");
        return -1;
    }
    try {
        AF_RLOCK(h);
        const auto sc = make_search_cfg(k, ef, n_threads, rerank_n, term_eps, adaptive_stop);
        h->unified->searchBinaryBatch(queries, nq, sc, ids_out, dists_out);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_set_attr_int(void* handle, uint32_t id, const char* field, int64_t val) {
    auto* h = static_cast<WasmIndex*>(handle);
    if (!h || !h->unified || !field) {
        set_error("null argument");
        return -1;
    }
    try {
        AF_WLOCK(h);
        h->unified->setAttrInt(id, field, val);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_set_attr_double(void* handle, uint32_t id, const char* field, double val) {
    auto* h = static_cast<WasmIndex*>(handle);
    if (!h || !h->unified || !field) {
        set_error("null argument");
        return -1;
    }
    try {
        AF_WLOCK(h);
        h->unified->setAttrDouble(id, field, val);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_set_attr_str(void* handle, uint32_t id, const char* field, const char* val) {
    auto* h = static_cast<WasmIndex*>(handle);
    if (!h || !h->unified || !field || !val) {
        set_error("null argument");
        return -1;
    }
    try {
        AF_WLOCK(h);
        h->unified->setAttrString(id, field, val);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_remove_attrs(void* handle, uint32_t id) {
    auto* h = static_cast<WasmIndex*>(handle);
    if (!h || !h->unified) {
        set_error("null argument");
        return -1;
    }
    try {
        AF_WLOCK(h);
        h->unified->removeAttributes(id);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE void af_wasm_filter_free(void* f) {
    delete static_cast<WasmFilter*>(f);
}

#define AF_FILTER_WRAP(expr)                                                                                           \
    try {                                                                                                              \
        return new WasmFilter{expr};                                                                                   \
    } catch (const std::exception& e) {                                                                                \
        set_error(e);                                                                                                  \
        return nullptr;                                                                                                \
    } catch (...) {                                                                                                    \
        set_error("unknown exception");                                                                                \
        return nullptr;                                                                                                \
    }

EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_eq_int(const char* f, int64_t v) {
    if (!f) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(ArcFlare::Filter::eq(f, v));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_eq_double(const char* f, double v) {
    if (!f) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(ArcFlare::Filter::eq(f, v));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_eq_str(const char* f, const char* v) {
    if (!f || !v) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(ArcFlare::Filter::eq(f, std::string(v)));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_ne_int(const char* f, int64_t v) {
    if (!f) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(ArcFlare::Filter::ne(f, v));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_ne_double(const char* f, double v) {
    if (!f) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(ArcFlare::Filter::ne(f, v));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_ne_str(const char* f, const char* v) {
    if (!f || !v) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(ArcFlare::Filter::ne(f, std::string(v)));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_lt_int(const char* f, int64_t v) {
    if (!f) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(ArcFlare::Filter::lt(f, v));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_lt_double(const char* f, double v) {
    if (!f) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(ArcFlare::Filter::lt(f, v));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_le_int(const char* f, int64_t v) {
    if (!f) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(ArcFlare::Filter::le(f, v));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_le_double(const char* f, double v) {
    if (!f) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(ArcFlare::Filter::le(f, v));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_gt_int(const char* f, int64_t v) {
    if (!f) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(ArcFlare::Filter::gt(f, v));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_gt_double(const char* f, double v) {
    if (!f) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(ArcFlare::Filter::gt(f, v));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_ge_int(const char* f, int64_t v) {
    if (!f) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(ArcFlare::Filter::ge(f, v));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_ge_double(const char* f, double v) {
    if (!f) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(ArcFlare::Filter::ge(f, v));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_between_int(const char* f, int64_t lo, int64_t hi) {
    if (!f) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(ArcFlare::Filter::between(f, lo, hi));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_between_double(const char* f, double lo, double hi) {
    if (!f) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(ArcFlare::Filter::between(f, lo, hi));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_in_int(const char* f, const int64_t* vals, uint32_t n) {
    if (!f || (!vals && n > 0)) {
        set_error("null argument");
        return nullptr;
    }
    try {
        std::vector<ArcFlare::FilterValue> vec;
        vec.reserve(n);
        for (uint32_t i = 0; i < n; ++i) vec.emplace_back(vals[i]);
        return new WasmFilter{ArcFlare::Filter::in(f, std::move(vec))};
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    } catch (...) {
        set_error("unknown exception");
        return nullptr;
    }
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_in_double(const char* f, const double* vals, uint32_t n) {
    if (!f || (!vals && n > 0)) {
        set_error("null argument");
        return nullptr;
    }
    try {
        std::vector<ArcFlare::FilterValue> vec;
        vec.reserve(n);
        for (uint32_t i = 0; i < n; ++i) vec.emplace_back(vals[i]);
        return new WasmFilter{ArcFlare::Filter::in(f, std::move(vec))};
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    } catch (...) {
        set_error("unknown exception");
        return nullptr;
    }
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_in_str(const char* f, const char* const* vals, uint32_t n) {
    if (!f || (!vals && n > 0)) {
        set_error("null argument");
        return nullptr;
    }
    try {
        std::vector<ArcFlare::FilterValue> vec;
        vec.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            if (!vals[i]) {
                set_error("null string in filter_in_str");
                return nullptr;
            }
            vec.emplace_back(std::string(vals[i]));
        }
        return new WasmFilter{ArcFlare::Filter::in(f, std::move(vec))};
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    } catch (...) {
        set_error("unknown exception");
        return nullptr;
    }
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_and(const void* a, const void* b) {
    if (!a || !b) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(
        ArcFlare::Filter::and_(static_cast<const WasmFilter*>(a)->filter, static_cast<const WasmFilter*>(b)->filter));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_or(const void* a, const void* b) {
    if (!a || !b) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(
        ArcFlare::Filter::or_(static_cast<const WasmFilter*>(a)->filter, static_cast<const WasmFilter*>(b)->filter));
}
EMSCRIPTEN_KEEPALIVE void* af_wasm_filter_not(const void* a) {
    if (!a) {
        set_error("null argument");
        return nullptr;
    }
    AF_FILTER_WRAP(ArcFlare::Filter::not_(static_cast<const WasmFilter*>(a)->filter));
}
#undef AF_FILTER_WRAP

EMSCRIPTEN_KEEPALIVE int af_wasm_query_filter_flat(const void* handle, const float* query, const void* filter, int k,
                                                   int ef, int n_threads, int rerank_n, float term_eps,
                                                   float adaptive_stop, uint32_t* ids_out, float* dists_out) {
    const auto* h = static_cast<const WasmIndex*>(handle);
    const auto* wf = static_cast<const WasmFilter*>(filter);
    if (!h || !h->unified || !query || !wf || !ids_out || k <= 0) {
        set_error("invalid argument");
        return -1;
    }
    try {
        AF_RLOCK(h);
        const auto sc = make_search_cfg(k, ef, n_threads, rerank_n, term_eps, adaptive_stop);
        ArcFlare::SearchContext ctx;
        h->unified->searchInto(query, wf->filter, sc, ctx, ids_out, dists_out);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_query_batch_filter_flat(const void* handle, const float* queries, uint32_t nq,
                                                         const void* filter, int k, int ef, int n_threads, int rerank_n,
                                                         float term_eps, float adaptive_stop, uint32_t* ids_out,
                                                         float* dists_out) {
    if (nq == 0) return 0;
    const auto* h = static_cast<const WasmIndex*>(handle);
    const auto* wf = static_cast<const WasmFilter*>(filter);
    if (!h || !h->unified || !queries || !wf || !ids_out || k <= 0) {
        set_error("invalid argument");
        return -1;
    }
    try {
        AF_RLOCK(h);
        const auto sc = make_search_cfg(k, ef, n_threads, rerank_n, term_eps, adaptive_stop);
        h->unified->searchBatch(queries, nq, wf->filter, sc, ids_out, dists_out);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_query_binary_filter_flat(const void* handle, const uint8_t* query, const void* filter,
                                                          int k, int ef, int n_threads, int rerank_n, float term_eps,
                                                          float adaptive_stop, int64_t* ids_out, uint32_t* dists_out) {
    const auto* h = static_cast<const WasmIndex*>(handle);
    const auto* wf = static_cast<const WasmFilter*>(filter);
    if (!h || !h->unified || !query || !wf || !ids_out || k <= 0) {
        set_error("invalid argument");
        return -1;
    }
    try {
        AF_RLOCK(h);
        const auto sc = make_search_cfg(k, ef, n_threads, rerank_n, term_eps, adaptive_stop);
        const auto res = h->unified->searchBinary(query, wf->filter, sc);
        for (int i = 0; i < k; ++i) {
            if (static_cast<size_t>(i) < res.size()) {
                ids_out[i] = static_cast<int64_t>(res[i].id);
                if (dists_out) dists_out[i] = static_cast<uint32_t>(res[i].distance);
            } else {
                ids_out[i] = -1;
                if (dists_out) dists_out[i] = 0;
            }
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_query_binary_batch_filter_flat(const void* handle, const uint8_t* queries, uint32_t nq,
                                                                const void* filter, int k, int ef, int n_threads,
                                                                int rerank_n, float term_eps, float adaptive_stop,
                                                                int64_t* ids_out, uint32_t* dists_out) {
    if (nq == 0) return 0;
    const auto* h = static_cast<const WasmIndex*>(handle);
    const auto* wf = static_cast<const WasmFilter*>(filter);
    if (!h || !h->unified || !queries || !wf || !ids_out || k <= 0) {
        set_error("invalid argument");
        return -1;
    }
    try {
        AF_RLOCK(h);
        const auto sc = make_search_cfg(k, ef, n_threads, rerank_n, term_eps, adaptive_stop);
        h->unified->searchBinaryBatch(queries, nq, wf->filter, sc, ids_out, dists_out);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_query_bitset_flat(const void* handle, const float* query, const uint64_t* words,
                                                   uint32_t n_bits, int invert, int k, int ef, int n_threads,
                                                   int rerank_n, float term_eps, float adaptive_stop, uint32_t* ids_out,
                                                   float* dists_out) {
    const auto* h = static_cast<const WasmIndex*>(handle);
    if (!h || !h->unified || !query || !ids_out || k <= 0) {
        set_error("invalid argument");
        return -1;
    }
    try {
        AF_RLOCK(h);
        const auto sc = make_search_cfg(k, ef, n_threads, rerank_n, term_eps, adaptive_stop);
        const auto fv = make_bitset_view(words, n_bits, invert);
        ArcFlare::SearchContext ctx;
        h->unified->searchInto(query, fv, sc, ctx, ids_out, dists_out);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_query_batch_bitset_flat(const void* handle, const float* queries, uint32_t nq,
                                                         const uint64_t* words, uint32_t n_bits, int invert, int k,
                                                         int ef, int n_threads, int rerank_n, float term_eps,
                                                         float adaptive_stop, uint32_t* ids_out, float* dists_out) {
    if (nq == 0) return 0;
    const auto* h = static_cast<const WasmIndex*>(handle);
    if (!h || !h->unified || !queries || !ids_out || k <= 0) {
        set_error("invalid argument");
        return -1;
    }
    try {
        AF_RLOCK(h);
        const auto sc = make_search_cfg(k, ef, n_threads, rerank_n, term_eps, adaptive_stop);
        const auto fv = make_bitset_view(words, n_bits, invert);
        h->unified->searchBatch(queries, nq, fv, sc, ids_out, dists_out);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_query_binary_bitset_flat(const void* handle, const uint8_t* query,
                                                          const uint64_t* words, uint32_t n_bits, int invert, int k,
                                                          int ef, int n_threads, int rerank_n, float term_eps,
                                                          float adaptive_stop, int64_t* ids_out, uint32_t* dists_out) {
    const auto* h = static_cast<const WasmIndex*>(handle);
    if (!h || !h->unified || !query || !ids_out || k <= 0) {
        set_error("invalid argument");
        return -1;
    }
    try {
        AF_RLOCK(h);
        const auto sc = make_search_cfg(k, ef, n_threads, rerank_n, term_eps, adaptive_stop);
        const auto fv = make_bitset_view(words, n_bits, invert);
        h->unified->searchBinaryInto(query, fv, sc, ids_out, dists_out);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_query_binary_batch_bitset_flat(const void* handle, const uint8_t* queries, uint32_t nq,
                                                                const uint64_t* words, uint32_t n_bits, int invert,
                                                                int k, int ef, int n_threads, int rerank_n,
                                                                float term_eps, float adaptive_stop, int64_t* ids_out,
                                                                uint32_t* dists_out) {
    if (nq == 0) return 0;
    const auto* h = static_cast<const WasmIndex*>(handle);
    if (!h || !h->unified || !queries || !ids_out || k <= 0) {
        set_error("invalid argument");
        return -1;
    }
    try {
        AF_RLOCK(h);
        const auto sc = make_search_cfg(k, ef, n_threads, rerank_n, term_eps, adaptive_stop);
        const auto fv = make_bitset_view(words, n_bits, invert);
        h->unified->searchBinaryBatch(queries, nq, fv, sc, ids_out, dists_out);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_save_bytes(const void* handle, uint8_t** out_ptr, uint32_t* out_len) {
    const auto* h = static_cast<const WasmIndex*>(handle);
    if (!h || !h->unified || !out_ptr || !out_len) {
        set_error("null argument");
        return -1;
    }
    *out_ptr = nullptr;
    *out_len = 0;
    try {
        AF_RLOCK(h);
        ScopedTempDir tmp("af_save");
        h->unified->save(tmp.path.string());

        struct ArchiveEntry {
            std::filesystem::path path;
            std::string name;
            uint64_t size;
        };
        std::vector<ArchiveEntry> entries;
        uint64_t total_size = 12;
        constexpr uint64_t kMaxArchiveBytes = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
        constexpr uint64_t kReadChunkCap =
            std::min<uint64_t>(64ULL << 20, static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max()));

        for (const auto& entry : std::filesystem::directory_iterator(tmp.path)) {
            std::error_code ec;
            if (entry.is_symlink(ec) || ec || !entry.is_regular_file(ec) || ec) {
                set_error("unexpected symlink or non-regular entry in saved index directory");
                return -1;
            }
            std::string name = entry.path().filename().string();
            if (!is_safe_archive_name(name)) {
                set_error("unsafe filename in saved index directory");
                return -1;
            }
            if (entries.size() >= kMaxArchiveFiles) {
                set_error("too many files in saved index directory");
                return -1;
            }
            const uint64_t hdr_len = 12ULL + name.size();
            if (hdr_len > kMaxArchiveBytes - total_size) {
                set_error("serialized index exceeds 4GB WASM address space");
                return -1;
            }
            total_size += hdr_len;
            const uint64_t fsize = std::filesystem::file_size(entry.path(), ec);
            if (ec) {
                set_error("failed to stat saved index file");
                return -1;
            }
            if (fsize > kMaxArchiveBytes - total_size) {
                set_error("serialized index exceeds 4GB WASM address space");
                return -1;
            }
            total_size += fsize;
            entries.push_back(ArchiveEntry{entry.path(), std::move(name), fsize});
        }

        std::unique_ptr<uint8_t, decltype(&std::free)> raw(
            static_cast<uint8_t*>(std::malloc(static_cast<size_t>(total_size))), &std::free);
        if (!raw) {
            set_error("out of memory allocating archive buffer");
            return -1;
        }

        uint8_t* dst = raw.get();
        std::memcpy(dst, kArchiveMagic, 8);
        dst += 8;
        write_u32(dst, static_cast<uint32_t>(entries.size()));
        dst += 4;

        for (const auto& e : entries) {
            write_u32(dst, static_cast<uint32_t>(e.name.size()));
            dst += 4;
            std::memcpy(dst, e.name.data(), e.name.size());
            dst += e.name.size();
            write_u64(dst, e.size);
            dst += 8;
            if (e.size > 0) {
                std::ifstream ifs(e.path, std::ios::binary);
                if (!ifs) {
                    set_error("failed to open saved index file");
                    return -1;
                }
                uint64_t rem = e.size;
                while (rem > 0) {
                    const uint64_t chunk = std::min<uint64_t>(rem, kReadChunkCap);
                    if (!ifs.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(chunk))) {
                        set_error("failed to read saved index file");
                        return -1;
                    }
                    dst += chunk;
                    rem -= chunk;
                }
            }
        }

        *out_len = static_cast<uint32_t>(total_size);
        *out_ptr = raw.release();
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE void* af_wasm_load_bytes(const uint8_t* buf, uint32_t len) {
    if (!buf || len < 12) {
        set_error("invalid archive buffer");
        return nullptr;
    }
    if (std::memcmp(buf, kArchiveMagic, 8) != 0) {
        set_error("invalid archive magic");
        return nullptr;
    }
    try {
        size_t pos = 8;
        uint32_t count = 0;
        if (!read_u32(buf, len, pos, count) || count == 0 || count > kMaxArchiveFiles) {
            set_error("invalid archive file count");
            return nullptr;
        }

        constexpr uint64_t kWriteChunkCap = static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max());
        std::unordered_set<std::string> seen;
        ScopedTempDir tmp("af_load");
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t name_len = 0;
            if (!read_u32(buf, len, pos, name_len) || name_len == 0 || name_len > kMaxFileNameLen ||
                len - pos < name_len) {
                set_error("invalid archive entry name length");
                return nullptr;
            }
            const std::string_view name(reinterpret_cast<const char*>(buf + pos), name_len);
            if (!is_safe_archive_name(name)) {
                set_error("unsafe archive entry path");
                return nullptr;
            }
            std::string name_str(name);
            if (!seen.insert(name_str).second) {
                set_error("duplicate archive entry");
                return nullptr;
            }
            pos += name_len;

            uint64_t data_len = 0;
            if (!read_u64(buf, len, pos, data_len) || data_len > len - pos) {
                set_error("truncated archive entry payload");
                return nullptr;
            }

            const std::filesystem::path target = tmp.path / name_str;
            std::ofstream ofs(target, std::ios::binary | std::ios::trunc);
            if (!ofs) {
                set_error("failed to create temp file for archive entry");
                return nullptr;
            }
            uint64_t rem = data_len;
            while (rem > 0) {
                const uint64_t chunk = std::min<uint64_t>(rem, kWriteChunkCap);
                ofs.write(reinterpret_cast<const char*>(buf + pos), static_cast<std::streamsize>(chunk));
                if (!ofs) {
                    set_error("failed to write temp file for archive entry");
                    return nullptr;
                }
                pos += static_cast<size_t>(chunk);
                rem -= chunk;
            }
        }
        if (pos != len) {
            set_error("trailing bytes in archive buffer");
            return nullptr;
        }

        auto h = std::make_unique<WasmIndex>();
        h->unified = std::make_unique<ArcFlare::Index>(ArcFlare::Index::load(tmp.path.string()));
        return h.release();
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    } catch (...) {
        set_error("unknown exception");
        return nullptr;
    }
}

EMSCRIPTEN_KEEPALIVE void* af_wasm_set_new(int R, int nn_k, float alpha, int sig_bits, int n_landmark, uint32_t seed_lo,
                                           uint32_t seed_hi) {
    try {
        const uint64_t seed = static_cast<uint64_t>(seed_lo) | (static_cast<uint64_t>(seed_hi) << 32);
        return new WasmSetIndex(R, nn_k, alpha, sig_bits, n_landmark, seed);
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    } catch (...) {
        set_error("unknown exception");
        return nullptr;
    }
}

EMSCRIPTEN_KEEPALIVE void af_wasm_set_free(void* handle) {
    delete static_cast<WasmSetIndex*>(handle);
}

EMSCRIPTEN_KEEPALIVE int af_wasm_set_build(void* handle, const uint64_t* offsets, const uint32_t* items, uint32_t n,
                                           uint32_t items_len, int n_threads) {
    auto* h = static_cast<WasmSetIndex*>(handle);
    if (!h || !offsets || n == std::numeric_limits<uint32_t>::max()) {
        set_error("invalid argument");
        return -1;
    }
    if (offsets[0] != 0) {
        set_error("invalid set offsets: offsets[0] must be 0");
        return -1;
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (offsets[i] > offsets[i + 1]) {
            set_error("invalid set offsets: must be non-decreasing");
            return -1;
        }
    }
    if (offsets[n] > static_cast<uint64_t>(items_len)) {
        set_error("invalid set offsets: offsets[n] exceeds items length");
        return -1;
    }
    if (offsets[n] > 0 && !items) {
        set_error("null items pointer with non-empty sets");
        return -1;
    }
    if (n == 0) return 0;
    try {
        AF_WLOCK(h);
        h->index.build(offsets, items, n, n_threads);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE int af_wasm_set_search(const void* handle, const uint32_t* q, uint32_t qlen, int k, int ef,
                                            int rerank, int n_entry, uint32_t* ids_out, float* dist_out) {
    const auto* h = static_cast<const WasmSetIndex*>(handle);
    if (!h || (!q && qlen > 0) || !ids_out || !dist_out || k <= 0) {
        set_error("invalid argument");
        return -1;
    }
    try {
        AF_RLOCK(h);
        ArcFlare::SetSearchParams sp;
        sp.ef = static_cast<uint32_t>(ef);
        sp.rerank = static_cast<uint32_t>(rerank);
        sp.n_entry = static_cast<uint32_t>(n_entry);
        return static_cast<int>(h->index.search(q, qlen, static_cast<uint32_t>(k), sp, ids_out, dist_out));
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    } catch (...) {
        set_error("unknown exception");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE uint32_t af_wasm_set_size(const void* handle) {
    const auto* h = static_cast<const WasmSetIndex*>(handle);
    if (!h) return 0;
    try {
        AF_RLOCK(h);
        return static_cast<uint32_t>(h->index.size());
    } catch (...) {
        return 0;
    }
}

} // extern "C"
