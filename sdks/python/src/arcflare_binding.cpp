// sdks/python/src/arcflare_binding.cpp
// nanobind Python extension for ArcFlare.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "arcflare/ArcFlare.hpp"
#include "arcflare/Compiler.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/SetIndex.hpp"
#include "arcflare/BinaryIndex.hpp"

#include <algorithm>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace nb = nanobind;
namespace fs = std::filesystem;

static void convert_u32_to_i64_ids(const uint32_t* __restrict src, int64_t* __restrict dst, size_t total,
                                   int n_threads) noexcept {
#ifdef _OPENMP
    const int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nt) if (total >= 65536 && nt > 1)
#else
    (void)n_threads;
#endif
    for (size_t i = 0; i < total; i += 4096) {
        const size_t end = std::min(total, i + size_t{4096});
        size_t j = i;
#if defined(__AVX512F__)
        const __m256i v_inv32 = _mm256_set1_epi32(static_cast<int32_t>(UINT32_MAX));
        const __m512i v_neg1 = _mm512_set1_epi64(-1);
        for (; j + 8 <= end; j += 8) {
            const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + j));
            const __mmask8 m = _mm256_cmpeq_epi32_mask(u, v_inv32);
            const __m512i wide = _mm512_cvtepu32_epi64(u);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + j), _mm512_mask_mov_epi64(wide, m, v_neg1));
        }
#elif defined(__AVX2__)
        const __m128i v_inv32 = _mm_set1_epi32(static_cast<int32_t>(UINT32_MAX));
        const __m256i v_neg1 = _mm256_set1_epi64x(-1);
        for (; j + 4 <= end; j += 4) {
            const __m128i u = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + j));
            const __m256i wide = _mm256_cvtepu32_epi64(u);
            const __m256i mask = _mm256_cmpeq_epi64(_mm256_cvtepu32_epi64(v_inv32), wide);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + j), _mm256_blendv_epi8(wide, v_neg1, mask));
        }
#endif
        for (; j < end; ++j) {
            const uint32_t id = src[j];
            dst[j] = (id == UINT32_MAX) ? int64_t(-1) : static_cast<int64_t>(id);
        }
    }
}

using Float2D = nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Float1D = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Uint8_2D = nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Uint8_1D = nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Int32_2D = nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Uint32_1D = nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Uint64_1D = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Bool_1D = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Int64_2D = nb::ndarray<nb::numpy, int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Int64_1D = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// SetIndex (Jaccard ANN over sorted uint32 sets)
// ----------------------------------------------------------------------------
class PySetIndex {
public:
    using Int64Out = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>;
    using Int64_1D = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using Int64_2D = nb::ndarray<nb::numpy, int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    PySetIndex(int R, int nn_k, float alpha, int sig_bits, int n_landmark, uint64_t seed, int nnd_iters,
               float nnd_delta) {
        if (R <= 0 || nn_k <= 0 || sig_bits < 0 || n_landmark < 0 || nnd_iters < 0)
            throw std::invalid_argument("SetIndex: R, nn_k must be > 0; sig_bits, n_landmark, nnd_iters >= 0");
        ArcFlare::SetIndexParams p;
        p.R = static_cast<uint32_t>(R);
        p.nn_k = static_cast<uint32_t>(nn_k);
        p.alpha = alpha;
        p.sig_bits = static_cast<uint32_t>(sig_bits);
        p.n_landmark = static_cast<uint32_t>(n_landmark);
        p.seed = seed;
        p.nnd_iters = static_cast<uint32_t>(nnd_iters);
        p.nnd_delta = nnd_delta;
        idx_ = std::make_unique<ArcFlare::SetIndex>(p);
    }

    using U64 = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using U32 = nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using I64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

    // CSR input: offsets[n+1], items[offsets[n]] (rows may be unsorted / hold duplicates).
    // Bound with .noconvert(): a wrong dtype is an error, never a silent astype wrap.
    void build(U64 offsets, U32 items, int n_threads) {
        if (offsets.size() < 1) throw std::invalid_argument("offsets must have n+1 entries");
        const size_t n = offsets.size() - 1;
        if (offsets.data()[n] != items.size()) throw std::invalid_argument("offsets[n] must equal len(items)");
        if (n > 0xFFFFFFFEull) throw std::invalid_argument("too many rows");
        // The GIL stays held: SetIndex::build() must not overlap search()/load() (SetIndex.hpp), and
        // search()/load() run with the GIL, so holding it here serializes them with no extra lock.
        idx_->build(offsets.data(), items.data(), static_cast<uint32_t>(n), n_threads); // strong guarantee
    }

    // q: int64 ids (the dtype ann-benchmarks passes); every id must fit in uint32. Bound with
    // .noconvert(): a float/other-int array raises TypeError instead of being silently truncated.
    Int64Out search(I64 q, int k, int ef, int rerank, int n_entry) {
        if (k < 0 || ef < 0 || rerank < 0 || n_entry < 0)
            throw std::invalid_argument("k, ef, rerank, n_entry must be >= 0");
        if (q.size() > 0xFFFFFFFFull) throw std::invalid_argument("query too long");
        thread_local std::vector<uint32_t> qbuf;
        qbuf.resize(q.size());
        for (size_t i = 0; i < q.size(); ++i) {
            const int64_t v = q.data()[i];
            if (static_cast<uint64_t>(v) >> 32) throw std::invalid_argument("query id out of uint32 range");
            qbuf[i] = static_cast<uint32_t>(v);
        }
        ArcFlare::SetSearchParams sp;
        sp.ef = static_cast<uint32_t>(ef);
        sp.rerank = static_cast<uint32_t>(rerank);
        sp.n_entry = static_cast<uint32_t>(n_entry);
        const size_t kk = std::min<size_t>(static_cast<size_t>(k), idx_->size());
        ArcFlare::StackOrHeapBuf<uint32_t, 256> ids(kk);
        ArcFlare::StackOrHeapBuf<float, 256> ds(kk);
        const uint32_t got = idx_->search(qbuf.data(), static_cast<uint32_t>(qbuf.size()), static_cast<uint32_t>(kk),
                                          sp, ids.data(), ds.data());
        std::unique_ptr<int64_t[]> buf(new int64_t[got ? got : 1]);
        for (uint32_t i = 0; i < got; ++i) buf[i] = static_cast<int64_t>(ids[i]);
        // the capsule takes ownership first; release() only after it exists, so nothing leaks if a
        // later step throws
        nb::capsule owner(buf.get(), [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        int64_t* raw = buf.release();
        return Int64Out(raw, {static_cast<size_t>(got)}, owner);
    }

    void save(const std::string& dir) const { idx_->save(dir); }
    void load(const std::string& dir) { idx_->load(dir); }
    size_t size() const { return idx_->size(); }

    nb::ndarray<nb::numpy, int64_t, nb::ndim<2>> search_batch(U64 q_off, U32 q_items, int k, int ef, int rerank,
                                                              int n_entry, int n_threads) {
        if (k < 0 || ef < 0 || rerank < 0 || n_entry < 0)
            throw std::invalid_argument("k, ef, rerank, n_entry must be >= 0");
        if (q_off.size() < 1) throw std::invalid_argument("q_off must have nq+1 entries");
        const size_t nq = q_off.size() - 1;
        const uint64_t* off_ptr = q_off.data();
        if (off_ptr[0] != 0) throw std::invalid_argument("q_off[0] must be 0");
        for (size_t i = 0; i < nq; ++i) {
            if (off_ptr[i + 1] < off_ptr[i]) throw std::invalid_argument("q_off must be non-decreasing");
            if (off_ptr[i + 1] - off_ptr[i] > 0xFFFFFFFFull) throw std::invalid_argument("query length exceeds uint32");
        }
        if (off_ptr[nq] != q_items.size()) throw std::invalid_argument("q_off[nq] must equal len(q_items)");
        if (nq > 0xFFFFFFFEull) throw std::invalid_argument("too many queries");
        ArcFlare::SetSearchParams sp;
        sp.ef = static_cast<uint32_t>(ef);
        sp.rerank = static_cast<uint32_t>(rerank);
        sp.n_entry = static_cast<uint32_t>(n_entry);
        const size_t kk = static_cast<size_t>(k);
        if (nq > 0 && kk > 0 && nq > std::numeric_limits<size_t>::max() / kk / sizeof(int64_t))
            throw std::invalid_argument("result buffer size overflow");
        std::unique_ptr<int64_t[]> buf(new int64_t[std::max<size_t>(1, nq * kk)]);
        {
            nb::gil_scoped_release release;
            std::vector<uint32_t> ids(nq * kk, 0xFFFFFFFFu);
            std::vector<float> ds(nq * kk, 1.0f);
            idx_->searchBatch(off_ptr, q_items.data(), static_cast<uint32_t>(nq), static_cast<uint32_t>(kk), sp,
                              n_threads, ids.data(), ds.data());
            for (size_t i = 0; i < nq * kk; ++i) buf[i] = (ids[i] == 0xFFFFFFFFu) ? -1LL : static_cast<int64_t>(ids[i]);
        }
        nb::capsule owner(buf.get(), [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        int64_t* raw = buf.release();
        return nb::ndarray<nb::numpy, int64_t, nb::ndim<2>>(raw, {nq, kk}, owner);
    }

    void set_query_params(int ef = 64, int rerank = 0, int n_entry = 0) {
        if (ef < 0 || rerank < 0 || n_entry < 0) throw std::invalid_argument("ef, rerank, n_entry must be >= 0");
        cached_sp_.ef = static_cast<uint32_t>(ef);
        cached_sp_.rerank = static_cast<uint32_t>(rerank);
        cached_sp_.n_entry = static_cast<uint32_t>(n_entry);
    }

    void prepare_query(I64 q, Int64_1D out) {
        if (q.size() > 0xFFFFFFFFull) throw std::invalid_argument("query too long");
        const size_t k_sz = out.shape(0);
        if (k_sz > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("out length exceeds INT_MAX");
        prep_qbuf_.resize(q.size());
        const int64_t* q_src = q.data();
        for (size_t i = 0; i < q.size(); ++i) {
            const int64_t v = q_src[i];
            if (static_cast<uint64_t>(v) >> 32) throw std::invalid_argument("query id out of uint32 range");
            prep_qbuf_[i] = static_cast<uint32_t>(v);
        }
        prep_out_holder_ = out;
        prep_out_ptr_ = out.data();
        prep_kk_ = std::min<size_t>(k_sz, idx_->size());
        prep_got_ = 0;
        if (prep_ids_.size() < prep_kk_) {
            prep_ids_.resize(prep_kk_);
            prep_ds_.resize(prep_kk_);
        }
    }

    void run_prepared_query() {
        if (!prep_out_ptr_ && prep_kk_ > 0) [[unlikely]]
            throw std::runtime_error("call prepare_query() first");
        const uint32_t got =
            idx_->search(prep_qbuf_.data(), static_cast<uint32_t>(prep_qbuf_.size()), static_cast<uint32_t>(prep_kk_),
                         cached_sp_, prep_ids_.data(), prep_ds_.data());
        prep_got_ = static_cast<size_t>(got);
        for (uint32_t i = 0; i < got; ++i) prep_out_ptr_[i] = static_cast<int64_t>(prep_ids_[i]);
    }

    size_t last_prepared_count() const noexcept { return prep_got_; }

    void prepare_batch_query(U64 q_off, U32 q_items, Int64_2D out, int n_threads = 0) {
        if (q_off.size() < 1) throw std::invalid_argument("q_off must have nq+1 entries");
        const size_t nq = q_off.size() - 1;
        if (out.shape(0) != nq) throw std::invalid_argument("q_off and out row counts must match");
        const size_t kk = out.shape(1);
        const uint64_t* off_ptr = q_off.data();
        if (off_ptr[0] != 0) throw std::invalid_argument("q_off[0] must be 0");
        for (size_t i = 0; i < nq; ++i) {
            if (off_ptr[i + 1] < off_ptr[i]) throw std::invalid_argument("q_off must be non-decreasing");
            if (off_ptr[i + 1] - off_ptr[i] > 0xFFFFFFFFull) throw std::invalid_argument("query length exceeds uint32");
        }
        if (off_ptr[nq] != q_items.size()) throw std::invalid_argument("q_off[nq] must equal len(q_items)");
        if (nq > 0xFFFFFFFEull) throw std::invalid_argument("too many queries");
        if (nq > 0 && kk > 0 && nq > std::numeric_limits<size_t>::max() / kk / sizeof(int64_t))
            throw std::invalid_argument("result buffer size overflow");

        batch_off_holder_ = q_off;
        batch_items_holder_ = q_items;
        batch_out_holder_ = out;
        batch_off_ptr_ = off_ptr;
        batch_items_ptr_ = q_items.data();
        batch_out_ptr_ = out.data();
        batch_nq_ = static_cast<uint32_t>(nq);
        batch_kk_ = static_cast<uint32_t>(kk);
        batch_n_threads_ = n_threads;
        const size_t total = nq * kk;
        if (batch_ids_.size() < total) {
            batch_ids_.resize(total);
            batch_ds_.resize(total);
        }
        if (total > 0) {
            std::fill(batch_ids_.begin(), batch_ids_.begin() + static_cast<std::ptrdiff_t>(total), 0xFFFFFFFFu);
            std::fill(batch_ds_.begin(), batch_ds_.begin() + static_cast<std::ptrdiff_t>(total), 1.0f);
        }
    }

    void run_batch_query() {
        if (batch_nq_ == 0 || batch_kk_ == 0) [[unlikely]]
            return;
        if (!batch_out_ptr_) [[unlikely]]
            throw std::runtime_error("call prepare_batch_query() first");
        const size_t total = static_cast<size_t>(batch_nq_) * static_cast<size_t>(batch_kk_);
        {
            nb::gil_scoped_release release;
            idx_->searchBatch(batch_off_ptr_, batch_items_ptr_, batch_nq_, batch_kk_, cached_sp_, batch_n_threads_,
                              batch_ids_.data(), batch_ds_.data());
            const uint32_t* src = batch_ids_.data();
            int64_t* dst = batch_out_ptr_;
            for (size_t i = 0; i < total; ++i) dst[i] = (src[i] == 0xFFFFFFFFu) ? -1LL : static_cast<int64_t>(src[i]);
        }
    }

    void clear_prepared() {
        prep_out_holder_ = Int64_1D();
        prep_out_ptr_ = nullptr;
        prep_kk_ = 0;
        prep_got_ = 0;
        batch_off_holder_ = U64();
        batch_items_holder_ = U32();
        batch_out_holder_ = Int64_2D();
        batch_off_ptr_ = nullptr;
        batch_items_ptr_ = nullptr;
        batch_out_ptr_ = nullptr;
        batch_nq_ = 0;
        batch_kk_ = 0;
    }

private:
    std::unique_ptr<ArcFlare::SetIndex> idx_;
    ArcFlare::SetSearchParams cached_sp_{};

    // Prepared 1T state
    std::vector<uint32_t> prep_qbuf_;
    Int64_1D prep_out_holder_;
    int64_t* prep_out_ptr_ = nullptr;
    size_t prep_kk_ = 0;
    size_t prep_got_ = 0;
    std::vector<uint32_t> prep_ids_;
    std::vector<float> prep_ds_;

    // Prepared Batch state
    U64 batch_off_holder_;
    U32 batch_items_holder_;
    Int64_2D batch_out_holder_;
    const uint64_t* batch_off_ptr_ = nullptr;
    const uint32_t* batch_items_ptr_ = nullptr;
    int64_t* batch_out_ptr_ = nullptr;
    uint32_t batch_nq_ = 0;
    uint32_t batch_kk_ = 0;
    int batch_n_threads_ = 0;
    std::vector<uint32_t> batch_ids_;
    std::vector<float> batch_ds_;
};

// ═════════════════════════════════════════════════════════════════════════════
// Unified Public Index wrapper (ArcFlare::Index) with zero-overhead prepared path
// ═════════════════════════════════════════════════════════════════════════════
class PyUnifiedIndex {
public:
    PyUnifiedIndex(int dimension, int metric, int m, int ef_construction, int quantization, float alpha, int m0,
                   int upper_m, bool keep_pruned, int pca_dim, bool reorder, int reorder_mode, uint64_t seed,
                   int n_threads, int batch_size, int k_clusters, int n_entry_points, int n_cluster_seeds,
                   int ood_k_use, int ood_max_extra_deg, int ood_max_total_deg, bool skip_global_graph,
                   bool defer_build, bool build_scan_tier, int routing_pq_m, float avq_threshold,
                   size_t coloc_ram_cap_bytes, int emeans_clusters, int sq4u_layout, int rabitq_fs_bits,
                   int rabitq_fs_dim, bool quantized_build, bool shuffle_order, int refine_passes, float refine_alpha,
                   int refine_efc) {
        ArcFlare::Config cfg;
        cfg.dimension = dimension;
        cfg.metric = static_cast<ArcFlare::Metric>(metric);
        cfg.m = m;
        cfg.ef_construction = ef_construction;
        cfg.quantization = static_cast<ArcFlare::Quantization>(quantization);
        cfg.advanced.alpha = alpha;
        cfg.advanced.m0 = m0;
        cfg.advanced.upper_m = upper_m;
        cfg.advanced.keep_pruned = keep_pruned;
        cfg.advanced.pca_dim = pca_dim;
        cfg.advanced.reorder = reorder;
        cfg.advanced.reorder_mode = static_cast<ArcFlare::ReorderMode>(reorder_mode);
        cfg.advanced.seed = seed;
        cfg.advanced.n_threads = n_threads;
        cfg.advanced.batch_size = batch_size;
        cfg.advanced.k_clusters = k_clusters;
        cfg.advanced.n_entry_points = n_entry_points;
        cfg.advanced.n_cluster_seeds = n_cluster_seeds;
        cfg.advanced.ood_k_use = ood_k_use;
        cfg.advanced.ood_max_extra_deg = ood_max_extra_deg;
        cfg.advanced.ood_max_total_deg = ood_max_total_deg;
        cfg.advanced.skip_global_graph = skip_global_graph;
        cfg.advanced.defer_build = defer_build;
        cfg.advanced.build_scan_tier = build_scan_tier;
        cfg.advanced.routing_pq_m = routing_pq_m;
        cfg.advanced.avq_threshold = avq_threshold;
        cfg.advanced.coloc_ram_cap_bytes = coloc_ram_cap_bytes;
        cfg.advanced.emeans_clusters = emeans_clusters;
        cfg.advanced.sq4u_layout = static_cast<ArcFlare::sq42u::Sq4uLayout>(sq4u_layout);
        cfg.advanced.rabitq_fs_bits = rabitq_fs_bits;
        cfg.advanced.rabitq_fs_dim = rabitq_fs_dim;
        cfg.advanced.quantized_build = quantized_build;
        cfg.advanced.shuffle_order = shuffle_order;
        cfg.advanced.refine_passes = refine_passes;
        cfg.advanced.refine_alpha = refine_alpha;
        cfg.advanced.refine_efc = refine_efc;
        idx_ = std::make_shared<ArcFlare::Index>(cfg);
        refresh_raw_ptrs();
    }

    explicit PyUnifiedIndex(ArcFlare::Index&& loaded) : idx_(std::make_shared<ArcFlare::Index>(std::move(loaded))) {
        refresh_raw_ptrs();
    }

    void build(Float2D data) {
        if (data.shape(1) != user_dim_) {
            throw std::invalid_argument("UnifiedIndex.build: dimension mismatch");
        }
        idx_->build(data.data(), data.shape(0));
        refresh_raw_ptrs();
    }

    void build_u8(Uint8_2D data) {
        if (data.shape(1) != user_dim_) {
            throw std::invalid_argument("UnifiedIndex.build_u8: dimension mismatch");
        }
        idx_->buildUint8(data.data(), data.shape(0));
        refresh_raw_ptrs();
    }

    void build_binary(Uint8_2D data) {
        if (data.shape(1) != num_bytes_) {
            throw std::invalid_argument("UnifiedIndex.build_binary: binary byte mismatch");
        }
        idx_->buildBinary(data.data(), data.shape(0));
        refresh_raw_ptrs();
    }

    void build_ood(Float2D data, Float2D learn_data, Int32_2D learn_nbrs) {
        if (data.shape(1) != user_dim_ || learn_data.shape(1) != user_dim_) {
            throw std::invalid_argument("UnifiedIndex.build_ood: dimension mismatch");
        }
        if (learn_nbrs.shape(0) != learn_data.shape(0)) {
            throw std::invalid_argument("UnifiedIndex.build_ood: learn_nbrs row count mismatch");
        }
        idx_->buildOod(data.data(), data.shape(0), learn_data.data(), learn_data.shape(0), learn_nbrs.data(),
                       static_cast<int>(learn_nbrs.shape(1)));
        refresh_raw_ptrs();
    }

    void build_ood_u8(Uint8_2D data, Float2D learn_data, Int32_2D learn_nbrs) {
        if (data.shape(1) != user_dim_ || learn_data.shape(1) != user_dim_) {
            throw std::invalid_argument("UnifiedIndex.build_ood_u8: dimension mismatch");
        }
        if (learn_nbrs.shape(0) != learn_data.shape(0)) {
            throw std::invalid_argument("UnifiedIndex.build_ood_u8: learn_nbrs row count mismatch");
        }
        idx_->buildOodUint8(data.data(), data.shape(0), learn_data.data(), learn_data.shape(0), learn_nbrs.data(),
                            static_cast<int>(learn_nbrs.shape(1)));
        refresh_raw_ptrs();
    }

    uint32_t insert(Float1D vec) {
        if (vec.shape(0) != user_dim_) {
            throw std::invalid_argument("UnifiedIndex.insert: dimension mismatch");
        }
        const uint32_t id = idx_->insert(vec.data());
        refresh_raw_ptrs();
        return id;
    }
    void insert_batch(Float2D data, int n_threads = 0) {
        if (data.shape(1) != user_dim_) {
            throw std::invalid_argument("UnifiedIndex.insert_batch: dimension mismatch");
        }
        const float* ptr = data.data();
        const size_t n = data.shape(0);
        {
            nb::gil_scoped_release release;
            idx_->insertBatch(ptr, n, n_threads);
        }
        refresh_raw_ptrs();
    }

    uint32_t insert_binary(Uint8_1D vec) {
        if (vec.shape(0) != num_bytes_) {
            throw std::invalid_argument("UnifiedIndex.insert_binary: binary byte mismatch");
        }
        const uint32_t id = idx_->insertBinary(vec.data());
        refresh_raw_ptrs();
        return id;
    }

    bool remove(uint32_t id) { return idx_->remove(id); }

    void begin_build(size_t expected_n) {
        idx_->beginBuild(expected_n);
        refresh_raw_ptrs();
    }

    void append_build_chunk(Float2D data) {
        if (data.shape(1) != user_dim_) {
            throw std::invalid_argument("UnifiedIndex.append_build_chunk: dimension mismatch");
        }
        const float* ptr = data.data();
        const size_t n = data.shape(0);
        {
            nb::gil_scoped_release release;
            idx_->appendBuildChunk(ptr, n);
        }
        refresh_raw_ptrs();
    }

    void finalize_build() {
        {
            nb::gil_scoped_release release;
            idx_->finalizeBuild();
        }
        refresh_raw_ptrs();
    }

    void rebalance(size_t m = 0, size_t ef_construction = 0) {
        {
            nb::gil_scoped_release release;
            idx_->rebalance(m, ef_construction);
        }
        refresh_raw_ptrs();
    }

    void set_search_config(int k, int ef, int n_threads, int rerank_n, float term_eps, bool hnsw_seed, bool pf2hop,
                           int n_probe, int max_visits, int rerank_factor, int n_cluster_probe, int n_cluster_seeds,
                           int cap_cluster_members, float adaptive_probe_ratio, int presort_seed_mult, int scan_reorder,
                           float adaptive_stop) {
        ArcFlare::SearchConfig sc;
        sc.k = k;
        sc.ef = ef;
        sc.n_threads = n_threads;
        sc.advanced.rerank_n = rerank_n;
        sc.advanced.term_eps = term_eps;
        sc.advanced.hnsw_seed = hnsw_seed;
        sc.advanced.pf2hop = pf2hop;
        sc.advanced.n_probe = n_probe;
        sc.advanced.max_visits = max_visits;
        sc.advanced.rerank_factor = rerank_factor;
        sc.advanced.n_cluster_probe = n_cluster_probe;
        sc.advanced.n_cluster_seeds = n_cluster_seeds;
        sc.advanced.cap_cluster_members = cap_cluster_members;
        sc.advanced.adaptive_probe_ratio = adaptive_probe_ratio;
        sc.advanced.presort_seed_mult = presort_seed_mult;
        sc.advanced.scan_reorder = scan_reorder;
        sc.advanced.adaptive_stop = adaptive_stop;
        cached_sc_ = sc;
        cached_sp_ = idx_->resolveSearchParameters(sc);
        prep_ids_buf_.resize(static_cast<size_t>(std::max(1, cached_sp_.k)));
        prep_dists_buf_.resize(static_cast<size_t>(std::max(1, cached_sp_.k)));
        if (idx_->metric() == ArcFlare::Metric::InnerProduct) {
            prep_q_f32_.assign(static_cast<size_t>(idx_->internalDim()), 0.0f);
        }
    }

    void prepare_query_f32(Float1D q, Int64_1D out) {
        if (is_binary_) [[unlikely]] {
            throw std::invalid_argument("UnifiedIndex.prepare_query: binary index requires uint8 query");
        }
        const size_t k = static_cast<size_t>(std::max(1, cached_sp_.k));
        if (out.shape(0) < k) {
            throw std::invalid_argument("UnifiedIndex.prepare_query: out buffer smaller than k");
        }
        if (q.shape(0) != user_dim_) {
            throw std::invalid_argument("UnifiedIndex.prepare_query: dimension mismatch");
        }
        prep_out_holder_ = out;
        prep_out_ptr_ = out.data();
        prep_q_f32_holder_ = q;
        prep_q_u8_ptr_ = nullptr;
        if (is_ip_) [[unlikely]] {
            if (prep_q_f32_.size() != static_cast<size_t>(internal_dim_)) {
                prep_q_f32_.assign(static_cast<size_t>(internal_dim_), 0.0f);
            }
            std::memcpy(prep_q_f32_.data(), q.data(), user_dim_ * sizeof(float));
            prep_q_f32_ptr_ = prep_q_f32_.data();
        } else {
            prep_q_f32_ptr_ = q.data();
        }
    }

    void prepare_query_u8(Uint8_1D q, Int64_1D out) {
        if (!is_binary_) [[unlikely]] {
            throw std::invalid_argument("UnifiedIndex.prepare_query: dense index requires float32 query");
        }
        const size_t k = static_cast<size_t>(std::max(1, cached_sp_.k));
        if (out.shape(0) < k) {
            throw std::invalid_argument("UnifiedIndex.prepare_query: out buffer smaller than k");
        }
        if (q.shape(0) != num_bytes_) {
            throw std::invalid_argument("UnifiedIndex.prepare_query: binary byte mismatch");
        }
        prep_out_holder_ = out;
        prep_out_ptr_ = out.data();
        prep_q_u8_holder_ = q;
        prep_q_u8_ptr_ = q.data();
        prep_q_f32_ptr_ = nullptr;
    }

    void run_prepared_query() {
        if (!prep_out_ptr_) {
            throw std::runtime_error("UnifiedIndex.run_prepared_query: call prepare_query() first");
        }
        if (is_binary_) [[unlikely]] {
            if (!prep_q_u8_ptr_) {
                throw std::runtime_error("UnifiedIndex.run_prepared_query: binary query not prepared");
            }
            const int ef = (cached_sc_.ef > 0) ? cached_sc_.ef : std::max(64, cached_sp_.k);
            raw_binary_->searchSingle1T(prep_q_u8_ptr_, cached_sp_.k, ef, prep_out_ptr_, nullptr,
                                        cached_sc_.advanced.term_eps);
            return;
        }
        if (!prep_q_f32_ptr_) {
            throw std::runtime_error("UnifiedIndex.run_prepared_query: float32 query not prepared");
        }
        const int k = cached_sp_.k;
        uint32_t ids_stack[256];
        uint32_t* ids_ptr = (k > 256) ? prep_ids_buf_.data() : ids_stack;
        raw_dense_->searchFlat(prep_q_f32_ptr_, internal_dim_, cached_sp_, prep_ctx_, ids_ptr, nullptr);
        int64_t* __restrict dst = prep_out_ptr_;
        const uint32_t* __restrict src = ids_ptr;
        for (int i = 0; i < k; ++i) {
            const uint32_t id = src[i];
            dst[i] = (id == UINT32_MAX) ? int64_t(-1) : static_cast<int64_t>(id);
        }
    }

    void prepare_batch_query_f32(Float2D q, Int64_2D out, int n_threads = 0) {
        if (is_binary_) [[unlikely]] {
            throw std::invalid_argument("UnifiedIndex.prepare_batch_query: binary index requires uint8 queries");
        }
        const size_t nq = out.shape(0);
        const size_t k_sz = out.shape(1);
        const size_t need_k = static_cast<size_t>(std::max(1, cached_sp_.k));
        if (k_sz < need_k) {
            throw std::invalid_argument("UnifiedIndex.prepare_batch_query: out columns smaller than k");
        }
        if (q.shape(0) != nq || q.shape(1) != user_dim_) {
            throw std::invalid_argument("UnifiedIndex.prepare_batch_query: dense shape mismatch");
        }
        batch_out_holder_ = out;
        batch_out_ptr_ = out.data();
        batch_nq_ = nq;
        batch_k_ = static_cast<int>(need_k);
        batch_out_stride_ = k_sz;
        batch_n_threads_ = (n_threads != 0) ? n_threads : cached_sc_.n_threads;
        batch_q_f32_holder_ = q;
        batch_q_u8_ptr_ = nullptr;

        const size_t total = nq * need_k;
        if (batch_ids_scratch_.size() < total) {
            batch_ids_scratch_.resize(total);
            batch_dists_scratch_.resize(total);
        }

        if (is_ip_) {
            const size_t idim = static_cast<size_t>(internal_dim_);
            if (batch_q_f32_.size() < nq * idim) {
                batch_q_f32_.resize(nq * idim);
            }
            float* pad_ptr = batch_q_f32_.data();
            const float* src_ptr = q.data();
#ifdef _OPENMP
            const int nt = (batch_n_threads_ > 0) ? batch_n_threads_ : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nt) if (nq >= 256)
#endif
            for (size_t i = 0; i < nq; ++i) {
                float* dst = pad_ptr + i * idim;
                std::memcpy(dst, src_ptr + i * user_dim_, user_dim_ * sizeof(float));
                dst[user_dim_] = 0.0f;
            }
            batch_q_f32_ptr_ = pad_ptr;
        } else {
            batch_q_f32_ptr_ = q.data();
        }
    }

    void prepare_batch_query_u8(Uint8_2D q, Int64_2D out, int n_threads = 0) {
        if (!is_binary_) [[unlikely]] {
            throw std::invalid_argument("UnifiedIndex.prepare_batch_query: dense index requires float32 queries");
        }
        const size_t nq = out.shape(0);
        const size_t k_sz = out.shape(1);
        const size_t need_k = static_cast<size_t>(std::max(1, cached_sp_.k));
        if (k_sz < need_k) {
            throw std::invalid_argument("UnifiedIndex.prepare_batch_query: out columns smaller than k");
        }
        if (q.shape(0) != nq || q.shape(1) != num_bytes_) {
            throw std::invalid_argument("UnifiedIndex.prepare_batch_query: binary shape mismatch");
        }
        batch_out_holder_ = out;
        batch_out_ptr_ = out.data();
        batch_nq_ = nq;
        batch_k_ = static_cast<int>(need_k);
        batch_out_stride_ = k_sz;
        batch_n_threads_ = (n_threads != 0) ? n_threads : cached_sc_.n_threads;
        batch_q_u8_holder_ = q;
        batch_q_u8_ptr_ = q.data();
        batch_q_f32_ptr_ = nullptr;
    }

    void run_batch_query() {
        if (batch_nq_ == 0 || batch_k_ <= 0) [[unlikely]] {
            return;
        }
        if (is_binary_) [[unlikely]] {
            if (!batch_q_u8_ptr_ || !batch_out_ptr_) [[unlikely]] {
                throw std::runtime_error("UnifiedIndex.run_batch_query: call prepare_batch_query first");
            }
            const int ef = (cached_sc_.ef > 0) ? cached_sc_.ef : std::max(64, batch_k_);
            if (batch_out_stride_ == static_cast<size_t>(batch_k_)) {
                nb::gil_scoped_release release;
                raw_binary_->searchBatch(batch_q_u8_ptr_, batch_nq_, batch_k_, ef, batch_out_ptr_, nullptr,
                                         batch_n_threads_, cached_sc_.advanced.term_eps);
            } else {
                const size_t total = batch_nq_ * static_cast<size_t>(batch_k_);
                if (batch_binary_scratch_.size() < total) {
                    batch_binary_scratch_.resize(total);
                }
                {
                    nb::gil_scoped_release release;
                    raw_binary_->searchBatch(batch_q_u8_ptr_, batch_nq_, batch_k_, ef, batch_binary_scratch_.data(),
                                             nullptr, batch_n_threads_, cached_sc_.advanced.term_eps);
                }
                const size_t k_sz = static_cast<size_t>(batch_k_);
                for (size_t q = 0; q < batch_nq_; ++q) {
                    std::memcpy(batch_out_ptr_ + q * batch_out_stride_, batch_binary_scratch_.data() + q * k_sz,
                                k_sz * sizeof(int64_t));
                }
            }
            return;
        }

        if (!batch_q_f32_ptr_ || !batch_out_ptr_) [[unlikely]] {
            throw std::runtime_error("UnifiedIndex.run_batch_query: call prepare_batch_query first");
        }
        const size_t total = batch_nq_ * static_cast<size_t>(batch_k_);
        ArcFlare::SearchParameters sp = cached_sp_;
        sp.k = batch_k_;
        {
            nb::gil_scoped_release release;
            raw_dense_->searchBatchFlat(batch_q_f32_ptr_, static_cast<int>(batch_nq_), internal_dim_, sp,
                                        batch_n_threads_, batch_ids_scratch_.data(), nullptr);
            if (batch_out_stride_ == static_cast<size_t>(batch_k_)) {
                convert_u32_to_i64_ids(batch_ids_scratch_.data(), batch_out_ptr_, total, batch_n_threads_);
            } else {
                const size_t k_sz = static_cast<size_t>(batch_k_);
                for (size_t q = 0; q < batch_nq_; ++q) {
                    convert_u32_to_i64_ids(batch_ids_scratch_.data() + q * k_sz, batch_out_ptr_ + q * batch_out_stride_,
                                           k_sz, 1);
                }
            }
        }
    }

    void clear_prepared() {
        prep_q_f32_holder_ = Float1D();
        prep_q_u8_holder_ = Uint8_1D();
        prep_out_holder_ = Int64_1D();
        prep_q_f32_ptr_ = nullptr;
        prep_q_u8_ptr_ = nullptr;
        prep_out_ptr_ = nullptr;
        batch_q_f32_holder_ = Float2D();
        batch_q_u8_holder_ = Uint8_2D();
        batch_out_holder_ = Int64_2D();
        batch_q_f32_ptr_ = nullptr;
        batch_q_u8_ptr_ = nullptr;
        batch_out_ptr_ = nullptr;
        batch_nq_ = 0;
        batch_k_ = 0;
    }

    void search_into_f32(Float1D q, Int64_1D out) {
        prepare_query_f32(q, out);
        run_prepared_query();
    }

    void search_into_u8(Uint8_1D q, Int64_1D out) {
        prepare_query_u8(q, out);
        run_prepared_query();
    }

    void search_batch_into_f32(Float2D queries, Int64_2D out, int n_threads = 0) {
        prepare_batch_query_f32(queries, out, n_threads);
        run_batch_query();
    }

    void search_batch_into_u8(Uint8_2D queries, Int64_2D out, int n_threads = 0) {
        prepare_batch_query_u8(queries, out, n_threads);
        run_batch_query();
    }

    Int64_1D search_f32(Float1D q) {
        if (is_binary_) {
            throw std::invalid_argument("UnifiedIndex.search: binary index requires uint8 query");
        }
        if (q.shape(0) != user_dim_) {
            throw std::invalid_argument("UnifiedIndex.search: dimension mismatch");
        }
        const int k = std::max(1, cached_sp_.k);
        auto buf = std::make_unique<int64_t[]>(static_cast<size_t>(k));
        ArcFlare::StackOrHeapBuf<uint32_t, 256> ids(static_cast<size_t>(k));
        ArcFlare::StackOrHeapBuf<float, 1024> q_pad(is_ip_ ? static_cast<size_t>(internal_dim_) : 0u);
        const float* q_ptr = q.data();
        if (is_ip_) [[unlikely]] {
            std::memcpy(q_pad.data(), q_ptr, user_dim_ * sizeof(float));
            q_pad[user_dim_] = 0.0f;
            q_ptr = q_pad.data();
        }
        {
            nb::gil_scoped_release release;
            thread_local ArcFlare::SearchContext tl_ctx;
            raw_dense_->searchFlat(q_ptr, internal_dim_, cached_sp_, tl_ctx, ids.data(), nullptr);
        }
        for (int i = 0; i < k; ++i) {
            const uint32_t id = ids[static_cast<size_t>(i)];
            buf[static_cast<size_t>(i)] = (id == UINT32_MAX) ? int64_t(-1) : static_cast<int64_t>(id);
        }
        int64_t* raw_buf = buf.release();
        nb::capsule owner(raw_buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[1] = {static_cast<size_t>(k)};
        return Int64_1D(raw_buf, 1, shape, owner);
    }

    Int64_1D search_binary(Uint8_1D q) {
        if (!idx_->isBinary()) {
            throw std::invalid_argument("UnifiedIndex.search_binary: requires Metric::Hamming");
        }
        if (q.shape(0) != num_bytes_) {
            throw std::invalid_argument("UnifiedIndex.search_binary: binary byte mismatch");
        }
        const int k = std::max(1, cached_sp_.k);
        auto buf = std::make_unique<int64_t[]>(static_cast<size_t>(k));
        {
            nb::gil_scoped_release release;
            idx_->searchBinaryInto(q.data(), cached_sc_, buf.get(), nullptr);
        }
        int64_t* raw_buf = buf.release();
        nb::capsule owner(raw_buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[1] = {static_cast<size_t>(k)};
        return Int64_1D(raw_buf, 1, shape, owner);
    }

    Int64_2D search_batch_f32(Float2D queries) {
        if (is_binary_) {
            throw std::invalid_argument("UnifiedIndex.search_batch: binary index requires uint8 queries");
        }
        if (queries.shape(1) != user_dim_) {
            throw std::invalid_argument("UnifiedIndex.search_batch: dimension mismatch");
        }
        const size_t nq = queries.shape(0);
        const int k = std::max(1, cached_sp_.k);
        const size_t total = nq * static_cast<size_t>(k);
        std::vector<uint32_t> ids_tmp(total);
        auto buf = std::make_unique<int64_t[]>(std::max<size_t>(1, total));
        {
            nb::gil_scoped_release release;
            idx_->searchBatchPrepared(queries.data(), nq, cached_sp_, cached_sc_.n_threads, ids_tmp.data(), nullptr);
            convert_u32_to_i64_ids(ids_tmp.data(), buf.get(), total, cached_sc_.n_threads);
        }
        int64_t* raw_buf = buf.release();
        nb::capsule owner(raw_buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[2] = {nq, static_cast<size_t>(k)};
        return Int64_2D(raw_buf, 2, shape, owner);
    }

    Int64_2D search_batch_binary(Uint8_2D queries) {
        if (!idx_->isBinary()) {
            throw std::invalid_argument("UnifiedIndex.search_batch_binary: requires Metric::Hamming");
        }
        if (queries.shape(1) != num_bytes_) {
            throw std::invalid_argument("UnifiedIndex.search_batch_binary: binary byte mismatch");
        }
        const size_t nq = queries.shape(0);
        const int k = std::max(1, cached_sp_.k);
        auto buf = std::make_unique<int64_t[]>(std::max<size_t>(1, nq * static_cast<size_t>(k)));
        {
            nb::gil_scoped_release release;
            idx_->searchBinaryBatch(queries.data(), nq, cached_sc_, buf.get(), nullptr);
        }
        int64_t* raw_buf = buf.release();
        nb::capsule owner(raw_buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[2] = {nq, static_cast<size_t>(k)};
        return Int64_2D(raw_buf, 2, shape, owner);
    }

    // ── Filtered Search ───────────────────────────────────────────────────────
    void set_attr_int(uint32_t id, const std::string& field, int64_t val) { idx_->setAttrInt(id, field, val); }
    void set_attr_double(uint32_t id, const std::string& field, double val) { idx_->setAttrDouble(id, field, val); }
    void set_attr_str(uint32_t id, const std::string& field, const std::string& val) {
        idx_->setAttrString(id, field, val);
    }
    void remove_attrs(uint32_t id) { idx_->removeAttributes(id); }

    void build_tags(Uint64_1D doc_indptr, Uint32_1D doc_tags, size_t n_tags) {
        if (is_binary_) throw std::invalid_argument("build_tags: requires dense index");
        if (doc_indptr.shape(0) == 0) throw std::invalid_argument("build_tags: doc_indptr cannot be empty");
        const size_t n_docs = doc_indptr.shape(0) - 1u;
        const uint64_t* indptr = doc_indptr.data();
        const uint32_t* tags = doc_tags.data();
        nb::gil_scoped_release release;
        idx_->buildTags(indptr, tags, n_docs, n_tags);
    }

    Int64_2D search_batch_tags(Float2D queries, Uint64_1D q_indptr, Uint32_1D q_tags) {
        if (is_binary_) throw std::invalid_argument("search_batch_tags: requires dense index");
        if (queries.shape(1) != user_dim_) throw std::invalid_argument("search_batch_tags: dimension mismatch");
        const size_t nq = queries.shape(0);
        if (q_indptr.shape(0) < nq + 1u) throw std::invalid_argument("search_batch_tags: q_indptr length < nq + 1");
        const int k = std::max(1, cached_sp_.k);
        const size_t total = nq * static_cast<size_t>(k);
        std::vector<uint32_t> ids_tmp(total);
        auto buf = std::make_unique<int64_t[]>(std::max<size_t>(1, total));
        {
            nb::gil_scoped_release release;
            idx_->searchBatchTags(queries.data(), nq, q_indptr.data(), q_tags.data(), cached_sc_, ids_tmp.data(),
                                  nullptr);
            convert_u32_to_i64_ids(ids_tmp.data(), buf.get(), total, cached_sc_.n_threads);
        }
        int64_t* raw_buf = buf.release();
        nb::capsule owner(raw_buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[2] = {nq, static_cast<size_t>(k)};
        return Int64_2D(raw_buf, 2, shape, owner);
    }

    Int64_1D search_filtered_bitset(Float1D q, Uint64_1D bits, size_t n_bits, bool invert) {
        if (is_binary_) throw std::invalid_argument("search_filtered_bitset: requires dense index");
        if (q.shape(0) != user_dim_) throw std::invalid_argument("search_filtered_bitset: dimension mismatch");
        const int k = std::max(1, cached_sp_.k);
        std::vector<uint32_t> ids(static_cast<size_t>(k));
        auto buf = std::make_unique<int64_t[]>(static_cast<size_t>(k));
        const size_t max_bits = bits.shape(0) * 64u;
        const size_t use_bits = (n_bits > 0 && n_bits <= max_bits) ? n_bits : max_bits;
        const auto fv =
            ArcFlare::FilterView::fromBitset(bits.data(), use_bits, ArcFlare::FilterScope::External, invert);
        {
            nb::gil_scoped_release release;
            thread_local ArcFlare::SearchContext tl_ctx;
            idx_->searchFilteredInto(q.data(), fv, cached_sc_, tl_ctx, ids.data(), nullptr);
        }
        for (int i = 0; i < k; ++i)
            buf[static_cast<size_t>(i)] = (ids[static_cast<size_t>(i)] == UINT32_MAX)
                                              ? int64_t(-1)
                                              : static_cast<int64_t>(ids[static_cast<size_t>(i)]);
        int64_t* raw_buf = buf.release();
        nb::capsule owner(raw_buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[1] = {static_cast<size_t>(k)};
        return Int64_1D(raw_buf, 1, shape, owner);
    }

    Int64_1D search_filtered_ids(Float1D q, Uint32_1D allow_ids) {
        if (is_binary_) throw std::invalid_argument("search_filtered_ids: requires dense index");
        if (q.shape(0) != user_dim_) throw std::invalid_argument("search_filtered_ids: dimension mismatch");
        const int k = std::max(1, cached_sp_.k);
        std::vector<uint32_t> ids(static_cast<size_t>(k));
        auto buf = std::make_unique<int64_t[]>(static_cast<size_t>(k));
        const auto fv =
            ArcFlare::FilterView::fromIds(allow_ids.data(), allow_ids.shape(0), ArcFlare::FilterScope::External);
        {
            nb::gil_scoped_release release;
            thread_local ArcFlare::SearchContext tl_ctx;
            idx_->searchFilteredInto(q.data(), fv, cached_sc_, tl_ctx, ids.data(), nullptr);
        }
        for (int i = 0; i < k; ++i)
            buf[static_cast<size_t>(i)] = (ids[static_cast<size_t>(i)] == UINT32_MAX)
                                              ? int64_t(-1)
                                              : static_cast<int64_t>(ids[static_cast<size_t>(i)]);
        int64_t* raw_buf = buf.release();
        nb::capsule owner(raw_buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[1] = {static_cast<size_t>(k)};
        return Int64_1D(raw_buf, 1, shape, owner);
    }

    Int64_1D search_filtered_bool_mask(Float1D q, Bool_1D mask, bool invert) {
        if (is_binary_) throw std::invalid_argument("search_filtered_bool_mask: requires dense index");
        if (q.shape(0) != user_dim_) throw std::invalid_argument("search_filtered_bool_mask: dimension mismatch");
        const size_t n_bits = mask.shape(0);
        const int k = std::max(1, cached_sp_.k);
        std::vector<uint32_t> ids(static_cast<size_t>(k));
        auto buf = std::make_unique<int64_t[]>(static_cast<size_t>(k));
        {
            nb::gil_scoped_release release;
            const size_t n_words = (n_bits + 63u) >> 6;
            std::vector<uint64_t> words(std::max<size_t>(1u, n_words), 0ULL);
            const bool* mptr = mask.data();
            for (size_t i = 0; i < n_bits; ++i) {
                if (mptr[i]) words[i >> 6] |= (1ULL << (i & 63u));
            }
            const auto fv =
                ArcFlare::FilterView::fromBitset(words.data(), n_bits, ArcFlare::FilterScope::External, invert);
            thread_local ArcFlare::SearchContext tl_ctx;
            idx_->searchFilteredInto(q.data(), fv, cached_sc_, tl_ctx, ids.data(), nullptr);
        }
        for (int i = 0; i < k; ++i)
            buf[static_cast<size_t>(i)] = (ids[static_cast<size_t>(i)] == UINT32_MAX)
                                              ? int64_t(-1)
                                              : static_cast<int64_t>(ids[static_cast<size_t>(i)]);
        int64_t* raw_buf = buf.release();
        nb::capsule owner(raw_buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[1] = {static_cast<size_t>(k)};
        return Int64_1D(raw_buf, 1, shape, owner);
    }

    Int64_2D search_batch_filtered_bitset(Float2D queries, Uint64_1D bits, size_t n_bits, bool invert) {
        if (is_binary_) throw std::invalid_argument("search_batch_filtered_bitset: requires dense index");
        if (queries.shape(1) != user_dim_)
            throw std::invalid_argument("search_batch_filtered_bitset: dimension mismatch");
        const size_t nq = queries.shape(0);
        const int k = std::max(1, cached_sp_.k);
        const size_t total = nq * static_cast<size_t>(k);
        std::vector<uint32_t> ids_tmp(total);
        auto buf = std::make_unique<int64_t[]>(std::max<size_t>(1, total));
        const size_t max_bits = bits.shape(0) * 64u;
        const size_t use_bits = (n_bits > 0 && n_bits <= max_bits) ? n_bits : max_bits;
        const auto fv =
            ArcFlare::FilterView::fromBitset(bits.data(), use_bits, ArcFlare::FilterScope::External, invert);
        {
            nb::gil_scoped_release release;
            idx_->searchBatchFiltered(queries.data(), nq, fv, cached_sc_, ids_tmp.data(), nullptr);
            convert_u32_to_i64_ids(ids_tmp.data(), buf.get(), total, cached_sc_.n_threads);
        }
        int64_t* raw_buf = buf.release();
        nb::capsule owner(raw_buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[2] = {nq, static_cast<size_t>(k)};
        return Int64_2D(raw_buf, 2, shape, owner);
    }

    Int64_1D search_binary_filtered_bitset(Uint8_1D q, Uint64_1D bits, size_t n_bits, bool invert) {
        if (!idx_->isBinary()) throw std::invalid_argument("search_binary_filtered_bitset: requires Metric::Hamming");
        if (q.shape(0) != num_bytes_)
            throw std::invalid_argument("search_binary_filtered_bitset: binary byte mismatch");
        const int k = std::max(1, cached_sp_.k);
        auto buf = std::make_unique<int64_t[]>(static_cast<size_t>(k));
        const size_t max_bits = bits.shape(0) * 64u;
        const size_t use_bits = (n_bits > 0 && n_bits <= max_bits) ? n_bits : max_bits;
        const auto fv =
            ArcFlare::FilterView::fromBitset(bits.data(), use_bits, ArcFlare::FilterScope::External, invert);
        {
            nb::gil_scoped_release release;
            idx_->searchBinaryFilteredInto(q.data(), fv, cached_sc_, buf.get(), nullptr);
        }
        int64_t* raw_buf = buf.release();
        nb::capsule owner(raw_buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[1] = {static_cast<size_t>(k)};
        return Int64_1D(raw_buf, 1, shape, owner);
    }

    Int64_1D search_filtered_expr(Float1D q, const ArcFlare::Filter& expr) {
        if (is_binary_) throw std::invalid_argument("search_filtered_expr: requires dense index");
        if (q.shape(0) != user_dim_) throw std::invalid_argument("search_filtered_expr: dimension mismatch");
        const int k = std::max(1, cached_sp_.k);
        std::vector<uint32_t> ids(static_cast<size_t>(k), UINT32_MAX);
        auto buf = std::make_unique<int64_t[]>(static_cast<size_t>(k));
        {
            nb::gil_scoped_release release;
            thread_local ArcFlare::SearchContext tl_ctx;
            idx_->searchInto(q.data(), expr, cached_sc_, tl_ctx, ids.data(), nullptr);
        }
        for (int i = 0; i < k; ++i)
            buf[static_cast<size_t>(i)] = (ids[static_cast<size_t>(i)] == UINT32_MAX)
                                              ? int64_t(-1)
                                              : static_cast<int64_t>(ids[static_cast<size_t>(i)]);
        int64_t* raw_buf = buf.release();
        nb::capsule owner(raw_buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[1] = {static_cast<size_t>(k)};
        return Int64_1D(raw_buf, 1, shape, owner);
    }

    Int64_2D search_batch_filtered_expr(Float2D queries, const ArcFlare::Filter& expr) {
        if (is_binary_) throw std::invalid_argument("search_batch_filtered_expr: requires dense index");
        if (queries.shape(1) != user_dim_)
            throw std::invalid_argument("search_batch_filtered_expr: dimension mismatch");
        const size_t nq = queries.shape(0);
        const int k = std::max(1, cached_sp_.k);
        const size_t total = nq * static_cast<size_t>(k);
        std::vector<uint32_t> ids_tmp(total, UINT32_MAX);
        auto buf = std::make_unique<int64_t[]>(std::max<size_t>(1, total));
        {
            nb::gil_scoped_release release;
            idx_->searchBatch(queries.data(), nq, expr, cached_sc_, ids_tmp.data(), nullptr);
            convert_u32_to_i64_ids(ids_tmp.data(), buf.get(), total, cached_sc_.n_threads);
        }
        int64_t* raw_buf = buf.release();
        nb::capsule owner(raw_buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[2] = {nq, static_cast<size_t>(k)};
        return Int64_2D(raw_buf, 2, shape, owner);
    }

    Int64_1D search_binary_filtered_expr(Uint8_1D q, const ArcFlare::Filter& expr) {
        if (!idx_->isBinary()) throw std::invalid_argument("search_binary_filtered_expr: requires Metric::Hamming");
        if (q.shape(0) != num_bytes_) throw std::invalid_argument("search_binary_filtered_expr: binary byte mismatch");
        const int k = std::max(1, cached_sp_.k);
        auto buf = std::make_unique<int64_t[]>(static_cast<size_t>(k));
        std::fill_n(buf.get(), k, int64_t(-1));
        std::vector<ArcFlare::SearchResult> hits;
        {
            nb::gil_scoped_release release;
            hits = idx_->searchBinary(q.data(), expr, cached_sc_);
        }
        const size_t copy_n = std::min(hits.size(), static_cast<size_t>(k));
        for (size_t i = 0; i < copy_n; ++i) buf[i] = static_cast<int64_t>(hits[i].id);
        int64_t* raw_buf = buf.release();
        nb::capsule owner(raw_buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[1] = {static_cast<size_t>(k)};
        return Int64_1D(raw_buf, 1, shape, owner);
    }

    Int64_1D search_binary_filtered_ids(Uint8_1D q, Uint32_1D allow_ids) {
        if (!idx_->isBinary()) throw std::invalid_argument("search_binary_filtered_ids: requires Metric::Hamming");
        if (q.shape(0) != num_bytes_) throw std::invalid_argument("search_binary_filtered_ids: binary byte mismatch");
        const int k = std::max(1, cached_sp_.k);
        auto buf = std::make_unique<int64_t[]>(static_cast<size_t>(k));
        const auto fv =
            ArcFlare::FilterView::fromIds(allow_ids.data(), allow_ids.shape(0), ArcFlare::FilterScope::External);
        {
            nb::gil_scoped_release release;
            idx_->searchBinaryFilteredInto(q.data(), fv, cached_sc_, buf.get(), nullptr);
        }
        int64_t* raw_buf = buf.release();
        nb::capsule owner(raw_buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[1] = {static_cast<size_t>(k)};
        return Int64_1D(raw_buf, 1, shape, owner);
    }

    Int64_1D search_binary_filtered_bool_mask(Uint8_1D q, Bool_1D mask, bool invert) {
        if (!idx_->isBinary())
            throw std::invalid_argument("search_binary_filtered_bool_mask: requires Metric::Hamming");
        if (q.shape(0) != num_bytes_)
            throw std::invalid_argument("search_binary_filtered_bool_mask: binary byte mismatch");
        const size_t n_bits = mask.shape(0);
        const int k = std::max(1, cached_sp_.k);
        auto buf = std::make_unique<int64_t[]>(static_cast<size_t>(k));
        {
            nb::gil_scoped_release release;
            const size_t n_words = (n_bits + 63u) >> 6;
            std::vector<uint64_t> words(std::max<size_t>(1u, n_words), 0ULL);
            const bool* mptr = mask.data();
            for (size_t i = 0; i < n_bits; ++i) {
                if (mptr[i]) words[i >> 6] |= (1ULL << (i & 63u));
            }
            const auto fv =
                ArcFlare::FilterView::fromBitset(words.data(), n_bits, ArcFlare::FilterScope::External, invert);
            idx_->searchBinaryFilteredInto(q.data(), fv, cached_sc_, buf.get(), nullptr);
        }
        int64_t* raw_buf = buf.release();
        nb::capsule owner(raw_buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[1] = {static_cast<size_t>(k)};
        return Int64_1D(raw_buf, 1, shape, owner);
    }

    Int64_2D search_binary_batch_filtered_bitset(Uint8_2D queries, Uint64_1D bits, size_t n_bits, bool invert) {
        if (!idx_->isBinary())
            throw std::invalid_argument("search_binary_batch_filtered_bitset: requires Metric::Hamming");
        if (queries.shape(1) != num_bytes_)
            throw std::invalid_argument("search_binary_batch_filtered_bitset: binary byte mismatch");
        const size_t nq = queries.shape(0);
        const int k = std::max(1, cached_sp_.k);
        const size_t total = nq * static_cast<size_t>(k);
        auto buf = std::make_unique<int64_t[]>(std::max<size_t>(1, total));
        const size_t max_bits = bits.shape(0) * 64u;
        const size_t use_bits = (n_bits > 0 && n_bits <= max_bits) ? n_bits : max_bits;
        const auto fv =
            ArcFlare::FilterView::fromBitset(bits.data(), use_bits, ArcFlare::FilterScope::External, invert);
        {
            nb::gil_scoped_release release;
            idx_->searchBinaryBatchFiltered(queries.data(), nq, fv, cached_sc_, buf.get(), nullptr);
        }
        int64_t* raw_buf = buf.release();
        nb::capsule owner(raw_buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[2] = {nq, static_cast<size_t>(k)};
        return Int64_2D(raw_buf, 2, shape, owner);
    }

    Int64_2D search_binary_batch_filtered_expr(Uint8_2D queries, const ArcFlare::Filter& expr) {
        if (!idx_->isBinary())
            throw std::invalid_argument("search_binary_batch_filtered_expr: requires Metric::Hamming");
        if (queries.shape(1) != num_bytes_)
            throw std::invalid_argument("search_binary_batch_filtered_expr: binary byte mismatch");
        const size_t nq = queries.shape(0);
        const int k = std::max(1, cached_sp_.k);
        const size_t total = nq * static_cast<size_t>(k);
        auto buf = std::make_unique<int64_t[]>(std::max<size_t>(1, total));
        {
            nb::gil_scoped_release release;
            idx_->searchBinaryBatchFiltered(queries.data(), nq, expr, cached_sc_, buf.get(), nullptr);
        }
        int64_t* raw_buf = buf.release();
        nb::capsule owner(raw_buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[2] = {nq, static_cast<size_t>(k)};
        return Int64_2D(raw_buf, 2, shape, owner);
    }

    void save(const std::string& dir) const { idx_->save(dir); }

    static PyUnifiedIndex load(const std::string& dir) { return PyUnifiedIndex(ArcFlare::Index::load(dir)); }

    size_t size() const noexcept { return idx_->size(); }
    int dimension() const noexcept { return idx_->dimension(); }
    int metric() const noexcept { return static_cast<int>(idx_->metric()); }
    int m_param() const noexcept { return idx_->config().m; }
    int ef_construction_param() const noexcept { return idx_->config().ef_construction; }
    int quantization_param() const noexcept { return static_cast<int>(idx_->config().quantization); }
    bool is_binary() const noexcept { return idx_->isBinary(); }

private:
    void refresh_raw_ptrs() noexcept {
        raw_dense_ = idx_->rawDense();
        raw_binary_ = idx_->rawBinary();
        internal_dim_ = idx_->internalDim();
        user_dim_ = static_cast<size_t>(idx_->dimension());
        num_bytes_ = static_cast<size_t>(idx_->dimension() / 8);
        is_binary_ = idx_->isBinary();
        is_ip_ = (idx_->metric() == ArcFlare::Metric::InnerProduct);
        cached_sp_ = idx_->resolveSearchParameters(cached_sc_);
    }

    std::shared_ptr<ArcFlare::Index> idx_;
    ArcFlare::ArcFlareIndex* raw_dense_ = nullptr;
    ArcFlare::BinaryIndex* raw_binary_ = nullptr;
    int internal_dim_ = 0;
    size_t user_dim_ = 0;
    size_t num_bytes_ = 0;
    bool is_binary_ = false;
    bool is_ip_ = false;

    ArcFlare::SearchConfig cached_sc_;
    ArcFlare::SearchParameters cached_sp_;
    ArcFlare::SearchContext prep_ctx_;
    std::vector<uint32_t> prep_ids_buf_;
    std::vector<float> prep_dists_buf_;
    std::vector<float> prep_q_f32_;

    Float1D prep_q_f32_holder_;
    Uint8_1D prep_q_u8_holder_;
    Int64_1D prep_out_holder_;
    const float* prep_q_f32_ptr_ = nullptr;
    const uint8_t* prep_q_u8_ptr_ = nullptr;
    int64_t* prep_out_ptr_ = nullptr;

    Float2D batch_q_f32_holder_;
    Uint8_2D batch_q_u8_holder_;
    Int64_2D batch_out_holder_;
    std::vector<float> batch_q_f32_;
    std::vector<uint32_t> batch_ids_scratch_;
    std::vector<float> batch_dists_scratch_;
    const float* batch_q_f32_ptr_ = nullptr;
    const uint8_t* batch_q_u8_ptr_ = nullptr;
    int64_t* batch_out_ptr_ = nullptr;
    size_t batch_nq_ = 0;
    int batch_k_ = 0;
    size_t batch_out_stride_ = 0;
    int batch_n_threads_ = 0;
    std::vector<int64_t> batch_binary_scratch_;
};

NB_MODULE(arcflare_ext, m) {
    m.doc() = "ArcFlare ANN index — nanobind Python bindings";

    nb::class_<PySetIndex>(m, "SetIndex")
        .def(nb::init<int, int, float, int, int, uint64_t, int, float>(), nb::arg("R") = 48, nb::arg("nn_k") = 64,
             nb::arg("alpha") = 1.2f, nb::arg("sig_bits") = 0, nb::arg("n_landmark") = 64, nb::arg("seed") = 42,
             nb::arg("nnd_iters") = 12, nb::arg("nnd_delta") = 0.001f)
        .def("build", &PySetIndex::build, nb::arg("offsets").noconvert(), nb::arg("items").noconvert(),
             nb::arg("n_threads") = 0, "Build from CSR: offsets uint64[n+1], items uint32[nnz].")
        .def("search", &PySetIndex::search, nb::arg("q").noconvert(), nb::arg("k"), nb::arg("ef") = 64,
             nb::arg("rerank") = 0, nb::arg("n_entry") = 0,
             "Top-k ids (ascending 1-Jaccard). q is a contiguous int64 array of set elements (other dtypes raise "
             "TypeError).")
        .def("search_batch", &PySetIndex::search_batch, nb::arg("q_off").noconvert(), nb::arg("q_items").noconvert(),
             nb::arg("k"), nb::arg("ef") = 64, nb::arg("rerank") = 0, nb::arg("n_entry") = 0, nb::arg("n_threads") = 0,
             "Batch Jaccard search over CSR queries.")
        .def("set_query_params", &PySetIndex::set_query_params, nb::arg("ef") = 64, nb::arg("rerank") = 0,
             nb::arg("n_entry") = 0)
        .def("prepare_query", &PySetIndex::prepare_query, nb::arg("q").noconvert(), nb::arg("out").noconvert())
        .def("run_prepared_query", &PySetIndex::run_prepared_query)
        .def("last_prepared_count", &PySetIndex::last_prepared_count)
        .def("prepare_batch_query", &PySetIndex::prepare_batch_query, nb::arg("q_off").noconvert(),
             nb::arg("q_items").noconvert(), nb::arg("out").noconvert(), nb::arg("n_threads") = 0)
        .def("run_batch_query", &PySetIndex::run_batch_query)
        .def("clear_prepared", &PySetIndex::clear_prepared)
        .def("save", &PySetIndex::save, nb::arg("dir"))
        .def("load", &PySetIndex::load, nb::arg("dir"))
        .def("__len__", &PySetIndex::size);

    nb::class_<PyUnifiedIndex>(m, "UnifiedIndex")
        .def(nb::init<int, int, int, int, int, float, int, int, bool, int, bool, int, uint64_t, int, int, int, int, int,
                      int, int, int, bool, bool, bool, int, float, size_t, int, int, int, int, bool, bool, int, float,
                      int>(),
             nb::arg("dimension"), nb::arg("metric") = 0, nb::arg("m") = 24, nb::arg("ef_construction") = 200,
             nb::arg("quantization") = 0, nb::arg("alpha") = 1.0f, nb::arg("m0") = 0, nb::arg("upper_m") = 16,
             nb::arg("keep_pruned") = false, nb::arg("pca_dim") = -1, nb::arg("reorder") = true,
             nb::arg("reorder_mode") = 0, nb::arg("seed") = 42, nb::arg("n_threads") = 0, nb::arg("batch_size") = 50000,
             nb::arg("k_clusters") = 32, nb::arg("n_entry_points") = 8, nb::arg("n_cluster_seeds") = 32,
             nb::arg("ood_k_use") = 0, nb::arg("ood_max_extra_deg") = 0, nb::arg("ood_max_total_deg") = 0,
             nb::arg("skip_global_graph") = false, nb::arg("defer_build") = false, nb::arg("build_scan_tier") = false,
             nb::arg("routing_pq_m") = 0, nb::arg("avq_threshold") = -1.0f, nb::arg("coloc_ram_cap_bytes") = 0,
             nb::arg("emeans_clusters") = 0, nb::arg("sq4u_layout") = 0, nb::arg("rabitq_fs_bits") = 0,
             nb::arg("rabitq_fs_dim") = 0, nb::arg("quantized_build") = false, nb::arg("shuffle_order") = false,
             nb::arg("refine_passes") = 0, nb::arg("refine_alpha") = 1.15f, nb::arg("refine_efc") = 0)
        .def("build", &PyUnifiedIndex::build, nb::arg("data").noconvert())
        .def("build_u8", &PyUnifiedIndex::build_u8, nb::arg("data").noconvert())
        .def("build_binary", &PyUnifiedIndex::build_binary, nb::arg("data").noconvert())
        .def("build_ood", &PyUnifiedIndex::build_ood, nb::arg("data").noconvert(), nb::arg("learn_data").noconvert(),
             nb::arg("learn_nbrs").noconvert())
        .def("build_ood_u8", &PyUnifiedIndex::build_ood_u8, nb::arg("data").noconvert(),
             nb::arg("learn_data").noconvert(), nb::arg("learn_nbrs").noconvert())
        .def("begin_build", &PyUnifiedIndex::begin_build, nb::arg("expected_n"))
        .def("append_build_chunk", &PyUnifiedIndex::append_build_chunk, nb::arg("data").noconvert())
        .def("finalize_build", &PyUnifiedIndex::finalize_build)
        .def("insert", &PyUnifiedIndex::insert, nb::arg("vec").noconvert())
        .def("insert_batch", &PyUnifiedIndex::insert_batch, nb::arg("data").noconvert(), nb::arg("n_threads") = 0)
        .def("insert_binary", &PyUnifiedIndex::insert_binary, nb::arg("vec").noconvert())
        .def("remove", &PyUnifiedIndex::remove, nb::arg("id"))
        .def("rebalance", &PyUnifiedIndex::rebalance, nb::arg("m") = 0, nb::arg("ef_construction") = 0)
        .def("set_search_config", &PyUnifiedIndex::set_search_config, nb::arg("k") = 10, nb::arg("ef") = 0,
             nb::arg("n_threads") = 0, nb::arg("rerank_n") = 0, nb::arg("term_eps") = -1.0f,
             nb::arg("hnsw_seed") = true, nb::arg("pf2hop") = true, nb::arg("n_probe") = 1, nb::arg("max_visits") = 0,
             nb::arg("rerank_factor") = 0, nb::arg("n_cluster_probe") = 0, nb::arg("n_cluster_seeds") = 0,
             nb::arg("cap_cluster_members") = 0, nb::arg("adaptive_probe_ratio") = 0.0f,
             nb::arg("presort_seed_mult") = 0, nb::arg("scan_reorder") = -1, nb::arg("adaptive_stop") = 0.0f)
        .def("prepare_query", &PyUnifiedIndex::prepare_query_f32, nb::arg("query").noconvert(),
             nb::arg("out").noconvert())
        .def("prepare_query", &PyUnifiedIndex::prepare_query_u8, nb::arg("query").noconvert(),
             nb::arg("out").noconvert())
        .def("run_prepared_query", &PyUnifiedIndex::run_prepared_query)
        .def("prepare_batch_query", &PyUnifiedIndex::prepare_batch_query_f32, nb::arg("queries").noconvert(),
             nb::arg("out").noconvert(), nb::arg("n_threads") = 0)
        .def("prepare_batch_query", &PyUnifiedIndex::prepare_batch_query_u8, nb::arg("queries").noconvert(),
             nb::arg("out").noconvert(), nb::arg("n_threads") = 0)
        .def("run_batch_query", &PyUnifiedIndex::run_batch_query)
        .def("clear_prepared", &PyUnifiedIndex::clear_prepared)
        .def("search_into", &PyUnifiedIndex::search_into_f32, nb::arg("query").noconvert(), nb::arg("out").noconvert())
        .def("search_into", &PyUnifiedIndex::search_into_u8, nb::arg("query").noconvert(), nb::arg("out").noconvert())
        .def("search_batch_into", &PyUnifiedIndex::search_batch_into_f32, nb::arg("queries").noconvert(),
             nb::arg("out").noconvert(), nb::arg("n_threads") = 0)
        .def("search_batch_into", &PyUnifiedIndex::search_batch_into_u8, nb::arg("queries").noconvert(),
             nb::arg("out").noconvert(), nb::arg("n_threads") = 0)
        .def("search_f32", &PyUnifiedIndex::search_f32, nb::arg("query").noconvert())
        .def("search_binary", &PyUnifiedIndex::search_binary, nb::arg("query").noconvert())
        .def("search_batch_f32", &PyUnifiedIndex::search_batch_f32, nb::arg("queries").noconvert())
        .def("search_batch_binary", &PyUnifiedIndex::search_batch_binary, nb::arg("queries").noconvert())
        .def("set_attr_int", &PyUnifiedIndex::set_attr_int, nb::arg("id"), nb::arg("field"), nb::arg("val"))
        .def("set_attr_double", &PyUnifiedIndex::set_attr_double, nb::arg("id"), nb::arg("field"), nb::arg("val"))
        .def("set_attr_str", &PyUnifiedIndex::set_attr_str, nb::arg("id"), nb::arg("field"), nb::arg("val"))
        .def("remove_attrs", &PyUnifiedIndex::remove_attrs, nb::arg("id"))
        .def("build_tags", &PyUnifiedIndex::build_tags, nb::arg("doc_indptr").noconvert(),
             nb::arg("doc_tags").noconvert(), nb::arg("n_tags"))
        .def("search_batch_tags", &PyUnifiedIndex::search_batch_tags, nb::arg("queries").noconvert(),
             nb::arg("q_indptr").noconvert(), nb::arg("q_tags").noconvert())
        .def("search_filtered_bitset", &PyUnifiedIndex::search_filtered_bitset, nb::arg("query").noconvert(),
             nb::arg("bits").noconvert(), nb::arg("n_bits") = 0, nb::arg("invert") = false)
        .def("search_filtered_ids", &PyUnifiedIndex::search_filtered_ids, nb::arg("query").noconvert(),
             nb::arg("ids").noconvert())
        .def("search_filtered_bool_mask", &PyUnifiedIndex::search_filtered_bool_mask, nb::arg("query").noconvert(),
             nb::arg("mask").noconvert(), nb::arg("invert") = false)
        .def("search_batch_filtered_bitset", &PyUnifiedIndex::search_batch_filtered_bitset,
             nb::arg("queries").noconvert(), nb::arg("bits").noconvert(), nb::arg("n_bits") = 0,
             nb::arg("invert") = false)
        .def("search_binary_filtered_bitset", &PyUnifiedIndex::search_binary_filtered_bitset,
             nb::arg("query").noconvert(), nb::arg("bits").noconvert(), nb::arg("n_bits") = 0,
             nb::arg("invert") = false)
        .def("search_filtered_expr", &PyUnifiedIndex::search_filtered_expr, nb::arg("query").noconvert(),
             nb::arg("filter"))
        .def("search_batch_filtered_expr", &PyUnifiedIndex::search_batch_filtered_expr, nb::arg("queries").noconvert(),
             nb::arg("filter"))
        .def("search_binary_filtered_expr", &PyUnifiedIndex::search_binary_filtered_expr, nb::arg("query").noconvert(),
             nb::arg("filter"))
        .def("search_binary_filtered_ids", &PyUnifiedIndex::search_binary_filtered_ids, nb::arg("query").noconvert(),
             nb::arg("ids").noconvert())
        .def("search_binary_filtered_bool_mask", &PyUnifiedIndex::search_binary_filtered_bool_mask,
             nb::arg("query").noconvert(), nb::arg("mask").noconvert(), nb::arg("invert") = false)
        .def("search_binary_batch_filtered_bitset", &PyUnifiedIndex::search_binary_batch_filtered_bitset,
             nb::arg("queries").noconvert(), nb::arg("bits").noconvert(), nb::arg("n_bits") = 0,
             nb::arg("invert") = false)
        .def("search_binary_batch_filtered_expr", &PyUnifiedIndex::search_binary_batch_filtered_expr,
             nb::arg("queries").noconvert(), nb::arg("filter"))
        .def("save", &PyUnifiedIndex::save, nb::arg("dir"))
        .def_static("load", &PyUnifiedIndex::load, nb::arg("dir"))
        .def("dimension", &PyUnifiedIndex::dimension)
        .def("metric", &PyUnifiedIndex::metric)
        .def("m", &PyUnifiedIndex::m_param)
        .def("ef_construction", &PyUnifiedIndex::ef_construction_param)
        .def("quantization", &PyUnifiedIndex::quantization_param)
        .def("is_binary", &PyUnifiedIndex::is_binary)
        .def("__len__", &PyUnifiedIndex::size);

    auto py_to_filter_value = [](nb::handle obj) -> ArcFlare::FilterValue {
        if (nb::isinstance<nb::str>(obj)) return nb::cast<std::string>(obj);
        if (nb::isinstance<nb::bool_>(obj)) {
            throw std::invalid_argument("Filter value must be int, float, or str (not bool)");
        }
        if (nb::isinstance<nb::int_>(obj)) return nb::cast<int64_t>(obj);
        if (nb::isinstance<nb::float_>(obj)) return nb::cast<double>(obj);
        throw std::invalid_argument("Filter value must be int, float, or str");
    };

    nb::class_<ArcFlare::Filter>(m, "Filter")
        .def_static(
            "eq",
            [py_to_filter_value](const std::string& field, nb::handle val) {
                return ArcFlare::Filter::eq(field, py_to_filter_value(val));
            },
            nb::arg("field"), nb::arg("value"))
        .def_static(
            "ne",
            [py_to_filter_value](const std::string& field, nb::handle val) {
                return ArcFlare::Filter::ne(field, py_to_filter_value(val));
            },
            nb::arg("field"), nb::arg("value"))
        .def_static(
            "lt",
            [py_to_filter_value](const std::string& field, nb::handle val) {
                return ArcFlare::Filter::lt(field, py_to_filter_value(val));
            },
            nb::arg("field"), nb::arg("value"))
        .def_static(
            "le",
            [py_to_filter_value](const std::string& field, nb::handle val) {
                return ArcFlare::Filter::le(field, py_to_filter_value(val));
            },
            nb::arg("field"), nb::arg("value"))
        .def_static(
            "gt",
            [py_to_filter_value](const std::string& field, nb::handle val) {
                return ArcFlare::Filter::gt(field, py_to_filter_value(val));
            },
            nb::arg("field"), nb::arg("value"))
        .def_static(
            "ge",
            [py_to_filter_value](const std::string& field, nb::handle val) {
                return ArcFlare::Filter::ge(field, py_to_filter_value(val));
            },
            nb::arg("field"), nb::arg("value"))
        .def_static(
            "between",
            [py_to_filter_value](const std::string& field, nb::handle lo, nb::handle hi) {
                return ArcFlare::Filter::between(field, py_to_filter_value(lo), py_to_filter_value(hi));
            },
            nb::arg("field"), nb::arg("lo"), nb::arg("hi"))
        .def_static(
            "in_",
            [py_to_filter_value](const std::string& field, nb::sequence vals) {
                std::vector<ArcFlare::FilterValue> vec;
                for (nb::handle item : vals) vec.push_back(py_to_filter_value(item));
                return ArcFlare::Filter::in(field, std::move(vec));
            },
            nb::arg("field"), nb::arg("values"))
        .def("__and__", [](const ArcFlare::Filter& a, const ArcFlare::Filter& b) { return a && b; })
        .def("__or__", [](const ArcFlare::Filter& a, const ArcFlare::Filter& b) { return a || b; })
        .def("__invert__", [](const ArcFlare::Filter& a) { return !a; });
}
