#include "IndexInternal.hpp"
#include "IndexSearchInternal.hpp"
#include "arcflare/Index.hpp"
#include "arcflare/QueryNorm.hpp"
#include "arcflare/RaBitQ.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/TlsVisited.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <shared_mutex>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ArcFlare {

namespace {

inline bool mark_vis_dirty_rbq(uint32_t id, std::vector<uint64_t, AlignedAlloc<uint64_t, 64>>& vis,
                               std::vector<uint64_t>& vis_dirty) noexcept {
    const size_t w = static_cast<size_t>(id) >> 6;
    const uint64_t bit = 1ULL << (id & 63u);
    uint64_t& word = vis[w];
    if (word & bit) return true;
    word |= bit;
    vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
    return false;
}

// SoA ef-bounded sorted beam frontier carrying (id, est, lb) for RaBitQ + statistical lower-bound pruning.
struct RbqPool {
    static constexpr uint32_t kMask = 0x7fffffffu;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> ids_;
    std::vector<float, AlignedAlloc<float, 64>> dists_;
    std::vector<float, AlignedAlloc<float, 64>> lbs_;
    int size_ = 0;
    int cur_ = 0;
    int ef_ = 0;
    int capacity_ = 0;

    static inline uint32_t rawid(uint32_t id) noexcept { return id & kMask; }
    static inline bool checked(uint32_t id) noexcept { return (id >> 31) & 1u; }

    inline void reset(int ef, int cap) {
        if (ef < 1) ef = 1;
        ef_ = ef;
        capacity_ = std::max(ef_, cap);
        size_ = 0;
        cur_ = 0;
        const size_t need = static_cast<size_t>(capacity_) + 17u;
        if (ids_.size() < need) ids_.resize(need);
        if (dists_.size() < need) dists_.resize(need, std::numeric_limits<float>::infinity());
        if (lbs_.size() < need) lbs_.resize(need, std::numeric_limits<float>::infinity());
    }

    inline int find_pos(float est) const noexcept {
        const int sz = size_;
        const float* __restrict__ dp = AF_ASSUME_ALIGNED(dists_.data(), 64);
#if defined(__AVX512F__)
        if (sz <= 64) {
            const __m512 vd = _mm512_set1_ps(est);
            auto cnt16 = [&](int off) __attribute__((always_inline)) -> uint64_t {
                return static_cast<uint64_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(dp + off), vd, _CMP_LE_OQ));
            };
            if (sz <= 16) return std::min(std::popcount(static_cast<unsigned>(cnt16(0))), sz);
            if (sz <= 32) return std::min(std::popcount(static_cast<unsigned>(cnt16(0) | (cnt16(16) << 16))), sz);
            return std::min(std::popcount(cnt16(0) | (cnt16(16) << 16) | (cnt16(32) << 32) | (cnt16(48) << 48)), sz);
        }
#elif defined(__AVX2__)
        if (sz <= 32) {
            const __m256 vd = _mm256_set1_ps(est);
            auto m8 = [&](int off) __attribute__((always_inline)) -> uint32_t {
                return static_cast<uint32_t>(
                    _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(dp + off), vd, _CMP_LE_OQ)));
            };
            const uint32_t m32 = m8(0) | ((sz > 8) ? (m8(8) << 8) : 0u) | ((sz > 16) ? (m8(16) << 16) : 0u) |
                                 ((sz > 24) ? (m8(24) << 24) : 0u);
            return std::min(std::popcount(m32), sz);
        }
#endif
        int lo = 0, hi = sz;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            const int m = -static_cast<int>(dp[mid] > est);
            hi = (mid & m) | (hi & ~m);
            lo = (lo & m) | ((mid + 1) & ~m);
        }
        return lo;
    }

    inline bool insert(uint32_t u, float est, float lb) noexcept {
        if (size_ == capacity_ && est >= dists_[size_ - 1]) return false;
        const int lo = find_pos(est);
        const int n = (size_ == capacity_ ? size_ - 1 : size_) - lo;
        if (n > 0) {
            std::memmove(&ids_[lo + 1], &ids_[lo], static_cast<size_t>(n) * sizeof(uint32_t));
            std::memmove(&dists_[lo + 1], &dists_[lo], static_cast<size_t>(n) * sizeof(float));
            std::memmove(&lbs_[lo + 1], &lbs_[lo], static_cast<size_t>(n) * sizeof(float));
        }
        ids_[lo] = u;
        dists_[lo] = est;
        lbs_[lo] = lb;
        if (size_ < capacity_) ++size_;
        if (lo < cur_) cur_ = lo;
        return true;
    }

    inline bool has_next() const noexcept { return cur_ < size_ && cur_ < ef_; }
    inline float next_dist() const noexcept { return dists_[cur_]; }
    inline float d_k(int k_out) const noexcept {
        return (size_ >= k_out && k_out > 0) ? dists_[k_out - 1] : std::numeric_limits<float>::infinity();
    }
    inline float worst_dist() const noexcept {
        return (size_ == capacity_ && size_ > 0) ? dists_[size_ - 1] : std::numeric_limits<float>::infinity();
    }

    inline uint32_t pop() noexcept {
        ids_[cur_] |= (1u << 31);
        const int pre = cur_;
        while (cur_ < size_ && checked(ids_[cur_])) ++cur_;
        return rawid(ids_[pre]);
    }
};

struct RbqTlsScratch {
    std::vector<float, AlignedAlloc<float, 64>> q_work;
    std::vector<float, AlignedAlloc<float, 64>> q_rot;
    rabitq::QueryPrep1b qp1;
    rabitq::QueryPrep4b qp4;
    RbqPool pool;
};

} // namespace

struct SymArena {
    size_t N = 0;
    int d_pad = 0;
    int bits = 2;
    int n_groups = 0;
    size_t blk_bytes = 0;
    std::vector<uint32_t> valid_mask;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> nbr_ids;
    std::vector<float, AlignedAlloc<float, 64>> f_add;
    std::vector<float, AlignedAlloc<float, 64>> f_rescale;
    std::vector<float, AlignedAlloc<float, 64>> f_qbias;
    std::vector<float, AlignedAlloc<float, 64>> err_bound;
    std::vector<int32_t, AlignedAlloc<int32_t, 64>> csum;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> blk_data;

    void resize(size_t n_nodes, int dp, int b) {
        N = n_nodes;
        d_pad = dp;
        bits = b;
        const int grp_dims = (b == 1) ? 4 : 2;
        n_groups = (dp + grp_dims - 1) / grp_dims;
        blk_bytes = static_cast<size_t>(n_groups) * 16;
        valid_mask.assign(N, 0u);
        nbr_ids.assign(N * 32, UINT32_MAX);
        f_add.assign(N * 32, 0.0f);
        f_rescale.assign(N * 32, 0.0f);
        f_qbias.assign(N * 32, 0.0f);
        err_bound.assign(N * 32, 0.0f);
        csum.assign(N * 32, 0);
        blk_data.assign(N * blk_bytes, uint8_t(0));
    }

    void insertSlot(size_t node, int slot, uint32_t id, const uint8_t* code, const rabitq::QuantMeta& meta) noexcept {
        if (slot < 0 || slot >= 32 || node >= N) return;
        const size_t base = node * 32;
        rabitq::insert_slot_32(slot, id, code, meta, bits, d_pad, n_groups, nbr_ids.data() + base, f_add.data() + base,
                               f_rescale.data() + base, f_qbias.data() + base, err_bound.data() + base,
                               csum.data() + base, blk_data.data() + node * blk_bytes);
        valid_mask[node] |= (uint32_t{1} << slot);
    }

    void score32(size_t node, const rabitq::QueryPrep& qp, float out_est[32], float out_lb[32]) const noexcept {
        const size_t base32 = node * 32;
        rabitq::score32_block(blk_data.data() + node * blk_bytes, n_groups, valid_mask[node], f_add.data() + base32,
                              f_rescale.data() + base32, f_qbias.data() + base32, err_bound.data() + base32,
                              csum.data() + base32, qp, out_est, out_lb);
    }
};

struct ArcFlareIndex::Phase3State {
    bool has_rabitq = false;
    int bits = 2;
    bool symphony_dynamic = false;
    bool error_bound_pruning = false;
    bool coloc_enabled = false;
    float err_scale = 2.1f;
    rabitq::BlockOrthogonalTransform orth;
    rabitq::Inline1bStore inline_1b;
    rabitq::Ex4bStore ex4b;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> rbq1b_coloc;
    rabitq::QuantizerRing qring;
    SymArena sym_arena;
};

namespace {

void buildLegacyRingSlot0(size_t N, int D, int d_pad, int bits, const uint16_t* raw_flat, const SRHT* srht,
                          rabitq::RaBitQStore& store) {
    const int cb = (bits == 1) ? ((d_pad + 7) / 8) : ((d_pad + 3) / 4);
    store.d_pad = d_pad;
    store.bits = bits;
    store.code_bytes = cb;
    store.centroid.assign(static_cast<size_t>(d_pad), 0.0f);
    store.codes.assign(N * static_cast<size_t>(cb), uint8_t(0));
    store.metas.resize(N);

    if (N == 0) return;
    std::vector<double> mean(static_cast<size_t>(d_pad), 0.0);
    const size_t samp = std::min<size_t>(N, 4096);
    const size_t step = std::max<size_t>(1, N / samp);
    size_t cnt = 0;
    std::vector<float> tmp(static_cast<size_t>(d_pad), 0.0f), rot(static_cast<size_t>(d_pad), 0.0f);
    for (size_t i = 0; i < N && cnt < samp; i += step) {
        const uint16_t* row = raw_flat + i * static_cast<size_t>(D);
        std::fill(tmp.begin(), tmp.end(), 0.0f);
        decode_fp16_row(row, tmp.data(), D);
        if (srht)
            srht->apply(tmp.data(), rot.data());
        else
            std::copy(tmp.begin(), tmp.end(), rot.begin());
        for (int d = 0; d < d_pad; ++d) mean[static_cast<size_t>(d)] += rot[static_cast<size_t>(d)];
        ++cnt;
    }
    if (cnt > 0) {
        for (int d = 0; d < d_pad; ++d)
            store.centroid[static_cast<size_t>(d)] = static_cast<float>(mean[static_cast<size_t>(d)] / cnt);
    }

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<float> t(static_cast<size_t>(d_pad), 0.0f), r(static_cast<size_t>(d_pad), 0.0f);
#ifdef _OPENMP
#pragma omp for schedule(static, 256)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(N); ++i) {
            const uint16_t* row = raw_flat + static_cast<size_t>(i) * static_cast<size_t>(D);
            decode_fp16_row(row, t.data(), D);
            if (srht)
                srht->apply(t.data(), r.data());
            else
                std::copy(t.begin(), t.end(), r.begin());
            rabitq::encode_vector(r.data(), store.centroid.data(), d_pad, bits,
                                  store.codes.data() + static_cast<size_t>(i) * static_cast<size_t>(cb),
                                  store.metas[static_cast<size_t>(i)]);
        }
    }
}

void buildColoc1bLocked(const SoAGraph& graph, const rabitq::Inline1bStore& inline_1b,
                        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& coloc) {
    coloc.clear();
    const size_t rb = inline_1b.rec_bytes;
    if (rb == 0 || rb > 80 || graph.hasAnyOverflow() || graph.hasTombstones()) return;
    const size_t n_edges = graph.edgeCount();
    const size_t n_nodes = graph.size();
    if (n_edges == 0 || n_nodes == 0) return;
    if (n_edges > (1536ULL << 20) / rb) return;

    const uint32_t* eids = graph.edgeIdsData();
    coloc.resize(n_edges * rb);
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 4096)
#endif
    for (size_t e = 0; e < n_edges; ++e) {
        if (e + 4 < n_edges) {
            const uint32_t u_pf = eids[e + 4];
            if (u_pf < n_nodes) __builtin_prefetch(inline_1b.recordAt(u_pf), 0, 1);
        }
        const uint32_t u = eids[e];
        uint8_t* dst = coloc.data() + e * rb;
        if (u < n_nodes) {
            std::memcpy(dst, inline_1b.recordAt(u), rb);
        } else {
            std::memset(dst, 0, rb);
        }
    }
}

} // namespace

bool ArcFlareIndex::hasRaBitQ() const noexcept {
    return p3_state_ && p3_state_->has_rabitq;
}

uint32_t ArcFlareIndex::quantizerPageGen(uint32_t page_id) const noexcept {
    return p3_state_ ? p3_state_->qring.activeGenForNode(page_id << 16) : 0u;
}

void ArcFlareIndex::setRaBitQErrorScale(float c_err) noexcept {
    if (!p3_state_) p3_state_ = std::make_shared<Phase3State>();
    p3_state_->err_scale = c_err;
}

void ArcFlareIndex::enableRaBitQColoc(bool on) {
    if (!p3_state_) p3_state_ = std::make_shared<Phase3State>();
    p3_state_->coloc_enabled = on;
    if (!on) {
        p3_state_->rbq1b_coloc.clear();
        p3_state_->rbq1b_coloc.shrink_to_fit();
        return;
    }
    if (p3_state_->has_rabitq && (p3_state_->bits == 1 || p3_state_->bits == 4) && graph_) {
        std::shared_lock<std::shared_mutex> lock(graph_->mutex());
        buildColoc1bLocked(*graph_, p3_state_->inline_1b, p3_state_->rbq1b_coloc);
    }
}

static void rebuildSymArenaLocked(const SoAGraph& graph, const rabitq::RaBitQStore& store, SymArena& sym_arena) {
    const size_t N = graph.size();
    sym_arena.resize(N, store.d_pad, store.bits);
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 64)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(N); ++i) {
        const auto nb = graph.getNeighbors(static_cast<uint32_t>(i));
        const int lim = std::min<int>(32, static_cast<int>(nb.size()));
        for (int s = 0; s < lim; ++s) {
            const uint32_t u = nb[static_cast<size_t>(s)];
            if (u < N) {
                sym_arena.insertSlot(static_cast<size_t>(i), s, u,
                                     store.codes.data() + static_cast<size_t>(u) * store.code_bytes, store.metas[u]);
            }
        }
    }
}

void ArcFlareIndex::enableSymphonyDynamic(bool on) {
    if (!p3_state_) p3_state_ = std::make_shared<Phase3State>();
    p3_state_->symphony_dynamic = on;
    if (on && p3_state_->has_rabitq && graph_) {
        const size_t N = graph_->size();
        const int D = prop_.dimension;
        if (p3_state_->qring.slots[0].codes.empty()) {
            ensureRawFp16();
            const int d_pad = (d_eff_ > 0) ? d_eff_ : ((D + 15) & ~15);
            const int ring_bits = (p3_state_->bits == 2) ? 2 : 1;
            buildLegacyRingSlot0(N, D, d_pad, ring_bits, raw_flat_.data(), srht_.get(), p3_state_->qring.slots[0]);
        }
        rebuildSymArenaLocked(*graph_, p3_state_->qring.slots[0], p3_state_->sym_arena);
    }
}

void ArcFlareIndex::enableErrorBoundPruning(bool on) {
    if (!p3_state_) p3_state_ = std::make_shared<Phase3State>();
    p3_state_->error_bound_pruning = on;
}

void ArcFlareIndex::buildRaBitQ(int bits) {
    if (!graph_) throw std::runtime_error("buildRaBitQ: no graph");
    if (bits != 1 && bits != 2 && bits != 4) {
        throw std::invalid_argument("buildRaBitQ: bits must be 1, 2, or 4");
    }
    std::unique_lock<std::shared_mutex> lock = graph_->lockExclusive();
    ensureRawFp16();
    if (!p3_state_) p3_state_ = std::make_shared<Phase3State>();
    p3_state_->bits = bits;
    p3_state_->qring.target_gen.store(0, std::memory_order_relaxed);
    for (auto& g : p3_state_->qring.page_gen) g.store(0, std::memory_order_relaxed);

    const size_t N = graph_->size();
    const int D = prop_.dimension;

    if (bits == 2) {
        p3_state_->inline_1b = {};
        p3_state_->ex4b = {};
        p3_state_->rbq1b_coloc.clear();
        const int d_pad = (d_eff_ > 0) ? d_eff_ : ((D + 15) & ~15);
        buildLegacyRingSlot0(N, D, d_pad, 2, raw_flat_.data(), srht_.get(), p3_state_->qring.slots[0]);
    } else {
        p3_state_->qring.slots[0] = {};
        p3_state_->qring.slots[1] = {};
        p3_state_->rbq1b_coloc.clear();

        p3_state_->orth.init(D);
        const int d_pad = p3_state_->orth.d_pad;
        const size_t rb1 = rabitq::rec_bytes_1b(d_pad);
        p3_state_->inline_1b.d_pad = d_pad;
        p3_state_->inline_1b.rec_bytes = rb1;
        p3_state_->inline_1b.centroid.assign(static_cast<size_t>(d_pad), 0.0f);
        p3_state_->inline_1b.records.assign(N * rb1, uint8_t(0));

        const size_t rb4 = (bits == 4) ? rabitq::rec_bytes_ex4b(d_pad) : 0u;
        if (bits == 4) {
            p3_state_->ex4b.d_pad = d_pad;
            p3_state_->ex4b.rec_bytes = rb4;
            p3_state_->ex4b.records.assign(N * rb4, uint8_t(0));
        } else {
            p3_state_->ex4b = {};
        }

        if (N > 0) {
            std::vector<double> mean(static_cast<size_t>(d_pad), 0.0);
            const size_t samp = std::min<size_t>(N, 4096);
            const size_t step = std::max<size_t>(1, N / samp);
            size_t cnt = 0;
            std::vector<float> tmp(static_cast<size_t>(D), 0.0f), rot(static_cast<size_t>(d_pad), 0.0f);
            for (size_t i = 0; i < N && cnt < samp; i += step) {
                const uint16_t* row = raw_flat_.data() + i * static_cast<size_t>(D);
                decode_fp16_row(row, tmp.data(), D);
                p3_state_->orth.apply(tmp.data(), D, rot.data());
                for (int d = 0; d < d_pad; ++d) mean[static_cast<size_t>(d)] += rot[static_cast<size_t>(d)];
                ++cnt;
            }
            if (cnt > 0) {
                for (int d = 0; d < d_pad; ++d) {
                    p3_state_->inline_1b.centroid[static_cast<size_t>(d)] =
                        static_cast<float>(mean[static_cast<size_t>(d)] / static_cast<double>(cnt));
                }
            }

            const float* cent = p3_state_->inline_1b.centroid.data();
            uint8_t* rec1_base = p3_state_->inline_1b.records.data();
            uint8_t* rec4_base = (bits == 4) ? p3_state_->ex4b.records.data() : nullptr;
#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                std::vector<float> t(static_cast<size_t>(D), 0.0f), r(static_cast<size_t>(d_pad), 0.0f);
#ifdef _OPENMP
#pragma omp for schedule(static, 256)
#endif
                for (int64_t i = 0; i < static_cast<int64_t>(N); ++i) {
                    const uint16_t* row = raw_flat_.data() + static_cast<size_t>(i) * static_cast<size_t>(D);
                    decode_fp16_row(row, t.data(), D);
                    p3_state_->orth.apply(t.data(), D, r.data());
                    uint8_t* dst1 = rec1_base + static_cast<size_t>(i) * rb1;
                    if (bits == 4) {
                        uint8_t* dst4 = rec4_base + static_cast<size_t>(i) * rb4;
                        rabitq::encode_vector_ex4b(r.data(), cent, d_pad, dst1, dst4);
                    } else {
                        rabitq::encode_inline_1b(r.data(), cent, d_pad, dst1);
                    }
                }
            }
        }
        if (p3_state_->coloc_enabled) {
            buildColoc1bLocked(*graph_, p3_state_->inline_1b, p3_state_->rbq1b_coloc);
        }
    }

    p3_state_->has_rabitq = true;
    if (p3_state_->symphony_dynamic) {
        if (p3_state_->qring.slots[0].codes.empty()) {
            const int d_pad = (d_eff_ > 0) ? d_eff_ : ((D + 15) & ~15);
            buildLegacyRingSlot0(N, D, d_pad, 1, raw_flat_.data(), srht_.get(), p3_state_->qring.slots[0]);
        }
        rebuildSymArenaLocked(*graph_, p3_state_->qring.slots[0], p3_state_->sym_arena);
    }
}

void ArcFlareIndex::migrateQuantizerPage(uint32_t page_id, const std::vector<float>& new_centroid) {
    if (!p3_state_ || !p3_state_->has_rabitq || !graph_) return;
    ensureRawFp16();
    const size_t N = graph_->size();
    const int D = prop_.dimension;
    if (p3_state_->qring.slots[0].codes.empty()) {
        const int d_pad = (d_eff_ > 0) ? d_eff_ : ((D + 15) & ~15);
        const int ring_bits = (p3_state_->bits == 2) ? 2 : 1;
        buildLegacyRingSlot0(N, D, d_pad, ring_bits, raw_flat_.data(), srht_.get(), p3_state_->qring.slots[0]);
    }
    const int d_pad = p3_state_->qring.slots[0].d_pad;
    const int bits = p3_state_->qring.slots[0].bits;
    std::vector<float> cent_fit(static_cast<size_t>(d_pad), 0.0f);
    const size_t copy_n = std::min(cent_fit.size(), new_centroid.size());
    std::copy_n(new_centroid.data(), copy_n, cent_fit.data());

    std::vector<float> tmp(static_cast<size_t>(d_pad), 0.0f);
    p3_state_->qring.migratePage(page_id, N, cent_fit, d_pad, bits, [&](uint32_t id, float* out) {
        const uint16_t* row = raw_flat_.data() + static_cast<size_t>(id) * static_cast<size_t>(D);
        std::fill(tmp.begin(), tmp.end(), 0.0f);
        decode_fp16_row(row, tmp.data(), D);
        if (srht_)
            srht_->apply(tmp.data(), out);
        else
            std::copy(tmp.begin(), tmp.end(), out);
    });
}

void ArcFlareIndex::searchRaBitQImpl(const float* query, int qdim, const SearchParameters& params, SearchContext& ctx,
                                     bool acquire_lock, uint32_t* flat_ids, float* flat_dists) const {
    if (!p3_state_ || !p3_state_->has_rabitq || !graph_) {
        std::vector<float> qv(query, query + qdim);
        auto res = search(qv, params, ctx);
        write_flat_topk(res, params.k, flat_ids, flat_dists);
        return;
    }

    std::shared_lock<std::shared_mutex> lock;
    if (acquire_lock) {
        graph_->yieldToWriters();
        lock = std::shared_lock<std::shared_mutex>(graph_->mutex());
    }

    ctx.stats = {};
    ctx.final_results.clear();
    const int k = params.k;
    if (k <= 0) return;
    const size_t N = graph_->size();
    const int D = prop_.dimension;
    if (N == 0 || qdim <= 0) return;

    const auto& ring = p3_state_->qring;
    const bool has_gen1 = ring.target_gen.load(std::memory_order_acquire) > 0;
    const bool use_sym = p3_state_->symphony_dynamic && p3_state_->sym_arena.N == N && !has_gen1;

    // Fast production path for inline 1-bit (`bits == 1`) & ExRaBitQ 1+3 (`bits == 4`)
    if ((p3_state_->bits == 1 || p3_state_->bits == 4) && !has_gen1 && !use_sym &&
        p3_state_->inline_1b.records.size() >= N * p3_state_->inline_1b.rec_bytes) {
        thread_local RbqTlsScratch tls;
        const auto& s1b = p3_state_->inline_1b;
        const int d_pad = s1b.d_pad;
        const size_t rb1 = s1b.rec_bytes;
        const float c_err = p3_state_->err_scale;
        const bool is_ex4b =
            (p3_state_->bits == 4) && (p3_state_->ex4b.records.size() >= N * p3_state_->ex4b.rec_bytes);

        if (static_cast<int>(tls.q_work.size()) < std::max(D, d_pad))
            tls.q_work.resize(static_cast<size_t>(std::max(D, d_pad)));
        if (static_cast<int>(tls.q_rot.size()) < d_pad) tls.q_rot.resize(static_cast<size_t>(d_pad));

        normalize_and_pad_query(query, std::min(D, qdim), D, static_cast<size_t>(D), is_angular_, tls.q_work.data());
        p3_state_->orth.apply(tls.q_work.data(), D, tls.q_rot.data());
        rabitq::prepare_query_1b(tls.q_rot.data(), s1b.centroid.data(), d_pad, tls.qp1);
        if (is_ex4b) {
            rabitq::prepare_query_4b(tls.q_rot.data(), s1b.centroid.data(), d_pad, tls.qp4);
        }

        const int ef = std::max(k, params.ef > 0 ? params.ef : k * 2);
        const bool skip_rerank = (params.rerank_n < 0);
        const int rerank_n =
            skip_rerank ? k
                        : std::max(k, params.rerank_n > 0 ? params.rerank_n
                                                          : (params.rerank_factor > 0 ? k * params.rerank_factor : ef));
        const int cap = std::max(ef, rerank_n);
        tls.pool.reset(ef, cap);

        const size_t vis_words = (N + 63u) >> 6;
        // L1D-resident VisitedHashTable (with automatic spill-to-bitset) avoids scattered RMW misses on large N.
        bool use_ht = (vis_words >= 512u && ef <= 256);
        const size_t ht_cap = (ef <= 64) ? 2048u : 4096u;
        if (use_ht) {
            ctx.vis_ht.reset(ht_cap, N);
        } else {
            clear_dirty_vis_bitset(vis_words, ctx.vis, ctx.vis_dirty);
        }
        auto vis_mark = [&](uint32_t id) __attribute__((always_inline)) -> bool {
            if (use_ht) {
                if (!ctx.vis_ht.can_fit(1)) [[unlikely]] {
                    ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                    use_ht = false;
                    return mark_vis_dirty_rbq(id, ctx.vis, ctx.vis_dirty);
                }
                return ctx.vis_ht.check_and_mark(id);
            }
            return mark_vis_dirty_rbq(id, ctx.vis, ctx.vis_dirty);
        };
        const uint8_t* __restrict__ rec1_base = s1b.records.data();
        const uint8_t* __restrict__ rec4_base = is_ex4b ? p3_state_->ex4b.records.data() : nullptr;
        const size_t rb4 = p3_state_->ex4b.rec_bytes;

        const bool has_dyn = graph_->hasTombstones() || graph_->hasAnyOverflow();
        const bool use_coloc =
            !has_dyn && !p3_state_->rbq1b_coloc.empty() && p3_state_->rbq1b_coloc.size() == graph_->edgeCount() * rb1;
        const uint8_t* __restrict__ coloc_base = use_coloc ? p3_state_->rbq1b_coloc.data() : nullptr;

        auto alive = [&](uint32_t id)
                         __attribute__((always_inline)) -> bool { return id < N && !graph_->isTombstone(id); };
        auto score1_1b = [&](uint32_t id) __attribute__((always_inline)) -> float {
            float est = 0.f, lb = 0.f;
            rabitq::score1x_inline_1b(rec1_base + static_cast<size_t>(id) * rb1, tls.qp1, c_err, est, lb);
            return est;
        };
        auto scoreN_1b = [&](const uint32_t* ids, int cnt, float* dists) {
            int i = 0;
            for (; i + 4 <= cnt; i += 4) {
                float lb4[4];
                rabitq::score4x_inline_1b(
                    rec1_base + static_cast<size_t>(ids[i]) * rb1, rec1_base + static_cast<size_t>(ids[i + 1]) * rb1,
                    rec1_base + static_cast<size_t>(ids[i + 2]) * rb1,
                    rec1_base + static_cast<size_t>(ids[i + 3]) * rb1, tls.qp1, c_err, dists + i, lb4);
            }
            for (; i < cnt; ++i) dists[i] = score1_1b(ids[i]);
        };
        auto pf_1b = [&](uint32_t id) __attribute__((always_inline)) {
            if (id < N) __builtin_prefetch(rec1_base + static_cast<size_t>(id) * rb1, 0, 1);
        };

        bool seeded = false;
        if (params.hnsw_seed && !hnsw_upper_.empty() && !is_inner_product_) {
            const auto r = hnsw_upper_.descendBatch(score1_1b, scoreN_1b, pf_1b, alive);
            ctx.stats.hnsw_seed_evals = r.evals;
            if (r.id != HnswUpper::kNone && alive(r.id)) {
                vis_mark(r.id);
                float est = r.dist, lb = r.dist;
                if (is_ex4b) {
                    rabitq::score1x_ex4b(rec4_base + static_cast<size_t>(r.id) * rb4, tls.qp4, c_err, est, lb);
                } else {
                    rabitq::score1x_inline_1b(rec1_base + static_cast<size_t>(r.id) * rb1, tls.qp1, c_err, est, lb);
                }
                tls.pool.insert(r.id, est, lb);
                seeded = true;
            }
        }
        if (!seeded) {
            auto seed_node = [&](uint32_t id) {
                if (!alive(id) || vis_mark(id)) return;
                float est = 0.f, lb = 0.f;
                if (is_ex4b) {
                    rabitq::score1x_ex4b(rec4_base + static_cast<size_t>(id) * rb4, tls.qp4, c_err, est, lb);
                } else {
                    rabitq::score1x_inline_1b(rec1_base + static_cast<size_t>(id) * rb1, tls.qp1, c_err, est, lb);
                }
                tls.pool.insert(id, est, lb);
            };
            for (uint32_t ep : entry_points_) seed_node(ep);
            if (tls.pool.size_ == 0) {
                for (uint32_t i = 0; i < N; ++i) {
                    if (alive(i)) {
                        seed_node(i);
                        break;
                    }
                }
            }
        }

        const bool has_term_eps = (params.term_eps > 0.0f);
        const float term_coeff = 1.0f + params.term_eps;
        const int k_mp = (ef >= 64 && !use_coloc) ? 4 : ((ef >= 32) ? 3 : 1);
        constexpr int kTodoCap = 256;
        uint64_t visits = 0;
        uint32_t x_mp[4];
        uint32_t todo_ids[kTodoCap];
        const uint8_t* todo_recs[kTodoCap];
        uint32_t ex_surv[kTodoCap];

        while (tls.pool.has_next()) {
            int n_mp = 0;
            bool stop = false;
            while (n_mp < k_mp && tls.pool.has_next()) {
                if (has_term_eps && tls.pool.size_ >= k) {
                    if (pool_eps_stop(tls.pool.next_dist(), term_coeff, tls.pool.d_k(k), is_inner_product_)) {
                        stop = true;
                        break;
                    }
                }
                if (params.max_visits > 0 && visits >= static_cast<uint64_t>(params.max_visits)) {
                    stop = true;
                    break;
                }
                x_mp[n_mp++] = tls.pool.pop();
                ++visits;
            }
            if (n_mp == 0) break;

            int nt = 0;
            for (int mp = 0; mp < n_mp && nt < kTodoCap; ++mp) {
                const uint32_t x = x_mp[mp];
                const auto nbrs = graph_->getNeighbors(x);
                const uint32_t* nb_p = nbrs.data;
                const size_t nb_n = nbrs.size();
                if (mp + 1 < n_mp) {
                    const auto pf_nb = graph_->getNeighbors(x_mp[mp + 1]);
                    if (pf_nb.data && pf_nb.size() > 0) __builtin_prefetch(pf_nb.data, 0, 1);
                }
                if (use_ht && !ctx.vis_ht.can_fit(nb_n + (has_dyn ? 32u : 0u))) [[unlikely]] {
                    ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                    use_ht = false;
                }
                if (use_coloc) {
                    const uint8_t* x_coloc = coloc_base + static_cast<size_t>(graph_->edgeOffset(x)) * rb1;
                    if (use_ht) {
                        const bool ht_epoch = ctx.vis_ht.epoch_mode_;
                        for (size_t i = 0; i < nb_n && nt < kTodoCap; ++i) {
                            const uint32_t u = nb_p[i];
                            if (ht_epoch ? ctx.vis_ht.check_and_mark_epoch(u) : ctx.vis_ht.check_and_mark_large(u))
                                continue;
                            todo_ids[nt] = u;
                            todo_recs[nt] = x_coloc + i * rb1;
                            ++nt;
                        }
                    } else {
                        uint64_t* __restrict__ vis_p = ctx.vis.data();
                        for (size_t i = 0; i < nb_n && nt < kTodoCap; ++i) {
                            const uint32_t u = nb_p[i];
                            const uint64_t m = 1ULL << (u & 63u);
                            const size_t w = static_cast<size_t>(u) >> 6;
                            if (vis_p[w] & m) continue;
                            vis_p[w] |= m;
                            ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
                            todo_ids[nt] = u;
                            todo_recs[nt] = x_coloc + i * rb1;
                            ++nt;
                        }
                    }
                } else {
                    auto collect_view = [&](const uint32_t* p, size_t n) __attribute__((always_inline)) {
                        if (use_ht) {
                            const bool ht_epoch = ctx.vis_ht.epoch_mode_;
                            for (size_t i = 0; i < n && nt < kTodoCap; ++i) {
                                const uint32_t u = p[i];
                                if (has_dyn) {
                                    if (u >= N || graph_->isTombstone(u)) continue;
                                }
                                if (ht_epoch ? ctx.vis_ht.check_and_mark_epoch(u) : ctx.vis_ht.check_and_mark_large(u))
                                    continue;
                                const uint8_t* rp = rec1_base + static_cast<size_t>(u) * rb1;
                                __builtin_prefetch(rp, 0, 1);
                                if (rb1 > 64) __builtin_prefetch(rp + 64, 0, 1);
                                todo_ids[nt] = u;
                                todo_recs[nt] = rp;
                                ++nt;
                            }
                        } else {
                            uint64_t* __restrict__ vis_p = ctx.vis.data();
                            for (size_t i = 0; i < n && nt < kTodoCap; ++i) {
                                const uint32_t u = p[i];
                                if (has_dyn) {
                                    if (u >= N || graph_->isTombstone(u)) continue;
                                }
                                const uint64_t m = 1ULL << (u & 63u);
                                const size_t w = static_cast<size_t>(u) >> 6;
                                if (vis_p[w] & m) continue;
                                vis_p[w] |= m;
                                ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
                                const uint8_t* rp = rec1_base + static_cast<size_t>(u) * rb1;
                                __builtin_prefetch(rp, 0, 1);
                                if (rb1 > 64) __builtin_prefetch(rp + 64, 0, 1);
                                todo_ids[nt] = u;
                                todo_recs[nt] = rp;
                                ++nt;
                            }
                        }
                    };
                    collect_view(nb_p, nb_n);
                    if (has_dyn && nt < kTodoCap && graph_->hasAnyOverflow()) {
                        const auto ov = graph_->getOverflow(x);
                        if (use_ht && !ctx.vis_ht.can_fit(ov.size())) [[unlikely]] {
                            ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                            use_ht = false;
                        }
                        collect_view(ov.data, ov.size());
                    }
                }
            }

            if (nt > 0) {
                int ns = 0;
                const float worst = tls.pool.worst_dist();
                int i = 0;
                for (; i + 4 <= nt; i += 4) {
                    if (i + 7 < nt) {
                        for (int pf = 4; pf < 8; ++pf) {
                            __builtin_prefetch(todo_recs[i + pf], 0, 1);
                            if (rb1 > 64) __builtin_prefetch(todo_recs[i + pf] + 64, 0, 1);
                        }
                    }
                    float est4[4], lb4[4];
                    rabitq::score4x_inline_1b(todo_recs[i], todo_recs[i + 1], todo_recs[i + 2], todo_recs[i + 3],
                                              tls.qp1, c_err, est4, lb4);
                    if (!is_ex4b) {
                        for (int b = 0; b < 4; ++b) {
                            tls.pool.insert(todo_ids[i + b], est4[b], lb4[b]);
                        }
                    } else {
                        for (int b = 0; b < 4; ++b) {
                            if (lb4[b] <= worst) {
                                const uint32_t sid = todo_ids[i + b];
                                ex_surv[ns++] = sid;
                                __builtin_prefetch(rec4_base + static_cast<size_t>(sid) * rb4, 0, 1);
                            }
                        }
                    }
                }
                for (; i < nt; ++i) {
                    float est = 0.f, lb = 0.f;
                    rabitq::score1x_inline_1b(todo_recs[i], tls.qp1, c_err, est, lb);
                    if (!is_ex4b) {
                        tls.pool.insert(todo_ids[i], est, lb);
                    } else if (lb <= worst) {
                        const uint32_t sid = todo_ids[i];
                        ex_surv[ns++] = sid;
                        __builtin_prefetch(rec4_base + static_cast<size_t>(sid) * rb4, 0, 1);
                    }
                }
                if (is_ex4b && ns > 0) {
                    for (int s = 0; s < ns; ++s) {
                        if (s + 4 < ns) {
                            __builtin_prefetch(rec4_base + static_cast<size_t>(ex_surv[s + 4]) * rb4, 0, 1);
                        }
                        float e4 = 0.f, l4 = 0.f;
                        rabitq::score1x_ex4b(rec4_base + static_cast<size_t>(ex_surv[s]) * rb4, tls.qp4, c_err, e4, l4);
                        tls.pool.insert(ex_surv[s], e4, l4);
                    }
                }
            }
            if (stop) break;
        }

        ctx.stats.visits = visits;
        ctx.stats.pool = static_cast<uint64_t>(tls.pool.size_);

        auto& exact = ctx.final_results;
        exact.clear();
        if (skip_rerank) {
            const int got = std::min(k, tls.pool.size_);
            exact.reserve(static_cast<size_t>(got));
            for (int r = 0; r < got; ++r) {
                const uint32_t rid = RbqPool::rawid(tls.pool.ids_[r]);
                exact.push_back(SearchResult{rid, tls.pool.dists_[r], tls.pool.dists_[r]});
            }
            const size_t ext_n = id_to_external_.size();
            for (auto& r : exact) {
                if (!is_inner_product_) r.distance = std::sqrt(std::max(0.0f, r.distance));
                if (r.id < ext_n) r.id = id_to_external_[r.id];
            }
            if (flat_ids || flat_dists) {
                write_flat_topk(exact, k, flat_ids, flat_dists);
            }
            return;
        }
        const int n_rr = std::min(rerank_n, tls.pool.size_);
        const int Draw_rr = (is_angular_ || is_inner_product_) ? trim_trailing_zeros_dim(tls.q_work.data(), D) : D;
        const size_t rr_bytes = static_cast<size_t>(Draw_rr) * 2u;
        const bool can_raw_fp16 = !raw_flat_.empty() && (!has_dyn || !graph_->hasTombstones());
        if (can_raw_fp16 && p3_state_->error_bound_pruning && !is_inner_product_) {
            const uint16_t* __restrict__ rf = raw_flat_.data();
            const size_t stride = static_cast<size_t>(D);
            auto pf_rr = [&](uint32_t id) __attribute__((always_inline)) {
                const uint8_t* p = reinterpret_cast<const uint8_t*>(rf + static_cast<size_t>(id) * stride);
                const int ncl = std::min(8, static_cast<int>((((uintptr_t)p & 63) + rr_bytes + 63) / 64));
                for (int cl = 0; cl < ncl; ++cl) af_pf_l1(p + 64 * cl);
            };
            auto max_cmp = [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance; };
            exact.reserve(static_cast<size_t>(k));
            const int n_init = std::min(k, n_rr);
            int i = 0;
            for (; i + 4 <= n_init; i += 4) {
                const uint32_t i0 = RbqPool::rawid(tls.pool.ids_[i]);
                const uint32_t i1 = RbqPool::rawid(tls.pool.ids_[i + 1]);
                const uint32_t i2 = RbqPool::rawid(tls.pool.ids_[i + 2]);
                const uint32_t i3 = RbqPool::rawid(tls.pool.ids_[i + 3]);
                float out4[4];
                eval_fp16_metric_4x(tls.q_work.data(), rf + static_cast<size_t>(i0) * stride,
                                    rf + static_cast<size_t>(i1) * stride, rf + static_cast<size_t>(i2) * stride,
                                    rf + static_cast<size_t>(i3) * stride, Draw_rr, is_angular_, false, out4);
                for (int b = 0; b < 4; ++b) {
                    const uint32_t rid = RbqPool::rawid(tls.pool.ids_[i + b]);
                    exact.push_back(SearchResult{rid, out4[b], tls.pool.dists_[i + b]});
                }
            }
            for (; i < n_init; ++i) {
                const uint32_t rid = RbqPool::rawid(tls.pool.ids_[i]);
                const float ed = eval_fp16_metric(tls.q_work.data(), rf + static_cast<size_t>(rid) * stride, Draw_rr,
                                                  is_angular_, false);
                exact.push_back(SearchResult{rid, ed, tls.pool.dists_[i]});
            }
            std::make_heap(exact.begin(), exact.end(), max_cmp);
            float kth_exact =
                (static_cast<int>(exact.size()) == k) ? exact.front().distance : std::numeric_limits<float>::max();

            uint32_t surv_id[4];
            float surv_est[4];
            int ns = 0;
            auto flush_surv = [&]() __attribute__((always_inline)) {
                if (ns == 0) return;
                if (ns == 4) {
                    float out4[4];
                    eval_fp16_metric_4x(
                        tls.q_work.data(), rf + static_cast<size_t>(surv_id[0]) * stride,
                        rf + static_cast<size_t>(surv_id[1]) * stride, rf + static_cast<size_t>(surv_id[2]) * stride,
                        rf + static_cast<size_t>(surv_id[3]) * stride, Draw_rr, is_angular_, false, out4);
                    for (int b = 0; b < 4; ++b) {
                        if (out4[b] < kth_exact) {
                            std::pop_heap(exact.begin(), exact.end(), max_cmp);
                            exact.back() = SearchResult{surv_id[b], out4[b], surv_est[b]};
                            std::push_heap(exact.begin(), exact.end(), max_cmp);
                            kth_exact = exact.front().distance;
                        }
                    }
                } else {
                    for (int b = 0; b < ns; ++b) {
                        const float ed =
                            eval_fp16_metric(tls.q_work.data(), rf + static_cast<size_t>(surv_id[b]) * stride, Draw_rr,
                                             is_angular_, false);
                        if (ed < kth_exact) {
                            std::pop_heap(exact.begin(), exact.end(), max_cmp);
                            exact.back() = SearchResult{surv_id[b], ed, surv_est[b]};
                            std::push_heap(exact.begin(), exact.end(), max_cmp);
                            kth_exact = exact.front().distance;
                        }
                    }
                }
                ns = 0;
            };

            for (int r = n_init; r < n_rr; ++r) {
                if (tls.pool.lbs_[r] > kth_exact) continue;
                const uint32_t rid = RbqPool::rawid(tls.pool.ids_[r]);
                pf_rr(rid);
                surv_id[ns] = rid;
                surv_est[ns] = tls.pool.dists_[r];
                ++ns;
                if (ns == 4) flush_surv();
            }
            flush_surv();
            std::sort(exact.begin(), exact.end(), max_cmp);
        } else if (!raw_flat_.empty()) {
            if (is_ex4b && n_rr <= 1024) {
                uint32_t ids_buf[1024];
                for (int r = 0; r < n_rr; ++r) ids_buf[r] = RbqPool::rawid(tls.pool.ids_[r]);
                DirectCand cands[1024];
                const size_t scored_n =
                    rerankDirectPoolFp16(ids_buf, static_cast<size_t>(n_rr), tls.q_work.data(), D, Draw_rr, cands, k);
                const size_t got = std::min<size_t>(static_cast<size_t>(k), scored_n);
                std::partial_sort(cands, cands + got, cands + scored_n,
                                  [](const DirectCand& a, const DirectCand& b) { return a.dist < b.dist; });
                exact.reserve(got);
                for (size_t r = 0; r < got; ++r) {
                    exact.push_back(SearchResult{cands[r].id, cands[r].dist, 0.0f});
                }
            } else {
                const uint16_t* __restrict__ rf = raw_flat_.data();
                const size_t stride = static_cast<size_t>(D);
                auto pf_rr = [&](uint32_t id) __attribute__((always_inline)) {
                    const uint8_t* p = reinterpret_cast<const uint8_t*>(rf + static_cast<size_t>(id) * stride);
                    const int ncl = std::min(8, static_cast<int>((((uintptr_t)p & 63) + rr_bytes + 63) / 64));
                    for (int cl = 0; cl < ncl; ++cl) af_pf_l1(p + 64 * cl);
                };
                const size_t init_pf = std::min<size_t>(static_cast<size_t>(n_rr), 12);
                for (size_t p = 0; p < init_pf; ++p) pf_rr(RbqPool::rawid(tls.pool.ids_[p]));

                exact.resize(static_cast<size_t>(n_rr));
                int i = 0;
                for (; i + 8 <= n_rr; i += 8) {
                    for (int p = i + 12; p < i + 20 && p < n_rr; ++p) pf_rr(RbqPool::rawid(tls.pool.ids_[p]));
                    float out8[8];
                    eval_fp16_metric_8x(tls.q_work.data(),
                                        rf + static_cast<size_t>(RbqPool::rawid(tls.pool.ids_[i])) * stride,
                                        rf + static_cast<size_t>(RbqPool::rawid(tls.pool.ids_[i + 1])) * stride,
                                        rf + static_cast<size_t>(RbqPool::rawid(tls.pool.ids_[i + 2])) * stride,
                                        rf + static_cast<size_t>(RbqPool::rawid(tls.pool.ids_[i + 3])) * stride,
                                        rf + static_cast<size_t>(RbqPool::rawid(tls.pool.ids_[i + 4])) * stride,
                                        rf + static_cast<size_t>(RbqPool::rawid(tls.pool.ids_[i + 5])) * stride,
                                        rf + static_cast<size_t>(RbqPool::rawid(tls.pool.ids_[i + 6])) * stride,
                                        rf + static_cast<size_t>(RbqPool::rawid(tls.pool.ids_[i + 7])) * stride,
                                        Draw_rr, is_angular_, is_inner_product_, out8);
                    for (int b = 0; b < 8; ++b) {
                        const uint32_t rid = RbqPool::rawid(tls.pool.ids_[i + b]);
                        exact[static_cast<size_t>(i + b)] = SearchResult{rid, out8[b], tls.pool.dists_[i + b]};
                    }
                }
                for (; i + 4 <= n_rr; i += 4) {
                    float out4[4];
                    eval_fp16_metric_4x(tls.q_work.data(),
                                        rf + static_cast<size_t>(RbqPool::rawid(tls.pool.ids_[i])) * stride,
                                        rf + static_cast<size_t>(RbqPool::rawid(tls.pool.ids_[i + 1])) * stride,
                                        rf + static_cast<size_t>(RbqPool::rawid(tls.pool.ids_[i + 2])) * stride,
                                        rf + static_cast<size_t>(RbqPool::rawid(tls.pool.ids_[i + 3])) * stride,
                                        Draw_rr, is_angular_, is_inner_product_, out4);
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t rid = RbqPool::rawid(tls.pool.ids_[i + b]);
                        exact[static_cast<size_t>(i + b)] = SearchResult{rid, out4[b], tls.pool.dists_[i + b]};
                    }
                }
                for (; i < n_rr; ++i) {
                    const uint32_t rid = RbqPool::rawid(tls.pool.ids_[i]);
                    const float ed = eval_fp16_metric(tls.q_work.data(), rf + static_cast<size_t>(rid) * stride,
                                                      Draw_rr, is_angular_, is_inner_product_);
                    exact[static_cast<size_t>(i)] = SearchResult{rid, ed, tls.pool.dists_[i]};
                }
                const int got = std::min(k, static_cast<int>(exact.size()));
                std::partial_sort(exact.begin(), exact.begin() + got, exact.end(),
                                  [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance; });
                exact.resize(static_cast<size_t>(got));
            }
        } else {
            exact.reserve(static_cast<size_t>(n_rr));
            for (int i = 0; i < n_rr; ++i) {
                const uint32_t rid = RbqPool::rawid(tls.pool.ids_[i]);
                float ed = evalExactStoreDist(tls.q_work.data(), rid);
                if (ed == std::numeric_limits<float>::max()) ed = tls.pool.dists_[i];
                exact.push_back(SearchResult{rid, ed, tls.pool.dists_[i]});
            }
            const int got = std::min(k, static_cast<int>(exact.size()));
            std::partial_sort(exact.begin(), exact.begin() + got, exact.end(),
                              [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance; });
            exact.resize(static_cast<size_t>(got));
        }

        const size_t ext_n = id_to_external_.size();
        for (auto& r : exact) {
            if (!is_inner_product_) r.distance = std::sqrt(std::max(0.0f, r.distance));
            if (r.id < ext_n) r.id = id_to_external_[r.id];
        }
        if (flat_ids || flat_dists) {
            write_flat_topk(exact, k, flat_ids, flat_dists);
        }
        return;
    }

    // Legacy 2-bit QuantizerRing + SymphonyQG dynamic path (with InnerProduct pruning bug fixed).
    const auto& s0 = ring.slots[0];
    const int d_pad = s0.d_pad;
    if (d_pad <= 0 || s0.codes.empty()) {
        std::vector<float> qv(query, query + qdim);
        SearchParameters fallback = params;
        fallback.beam_mode = BeamMode::Auto;
        auto res = search(qv, fallback, ctx);
        write_flat_topk(res, k, flat_ids, flat_dists);
        return;
    }

    thread_local std::vector<float> q_work, q_rot;
    q_work.resize(static_cast<size_t>(d_pad));
    q_rot.resize(static_cast<size_t>(d_pad));
    normalize_and_pad_query(query, std::min(D, qdim), D, static_cast<size_t>(d_pad), is_angular_, q_work.data());
    if (srht_)
        srht_->apply(q_work.data(), q_rot.data());
    else
        std::copy(q_work.begin(), q_work.end(), q_rot.begin());

    thread_local rabitq::QueryPrep qp0, qp1;
    rabitq::prepare_query(q_rot.data(), ring.slots[0].centroid.data(), d_pad, s0.bits, qp0, use_sym);
    if (has_gen1) {
        rabitq::prepare_query(q_rot.data(), ring.slots[1].centroid.data(), d_pad, ring.slots[1].bits, qp1, false);
    }

    auto score_node = [&](uint32_t id, float& out_est, float& out_lb) __attribute__((always_inline)) {
        if (!has_gen1) {
            rabitq::dist_single(s0.codes.data() + static_cast<size_t>(id) * s0.code_bytes, s0.metas[id], qp0, out_est,
                                out_lb);
            return;
        }
        const uint32_t g = ring.activeGenForNode(id);
        const auto& st = ring.slots[g & 1u];
        const auto& qp = ((g & 1u) == 0) ? qp0 : qp1;
        rabitq::dist_single(st.codes.data() + static_cast<size_t>(id) * st.code_bytes, st.metas[id], qp, out_est,
                            out_lb);
    };

    const int ef = std::max(k, params.ef > 0 ? params.ef : k * 2);
    const bool skip_rerank = (params.rerank_n < 0);
    const int rerank_n =
        skip_rerank ? k : std::max(k, params.rerank_n > 0 ? params.rerank_n : k * std::max(1, params.rerank_factor));
    const int cap = std::max(ef, rerank_n);

    thread_local RbqTlsScratch tls;
    tls.pool.reset(ef, cap);

    const size_t vis_words = (N + 63u) >> 6;
    bool use_ht = (vis_words >= 512u && ef <= 256);
    const size_t ht_cap = (ef <= 64) ? 2048u : 4096u;
    if (use_ht) {
        ctx.vis_ht.reset(ht_cap, N);
    } else {
        clear_dirty_vis_bitset(vis_words, ctx.vis, ctx.vis_dirty);
    }
    auto vis_mark = [&](uint32_t id) __attribute__((always_inline)) -> bool {
        if (use_ht) {
            if (!ctx.vis_ht.can_fit(1)) [[unlikely]] {
                ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                use_ht = false;
                return mark_vis_dirty_rbq(id, ctx.vis, ctx.vis_dirty);
            }
            return ctx.vis_ht.check_and_mark(id);
        }
        return mark_vis_dirty_rbq(id, ctx.vis, ctx.vis_dirty);
    };

    auto seed = [&](uint32_t id) {
        if (id >= N || graph_->isTombstone(id) || vis_mark(id)) return;
        float est = 0.f, lb = 0.f;
        score_node(id, est, lb);
        tls.pool.insert(id, est, lb);
    };

    for (uint32_t ep : entry_points_) seed(ep);
    if (tls.pool.size_ == 0) {
        for (uint32_t i = 0; i < N; ++i) {
            if (!graph_->isTombstone(i)) {
                seed(i);
                break;
            }
        }
    }

    const bool has_term_eps = (params.term_eps > 0.0f);
    const float term_coeff = 1.0f + params.term_eps;
    const int k_mp = (ef >= 64 && !use_sym) ? 4 : ((ef >= 32) ? 3 : 1);
    const bool has_dyn = graph_->hasTombstones() || graph_->hasAnyOverflow();
    uint64_t visits = 0;
    uint32_t x_mp[4];
    constexpr int kTodoCap = 256;
    uint32_t todo[kTodoCap];

    while (tls.pool.has_next()) {
        int n_mp = 0;
        bool stop = false;
        while (n_mp < k_mp && tls.pool.has_next()) {
            if (has_term_eps && tls.pool.size_ >= k) {
                if (pool_eps_stop(tls.pool.next_dist(), term_coeff, tls.pool.d_k(k), is_inner_product_)) {
                    stop = true;
                    break;
                }
            }
            if (params.max_visits > 0 && visits >= static_cast<uint64_t>(params.max_visits)) {
                stop = true;
                break;
            }
            x_mp[n_mp++] = tls.pool.pop();
            ++visits;
        }
        if (n_mp == 0) break;

        if (use_sym && !graph_->hasAnyOverflow()) {
            const auto& arena = p3_state_->sym_arena;
            for (int mp = 0; mp < n_mp; ++mp) {
                const uint32_t x = x_mp[mp];
                if (mp + 1 < n_mp) {
                    const uint32_t nx = x_mp[mp + 1];
                    __builtin_prefetch(arena.blk_data.data() + static_cast<size_t>(nx) * arena.blk_bytes, 0, 1);
                    __builtin_prefetch(arena.nbr_ids.data() + static_cast<size_t>(nx) * 32, 0, 1);
                }
                alignas(64) float est32[32], lb32[32];
                arena.score32(x, qp0, est32, lb32);
                const uint32_t vm = arena.valid_mask[x];
                const uint32_t* nids = arena.nbr_ids.data() + static_cast<size_t>(x) * 32;
                if (use_ht && !ctx.vis_ht.can_fit(32u)) [[unlikely]] {
                    ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                    use_ht = false;
                }
                uint32_t mask = vm;
                const float worst = tls.pool.worst_dist();
                while (mask) {
                    const int s = std::countr_zero(mask);
                    mask &= mask - 1u;
                    const uint32_t u = nids[s];
                    if (u >= N || graph_->isTombstone(u)) continue;
                    const bool seen = use_ht ? (ctx.vis_ht.epoch_mode_ ? ctx.vis_ht.check_and_mark_epoch(u)
                                                                       : ctx.vis_ht.check_and_mark_large(u))
                                             : mark_vis_dirty_rbq(u, ctx.vis, ctx.vis_dirty);
                    if (seen) continue;
                    if (est32[s] < worst) tls.pool.insert(u, est32[s], lb32[s]);
                }
            }
        } else {
            int nt = 0;
            const uint8_t* base_c = s0.codes.data();
            const size_t cb = static_cast<size_t>(s0.code_bytes);
            const rabitq::QuantMeta* base_m = s0.metas.data();
            for (int mp = 0; mp < n_mp && nt < kTodoCap; ++mp) {
                const uint32_t x = x_mp[mp];
                if (mp + 1 < n_mp) {
                    const auto pf_nb = graph_->getNeighbors(x_mp[mp + 1]);
                    if (pf_nb.data && pf_nb.size() > 0) __builtin_prefetch(pf_nb.data, 0, 1);
                }
                auto collect = [&](const SoAGraph::NeighborView& view) {
                    if (use_ht && !ctx.vis_ht.can_fit(view.size())) [[unlikely]] {
                        ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                        use_ht = false;
                    }
                    for (uint32_t u : view) {
                        if (nt >= kTodoCap) break;
                        if (has_dyn && (u >= N || graph_->isTombstone(u))) continue;
                        const bool seen = use_ht ? (ctx.vis_ht.epoch_mode_ ? ctx.vis_ht.check_and_mark_epoch(u)
                                                                           : ctx.vis_ht.check_and_mark_large(u))
                                                 : mark_vis_dirty_rbq(u, ctx.vis, ctx.vis_dirty);
                        if (seen) continue;
                        todo[nt++] = u;
                        if (!has_gen1) {
                            __builtin_prefetch(base_c + static_cast<size_t>(u) * cb, 0, 1);
                            __builtin_prefetch(base_m + u, 0, 1);
                        }
                    }
                };
                collect(graph_->getNeighbors(x));
                if (has_dyn && nt < kTodoCap && graph_->hasAnyOverflow()) {
                    collect(graph_->getOverflow(x));
                }
            }
            if (!has_gen1) {
                for (int i = 0; i < nt; ++i) {
                    if (i + 4 < nt) {
                        const uint32_t pid = todo[i + 4];
                        __builtin_prefetch(base_c + static_cast<size_t>(pid) * cb, 0, 1);
                        __builtin_prefetch(base_m + pid, 0, 1);
                    }
                    float est = 0.f, lb = 0.f;
                    const uint32_t uid = todo[i];
                    rabitq::dist_single(base_c + static_cast<size_t>(uid) * cb, base_m[uid], qp0, est, lb);
                    tls.pool.insert(uid, est, lb);
                }
            } else {
                for (int i = 0; i < nt; ++i) {
                    float est = 0.f, lb = 0.f;
                    score_node(todo[i], est, lb);
                    tls.pool.insert(todo[i], est, lb);
                }
            }
        }
        if (stop) break;
    }

    ctx.stats.visits = visits;
    ctx.stats.pool = static_cast<uint64_t>(tls.pool.size_);

    auto& exact = ctx.final_results;
    exact.clear();
    if (skip_rerank) {
        const int got = std::min(k, tls.pool.size_);
        exact.reserve(static_cast<size_t>(got));
        for (int i = 0; i < got; ++i) {
            const uint32_t rid = RbqPool::rawid(tls.pool.ids_[i]);
            const uint32_t ext_id = (rid < id_to_external_.size()) ? id_to_external_[rid] : rid;
            const float d = is_inner_product_ ? tls.pool.dists_[i] : std::sqrt(std::max(0.0f, tls.pool.dists_[i]));
            exact.push_back(SearchResult{ext_id, d, tls.pool.dists_[i]});
        }
        if (flat_ids || flat_dists) {
            write_flat_topk(exact, k, flat_ids, flat_dists);
        }
        return;
    }

    const int n_rr = std::min(rerank_n, tls.pool.size_);
    const bool apply_ebp = p3_state_->error_bound_pruning && !is_inner_product_;
    exact.reserve(static_cast<size_t>(apply_ebp ? k : n_rr));
    auto exact_max_cmp = [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance; };
    float kth_exact = std::numeric_limits<float>::max();
    if (!apply_ebp && !raw_flat_.empty()) {
        const uint16_t* rf = raw_flat_.data();
        const size_t stride = static_cast<size_t>(D);
        int i = 0;
        for (; i + 8 <= n_rr; i += 8) {
            const uint16_t* ptrs[8];
            for (int b = 0; b < 8; ++b) {
                const uint32_t rid = RbqPool::rawid(tls.pool.ids_[i + b]);
                ptrs[b] = rf + static_cast<size_t>(rid) * stride;
                if (i + 8 + b < n_rr) {
                    const uint32_t pid = RbqPool::rawid(tls.pool.ids_[i + 8 + b]);
                    __builtin_prefetch(rf + static_cast<size_t>(pid) * stride, 0, 1);
                }
            }
            float out8[8];
            eval_fp16_metric_8x(q_work.data(), ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5], ptrs[6], ptrs[7],
                                D, is_angular_, is_inner_product_, out8);
            for (int b = 0; b < 8; ++b) {
                const uint32_t rid = RbqPool::rawid(tls.pool.ids_[i + b]);
                const uint32_t ext_id = (rid < id_to_external_.size()) ? id_to_external_[rid] : rid;
                exact.push_back(SearchResult{ext_id, out8[b], tls.pool.dists_[i + b]});
            }
        }
        for (; i < n_rr; ++i) {
            const uint32_t rid = RbqPool::rawid(tls.pool.ids_[i]);
            float ed = evalExactStoreDist(q_work.data(), rid);
            if (ed == std::numeric_limits<float>::max()) ed = tls.pool.dists_[i];
            const uint32_t ext_id = (rid < id_to_external_.size()) ? id_to_external_[rid] : rid;
            exact.push_back(SearchResult{ext_id, ed, tls.pool.dists_[i]});
        }
    } else {
        for (int i = 0; i < n_rr; ++i) {
            const uint32_t rid = RbqPool::rawid(tls.pool.ids_[i]);
            if (apply_ebp && static_cast<int>(exact.size()) >= k && tls.pool.lbs_[i] > kth_exact) {
                continue;
            }
            float ed = evalExactStoreDist(q_work.data(), rid);
            if (ed == std::numeric_limits<float>::max()) ed = tls.pool.dists_[i];
            const uint32_t ext_id = (rid < id_to_external_.size()) ? id_to_external_[rid] : rid;
            const SearchResult sr{ext_id, ed, tls.pool.dists_[i]};
            if (apply_ebp) {
                if (static_cast<int>(exact.size()) < k) {
                    exact.push_back(sr);
                    if (static_cast<int>(exact.size()) == k) {
                        std::make_heap(exact.begin(), exact.end(), exact_max_cmp);
                        kth_exact = exact.front().distance;
                    }
                } else if (ed < kth_exact) {
                    std::pop_heap(exact.begin(), exact.end(), exact_max_cmp);
                    exact.back() = sr;
                    std::push_heap(exact.begin(), exact.end(), exact_max_cmp);
                    kth_exact = exact.front().distance;
                }
            } else {
                exact.push_back(sr);
            }
        }
    }
    std::sort(exact.begin(), exact.end(), exact_max_cmp);
    if (static_cast<int>(exact.size()) > k) exact.resize(static_cast<size_t>(k));
    if (!is_inner_product_) {
        for (auto& r : exact) r.distance = std::sqrt(std::max(0.0f, r.distance));
    }
    if (flat_ids || flat_dists) {
        write_flat_topk(exact, k, flat_ids, flat_dists);
    }
}

std::vector<SearchResult> ArcFlareIndex::searchRaBitQ(const std::vector<float>& query, const SearchParameters& params,
                                                      SearchContext& ctx) const {
    searchRaBitQImpl(query.data(), static_cast<int>(query.size()), params, ctx, true, nullptr, nullptr);
    return std::vector<SearchResult>(ctx.final_results);
}

void ArcFlareIndex::searchBatchRaBitQ(const float* queries, int nq, int dim, const SearchParameters& params,
                                      int n_threads, uint32_t* out_ids, float* out_dists) const {
    if (nq <= 0 || params.k <= 0) return;
    if (!p3_state_ || !p3_state_->has_rabitq || !graph_) {
        searchBatchFlat(queries, nq, dim, params, n_threads, out_ids, out_dists);
        return;
    }
    if (dim < prop_.dimension) {
        throw std::invalid_argument("searchBatchRaBitQ: query dimension mismatch");
    }
    std::shared_lock<std::shared_mutex> batch_lock;
    graph_->yieldToWriters();
    batch_lock = std::shared_lock<std::shared_mutex>(graph_->mutex());

    const int k_out = params.k;
#ifdef _OPENMP
    const int nt = resolveSearchThreads(n_threads);
#pragma omp parallel num_threads(nt)
    {
        thread_local SearchContext ctx;
#pragma omp for schedule(dynamic, 16)
        for (int q = 0; q < nq; ++q) {
            searchRaBitQImpl(queries + static_cast<size_t>(q) * dim, dim, params, ctx, false,
                             out_ids ? (out_ids + static_cast<size_t>(q) * k_out) : nullptr,
                             out_dists ? (out_dists + static_cast<size_t>(q) * k_out) : nullptr);
        }
    }
#else
    thread_local SearchContext ctx;
    for (int q = 0; q < nq; ++q) {
        searchRaBitQImpl(queries + static_cast<size_t>(q) * dim, dim, params, ctx, false,
                         out_ids ? (out_ids + static_cast<size_t>(q) * k_out) : nullptr,
                         out_dists ? (out_dists + static_cast<size_t>(q) * k_out) : nullptr);
    }
#endif
}

void ArcFlareIndex::syncRaBitQAfterReorder() {
    if (!p3_state_ || !p3_state_->has_rabitq) return;
    const int bits = p3_state_->bits;
    p3_state_->has_rabitq = false;
    buildRaBitQ(bits);
}

} // namespace ArcFlare
