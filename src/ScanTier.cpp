// src/ScanTier.cpp — WS-A / A3: anisotropic-ready LUT16 partition-scan search mode.
//
// searchScanTier() is a two-stage, graph-free search:
//   1. centroid route  : nearest_n_fp16 selects the top-n_probe partitions
//   2. LUT16 scan       : gpq4 dist-mode batch scoring over each partition's packed
//                         blocks, gated by an evolving epsilon (the current top-N
//                         boundary distance). A block whose 16 estimates are all >= eps
//                         costs only two vcmpps + a movemask — no per-lane work.
//   3. dynamic-e top-N  : survivors are kept in a bounded max-heap of capacity
//                         scan_reorder; eps == the heap's current worst.
//   4. fp16 rerank      : the <=scan_reorder survivors are exactly re-scored against
//                         the fp16 raw store (SEED_PFAH-prefetched, 8x batched), then
//                         partial_sort'd to k.
//
// This TU also owns ensureClusterTables(): the one-time cluster_members_ /
// cluster_local_blocks_ build, extracted from search() so that either the beam path
// or scan_tier can trigger it via the shared once_flag. Keeping it here confines all
// A3 code to this file (search() only gains a 3-line dispatch).

#include "arcflare/Index.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/QueryNorm.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/KMeansCentering.hpp"
#include <bit>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>
#include <atomic>
#include <memory>
#ifdef _OPENMP
#  include <omp.h>
#endif
#if defined(__AVX512F__) || defined(__AVX2__)
#  include <immintrin.h>
#endif
#if defined(__linux__) && defined(__AVX2__) && defined(_OPENMP)
#  include <fstream>
#  include <pthread.h>
#  include <sched.h>
#endif

namespace ArcFlare {

namespace {
std::atomic<bool> g_scantier_reverse_probe_for_test{false};
} // namespace

void setScanTierReverseProbeForTest(bool enable) noexcept {
    g_scantier_reverse_probe_for_test.store(enable, std::memory_order_relaxed);
}

static bool getScanTierReverseProbeForTest() noexcept {
    return g_scantier_reverse_probe_for_test.load(std::memory_order_relaxed);
}

void ArcFlareIndex::ensureClusterNeighbors(uint32_t K, int Dim) const {
    // Store ALL pairwise centroid distances so any n_probe value works correctly.
    // With K=256, this uses 256*255*4 ≈ 262KB — trivially small.
    const int CLUSTER_NBRS = static_cast<int>(K) - 1;
    cluster_neighbors_.resize(K);
    if (K <= 4096) {
        std::vector<float> mat(static_cast<size_t>(K) * K, 0.0f);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 8) if (K >= 256)
#endif
        for (uint32_t c = 0; c < K; ++c) {
            const float* cc = kmeans_->centroid(c);
            for (uint32_t c2 = c + 1; c2 < K; ++c2) {
                const float d2 = KMeansCentering::l2sq(cc, kmeans_->centroid(c2), Dim);
                mat[static_cast<size_t>(c) * K + c2] = d2;
                mat[static_cast<size_t>(c2) * K + c] = d2;
            }
        }
#ifdef _OPENMP
        #pragma omp parallel if (K >= 256)
#endif
        {
            using CD = std::pair<float, uint32_t>;
            std::vector<CD> dists;
            dists.reserve(K);
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 16)
#endif
            for (uint32_t c = 0; c < K; ++c) {
                const float* row = mat.data() + static_cast<size_t>(c) * K;
                dists.clear();
                for (uint32_t c2 = 0; c2 < K; ++c2) {
                    if (c2 == c) continue;
                    dists.push_back({row[c2], c2});
                }
                int take = std::min((int)dists.size(), CLUSTER_NBRS);
                std::sort(dists.begin(), dists.end());
                cluster_neighbors_[c].resize(static_cast<size_t>(take));
                for (int i = 0; i < take; ++i)
                    cluster_neighbors_[c][i] = dists[i].second;
            }
        }
        return;
    }
#ifdef _OPENMP
    #pragma omp parallel if (K >= 256)
#endif
    {
        using CD = std::pair<float, uint32_t>;
        std::vector<CD> dists;
        dists.reserve(K);
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 16)
#endif
        for (uint32_t c = 0; c < K; ++c) {
            const float* cc = kmeans_->centroid(c);
            dists.clear();
            for (uint32_t c2 = 0; c2 < K; ++c2) {
                if (c2 == c) continue;
                const float* cc2 = kmeans_->centroid(c2);
                float d2 = KMeansCentering::l2sq(cc, cc2, Dim);
                dists.push_back({d2, c2});
            }
            int take = std::min((int)dists.size(), CLUSTER_NBRS);
            std::partial_sort(dists.begin(), dists.begin() + take, dists.end());
            cluster_neighbors_[c].resize(static_cast<size_t>(take));
            for (int i = 0; i < take; ++i)
                cluster_neighbors_[c][i] = dists[i].second;
        }
    }
}

namespace {

inline void packRpqBlockRows(const uint32_t* ids, int cnt, int M_rpq,
                             const std::vector<uint8_t>& rpq_codes,
                             uint8_t* tmp, uint8_t* dst, const char* ctx) {
    const size_t m_sz = static_cast<size_t>(M_rpq);
    for (int i = 0; i < cnt; ++i) {
        const size_t off = static_cast<size_t>(ids[i]) * m_sz;
        if (off + m_sz > rpq_codes.size()) {
            throw std::out_of_range(std::string(ctx) + ": node id out of bounds");
        }
        std::memcpy(tmp + static_cast<size_t>(i) * m_sz, rpq_codes.data() + off, m_sz);
    }
    gpq4_pack_block(tmp, M_rpq, cnt, dst);
}

}  // namespace

void ArcFlareIndex::ensureClusterLocalBlocks(uint32_t K) const {
    // Build cluster-local packed blocks for batch vpshufb seeding.
    // Packs routing_pq_codes_ into gpq4_pack_block layout per cluster so the
    // seeding loop can score 16 nodes per vpshufb pass instead of one at a time.
    if (!has_routing_pq_ || routing_pq_codes_.empty()) return;
    const int M_rpq = routingPQM();
    const int blk_bytes = ((M_rpq + 1) / 2) * 16;
    cluster_local_blocks_.resize(K);
#ifdef _OPENMP
    #pragma omp parallel if (K >= 256)
#endif
    {
        uint8_t tmp_stack[16 * 128];
        std::vector<uint8_t> tmp_heap;
        uint8_t* tmp = tmp_stack;
        if (M_rpq > 128) {
            tmp_heap.resize(16u * static_cast<size_t>(M_rpq));
            tmp = tmp_heap.data();
        }
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 16)
#endif
        for (uint32_t c = 0; c < K; ++c) {
            const auto& mems = cluster_members_[c];
            const int n = static_cast<int>(mems.size());
            const int n_blocks = (n + 15) / 16;
            cluster_local_blocks_[c].assign(static_cast<size_t>(n_blocks) * blk_bytes, 0);
            uint8_t* dst = cluster_local_blocks_[c].data();
            for (int b = 0; b < n_blocks; ++b, dst += blk_bytes) {
                const int cnt = std::min(16, n - b * 16);
                packRpqBlockRows(mems.data() + static_cast<size_t>(b * 16), cnt, M_rpq,
                                 routing_pq_codes_, tmp, dst, "ensureClusterLocalBlocks");
            }
        }
    }
}

// Squared distance of an fp16 row to its cluster centroid: the sort key of cluster_members_.
static float clusterMemberDist(const uint16_t* h, const float* cc, size_t D) {
    return l2_sq_f32_fp16(cc, h, static_cast<int>(D));
}

void ArcFlareIndex::extendClusterTables(uint32_t new_id, uint32_t cid) {
    if (cluster_members_.empty()) return;   // never built (or no clusters): the lazy build will include the node
    if (cluster_tables_tomb_gen_ != graph_->tombstoneGen()) {
        // A removal since the build: a rebuild would drop the tombstoned members, so keep that behaviour.
        cluster_members_once_ = std::make_unique<std::once_flag>();
        cluster_members_.clear();
        cluster_neighbors_.clear();
        cluster_local_blocks_.clear();
        clearRpqRawCentroidCaches();
        return;
    }
    if (cid >= cluster_members_.size()) return;
    const size_t Dsz = static_cast<size_t>(prop_.dimension);
    auto& mbrs = cluster_members_[cid];
    // The build sorts a cluster (when it has >1 member) by (distance to centroid, id); new_id is larger than every member id, so the node
    // goes after all members at distance <= its own.
    size_t pos = mbrs.size();
    if (!raw_flat_.empty() && !mbrs.empty()) {
        const float* cc = kmeans_->centroid(cid);
        const float dn = clusterMemberDist(raw_flat_.data() + static_cast<size_t>(new_id) * Dsz, cc, Dsz);
        size_t lo = 0, hi = mbrs.size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (dn < clusterMemberDist(raw_flat_.data() + static_cast<size_t>(mbrs[mid]) * Dsz, cc, Dsz)) hi = mid;
            else lo = mid + 1;
        }
        pos = lo;
    }
    mbrs.insert(mbrs.begin() + static_cast<std::ptrdiff_t>(pos), new_id);

    if (cluster_local_blocks_.empty()) return;   // no RoutingPQ: ensureClusterLocalBlocks() builds nothing either
    const int M_rpq = routingPQM();
    const size_t blk_bytes = static_cast<size_t>(((M_rpq + 1) / 2) * 16);
    const size_t n = mbrs.size();
    const size_t n_blocks = (n + 15) / 16;
    auto& blocks = cluster_local_blocks_[cid];
    blocks.resize(n_blocks * blk_bytes, 0);
    const size_t b0 = pos / 16;   // members before `pos` keep their slots: only the blocks from b0 on change
    uint8_t tmp_stack[16 * 128];
    std::vector<uint8_t> tmp_heap;
    uint8_t* tmp = tmp_stack;
    if (M_rpq > 128) {
        tmp_heap.resize(16u * static_cast<size_t>(M_rpq));
        tmp = tmp_heap.data();
    }
    for (size_t b = b0; b < n_blocks; ++b) {
        const size_t cnt = std::min<size_t>(16, n - b * 16);
        packRpqBlockRows(mbrs.data() + b * 16, static_cast<int>(cnt), M_rpq,
                         routing_pq_codes_, tmp, blocks.data() + b * blk_bytes, "extendClusterTables");
    }
}

// One-time build of the inverted cluster tables. Identical semantics to the block that
// previously lived inline in search(); both entry points now call this so the tables
// are built exactly once regardless of which search mode runs first.
void ArcFlareIndex::ensureClusterTables() const {
    const size_t N = graph_->size();
    std::call_once(*cluster_members_once_, [this, N]() {
        if (!kmeans_) return;
        const uint32_t K = kmeans_->num_clusters();
        const int Dim    = prop_.dimension;

        cluster_tables_tomb_gen_ = graph_->tombstoneGen();
        cluster_members_.resize(K);
        for (size_t i = 0; i < N; ++i) {
            if (graph_->isTombstone(static_cast<uint32_t>(i))) continue;
            uint32_t cid = graph_->hasCids() ? graph_->centroidId(static_cast<uint32_t>(i)) : 0u;
            if (cid < K)
                cluster_members_[cid].push_back(static_cast<uint32_t>(i));
        }
        // Sort each cluster's member list by L2 distance to the cluster centroid
        // (nearest first) so that cap_cluster_members prefix sampling is high-quality.
        if (!raw_flat_.empty()) {
            const size_t Dsz = static_cast<size_t>(Dim);
#ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic, 16) if (K >= 256)
#endif
            for (uint32_t c = 0; c < K; ++c) {
                auto& mbrs = cluster_members_[c];
                if (mbrs.size() <= 1) continue;
                const float* cc = kmeans_->centroid(c);
                std::vector<std::pair<float, uint32_t>> dv;
                dv.reserve(mbrs.size());
                for (uint32_t id : mbrs) {
                    dv.push_back({clusterMemberDist(raw_flat_.data() + static_cast<size_t>(id) * Dsz, cc, Dsz), id});
                }
                std::sort(dv.begin(), dv.end());
                for (size_t j = 0; j < mbrs.size(); ++j)
                    mbrs[j] = dv[j].second;
            }
        }

        ensureClusterNeighbors(K, Dim);
        kmeans_->buildCoarseQuantizer();
        ensureClusterLocalBlocks(K);

        if (rpq_residual_ && !rpq_raw_centroids_.empty() &&
            rpq_raw_centroids_fp16_.size() != rpq_raw_centroids_.size()) {
            rpq_raw_centroids_fp16_.resize(rpq_raw_centroids_.size());
            convert_f32_to_fp16(rpq_raw_centroids_.data(), rpq_raw_centroids_fp16_.data(),
                                static_cast<int>(rpq_raw_centroids_.size()));
            if (K > 0 && (rpq_raw_centroids_.size() % K) == 0) {
                const size_t rdim = rpq_raw_centroids_.size() / K;
                const int dpad = (static_cast<int>(rdim) + 63) & ~63;
                rpq_raw_c_dpad_ = dpad;
                std::vector<float> tmp_isums, tmp_norms;
                KMeansCentering::quantize_sq8_rows(
                    rpq_raw_centroids_.data(), K, static_cast<int>(rdim), dpad,
                    rpq_raw_c_s8_, rpq_raw_c_scale_, tmp_isums, tmp_norms);
                rpq_raw_c_sum128_.resize(K);
                for (uint32_t c = 0; c < K; ++c) {
                    if (tmp_norms[c] <= 1e-24f) rpq_raw_c_scale_[c] = 0.f;
                    const int8_t* dst = rpq_raw_c_s8_.data() + static_cast<size_t>(c) * static_cast<size_t>(dpad);
                    int32_t sum = 0;
                    for (size_t d = 0; d < rdim; ++d) sum += static_cast<int32_t>(dst[d]);
                    rpq_raw_c_sum128_[c] = sum * 128;
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// scanTierPrepare (Step 1 refactor)
//
// Per-query setup: query normalize/pad/SRHT-rotate, centroid route (top-n_probe partitions,
// adaptive_probe_ratio trim, getScanTierReverseProbeForTest() debug hook), dist-mode LUT16 build,
// and ctx.scored (survivor heap) reset. Identical logic to what searchScanTier() used to do
// inline before this refactor -- see git history for the pre-Step-1 monolithic version.
// ---------------------------------------------------------------------------
void ArcFlareIndex::scanTierPrepareNormRot(const float* query, int qdim,
                                            SearchContext& ctx) const {
    const int D = dEff();
    const size_t pad_dim = std::max<size_t>(static_cast<size_t>(D),
                                            static_cast<size_t>(routingPQM()) * routingPQDSub());
    if (ctx.q_padded.size() != pad_dim) ctx.q_padded.resize(pad_dim);
    normalize_and_pad_query(query, qdim, D, pad_dim, is_angular_, ctx.q_padded.data());
    ctx.q_rot.resize(static_cast<size_t>(D));
    srht_->apply(ctx.q_padded.data(), ctx.q_rot.data());
}

void ArcFlareIndex::scanTierPreparePostRoute(const SearchParameters& params,
                                              SearchContext& ctx) const {
    const float* q_ptr = ctx.q_padded.data();
    auto& probe_clusters = ctx.probe_clusters;

    // Debug hook: reverse centroid probe order for order-independence testing.
    if (getScanTierReverseProbeForTest())
        std::reverse(probe_clusters.begin(), probe_clusters.end());

    // --- dist-mode LUT16 (or negated-IP LUT for Angular / MIPS) ----------------
    const int M_rpq_lut = routingPQM();
    const bool use_neg_ip_lut = is_angular_ || is_inner_product_;
    static const int scan_qbits_cfg = []() -> int {
        const char* s = getenv("AF_SCAN_QBITS");
        return s ? atoi(s) : -1;
    }();
#if defined(__AVX2__)
    const int effective_qbits = (scan_qbits_cfg >= 0) ? scan_qbits_cfg : (rpq_residual_ ? 5 : 6);
    int max_q = 63;
    if      (effective_qbits == 8 && M_rpq_lut <= 128)  max_q = 255;
    else if (effective_qbits == 7 && M_rpq_lut <= 258)  max_q = 127;
    else if (effective_qbits == 4 || M_rpq_lut > 1057)  max_q = 15;
    else if (effective_qbits == 5 || M_rpq_lut > 520)   max_q = 31;
    else                                                max_q = 63;
#else
    (void)scan_qbits_cfg;
    const int max_q = 255;
#endif
    (void)buildGlobalLUT16FromPrepared(
        q_ptr, ctx.q_rot.data(), ctx.batch_lut, ctx, nullptr,
        /*dist_lut=*/!use_neg_ip_lut, /*negate_ip=*/use_neg_ip_lut, max_q);

    // Non-negative cluster centroid bias in quantized LUT units when Residual-PQ is active.
    // Only populate entries for probed clusters; callers never query non-probed cids.
    if (rpq_residual_ && !rpq_raw_centroids_.empty() && use_neg_ip_lut &&
        ctx.batch_lut.scale > 0.f && !probe_clusters.empty()) {
        const int D_sub_res = routingPQDSub();
        const size_t rpq_dim = static_cast<size_t>(M_rpq_lut) * D_sub_res;
        const size_t K_res = (rpq_dim > 0) ? (rpq_raw_centroids_.size() / rpq_dim) : 0;
        if (K_res > 0) {
            static thread_local std::vector<float> tl_cip;
            const size_t np_c = probe_clusters.size();
            tl_cip.resize(np_c);
            float max_cip = -std::numeric_limits<float>::infinity();
#if defined(__AVX512BW__) || defined(__AVX2__)
            const bool use_bias_sq8 = rpq_raw_c_dpad_ > 0 &&
                                      static_cast<size_t>(rpq_raw_c_dpad_) >= rpq_dim &&
                                      rpq_raw_c_s8_.size() == K_res * static_cast<size_t>(rpq_raw_c_dpad_);
            if (use_bias_sq8) {
                const int dpad = rpq_raw_c_dpad_;
                const int rpq_d_int = static_cast<int>(rpq_dim);
                static thread_local std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> tl_qu8;
                if (static_cast<int>(tl_qu8.size()) < dpad) tl_qu8.resize(static_cast<size_t>(dpad), uint8_t(0));
                if (dpad > rpq_d_int)
                    std::memset(tl_qu8.data() + rpq_d_int, 0, static_cast<size_t>(dpad - rpq_d_int));
                float q_max_a = 0.f;
                int qd = 0;
#if defined(__AVX512F__)
                __m512 vmax5 = _mm512_setzero_ps();
                for (; qd + 16 <= rpq_d_int; qd += 16)
                    vmax5 = _mm512_max_ps(vmax5, _mm512_abs_ps(_mm512_loadu_ps(q_ptr + qd)));
                q_max_a = _mm512_reduce_max_ps(vmax5);
#elif defined(__AVX2__)
                __m256 vmax8 = _mm256_setzero_ps();
                const __m256 abs_mask8 = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
                for (; qd + 8 <= rpq_d_int; qd += 8)
                    vmax8 = _mm256_max_ps(vmax8, _mm256_and_ps(_mm256_loadu_ps(q_ptr + qd), abs_mask8));
                __m128 mx4 = _mm_max_ps(_mm256_castps256_ps128(vmax8), _mm256_extractf128_ps(vmax8, 1));
                mx4 = _mm_max_ps(mx4, _mm_movehl_ps(mx4, mx4));
                mx4 = _mm_max_ss(mx4, _mm_shuffle_ps(mx4, mx4, 1));
                q_max_a = _mm_cvtss_f32(mx4);
#endif
                for (; qd < rpq_d_int; ++qd) q_max_a = std::max(q_max_a, std::fabs(q_ptr[qd]));
                const float q_step = (q_max_a > 1e-20f) ? (q_max_a / 127.0f) : 0.f;
                const float inv_qs = (q_step > 0.f) ? (127.0f / q_max_a) : 0.f;
                int qq = 0;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
                const __m512 vinv_qs5 = _mm512_set1_ps(inv_qs);
                const __m512i v128_5  = _mm512_set1_epi32(128);
                const __m512i vlo_5   = _mm512_set1_epi32(1);
                const __m512i vhi_5   = _mm512_set1_epi32(255);
                for (; qq + 16 <= rpq_d_int; qq += 16) {
                    const __m512i qi = _mm512_add_epi32(v128_5, _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(q_ptr + qq), vinv_qs5)));
                    const __m512i qc = _mm512_min_epi32(vhi_5, _mm512_max_epi32(vlo_5, qi));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(tl_qu8.data() + qq), _mm512_cvtusepi32_epi8(qc));
                }
#elif defined(__AVX2__)
                const __m256 vinv_qs8 = _mm256_set1_ps(inv_qs);
                const __m256i v128_8  = _mm256_set1_epi32(128);
                const __m256i vlo_8   = _mm256_set1_epi32(1);
                const __m256i vhi_8   = _mm256_set1_epi32(255);
                for (; qq + 8 <= rpq_d_int; qq += 8) {
                    const __m256i qi = _mm256_add_epi32(v128_8, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(q_ptr + qq), vinv_qs8)));
                    const __m256i qc = _mm256_min_epi32(vhi_8, _mm256_max_epi32(vlo_8, qi));
                    const __m128i p16 = _mm_packus_epi32(_mm256_castsi256_si128(qc), _mm256_extracti128_si256(qc, 1));
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(tl_qu8.data() + qq), _mm_packus_epi16(p16, p16));
                }
#endif
                for (; qq < rpq_d_int; ++qq) {
                    const long qv = std::lround(static_cast<double>(q_ptr[qq]) * static_cast<double>(inv_qs));
                    tl_qu8[qq] = static_cast<uint8_t>(128L + std::clamp<long>(qv, -127L, 127L));
                }
                const uint8_t* qu8 = static_cast<const uint8_t*>(AF_ASSUME_ALIGNED(tl_qu8.data(), 64));
                const int8_t* cs8 = rpq_raw_c_s8_.data();
                const float* csc = rpq_raw_c_scale_.data();
                const int32_t* csum = rpq_raw_c_sum128_.data();
                AF_ASSUME(dpad > 0 && (dpad & 63) == 0);
                auto score_one_sq8 = [&](uint32_t cid) -> float {
                    const int8_t* p0 = cs8 + static_cast<size_t>(cid) * dpad;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    __m512i a0 = _mm512_setzero_si512();
                    for (int d = 0; d < dpad; d += 64)
                        a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(qu8 + d), _mm512_loadu_si512(p0 + d));
                    return static_cast<float>(_mm512_reduce_add_epi32(a0) - csum[cid]) * (q_step * csc[cid]);
#elif defined(__AVX512BW__)
                    const __m512i m7f = _mm512_set1_epi8(0x7F), m01 = _mm512_set1_epi8(0x01), ones = _mm512_set1_epi16(1);
                    __m512i lo0 = _mm512_setzero_si512(), hi0 = _mm512_setzero_si512();
                    for (int d = 0; d < dpad; d += 64) {
                        const __m512i vq = _mm512_load_si512(qu8 + d);
                        const __m512i vp = _mm512_loadu_si512(p0 + d);
                        lo0 = _mm512_add_epi32(lo0, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_and_si512(vq, m7f), vp), ones));
                        hi0 = _mm512_add_epi32(hi0, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_and_si512(_mm512_srli_epi16(vq, 7), m01), vp), ones));
                    }
                    const int32_t dot = _mm512_reduce_add_epi32(_mm512_add_epi32(lo0, _mm512_slli_epi32(hi0, 7)));
                    return static_cast<float>(dot - csum[cid]) * (q_step * csc[cid]);
#else
                    const __m256i m7f = _mm256_set1_epi8(0x7F), m01 = _mm256_set1_epi8(0x01), ones = _mm256_set1_epi16(1);
                    __m256i lo0 = _mm256_setzero_si256(), hi0 = _mm256_setzero_si256();
                    for (int d = 0; d < dpad; d += 32) {
                        const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qu8 + d));
                        const __m256i vp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + d));
                        lo0 = _mm256_add_epi32(lo0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(vq, m7f), vp), ones));
                        hi0 = _mm256_add_epi16(hi0, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(vq, 7), m01), vp));
                    }
                    const __m256i tot = _mm256_add_epi32(lo0, _mm256_slli_epi32(_mm256_madd_epi16(hi0, ones), 7));
                    return static_cast<float>(hsum_i32_avx2(tot) - csum[cid]) * (q_step * csc[cid]);
#endif
                };
                size_t pi = 0;
                for (; pi + 8 <= np_c; pi += 8) {
                    if (pi + 16 <= np_c) {
                        for (int k = 0; k < 8; ++k) {
                            const uint32_t pfc = probe_clusters[pi + 8 + k];
                            if (pfc < K_res)
                                __builtin_prefetch(cs8 + static_cast<size_t>(pfc) * dpad, 0, 1);
                        }
                    }
                    const uint32_t cids[8] = {
                        probe_clusters[pi],     probe_clusters[pi + 1], probe_clusters[pi + 2], probe_clusters[pi + 3],
                        probe_clusters[pi + 4], probe_clusters[pi + 5], probe_clusters[pi + 6], probe_clusters[pi + 7]
                    };
                    if (std::max({cids[0], cids[1], cids[2], cids[3], cids[4], cids[5], cids[6], cids[7]}) < K_res) {
                        const int8_t* p0 = cs8 + static_cast<size_t>(cids[0]) * dpad;
                        const int8_t* p1 = cs8 + static_cast<size_t>(cids[1]) * dpad;
                        const int8_t* p2 = cs8 + static_cast<size_t>(cids[2]) * dpad;
                        const int8_t* p3 = cs8 + static_cast<size_t>(cids[3]) * dpad;
                        const int8_t* p4 = cs8 + static_cast<size_t>(cids[4]) * dpad;
                        const int8_t* p5 = cs8 + static_cast<size_t>(cids[5]) * dpad;
                        const int8_t* p6 = cs8 + static_cast<size_t>(cids[6]) * dpad;
                        const int8_t* p7 = cs8 + static_cast<size_t>(cids[7]) * dpad;
                        alignas(16) int32_t dots[8];
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
                        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
                        __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
                        __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
                        for (int d = 0; d < dpad; d += 64) {
                            const __m512i vq = _mm512_loadu_si512(reinterpret_cast<const void*>(qu8 + d));
                            a0 = _mm512_dpbusd_epi32(a0, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(p0 + d)));
                            a1 = _mm512_dpbusd_epi32(a1, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(p1 + d)));
                            a2 = _mm512_dpbusd_epi32(a2, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(p2 + d)));
                            a3 = _mm512_dpbusd_epi32(a3, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(p3 + d)));
                            a4 = _mm512_dpbusd_epi32(a4, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(p4 + d)));
                            a5 = _mm512_dpbusd_epi32(a5, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(p5 + d)));
                            a6 = _mm512_dpbusd_epi32(a6, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(p6 + d)));
                            a7 = _mm512_dpbusd_epi32(a7, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(p7 + d)));
                        }
                        hsum4_i32_avx512(a0, a1, a2, a3, dots);
                        hsum4_i32_avx512(a4, a5, a6, a7, dots + 4);
#elif defined(__AVX512BW__)
                        const __m512i m7f = _mm512_set1_epi8(0x7F), m01 = _mm512_set1_epi8(0x01), ones = _mm512_set1_epi16(1);
                        __m512i l0 = _mm512_setzero_si512(), l1 = _mm512_setzero_si512();
                        __m512i l2 = _mm512_setzero_si512(), l3 = _mm512_setzero_si512();
                        __m512i l4 = _mm512_setzero_si512(), l5 = _mm512_setzero_si512();
                        __m512i l6 = _mm512_setzero_si512(), l7 = _mm512_setzero_si512();
                        __m512i h0 = _mm512_setzero_si512(), h1 = _mm512_setzero_si512();
                        __m512i h2 = _mm512_setzero_si512(), h3 = _mm512_setzero_si512();
                        __m512i h4 = _mm512_setzero_si512(), h5 = _mm512_setzero_si512();
                        __m512i h6 = _mm512_setzero_si512(), h7 = _mm512_setzero_si512();
                        for (int d = 0; d < dpad; d += 64) {
                            const __m512i vq = _mm512_loadu_si512(reinterpret_cast<const void*>(qu8 + d));
                            const __m512i ql = _mm512_and_si512(vq, m7f);
                            const __m512i qh = _mm512_and_si512(_mm512_srli_epi16(vq, 7), m01);
                            auto step = [&](const int8_t* ptr, __m512i& lo, __m512i& hi) __attribute__((always_inline)) {
                                const __m512i vp = _mm512_loadu_si512(reinterpret_cast<const void*>(ptr + d));
                                lo = _mm512_add_epi32(lo, _mm512_madd_epi16(_mm512_maddubs_epi16(ql, vp), ones));
                                hi = _mm512_add_epi32(hi, _mm512_madd_epi16(_mm512_maddubs_epi16(qh, vp), ones));
                            };
                            step(p0, l0, h0); step(p1, l1, h1); step(p2, l2, h2); step(p3, l3, h3);
                            step(p4, l4, h4); step(p5, l5, h5); step(p6, l6, h6); step(p7, l7, h7);
                        }
                        hsum4_i32_avx512(_mm512_add_epi32(l0, _mm512_slli_epi32(h0, 7)),
                                         _mm512_add_epi32(l1, _mm512_slli_epi32(h1, 7)),
                                         _mm512_add_epi32(l2, _mm512_slli_epi32(h2, 7)),
                                         _mm512_add_epi32(l3, _mm512_slli_epi32(h3, 7)), dots);
                        hsum4_i32_avx512(_mm512_add_epi32(l4, _mm512_slli_epi32(h4, 7)),
                                         _mm512_add_epi32(l5, _mm512_slli_epi32(h5, 7)),
                                         _mm512_add_epi32(l6, _mm512_slli_epi32(h6, 7)),
                                         _mm512_add_epi32(l7, _mm512_slli_epi32(h7, 7)), dots + 4);
#else
                        const __m256i m7f = _mm256_set1_epi8(0x7F), m01 = _mm256_set1_epi8(0x01), ones = _mm256_set1_epi16(1);
                        const int8_t* ptrs[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
                        for (int base = 0; base < 8; base += 4) {
                            __m256i l0 = _mm256_setzero_si256(), l1 = _mm256_setzero_si256();
                            __m256i l2 = _mm256_setzero_si256(), l3 = _mm256_setzero_si256();
                            __m256i h0 = _mm256_setzero_si256(), h1 = _mm256_setzero_si256();
                            __m256i h2 = _mm256_setzero_si256(), h3 = _mm256_setzero_si256();
                            const int8_t* q0 = ptrs[base + 0];
                            const int8_t* q1 = ptrs[base + 1];
                            const int8_t* q2 = ptrs[base + 2];
                            const int8_t* q3 = ptrs[base + 3];
                            for (int d = 0; d < dpad; d += 32) {
                                const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qu8 + d));
                                const __m256i ql = _mm256_and_si256(vq, m7f);
                                const __m256i qh = _mm256_and_si256(_mm256_srli_epi16(vq, 7), m01);
                                auto step = [&](const int8_t* ptr, __m256i& lo, __m256i& hi) __attribute__((always_inline)) {
                                    const __m256i vp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + d));
                                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_maddubs_epi16(ql, vp), ones));
                                    hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(qh, vp));
                                };
                                step(q0, l0, h0); step(q1, l1, h1); step(q2, l2, h2); step(q3, l3, h3);
                            }
                            hsum4_i32_avx2(_mm256_add_epi32(l0, _mm256_slli_epi32(_mm256_madd_epi16(h0, ones), 7)),
                                           _mm256_add_epi32(l1, _mm256_slli_epi32(_mm256_madd_epi16(h1, ones), 7)),
                                           _mm256_add_epi32(l2, _mm256_slli_epi32(_mm256_madd_epi16(h2, ones), 7)),
                                           _mm256_add_epi32(l3, _mm256_slli_epi32(_mm256_madd_epi16(h3, ones), 7)),
                                           dots + base);
                        }
#endif
                        for (int k = 0; k < 8; ++k) {
                            const uint32_t ck = cids[k];
                            const float cip = static_cast<float>(dots[k] - csum[ck]) * (q_step * csc[ck]);
                            tl_cip[pi + k] = cip;
                            if (cip > max_cip) max_cip = cip;
                        }
                    } else {
                        for (int k = 0; k < 8; ++k) {
                            const uint32_t cid = cids[k];
                            if (cid < K_res) {
                                const float cip = score_one_sq8(cid);
                                tl_cip[pi + k] = cip;
                                if (cip > max_cip) max_cip = cip;
                            }
                        }
                    }
                }
                for (; pi < np_c; ++pi) {
                    const uint32_t cid = probe_clusters[pi];
                    if (cid < K_res) {
                        const float cip = score_one_sq8(cid);
                        tl_cip[pi] = cip;
                        if (cip > max_cip) max_cip = cip;
                    }
                }
            } else
#endif
            if (rpq_raw_centroids_fp16_.size() == K_res * rpq_dim) {
                const uint16_t* cfp16 = rpq_raw_centroids_fp16_.data();
                const int rpq_d_int = static_cast<int>(rpq_dim);
                size_t pi = 0;
                for (; pi + 8 <= np_c; pi += 8) {
                    if (pi + 16 <= np_c) {
                        for (int k = 0; k < 8; ++k) {
                            const uint32_t pfc = probe_clusters[pi + 8 + k];
                            if (pfc < K_res)
                                __builtin_prefetch(cfp16 + static_cast<size_t>(pfc) * rpq_dim, 0, 1);
                        }
                    }
                    const uint32_t c0 = probe_clusters[pi],     c1 = probe_clusters[pi + 1];
                    const uint32_t c2 = probe_clusters[pi + 2], c3 = probe_clusters[pi + 3];
                    const uint32_t c4 = probe_clusters[pi + 4], c5 = probe_clusters[pi + 5];
                    const uint32_t c6 = probe_clusters[pi + 6], c7 = probe_clusters[pi + 7];
                    if (c0 < K_res && c1 < K_res && c2 < K_res && c3 < K_res &&
                        c4 < K_res && c5 < K_res && c6 < K_res && c7 < K_res) {
                        float ips[8];
                        ip_f32_fp16_8x(q_ptr,
                            cfp16 + static_cast<size_t>(c0) * rpq_dim,
                            cfp16 + static_cast<size_t>(c1) * rpq_dim,
                            cfp16 + static_cast<size_t>(c2) * rpq_dim,
                            cfp16 + static_cast<size_t>(c3) * rpq_dim,
                            cfp16 + static_cast<size_t>(c4) * rpq_dim,
                            cfp16 + static_cast<size_t>(c5) * rpq_dim,
                            cfp16 + static_cast<size_t>(c6) * rpq_dim,
                            cfp16 + static_cast<size_t>(c7) * rpq_dim,
                            rpq_d_int, ips);
                        for (int k = 0; k < 8; ++k) {
                            tl_cip[pi + k] = ips[k];
                            if (ips[k] > max_cip) max_cip = ips[k];
                        }
                    } else {
                        for (int k = 0; k < 8; ++k) {
                            const uint32_t cid = probe_clusters[pi + k];
                            if (cid < K_res) {
                                const float cip = ip_f32_fp16(q_ptr, cfp16 + static_cast<size_t>(cid) * rpq_dim, rpq_d_int);
                                tl_cip[pi + k] = cip;
                                if (cip > max_cip) max_cip = cip;
                            }
                        }
                    }
                }
                for (; pi < np_c; ++pi) {
                    const uint32_t cid = probe_clusters[pi];
                    if (cid < K_res) {
                        const float cip = ip_f32_fp16(q_ptr, cfp16 + static_cast<size_t>(cid) * rpq_dim, rpq_d_int);
                        tl_cip[pi] = cip;
                        if (cip > max_cip) max_cip = cip;
                    }
                }
            } else {
                for (size_t pi = 0; pi < np_c; ++pi) {
                    if (pi + 4 < np_c) {
                        const uint32_t pfc = probe_clusters[pi + 4];
                        if (pfc < K_res)
                            __builtin_prefetch(rpq_raw_centroids_.data() + static_cast<size_t>(pfc) * rpq_dim, 0, 1);
                    }
                    const uint32_t cid = probe_clusters[pi];
                    if (cid < K_res) {
                        const float cip = ip_f32(
                            q_ptr, rpq_raw_centroids_.data() + static_cast<size_t>(cid) * rpq_dim,
                            static_cast<int>(rpq_dim));
                        tl_cip[pi] = cip;
                        if (cip > max_cip) max_cip = cip;
                    }
                }
            }
            if (std::isfinite(max_cip)) {
                if (ctx.scan_cid_bias.size() < K_res) ctx.scan_cid_bias.assign(K_res, 0);
                const float inv_scale = 1.0f / ctx.batch_lut.scale;
                for (size_t pi = 0; pi < np_c; ++pi) {
                    const uint32_t cid = probe_clusters[pi];
                    if (cid < K_res) {
                        const float rb = (max_cip - tl_cip[pi]) * inv_scale;
                        ctx.scan_cid_bias[cid] = (rb <= 0.f) ? 0
                            : ((rb >= 1e9f) ? 1000000000 : static_cast<int32_t>(rb + 0.5f));
                    }
                }
            } else {
                ctx.scan_cid_bias.clear();
            }
        } else {
            ctx.scan_cid_bias.clear();
        }
    } else {
        ctx.scan_cid_bias.clear();
    }

    // --- Dynamic-ε top-N: lazy top-N over ctx.scan_acc (AVX2) / heap (scalar) ----
    const int cap = params.scan_reorder;
    ctx.scan_acc.clear();
    if (cap > 0 && ctx.scan_acc.capacity() < static_cast<size_t>(cap) * 4 + 64)
        ctx.scan_acc.reserve(static_cast<size_t>(cap) * 4 + 64);
    ctx.scan_eps_q32 = 0x7FFFFFFF;
    auto& heap = ctx.scored;                // reused SeedScore{score,id} buffer
    heap.clear();
    if (cap > 0 && heap.capacity() < static_cast<size_t>(cap) + 16)
        heap.reserve(static_cast<size_t>(cap) + 16);
}

void ArcFlareIndex::scanTierPrepare(const float* query, int qdim,
                                     const SearchParameters& params,
                                     SearchContext& ctx) const {
    scanTierPrepareNormRot(query, qdim, ctx);

    // --- Centroid route: top-n_probe partitions ----------------------------------
    const uint32_t K = kmeans_->num_clusters();
    auto& probe_clusters = ctx.probe_clusters;
    if (K == 0) { probe_clusters.clear(); ctx.probe_dists.clear(); ctx.scored.clear(); ctx.scan_acc.clear(); ctx.scan_eps_q32 = 0x7FFFFFFF; return; }
    int n_probe = (params.n_probe > 0) ? params.n_probe : 16;
    if (n_probe > static_cast<int>(K)) n_probe = static_cast<int>(K);
    probe_clusters.assign(static_cast<size_t>(n_probe), 0u);
    float* pd_out = nullptr;
    if (params.adaptive_probe_ratio > 0.0f) {
        ctx.probe_dists.resize(static_cast<size_t>(n_probe));
        pd_out = ctx.probe_dists.data();
    } else {
        ctx.probe_dists.clear();
    }
    if (K >= 256) {
        if (pd_out)
            kmeans_->nearest_n_sq8_rerank(ctx.q_rot.data(), n_probe, probe_clusters.data(),
                                          pd_out, is_inner_product_);
        else
            kmeans_->nearest_n_sq8(ctx.q_rot.data(), n_probe, probe_clusters.data(),
                                   is_inner_product_);
    } else {
        if (is_inner_product_)
            kmeans_->nearest_n_ip_fp16(ctx.q_rot.data(), n_probe, probe_clusters.data(), pd_out);
        else
            kmeans_->nearest_n_fp16(ctx.q_rot.data(), n_probe, probe_clusters.data(), pd_out);
    }

    if (params.adaptive_probe_ratio > 0.0f && !ctx.probe_dists.empty() &&
        probe_clusters.size() > 1 && !(is_inner_product_ && ctx.probe_dists[0] <= 0.f)) {
        const float* pd = ctx.probe_dists.data();
        const float threshold = pd[0] * (1.0f + params.adaptive_probe_ratio);
        size_t keep = 1;
        while (keep < probe_clusters.size() &&
               keep < ctx.probe_dists.size() &&
               pd[keep] <= threshold)
            ++keep;
        if (keep < probe_clusters.size())
            probe_clusters.resize(keep);
    }

    scanTierPreparePostRoute(params, ctx);
}

void ArcFlareIndex::scanTierPrepare(const std::vector<float>& query,
                                     const SearchParameters& params,
                                     SearchContext& ctx) const {
    scanTierPrepare(query.data(), static_cast<int>(query.size()), params, ctx);
}

// ---------------------------------------------------------------------------
// scanTierScanPartition (Step 1 refactor)
//
// Scans partition `cid`'s primary (cluster_local_blocks_[cid]), admitting survivors
// into ctx.scored. `eps`/`eps_q16` are recomputed at entry from ctx.scored's CURRENT state
// (heap.front().score once full, else +inf) rather than threaded through as persistent
// per-query state -- this is correct (not just convenient) because ctx.scored is always a
// valid heap under `cmp` between calls, so heap.front() IS the current worst survivor
// regardless of how many prior scanTierScanPartition() calls (for this query, in any order)
// contributed to it. This is what lets searchScanTierBatch() call this function once per
// (partition, probing-query) pair in partition-major order instead of the original
// query-major order, with no separate carried-eps state to keep in sync.
// ---------------------------------------------------------------------------
void ArcFlareIndex::ensureScanBlocks32() const {
    std::call_once(*scan_blocks32_once_, [this]() {
        if (!has_routing_pq_ || routing_pq_codes_.empty() || cluster_members_.empty()) return;
        const uint32_t K = static_cast<uint32_t>(cluster_members_.size());
        const int M_rpq = routingPQM();
        const int blk32_bytes = ((M_rpq + 1) / 2) * 32;
        auto pack_list = [&](const std::vector<std::vector<uint32_t>>& lists,
                             std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& out_buf,
                             std::vector<size_t>& out_off,
                             std::vector<int>& out_n) {
            out_off.resize(K);
            out_n.resize(K);
            size_t total_bytes = 0;
            for (uint32_t c = 0; c < K; ++c) {
                const int n = static_cast<int>(lists[c].size());
                out_n[c] = n;
                total_bytes = (total_bytes + 63) & ~size_t(63);
                out_off[c] = total_bytes;
                const int nb = (n + 31) / 32;
                total_bytes += static_cast<size_t>(nb) * blk32_bytes;
            }
            out_buf.assign(total_bytes, 0);
#ifdef _OPENMP
            #pragma omp parallel if (K >= 256)
#endif
            {
                std::vector<uint8_t> tmp(static_cast<size_t>(32) * M_rpq);
#ifdef _OPENMP
                #pragma omp for schedule(dynamic, 16)
#endif
                for (uint32_t c = 0; c < K; ++c) {
                    const auto& mems = lists[c];
                    const int n = out_n[c];
                    const int nb = (n + 31) / 32;
                    uint8_t* dst = out_buf.data() + out_off[c];
                    for (int b = 0; b < nb; ++b, dst += blk32_bytes) {
                        const int cnt = std::min(32, n - b * 32);
                        for (int i = 0; i < cnt; ++i) {
                            const uint32_t id = mems[static_cast<size_t>(b * 32 + i)];
                            std::memcpy(tmp.data() + static_cast<size_t>(i) * M_rpq,
                                        routing_pq_codes_.data() + static_cast<size_t>(id) * M_rpq,
                                        static_cast<size_t>(M_rpq));
                        }
                        gpq4_pack_block32(tmp.data(), M_rpq, cnt, dst);
                    }
                }
            }
        };
        pack_list(cluster_members_, scan_flat_blocks32_, scan_flat_off32_, scan_flat_n32_);
    });
}

#if defined(__AVX2__)
namespace {

inline int16_t scan_local_eps16(int32_t eps_q32, int32_t bias) {
    if (eps_q32 == 0x7FFFFFFF) return 32767;
    const int32_t d = eps_q32 - bias;
    return (d < 0) ? int16_t(-1) : static_cast<int16_t>(std::min<int32_t>(d, 32767));
}

__attribute__((always_inline)) inline int32_t scan_cluster_bias(const SearchContext& ctx, uint32_t cid) {
    return (cid < ctx.scan_cid_bias.size()) ? ctx.scan_cid_bias[cid] : 0;
}

__attribute__((always_inline)) inline uint32_t valid32_of(int cnt) {
    return (cnt >= 32) ? 0xFFFFFFFFu : ((1u << cnt) - 1u);
}

#if defined(__linux__) && defined(_OPENMP)
inline void collect_physical_cpus(std::vector<int>& out) {
    static std::once_flag topo_once;
    static int sib_table[1024];
    std::call_once(topo_once, []() {
        for (int c = 0; c < 1024; ++c) {
            sib_table[c] = c;
            char path[128];
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
            std::ifstream f(path);
            int first = -1;
            if (f && (f >> first) && first >= 0 && first < 1024)
                sib_table[c] = first;
        }
    });
    out.clear();
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) return;
    uint8_t seen[1024] = {};
    const int lim = std::min<int>(CPU_SETSIZE, 1024);
    for (int c = 0; c < lim; ++c) {
        if (!CPU_ISSET(c, &mask)) continue;
        const int core_id = sib_table[c];
        if (!seen[core_id]) {
            seen[core_id] = 1;
            out.push_back(c);
        }
    }
}
#endif

__attribute__((always_inline)) inline void prefetch_blk32(const uint8_t* pf, int blk32_bytes) {
    for (int po = 0; po < blk32_bytes; po += 64)
        __builtin_prefetch(pf + po, 0, 1);
}

__attribute__((always_inline)) inline void prefetch_4cl(const uint8_t* p) {
    __builtin_prefetch(p, 0, 1);
    __builtin_prefetch(p + 64, 0, 1);
    __builtin_prefetch(p + 128, 0, 1);
    __builtin_prefetch(p + 192, 0, 1);
}

template <class Fn>
inline __attribute__((always_inline)) void dispatch_qchunk(int q_max, Fn&& fn) {
    if      (q_max <= 15)  fn(std::integral_constant<int, 16>{});
    else if (q_max <= 31)  fn(std::integral_constant<int, 8>{});
    else if (q_max <= 63)  fn(std::integral_constant<int, 4>{});
    else if (q_max <= 127) fn(std::integral_constant<int, 2>{});
    else                   fn(std::integral_constant<int, 1>{});
}

inline __attribute__((always_inline)) void scan_emit_block_surv(std::vector<uint64_t>& acc_buf, int32_t& eps_q32, int32_t bias,
                                 int cap, uint32_t surv32, const __m256i alo, const __m256i ahi,
                                 const uint32_t* mp, uint16_t* accbuf32) {
    if (!surv32) return;
    _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf32),      alo);
    _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf32 + 16), ahi);
    const uint32_t ubias = static_cast<uint32_t>(bias);
    while (surv32) {
        const int n = std::countr_zero(static_cast<unsigned>(surv32));
        surv32 &= surv32 - 1;
        const uint32_t score = static_cast<uint32_t>(accbuf32[n]) + ubias;
        acc_buf.push_back((static_cast<uint64_t>(score) << 32) | static_cast<uint64_t>(mp[n]));
    }
    const size_t cap_sz = static_cast<size_t>(cap);
    if ((eps_q32 == 0x7FFFFFFF && acc_buf.size() >= cap_sz) ||
        acc_buf.size() >= cap_sz * 2) {
        std::nth_element(acc_buf.begin(), acc_buf.begin() + (cap - 1), acc_buf.end());
        acc_buf.resize(static_cast<size_t>(cap));
        eps_q32 = static_cast<int32_t>(acc_buf[static_cast<size_t>(cap - 1)] >> 32);
    }
}

} // namespace
#endif

void ArcFlareIndex::scanTierScanPartition(uint32_t cid, const SearchParameters& params,
                                           SearchContext& ctx) const {
    scanTierScanPartitionImpl<true>(cid, params, ctx);
}

template <bool Prefetch>
void ArcFlareIndex::scanTierScanPartitionImpl(uint32_t cid, const SearchParameters& params,
                                               SearchContext& ctx) const {
    if (cid >= cluster_local_blocks_.size()) return;
    const int cap = params.scan_reorder;
    if (cap <= 0) return;
    const RoutingPQLUT& lut = ctx.batch_lut;
    assert(lut.scale > 0.f);   // gpq4_build_lut guarantees scale = max(range/255, 1) > 0

    const int M_rpq = routingPQM();
    constexpr int PF_DIST = 12;

#if defined(__AVX2__)
    if (cid < scan_flat_n32_.size()) {
        const int32_t bias = scan_cluster_bias(ctx, cid);
        int32_t eps_q32 = ctx.scan_eps_q32;
        if (eps_q32 != 0x7FFFFFFF && eps_q32 < bias) return;

        const int blk32_bytes = ((M_rpq + 1) / 2) * 32;
        [[maybe_unused]] const int pf32_dist = std::max(2, PF_DIST / 3);
        alignas(32) uint16_t accbuf32[32];
        auto& acc_buf = ctx.scan_acc;
        auto scan_flat = [&](const uint8_t* base, int total, const std::vector<uint32_t>& members) {
            if (total <= 0) return;
            if (eps_q32 != 0x7FFFFFFF && eps_q32 < bias) return;
            const int n_blocks32  = (total + 31) / 32;
            const uint32_t* mbase = members.data();

            auto run_loop = [&](auto qtag) __attribute__((always_inline)) {
                constexpr int QC = decltype(qtag)::value;
                __m256i a0_lo, a0_hi, a1_lo, a1_hi;
                int b = 0;
#if defined(__AVX512BW__)
                __m256i a2_lo, a2_hi, a3_lo, a3_hi;
                for (; b + 3 < n_blocks32; b += 4) {
                    const int16_t eps16 = scan_local_eps16(eps_q32, bias);
                    if (eps16 < 0) break;
                    if constexpr (Prefetch) {
                        if (b + pf32_dist + 3 < n_blocks32) {
                            for (int j = 0; j < 4; ++j) {
                                prefetch_blk32(base + static_cast<size_t>(b + pf32_dist + j) * blk32_bytes,
                                               blk32_bytes);
                            }
                        }
                    }
                    const int c0 = std::min(32, total - b * 32);
                    const int c1 = std::min(32, total - (b + 1) * 32);
                    const int c2 = std::min(32, total - (b + 2) * 32);
                    const int c3 = std::min(32, total - (b + 3) * 32);
                    const uint8_t* blk0 = base + static_cast<size_t>(b)     * blk32_bytes;
                    const uint8_t* blk1 = base + static_cast<size_t>(b + 1) * blk32_bytes;
                    const uint8_t* blk2 = base + static_cast<size_t>(b + 2) * blk32_bytes;
                    const uint8_t* blk3 = base + static_cast<size_t>(b + 3) * blk32_bytes;
                    uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    gpq4_scan_4block32_q_avx512<QC>(
                        blk0, blk1, blk2, blk3, lut, eps16,
                        valid32_of(c0), valid32_of(c1), valid32_of(c2), valid32_of(c3),
                        s0, s1, s2, s3,
                        a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi);
                    if (s0) scan_emit_block_surv(acc_buf, eps_q32, bias, cap, s0, a0_lo, a0_hi,
                                                 mbase + static_cast<size_t>(b) * 32, accbuf32);
                    if (s1) scan_emit_block_surv(acc_buf, eps_q32, bias, cap, s1, a1_lo, a1_hi,
                                                 mbase + static_cast<size_t>(b + 1) * 32, accbuf32);
                    if (s2) scan_emit_block_surv(acc_buf, eps_q32, bias, cap, s2, a2_lo, a2_hi,
                                                 mbase + static_cast<size_t>(b + 2) * 32, accbuf32);
                    if (s3) scan_emit_block_surv(acc_buf, eps_q32, bias, cap, s3, a3_lo, a3_hi,
                                                 mbase + static_cast<size_t>(b + 3) * 32, accbuf32);
                }
#endif
                for (; b + 1 < n_blocks32; b += 2) {
                    const int16_t eps16 = scan_local_eps16(eps_q32, bias);
                    if (eps16 < 0) break;
                    if constexpr (Prefetch) {
                        if (b + pf32_dist + 1 < n_blocks32) {
                            const uint8_t* pf0 = base + static_cast<size_t>(b + pf32_dist)     * blk32_bytes;
                            const uint8_t* pf1 = base + static_cast<size_t>(b + pf32_dist + 1) * blk32_bytes;
                            prefetch_blk32(pf0, blk32_bytes);
                            prefetch_blk32(pf1, blk32_bytes);
                        }
                    }
                    const int c0 = std::min(32, total - b * 32);
                    const int c1 = std::min(32, total - (b + 1) * 32);
                    const uint8_t* blk0 = base + static_cast<size_t>(b)     * blk32_bytes;
                    const uint8_t* blk1 = base + static_cast<size_t>(b + 1) * blk32_bytes;
                    uint32_t s0 = 0, s1 = 0;
                    gpq4_scan_2block32_q<QC>(blk0, blk1, lut, eps16, valid32_of(c0), valid32_of(c1),
                                             s0, s1, a0_lo, a0_hi, a1_lo, a1_hi);
                    if (s0) scan_emit_block_surv(acc_buf, eps_q32, bias, cap, s0, a0_lo, a0_hi,
                                                 mbase + static_cast<size_t>(b) * 32, accbuf32);
                    if (s1) scan_emit_block_surv(acc_buf, eps_q32, bias, cap, s1, a1_lo, a1_hi,
                                                 mbase + static_cast<size_t>(b + 1) * 32, accbuf32);
                }
                if (b < n_blocks32) {
                    const int16_t eps16 = scan_local_eps16(eps_q32, bias);
                    if (eps16 >= 0) {
                        const int c0 = std::min(32, total - b * 32);
                        const uint8_t* blk0 = base + static_cast<size_t>(b) * blk32_bytes;
                        const __m256i veps = _mm256_set1_epi16(eps16);
                        uint32_t s0 = gpq4_scan_block32_q<QC>(blk0, lut, veps, valid32_of(c0), a0_lo, a0_hi);
                        if (s0) scan_emit_block_surv(acc_buf, eps_q32, bias, cap, s0, a0_lo, a0_hi,
                                                     mbase + static_cast<size_t>(b) * 32, accbuf32);
                    }
                }
            };

            dispatch_qchunk(lut.q_max, run_loop);
        };

        scan_flat(scan_flat_blocks32_.data() + scan_flat_off32_[cid],
                  scan_flat_n32_[cid], cluster_members_[cid]);
        ctx.scan_eps_q32 = eps_q32;
        return;
    }
#endif
    {
        auto& heap = ctx.scored;
        float eps = (static_cast<int>(heap.size()) >= cap)
                        ? heap.front().score : std::numeric_limits<float>::infinity();
        float f_bias = 0.f;
        if (rpq_residual_ && !rpq_raw_centroids_.empty() && (is_angular_ || is_inner_product_)) {
            const size_t rpq_dim = static_cast<size_t>(M_rpq) * routingPQDSub();
            const size_t K_res = (rpq_dim > 0) ? (rpq_raw_centroids_.size() / rpq_dim) : 0;
            if (cid < K_res) {
                f_bias = -ip_f32(ctx.q_padded.data(), rpq_raw_centroids_.data() + static_cast<size_t>(cid) * rpq_dim,
                                 static_cast<int>(rpq_dim));
            }
        }
        auto cmp = [](const SeedScore& a, const SeedScore& b) {
            return a.score < b.score || (a.score == b.score && a.id < b.id);
        };
        auto push_cand = [&](float d, uint32_t id) {
            if (static_cast<int>(heap.size()) < cap) {
                heap.push_back({d, id});
                std::push_heap(heap.begin(), heap.end(), cmp);
                if (static_cast<int>(heap.size()) == cap) eps = heap.front().score;
            } else {
                const SeedScore& w = heap.front();
                const bool better = (d < w.score) || (d == w.score && id < w.id);
                if (better) {
                    std::pop_heap(heap.begin(), heap.end(), cmp);
                    heap.back() = {d, id};
                    std::push_heap(heap.begin(), heap.end(), cmp);
                    eps = heap.front().score;
                }
            }
        };
        const int blk_bytes = ((M_rpq + 1) / 2) * 16;
        auto consume_block = [&](const float* bip, const uint32_t* mp, int cnt) {
            for (int i = 0; i < cnt; ++i) {
                const float d = bip[i] + f_bias;
                if (d <= eps) push_cand(d, mp[i]);
            }
        };
        auto scan_one = [&](const auto& blocks,
                            const std::vector<uint32_t>& members) {
            const int total = static_cast<int>(members.size());
            if (total == 0 || blocks.empty()) return;
            const int n_blocks   = (total + 15) / 16;
            const uint8_t* base  = blocks.data();
            const uint32_t* mbase = members.data();
            alignas(64) float bip0[16], bip1[16], bip2[16], bip3[16];
            int b = 0;
            for (; b + 3 < n_blocks; b += 4) {
                for (int kk = 0; kk < 4; ++kk)
                    if (b + PF_DIST + kk < n_blocks) {
                        const uint8_t* pf = base + static_cast<size_t>(b + PF_DIST + kk) * blk_bytes;
                        __builtin_prefetch(pf, 0, 1);
                        __builtin_prefetch(pf + 512, 0, 1);
                    }
                gpq4_batch_ip_4block(
                    base + static_cast<size_t>(b)     * blk_bytes,
                    base + static_cast<size_t>(b + 1) * blk_bytes,
                    base + static_cast<size_t>(b + 2) * blk_bytes,
                    base + static_cast<size_t>(b + 3) * blk_bytes,
                    lut, bip0, bip1, bip2, bip3);
                consume_block(bip0, mbase + static_cast<size_t>(b)     * 16, std::min(16, total - b * 16));
                consume_block(bip1, mbase + static_cast<size_t>(b + 1) * 16, std::min(16, total - (b + 1) * 16));
                consume_block(bip2, mbase + static_cast<size_t>(b + 2) * 16, std::min(16, total - (b + 2) * 16));
                consume_block(bip3, mbase + static_cast<size_t>(b + 3) * 16, std::min(16, total - (b + 3) * 16));
            }
            for (; b + 1 < n_blocks; b += 2) {
                if (b + PF_DIST < n_blocks) {
                    const uint8_t* pf = base + static_cast<size_t>(b + PF_DIST) * blk_bytes;
                    __builtin_prefetch(pf, 0, 1);
                    __builtin_prefetch(pf + 512, 0, 1);
                }
                gpq4_batch_ip_2block(
                    base + static_cast<size_t>(b)     * blk_bytes,
                    base + static_cast<size_t>(b + 1) * blk_bytes,
                    lut, bip0, bip1);
                consume_block(bip0, mbase + static_cast<size_t>(b)     * 16, std::min(16, total - b * 16));
                consume_block(bip1, mbase + static_cast<size_t>(b + 1) * 16, std::min(16, total - (b + 1) * 16));
            }
            if (b < n_blocks) {
                gpq4_batch_ip(base + static_cast<size_t>(b) * blk_bytes, lut, bip0);
                consume_block(bip0, mbase + static_cast<size_t>(b) * 16, std::min(16, total - b * 16));
            }
        };
        scan_one(cluster_local_blocks_[cid], cluster_members_[cid]);
    }
}

void ArcFlareIndex::scanTierScanPartition2Q(uint32_t cid, const SearchParameters& params,
                                             SearchContext& ctx0, SearchContext& ctx1) const {
    if (cid >= cluster_local_blocks_.size()) return;
    const int cap = params.scan_reorder;
    if (cap <= 0) return;
#if defined(__AVX2__)
    const RoutingPQLUT& lut0 = ctx0.batch_lut;
    const RoutingPQLUT& lut1 = ctx1.batch_lut;
    if (cid < scan_flat_n32_.size() && lut0.q_max == lut1.q_max) {
        const int32_t b0 = scan_cluster_bias(ctx0, cid);
        const int32_t b1 = scan_cluster_bias(ctx1, cid);
        int32_t eps0 = ctx0.scan_eps_q32;
        int32_t eps1 = ctx1.scan_eps_q32;
        const bool skip0 = (eps0 != 0x7FFFFFFF && eps0 < b0);
        const bool skip1 = (eps1 != 0x7FFFFFFF && eps1 < b1);
        if (skip0 && skip1) return;
        if (skip0) { scanTierScanPartition(cid, params, ctx1); return; }
        if (skip1) { scanTierScanPartition(cid, params, ctx0); return; }

        const int M_rpq = routingPQM();
        constexpr int PF_DIST = 12;
        const int blk32_bytes = ((M_rpq + 1) / 2) * 32;
        [[maybe_unused]] const int pf32_dist = std::max(2, PF_DIST / 3);
        alignas(32) uint16_t accbuf32[32];
        auto scan_flat_2q = [&](const uint8_t* base, int total, const std::vector<uint32_t>& members) {
            if (total <= 0) return;
            const int n_blocks32  = (total + 31) / 32;
            const uint32_t* mbase = members.data();
            auto run_loop = [&](auto qtag) __attribute__((always_inline)) {
                constexpr int QC = decltype(qtag)::value;
                __m256i a0_lo, a0_hi, a1_lo, a1_hi;
                for (int b = 0; b < n_blocks32; ++b) {
                    const int16_t e0 = scan_local_eps16(eps0, b0);
                    const int16_t e1 = scan_local_eps16(eps1, b1);
                    if (e0 < 0 && e1 < 0) break;
                    if (b + pf32_dist < n_blocks32) {
                        prefetch_blk32(base + static_cast<size_t>(b + pf32_dist) * blk32_bytes,
                                       blk32_bytes);
                    }
                    const int cnt = std::min(32, total - b * 32);
                    const uint8_t* blk = base + static_cast<size_t>(b) * blk32_bytes;
                    uint32_t s0 = 0, s1 = 0;
                    gpq4_scan_block32_2q<QC>(blk, lut0, lut1, e0, e1, valid32_of(cnt),
                                             s0, s1, a0_lo, a0_hi, a1_lo, a1_hi);
                    const uint32_t* mp = mbase + static_cast<size_t>(b) * 32;
                    if (s0) scan_emit_block_surv(ctx0.scan_acc, eps0, b0, cap, s0, a0_lo, a0_hi, mp, accbuf32);
                    if (s1) scan_emit_block_surv(ctx1.scan_acc, eps1, b1, cap, s1, a1_lo, a1_hi, mp, accbuf32);
                }
            };
            dispatch_qchunk(lut0.q_max, run_loop);
        };
        scan_flat_2q(scan_flat_blocks32_.data() + scan_flat_off32_[cid],
                     scan_flat_n32_[cid], cluster_members_[cid]);
        ctx0.scan_eps_q32 = eps0;
        ctx1.scan_eps_q32 = eps1;
        return;
    }
#endif
    scanTierScanPartition(cid, params, ctx0);
    scanTierScanPartition(cid, params, ctx1);
}

void ArcFlareIndex::scanTierScanPartition4Q(uint32_t cid, const SearchParameters& params,
                                             SearchContext& ctx0, SearchContext& ctx1,
                                             SearchContext& ctx2, SearchContext& ctx3) const {
    if (cid >= cluster_local_blocks_.size()) return;
    const int cap = params.scan_reorder;
    if (cap <= 0) return;
#if defined(__AVX2__)
    const RoutingPQLUT& lut0 = ctx0.batch_lut;
    const RoutingPQLUT& lut1 = ctx1.batch_lut;
    const RoutingPQLUT& lut2 = ctx2.batch_lut;
    const RoutingPQLUT& lut3 = ctx3.batch_lut;
    if (cid < scan_flat_n32_.size() &&
        lut0.q_max == lut1.q_max && lut0.q_max == lut2.q_max && lut0.q_max == lut3.q_max) {
        const int32_t b0 = scan_cluster_bias(ctx0, cid);
        const int32_t b1 = scan_cluster_bias(ctx1, cid);
        const int32_t b2 = scan_cluster_bias(ctx2, cid);
        const int32_t b3 = scan_cluster_bias(ctx3, cid);
        int32_t eps0 = ctx0.scan_eps_q32;
        int32_t eps1 = ctx1.scan_eps_q32;
        int32_t eps2 = ctx2.scan_eps_q32;
        int32_t eps3 = ctx3.scan_eps_q32;
        if ((eps0 != 0x7FFFFFFF && eps0 < b0) &&
            (eps1 != 0x7FFFFFFF && eps1 < b1) &&
            (eps2 != 0x7FFFFFFF && eps2 < b2) &&
            (eps3 != 0x7FFFFFFF && eps3 < b3)) return;

        const int M_rpq = routingPQM();
        constexpr int PF_DIST = 12;
        const int blk32_bytes = ((M_rpq + 1) / 2) * 32;
        [[maybe_unused]] const int pf32_dist = std::max(2, PF_DIST / 3);
        alignas(32) uint16_t accbuf32[32];
        auto scan_flat_4q = [&](const uint8_t* base, int total, const std::vector<uint32_t>& members) {
            if (total <= 0) return;
            const int n_blocks32  = (total + 31) / 32;
            const uint32_t* mbase = members.data();
            auto run_loop = [&](auto qtag) __attribute__((always_inline)) {
                constexpr int QC = decltype(qtag)::value;
                __m256i a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi;
                for (int b = 0; b < n_blocks32; ++b) {
                    const int16_t e0 = scan_local_eps16(eps0, b0);
                    const int16_t e1 = scan_local_eps16(eps1, b1);
                    const int16_t e2 = scan_local_eps16(eps2, b2);
                    const int16_t e3 = scan_local_eps16(eps3, b3);
                    if (e0 < 0 && e1 < 0 && e2 < 0 && e3 < 0) break;
                    if (b + pf32_dist < n_blocks32) {
                        prefetch_blk32(base + static_cast<size_t>(b + pf32_dist) * blk32_bytes,
                                       blk32_bytes);
                    }
                    const int cnt = std::min(32, total - b * 32);
                    const uint8_t* blk = base + static_cast<size_t>(b) * blk32_bytes;
                    uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    gpq4_scan_block32_4q<QC>(blk, lut0, lut1, lut2, lut3, e0, e1, e2, e3,
                                             valid32_of(cnt), s0, s1, s2, s3,
                                             a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi);
                    const uint32_t* mp = mbase + static_cast<size_t>(b) * 32;
                    if (s0) scan_emit_block_surv(ctx0.scan_acc, eps0, b0, cap, s0, a0_lo, a0_hi, mp, accbuf32);
                    if (s1) scan_emit_block_surv(ctx1.scan_acc, eps1, b1, cap, s1, a1_lo, a1_hi, mp, accbuf32);
                    if (s2) scan_emit_block_surv(ctx2.scan_acc, eps2, b2, cap, s2, a2_lo, a2_hi, mp, accbuf32);
                    if (s3) scan_emit_block_surv(ctx3.scan_acc, eps3, b3, cap, s3, a3_lo, a3_hi, mp, accbuf32);
                }
            };
            dispatch_qchunk(lut0.q_max, run_loop);
        };
        scan_flat_4q(scan_flat_blocks32_.data() + scan_flat_off32_[cid],
                     scan_flat_n32_[cid], cluster_members_[cid]);
        ctx0.scan_eps_q32 = eps0;
        ctx1.scan_eps_q32 = eps1;
        ctx2.scan_eps_q32 = eps2;
        ctx3.scan_eps_q32 = eps3;
        return;
    }
#endif
    scanTierScanPartition2Q(cid, params, ctx0, ctx1);
    scanTierScanPartition2Q(cid, params, ctx2, ctx3);
}

// ---------------------------------------------------------------------------
// scanTierFinalize (Step 1 refactor)
//
// id-sort (F1/Step0) -> fp16 exact rerank -> SOAR dedup -> partial_sort(k) -> SearchResult.
// Uses ctx.q_padded (built by scanTierPrepare) as the fp32 query for the exact rerank.
// ---------------------------------------------------------------------------
size_t ArcFlareIndex::scanTierFinalizeImpl(const SearchParameters& params,
                                           SearchContext& ctx) const {
    const int Draw  = prop_.dimension;          // raw_flat_ stride (original dim)
    const int k_out = params.k > 0 ? params.k : 10;
    const float* q_ptr = ctx.q_padded.data();
    auto& heap = ctx.scored;
    if (!ctx.scan_acc.empty()) {
        const int cap = params.scan_reorder;
        if (cap > 0 && static_cast<int>(ctx.scan_acc.size()) > cap) {
            std::nth_element(ctx.scan_acc.begin(), ctx.scan_acc.begin() + (cap - 1), ctx.scan_acc.end());
            ctx.scan_acc.resize(static_cast<size_t>(cap));
        }
        const size_t nacc = ctx.scan_acc.size();
        heap.resize(nacc);
        for (size_t i = 0; i < nacc; ++i) {
            heap[i] = SeedScore{0.f, static_cast<uint32_t>(ctx.scan_acc[i] & 0xFFFFFFFFu)};
        }
        ctx.scan_acc.clear();
    }

    // --- fp16 exact rerank of the <=cap survivors (id-sort for DRAM locality) ---
    const size_t ns = heap.size();
    if (ns == 0) return 0;
    if (ns >= 128 && raw_flat_.size() > (32ULL << 20)) {
        std::sort(heap.begin(), heap.end(), [](const SeedScore& a, const SeedScore& b) {
            return a.id < b.id;
        });
    }
    const bool use_ip_rerank = is_inner_product_ || is_angular_;
    const uint32_t max_valid_id = (Draw > 0) ? static_cast<uint32_t>(raw_flat_.size() / static_cast<size_t>(Draw)) : 0u;
    const uint16_t* raw_ptr = raw_flat_.data();
    {
        const int n_cl_s = (Draw * 2 + 63) / 64;
        const int seed_pfah = std::max(2, std::min(12, 40 / std::max(1, n_cl_s)));
        auto pf_seed = [&](size_t idx) {
            if (idx >= ns) return;
            uint32_t pid = heap[idx].id;
            if (pid < max_valid_id) {
                const uint16_t* pp = raw_ptr + static_cast<size_t>(pid) * Draw;
                for (int cl = 0; cl < n_cl_s; ++cl) __builtin_prefetch(pp + 32 * cl, 0, 1);
            }
        };
        auto rerank_one = [&](size_t i) {
            SeedScore& s = heap[i];
            if (s.id < max_valid_id) {
                const uint16_t* vp = raw_ptr + static_cast<size_t>(s.id) * Draw;
                if (use_ip_rerank) {
                    s.score = -ip_f32_fp16(q_ptr, vp, Draw);
                } else {
                    s.score = l2_sq_f32_fp16(q_ptr, vp, Draw);
                }
            } else {
                s.score = std::numeric_limits<float>::infinity();
            }
        };
        for (int pf = 0; pf < seed_pfah; ++pf) pf_seed(pf);
        size_t ni = 0;
        float bd[8];
        for (; ni + 8 <= ns; ni += 8) {
            for (int kk = 0; kk < 8; ++kk) pf_seed(ni + seed_pfah + kk);
            if (heap[ni  ].id < max_valid_id && heap[ni+1].id < max_valid_id &&
                heap[ni+2].id < max_valid_id && heap[ni+3].id < max_valid_id &&
                heap[ni+4].id < max_valid_id && heap[ni+5].id < max_valid_id &&
                heap[ni+6].id < max_valid_id && heap[ni+7].id < max_valid_id) {
                if (use_ip_rerank) {
                    ip_f32_fp16_8x(q_ptr,
                        raw_ptr + static_cast<size_t>(heap[ni  ].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+1].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+2].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+3].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+4].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+5].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+6].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+7].id) * Draw,
                        Draw, bd);
                    for (int kk = 0; kk < 8; ++kk) heap[ni + kk].score = -bd[kk];
                } else {
                    l2_sq_f32_fp16_8x(q_ptr,
                        raw_ptr + static_cast<size_t>(heap[ni  ].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+1].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+2].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+3].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+4].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+5].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+6].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+7].id) * Draw,
                        Draw, bd);
                    for (int kk = 0; kk < 8; ++kk) heap[ni + kk].score = bd[kk];
                }
            } else {
                for (int kk = 0; kk < 8; ++kk) rerank_one(ni + kk);
            }
        }
        for (; ni + 4 <= ns; ni += 4) {
            for (int kk = 0; kk < 4; ++kk) pf_seed(ni + seed_pfah + kk);
            if (heap[ni  ].id < max_valid_id && heap[ni+1].id < max_valid_id &&
                heap[ni+2].id < max_valid_id && heap[ni+3].id < max_valid_id) {
                if (use_ip_rerank) {
                    ip_f32_fp16_4x(q_ptr,
                        raw_ptr + static_cast<size_t>(heap[ni  ].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+1].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+2].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+3].id) * Draw,
                        Draw, bd);
                    for (int kk = 0; kk < 4; ++kk) heap[ni + kk].score = -bd[kk];
                } else {
                    l2_sq_f32_fp16_4x(q_ptr,
                        raw_ptr + static_cast<size_t>(heap[ni  ].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+1].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+2].id) * Draw,
                        raw_ptr + static_cast<size_t>(heap[ni+3].id) * Draw,
                        Draw, bd);
                    for (int kk = 0; kk < 4; ++kk) heap[ni + kk].score = bd[kk];
                }
            } else {
                for (int kk = 0; kk < 4; ++kk) rerank_one(ni + kk);
            }
        }
        for (; ni < ns; ++ni) rerank_one(ni);
    }

    const size_t ns2  = heap.size();
    const size_t outn = std::min(static_cast<size_t>(k_out), ns2);
    // F1/Step0 (5): (score,id) lexicographic full order, matching scanTierScanPartition's
    // `cmp` above -- exact-score ties resolve to the smaller id, deterministically, instead
    // of whatever std::partial_sort's implementation-defined tie handling happened to produce.
    std::partial_sort(heap.begin(), heap.begin() + static_cast<ptrdiff_t>(outn), heap.end(),
                      [](const SeedScore& a, const SeedScore& b) {
                          return a.score < b.score || (a.score == b.score && a.id < b.id);
                      });
    return outn;
}

template <class EmitFn>
static void scanTierEmitResults(const std::vector<ArcFlare::SeedScore>& heap,
                                size_t count,
                                bool is_angular,
                                bool is_inner_product,
                                const std::vector<uint32_t>& id_to_external,
                                EmitFn&& emit) {
    for (size_t i = 0; i < count; ++i) {
        uint32_t id = heap[i].id;
        const float sq = is_angular ? std::max(0.f, 2.0f + 2.0f * heap[i].score) : heap[i].score;
        if (!id_to_external.empty() && id < id_to_external.size()) id = id_to_external[id];
        const float dist = is_inner_product ? sq : std::sqrt(std::max(0.f, sq));
        emit(i, id, dist, sq);
    }
}

std::vector<SearchResult> ArcFlareIndex::scanTierFinalize(const SearchParameters& params,
                                                            SearchContext& ctx) const {
    const size_t outn = scanTierFinalizeImpl(params, ctx);
    std::vector<SearchResult> out;
    out.reserve(outn);
    scanTierEmitResults(ctx.scored, outn, is_angular_, is_inner_product_, id_to_external_,
                        [&](size_t, uint32_t id, float dist, float sq) {
                            out.push_back({id, dist, sq});
                        });
    return out;
}

void ArcFlareIndex::scanTierFinalizeFlat(const SearchParameters& params,
                                         SearchContext& ctx,
                                         uint32_t* out_ids,
                                         float* out_dists) const {
    const size_t k_out = static_cast<size_t>(params.k > 0 ? params.k : 10);
    const size_t outn = scanTierFinalizeImpl(params, ctx);
    const size_t got = std::min(k_out, outn);
    scanTierEmitResults(ctx.scored, got, is_angular_, is_inner_product_, id_to_external_,
                        [&](size_t i, uint32_t id, float dist, float) {
                            out_ids[i] = id;
                            if (out_dists) out_dists[i] = dist;
                        });
    for (size_t i = got; i < k_out; ++i) {
        out_ids[i] = UINT32_MAX;
        if (out_dists) out_dists[i] = std::numeric_limits<float>::max();
    }
}

// ---------------------------------------------------------------------------
// searchScanTier (Step 1 refactor: now a thin composition of the three functions above)
// ---------------------------------------------------------------------------
std::vector<SearchResult> ArcFlareIndex::searchScanTier(
        const std::vector<float>& query,
        const SearchParameters& params,
        SearchContext& ctx) const {
    ensureClusterTables();
    if (!kmeans_ || cluster_local_blocks_.empty()) return {};
#if defined(__AVX2__)
    ensureScanBlocks32();
#endif

    scanTierPrepare(query, params, ctx);

    const size_t np_sz = ctx.probe_clusters.size();
    for (size_t pi = 0; pi < np_sz; ++pi) {
#if defined(__AVX2__)
        if (pi + 1 < np_sz) {
            const uint32_t nxt = ctx.probe_clusters[pi + 1];
            if (nxt < scan_flat_off32_.size() && scan_flat_n32_[nxt] > 0) {
                prefetch_4cl(scan_flat_blocks32_.data() + scan_flat_off32_[nxt]);
            }
        }
#endif
        scanTierScanPartition(ctx.probe_clusters[pi], params, ctx);
    }

    return scanTierFinalize(params, ctx);
}

// ---------------------------------------------------------------------------
// searchScanTierBatch (Step 2: partition-major batch scan)
//
// Reorders the (query, partition) work of a chunk so each touched partition is scanned once
// per probing query, consecutively, instead of interleaved by query -- this warms the
// cluster_local_blocks_[cid] cache lines once per
// partition per chunk instead of once per (query, partition) pair scattered across the
// chunk's whole query-major traversal. The (score,id) full-order tie-break (F1/Step0) +
// eps-from-heap-state design of scanTierScanPartition (see its comment) together guarantee
// this reordering is bit-identical to the query-major per-query pipeline.
//
// No hash map: the cid -> {min probe rank, probing query list} inverse mapping is built with
// two flat, thread_local, lazily-cleared arrays sized to K (num_clusters, <=4096 in every
// index this task's kill-gate covers -- a few tens of KB, negligible and reused across calls
// from the same OpenMP worker thread without an O(K) reset each time, mirroring the existing
// vis/vis_list lazy-clear pattern in SearchContext). `t_min_rank` deviates from the reviewed
// design's literal `uint8_t` to `uint16_t` -- np can exceed 255 (e.g. K4096 experiments use
// np up to ~320, see project memory) and a `uint8_t` rank would silently wrap/misorder.
// ---------------------------------------------------------------------------
void ArcFlareIndex::searchScanTierBatch(
        const std::vector<const float*>& qs, int nq_chunk,
        const SearchParameters& params,
        std::vector<SearchContext>& ctxs,
        std::vector<std::vector<SearchResult>>& out) const {
    ensureClusterTables();
    if (nq_chunk <= 0) return;
    if (!kmeans_ || cluster_local_blocks_.empty()) {
        for (int qi = 0; qi < nq_chunk; ++qi) out[static_cast<size_t>(qi)].clear();
        return;
    }
#if defined(__AVX2__)
    ensureScanBlocks32();
#endif
    const int Draw = prop_.dimension;
    const uint32_t K = kmeans_->num_clusters();

#if defined(__AVX2__)
    // Thread-persistent scratch (see function comment). Grown, never shrunk; lazily cleared
    // via t_touched at the end of each call so a chunk that touches few partitions pays only
    // O(touched), not O(K), overhead.
    thread_local std::vector<uint16_t>              t_min_rank;
    thread_local std::vector<std::vector<uint32_t>> t_qis_for_cid;
    thread_local std::vector<uint32_t>              t_touched;
    static constexpr uint16_t kUntouched = 0xFFFFu;
    if (t_min_rank.size() < K) { t_min_rank.assign(K, kUntouched); t_qis_for_cid.resize(K); }
    t_touched.clear();
    struct TouchedGuard {
        std::vector<uint16_t>& min_rank;
        std::vector<std::vector<uint32_t>>& qis_for_cid;
        std::vector<uint32_t>& touched;
        ~TouchedGuard() {
            for (uint32_t cid : touched) { min_rank[cid] = kUntouched; qis_for_cid[cid].clear(); }
        }
    } touched_guard{t_min_rank, t_qis_for_cid, t_touched};
    // Phase 1: prepare every query (route + LUT16 build), recording which partitions each
    // query probes (and at what rank) into the shared inverse-mapping scratch.
    for (int qi = 0; qi < nq_chunk; ++qi) {
        SearchContext& c = ctxs[static_cast<size_t>(qi)];
        scanTierPrepare(qs[static_cast<size_t>(qi)], Draw, params, c);
        const auto& pc = c.probe_clusters;
        for (size_t r = 0; r < pc.size(); ++r) {
            const uint32_t cid = pc[r];
            if (cid >= K) continue;
            if (t_min_rank[cid] == kUntouched) t_touched.push_back(cid);
            const uint16_t rr = static_cast<uint16_t>(std::min<size_t>(r, kUntouched - 1u));
            if (rr < t_min_rank[cid]) t_min_rank[cid] = rr;
            // qi is pushed in ascending order for free since this outer loop is qi-ascending.
            t_qis_for_cid[cid].push_back(static_cast<uint32_t>(qi));
        }
    }

    // Phase 2: nearest-probe-rank-first partition order (mirrors the single-query path's
    // nearest_n_fp16 ascending-distance scan order, so K1 early-termination convergence
    // quality is preserved), then scan each touched partition once per probing query.
    std::sort(t_touched.begin(), t_touched.end(), [&](uint32_t a, uint32_t b) {
        return t_min_rank[a] < t_min_rank[b] || (t_min_rank[a] == t_min_rank[b] && a < b);
    });
    const size_t nt_sz = t_touched.size();
    for (size_t ti = 0; ti < nt_sz; ++ti) {
        const uint32_t cid = t_touched[ti];
        if (ti + 1 < nt_sz) {
            const uint32_t nxt = t_touched[ti + 1];
            if (nxt < scan_flat_off32_.size() && scan_flat_n32_[nxt] > 0) {
                prefetch_4cl(scan_flat_blocks32_.data() + scan_flat_off32_[nxt]);
            }
        }
        const auto& qis = t_qis_for_cid[cid];
        const size_t nq_c = qis.size();
        size_t qi_idx = 0;
        for (; qi_idx + 3 < nq_c; qi_idx += 4)
            scanTierScanPartition4Q(cid, params, ctxs[qis[qi_idx]], ctxs[qis[qi_idx + 1]],
                                    ctxs[qis[qi_idx + 2]], ctxs[qis[qi_idx + 3]]);
        for (; qi_idx + 1 < nq_c; qi_idx += 2)
            scanTierScanPartition2Q(cid, params, ctxs[qis[qi_idx]], ctxs[qis[qi_idx + 1]]);
        if (qi_idx < nq_c)
            scanTierScanPartition(cid, params, ctxs[qis[qi_idx]]);
    }

    // Phase 3: finalize every query independently.
    for (int qi = 0; qi < nq_chunk; ++qi)
        out[static_cast<size_t>(qi)] = scanTierFinalize(params, ctxs[static_cast<size_t>(qi)]);
#else
    (void)K;
    // Non-AVX2 fallback (Step 2(6)): not batched -- run each query through the ordinary
    // single-query pipeline (prepare -> scan every probed partition -> finalize) sequentially.
    for (int qi = 0; qi < nq_chunk; ++qi) {
        SearchContext& c = ctxs[static_cast<size_t>(qi)];
        scanTierPrepare(qs[static_cast<size_t>(qi)], Draw, params, c);
        for (uint32_t cid : c.probe_clusters)
            scanTierScanPartition(cid, params, c);
        out[static_cast<size_t>(qi)] = scanTierFinalize(params, c);
    }
#endif
}

// Global 2-stage rank-split partition-parallel batch ScanTier (across a wave W<=2048).
// Stage A scans the top R0 nearest partitions per query in parallel to tighten eps_q16 before
// Stage B scans remaining partitions (r >= R0) in parallel by partition with lock-free CSR lists.
void ArcFlareIndex::searchScanTierBatchGlobal(
        const std::vector<std::vector<float>>& queries,
        const SearchParameters& params,
        int n_threads,
        std::vector<std::vector<SearchResult>>& out) const {
    const int nq = static_cast<int>(queries.size());
    out.resize(static_cast<size_t>(nq));
    if (nq <= 0) return;
    searchScanTierBatchGlobalImpl(nullptr, 0, &queries, nq, params, n_threads,
                                  nullptr, nullptr, &out);
}

void ArcFlareIndex::searchScanTierBatchGlobalFlat(
        const float* queries, int nq, int dim,
        const SearchParameters& params,
        int n_threads,
        uint32_t* out_ids,
        float* out_dists) const {
    if (nq <= 0) return;
    searchScanTierBatchGlobalImpl(queries, dim, nullptr, nq, params, n_threads,
                                  out_ids, out_dists, nullptr);
}

void ArcFlareIndex::searchScanTierBatchGlobalImpl(
        const float* flat_qs, int qdim,
        const std::vector<std::vector<float>>* vec_qs,
        int nq,
        const SearchParameters& params,
        [[maybe_unused]] int n_threads,
        uint32_t* out_ids,
        float* out_dists,
        std::vector<std::vector<SearchResult>>* out_vecs) const {
    if (nq <= 0) return;
    const size_t k_out = static_cast<size_t>(params.k > 0 ? params.k : 10);
    auto fill_empty_out = [&]() {
        if (out_vecs) {
            for (int qi = 0; qi < nq; ++qi) (*out_vecs)[static_cast<size_t>(qi)].clear();
        } else {
            for (int qi = 0; qi < nq; ++qi) {
                uint32_t* di = out_ids   + static_cast<size_t>(qi) * k_out;
                float*    dd = out_dists ? (out_dists + static_cast<size_t>(qi) * k_out) : nullptr;
                for (size_t i = 0; i < k_out; ++i) {
                    di[i] = UINT32_MAX;
                    if (dd) dd[i] = std::numeric_limits<float>::max();
                }
            }
        }
    };
    auto query_at = [&](int idx) -> std::pair<const float*, int> {
        if (flat_qs) return {flat_qs + static_cast<size_t>(idx) * qdim, qdim};
        const auto& v = (*vec_qs)[static_cast<size_t>(idx)];
        return {v.data(), static_cast<int>(v.size())};
    };

    ensureClusterTables();
    if (!kmeans_ || cluster_local_blocks_.empty()) {
        fill_empty_out();
        return;
    }
#if defined(__AVX2__)
    ensureScanBlocks32();
#endif

#if defined(__AVX2__) && defined(_OPENMP)
    const int cap = params.scan_reorder;
    if (cap <= 0 || scan_flat_n32_.empty()) {
        fill_empty_out();
        return;
    }
    const int nt = std::max(1, n_threads);
    const uint32_t K = kmeans_->num_clusters();
    const int M_rpq = routingPQM();
    const int blk32_bytes = ((M_rpq + 1) / 2) * 32;
    const int W = std::min(nq, 2048);
    constexpr int scan_r0_cfg = 4;
    constexpr int scan_b1_cfg = 24;
    constexpr int scan_b2_cfg = 128;
    constexpr int scan_2band_thr = 192;
    const size_t K_stride = static_cast<size_t>(K) + 17u;

    struct GlobalBatchScratch {
        std::vector<SearchContext> ctxs;
        std::vector<int32_t> eps_stage;
        std::vector<uint32_t> band_r_of;
        std::vector<std::vector<std::pair<uint32_t, uint64_t>>> thread_surv;
        std::vector<uint32_t> local_cnt;
        std::vector<uint32_t> local_off;
        std::vector<uint32_t> cid_cnt;
        std::vector<uint32_t> cid_off;
        std::vector<uint32_t> cid_qis;
        std::vector<uint32_t> touched_cids;
    };
    static thread_local GlobalBatchScratch scratch;
    if (scratch.ctxs.size() < static_cast<size_t>(W)) scratch.ctxs.resize(static_cast<size_t>(W));
    scratch.eps_stage.assign(static_cast<size_t>(W), 0x7FFFFFFF);
    scratch.band_r_of.assign(static_cast<size_t>(W), 0);
    if (scratch.thread_surv.size() < static_cast<size_t>(nt) * nt)
        scratch.thread_surv.resize(static_cast<size_t>(nt) * nt);
    if (scratch.local_cnt.size() < static_cast<size_t>(nt) * K_stride)
        scratch.local_cnt.resize(static_cast<size_t>(nt) * K_stride, 0);
    if (scratch.local_off.size() < static_cast<size_t>(nt) * K_stride)
        scratch.local_off.resize(static_cast<size_t>(nt) * K_stride, 0);
    if (scratch.cid_cnt.size() < static_cast<size_t>(K))
        scratch.cid_cnt.resize(static_cast<size_t>(K), 0);
    if (scratch.cid_off.size() < static_cast<size_t>(K) + 1)
        scratch.cid_off.resize(static_cast<size_t>(K) + 1, 0);
    scratch.touched_cids.reserve(K);

    auto& ctxs = scratch.ctxs;
    auto& eps_stage = scratch.eps_stage;
    auto& band_r_of = scratch.band_r_of;
    auto& thread_surv = scratch.thread_surv;
    auto& local_cnt = scratch.local_cnt;
    auto& local_off = scratch.local_off;
    auto& cid_cnt = scratch.cid_cnt;
    auto& cid_off = scratch.cid_off;
    auto& cid_qis = scratch.cid_qis;
    auto& touched_cids = scratch.touched_cids;

    const bool use_route_4q = (K >= 256 &&
                               params.adaptive_probe_ratio <= 0.0f &&
                               !getScanTierReverseProbeForTest());
    int n_probe_eff = (params.n_probe > 0) ? params.n_probe : 16;
    if (n_probe_eff > static_cast<int>(K)) n_probe_eff = static_cast<int>(K);

    size_t band_ends[3];
    int n_bands = 0;
    if (params.n_probe > scan_2band_thr) {
        band_ends[n_bands++] = static_cast<size_t>(scan_b1_cfg);
        if (scan_b2_cfg < params.n_probe)
            band_ends[n_bands++] = static_cast<size_t>(scan_b2_cfg);
        band_ends[n_bands++] = std::numeric_limits<size_t>::max();
    } else if (params.n_probe > 48 && scan_b1_cfg < params.n_probe) {
        band_ends[n_bands++] = static_cast<size_t>(scan_b1_cfg);
        band_ends[n_bands++] = std::numeric_limits<size_t>::max();
    } else {
        band_ends[n_bands++] = std::numeric_limits<size_t>::max();
    }

#ifdef __linux__
    std::vector<int> phys_cpus;
    bool do_pin = false;
    if (nt >= 16 && getenv("OMP_PROC_BIND") == nullptr && getenv("OMP_PLACES") == nullptr) {
        collect_physical_cpus(phys_cpus);
        do_pin = (static_cast<size_t>(nt) <= phys_cpus.size());
    }
#endif

    uint32_t total_refs = 0;

    #pragma omp parallel num_threads(nt)
    {
        const int tid = omp_get_thread_num();
        const int team_nt = omp_get_num_threads();
#ifdef __linux__
        struct AffGuard {
            cpu_set_t orig_set{};
            bool pinned = false;
            AffGuard(bool enable, int target_cpu) {
                if (enable && target_cpu >= 0 && target_cpu < CPU_SETSIZE &&
                    pthread_getaffinity_np(pthread_self(), sizeof(orig_set), &orig_set) == 0) {
                    cpu_set_t pin_set;
                    CPU_ZERO(&pin_set);
                    CPU_SET(target_cpu, &pin_set);
                    pinned = (pthread_setaffinity_np(pthread_self(), sizeof(pin_set), &pin_set) == 0);
                }
            }
            ~AffGuard() {
                if (pinned) pthread_setaffinity_np(pthread_self(), sizeof(orig_set), &orig_set);
            }
        } aff_guard(do_pin, do_pin ? phys_cpus[static_cast<size_t>(tid)] : -1);
#endif
        std::vector<std::pair<uint32_t, uint64_t>>* my_stripes =
            thread_surv.data() + static_cast<size_t>(tid) * nt;
        alignas(32) uint16_t accbuf32[32];

        for (int base = 0; base < nq; base += W) {
            const int w = std::min(W, nq - base);
            const int B = std::max(1, (w + team_nt - 1) / team_nt);
            const int n_stripes = (w + B - 1) / B;
            const int w8 = use_route_4q ? (w & ~7) : 0;
            const int w4 = use_route_4q ? (w & ~3) : 0;
            const int start = (tid * w) / team_nt;
            const int end   = ((tid + 1) * w) / team_nt;

            // Stage A: parallel per-query prepare (8Q/4Q-batched centroid route when eligible) + scan initial R0 partitions.
            auto run_stage_a_tail = [&](int qi) __attribute__((always_inline)) {
                SearchContext& c = ctxs[static_cast<size_t>(qi)];
                const auto& pc = c.probe_clusters;
                size_t r = 0;
                const size_t r0_lim = std::min<size_t>(pc.size(), static_cast<size_t>(scan_r0_cfg));
                while (r < r0_lim || (r < pc.size() && r < 40 && c.scan_eps_q32 == 0x7FFFFFFF)) {
                    scanTierScanPartitionImpl<false>(pc[r], params, c);
                    ++r;
                }
                band_r_of[static_cast<size_t>(qi)] = static_cast<uint32_t>(r);
                eps_stage[static_cast<size_t>(qi)] = c.scan_eps_q32;
            };
            if (w8 > 0) {
                const int n_octs = w8 / 8;
                #pragma omp for schedule(dynamic, 1) nowait
                for (int q8 = 0; q8 < n_octs; ++q8) {
                    const int qi = q8 * 8;
                    const float* qrot_ptrs[8];
                    uint32_t* out_ptrs[8];
                    for (int j = 0; j < 8; ++j) {
                        SearchContext& c = ctxs[static_cast<size_t>(qi + j)];
                        const auto qp = query_at(base + qi + j);
                        scanTierPrepareNormRot(qp.first, qp.second, c);
                        c.probe_dists.clear();
                        c.probe_clusters.resize(static_cast<size_t>(n_probe_eff));
                        qrot_ptrs[j] = c.q_rot.data();
                        out_ptrs[j]  = c.probe_clusters.data();
                    }
                    kmeans_->nearest_n_sq8_8q(qrot_ptrs, n_probe_eff, out_ptrs, is_inner_product_);
                    for (int j = 0; j < 8; ++j) {
                        scanTierPreparePostRoute(params, ctxs[static_cast<size_t>(qi + j)]);
                        run_stage_a_tail(qi + j);
                    }
                }
            }
            if (w4 > w8) {
                const int n_quads = (w4 - w8) / 4;
                #pragma omp for schedule(dynamic, 1) nowait
                for (int q4 = 0; q4 < n_quads; ++q4) {
                    const int qi = w8 + q4 * 4;
                    const float* qrot_ptrs[4];
                    uint32_t* out_ptrs[4];
                    for (int j = 0; j < 4; ++j) {
                        SearchContext& c = ctxs[static_cast<size_t>(qi + j)];
                        const auto qp = query_at(base + qi + j);
                        scanTierPrepareNormRot(qp.first, qp.second, c);
                        c.probe_dists.clear();
                        c.probe_clusters.resize(static_cast<size_t>(n_probe_eff));
                        qrot_ptrs[j] = c.q_rot.data();
                        out_ptrs[j]  = c.probe_clusters.data();
                    }
                    kmeans_->nearest_n_sq8_4q(qrot_ptrs, n_probe_eff, out_ptrs, is_inner_product_);
                    for (int j = 0; j < 4; ++j) {
                        scanTierPreparePostRoute(params, ctxs[static_cast<size_t>(qi + j)]);
                        run_stage_a_tail(qi + j);
                    }
                }
            }
            if (w4 < w) {
                #pragma omp for schedule(static)
                for (int qi = w4; qi < w; ++qi) {
                    const auto qp = query_at(base + qi);
                    scanTierPrepare(qp.first, qp.second, params, ctxs[static_cast<size_t>(qi)]);
                    run_stage_a_tail(qi);
                }
            }

            auto emit_surv = [&](uint32_t qi, int32_t bias, uint32_t surv32,
                                 const __m256i alo, const __m256i ahi, const uint32_t* mp) __attribute__((always_inline)) {
                _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf32),      alo);
                _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf32 + 16), ahi);
                auto& dst = my_stripes[qi / static_cast<uint32_t>(B)];
                const uint32_t ubias = static_cast<uint32_t>(bias);
                while (surv32) {
                    const int n = std::countr_zero(static_cast<unsigned>(surv32));
                    surv32 &= surv32 - 1;
                    const uint32_t score = static_cast<uint32_t>(accbuf32[n]) + ubias;
                    dst.emplace_back(qi, (static_cast<uint64_t>(score) << 32) |
                                         static_cast<uint64_t>(mp[n]));
                }
            };

            auto scan_part_qis = [&](uint32_t cid, const uint8_t* cbase, int total,
                                     const std::vector<uint32_t>& members,
                                     const uint32_t* qis, size_t nq_c) {
                if (total <= 0 || nq_c == 0) return;
                const int n_blocks32 = (total + 31) / 32;
                const uint32_t* mbase = members.data();

                auto run_oct = [&](auto qtag, const uint32_t* q8) __attribute__((always_inline)) {
                    constexpr int QC = decltype(qtag)::value;
                    const RoutingPQLUT* luts[8];
                    int32_t bs[8];
                    int16_t es[8];
                    for (int u = 0; u < 8; ++u) {
                        luts[u] = &ctxs[q8[u]].batch_lut;
                        bs[u]   = scan_cluster_bias(ctxs[q8[u]], cid);
                        es[u]   = scan_local_eps16(eps_stage[q8[u]], bs[u]);
                    }
                    __m256i alo[8], ahi[8];
                    for (int b = 0; b < n_blocks32; ++b) {
                        const int cnt = std::min(32, total - b * 32);
                        const uint8_t* blk = cbase + static_cast<size_t>(b) * blk32_bytes;
                        if (b + 2 < n_blocks32) {
                            const uint8_t* pf_blk = blk + static_cast<size_t>(2) * blk32_bytes;
                            for (size_t pf_off = 0; pf_off < static_cast<size_t>(blk32_bytes); pf_off += 64) {
                                __builtin_prefetch(pf_blk + pf_off, 0, 1);
                            }
                        }
                        uint32_t surv[8] = {};
                        gpq4_scan_block32_8q<QC>(blk, luts, es, valid32_of(cnt), surv, alo, ahi);
                        const uint32_t* mp = mbase + static_cast<size_t>(b) * 32;
                        for (int u = 0; u < 8; ++u) {
                            if (surv[u]) emit_surv(q8[u], bs[u], surv[u], alo[u], ahi[u], mp);
                        }
                    }
                };

                auto run_quad = [&](auto qtag, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) __attribute__((always_inline)) {
                    constexpr int QC = decltype(qtag)::value;
                    const RoutingPQLUT& lut0 = ctxs[q0].batch_lut;
                    const RoutingPQLUT& lut1 = ctxs[q1].batch_lut;
                    const RoutingPQLUT& lut2 = ctxs[q2].batch_lut;
                    const RoutingPQLUT& lut3 = ctxs[q3].batch_lut;
                    const int32_t b0 = scan_cluster_bias(ctxs[q0], cid);
                    const int32_t b1 = scan_cluster_bias(ctxs[q1], cid);
                    const int32_t b2 = scan_cluster_bias(ctxs[q2], cid);
                    const int32_t b3 = scan_cluster_bias(ctxs[q3], cid);
                    const int16_t e0 = scan_local_eps16(eps_stage[q0], b0);
                    const int16_t e1 = scan_local_eps16(eps_stage[q1], b1);
                    const int16_t e2 = scan_local_eps16(eps_stage[q2], b2);
                    const int16_t e3 = scan_local_eps16(eps_stage[q3], b3);
                    __m256i a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi;
                    for (int b = 0; b < n_blocks32; ++b) {
                        const int cnt = std::min(32, total - b * 32);
                        const uint8_t* blk = cbase + static_cast<size_t>(b) * blk32_bytes;
                        if (b + 2 < n_blocks32) {
                            const uint8_t* pf_blk = blk + static_cast<size_t>(2) * blk32_bytes;
                            for (size_t pf_off = 0; pf_off < static_cast<size_t>(blk32_bytes); pf_off += 64) {
                                __builtin_prefetch(pf_blk + pf_off, 0, 1);
                            }
                        }
                        uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                        gpq4_scan_block32_4q<QC>(blk, lut0, lut1, lut2, lut3, e0, e1, e2, e3,
                                                 valid32_of(cnt), s0, s1, s2, s3,
                                                 a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi);
                        const uint32_t* mp = mbase + static_cast<size_t>(b) * 32;
                        if (s0) emit_surv(q0, b0, s0, a0_lo, a0_hi, mp);
                        if (s1) emit_surv(q1, b1, s1, a1_lo, a1_hi, mp);
                        if (s2) emit_surv(q2, b2, s2, a2_lo, a2_hi, mp);
                        if (s3) emit_surv(q3, b3, s3, a3_lo, a3_hi, mp);
                    }
                };

                auto run_pair = [&](auto qtag, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
                    constexpr int QC = decltype(qtag)::value;
                    const RoutingPQLUT& lut0 = ctxs[q0].batch_lut;
                    const RoutingPQLUT& lut1 = ctxs[q1].batch_lut;
                    const int32_t b0 = scan_cluster_bias(ctxs[q0], cid);
                    const int32_t b1 = scan_cluster_bias(ctxs[q1], cid);
                    const int16_t e0 = scan_local_eps16(eps_stage[q0], b0);
                    const int16_t e1 = scan_local_eps16(eps_stage[q1], b1);
                    __m256i a0_lo, a0_hi, a1_lo, a1_hi;
                    for (int b = 0; b < n_blocks32; ++b) {
                        const int cnt = std::min(32, total - b * 32);
                        const uint8_t* blk = cbase + static_cast<size_t>(b) * blk32_bytes;
                        if (b + 2 < n_blocks32) {
                            const uint8_t* pf_blk = blk + static_cast<size_t>(2) * blk32_bytes;
                            for (size_t pf_off = 0; pf_off < static_cast<size_t>(blk32_bytes); pf_off += 64) {
                                __builtin_prefetch(pf_blk + pf_off, 0, 1);
                            }
                        }
                        uint32_t s0 = 0, s1 = 0;
                        gpq4_scan_block32_2q<QC>(blk, lut0, lut1, e0, e1, valid32_of(cnt),
                                                 s0, s1, a0_lo, a0_hi, a1_lo, a1_hi);
                        const uint32_t* mp = mbase + static_cast<size_t>(b) * 32;
                        if (s0) emit_surv(q0, b0, s0, a0_lo, a0_hi, mp);
                        if (s1) emit_surv(q1, b1, s1, a1_lo, a1_hi, mp);
                    }
                };

                auto run_single = [&](auto qtag, uint32_t q0) __attribute__((always_inline)) {
                    constexpr int QC = decltype(qtag)::value;
                    const RoutingPQLUT& lut0 = ctxs[q0].batch_lut;
                    const int32_t b0 = scan_cluster_bias(ctxs[q0], cid);
                    const int16_t e0 = scan_local_eps16(eps_stage[q0], b0);
                    if (e0 < 0) return;
                    const __m256i veps = _mm256_set1_epi16(e0);
                    __m256i a0_lo, a0_hi, a1_lo, a1_hi;
                    int b = 0;
#if defined(__AVX512BW__)
                    __m256i a2_lo, a2_hi, a3_lo, a3_hi;
                    for (; b + 3 < n_blocks32; b += 4) {
                        const int c0 = std::min(32, total - b * 32);
                        const int c1 = std::min(32, total - (b + 1) * 32);
                        const int c2 = std::min(32, total - (b + 2) * 32);
                        const int c3 = std::min(32, total - (b + 3) * 32);
                        const uint8_t* blk0 = cbase + static_cast<size_t>(b)     * blk32_bytes;
                        const uint8_t* blk1 = cbase + static_cast<size_t>(b + 1) * blk32_bytes;
                        const uint8_t* blk2 = cbase + static_cast<size_t>(b + 2) * blk32_bytes;
                        const uint8_t* blk3 = cbase + static_cast<size_t>(b + 3) * blk32_bytes;
                        uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                        gpq4_scan_4block32_q_avx512<QC>(
                            blk0, blk1, blk2, blk3, lut0, e0,
                            valid32_of(c0), valid32_of(c1), valid32_of(c2), valid32_of(c3),
                            s0, s1, s2, s3,
                            a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi);
                        if (s0) emit_surv(q0, b0, s0, a0_lo, a0_hi, mbase + static_cast<size_t>(b)     * 32);
                        if (s1) emit_surv(q0, b0, s1, a1_lo, a1_hi, mbase + static_cast<size_t>(b + 1) * 32);
                        if (s2) emit_surv(q0, b0, s2, a2_lo, a2_hi, mbase + static_cast<size_t>(b + 2) * 32);
                        if (s3) emit_surv(q0, b0, s3, a3_lo, a3_hi, mbase + static_cast<size_t>(b + 3) * 32);
                    }
#endif
                    for (; b + 1 < n_blocks32; b += 2) {
                        const int c0 = std::min(32, total - b * 32);
                        const int c1 = std::min(32, total - (b + 1) * 32);
                        const uint8_t* blk0 = cbase + static_cast<size_t>(b)     * blk32_bytes;
                        const uint8_t* blk1 = cbase + static_cast<size_t>(b + 1) * blk32_bytes;
                        uint32_t s0 = 0, s1 = 0;
                        gpq4_scan_2block32_q<QC>(blk0, blk1, lut0, e0, valid32_of(c0), valid32_of(c1),
                                                 s0, s1, a0_lo, a0_hi, a1_lo, a1_hi);
                        if (s0) emit_surv(q0, b0, s0, a0_lo, a0_hi, mbase + static_cast<size_t>(b)     * 32);
                        if (s1) emit_surv(q0, b0, s1, a1_lo, a1_hi, mbase + static_cast<size_t>(b + 1) * 32);
                    }
                    if (b < n_blocks32) {
                        const int c0 = std::min(32, total - b * 32);
                        const uint8_t* blk0 = cbase + static_cast<size_t>(b) * blk32_bytes;
                        uint32_t s0 = gpq4_scan_block32_q<QC>(blk0, lut0, veps, valid32_of(c0), a0_lo, a0_hi);
                        if (s0) emit_surv(q0, b0, s0, a0_lo, a0_hi, mbase + static_cast<size_t>(b) * 32);
                    }
                };

                auto dispatch_2 = [&](uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
                    const int qm0 = ctxs[q0].batch_lut.q_max;
                    if (qm0 == ctxs[q1].batch_lut.q_max) {
                        dispatch_qchunk(qm0, [&](auto qtag) { run_pair(qtag, q0, q1); });
                    } else {
                        for (uint32_t qx : {q0, q1}) {
                            dispatch_qchunk(ctxs[qx].batch_lut.q_max, [&](auto qtag) { run_single(qtag, qx); });
                        }
                    }
                };

                auto dispatch_4 = [&](size_t off) __attribute__((always_inline)) {
                    const uint32_t q0 = qis[off], q1 = qis[off + 1], q2 = qis[off + 2], q3 = qis[off + 3];
                    const int qm0 = ctxs[q0].batch_lut.q_max;
                    if (qm0 == ctxs[q1].batch_lut.q_max &&
                        qm0 == ctxs[q2].batch_lut.q_max &&
                        qm0 == ctxs[q3].batch_lut.q_max) {
                        dispatch_qchunk(qm0, [&](auto qtag) { run_quad(qtag, q0, q1, q2, q3); });
                    } else {
                        dispatch_2(q0, q1);
                        dispatch_2(q2, q3);
                    }
                };

                size_t qi_idx = 0;
                for (; qi_idx + 7 < nq_c; qi_idx += 8) {
                    const uint32_t* q8 = qis + qi_idx;
                    const int qm0 = ctxs[q8[0]].batch_lut.q_max;
                    bool same_qm = true;
                    for (int u = 1; u < 8; ++u) {
                        if (ctxs[q8[u]].batch_lut.q_max != qm0) { same_qm = false; break; }
                    }
                    if (same_qm) {
                        dispatch_qchunk(qm0, [&](auto qtag) { run_oct(qtag, q8); });
                    } else {
                        dispatch_4(qi_idx);
                        dispatch_4(qi_idx + 4);
                    }
                }
                for (; qi_idx + 3 < nq_c; qi_idx += 4) dispatch_4(qi_idx);
                for (; qi_idx + 1 < nq_c; qi_idx += 2) dispatch_2(qis[qi_idx], qis[qi_idx + 1]);
                if (qi_idx < nq_c) {
                    const uint32_t q0 = qis[qi_idx];
                    dispatch_qchunk(ctxs[q0].batch_lut.q_max, [&](auto qtag) { run_single(qtag, q0); });
                }
            };

            // Partition-parallel band scanner + parallel stripe merge (optional finalize on last band).
            for (int bi = 0; bi < n_bands; ++bi) {
                const size_t band_end_lim = band_ends[bi];
                const bool final_band = (bi + 1 == n_bands);

                uint32_t* my_cnt = local_cnt.data() + static_cast<size_t>(tid) * K_stride;
                std::memset(my_cnt, 0, static_cast<size_t>(K) * sizeof(uint32_t));
                for (int qi = start; qi < end; ++qi) {
                    const SearchContext& c = ctxs[static_cast<size_t>(qi)];
                    const auto& pc = c.probe_clusters;
                    const int32_t eq = eps_stage[static_cast<size_t>(qi)];
                    const size_t r0 = band_r_of[static_cast<size_t>(qi)];
                    const size_t rend = std::min(pc.size(), band_end_lim);
                    for (size_t r = r0; r < rend; ++r) {
                        const uint32_t cid = pc[r];
                        if (cid < K && (eq == 0x7FFFFFFF || eq >= scan_cluster_bias(c, cid)))
                            ++my_cnt[cid];
                    }
                }
                #pragma omp barrier

                #pragma omp single
                {
                    touched_cids.clear();
                    uint32_t tr = 0;
                    for (uint32_t cid = 0; cid < K; ++cid) {
                        uint32_t c_sum = 0;
                        for (int t = 0; t < team_nt; ++t) {
                            const size_t idx_tk = static_cast<size_t>(t) * K_stride + cid;
                            local_off[idx_tk] = c_sum;
                            c_sum += local_cnt[idx_tk];
                        }
                        cid_cnt[cid] = c_sum;
                        cid_off[cid] = tr;
                        if (c_sum > 0) touched_cids.push_back(cid);
                        tr += c_sum;
                    }
                    cid_off[K] = tr;
                    total_refs = tr;
                    cid_qis.resize(tr);
                    if (tr > 0) {
                        const size_t n32_sz = scan_flat_n32_.size();
                        std::sort(touched_cids.begin(), touched_cids.end(), [&](uint32_t a, uint32_t b) {
                            const uint64_t wa = static_cast<uint64_t>(cid_cnt[a]) *
                                static_cast<uint64_t>(a < n32_sz ? static_cast<uint32_t>(scan_flat_n32_[a]) : 0u);
                            const uint64_t wb = static_cast<uint64_t>(cid_cnt[b]) *
                                static_cast<uint64_t>(b < n32_sz ? static_cast<uint32_t>(scan_flat_n32_[b]) : 0u);
                            return wa > wb;
                        });
                    }
                }

                if (total_refs > 0) {
                    uint32_t* my_off = local_off.data() + static_cast<size_t>(tid) * K_stride;
                    for (int qi = start; qi < end; ++qi) {
                        const SearchContext& c = ctxs[static_cast<size_t>(qi)];
                        const auto& pc = c.probe_clusters;
                        const int32_t eq = eps_stage[static_cast<size_t>(qi)];
                        const size_t r0 = band_r_of[static_cast<size_t>(qi)];
                        const size_t rend = std::min(pc.size(), band_end_lim);
                        for (size_t r = r0; r < rend; ++r) {
                            const uint32_t cid = pc[r];
                            if (cid < K && (eq == 0x7FFFFFFF || eq >= scan_cluster_bias(c, cid)))
                                cid_qis[cid_off[cid] + (my_off[cid]++)] = static_cast<uint32_t>(qi);
                        }
                        if (!final_band)
                            band_r_of[static_cast<size_t>(qi)] = static_cast<uint32_t>(std::max(r0, rend));
                    }
                    for (int s = 0; s < n_stripes; ++s) my_stripes[s].clear();
                    #pragma omp barrier

                    const int ntouched = static_cast<int>(touched_cids.size());

                    #pragma omp for schedule(dynamic, 1)
                    for (int ti = 0; ti < ntouched; ++ti) {
                        const uint32_t cid = touched_cids[static_cast<size_t>(ti)];
                        const uint32_t lo  = cid_off[cid];
                        const uint32_t hi  = cid_off[cid + 1];
                        const uint32_t* qis = cid_qis.data() + lo;
                        const size_t nq_c   = static_cast<size_t>(hi - lo);
                        if (cid < scan_flat_n32_.size()) {
                            scan_part_qis(cid, scan_flat_blocks32_.data() + scan_flat_off32_[cid],
                                          scan_flat_n32_[cid], cluster_members_[cid], qis, nq_c);
                        }
                    }

                    // Stage C (parallel stripe merge) + optional finalize in one parallel loop.
                    #pragma omp for schedule(dynamic, 1)
                    for (int s = 0; s < n_stripes; ++s) {
                        for (int t = 0; t < team_nt; ++t) {
                            auto& src = thread_surv[static_cast<size_t>(t) * nt + s];
                            for (const auto& kv : src)
                                ctxs[kv.first].scan_acc.push_back(kv.second);
                            src.clear();
                        }
                        const int q_lo = s * B;
                        const int q_hi = std::min(w, (s + 1) * B);
                        auto emit_final_q = [&](int qi, SearchContext& c) {
                            const size_t gq = static_cast<size_t>(base + qi);
                            if (out_vecs) {
                                (*out_vecs)[gq] = scanTierFinalize(params, c);
                            } else {
                                scanTierFinalizeFlat(params, c, out_ids + gq * k_out,
                                                     out_dists ? (out_dists + gq * k_out) : nullptr);
                            }
                        };
                        for (int qi = q_lo; qi < q_hi; ++qi) {
                            SearchContext& c = ctxs[static_cast<size_t>(qi)];
                            if (final_band) {
                                emit_final_q(qi, c);
                            } else if (cap > 0 && static_cast<int>(c.scan_acc.size()) >= cap) {
                                std::nth_element(c.scan_acc.begin(), c.scan_acc.begin() + (cap - 1), c.scan_acc.end());
                                c.scan_acc.resize(static_cast<size_t>(cap));
                                const int32_t neps = static_cast<int32_t>(c.scan_acc[static_cast<size_t>(cap - 1)] >> 32);
                                c.scan_eps_q32 = eps_stage[static_cast<size_t>(qi)] = neps;
                            }
                        }
                    }
                } else {
                    if (final_band) {
                        #pragma omp for schedule(dynamic, 8)
                        for (int qi = 0; qi < w; ++qi) {
                            const size_t gq = static_cast<size_t>(base + qi);
                            if (out_vecs) {
                                (*out_vecs)[gq] = scanTierFinalize(params, ctxs[static_cast<size_t>(qi)]);
                            } else {
                                scanTierFinalizeFlat(params, ctxs[static_cast<size_t>(qi)],
                                                     out_ids + gq * k_out,
                                                     out_dists ? (out_dists + gq * k_out) : nullptr);
                            }
                        }
                    }
                }
            }
        }
    }
#else
    SearchContext ctx;
    for (int qi = 0; qi < nq; ++qi) {
        const auto qp = query_at(qi);
        std::vector<float> qtmp(qp.first, qp.first + qp.second);
        auto res = searchScanTier(qtmp, params, ctx);
        if (out_vecs) {
            (*out_vecs)[static_cast<size_t>(qi)] = std::move(res);
        } else {
            uint32_t* di = out_ids   + static_cast<size_t>(qi) * k_out;
            float*    dd = out_dists ? (out_dists + static_cast<size_t>(qi) * k_out) : nullptr;
            const size_t got = std::min(k_out, res.size());
            for (size_t i = 0; i < got; ++i) {
                di[i] = res[i].id;
                if (dd) dd[i] = res[i].distance;
            }
            for (size_t i = got; i < k_out; ++i) {
                di[i] = UINT32_MAX;
                if (dd) dd[i] = std::numeric_limits<float>::max();
            }
        }
    }
#endif
}

} // namespace ArcFlare
