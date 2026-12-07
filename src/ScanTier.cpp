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
// cluster_local_blocks_ (and SOAR secondary) build, extracted from search() so that
// either the beam path or scan_tier can trigger it via the shared once_flag. Keeping
// it here confines all A3 code to this file (search() only gains a 3-line dispatch).

#include "arcflare/Index.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/VectorRecord.hpp"
#include "arcflare/KMeansCentering.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>
#include <atomic>
#include <memory>
#ifdef _OPENMP
#  include <omp.h>
#endif
#if defined(AF_PROFILE)
#  include <chrono>
#endif
#if defined(__AVX512F__) || defined(__AVX2__)
#  include <immintrin.h>
#endif
#ifdef __linux__
#  include <fstream>
#  include <pthread.h>
#  include <sched.h>
#endif

namespace ArcFlare {

// One-time build of the inverted cluster tables. Identical semantics to the block that
// previously lived inline in search(); both entry points now call this so the tables
// are built exactly once regardless of which search mode runs first.
void ArcFlareIndex::ensureClusterTables() const {
    const size_t N = graph_->size();
    std::call_once(*cluster_members_once_, [this, N]() {
        const uint32_t K = kmeans_->num_clusters();
        const int Dim    = prop_.dimension;

        cluster_members_.resize(K);
        for (size_t i = 0; i < N; ++i) {
            if (graph_->isTombstone(static_cast<uint32_t>(i))) continue;
            uint32_t cid = graph_->getRecordConstView(static_cast<uint32_t>(i)).centroid_id();
            if (cid < K)
                cluster_members_[cid].push_back(static_cast<uint32_t>(i));
        }
        // Sort each cluster's member list by L2 distance to the cluster centroid
        // (nearest first) so that cap_cluster_members prefix sampling is high-quality.
        if (!raw_flat_.empty()) {
            const size_t Dsz = static_cast<size_t>(Dim);
            for (uint32_t c = 0; c < K; ++c) {
                auto& mbrs = cluster_members_[c];
                if (mbrs.size() <= 1) continue;
                const float* cc = kmeans_->centroid(c);
                // Pre-compute distances to avoid repeated fp16→float conversion in sort.
                std::vector<std::pair<float, uint32_t>> dv;
                dv.reserve(mbrs.size());
                for (uint32_t id : mbrs) {
                    const uint16_t* h = raw_flat_.data() + static_cast<size_t>(id) * Dsz;
                    float dist = 0.f;
                    for (size_t d = 0; d < Dsz; ++d) {
                        float v = fp16_to_float(h[d]) - cc[d];
                        dist += v * v;
                    }
                    dv.push_back({dist, id});
                }
                std::sort(dv.begin(), dv.end());
                for (size_t j = 0; j < mbrs.size(); ++j)
                    mbrs[j] = dv[j].second;
            }
        }

        // Store ALL pairwise centroid distances so any n_probe value works correctly.
        // With K=256, this uses 256*255*4 ≈ 262KB — trivially small.
        const int CLUSTER_NBRS = static_cast<int>(K) - 1;
        cluster_neighbors_.resize(K);
        using CD = std::pair<float, uint32_t>;
        std::vector<CD> dists;
        dists.reserve(K);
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

        kmeans_->buildCoarseQuantizer();

        // Build cluster-local packed blocks for batch vpshufb seeding.
        // Packs routing_pq_codes_ into gpq4_pack_block layout per cluster so the
        // seeding loop can score 16 nodes per vpshufb pass instead of one at a time.
        if (has_routing_pq_ && !routing_pq_codes_.empty()) {
            const int M_rpq = routingPQM();
            const int blk_bytes = ((M_rpq + 1) / 2) * 16;
            cluster_local_blocks_.resize(K);
            // Stack buffer: 16 nodes × up to 128 subspaces = 2048 bytes
            uint8_t tmp[16 * 128];
            for (uint32_t c = 0; c < K; ++c) {
                const auto& mems = cluster_members_[c];
                const int n = static_cast<int>(mems.size());
                const int n_blocks = (n + 15) / 16;
                cluster_local_blocks_[c].assign(
                    static_cast<size_t>(n_blocks) * blk_bytes, 0);
                uint8_t* dst = cluster_local_blocks_[c].data();
                for (int b = 0; b < n_blocks; ++b, dst += blk_bytes) {
                    const int cnt = std::min(16, n - b * 16);
                    for (int i = 0; i < cnt; ++i) {
                        const uint32_t id = mems[static_cast<size_t>(b * 16 + i)];
                        std::memcpy(tmp + i * M_rpq,
                                    routing_pq_codes_.data() + (size_t)id * M_rpq,
                                    M_rpq);
                    }
                    gpq4_pack_block(tmp, M_rpq, cnt, dst);
                }
            }
        }
        // SOAR: build reverse index secondary_cluster_members_[cid_s] = {ep list}
        // and packed blocks for fast batch seeding of boundary vectors.
        if (has_soar_ && secondary_cid_.size() >= N && !secondary_cid_.empty()) {
            secondary_cluster_members_.assign(K, {});
            for (size_t i = 0; i < N; ++i) {
                if (graph_->isTombstone(static_cast<uint32_t>(i))) continue;
                uint32_t cid_s = secondary_cid_[i];
                if (cid_s < K) secondary_cluster_members_[cid_s].push_back(static_cast<uint32_t>(i));
            }
            if (!routing_pq_codes_.empty()) {
                const int M_rpq2 = routingPQM();
                const int D_sub2 = routingPQDSub();
                const int Draw   = prop_.dimension;
                const int rpq_dim2 = M_rpq2 * D_sub2;
                const bool do_res = rpq_residual_ && !rpq_raw_centroids_.empty() &&
                                    rpq_raw_centroids_.size() >= static_cast<size_t>(K) * rpq_dim2;
                const int blk_bytes2 = ((M_rpq2 + 1) / 2) * 16;
                cluster_secondary_local_blocks_.resize(K);
                std::vector<uint8_t> tmp2(static_cast<size_t>(16) * M_rpq2);
                std::vector<float> res_buf(do_res ? static_cast<size_t>(rpq_dim2) : 0, 0.f);
                for (uint32_t c = 0; c < K; ++c) {
                    const auto& smems = secondary_cluster_members_[c];
                    const int ns = static_cast<int>(smems.size());
                    const int ns_blocks = (ns + 15) / 16;
                    cluster_secondary_local_blocks_[c].assign(
                        static_cast<size_t>(ns_blocks) * blk_bytes2, 0);
                    const float* cc_res = do_res ? (rpq_raw_centroids_.data() + static_cast<size_t>(c) * rpq_dim2) : nullptr;
                    uint8_t* dst2 = cluster_secondary_local_blocks_[c].data();
                    for (int b = 0; b < ns_blocks; ++b, dst2 += blk_bytes2) {
                        const int cnt2 = std::min(16, ns - b * 16);
                        for (int i = 0; i < cnt2; ++i) {
                            const uint32_t id = smems[static_cast<size_t>(b * 16 + i)];
                            if (do_res) {
                                const uint16_t* h = raw_flat_.data() + static_cast<size_t>(id) * Draw;
                                std::fill(res_buf.begin(), res_buf.end(), 0.f);
                                const int dlim = std::min(Draw, rpq_dim2);
                                for (int d = 0; d < dlim; ++d) res_buf[d] = fp16_to_float(h[d]);
                                for (int d = 0; d < rpq_dim2; ++d) res_buf[d] -= cc_res[d];
                                for (int s = 0; s < M_rpq2; ++s) {
                                    float rnsq = 0.f;
                                    tmp2[static_cast<size_t>(i) * M_rpq2 + s] = gpq4_encode_sub(
                                        res_buf.data() + static_cast<size_t>(s) * D_sub2,
                                        routing_pq_codebook_.data() + static_cast<size_t>(s) * ROUTING_PQ_K * D_sub2,
                                        D_sub2, rnsq);
                                }
                            } else {
                                std::memcpy(tmp2.data() + static_cast<size_t>(i) * M_rpq2,
                                            routing_pq_codes_.data() + (size_t)id * M_rpq2,
                                            M_rpq2);
                            }
                        }
                        gpq4_pack_block(tmp2.data(), M_rpq2, cnt2, dst2);
                    }
                }
                fprintf(stderr, "[ArcFlare] SOAR secondary blocks built (K=%u)\n", K);
            }
        }
        if (rpq_residual_ && !rpq_raw_centroids_.empty() &&
            rpq_raw_centroids_fp16_.size() != rpq_raw_centroids_.size()) {
            rpq_raw_centroids_fp16_.resize(rpq_raw_centroids_.size());
            for (size_t i = 0; i < rpq_raw_centroids_.size(); ++i)
                rpq_raw_centroids_fp16_[i] = float_to_fp16(rpq_raw_centroids_[i]);
            if (K > 0 && (rpq_raw_centroids_.size() % K) == 0) {
                const size_t rdim = rpq_raw_centroids_.size() / K;
                const int dpad = (static_cast<int>(rdim) + 63) & ~63;
                rpq_raw_c_dpad_ = dpad;
                rpq_raw_c_s8_.assign(static_cast<size_t>(K) * static_cast<size_t>(dpad), int8_t(0));
                rpq_raw_c_scale_.assign(K, 0.f);
                rpq_raw_c_sum128_.assign(K, 0);
                for (uint32_t c = 0; c < K; ++c) {
                    const float* src = rpq_raw_centroids_.data() + static_cast<size_t>(c) * rdim;
                    float max_a = 0.f;
                    for (size_t d = 0; d < rdim; ++d) max_a = std::max(max_a, std::fabs(src[d]));
                    if (max_a <= 1e-20f) continue;
                    const float scale = max_a / 127.0f;
                    const float inv_s = 127.0f / max_a;
                    int8_t* dst = rpq_raw_c_s8_.data() + static_cast<size_t>(c) * static_cast<size_t>(dpad);
                    int32_t sum = 0;
                    for (size_t d = 0; d < rdim; ++d) {
                        const long qv = std::lround(static_cast<double>(src[d]) * static_cast<double>(inv_s));
                        const int8_t iq = static_cast<int8_t>(std::clamp<long>(qv, -127L, 127L));
                        dst[d] = iq;
                        sum += static_cast<int32_t>(iq);
                    }
                    rpq_raw_c_scale_[c]  = scale;
                    rpq_raw_c_sum128_[c] = sum * 128;
                }
            }
        }
    });
}

// WS-A SOAR coverage: assign each live node a secondary cluster + enable has_soar_ so
// scan_tier scans a node's secondary partition too (≈2× coverage per probe). Lightweight —
// operates on the loaded index, no full buildMultiTier. See Index.hpp for the two modes.
void ArcFlareIndex::enableSoarSecondary(bool orthogonal) {
    if (!has_multi_tier_ || !kmeans_)
        throw std::runtime_error("enableSoarSecondary requires a multi-tier index");
    const size_t   N    = graph_->size();
    const int      Draw = prop_.dimension;
    const int      D    = dEff();
    const uint32_t K    = kmeans_->num_clusters();
    const float lambda = []() { const char* s = getenv("AF_SOAR_LAMBDA"); return s ? std::stof(s) : 1.5f; }();   // SOAR orthogonality amplification
    secondary_cid_.assign(N, UINT32_MAX);
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        std::vector<float> tmp(D, 0.f), xrot(D, 0.f), rhat1(D, 0.f);
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 2048)
#endif
        for (size_t i = 0; i < N; ++i) {
            if (graph_->isTombstone(static_cast<uint32_t>(i))) continue;
            const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(Draw);
            for (int d = 0; d < Draw; ++d) tmp[d] = fp16_to_float(h[d]);
            for (int d = Draw; d < D; ++d) tmp[d] = 0.f;
            srht_->apply(tmp.data(), xrot.data());
            const uint32_t cid = graph_->getRecordConstView(static_cast<uint32_t>(i)).centroid_id();
            if (!orthogonal) {
                // (a) plain 2nd-nearest centroid (spill) — coverage boost.
                secondary_cid_[i] = kmeans_->nearest_public_except(xrot.data(), cid);
                continue;
            }
            // (b) ScaNN SOAR: c2 = argmin_{c≠c1} ||x−c||² + (λ−1)·<x−c, r̂1>², r1 = x − c1.
            const float* c1 = kmeans_->centroid(cid);
            float r1n2 = 0.f;
            for (int d = 0; d < D; ++d) { float r = xrot[d] - c1[d]; rhat1[d] = r; r1n2 += r * r; }
            if (r1n2 < 1e-12f) { secondary_cid_[i] = kmeans_->nearest_public_except(xrot.data(), cid); continue; }
            const float inv = 1.f / std::sqrt(r1n2);
            for (int d = 0; d < D; ++d) rhat1[d] *= inv;
            float best = std::numeric_limits<float>::max(); uint32_t bestc = cid;
            for (uint32_t c = 0; c < K; ++c) {
                if (c == cid) continue;
                const float* cc = kmeans_->centroid(c);
                float n2 = 0.f, dot = 0.f;
                for (int d = 0; d < D; ++d) { float r2 = xrot[d] - cc[d]; n2 += r2 * r2; dot += r2 * rhat1[d]; }
                float loss = n2 + (lambda - 1.f) * dot * dot;
                if (loss < best) { best = loss; bestc = c; }
            }
            secondary_cid_[i] = bestc;
        }
    }
    has_soar_ = true;
    // Invalidate cluster tables so the next search rebuilds primary + secondary blocks.
    invalidateClusterTables();
    fprintf(stderr, "[enableSoarSecondary] N=%zu K=%u orthogonal=%d done\n",
            N, K, static_cast<int>(orthogonal));
}

#if defined(AF_PROFILE)
// Step 1/2 (scantier-partition-major-batch-impl): promoted from function-local statics to
// TU-scope so both the single-query orchestrator (searchScanTier) and the batch orchestrator
// (searchScanTierBatch) accumulate into the SAME counters -- otherwise each function's
// function-local `static` would get its own independent storage and the profile print would
// silently only reflect whichever entry point happened to be called, not the combined total.
static std::atomic<uint64_t> g_scantier_route_ns{0}, g_scantier_scan_ns{0},
                              g_scantier_rerank_ns{0}, g_scantier_calls{0},
                              g_scantier_blocks{0}, g_scantier_surv_blk{0},
                              g_scantier_surv_lanes{0}, g_scantier_evicts{0};
static void scanTierProfilePrint(uint64_t added_calls) {
    const uint64_t prev = g_scantier_calls.fetch_add(added_calls);
    const uint64_t c    = prev + added_calls;
    if (prev / 2000 == c / 2000) return;
    const double inv = 1e3 * static_cast<double>(c);
    const double dc  = static_cast<double>(c);
    fprintf(stderr,
        "[scan_tier prof] n=%llu  route=%.1fus  scan=%.1fus  rerank=%.1fus  blk=%.1f sblk=%.1f slane=%.1f ev=%.1f\n",
        (unsigned long long)c,
        static_cast<double>(g_scantier_route_ns.load()) / inv,
        static_cast<double>(g_scantier_scan_ns.load()) / inv,
        static_cast<double>(g_scantier_rerank_ns.load()) / inv,
        static_cast<double>(g_scantier_blocks.load()) / dc,
        static_cast<double>(g_scantier_surv_blk.load()) / dc,
        static_cast<double>(g_scantier_surv_lanes.load()) / dc,
        static_cast<double>(g_scantier_evicts.load()) / dc);
}
#endif

// ---------------------------------------------------------------------------
// scanTierPrepare (Step 1 refactor)
//
// Per-query setup: query normalize/pad/SRHT-rotate, centroid route (top-n_probe partitions,
// adaptive_probe_ratio trim, AF_SCANTIER_REVERSE_PROBE debug hook), dist-mode LUT16 build,
// and ctx.scored (survivor heap) reset. Identical logic to what searchScanTier() used to do
// inline before this refactor -- see git history for the pre-Step-1 monolithic version.
// ---------------------------------------------------------------------------
void ArcFlareIndex::scanTierPrepareNormRot(const float* query, int qdim,
                                            SearchContext& ctx) const {
    const int D = dEff();
    const int D_orig = qdim;
    const float* q_src = query;
    if (is_angular_) {
        const int n_copy = std::min(D_orig, D);
        ctx.q_normalized.assign(query, query + n_copy);
        float norm2 = 0.f;
        for (float x : ctx.q_normalized) norm2 += x * x;
        if (norm2 > 1e-12f) {
            float inv = 1.f / std::sqrt(norm2);
            for (float& x : ctx.q_normalized) x *= inv;
        }
        q_src = ctx.q_normalized.data();
    }
    const size_t pad_dim = std::max<size_t>(static_cast<size_t>(D),
                                            static_cast<size_t>(routingPQM()) * routingPQDSub());
    ctx.q_padded.assign(pad_dim, 0.f);
    std::copy(q_src, q_src + std::min(D_orig, D), ctx.q_padded.begin());
    ctx.q_rot.resize(static_cast<size_t>(D));
    srht_->apply(ctx.q_padded.data(), ctx.q_rot.data());
}

void ArcFlareIndex::scanTierPrepareNormRot(const std::vector<float>& query,
                                            SearchContext& ctx) const {
    scanTierPrepareNormRot(query.data(), static_cast<int>(query.size()), ctx);
}

namespace {
thread_local uint64_t tl_st2_lut_ns = 0;
thread_local uint64_t tl_st2_cip_ns = 0;
} // namespace

void ArcFlareIndex::scanTierPreparePostRoute(const SearchParameters& params,
                                              SearchContext& ctx) const {
    static const int scan_timing_lvl = []() -> int {
        const char* s = getenv("AF_SCAN_TIMING");
        return s ? atoi(s) : 0;
    }();
    const float* q_ptr = ctx.q_padded.data();
    auto& probe_clusters = ctx.probe_clusters;

    // Debug hook: reverse centroid probe order for order-independence testing.
    if (getenv("AF_SCANTIER_REVERSE_PROBE"))
        std::reverse(probe_clusters.begin(), probe_clusters.end());

    // --- dist-mode LUT16 (or negated-IP LUT for Angular / MIPS) ----------------
    const auto tp_lut = (scan_timing_lvl >= 2) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const int M_rpq_lut = routingPQM();
    ctx.batch_ip.resize(static_cast<size_t>(M_rpq_lut) * ROUTING_PQ_K);
    const bool use_neg_ip_lut = is_angular_ || is_inner_product_;
    static const int scan_qbits_cfg = []() -> int {
        const char* s = getenv("AF_SCAN_QBITS");
        return s ? atoi(s) : -1;
    }();
    const int effective_qbits = (scan_qbits_cfg >= 0) ? scan_qbits_cfg : (rpq_residual_ ? 5 : 6);
    int max_q = 63;
#if defined(__AVX2__)
    if      (effective_qbits == 8 && M_rpq_lut <= 128)  max_q = 255;
    else if (effective_qbits == 7 && M_rpq_lut <= 258)  max_q = 127;
    else if (effective_qbits == 4 || M_rpq_lut > 1057)  max_q = 15;
    else if (effective_qbits == 5 || M_rpq_lut > 520)   max_q = 31;
    else                                                max_q = 63;
#else
    max_q = 255;
#endif
    (void)buildGlobalLUT16FromPrepared(
        q_ptr, ctx.q_rot.data(), ctx.batch_lut, ctx, ctx.batch_ip.data(),
        /*dist_lut=*/!use_neg_ip_lut, /*negate_ip=*/use_neg_ip_lut, max_q);
    if (scan_timing_lvl >= 2) {
        tl_st2_lut_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tp_lut).count());
    }

    // Non-negative cluster centroid bias in quantized LUT units when Residual-PQ is active.
    // Only populate entries for probed clusters; callers never query non-probed cids.
    const auto tp_cip = (scan_timing_lvl >= 2) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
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
            static const int env_bias_sq8 = []() -> int {
                const char* s = std::getenv("AF_SCAN_BIAS_SQ8");
                return s ? std::atoi(s) : 1;
            }();
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
            const bool use_bias_sq8 = (env_bias_sq8 != 0) && rpq_raw_c_dpad_ > 0 &&
                                      static_cast<size_t>(rpq_raw_c_dpad_) >= rpq_dim &&
                                      rpq_raw_c_s8_.size() == K_res * static_cast<size_t>(rpq_raw_c_dpad_);
#else
            const bool use_bias_sq8 = (env_bias_sq8 == 2) && rpq_raw_c_dpad_ > 0 &&
                                      static_cast<size_t>(rpq_raw_c_dpad_) >= rpq_dim &&
                                      rpq_raw_c_s8_.size() == K_res * static_cast<size_t>(rpq_raw_c_dpad_);
#endif
            if (use_bias_sq8) {
                const int dpad = rpq_raw_c_dpad_;
                const int rpq_d_int = static_cast<int>(rpq_dim);
                static thread_local std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> tl_qu8;
                if (static_cast<int>(tl_qu8.size()) < dpad) tl_qu8.resize(static_cast<size_t>(dpad), uint8_t(0));
                std::memset(tl_qu8.data(), 0, static_cast<size_t>(dpad));
                float q_max_a = 0.f;
                int qd = 0;
#if defined(__AVX512F__)
                const __m512 vabs_mask5 = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
                __m512 vmax5 = _mm512_setzero_ps();
                for (; qd + 16 <= rpq_d_int; qd += 16)
                    vmax5 = _mm512_max_ps(vmax5, _mm512_and_ps(_mm512_loadu_ps(q_ptr + qd), vabs_mask5));
                q_max_a = _mm512_reduce_max_ps(vmax5);
#elif defined(__AVX2__)
                const __m256 vabs_mask8 = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
                __m256 vmax8 = _mm256_setzero_ps();
                for (; qd + 8 <= rpq_d_int; qd += 8)
                    vmax8 = _mm256_max_ps(vmax8, _mm256_and_ps(_mm256_loadu_ps(q_ptr + qd), vabs_mask8));
                alignas(32) float amax8[8];
                _mm256_store_ps(amax8, vmax8);
                for (int j = 0; j < 8; ++j) q_max_a = std::max(q_max_a, amax8[j]);
#endif
                for (; qd < rpq_d_int; ++qd) q_max_a = std::max(q_max_a, std::fabs(q_ptr[qd]));
                const float q_step = (q_max_a > 1e-20f) ? (q_max_a / 127.0f) : 0.f;
                const float inv_qs = (q_step > 0.f) ? (127.0f / q_max_a) : 0.f;
                int qq = 0;
#if defined(__AVX512F__)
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
                    const __m256i p16 = _mm256_packus_epi32(qc, qc);
                    const __m128i lo16 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
                    uint64_t packed8;
                    const uint32_t w0 = static_cast<uint32_t>(_mm_cvtsi128_si32(lo16));
                    const uint32_t w1 = static_cast<uint32_t>(_mm_extract_epi32(lo16, 2));
                    packed8 = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
                    std::memcpy(tl_qu8.data() + qq, &packed8, 8);
                }
#endif
                for (; qq < rpq_d_int; ++qq) {
                    const long qv = std::lround(static_cast<double>(q_ptr[qq]) * static_cast<double>(inv_qs));
                    tl_qu8[qq] = static_cast<uint8_t>(128L + std::clamp<long>(qv, -127L, 127L));
                }
                const uint8_t* qu8 = tl_qu8.data();
                const int8_t* cs8 = rpq_raw_c_s8_.data();
                const float* csc = rpq_raw_c_scale_.data();
                const int32_t* csum = rpq_raw_c_sum128_.data();
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                auto score_one_sq8 = [&](uint32_t cid) -> float {
                    const int8_t* p0 = cs8 + static_cast<size_t>(cid) * dpad;
                    __m512i a0 = _mm512_setzero_si512();
                    for (int d = 0; d < dpad; d += 64)
                        a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(qu8 + d), _mm512_loadu_si512(p0 + d));
                    return static_cast<float>(_mm512_reduce_add_epi32(a0) - csum[cid]) * (q_step * csc[cid]);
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
                    if ((cids[0] | cids[1] | cids[2] | cids[3] | cids[4] | cids[5] | cids[6] | cids[7]) < K_res) {
                        const int8_t* p0 = cs8 + static_cast<size_t>(cids[0]) * dpad;
                        const int8_t* p1 = cs8 + static_cast<size_t>(cids[1]) * dpad;
                        const int8_t* p2 = cs8 + static_cast<size_t>(cids[2]) * dpad;
                        const int8_t* p3 = cs8 + static_cast<size_t>(cids[3]) * dpad;
                        const int8_t* p4 = cs8 + static_cast<size_t>(cids[4]) * dpad;
                        const int8_t* p5 = cs8 + static_cast<size_t>(cids[5]) * dpad;
                        const int8_t* p6 = cs8 + static_cast<size_t>(cids[6]) * dpad;
                        const int8_t* p7 = cs8 + static_cast<size_t>(cids[7]) * dpad;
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
                        alignas(16) int32_t dots[8];
                        hsum4_i32_avx512(a0, a1, a2, a3, dots);
                        hsum4_i32_avx512(a4, a5, a6, a7, dots + 4);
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
#else
                for (size_t pi = 0; pi < np_c; ++pi) {
                    const uint32_t cid = probe_clusters[pi];
                    if (cid < K_res) {
                        const int8_t* p0 = cs8 + static_cast<size_t>(cid) * dpad;
                        int32_t acc = 0;
                        for (int d = 0; d < rpq_d_int; ++d)
                            acc += static_cast<int32_t>(qu8[d]) * static_cast<int32_t>(p0[d]);
                        const float cip = static_cast<float>(acc - csum[cid]) * (q_step * csc[cid]);
                        tl_cip[pi] = cip;
                        if (cip > max_cip) max_cip = cip;
                    }
                }
#endif
            } else if (rpq_raw_centroids_fp16_.size() == K_res * rpq_dim) {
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
    if (scan_timing_lvl >= 2) {
        tl_st2_cip_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tp_cip).count());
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
    static const int route_exact_cfg = []() -> int {
        const char* s = getenv("AF_ROUTE_EXACT");
        return s ? atoi(s) : 0;
    }();
    if (K >= 256 && route_exact_cfg < 2) {
        if (pd_out || route_exact_cfg == 1)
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
// Scans partition `cid`'s primary (cluster_local_blocks_[cid]) then, if SOAR secondary tables
// exist, its secondary (cluster_secondary_local_blocks_[cid]) members, admitting survivors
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
        std::vector<uint8_t> tmp(static_cast<size_t>(32) * M_rpq);
        auto pack_list = [&](const std::vector<std::vector<uint32_t>>& lists,
                             std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& out_buf,
                             std::vector<size_t>& out_off,
                             std::vector<int>& out_n,
                             bool secondary_res) {
            const int D_sub_rpq = routingPQDSub();
            const int Draw      = prop_.dimension;
            const int rpq_dim   = M_rpq * D_sub_rpq;
            const bool do_sec_res = secondary_res && rpq_residual_ && !rpq_raw_centroids_.empty() &&
                                    rpq_raw_centroids_.size() >= static_cast<size_t>(K) * rpq_dim;
            std::vector<float> res_buf(do_sec_res ? static_cast<size_t>(rpq_dim) : 0, 0.f);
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
            for (uint32_t c = 0; c < K; ++c) {
                const auto& mems = lists[c];
                const int n = out_n[c];
                const int nb = (n + 31) / 32;
                const float* cc_res = do_sec_res ? (rpq_raw_centroids_.data() + static_cast<size_t>(c) * rpq_dim) : nullptr;
                uint8_t* dst = out_buf.data() + out_off[c];
                for (int b = 0; b < nb; ++b, dst += blk32_bytes) {
                    const int cnt = std::min(32, n - b * 32);
                    for (int i = 0; i < cnt; ++i) {
                        const uint32_t id = mems[static_cast<size_t>(b * 32 + i)];
                        if (do_sec_res) {
                            const uint16_t* h = raw_flat_.data() + static_cast<size_t>(id) * Draw;
                            std::fill(res_buf.begin(), res_buf.end(), 0.f);
                            const int dlim = std::min(Draw, rpq_dim);
                            for (int d = 0; d < dlim; ++d) res_buf[d] = fp16_to_float(h[d]);
                            for (int d = 0; d < rpq_dim; ++d) res_buf[d] -= cc_res[d];
                            for (int s = 0; s < M_rpq; ++s) {
                                float rnsq = 0.f;
                                tmp[static_cast<size_t>(i) * M_rpq + s] = gpq4_encode_sub(
                                    res_buf.data() + static_cast<size_t>(s) * D_sub_rpq,
                                    routing_pq_codebook_.data() + static_cast<size_t>(s) * ROUTING_PQ_K * D_sub_rpq,
                                    D_sub_rpq, rnsq);
                            }
                        } else {
                            std::memcpy(tmp.data() + static_cast<size_t>(i) * M_rpq,
                                        routing_pq_codes_.data() + static_cast<size_t>(id) * M_rpq,
                                        static_cast<size_t>(M_rpq));
                        }
                    }
                    gpq4_pack_block32(tmp.data(), M_rpq, cnt, dst);
                }
            }
        };
        pack_list(cluster_members_, scan_flat_blocks32_, scan_flat_off32_, scan_flat_n32_, false);
        if (has_soar_ && !secondary_cluster_members_.empty())
            pack_list(secondary_cluster_members_, scan_sec_flat_blocks32_, scan_sec_flat_off32_, scan_sec_flat_n32_, true);
    });
}

#if defined(__AVX2__)
namespace {

inline int16_t scan_local_eps16(int32_t eps_q32, int32_t bias) {
    if (eps_q32 == 0x7FFFFFFF) return 32767;
    const int32_t d = eps_q32 - bias;
    return (d < 0) ? int16_t(-1) : static_cast<int16_t>(std::min<int32_t>(d, 32767));
}

inline int32_t scan_cluster_bias(const SearchContext& ctx, uint32_t cid) {
    return (cid < ctx.scan_cid_bias.size()) ? ctx.scan_cid_bias[cid] : 0;
}

inline int resolve_scan_pf_mode(bool in_batch = false) {
    static const int env_mode = []() -> int {
        const char* s = getenv("AF_SCAN_PF_MODE");
        return s ? atoi(s) : -1;
    }();
    if (env_mode >= 0) return env_mode;
    return in_batch ? 0 : 2;
}

#ifdef __linux__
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

inline void prefetch_blk32(const uint8_t* pf, int blk32_bytes, int pf_mode) {
    if (pf_mode == 1) {
        __builtin_prefetch(pf, 0, 1);
        if (blk32_bytes > 256) __builtin_prefetch(pf + 256, 0, 1);
    } else if (pf_mode >= 2) {
        for (int po = 0; po < blk32_bytes; po += 64)
            __builtin_prefetch(pf + po, 0, 1);
    }
}

template <class Fn>
inline void dispatch_qchunk(int q_max, Fn&& fn) {
    if      (q_max <= 15)  fn(std::integral_constant<int, 16>{});
    else if (q_max <= 31)  fn(std::integral_constant<int, 8>{});
    else if (q_max <= 63)  fn(std::integral_constant<int, 4>{});
    else if (q_max <= 127) fn(std::integral_constant<int, 2>{});
    else                   fn(std::integral_constant<int, 1>{});
}

inline void scan_emit_block_surv(std::vector<uint64_t>& acc_buf, int32_t& eps_q32, int32_t bias,
                                 int cap, uint32_t surv32, const __m256i alo, const __m256i ahi,
                                 const uint32_t* mp, uint16_t* accbuf32) {
    if (!surv32) return;
#if defined(AF_PROFILE)
    g_scantier_surv_blk.fetch_add(1, std::memory_order_relaxed);
    g_scantier_surv_lanes.fetch_add((uint64_t)__builtin_popcount(surv32), std::memory_order_relaxed);
#endif
    _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf32),      alo);
    _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf32 + 16), ahi);
    const uint32_t ubias = static_cast<uint32_t>(bias);
    while (surv32) {
        const int n = __builtin_ctz(surv32);
        surv32 &= surv32 - 1;
        const uint32_t score = static_cast<uint32_t>(accbuf32[n]) + ubias;
        acc_buf.push_back((static_cast<uint64_t>(score) << 32) | static_cast<uint64_t>(mp[n]));
    }
    if ((eps_q32 == 0x7FFFFFFF && static_cast<int>(acc_buf.size()) >= cap) ||
        static_cast<int>(acc_buf.size()) >= cap * 2) {
#if defined(AF_PROFILE)
        if (static_cast<int>(acc_buf.size()) > cap)
            g_scantier_evicts.fetch_add((uint64_t)(acc_buf.size() - static_cast<size_t>(cap)),
                                        std::memory_order_relaxed);
#endif
        std::nth_element(acc_buf.begin(), acc_buf.begin() + (cap - 1), acc_buf.end());
        acc_buf.resize(static_cast<size_t>(cap));
        eps_q32 = static_cast<int32_t>(acc_buf[static_cast<size_t>(cap - 1)] >> 32);
    }
}

} // namespace
#endif

void ArcFlareIndex::scanTierScanPartition(uint32_t cid, const SearchParameters& params,
                                           SearchContext& ctx) const {
    scanTierScanPartitionImpl(cid, params, ctx, resolve_scan_pf_mode(false));
}

void ArcFlareIndex::scanTierScanPartitionImpl(uint32_t cid, const SearchParameters& params,
                                               SearchContext& ctx, int pf_mode) const {
    if (cid >= cluster_local_blocks_.size()) return;
    const int cap = params.scan_reorder;
    if (cap <= 0) return;
    const RoutingPQLUT& lut = ctx.batch_lut;
    assert(lut.scale > 0.f);   // gpq4_build_lut guarantees scale = max(range/255, 1) > 0

    const int M_rpq     = routingPQM();
    const int PF_DIST = af_resolve_pfah(params.scan_pf_dist, prefetch_tune_.scan_pf_dist,
                                        prefetch_tune_.active, 12);

#if defined(__AVX2__)
    if (cid < scan_flat_n32_.size()) {
        const int32_t bias = scan_cluster_bias(ctx, cid);
        int32_t eps_q32 = ctx.scan_eps_q32;
        if (eps_q32 != 0x7FFFFFFF && eps_q32 < bias) return;

        const int blk32_bytes = ((M_rpq + 1) / 2) * 32;
        const int pf32_dist   = std::max(2, PF_DIST / 3);
        alignas(32) uint16_t accbuf32[32];
        auto& acc_buf = ctx.scan_acc;
        auto valid32_of = [](int cnt) -> uint32_t {
            return (cnt >= 32) ? 0xFFFFFFFFu : ((1u << cnt) - 1u);
        };
        auto scan_flat = [&](const uint8_t* base, int total, const std::vector<uint32_t>& members) {
            if (total <= 0) return;
            if (eps_q32 != 0x7FFFFFFF && eps_q32 < bias) return;
            const int n_blocks32  = (total + 31) / 32;
            const uint32_t* mbase = members.data();

            auto run_loop = [&](auto qtag) {
                constexpr int QC = decltype(qtag)::value;
#if defined(AF_PROFILE)
                g_scantier_blocks.fetch_add((uint64_t)n_blocks32, std::memory_order_relaxed);
#endif
                __m256i a0_lo, a0_hi, a1_lo, a1_hi;
                int b = 0;
#if defined(__AVX512BW__)
                __m256i a2_lo, a2_hi, a3_lo, a3_hi;
                for (; b + 3 < n_blocks32; b += 4) {
                    const int16_t eps16 = scan_local_eps16(eps_q32, bias);
                    if (eps16 < 0) break;
                    if (pf_mode > 0 && b + pf32_dist + 3 < n_blocks32) {
                        for (int j = 0; j < 4; ++j) {
                            prefetch_blk32(base + static_cast<size_t>(b + pf32_dist + j) * blk32_bytes,
                                           blk32_bytes, pf_mode);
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
                    if (pf_mode > 0 && b + pf32_dist + 1 < n_blocks32) {
                        const uint8_t* pf0 = base + static_cast<size_t>(b + pf32_dist)     * blk32_bytes;
                        const uint8_t* pf1 = base + static_cast<size_t>(b + pf32_dist + 1) * blk32_bytes;
                        prefetch_blk32(pf0, blk32_bytes, pf_mode);
                        prefetch_blk32(pf1, blk32_bytes, pf_mode);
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
        if (!scan_sec_flat_n32_.empty() && cid < scan_sec_flat_n32_.size())
            scan_flat(scan_sec_flat_blocks32_.data() + scan_sec_flat_off32_[cid],
                      scan_sec_flat_n32_[cid], secondary_cluster_members_[cid]);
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
        if (!cluster_secondary_local_blocks_.empty() && cid < cluster_secondary_local_blocks_.size())
            scan_one(cluster_secondary_local_blocks_[cid], secondary_cluster_members_[cid]);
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
        const int PF_DIST = af_resolve_pfah(params.scan_pf_dist, prefetch_tune_.scan_pf_dist,
                                            prefetch_tune_.active, 12);
        const int blk32_bytes = ((M_rpq + 1) / 2) * 32;
        const int pf32_dist   = std::max(2, PF_DIST / 3);
        alignas(32) uint16_t accbuf32[32];
        auto valid32_of = [](int cnt) -> uint32_t {
            return (cnt >= 32) ? 0xFFFFFFFFu : ((1u << cnt) - 1u);
        };
        auto scan_flat_2q = [&](const uint8_t* base, int total, const std::vector<uint32_t>& members) {
            if (total <= 0) return;
            const int n_blocks32  = (total + 31) / 32;
            const uint32_t* mbase = members.data();
            auto run_loop = [&](auto qtag) {
                constexpr int QC = decltype(qtag)::value;
#if defined(AF_PROFILE)
                g_scantier_blocks.fetch_add((uint64_t)n_blocks32 * 2u, std::memory_order_relaxed);
#endif
                const int pf_mode = resolve_scan_pf_mode(false);
                __m256i a0_lo, a0_hi, a1_lo, a1_hi;
                for (int b = 0; b < n_blocks32; ++b) {
                    const int16_t e0 = scan_local_eps16(eps0, b0);
                    const int16_t e1 = scan_local_eps16(eps1, b1);
                    if (e0 < 0 && e1 < 0) break;
                    if (pf_mode > 0 && b + pf32_dist < n_blocks32) {
                        prefetch_blk32(base + static_cast<size_t>(b + pf32_dist) * blk32_bytes,
                                       blk32_bytes, pf_mode);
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
        if (!scan_sec_flat_n32_.empty() && cid < scan_sec_flat_n32_.size())
            scan_flat_2q(scan_sec_flat_blocks32_.data() + scan_sec_flat_off32_[cid],
                         scan_sec_flat_n32_[cid], secondary_cluster_members_[cid]);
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
        const int PF_DIST = af_resolve_pfah(params.scan_pf_dist, prefetch_tune_.scan_pf_dist,
                                            prefetch_tune_.active, 12);
        const int blk32_bytes = ((M_rpq + 1) / 2) * 32;
        const int pf32_dist   = std::max(2, PF_DIST / 3);
        alignas(32) uint16_t accbuf32[32];
        auto valid32_of = [](int cnt) -> uint32_t {
            return (cnt >= 32) ? 0xFFFFFFFFu : ((1u << cnt) - 1u);
        };
        auto scan_flat_4q = [&](const uint8_t* base, int total, const std::vector<uint32_t>& members) {
            if (total <= 0) return;
            const int n_blocks32  = (total + 31) / 32;
            const uint32_t* mbase = members.data();
            auto run_loop = [&](auto qtag) {
                constexpr int QC = decltype(qtag)::value;
#if defined(AF_PROFILE)
                g_scantier_blocks.fetch_add((uint64_t)n_blocks32 * 4u, std::memory_order_relaxed);
#endif
                const int pf_mode = resolve_scan_pf_mode();
                __m256i a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi;
                for (int b = 0; b < n_blocks32; ++b) {
                    const int16_t e0 = scan_local_eps16(eps0, b0);
                    const int16_t e1 = scan_local_eps16(eps1, b1);
                    const int16_t e2 = scan_local_eps16(eps2, b2);
                    const int16_t e3 = scan_local_eps16(eps3, b3);
                    if (e0 < 0 && e1 < 0 && e2 < 0 && e3 < 0) break;
                    if (pf_mode > 0 && b + pf32_dist < n_blocks32) {
                        prefetch_blk32(base + static_cast<size_t>(b + pf32_dist) * blk32_bytes,
                                       blk32_bytes, pf_mode);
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
        if (!scan_sec_flat_n32_.empty() && cid < scan_sec_flat_n32_.size())
            scan_flat_4q(scan_sec_flat_blocks32_.data() + scan_sec_flat_off32_[cid],
                         scan_sec_flat_n32_[cid], secondary_cluster_members_[cid]);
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
    static const bool scan_corr_on = (getenv("AF_SCAN_CORR") != nullptr);
    if (!ctx.scan_acc.empty()) {
        const int cap = params.scan_reorder;
        if (cap > 0 && static_cast<int>(ctx.scan_acc.size()) > cap) {
            std::nth_element(ctx.scan_acc.begin(), ctx.scan_acc.begin() + (cap - 1), ctx.scan_acc.end());
            ctx.scan_acc.resize(static_cast<size_t>(cap));
        }
        const size_t nacc = ctx.scan_acc.size();
        heap.resize(nacc);
        if (scan_corr_on) {
            const float lscale = ctx.batch_lut.scale;
            const float ltoff  = ctx.batch_lut.total_offset;
            for (size_t i = 0; i < nacc; ++i) {
                const uint64_t kv = ctx.scan_acc[i];
                heap[i] = SeedScore{
                    static_cast<float>(kv >> 32) * lscale + ltoff,
                    static_cast<uint32_t>(kv & 0xFFFFFFFFu)
                };
            }
        } else {
            for (size_t i = 0; i < nacc; ++i) {
                heap[i] = SeedScore{0.f, static_cast<uint32_t>(ctx.scan_acc[i] & 0xFFFFFFFFu)};
            }
        }
        ctx.scan_acc.clear();
    }

    // Filter-quality diagnostic (env-gated, zero overhead when unset): with a large
    // scan_reorder the heap holds ~all scanned candidates, so this reports whether the
    // approx (dist-LUT) ranking correlates with true distance — mean exact L2² of the
    // 100 smallest-approx vs 100 largest-approx candidates. Used for A1/A2 attribution.
    if (scan_corr_on) {
        static int corr_calls = 0;
        if (corr_calls < 1 && heap.size() > 200) {
            ++corr_calls;
            std::vector<SeedScore> s(heap.begin(), heap.end());
            std::sort(s.begin(), s.end(), [](const SeedScore& a, const SeedScore& b){ return a.score < b.score; });
            double amean = 0, avar = 0;
            for (auto& e : s) amean += e.score; amean /= s.size();
            for (auto& e : s) avar += (e.score - amean) * (e.score - amean); avar /= s.size();
            auto ex = [&](const SeedScore& e){
                const uint16_t* v = raw_flat_.data() + (size_t)e.id * Draw;
                if (is_inner_product_) return -ip_f32_fp16(q_ptr, v, Draw);
                if (is_angular_) return std::max(0.f, 2.0f - 2.0f * ip_f32_fp16(q_ptr, v, Draw));
                return l2_sq_f32_fp16(q_ptr, v, Draw);
            };
            const int W = std::min<int>(100, (int)s.size());
            double near_ex = 0, far_ex = 0;
            for (int i = 0; i < W; ++i) { near_ex += ex(s[i]); far_ex += ex(s[s.size()-1-i]); }
            fprintf(stderr, "[scancorr] scanned=%zu approx[min=%.4f max=%.4f mean=%.4f std=%.4f]  "
                    "mean_exactL2: nearest100=%.4f farthest100=%.4f\n",
                    s.size(), s.front().score, s.back().score, amean, std::sqrt(avar),
                    near_ex / W, far_ex / W);
        }
    }

    // Deduplicate SOAR duplicates BEFORE fp16 rerank only when secondary partitions exist.
    const bool have_secondary = !secondary_cluster_members_.empty() || !cluster_secondary_local_blocks_.empty();
    if (have_secondary) {
        std::sort(heap.begin(), heap.end(),
                  [](const SeedScore& a, const SeedScore& b) { return a.id < b.id; });
        heap.erase(std::unique(heap.begin(), heap.end(),
                       [](const SeedScore& a, const SeedScore& b) { return a.id == b.id; }),
                   heap.end());
    }

    // --- fp16 exact rerank of the <=cap survivors (SEED_PFAH prefetch, 8x batches) -
    const size_t ns = heap.size();
    if (ns == 0) return 0;
    const bool use_ip_rerank = is_inner_product_ || is_angular_;
    const uint32_t max_valid_id = (Draw > 0) ? static_cast<uint32_t>(raw_flat_.size() / static_cast<size_t>(Draw)) : 0u;
    const uint16_t* raw_ptr = raw_flat_.data();
    {
        static const int fin_pfah_cfg = []() -> int {
            const char* s = getenv("AF_SCAN_FIN_PFAH");
            return s ? std::max(0, atoi(s)) : 12;
        }();
        const int SEED_PFAH = af_resolve_pfah(params.seed_pfah, prefetch_tune_.seed_pfah,
                                              prefetch_tune_.active, fin_pfah_cfg);
        const int n_cl_s = (Draw * 2 + 63) / 64;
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
        for (int pf = 0; pf < SEED_PFAH; ++pf) pf_seed(pf);
        size_t ni = 0;
        float bd[8];
        for (; ni + 8 <= ns; ni += 8) {
            for (int kk = 0; kk < 8; ++kk) pf_seed(ni + SEED_PFAH + kk);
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
            for (int kk = 0; kk < 4; ++kk) pf_seed(ni + SEED_PFAH + kk);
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

std::vector<SearchResult> ArcFlareIndex::scanTierFinalize(const SearchParameters& params,
                                                            SearchContext& ctx) const {
    const size_t outn = scanTierFinalizeImpl(params, ctx);
    std::vector<SearchResult> out;
    out.reserve(outn);
    const auto& heap = ctx.scored;
    for (size_t i = 0; i < outn; ++i) {
        uint32_t id = heap[i].id;
        const float sq = is_angular_ ? std::max(0.f, 2.0f + 2.0f * heap[i].score) : heap[i].score;
        if (!id_to_external_.empty() && id < id_to_external_.size()) id = id_to_external_[id];
        out.push_back({id, is_inner_product_ ? sq : std::sqrt(std::max(0.f, sq)), sq});
    }
    return out;
}

void ArcFlareIndex::scanTierFinalizeFlat(const SearchParameters& params,
                                         SearchContext& ctx,
                                         uint32_t* out_ids,
                                         float* out_dists) const {
    const size_t k_out = static_cast<size_t>(params.k > 0 ? params.k : 10);
    const size_t outn = scanTierFinalizeImpl(params, ctx);
    const auto& heap = ctx.scored;
    const size_t got = std::min(k_out, outn);
    for (size_t i = 0; i < got; ++i) {
        uint32_t id = heap[i].id;
        const float sq = is_angular_ ? std::max(0.f, 2.0f + 2.0f * heap[i].score) : heap[i].score;
        if (!id_to_external_.empty() && id < id_to_external_.size()) id = id_to_external_[id];
        out_ids[i] = id;
        out_dists[i] = is_inner_product_ ? sq : std::sqrt(std::max(0.f, sq));
    }
    for (size_t i = got; i < k_out; ++i) {
        out_ids[i] = UINT32_MAX;
        out_dists[i] = std::numeric_limits<float>::max();
    }
}

// ---------------------------------------------------------------------------
// searchScanTier (Step 1 refactor: now a thin composition of the three functions above)
// ---------------------------------------------------------------------------
std::vector<SearchResult> ArcFlareIndex::searchScanTier(
        const std::vector<float>& query,
        const SearchParameters& params,
        SearchContext& ctx) const {
#if defined(AF_PROFILE)
    auto _clk = std::chrono::steady_clock::now();
    auto _lap = [&_clk]() -> uint64_t {
        auto n = std::chrono::steady_clock::now();
        uint64_t d = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(n - _clk).count();
        _clk = n; return d;
    };
#endif

    ensureClusterTables();
    if (!kmeans_ || cluster_local_blocks_.empty()) return {};
#if defined(__AVX2__)
    ensureScanBlocks32();
#endif

    scanTierPrepare(query, params, ctx);
#if defined(AF_PROFILE)
    g_scantier_route_ns += _lap();
#endif

    const size_t np_sz = ctx.probe_clusters.size();
    for (size_t pi = 0; pi < np_sz; ++pi) {
#if defined(__AVX2__)
        if (pi + 1 < np_sz) {
            const uint32_t nxt = ctx.probe_clusters[pi + 1];
            if (nxt < scan_flat_off32_.size() && scan_flat_n32_[nxt] > 0) {
                const uint8_t* pfn = scan_flat_blocks32_.data() + scan_flat_off32_[nxt];
                __builtin_prefetch(pfn, 0, 1);
                __builtin_prefetch(pfn + 64, 0, 1);
                __builtin_prefetch(pfn + 128, 0, 1);
                __builtin_prefetch(pfn + 192, 0, 1);
            }
        }
#endif
        scanTierScanPartition(ctx.probe_clusters[pi], params, ctx);
    }
#if defined(AF_PROFILE)
    g_scantier_scan_ns += _lap();
#endif

    auto out = scanTierFinalize(params, ctx);
#if defined(AF_PROFILE)
    g_scantier_rerank_ns += _lap();
    scanTierProfilePrint(1);
#endif
    return out;
}

// ---------------------------------------------------------------------------
// searchScanTierBatch (Step 2: partition-major batch scan)
//
// Reorders the (query, partition) work of a chunk so each touched partition is scanned once
// per probing query, consecutively, instead of interleaved by query -- this warms the
// cluster_local_blocks_[cid]/cluster_secondary_local_blocks_[cid] cache lines once per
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
#if defined(AF_PROFILE)
    auto _clk = std::chrono::steady_clock::now();
    auto _lap = [&_clk]() -> uint64_t {
        auto n = std::chrono::steady_clock::now();
        uint64_t d = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(n - _clk).count();
        _clk = n; return d;
    };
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
    thread_local std::vector<float>                 t_qvec;
    static constexpr uint16_t kUntouched = 0xFFFFu;
    if (t_min_rank.size() < K) { t_min_rank.assign(K, kUntouched); t_qis_for_cid.resize(K); }
    t_touched.clear();
    t_qvec.resize(static_cast<size_t>(Draw));

    // Phase 1: prepare every query (route + LUT16 build), recording which partitions each
    // query probes (and at what rank) into the shared inverse-mapping scratch.
    for (int qi = 0; qi < nq_chunk; ++qi) {
        std::copy(qs[static_cast<size_t>(qi)], qs[static_cast<size_t>(qi)] + Draw, t_qvec.begin());
        SearchContext& c = ctxs[static_cast<size_t>(qi)];
        scanTierPrepare(t_qvec, params, c);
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
#if defined(AF_PROFILE)
    g_scantier_route_ns += _lap();
#endif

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
                const uint8_t* pfn = scan_flat_blocks32_.data() + scan_flat_off32_[nxt];
                __builtin_prefetch(pfn, 0, 1);
                __builtin_prefetch(pfn + 64, 0, 1);
                __builtin_prefetch(pfn + 128, 0, 1);
                __builtin_prefetch(pfn + 192, 0, 1);
            }
        }
        const auto& qis = t_qis_for_cid[cid];
        const size_t nq_c = qis.size();
        static const bool use_4q_cfg = []() -> bool {
            if (const char* s = getenv("AF_SCAN_4Q")) return atoi(s) != 0;
            return true;
        }();
        size_t qi_idx = 0;
        if (use_4q_cfg) {
            for (; qi_idx + 3 < nq_c; qi_idx += 4)
                scanTierScanPartition4Q(cid, params, ctxs[qis[qi_idx]], ctxs[qis[qi_idx + 1]],
                                        ctxs[qis[qi_idx + 2]], ctxs[qis[qi_idx + 3]]);
        }
        for (; qi_idx + 1 < nq_c; qi_idx += 2)
            scanTierScanPartition2Q(cid, params, ctxs[qis[qi_idx]], ctxs[qis[qi_idx + 1]]);
        if (qi_idx < nq_c)
            scanTierScanPartition(cid, params, ctxs[qis[qi_idx]]);
    }
#if defined(AF_PROFILE)
    g_scantier_scan_ns += _lap();
#endif

    // Lazy clear (touched entries only) so the thread_local scratch stays reusable next call
    // without an O(K) reset.
    for (uint32_t cid : t_touched) { t_min_rank[cid] = kUntouched; t_qis_for_cid[cid].clear(); }

    // Phase 3: finalize every query independently.
    for (int qi = 0; qi < nq_chunk; ++qi)
        out[static_cast<size_t>(qi)] = scanTierFinalize(params, ctxs[static_cast<size_t>(qi)]);
#if defined(AF_PROFILE)
    g_scantier_rerank_ns += _lap();
    scanTierProfilePrint(static_cast<uint64_t>(nq_chunk));
#endif
#else
    // Non-AVX2 fallback (Step 2(6)): not batched -- run each query through the ordinary
    // single-query pipeline (prepare -> scan every probed partition -> finalize) sequentially.
    // The partition-major reordering above exists to improve LUT16/routing-PQ block cache
    // reuse across queries sharing a cluster; it is not required for correctness, and
    // duplicating the reordering machinery for the scalar fallback was judged not worth the
    // implementation size for a code path that is not this task's kill-gate target.
    thread_local std::vector<float> t_qvec_scalar;
    t_qvec_scalar.resize(static_cast<size_t>(Draw));
    for (int qi = 0; qi < nq_chunk; ++qi) {
        std::copy(qs[static_cast<size_t>(qi)], qs[static_cast<size_t>(qi)] + Draw, t_qvec_scalar.begin());
        SearchContext& c = ctxs[static_cast<size_t>(qi)];
        scanTierPrepare(t_qvec_scalar, params, c);
        for (uint32_t cid : c.probe_clusters)
            scanTierScanPartition(cid, params, c);
        out[static_cast<size_t>(qi)] = scanTierFinalize(params, c);
    }
#if defined(AF_PROFILE)
    g_scantier_route_ns += _lap();  // lumped (no per-phase split in the sequential fallback)
    scanTierProfilePrint(static_cast<uint64_t>(nq_chunk));
#endif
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
        int n_threads,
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
                float*    dd = out_dists + static_cast<size_t>(qi) * k_out;
                for (size_t i = 0; i < k_out; ++i) {
                    di[i] = UINT32_MAX;
                    dd[i] = std::numeric_limits<float>::max();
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
    const int PF_DIST = af_resolve_pfah(params.scan_pf_dist, prefetch_tune_.scan_pf_dist,
                                        prefetch_tune_.active, 12);
    const int pf32_dist = std::max(2, PF_DIST / 3);
    static const int scan_wave_cfg = []() -> int {
        const char* s = getenv("AF_SCAN_WAVE");
        return s ? std::max(256, atoi(s)) : 2048;
    }();
    const int W = std::min(nq, scan_wave_cfg);
    static const int scan_timing_lvl = []() -> int {
        const char* s = getenv("AF_SCAN_TIMING");
        return s ? atoi(s) : 0;
    }();
    static const bool scan_timing_on = (scan_timing_lvl > 0);
    static const int scan_r0_cfg = []() -> int {
        const char* s = getenv("AF_SCAN_R0");
        return s ? std::max(1, atoi(s)) : 4;
    }();
    static const int scan_b1_cfg = []() -> int {
        const char* s = getenv("AF_SCAN_B1");
        return s ? std::max(4, atoi(s)) : 24;
    }();
    static const int scan_b2_cfg = []() -> int {
        const char* s = getenv("AF_SCAN_B2");
        return s ? std::max(8, atoi(s)) : 128;
    }();
    static const int scan_2band_thr = []() -> int {
        const char* s = getenv("AF_SCAN_2BAND_THR");
        return s ? std::max(0, atoi(s)) : 192;
    }();
    static const int route_exact_cfg = []() -> int {
        const char* s = getenv("AF_ROUTE_EXACT");
        return s ? atoi(s) : 0;
    }();
    static const bool scan_4q_on = []() -> bool {
        if (const char* s = getenv("AF_SCAN_4Q")) return atoi(s) != 0;
        return true;
    }();
    static const bool scan_8q_on = []() -> bool {
        if (const char* s = getenv("AF_SCAN_8Q")) return atoi(s) != 0;
        return true;
    }();
    const int batch_pf_mode = resolve_scan_pf_mode(true);
    const size_t K_stride = static_cast<size_t>(K) + 17u;
    double t_stageA_ms = 0.0, t_csr_ms = 0.0, t_scanB_ms = 0.0, t_mergeC_ms = 0.0, t_fin_ms = 0.0;
    auto tp_now = []() { return std::chrono::steady_clock::now(); };
    auto ms_since = [](std::chrono::steady_clock::time_point a) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    };

    struct GlobalBatchScratch {
        std::deque<SearchContext> ctxs;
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
    while (scratch.ctxs.size() < static_cast<size_t>(W)) scratch.ctxs.emplace_back();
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

    auto valid32_of = [](int cnt) -> uint32_t {
        return (cnt >= 32) ? 0xFFFFFFFFu : ((1u << cnt) - 1u);
    };
    const bool use_route_4q = (K >= 256 && route_exact_cfg < 2 &&
                               params.adaptive_probe_ratio <= 0.0f &&
                               getenv("AF_SCANTIER_REVERSE_PROBE") == nullptr);
    int n_probe_eff = (params.n_probe > 0) ? params.n_probe : 16;
    if (n_probe_eff > static_cast<int>(K)) n_probe_eff = static_cast<int>(K);

    size_t band_ends[3];
    int n_bands = 0;
    if (params.n_probe > scan_2band_thr) {
        band_ends[n_bands++] = static_cast<size_t>(scan_b1_cfg);
        if (scan_b2_cfg > scan_b1_cfg && scan_b2_cfg < params.n_probe)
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
        const char* ps = getenv("AF_SCAN_PIN");
        if (!ps || atoi(ps) != 0) {
            collect_physical_cpus(phys_cpus);
            do_pin = (static_cast<size_t>(nt) <= phys_cpus.size());
        }
    }
#endif

    uint32_t total_refs = 0;
    std::atomic<uint64_t> fin_cpu_ns{0};
    std::atomic<uint64_t> st2_normrot_ns{0}, st2_rscore_ns{0}, st2_rselect_ns{0},
                          st2_post_ns{0}, st2_lut_ns{0}, st2_cip_ns{0}, st2_r0_ns{0};

    #pragma omp parallel num_threads(nt)
    {
        uint64_t my_nr_ns = 0, my_rs_ns = 0, my_rsel_ns = 0, my_post_ns = 0, my_r0_ns = 0;
        tl_st2_lut_ns = 0;
        tl_st2_cip_ns = 0;
        const int tid = omp_get_thread_num();
#ifdef __linux__
        struct AffGuard {
            cpu_set_t orig_set{};
            bool pinned = false;
            AffGuard(bool enable, int target_cpu) {
                if (enable && target_cpu >= 0 &&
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
        std::chrono::steady_clock::time_point tpA, tpCSR, tpB, tpC, tpF;

        for (int base = 0; base < nq; base += W) {
            const int w = std::min(W, nq - base);
            const int B = std::max(1, (w + nt - 1) / nt);
            const int n_stripes = (w + B - 1) / B;
            const int w8 = use_route_4q ? (w & ~7) : 0;
            const int w4 = use_route_4q ? (w & ~3) : 0;
            const int start = (tid * w) / nt;
            const int end   = ((tid + 1) * w) / nt;

            // Stage A: parallel per-query prepare (8Q/4Q-batched centroid route when eligible) + scan initial R0 partitions.
            if (tid == 0 && scan_timing_on) tpA = tp_now();
            if (w8 > 0) {
                const int n_octs = w8 / 8;
                #pragma omp for schedule(dynamic, 1)
                for (int q8 = 0; q8 < n_octs; ++q8) {
                    const int qi = q8 * 8;
                    const float* qrot_ptrs[8];
                    uint32_t* out_ptrs[8];
                    const auto tp_nr = (scan_timing_lvl >= 2) ? tp_now() : std::chrono::steady_clock::time_point{};
                    for (int j = 0; j < 8; ++j) {
                        SearchContext& c = ctxs[static_cast<size_t>(qi + j)];
                        const auto qp = query_at(base + qi + j);
                        scanTierPrepareNormRot(qp.first, qp.second, c);
                        c.probe_dists.clear();
                        c.probe_clusters.resize(static_cast<size_t>(n_probe_eff));
                        qrot_ptrs[j] = c.q_rot.data();
                        out_ptrs[j]  = c.probe_clusters.data();
                    }
                    if (scan_timing_lvl >= 2) {
                        my_nr_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(tp_now() - tp_nr).count());
                    }
                    kmeans_->nearest_n_sq8_8q(
                        qrot_ptrs, n_probe_eff, out_ptrs, is_inner_product_,
                        (scan_timing_lvl >= 2) ? &my_rs_ns : nullptr,
                        (scan_timing_lvl >= 2) ? &my_rsel_ns : nullptr);
                    for (int j = 0; j < 8; ++j) {
                        SearchContext& c = ctxs[static_cast<size_t>(qi + j)];
                        const auto tp_po = (scan_timing_lvl >= 2) ? tp_now() : std::chrono::steady_clock::time_point{};
                        scanTierPreparePostRoute(params, c);
                        const auto tp_r0 = (scan_timing_lvl >= 2) ? tp_now() : std::chrono::steady_clock::time_point{};
                        if (scan_timing_lvl >= 2) {
                            my_post_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(tp_r0 - tp_po).count());
                        }
                        const auto& pc = c.probe_clusters;
                        size_t r = 0;
                        const size_t r0_lim = std::min<size_t>(pc.size(), static_cast<size_t>(scan_r0_cfg));
                        while (r < r0_lim || (r < pc.size() && r < 40 && c.scan_eps_q32 == 0x7FFFFFFF)) {
                            scanTierScanPartitionImpl(pc[r], params, c, batch_pf_mode);
                            ++r;
                        }
                        if (scan_timing_lvl >= 2) {
                            my_r0_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(tp_now() - tp_r0).count());
                        }
                        band_r_of[static_cast<size_t>(qi + j)] = static_cast<uint32_t>(r);
                        eps_stage[static_cast<size_t>(qi + j)] = c.scan_eps_q32;
                    }
                }
            }
            if (w4 > w8) {
                const int n_quads = (w4 - w8) / 4;
                #pragma omp for schedule(dynamic, 1)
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
                        SearchContext& c = ctxs[static_cast<size_t>(qi + j)];
                        scanTierPreparePostRoute(params, c);
                        const auto& pc = c.probe_clusters;
                        size_t r = 0;
                        const size_t r0_lim = std::min<size_t>(pc.size(), static_cast<size_t>(scan_r0_cfg));
                        while (r < r0_lim || (r < pc.size() && r < 40 && c.scan_eps_q32 == 0x7FFFFFFF)) {
                            scanTierScanPartitionImpl(pc[r], params, c, batch_pf_mode);
                            ++r;
                        }
                        band_r_of[static_cast<size_t>(qi + j)] = static_cast<uint32_t>(r);
                        eps_stage[static_cast<size_t>(qi + j)] = c.scan_eps_q32;
                    }
                }
            }
            if (w4 < w) {
                #pragma omp for schedule(static)
                for (int qi = w4; qi < w; ++qi) {
                    SearchContext& c = ctxs[static_cast<size_t>(qi)];
                    const auto qp = query_at(base + qi);
                    scanTierPrepare(qp.first, qp.second, params, c);
                    const auto& pc = c.probe_clusters;
                    size_t r = 0;
                    const size_t r0_lim = std::min<size_t>(pc.size(), static_cast<size_t>(scan_r0_cfg));
                    while (r < r0_lim || (r < pc.size() && r < 40 && c.scan_eps_q32 == 0x7FFFFFFF)) {
                        scanTierScanPartitionImpl(pc[r], params, c, batch_pf_mode);
                        ++r;
                    }
                    band_r_of[static_cast<size_t>(qi)] = static_cast<uint32_t>(r);
                    eps_stage[static_cast<size_t>(qi)] = c.scan_eps_q32;
                }
            }
            if (tid == 0 && scan_timing_on) t_stageA_ms += ms_since(tpA);

            auto emit_surv = [&](uint32_t qi, int32_t bias, uint32_t surv32,
                                 const __m256i alo, const __m256i ahi, const uint32_t* mp) {
                _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf32),      alo);
                _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf32 + 16), ahi);
                auto& dst = my_stripes[qi / static_cast<uint32_t>(B)];
                const uint32_t ubias = static_cast<uint32_t>(bias);
                while (surv32) {
                    const int n = __builtin_ctz(surv32);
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

                auto run_oct = [&](auto qtag, const uint32_t* q8, bool do_pf) {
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
                        if (do_pf && b + pf32_dist < n_blocks32) {
                            prefetch_blk32(cbase + static_cast<size_t>(b + pf32_dist) * blk32_bytes,
                                           blk32_bytes, batch_pf_mode);
                        }
                        const int cnt = std::min(32, total - b * 32);
                        const uint8_t* blk = cbase + static_cast<size_t>(b) * blk32_bytes;
                        uint32_t surv[8] = {};
                        gpq4_scan_block32_8q<QC>(blk, luts, es, valid32_of(cnt), surv, alo, ahi);
                        const uint32_t* mp = mbase + static_cast<size_t>(b) * 32;
                        for (int u = 0; u < 8; ++u) {
                            if (surv[u]) emit_surv(q8[u], bs[u], surv[u], alo[u], ahi[u], mp);
                        }
                    }
                };

                auto run_quad = [&](auto qtag, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3, bool do_pf) {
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
                        if (do_pf && b + pf32_dist < n_blocks32) {
                            prefetch_blk32(cbase + static_cast<size_t>(b + pf32_dist) * blk32_bytes,
                                           blk32_bytes, batch_pf_mode);
                        }
                        const int cnt = std::min(32, total - b * 32);
                        const uint8_t* blk = cbase + static_cast<size_t>(b) * blk32_bytes;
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

                auto run_pair = [&](auto qtag, uint32_t q0, uint32_t q1, bool do_pf) {
                    constexpr int QC = decltype(qtag)::value;
                    const RoutingPQLUT& lut0 = ctxs[q0].batch_lut;
                    const RoutingPQLUT& lut1 = ctxs[q1].batch_lut;
                    const int32_t b0 = scan_cluster_bias(ctxs[q0], cid);
                    const int32_t b1 = scan_cluster_bias(ctxs[q1], cid);
                    const int16_t e0 = scan_local_eps16(eps_stage[q0], b0);
                    const int16_t e1 = scan_local_eps16(eps_stage[q1], b1);
                    __m256i a0_lo, a0_hi, a1_lo, a1_hi;
                    for (int b = 0; b < n_blocks32; ++b) {
                        if (do_pf && b + pf32_dist < n_blocks32) {
                            prefetch_blk32(cbase + static_cast<size_t>(b + pf32_dist) * blk32_bytes,
                                           blk32_bytes, batch_pf_mode);
                        }
                        const int cnt = std::min(32, total - b * 32);
                        const uint8_t* blk = cbase + static_cast<size_t>(b) * blk32_bytes;
                        uint32_t s0 = 0, s1 = 0;
                        gpq4_scan_block32_2q<QC>(blk, lut0, lut1, e0, e1, valid32_of(cnt),
                                                 s0, s1, a0_lo, a0_hi, a1_lo, a1_hi);
                        const uint32_t* mp = mbase + static_cast<size_t>(b) * 32;
                        if (s0) emit_surv(q0, b0, s0, a0_lo, a0_hi, mp);
                        if (s1) emit_surv(q1, b1, s1, a1_lo, a1_hi, mp);
                    }
                };

                auto run_single = [&](auto qtag, uint32_t q0, bool do_pf) {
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
                        if (do_pf && b + pf32_dist + 3 < n_blocks32) {
                            for (int j = 0; j < 4; ++j) {
                                prefetch_blk32(cbase + static_cast<size_t>(b + pf32_dist + j) * blk32_bytes,
                                               blk32_bytes, batch_pf_mode);
                            }
                        }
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
                        if (do_pf && b + pf32_dist + 1 < n_blocks32) {
                            prefetch_blk32(cbase + static_cast<size_t>(b + pf32_dist)     * blk32_bytes,
                                           blk32_bytes, batch_pf_mode);
                            prefetch_blk32(cbase + static_cast<size_t>(b + pf32_dist + 1) * blk32_bytes,
                                           blk32_bytes, batch_pf_mode);
                        }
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

                auto dispatch_2 = [&](uint32_t q0, uint32_t q1, bool do_pf) {
                    const int qm0 = ctxs[q0].batch_lut.q_max;
                    if (qm0 == ctxs[q1].batch_lut.q_max) {
                        dispatch_qchunk(qm0, [&](auto qtag) { run_pair(qtag, q0, q1, do_pf); });
                    } else {
                        for (uint32_t qx : {q0, q1}) {
                            dispatch_qchunk(ctxs[qx].batch_lut.q_max, [&](auto qtag) { run_single(qtag, qx, do_pf); });
                        }
                    }
                };

                auto dispatch_4 = [&](size_t off, bool pf_first) {
                    const uint32_t q0 = qis[off], q1 = qis[off + 1], q2 = qis[off + 2], q3 = qis[off + 3];
                    const int qm0 = ctxs[q0].batch_lut.q_max;
                    if (scan_4q_on &&
                        qm0 == ctxs[q1].batch_lut.q_max &&
                        qm0 == ctxs[q2].batch_lut.q_max &&
                        qm0 == ctxs[q3].batch_lut.q_max) {
                        dispatch_qchunk(qm0, [&](auto qtag) { run_quad(qtag, q0, q1, q2, q3, pf_first); });
                    } else {
                        dispatch_2(q0, q1, pf_first);
                        dispatch_2(q2, q3, false);
                    }
                };

                size_t qi_idx = 0;
                const bool pf_cold_only = (batch_pf_mode >= 2);
                if (scan_8q_on) {
                    for (; qi_idx + 7 < nq_c; qi_idx += 8) {
                        const uint32_t* q8 = qis + qi_idx;
                        const bool do_pf = (batch_pf_mode > 0) && (pf_cold_only || qi_idx == 0);
                        const int qm0 = ctxs[q8[0]].batch_lut.q_max;
                        bool same_qm = true;
                        for (int u = 1; u < 8; ++u) {
                            if (ctxs[q8[u]].batch_lut.q_max != qm0) { same_qm = false; break; }
                        }
                        if (same_qm) {
                            dispatch_qchunk(qm0, [&](auto qtag) { run_oct(qtag, q8, do_pf); });
                        } else {
                            dispatch_4(qi_idx, do_pf);
                            dispatch_4(qi_idx + 4, false);
                        }
                    }
                }
                if (scan_4q_on) {
                    for (; qi_idx + 3 < nq_c; qi_idx += 4) {
                        const bool do_pf = (batch_pf_mode > 0) && (pf_cold_only || qi_idx == 0);
                        dispatch_4(qi_idx, do_pf);
                    }
                }
                for (; qi_idx + 1 < nq_c; qi_idx += 2) {
                    const bool do_pf = (batch_pf_mode > 0) && (pf_cold_only || qi_idx == 0);
                    dispatch_2(qis[qi_idx], qis[qi_idx + 1], do_pf);
                }
                if (qi_idx < nq_c) {
                    const uint32_t q0 = qis[qi_idx];
                    const bool do_pf = (batch_pf_mode > 0) && (pf_cold_only || qi_idx == 0);
                    dispatch_qchunk(ctxs[q0].batch_lut.q_max, [&](auto qtag) { run_single(qtag, q0, do_pf); });
                }
            };

            // Partition-parallel band scanner + parallel stripe merge (optional finalize on last band).
            for (int bi = 0; bi < n_bands; ++bi) {
                const size_t band_end_lim = band_ends[bi];
                const bool final_band = (bi + 1 == n_bands);
                if (tid == 0 && scan_timing_on) tpCSR = tp_now();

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

                #pragma omp for schedule(static)
                for (uint32_t cid = 0; cid < K; ++cid) {
                    uint32_t c_sum = 0;
                    for (int t = 0; t < nt; ++t) {
                        const size_t idx_tk = static_cast<size_t>(t) * K_stride + cid;
                        local_off[idx_tk] = c_sum;
                        c_sum += local_cnt[idx_tk];
                    }
                    cid_cnt[cid] = c_sum;
                }

                #pragma omp single
                {
                    touched_cids.clear();
                    uint32_t tr = 0;
                    for (uint32_t cid = 0; cid < K; ++cid) {
                        cid_off[cid] = tr;
                        const uint32_t c_sum = cid_cnt[cid];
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
                    if (scan_timing_on) fin_cpu_ns.store(0, std::memory_order_relaxed);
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
                    if (tid == 0 && scan_timing_on) { t_csr_ms += ms_since(tpCSR); tpB = tp_now(); }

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
                        if (!scan_sec_flat_n32_.empty() && cid < scan_sec_flat_n32_.size()) {
                            scan_part_qis(cid, scan_sec_flat_blocks32_.data() + scan_sec_flat_off32_[cid],
                                          scan_sec_flat_n32_[cid], secondary_cluster_members_[cid], qis, nq_c);
                        }
                    }

                    if (tid == 0 && scan_timing_on) { t_scanB_ms += ms_since(tpB); tpC = tp_now(); }

                    // Stage C (parallel stripe merge) + optional finalize in one parallel loop.
                    #pragma omp for schedule(static)
                    for (int s = 0; s < n_stripes; ++s) {
                        for (int t = 0; t < nt; ++t) {
                            auto& src = thread_surv[static_cast<size_t>(t) * nt + s];
                            for (const auto& kv : src)
                                ctxs[kv.first].scan_acc.push_back(kv.second);
                            src.clear();
                        }
                        const int q_lo = s * B;
                        const int q_hi = std::min(w, (s + 1) * B);
                        uint64_t my_fin_ns = 0;
                        auto emit_final_q = [&](int qi, SearchContext& c) {
                            const size_t gq = static_cast<size_t>(base + qi);
                            if (out_vecs) {
                                (*out_vecs)[gq] = scanTierFinalize(params, c);
                            } else {
                                scanTierFinalizeFlat(params, c, out_ids + gq * k_out, out_dists + gq * k_out);
                            }
                        };
                        for (int qi = q_lo; qi < q_hi; ++qi) {
                            SearchContext& c = ctxs[static_cast<size_t>(qi)];
                            if (final_band) {
                                const auto tpF_local = scan_timing_on ? tp_now() : std::chrono::steady_clock::time_point{};
                                emit_final_q(qi, c);
                                if (scan_timing_on)
                                    my_fin_ns += static_cast<uint64_t>(
                                        std::chrono::duration_cast<std::chrono::nanoseconds>(tp_now() - tpF_local).count());
                            } else if (cap > 0 && static_cast<int>(c.scan_acc.size()) >= cap) {
                                std::nth_element(c.scan_acc.begin(), c.scan_acc.begin() + (cap - 1), c.scan_acc.end());
                                c.scan_acc.resize(static_cast<size_t>(cap));
                                const int32_t neps = static_cast<int32_t>(c.scan_acc[static_cast<size_t>(cap - 1)] >> 32);
                                c.scan_eps_q32 = eps_stage[static_cast<size_t>(qi)] = neps;
                            }
                        }
                        if (scan_timing_on && final_band)
                            fin_cpu_ns.fetch_add(my_fin_ns, std::memory_order_relaxed);
                    }
                    if (tid == 0 && scan_timing_on) {
                        const double totC = ms_since(tpC);
                        const double fin_wall = static_cast<double>(fin_cpu_ns.load(std::memory_order_relaxed)) / (1e6 * static_cast<double>(nt));
                        t_fin_ms    += fin_wall;
                        t_mergeC_ms += std::max(0.0, totC - fin_wall);
                    }
                } else {
                    if (tid == 0 && scan_timing_on) t_csr_ms += ms_since(tpCSR);
                    if (final_band) {
                        if (tid == 0 && scan_timing_on) tpF = tp_now();
                        #pragma omp for schedule(dynamic, 8)
                        for (int qi = 0; qi < w; ++qi) {
                            const size_t gq = static_cast<size_t>(base + qi);
                            if (out_vecs) {
                                (*out_vecs)[gq] = scanTierFinalize(params, ctxs[static_cast<size_t>(qi)]);
                            } else {
                                scanTierFinalizeFlat(params, ctxs[static_cast<size_t>(qi)],
                                                     out_ids + gq * k_out, out_dists + gq * k_out);
                            }
                        }
                        if (tid == 0 && scan_timing_on) t_fin_ms += ms_since(tpF);
                    }
                }
            }
        }
        if (scan_timing_lvl >= 2) {
            st2_normrot_ns.fetch_add(my_nr_ns, std::memory_order_relaxed);
            st2_rscore_ns.fetch_add(my_rs_ns, std::memory_order_relaxed);
            st2_rselect_ns.fetch_add(my_rsel_ns, std::memory_order_relaxed);
            st2_post_ns.fetch_add(my_post_ns, std::memory_order_relaxed);
            st2_lut_ns.fetch_add(tl_st2_lut_ns, std::memory_order_relaxed);
            st2_cip_ns.fetch_add(tl_st2_cip_ns, std::memory_order_relaxed);
            st2_r0_ns.fetch_add(my_r0_ns, std::memory_order_relaxed);
        }
    }
    if (scan_timing_on) {
        fprintf(stderr,
                "[scan_timing] nq=%d nt=%d np=%d W=%d r0=%d b1=%d b2=%d 4q=%d 8q=%d bands=%d | StageA=%.2fms CSR=%.2fms ScanB=%.2fms MergeC=%.2fms Fin=%.2fms\n",
                nq, nt, params.n_probe, W, scan_r0_cfg, scan_b1_cfg, scan_b2_cfg, (int)scan_4q_on, (int)scan_8q_on, n_bands,
                t_stageA_ms, t_csr_ms, t_scanB_ms, t_mergeC_ms, t_fin_ms);
        if (scan_timing_lvl >= 2) {
            const double d = 1e6 * static_cast<double>(nt);
            const double p_nr   = static_cast<double>(st2_normrot_ns.load()) / d;
            const double p_rs   = static_cast<double>(st2_rscore_ns.load()) / d;
            const double p_rsel = static_cast<double>(st2_rselect_ns.load()) / d;
            const double p_post = static_cast<double>(st2_post_ns.load()) / d;
            const double p_lut  = static_cast<double>(st2_lut_ns.load()) / d;
            const double p_cip  = static_cast<double>(st2_cip_ns.load()) / d;
            const double p_r0   = static_cast<double>(st2_r0_ns.load()) / d;
            fprintf(stderr,
                    "[scan_timing2] (wall-equiv) normrot=%.2fms route_score=%.2fms route_sel=%.2fms post=%.2fms(lut=%.2fms cip=%.2fms oth=%.2fms) r0=%.2fms\n",
                    p_nr, p_rs, p_rsel, p_post, p_lut, p_cip, std::max(0.0, p_post - p_lut - p_cip), p_r0);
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
            float*    dd = out_dists + static_cast<size_t>(qi) * k_out;
            const size_t got = std::min(k_out, res.size());
            for (size_t i = 0; i < got; ++i) {
                di[i] = res[i].id;
                dd[i] = res[i].distance;
            }
            for (size_t i = got; i < k_out; ++i) {
                di[i] = UINT32_MAX;
                dd[i] = std::numeric_limits<float>::max();
            }
        }
    }
#endif
}

} // namespace ArcFlare
