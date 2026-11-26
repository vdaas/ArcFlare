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
#if defined(AF_PROFILE)
#  include <chrono>
#endif
#if defined(__AVX512F__) || defined(__AVX2__)
#  include <immintrin.h>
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
                const int blk_bytes2 = ((M_rpq2 + 1) / 2) * 16;
                cluster_secondary_local_blocks_.resize(K);
                uint8_t tmp2[16 * 128];
                for (uint32_t c = 0; c < K; ++c) {
                    const auto& smems = secondary_cluster_members_[c];
                    const int ns = static_cast<int>(smems.size());
                    const int ns_blocks = (ns + 15) / 16;
                    cluster_secondary_local_blocks_[c].assign(
                        static_cast<size_t>(ns_blocks) * blk_bytes2, 0);
                    uint8_t* dst2 = cluster_secondary_local_blocks_[c].data();
                    for (int b = 0; b < ns_blocks; ++b, dst2 += blk_bytes2) {
                        const int cnt2 = std::min(16, ns - b * 16);
                        for (int i = 0; i < cnt2; ++i) {
                            const uint32_t id = smems[static_cast<size_t>(b * 16 + i)];
                            std::memcpy(tmp2 + i * M_rpq2,
                                        routing_pq_codes_.data() + (size_t)id * M_rpq2,
                                        M_rpq2);
                        }
                        gpq4_pack_block(tmp2, M_rpq2, cnt2, dst2);
                    }
                }
                fprintf(stderr, "[ArcFlare] SOAR secondary blocks built (K=%u)\n", K);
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
void ArcFlareIndex::scanTierPrepare(const std::vector<float>& query,
                                     const SearchParameters& params,
                                     SearchContext& ctx) const {
    const int D = dEff();

    // --- Query setup (mirror search() Phase 1) -----------------------------------
    const int D_orig = static_cast<int>(query.size());
    const float* q_src = query.data();
    if (is_angular_) {
        ctx.q_normalized.assign(query.begin(), query.begin() + std::min(D_orig, D));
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
    const float* q_ptr = ctx.q_padded.data();   // fp32 query for exact fp16 rerank
    ctx.q_rot.resize(static_cast<size_t>(D));
    // KMeans coarse centroids always live in SRHT-rotated space.
    srht_->apply(q_ptr, ctx.q_rot.data());

    // --- Centroid route: top-n_probe partitions ----------------------------------
    const uint32_t K = kmeans_->num_clusters();
    auto& probe_clusters = ctx.probe_clusters;
    if (K == 0) { probe_clusters.clear(); ctx.probe_dists.clear(); ctx.scored.clear(); return; }
    int n_probe = (params.n_probe > 0) ? params.n_probe : 16;
    if (n_probe > static_cast<int>(K)) n_probe = static_cast<int>(K);
    probe_clusters.assign(static_cast<size_t>(n_probe), 0u);
    // Only populate probe_dists when adaptive_probe_ratio is active (mirrors the beam-path
    // convention at Index.cpp:2182-2188).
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

    // Adaptive n_probe: trim tail probe clusters whose centroid distance exceeds
    // dist[0] * (1 + adaptive_probe_ratio). Same pattern as the beam path
    // (Index.cpp:2204-2217). Callers must use probe_clusters.size() as the probe count from
    // here on (not a separately-tracked n_probe local) -- this function no longer exposes an
    // n_probe output, only the (possibly trimmed) probe_clusters vector itself.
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

    // Debug-only hook (F1/Step0 + batch order-independence tests, tests/test_scantier_batch_
    // order_independence.cpp): forces the partition scan to run in reverse centroid-distance
    // order. Placed AFTER the adaptive_probe_ratio trim above (which depends on probe_clusters/
    // probe_dists being in the nearest_n_fp16-produced ascending-distance order) so reversing
    // here never desyncs the two parallel arrays' index correspondence with a stale threshold
    // computation. Never set in production; used to prove the (score,id) full-order
    // tie-breaking in scanTierScanPartition() makes the final top-k a pure function of the
    // candidate SET, not the partition scan order.
    if (getenv("AF_SCANTIER_REVERSE_PROBE"))
        std::reverse(probe_clusters.begin(), probe_clusters.end());

    // --- dist-mode LUT16 (or negated-IP LUT for Angular / MIPS) ----------------
    const int M_rpq_lut = routingPQM();
    ctx.batch_ip.resize(static_cast<size_t>(M_rpq_lut) * ROUTING_PQ_K);
    const bool use_neg_ip_lut = is_angular_ || is_inner_product_;
    static const int scan_qbits_cfg = []() -> int {
        const char* s = getenv("AF_SCAN_QBITS");
        return s ? atoi(s) : 6;
    }();
    int max_q = 63;
#if defined(__AVX2__)
    max_q = (scan_qbits_cfg == 4 || M_rpq_lut > 1057) ? 15
          : ((scan_qbits_cfg == 5 || M_rpq_lut > 520) ? 31 : 63);
#else
    max_q = 255;
#endif
    (void)buildGlobalLUT16FromPrepared(
        q_ptr, ctx.q_rot.data(), ctx.batch_lut, ctx, ctx.batch_ip.data(),
        /*dist_lut=*/!use_neg_ip_lut, /*negate_ip=*/use_neg_ip_lut, max_q);

    // --- Dynamic-ε top-N: lazy top-N over ctx.scan_acc (AVX2) / heap (scalar) ----
    const int cap = params.scan_reorder;
    ctx.scan_acc.clear();
    if (cap > 0 && ctx.scan_acc.capacity() < static_cast<size_t>(cap) * 2 + 64)
        ctx.scan_acc.reserve(static_cast<size_t>(cap) * 2 + 64);
    ctx.scan_eps_q16 = 32767;
    auto& heap = ctx.scored;                // reused SeedScore{score,id} buffer
    heap.clear();
    if (cap > 0 && heap.capacity() < static_cast<size_t>(cap) + 16)
        heap.reserve(static_cast<size_t>(cap) + 16);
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
        };
        pack_list(cluster_members_, scan_flat_blocks32_, scan_flat_off32_, scan_flat_n32_);
        if (has_soar_ && !secondary_cluster_members_.empty())
            pack_list(secondary_cluster_members_, scan_sec_flat_blocks32_, scan_sec_flat_off32_, scan_sec_flat_n32_);
    });
}

void ArcFlareIndex::scanTierScanPartition(uint32_t cid, const SearchParameters& params,
                                           SearchContext& ctx) const {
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
        const int blk32_bytes = ((M_rpq + 1) / 2) * 32;
        const int pf32_dist   = std::max(2, PF_DIST / 3);
        alignas(32) uint16_t accbuf32[32];
        auto& acc_buf = ctx.scan_acc;
        int16_t eps_q16 = ctx.scan_eps_q16;
        auto valid32_of = [](int cnt) -> uint32_t {
            return (cnt >= 32) ? 0xFFFFFFFFu : ((1u << cnt) - 1u);
        };
        auto scan_flat = [&](const uint8_t* base, int total, const std::vector<uint32_t>& members) {
            if (total <= 0) return;
            const int n_blocks32  = (total + 31) / 32;
            const uint32_t* mbase = members.data();

            auto emit_surv = [&](uint32_t surv32, const __m256i acc_lo, const __m256i acc_hi,
                                 const uint32_t* mp) {
                if (!surv32) return;
#if defined(AF_PROFILE)
                g_scantier_surv_blk.fetch_add(1, std::memory_order_relaxed);
                g_scantier_surv_lanes.fetch_add((uint64_t)__builtin_popcount(surv32), std::memory_order_relaxed);
#endif
                _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf32),      acc_lo);
                _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf32 + 16), acc_hi);
                while (surv32) {
                    const int n = __builtin_ctz(surv32);
                    surv32 &= surv32 - 1;
                    acc_buf.push_back((static_cast<uint64_t>(accbuf32[n]) << 32) |
                                      static_cast<uint64_t>(mp[n]));
                }
                if ((eps_q16 == 32767 && static_cast<int>(acc_buf.size()) >= cap) ||
                    static_cast<int>(acc_buf.size()) >= cap * 2) {
#if defined(AF_PROFILE)
                    if (static_cast<int>(acc_buf.size()) > cap)
                        g_scantier_evicts.fetch_add((uint64_t)(acc_buf.size() - static_cast<size_t>(cap)),
                                                    std::memory_order_relaxed);
#endif
                    std::nth_element(acc_buf.begin(), acc_buf.begin() + (cap - 1), acc_buf.end());
                    acc_buf.resize(static_cast<size_t>(cap));
                    eps_q16 = static_cast<int16_t>(acc_buf[static_cast<size_t>(cap - 1)] >> 32);
                }
            };

            auto run_loop = [&](auto qtag) {
                constexpr int QC = decltype(qtag)::value;
#if defined(AF_PROFILE)
                g_scantier_blocks.fetch_add((uint64_t)n_blocks32, std::memory_order_relaxed);
#endif
                __m256i a0_lo, a0_hi, a1_lo, a1_hi;
                int b = 0;
                for (; b + 1 < n_blocks32; b += 2) {
                    if (b + pf32_dist + 1 < n_blocks32) {
                        const uint8_t* pf0 = base + static_cast<size_t>(b + pf32_dist)     * blk32_bytes;
                        const uint8_t* pf1 = base + static_cast<size_t>(b + pf32_dist + 1) * blk32_bytes;
                        for (int po = 0; po < blk32_bytes; po += 128) {
                            __builtin_prefetch(pf0 + po, 0, 3);
                            __builtin_prefetch(pf1 + po, 0, 3);
                        }
                    }
                    const int c0 = std::min(32, total - b * 32);
                    const int c1 = std::min(32, total - (b + 1) * 32);
                    const uint8_t* blk0 = base + static_cast<size_t>(b)     * blk32_bytes;
                    const uint8_t* blk1 = base + static_cast<size_t>(b + 1) * blk32_bytes;
                    uint32_t s0 = 0, s1 = 0;
                    gpq4_scan_2block32_q<QC>(blk0, blk1, lut, eps_q16, valid32_of(c0), valid32_of(c1),
                                                  s0, s1, a0_lo, a0_hi, a1_lo, a1_hi);
                    if (s0) emit_surv(s0, a0_lo, a0_hi, mbase + static_cast<size_t>(b)     * 32);
                    if (s1) emit_surv(s1, a1_lo, a1_hi, mbase + static_cast<size_t>(b + 1) * 32);
                }
                if (b < n_blocks32) {
                    const int c0 = std::min(32, total - b * 32);
                    const uint8_t* blk0 = base + static_cast<size_t>(b) * blk32_bytes;
                    const __m256i veps = _mm256_set1_epi16(eps_q16);
                    uint32_t s0 = gpq4_scan_block32_q<QC>(blk0, lut, veps, valid32_of(c0), a0_lo, a0_hi);
                    if (s0) emit_surv(s0, a0_lo, a0_hi, mbase + static_cast<size_t>(b) * 32);
                }
            };

            if      (lut.q_max <= 15) run_loop(std::integral_constant<int, 16>{});
            else if (lut.q_max <= 31) run_loop(std::integral_constant<int, 8>{});
            else                      run_loop(std::integral_constant<int, 4>{});
        };

        scan_flat(scan_flat_blocks32_.data() + scan_flat_off32_[cid],
                  scan_flat_n32_[cid], cluster_members_[cid]);
        if (!scan_sec_flat_n32_.empty() && cid < scan_sec_flat_n32_.size())
            scan_flat(scan_sec_flat_blocks32_.data() + scan_sec_flat_off32_[cid],
                      scan_sec_flat_n32_[cid], secondary_cluster_members_[cid]);
        ctx.scan_eps_q16 = eps_q16;
        return;
    }
#endif
    {
        auto& heap = ctx.scored;
        float eps = (static_cast<int>(heap.size()) >= cap)
                        ? heap.front().score : std::numeric_limits<float>::infinity();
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
            for (int i = 0; i < cnt; ++i)
                if (bip[i] <= eps) push_cand(bip[i], mp[i]);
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
        const int M_rpq = routingPQM();
        const int PF_DIST = af_resolve_pfah(params.scan_pf_dist, prefetch_tune_.scan_pf_dist,
                                            prefetch_tune_.active, 12);
        const int blk32_bytes = ((M_rpq + 1) / 2) * 32;
        const int pf32_dist   = std::max(2, PF_DIST / 3);
        alignas(32) uint16_t accbuf32[32];
        int16_t eps0 = ctx0.scan_eps_q16;
        int16_t eps1 = ctx1.scan_eps_q16;
        auto valid32_of = [](int cnt) -> uint32_t {
            return (cnt >= 32) ? 0xFFFFFFFFu : ((1u << cnt) - 1u);
        };
        auto emit_q = [&](std::vector<uint64_t>& acc_buf, int16_t& eps_q16,
                          uint32_t surv32, const __m256i alo, const __m256i ahi,
                          const uint32_t* mp) {
#if defined(AF_PROFILE)
            g_scantier_surv_blk.fetch_add(1, std::memory_order_relaxed);
            g_scantier_surv_lanes.fetch_add((uint64_t)__builtin_popcount(surv32), std::memory_order_relaxed);
#endif
            _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf32),      alo);
            _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf32 + 16), ahi);
            while (surv32) {
                const int n = __builtin_ctz(surv32);
                surv32 &= surv32 - 1;
                acc_buf.push_back((static_cast<uint64_t>(accbuf32[n]) << 32) |
                                  static_cast<uint64_t>(mp[n]));
            }
            if ((eps_q16 == 32767 && static_cast<int>(acc_buf.size()) >= cap) ||
                static_cast<int>(acc_buf.size()) >= cap * 2) {
#if defined(AF_PROFILE)
                if (static_cast<int>(acc_buf.size()) > cap)
                    g_scantier_evicts.fetch_add((uint64_t)(acc_buf.size() - static_cast<size_t>(cap)),
                                                std::memory_order_relaxed);
#endif
                std::nth_element(acc_buf.begin(), acc_buf.begin() + (cap - 1), acc_buf.end());
                acc_buf.resize(static_cast<size_t>(cap));
                eps_q16 = static_cast<int16_t>(acc_buf[static_cast<size_t>(cap - 1)] >> 32);
            }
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
                __m256i a0_lo, a0_hi, a1_lo, a1_hi;
                for (int b = 0; b < n_blocks32; ++b) {
                    if (b + pf32_dist < n_blocks32) {
                        const uint8_t* pf = base + static_cast<size_t>(b + pf32_dist) * blk32_bytes;
                        for (int po = 0; po < blk32_bytes; po += 128)
                            __builtin_prefetch(pf + po, 0, 3);
                    }
                    const int cnt = std::min(32, total - b * 32);
                    const uint8_t* blk = base + static_cast<size_t>(b) * blk32_bytes;
                    uint32_t s0 = 0, s1 = 0;
                    gpq4_scan_block32_2q<QC>(blk, lut0, lut1, eps0, eps1, valid32_of(cnt),
                                                  s0, s1, a0_lo, a0_hi, a1_lo, a1_hi);
                    const uint32_t* mp = mbase + static_cast<size_t>(b) * 32;
                    if (s0) emit_q(ctx0.scan_acc, eps0, s0, a0_lo, a0_hi, mp);
                    if (s1) emit_q(ctx1.scan_acc, eps1, s1, a1_lo, a1_hi, mp);
                }
            };
            if      (lut0.q_max <= 15) run_loop(std::integral_constant<int, 16>{});
            else if (lut0.q_max <= 31) run_loop(std::integral_constant<int, 8>{});
            else                       run_loop(std::integral_constant<int, 4>{});
        };
        scan_flat_2q(scan_flat_blocks32_.data() + scan_flat_off32_[cid],
                     scan_flat_n32_[cid], cluster_members_[cid]);
        if (!scan_sec_flat_n32_.empty() && cid < scan_sec_flat_n32_.size())
            scan_flat_2q(scan_sec_flat_blocks32_.data() + scan_sec_flat_off32_[cid],
                         scan_sec_flat_n32_[cid], secondary_cluster_members_[cid]);
        ctx0.scan_eps_q16 = eps0;
        ctx1.scan_eps_q16 = eps1;
        return;
    }
#endif
    scanTierScanPartition(cid, params, ctx0);
    scanTierScanPartition(cid, params, ctx1);
}

// ---------------------------------------------------------------------------
// scanTierFinalize (Step 1 refactor)
//
// id-sort (F1/Step0) -> fp16 exact rerank -> SOAR dedup -> partial_sort(k) -> SearchResult.
// Uses ctx.q_padded (built by scanTierPrepare) as the fp32 query for the exact rerank.
// ---------------------------------------------------------------------------
std::vector<SearchResult> ArcFlareIndex::scanTierFinalize(const SearchParameters& params,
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
        const float lscale = ctx.batch_lut.scale;
        const float ltoff  = ctx.batch_lut.total_offset;
        heap.resize(ctx.scan_acc.size());
        for (size_t i = 0; i < ctx.scan_acc.size(); ++i) {
            const uint64_t kv = ctx.scan_acc[i];
            heap[i] = SeedScore{
                static_cast<float>(kv >> 32) * lscale + ltoff,
                static_cast<uint32_t>(kv & 0xFFFFFFFFu)
            };
        }
        ctx.scan_acc.clear();
    }

    // Filter-quality diagnostic (env-gated, zero overhead when unset): with a large
    // scan_reorder the heap holds ~all scanned candidates, so this reports whether the
    // approx (dist-LUT) ranking correlates with true distance — mean exact L2² of the
    // 100 smallest-approx vs 100 largest-approx candidates. Used for A1/A2 attribution.
    if (getenv("AF_SCAN_CORR")) {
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

    // F1/Step0 (4): sort survivors by id ascending now that the heap is finalized, then
    // deduplicate SOAR duplicates BEFORE fp16 rerank so shared primary/secondary candidates are
    // only reranked once.
    std::sort(heap.begin(), heap.end(),
              [](const SeedScore& a, const SeedScore& b) { return a.id < b.id; });
    const bool have_secondary = !cluster_secondary_local_blocks_.empty();
    if (have_secondary) {
        heap.erase(std::unique(heap.begin(), heap.end(),
                       [](const SeedScore& a, const SeedScore& b) { return a.id == b.id; }),
                   heap.end());
    }

    // --- fp16 exact rerank of the <=cap survivors (SEED_PFAH prefetch, 8x batches) -
    const size_t ns = heap.size();
    if (ns == 0) return {};
    const bool use_ip_rerank = is_inner_product_ || is_angular_;
    {
        const int SEED_PFAH = af_resolve_pfah(params.seed_pfah, prefetch_tune_.seed_pfah,
                                              prefetch_tune_.active, 16);
        const int n_cl_s = (Draw * 2 + 63) / 64;
        auto pf_seed = [&](size_t idx) {
            if (idx >= ns) return;
            uint32_t pid = heap[idx].id;
            if (static_cast<size_t>(pid) * Draw + Draw <= raw_flat_.size()) {
                const uint16_t* pp = raw_flat_.data() + static_cast<size_t>(pid) * Draw;
                for (int cl = 0; cl < n_cl_s; ++cl) __builtin_prefetch(pp + 32 * cl, 0, 1);
            }
        };
        auto rerank_one = [&](size_t i) {
            SeedScore& s = heap[i];
            if (static_cast<size_t>(s.id) * Draw + Draw <= raw_flat_.size()) {
                const uint16_t* vp = raw_flat_.data() + static_cast<size_t>(s.id) * Draw;
                if (use_ip_rerank) {
                    const float ip = ip_f32_fp16(q_ptr, vp, Draw);
                    s.score = is_inner_product_ ? -ip : std::max(0.f, 2.0f - 2.0f * ip);
                } else {
                    s.score = l2_sq_f32_fp16(q_ptr, vp, Draw);
                }
            } else {
                s.score = std::numeric_limits<float>::infinity();
            }
        };
        auto in_range = [&](size_t i) {
            return static_cast<size_t>(heap[i].id) * Draw + Draw <= raw_flat_.size();
        };
        for (int pf = 0; pf < SEED_PFAH; ++pf) pf_seed(pf);
        size_t ni = 0;
        float bd[8];
        for (; ni + 8 <= ns; ni += 8) {
            for (int kk = 0; kk < 8; ++kk) pf_seed(ni + SEED_PFAH + kk);
            if (in_range(ni) && in_range(ni+1) && in_range(ni+2) && in_range(ni+3) &&
                in_range(ni+4) && in_range(ni+5) && in_range(ni+6) && in_range(ni+7)) {
                if (use_ip_rerank) {
                    ip_f32_fp16_8x(q_ptr,
                        raw_flat_.data() + static_cast<size_t>(heap[ni  ].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+1].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+2].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+3].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+4].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+5].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+6].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+7].id) * Draw,
                        Draw, bd);
                    if (is_inner_product_)
                        for (int kk = 0; kk < 8; ++kk) heap[ni + kk].score = -bd[kk];
                    else
                        for (int kk = 0; kk < 8; ++kk) heap[ni + kk].score = std::max(0.f, 2.0f - 2.0f * bd[kk]);
                } else {
                    l2_sq_f32_fp16_8x(q_ptr,
                        raw_flat_.data() + static_cast<size_t>(heap[ni  ].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+1].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+2].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+3].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+4].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+5].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+6].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+7].id) * Draw,
                        Draw, bd);
                    for (int kk = 0; kk < 8; ++kk) heap[ni + kk].score = bd[kk];
                }
            } else {
                for (int kk = 0; kk < 8; ++kk) rerank_one(ni + kk);
            }
        }
        for (; ni + 4 <= ns; ni += 4) {
            for (int kk = 0; kk < 4; ++kk) pf_seed(ni + SEED_PFAH + kk);
            if (in_range(ni) && in_range(ni+1) && in_range(ni+2) && in_range(ni+3)) {
                if (use_ip_rerank) {
                    ip_f32_fp16_4x(q_ptr,
                        raw_flat_.data() + static_cast<size_t>(heap[ni  ].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+1].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+2].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+3].id) * Draw,
                        Draw, bd);
                    if (is_inner_product_)
                        for (int kk = 0; kk < 4; ++kk) heap[ni + kk].score = -bd[kk];
                    else
                        for (int kk = 0; kk < 4; ++kk) heap[ni + kk].score = std::max(0.f, 2.0f - 2.0f * bd[kk]);
                } else {
                    l2_sq_f32_fp16_4x(q_ptr,
                        raw_flat_.data() + static_cast<size_t>(heap[ni  ].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+1].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+2].id) * Draw,
                        raw_flat_.data() + static_cast<size_t>(heap[ni+3].id) * Draw,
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

    std::vector<SearchResult> out;
    out.reserve(outn);
    for (size_t i = 0; i < outn; ++i) {
        uint32_t id = heap[i].id;
        const float sq = heap[i].score;
        if (!id_to_external_.empty() && id < id_to_external_.size()) id = id_to_external_[id];
        out.push_back({id, is_inner_product_ ? sq : std::sqrt(std::max(0.f, sq)), sq});
    }
    return out;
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
        size_t qi_idx = 0;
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

    ensureClusterTables();
    if (!kmeans_ || cluster_local_blocks_.empty()) {
        for (int qi = 0; qi < nq; ++qi) out[static_cast<size_t>(qi)].clear();
        return;
    }
#if defined(__AVX2__)
    ensureScanBlocks32();
#endif

#if defined(__AVX2__) && defined(_OPENMP)
    const int cap = params.scan_reorder;
    if (cap <= 0 || scan_flat_n32_.empty()) {
        for (int qi = 0; qi < nq; ++qi) out[static_cast<size_t>(qi)].clear();
        return;
    }
    const int nt = std::max(1, n_threads);
    const uint32_t K = kmeans_->num_clusters();
    const int M_rpq = routingPQM();
    const int blk32_bytes = ((M_rpq + 1) / 2) * 32;
    const int PF_DIST = af_resolve_pfah(params.scan_pf_dist, prefetch_tune_.scan_pf_dist,
                                        prefetch_tune_.active, 12);
    const int pf32_dist = std::max(2, PF_DIST / 3);
    const int W = std::min(nq, 2048);

    std::vector<SearchContext> ctxs(static_cast<size_t>(W));
    std::vector<int16_t> eps_stageA(static_cast<size_t>(W), 32767);
    std::vector<uint32_t> r0_of(static_cast<size_t>(W), 0);
    std::vector<std::vector<std::pair<uint32_t, uint64_t>>> thread_surv(static_cast<size_t>(nt));
    std::vector<uint32_t> local_cnt(static_cast<size_t>(nt) * K, 0);
    std::vector<uint32_t> local_off(static_cast<size_t>(nt) * K, 0);
    std::vector<uint32_t> cid_off(static_cast<size_t>(K) + 1, 0);
    std::vector<uint32_t> cid_qis;
    std::vector<uint32_t> touched_cids;
    touched_cids.reserve(K);

    auto valid32_of = [](int cnt) -> uint32_t {
        return (cnt >= 32) ? 0xFFFFFFFFu : ((1u << cnt) - 1u);
    };

    for (int base = 0; base < nq; base += W) {
        const int w = std::min(W, nq - base);

        // Stage A: parallel per-query prepare + scan initial top-R0 partitions to tighten eps_q16.
        #pragma omp parallel for schedule(static) num_threads(nt)
        for (int qi = 0; qi < w; ++qi) {
            SearchContext& c = ctxs[static_cast<size_t>(qi)];
            scanTierPrepare(queries[static_cast<size_t>(base + qi)], params, c);
            const auto& pc = c.probe_clusters;
            size_t r = 0;
            const size_t r0_lim = std::min<size_t>(pc.size(), std::max<size_t>(8, std::min<size_t>(pc.size() / 4, 32)));
            while (r < r0_lim || (r < pc.size() && r < 40 && c.scan_eps_q16 == 32767)) {
                scanTierScanPartition(pc[r], params, c);
                ++r;
            }
            r0_of[static_cast<size_t>(qi)] = static_cast<uint32_t>(r);
            eps_stageA[static_cast<size_t>(qi)] = c.scan_eps_q16;
        }

        // Parallel Flat-CSR inverted list for tail partitions r >= r0_of[qi].
        std::fill(local_cnt.begin(), local_cnt.end(), 0u);
        #pragma omp parallel num_threads(nt)
        {
            const int tid = omp_get_thread_num();
            const int start = (tid * w) / nt;
            const int end   = ((tid + 1) * w) / nt;
            uint32_t* my_cnt = local_cnt.data() + static_cast<size_t>(tid) * K;
            for (int qi = start; qi < end; ++qi) {
                const auto& pc = ctxs[static_cast<size_t>(qi)].probe_clusters;
                const size_t r0 = r0_of[static_cast<size_t>(qi)];
                for (size_t r = r0; r < pc.size(); ++r) {
                    const uint32_t cid = pc[r];
                    if (cid < K) ++my_cnt[cid];
                }
            }
        }

        touched_cids.clear();
        uint32_t total_refs = 0;
        for (uint32_t cid = 0; cid < K; ++cid) {
            cid_off[cid] = total_refs;
            uint32_t c_sum = 0;
            for (int t = 0; t < nt; ++t) {
                const size_t idx_tk = static_cast<size_t>(t) * K + cid;
                local_off[idx_tk] = total_refs + c_sum;
                c_sum += local_cnt[idx_tk];
            }
            if (c_sum > 0) touched_cids.push_back(cid);
            total_refs += c_sum;
        }
        cid_off[K] = total_refs;
        cid_qis.resize(total_refs);

        if (total_refs > 0) {
            #pragma omp parallel num_threads(nt)
            {
                const int tid = omp_get_thread_num();
                const int start = (tid * w) / nt;
                const int end   = ((tid + 1) * w) / nt;
                uint32_t* my_off = local_off.data() + static_cast<size_t>(tid) * K;
                for (int qi = start; qi < end; ++qi) {
                    const auto& pc = ctxs[static_cast<size_t>(qi)].probe_clusters;
                    const size_t r0 = r0_of[static_cast<size_t>(qi)];
                    for (size_t r = r0; r < pc.size(); ++r) {
                        const uint32_t cid = pc[r];
                        if (cid < K) cid_qis[my_off[cid]++] = static_cast<uint32_t>(qi);
                    }
                }
            }

            const int ntouched = static_cast<int>(touched_cids.size());

            // Stage B: partition-parallel scan across tail partitions using read-only eps_stageA.
            #pragma omp parallel num_threads(nt)
            {
                const int tid = omp_get_thread_num();
                auto& my_surv = thread_surv[static_cast<size_t>(tid)];
                my_surv.clear();
                alignas(32) uint16_t accbuf32[32];

                auto emit_surv = [&](uint32_t qi, uint32_t surv32, const __m256i alo, const __m256i ahi,
                                     const uint32_t* mp) {
                    _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf32),      alo);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf32 + 16), ahi);
                    while (surv32) {
                        const int n = __builtin_ctz(surv32);
                        surv32 &= surv32 - 1;
                        my_surv.emplace_back(qi, (static_cast<uint64_t>(accbuf32[n]) << 32) |
                                                 static_cast<uint64_t>(mp[n]));
                    }
                };

                auto scan_part_qis = [&](const uint8_t* cbase, int total, const std::vector<uint32_t>& members,
                                         const uint32_t* qis, size_t nq_c) {
                    if (total <= 0 || nq_c == 0) return;
                    const int n_blocks32 = (total + 31) / 32;
                    const uint32_t* mbase = members.data();
                    size_t qi_idx = 0;

                    auto run_pair = [&](auto qtag, uint32_t q0, uint32_t q1) {
                        constexpr int QC = decltype(qtag)::value;
                        const RoutingPQLUT& lut0 = ctxs[q0].batch_lut;
                        const RoutingPQLUT& lut1 = ctxs[q1].batch_lut;
                        const int16_t e0 = eps_stageA[q0];
                        const int16_t e1 = eps_stageA[q1];
                        __m256i a0_lo, a0_hi, a1_lo, a1_hi;
                        for (int b = 0; b < n_blocks32; ++b) {
                            if (qi_idx == 0 && b + pf32_dist < n_blocks32) {
                                const uint8_t* pf = cbase + static_cast<size_t>(b + pf32_dist) * blk32_bytes;
                                for (int po = 0; po < blk32_bytes; po += 128)
                                    __builtin_prefetch(pf + po, 0, 3);
                            }
                            const int cnt = std::min(32, total - b * 32);
                            const uint8_t* blk = cbase + static_cast<size_t>(b) * blk32_bytes;
                            uint32_t s0 = 0, s1 = 0;
                            gpq4_scan_block32_2q<QC>(blk, lut0, lut1, e0, e1, valid32_of(cnt),
                                                          s0, s1, a0_lo, a0_hi, a1_lo, a1_hi);
                            const uint32_t* mp = mbase + static_cast<size_t>(b) * 32;
                            if (s0) emit_surv(q0, s0, a0_lo, a0_hi, mp);
                            if (s1) emit_surv(q1, s1, a1_lo, a1_hi, mp);
                        }
                    };

                    auto run_single = [&](auto qtag, uint32_t q0) {
                        constexpr int QC = decltype(qtag)::value;
                        const RoutingPQLUT& lut0 = ctxs[q0].batch_lut;
                        const int16_t e0 = eps_stageA[q0];
                        const __m256i veps = _mm256_set1_epi16(e0);
                        __m256i a0_lo, a0_hi, a1_lo, a1_hi;
                        int b = 0;
                        for (; b + 1 < n_blocks32; b += 2) {
                            if (qi_idx == 0 && b + pf32_dist + 1 < n_blocks32) {
                                const uint8_t* pf0 = cbase + static_cast<size_t>(b + pf32_dist)     * blk32_bytes;
                                const uint8_t* pf1 = cbase + static_cast<size_t>(b + pf32_dist + 1) * blk32_bytes;
                                for (int po = 0; po < blk32_bytes; po += 128) {
                                    __builtin_prefetch(pf0 + po, 0, 3);
                                    __builtin_prefetch(pf1 + po, 0, 3);
                                }
                            }
                            const int c0 = std::min(32, total - b * 32);
                            const int c1 = std::min(32, total - (b + 1) * 32);
                            const uint8_t* blk0 = cbase + static_cast<size_t>(b)     * blk32_bytes;
                            const uint8_t* blk1 = cbase + static_cast<size_t>(b + 1) * blk32_bytes;
                            uint32_t s0 = 0, s1 = 0;
                            gpq4_scan_2block32_q<QC>(blk0, blk1, lut0, e0, valid32_of(c0), valid32_of(c1),
                                                          s0, s1, a0_lo, a0_hi, a1_lo, a1_hi);
                            if (s0) emit_surv(q0, s0, a0_lo, a0_hi, mbase + static_cast<size_t>(b)     * 32);
                            if (s1) emit_surv(q0, s1, a1_lo, a1_hi, mbase + static_cast<size_t>(b + 1) * 32);
                        }
                        if (b < n_blocks32) {
                            const int c0 = std::min(32, total - b * 32);
                            const uint8_t* blk0 = cbase + static_cast<size_t>(b) * blk32_bytes;
                            uint32_t s0 = gpq4_scan_block32_q<QC>(blk0, lut0, veps, valid32_of(c0), a0_lo, a0_hi);
                            if (s0) emit_surv(q0, s0, a0_lo, a0_hi, mbase + static_cast<size_t>(b) * 32);
                        }
                    };

                    for (; qi_idx + 1 < nq_c; qi_idx += 2) {
                        const uint32_t q0 = qis[qi_idx];
                        const uint32_t q1 = qis[qi_idx + 1];
                        const int qm0 = ctxs[q0].batch_lut.q_max;
                        if (qm0 == ctxs[q1].batch_lut.q_max) {
                            if      (qm0 <= 15) run_pair(std::integral_constant<int, 16>{}, q0, q1);
                            else if (qm0 <= 31) run_pair(std::integral_constant<int, 8>{},  q0, q1);
                            else                run_pair(std::integral_constant<int, 4>{},  q0, q1);
                        } else {
                            for (uint32_t qx : {q0, q1}) {
                                const int qmx = ctxs[qx].batch_lut.q_max;
                                if      (qmx <= 15) run_single(std::integral_constant<int, 16>{}, qx);
                                else if (qmx <= 31) run_single(std::integral_constant<int, 8>{},  qx);
                                else                run_single(std::integral_constant<int, 4>{},  qx);
                            }
                        }
                    }
                    if (qi_idx < nq_c) {
                        const uint32_t q0 = qis[qi_idx];
                        const int qm0 = ctxs[q0].batch_lut.q_max;
                        if      (qm0 <= 15) run_single(std::integral_constant<int, 16>{}, q0);
                        else if (qm0 <= 31) run_single(std::integral_constant<int, 8>{},  q0);
                        else                run_single(std::integral_constant<int, 4>{},  q0);
                    }
                };

                #pragma omp for schedule(dynamic, 2) nowait
                for (int ti = 0; ti < ntouched; ++ti) {
                    const uint32_t cid = touched_cids[static_cast<size_t>(ti)];
                    const uint32_t lo  = cid_off[cid];
                    const uint32_t hi  = cid_off[cid + 1];
                    const uint32_t* qis = cid_qis.data() + lo;
                    const size_t nq_c   = static_cast<size_t>(hi - lo);
                    if (cid < scan_flat_n32_.size()) {
                        scan_part_qis(scan_flat_blocks32_.data() + scan_flat_off32_[cid],
                                      scan_flat_n32_[cid], cluster_members_[cid], qis, nq_c);
                    }
                    if (!scan_sec_flat_n32_.empty() && cid < scan_sec_flat_n32_.size()) {
                        scan_part_qis(scan_sec_flat_blocks32_.data() + scan_sec_flat_off32_[cid],
                                      scan_sec_flat_n32_[cid], secondary_cluster_members_[cid], qis, nq_c);
                    }
                }
            }

            // Stage C: merge flat per-thread survivors into per-query scan_acc.
            for (int t = 0; t < nt; ++t) {
                auto& src = thread_surv[static_cast<size_t>(t)];
                for (const auto& kv : src)
                    ctxs[kv.first].scan_acc.push_back(kv.second);
                src.clear();
            }
        }

        // Parallel finalize + fp16 exact rerank.
        #pragma omp parallel for schedule(dynamic, 8) num_threads(nt)
        for (int qi = 0; qi < w; ++qi) {
            out[static_cast<size_t>(base + qi)] = scanTierFinalize(params, ctxs[static_cast<size_t>(qi)]);
        }
    }
#else
    SearchContext ctx;
    for (int qi = 0; qi < nq; ++qi)
        out[static_cast<size_t>(qi)] = searchScanTier(queries[static_cast<size_t>(qi)], params, ctx);
#endif
}

} // namespace ArcFlare
