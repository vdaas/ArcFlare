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
#if defined(AF_PROFILE)
#  include <atomic>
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
    const float    lambda = 1.5f;   // SOAR orthogonality amplification (orthogonal mode)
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
    cluster_members_once_ = std::make_unique<std::once_flag>();
    cluster_members_.clear();
    cluster_neighbors_.clear();
    cluster_local_blocks_.clear();
    cluster_secondary_local_blocks_.clear();
    secondary_cluster_members_.clear();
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
                              g_scantier_rerank_ns{0}, g_scantier_calls{0};
// Prints a running per-query-mean summary roughly every 2000 queries. `added_calls` may be >1
// (batch path adds a whole chunk at once), so this checks whether the running total CROSSED a
// multiple of 2000 rather than testing `c % 2000 == 0` (which a multi-query increment could
// step over and never land on exactly).
static void scanTierProfilePrint(uint64_t added_calls) {
    const uint64_t prev = g_scantier_calls.fetch_add(added_calls);
    const uint64_t c    = prev + added_calls;
    if (prev / 2000 == c / 2000) return;
    const double inv = 1e3 * static_cast<double>(c);
    fprintf(stderr,
        "[scan_tier prof] n=%llu  route=%.1fus  scan=%.1fus  rerank=%.1fus  (per-query mean)\n",
        (unsigned long long)c,
        static_cast<double>(g_scantier_route_ns.load()) / inv,
        static_cast<double>(g_scantier_scan_ns.load()) / inv,
        static_cast<double>(g_scantier_rerank_ns.load()) / inv);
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
    ctx.q_padded.assign(static_cast<size_t>(D), 0.f);
    std::copy(q_src, q_src + std::min(D_orig, D), ctx.q_padded.begin());
    const float* q_ptr = ctx.q_padded.data();   // fp32 query for exact fp16 rerank
    ctx.q_rot.resize(static_cast<size_t>(D));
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
    kmeans_->nearest_n_fp16(ctx.q_rot.data(), n_probe, probe_clusters.data(), pd_out);

    // Adaptive n_probe: trim tail probe clusters whose centroid distance exceeds
    // dist[0] * (1 + adaptive_probe_ratio). Same pattern as the beam path
    // (Index.cpp:2204-2217). Callers must use probe_clusters.size() as the probe count from
    // here on (not a separately-tracked n_probe local) -- this function no longer exposes an
    // n_probe output, only the (possibly trimmed) probe_clusters vector itself.
    if (params.adaptive_probe_ratio > 0.0f && !ctx.probe_dists.empty() &&
        probe_clusters.size() > 1) {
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

    // --- dist-mode LUT16 (batch scan estimates are approximate L2² directly) ------
    ctx.batch_ip.resize(static_cast<size_t>(routingPQM()) * ROUTING_PQ_K);
    (void)buildGlobalLUT16(query, ctx.batch_lut, ctx, ctx.batch_ip.data(), /*dist_lut=*/true);

    // --- Dynamic-ε top-N: bounded max-heap over ctx.scored -----------------------
    const int cap = params.scan_reorder;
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
void ArcFlareIndex::scanTierScanPartition(uint32_t cid, const SearchParameters& params,
                                           SearchContext& ctx) const {
    if (cid >= cluster_local_blocks_.size()) return;
    const int cap = params.scan_reorder;
    if (cap <= 0) return;
    auto& heap = ctx.scored;
    const RoutingPQLUT& lut = ctx.batch_lut;
    const float lut_scale = lut.scale;
    const float lut_toff  = lut.total_offset;
    assert(lut_scale > 0.f);   // gpq4_build_lut guarantees scale = max(range/255, 1) > 0

    // K1: int16-quantized epsilon for the fast-path block filter. f = acc*scale + toff
    // is the approximate L2², so  f < eps  ⟺  acc < (eps - toff)/scale  (scale > 0 by
    // gpq4_build_lut construction). eps_q16 is the int16 boundary; blocks whose 16 raw
    // uint16 accumulators all exceed it are rejected with one vpcmpgtw + movemask and
    // never float-converted. Recomputed only when eps changes (inside push_cand).
    float eps = (static_cast<int>(heap.size()) >= cap)
                    ? heap.front().score : std::numeric_limits<float>::infinity();
    int16_t eps_q16 = 32767;                       // eps == inf → admit every lane
    auto requantize_eps = [&]() {
        if (!std::isfinite(eps)) { eps_q16 = 32767; return; }
        // +1 conservative slack: guarantees eps_q16 >= ceil((eps-toff)/scale), so the
        // int16 filter is a strict superset of {f < eps} and never drops a true survivor.
        // F1/Step0 note: this slack also still covers the f == eps boundary under the
        // (score,id) full-order tie-break below -- the int16 filter only decides whether a
        // BLOCK gets float-converted at all (a coarse, conservative admit/reject), never the
        // final keep/evict decision between two candidates of equal approx score. That exact
        // decision is made in push_cand() using the full (float d, id) pair against
        // heap.front(), so a same-eps candidate is never wrongly dropped by this quantized
        // pre-filter -- it is always let through to the precise comparison.
        double t = ((double)eps - (double)lut_toff) / (double)lut_scale;
        double q = std::ceil(t) + 1.0;
        if (q >= 32767.0)  eps_q16 = 32767;
        else if (q < 0.0)  eps_q16 = -1;           // eps below the min possible score → reject all
        else               eps_q16 = static_cast<int16_t>(q);
    };
    if (std::isfinite(eps)) requantize_eps();

    // F1/Step0: (score,id) lexicographic full order, NOT just score. front() is the "worst"
    // survivor under this order: highest score, and among score ties, highest id. This means
    // among exact-score ties the heap always keeps the SMALLEST id (deterministic, scan-order-
    // independent) -- required because the previous tie-break (arrival-order-dependent "first
    // seen wins") is not a valid total order and made bit-identical results across differing
    // partition scan orders (this task's Step 2 batch reordering) mathematically impossible.
    auto cmp = [](const SeedScore& a, const SeedScore& b) {
        return a.score < b.score || (a.score == b.score && a.id < b.id);
    };
    auto push_cand = [&](float d, uint32_t id) {
        if (static_cast<int>(heap.size()) < cap) {
            heap.push_back({d, id});
            std::push_heap(heap.begin(), heap.end(), cmp);
            if (static_cast<int>(heap.size()) == cap) { eps = heap.front().score; requantize_eps(); }
        } else {
            const SeedScore& w = heap.front();
            // Full-order strictly-better check: smaller score always wins; on an exact score
            // tie, the smaller id wins (matches cmp's tie-break so the heap content converges
            // to the same set regardless of insertion order).
            const bool better = (d < w.score) || (d == w.score && id < w.id);
            if (better) {
                std::pop_heap(heap.begin(), heap.end(), cmp);
                heap.back() = {d, id};
                std::push_heap(heap.begin(), heap.end(), cmp);
                eps = heap.front().score; requantize_eps();
            }
        }
    };

    const int M_rpq     = routingPQM();
    const int blk_bytes = ((M_rpq + 1) / 2) * 16;
    // Round-5C: tunable block-ahead (params.scan_pf_dist > tune > 12). Every block prefetch
    // below is guarded (`b + PF_DIST < n_blocks`) before pointer math → clamp-safe. B1 found
    // this contiguous scan load-latency-bound, so the tuner is expected to keep the default.
    const int PF_DIST = af_resolve_pfah(params.scan_pf_dist, prefetch_tune_.scan_pf_dist,
                                        prefetch_tune_.active, 12);

#if defined(__AVX2__)
    // K1 early-termination fast path. gpq4_scan_block_i16_et (AVX-512BW 2-plane/iter on
    // Ice Lake, else AVX2 1-plane/iter) accumulates the block's
    // code sum in chunks; because dist-LUT entries are >= 0 the partial sum is a lower
    // bound, so a block whose partial already exceeds eps_q for all 16 lanes is rejected
    // WITHOUT touching the remaining planes (the dominant vpshufb cost). It returns the
    // survivor bitmask + full acc for survivors; push_cand re-checks f < eps exactly, so
    // results stay bit-identical to the full-accumulation float path.
    alignas(32) int16_t accbuf[16];
    auto push_survivors = [&](uint32_t surv, const __m256i acc16, const uint32_t* mp) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf), acc16);
        while (surv) {
            int b = __builtin_ctz(surv);
            surv &= surv - 1;
            int n = b >> 1;
            float f = static_cast<float>(static_cast<uint16_t>(accbuf[n])) * lut_scale + lut_toff;
            push_cand(f, mp[n]);
        }
    };
    auto valid_of = [](int cnt) -> uint32_t {
        return (cnt >= 16) ? 0x55555555u : ((1u << (2 * cnt)) - 1u) & 0x55555555u;
    };
    // Per-block early termination. A 4-block lockstep variant was measured slower here:
    // a quad can only bail when ALL four blocks reject, so one surviving lane forces the
    // full plane sweep on its three neighbours. Independent per-block exit wins because
    // members are distance-sorted (far blocks reject after the first chunk, on their own).
    auto scan_one = [&](const std::vector<uint8_t>& blocks,
                        const std::vector<uint32_t>& members) {
        const int total = static_cast<int>(members.size());
        if (total == 0 || blocks.empty()) return;
        const int n_blocks   = (total + 15) / 16;
        const uint8_t* base  = blocks.data();
        const uint32_t* mbase = members.data();
        __m256i acc;
        for (int b = 0; b < n_blocks; ++b) {
            if (b + PF_DIST < n_blocks) {
                const uint8_t* pf = base + static_cast<size_t>(b + PF_DIST) * blk_bytes;
                __builtin_prefetch(pf, 0, 1);
                __builtin_prefetch(pf + 512, 0, 1);
            }
            const int cnt = std::min(16, total - b * 16);
            const __m256i veps_q = _mm256_set1_epi16(eps_q16);
            uint32_t surv = gpq4_scan_block_i16_et(
                base + static_cast<size_t>(b) * blk_bytes, lut, veps_q, valid_of(cnt), acc);
            if (surv) push_survivors(surv, acc, mbase + static_cast<size_t>(b) * 16);
        }
    };
#else
    // Scalar / non-AVX2 fallback: float-convert every block then epsilon-compare.
    // F1/Step0: prefilter relaxed from `< eps` to `<= eps` -- a candidate exactly tied with
    // the current worst survivor's score must still reach push_cand(), because push_cand's
    // full (score,id) order may prefer it (smaller id) over the current heap.front(). The
    // precise keep/evict decision is push_cand's full-order comparison, not this prefilter;
    // this prefilter only needs to be a superset of "could possibly be admitted".
    auto consume_block = [&](const float* bip, const uint32_t* mp, int cnt) {
        for (int i = 0; i < cnt; ++i)
            if (bip[i] <= eps) push_cand(bip[i], mp[i]);
    };
    auto scan_one = [&](const std::vector<uint8_t>& blocks,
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
#endif

    scan_one(cluster_local_blocks_[cid], cluster_members_[cid]);
    if (!cluster_secondary_local_blocks_.empty() && cid < cluster_secondary_local_blocks_.size())
        scan_one(cluster_secondary_local_blocks_[cid], secondary_cluster_members_[cid]);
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
            auto ex = [&](const SeedScore& e){ return l2_sq_f32_fp16(q_ptr, raw_flat_.data() + (size_t)e.id * Draw, Draw); };
            const int W = std::min<int>(100, (int)s.size());
            double near_ex = 0, far_ex = 0;
            for (int i = 0; i < W; ++i) { near_ex += ex(s[i]); far_ex += ex(s[s.size()-1-i]); }
            fprintf(stderr, "[scancorr] scanned=%zu approx[min=%.4f max=%.4f mean=%.4f std=%.4f]  "
                    "mean_exactL2: nearest100=%.4f farthest100=%.4f\n",
                    s.size(), s.front().score, s.back().score, amean, std::sqrt(avar),
                    near_ex / W, far_ex / W);
        }
    }

    // F1/Step0 (4): sort survivors by id ascending now that the heap is finalized (scan loop
    // done). The rerank stage below dispatches candidates into 8x/4x/1x SIMD batches by their
    // POSITION in `heap`, which previously depended on partition scan order (arrival order
    // into the max-heap). Fixing the order here makes the rerank batching -- and therefore the
    // final id-sort applied by the SOAR dedup step and the closing partial_sort -- a pure
    // function of the candidate SET, independent of which order partitions were scanned in
    // (required for Step 2's batch reordering to stay bit-identical to the single-query path).
    std::sort(heap.begin(), heap.end(),
              [](const SeedScore& a, const SeedScore& b) { return a.id < b.id; });

    // --- fp16 exact rerank of the <=cap survivors (SEED_PFAH prefetch, 8x batches) -
    const size_t ns = heap.size();
    if (ns == 0) return {};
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
            if (static_cast<size_t>(s.id) * Draw + Draw <= raw_flat_.size())
                s.score = l2_sq_f32_fp16(q_ptr, raw_flat_.data() + static_cast<size_t>(s.id) * Draw, Draw);
            else
                s.score = std::numeric_limits<float>::infinity();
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
            } else {
                for (int kk = 0; kk < 8; ++kk) rerank_one(ni + kk);
            }
        }
        for (; ni + 4 <= ns; ni += 4) {
            for (int kk = 0; kk < 4; ++kk) pf_seed(ni + SEED_PFAH + kk);
            if (in_range(ni) && in_range(ni+1) && in_range(ni+2) && in_range(ni+3)) {
                l2_sq_f32_fp16_4x(q_ptr,
                    raw_flat_.data() + static_cast<size_t>(heap[ni  ].id) * Draw,
                    raw_flat_.data() + static_cast<size_t>(heap[ni+1].id) * Draw,
                    raw_flat_.data() + static_cast<size_t>(heap[ni+2].id) * Draw,
                    raw_flat_.data() + static_cast<size_t>(heap[ni+3].id) * Draw,
                    Draw, bd);
                for (int kk = 0; kk < 4; ++kk) heap[ni + kk].score = bd[kk];
            } else {
                for (int kk = 0; kk < 4; ++kk) rerank_one(ni + kk);
            }
        }
        for (; ni < ns; ++ni) rerank_one(ni);
    }

    // SOAR can surface the same node via both its primary and a secondary partition.
    // Dedup by id (equal ids carry the identical fp16 score) only when SOAR is active.
    const bool have_secondary = !cluster_secondary_local_blocks_.empty();
    if (have_secondary) {
        std::sort(heap.begin(), heap.end(), [](const SeedScore& a, const SeedScore& b) {
            return a.id < b.id || (a.id == b.id && a.score < b.score);
        });
        heap.erase(std::unique(heap.begin(), heap.end(),
                       [](const SeedScore& a, const SeedScore& b) { return a.id == b.id; }),
                   heap.end());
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
        out.push_back({id, std::sqrt(std::max(0.f, sq)), sq});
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

    scanTierPrepare(query, params, ctx);
#if defined(AF_PROFILE)
    g_scantier_route_ns += _lap();
#endif

    for (uint32_t cid : ctx.probe_clusters)
        scanTierScanPartition(cid, params, ctx);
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
    for (uint32_t cid : t_touched)
        for (uint32_t qi : t_qis_for_cid[cid])
            scanTierScanPartition(cid, params, ctxs[qi]);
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

} // namespace ArcFlare
