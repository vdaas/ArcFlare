// src/IndexInternal.hpp
// Internal helpers shared across ArcFlareIndex translation units (Index*.cpp).
#pragma once

#include "arcflare/Index.hpp"
#include "arcflare/SIMDUtils.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace ArcFlare {

// Single registry of ArcFlareIndex per-node optional stores (everything except raw_flat_,
// which is structural and handled explicitly).
#define AF_INDEX_PER_NODE_STORES(X)                                                                                    \
    X(has_routing_pq_, routing_pq_codes_, (size_t)routingPQM(), "routing_pq_codes_")                                   \
    X(has_routing_pq_, routing_pq_norm_sq_, (size_t)1, "routing_pq_norm_sq_")                                          \
    X(!id_to_external_.empty(), id_to_external_, (size_t)1, "id_to_external_")                                         \
    X(has_sq4u_&& sq4u_stride_ > 0, sq4u_rec_, (size_t)sq4u_stride_, "sq4u_rec_")

inline void extendExternalIdentity(std::vector<uint32_t>& id_to_ext, size_t n_nodes, uint32_t& next_ext_id) {
    if (id_to_ext.empty()) return;
    if (next_ext_id == 0) {
        uint32_t mx = 0;
        for (uint32_t v : id_to_ext) {
            if (v != UINT32_MAX && v >= mx) mx = v + 1u;
        }
        next_ext_id = mx;
    }
    if (id_to_ext.size() >= n_nodes) return;
    const size_t old = id_to_ext.size();
    id_to_ext.resize(n_nodes);
    for (size_t i = old; i < n_nodes; ++i) id_to_ext[i] = next_ext_id++;
}

struct UpperRawDist {
    const uint16_t* raw = nullptr;
    int D = 0;
    bool angular = false;
    uint32_t cached = HnswUpper::kNone;
    std::vector<float> q;
    UpperRawDist() = default;
    UpperRawDist(const uint16_t* r, int d, bool ang) : raw(r), D(d), angular(ang), q(static_cast<size_t>(d)) {}
    float operator()(uint32_t a, uint32_t b) {
        if (!raw) return std::numeric_limits<float>::max();
        if (a != cached) {
            const uint16_t* row = raw + static_cast<size_t>(a) * D;
            for (int j = 0; j < D; ++j) q[static_cast<size_t>(j)] = fp16_to_float(row[j]);
            cached = a;
        }
        const uint16_t* x = raw + static_cast<size_t>(b) * D;
        return angular ? 1.0f - ip_f32_fp16(q.data(), x, D) : l2_sq_f32_fp16(q.data(), x, D);
    }
};

inline bool upperRowEligible(const uint16_t* raw, int D, bool angular, uint32_t id) {
    if (!angular) return true;
    const uint16_t* row = raw + static_cast<size_t>(id) * D;
    float n2 = 0.f;
    for (int j = 0; j < D; ++j) {
        const float f = fp16_to_float(row[j]);
        n2 += f * f;
    }
    return n2 >= 1e-12f;
}

inline bool encodeRawU8Row(const uint16_t* src, int D, const uint32_t* perm, int8_t* dst, int32_t& nsq) {
    int32_t acc = 0;
    for (int d = 0; d < D; ++d) {
        const float v = fp16_to_float(src[perm ? perm[static_cast<size_t>(d)] : static_cast<size_t>(d)]);
        if (!(v >= 0.f && v <= 255.f) || v != std::floor(v)) return false;
        const int iv = static_cast<int>(v);
        dst[d] = static_cast<int8_t>(iv - 128);
        acc += iv * iv;
    }
    nsq = acc;
    return true;
}

inline void write_flat_topk(const std::vector<SearchResult>& results, int k_out, uint32_t* flat_ids,
                            float* flat_dists) noexcept {
    if (!flat_ids || k_out <= 0) return;
    const int got = std::min(k_out, static_cast<int>(results.size()));
    for (int i = 0; i < got; ++i) {
        flat_ids[i] = results[static_cast<size_t>(i)].id;
        if (flat_dists) flat_dists[i] = results[static_cast<size_t>(i)].distance;
    }
    for (int i = got; i < k_out; ++i) {
        flat_ids[i] = UINT32_MAX;
        if (flat_dists) flat_dists[i] = std::numeric_limits<float>::max();
    }
}

// Shared cold/dynamic best-first beam loop (used by sq4uInsertCandidates*, searchPagedImpl, searchDiskRerank).
template <class PrefetchAdjFn, class GatherNbrsFn, class ScoreBatchFn>
inline void runColdBestFirstBeam(size_t efs, std::vector<std::pair<float, uint32_t>>& cand,
                                 std::vector<std::pair<float, uint32_t>>& res, std::vector<uint32_t>& batch_ids,
                                 std::vector<float>& batch_dists, PrefetchAdjFn&& prefetch_adj,
                                 GatherNbrsFn&& gather_unvis_nbrs, ScoreBatchFn&& score_batch) {
    using Entry = std::pair<float, uint32_t>;
    auto cand_push = [&](Entry e) {
        cand.push_back(e);
        std::push_heap(cand.begin(), cand.end(), std::greater<Entry>{});
    };
    auto res_push = [&](Entry e) {
        res.push_back(e);
        std::push_heap(res.begin(), res.end());
    };
    while (!cand.empty()) {
        const Entry top = cand.front();
        std::pop_heap(cand.begin(), cand.end(), std::greater<Entry>{});
        cand.pop_back();
        if (res.size() >= efs && top.first > res.front().first) break;
        const uint32_t x = top.second;
        if (!cand.empty()) prefetch_adj(cand.front().second);

        batch_ids.clear();
        gather_unvis_nbrs(x, batch_ids);
        const int cnt = static_cast<int>(batch_ids.size());
        if (cnt == 0) continue;
        batch_dists.resize(static_cast<size_t>(cnt));
        score_batch(batch_ids.data(), cnt, batch_dists.data());
        for (int i = 0; i < cnt; ++i) {
            const float d = batch_dists[static_cast<size_t>(i)];
            if (res.size() < efs || d < res.front().first) {
                const uint32_t u = batch_ids[static_cast<size_t>(i)];
                cand_push({d, u});
                res_push({d, u});
                if (res.size() > efs) {
                    std::pop_heap(res.begin(), res.end());
                    res.pop_back();
                }
            }
        }
    }
    std::sort(res.begin(), res.end());
}

} // namespace ArcFlare
