// include/arcflare/AlphaRNGPruner.hpp
// α-RNG graph pruner for ArcFlare's Vamana-style index construction.
//
// Implements α-Relative Neighborhood Graph pruning adapted to quantization noise tau.
// Pruning rule: candidate u (at distance d(p,u) from pivot p) is pruned when any
// already-accepted neighbor v satisfies:
//   d(v, u) < pruningThreshold(d(p,u), tau)
//           = (1 / alpha_eff) * (d(p,u) - (alpha_eff + 1) * tau)
// where alpha_eff = alpha_base + kappa * tau.
//
// As quantization noise tau increases, alpha_eff grows, the threshold shrinks, and
// fewer candidates are pruned — yielding a denser graph that compensates for less
// reliable sign-distance routing. kappa=0 reduces this to standard Vamana pruning.
#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace ArcFlare {

// α-RNG pruner. Stateless; all parameters are public fields.
class AlphaRNGPruner {
public:
    float alpha_base; // base strictness (Vamana alpha ≈ 1.2); higher = sparser graph
    float kappa;      // tau-scaling coefficient; 0 disables noise adaptation

    explicit AlphaRNGPruner(float alpha = 1.2f, float kap = 1.0f) : alpha_base(alpha), kappa(kap) {}

    [[nodiscard]] float effectiveAlpha(float tau) const noexcept {
        float ae = alpha_base + kappa * tau;
        assert(ae > 0.0f && "alpha_base + kappa*tau must be positive");
        return ae;
    }

    [[nodiscard]] float pruningThreshold(float dist_pu, float tau) const noexcept {
        float ae = effectiveAlpha(tau);
        return (1.0f / ae) * (dist_pu - (ae + 1.0f) * tau);
    }

    template <class DistFn>
    std::vector<uint32_t> prune(const std::vector<std::pair<uint32_t, float>>& candidates, float tau, DistFn&& dist_fn,
                                size_t max_accepted = SIZE_MAX) const {
        return pruneImpl(
            candidates, tau,
            [&](size_t /*ci*/, size_t /*ai*/, uint32_t accepted_v, uint32_t cand_u) {
                return dist_fn(accepted_v, cand_u);
            },
            [](size_t) {}, max_accepted);
    }

    std::vector<uint32_t> prune(const std::vector<std::pair<uint32_t, float>>& candidates, float /*tau*/,
                                std::nullptr_t = nullptr, size_t max_accepted = SIZE_MAX) const {
        const size_t take = std::min(candidates.size(), max_accepted);
        std::vector<uint32_t> accepted;
        accepted.reserve(take);
        for (size_t i = 0; i < take; ++i) accepted.push_back(candidates[i].first);
        return accepted;
    }

    std::vector<uint32_t> pruneWithDistances(const std::vector<std::pair<uint32_t, float>>& candidates,
                                             const std::vector<float>& inter_dists, float tau,
                                             size_t max_accepted = SIZE_MAX) const {
        size_t inter_idx = 0;
        return pruneImpl(
            candidates, tau,
            [&](size_t /*ci*/, size_t ai, uint32_t /*accepted_v*/, uint32_t /*cand_u*/) {
                assert(inter_idx + ai < inter_dists.size() && "inter_dists is too short for the given candidates");
                return inter_dists[inter_idx + ai];
            },
            [&](size_t n_accepted) { inter_idx += n_accepted; }, max_accepted);
    }

private:
    template <class GetDistFn, class AdvanceFn>
    std::vector<uint32_t> pruneImpl(const std::vector<std::pair<uint32_t, float>>& candidates, float tau,
                                    GetDistFn&& get_dist, AdvanceFn&& on_candidate_done = {},
                                    size_t max_accepted = SIZE_MAX) const {
        const float ae = effectiveAlpha(tau);
        const float inv_ae = 1.0f / ae;
        const float shift = (ae + 1.0f) * tau;
        std::vector<uint32_t> accepted;
        accepted.reserve(std::min(candidates.size(), max_accepted));
        for (size_t ci = 0; ci < candidates.size(); ++ci) {
            if (accepted.size() >= max_accepted) break;
            const auto [uid, d_pu] = candidates[ci];
            const float threshold = inv_ae * (d_pu - shift);
            const size_t n_accepted = accepted.size();
            bool dominated = false;
            if (threshold > 0.0f) {
                for (size_t ai = 0; ai < n_accepted; ++ai) {
                    if (get_dist(ci, ai, accepted[ai], uid) < threshold) {
                        dominated = true;
                        break;
                    }
                }
            }
            if (!dominated) accepted.push_back(uid);
            on_candidate_done(n_accepted);
        }
        return accepted;
    }
};

} // namespace ArcFlare
