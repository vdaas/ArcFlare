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

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace ArcFlare {

// α-RNG pruner. Stateless; all parameters are public fields.
class AlphaRNGPruner {
public:
    float alpha_base;  // base strictness (Vamana alpha ≈ 1.2); higher = sparser graph
    float kappa;       // tau-scaling coefficient; 0 disables noise adaptation
    // Angular diversity threshold (cosine of minimum angle between accepted neighbors).
    // Candidate u is pruned if it forms an angle < arccos(angle_cos_threshold) with any
    // already-accepted neighbor v (i.e. they point in nearly the same direction from p).
    // -1.0 = disabled (default, no behavior change from prior versions).
    // Recommended: 0.95 (~18°) for low-dim; 0.90 (~26°) for high-dim.
    float angle_cos_threshold = -1.0f;

    AlphaRNGPruner(float alpha = 1.2f, float kap = 1.0f)
        : alpha_base(alpha), kappa(kap) {}

    // alpha_eff = alpha_base + kappa * tau.
    // Larger tau (higher quantization noise) widens alpha_eff, producing a denser
    // graph to compensate for less reliable sign-distance routing.
    float effectiveAlpha(float tau) const {
        float ae = alpha_base + kappa * tau;
        assert(ae > 0.0f && "alpha_base + kappa*tau must be positive");
        return ae;
    }

    // d(v,u) upper bound below which accepted node v dominates candidate u.
    // Returns <= 0 when d(p,u) is too small relative to tau — callers skip the
    // inner loop in that case, avoiding the dist_fn call entirely.
    float pruningThreshold(float dist_pu, float tau) const {
        float ae = effectiveAlpha(tau);
        return (1.0f / ae) * (dist_pu - (ae + 1.0f) * tau);
    }

    // Prune a sorted candidate list using on-demand inter-node distances.
    // candidates: sorted ascending by d(pivot, candidate).
    // dist_fn: returns d(accepted_v, candidate_u); invoked only when threshold > 0.
    // Used during insert() where inter-node distances are not precomputed.
    std::vector<uint32_t> prune(
        const std::vector<std::pair<uint32_t, float>>& candidates,
        float tau,
        std::function<float(uint32_t, uint32_t)> dist_fn = nullptr) const
    {
        std::vector<uint32_t> accepted;
        accepted.reserve(candidates.size());
        // d(p, accepted[i]) — only populated when angle_cos_threshold >= 0.
        std::vector<float> accepted_dists;
        if (angle_cos_threshold >= 0.0f) accepted_dists.reserve(candidates.size());

        for (auto& [uid, d_pu] : candidates) {
            bool dominated = false;
            if (dist_fn) {
                float threshold = pruningThreshold(d_pu, tau);
                if (threshold > 0.0f) {
                    for (size_t ai = 0; ai < accepted.size(); ++ai) {
                        float d_vu = dist_fn(accepted[ai], uid);
                        if (d_vu < threshold) {
                            dominated = true;
                            break;
                        }
                        // Angle diversity (NSG-style B3): prune u if it lies within
                        // arccos(angle_cos_threshold) of an already-accepted neighbor v.
                        // cos(angle p->u, p->v) via law of cosines:
                        //   cos = (d_pu² + d_pv² - d_vu²) / (2 * d_pu * d_pv)
                        if (angle_cos_threshold >= 0.0f) {
                            float d_pv = accepted_dists[ai];
                            if (d_pu > 0.0f && d_pv > 0.0f) {
                                float cos_a = (d_pu * d_pu + d_pv * d_pv - d_vu * d_vu)
                                              / (2.0f * d_pu * d_pv);
                                if (cos_a > angle_cos_threshold) {
                                    dominated = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (!dominated) {
                accepted.push_back(uid);
                if (angle_cos_threshold >= 0.0f) accepted_dists.push_back(d_pu);
            }
        }
        return accepted;
    }

    // Prune using a precomputed triangular distance table.
    // inter_dists contains, for each candidate i, distances to the accepted nodes
    // at evaluation time: d(accepted[0], cand[i]), d(accepted[1], cand[i]), ...
    // Total entries = sum_{i=0}^{N-1} accepted_count_at_i (triangular layout).
    // Used during rebuild() where all pairwise distances are computed in bulk.
    std::vector<uint32_t> pruneWithDistances(
        const std::vector<std::pair<uint32_t, float>>& candidates,
        const std::vector<float>& inter_dists,
        float tau) const
    {
        std::vector<uint32_t> accepted;
        accepted.reserve(candidates.size());
        // d(p, accepted[i]) — only populated when angle_cos_threshold >= 0.
        std::vector<float> accepted_dists;
        if (angle_cos_threshold >= 0.0f) accepted_dists.reserve(candidates.size());
        size_t inter_idx = 0;

        for (size_t ci = 0; ci < candidates.size(); ++ci) {
            auto [uid, d_pu] = candidates[ci];
            float threshold = pruningThreshold(d_pu, tau);
            bool dominated = false;
            size_t n_accepted = accepted.size();

            if (threshold > 0.0f) {
                for (size_t ai = 0; ai < n_accepted; ++ai) {
                    assert(inter_idx + ai < inter_dists.size() && "inter_dists is too short for the given candidates");
                    float d_vu = inter_dists[inter_idx + ai];
                    if (d_vu < threshold) {
                        dominated = true;
                        break;
                    }
                    // Angle diversity (NSG-style B3): prune u if it lies within
                    // arccos(angle_cos_threshold) of an already-accepted neighbor v.
                    if (angle_cos_threshold >= 0.0f) {
                        float d_pv = accepted_dists[ai];
                        if (d_pu > 0.0f && d_pv > 0.0f) {
                            float cos_a = (d_pu * d_pu + d_pv * d_pv - d_vu * d_vu)
                                          / (2.0f * d_pu * d_pv);
                            if (cos_a > angle_cos_threshold) {
                                dominated = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (!dominated) {
                accepted.push_back(uid);
                if (angle_cos_threshold >= 0.0f) accepted_dists.push_back(d_pu);
            }
            inter_idx += n_accepted;
        }
        return accepted;
    }
};

} // namespace ArcFlare
