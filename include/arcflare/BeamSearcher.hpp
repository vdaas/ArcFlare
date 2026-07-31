// include/arcflare/BeamSearcher.h
// Greedy beam searcher over ArcFlare's SoAGraph proximity graph.
//
// Navigates the graph using signDist (sign-quantized Hamming distance) for fast routing.
// Two adaptive thresholds control the search, both relative to d_k (the running
// k-th nearest distance seen so far):
//   gamma_enq:  skip neighbor u when d(q,u) > (1+gamma_enq)*d_k  — prunes cold branches
//   gamma_term: halt expansion when d(q,x) > (1+gamma_term)*d_k  — stops the outer loop
//
// k_prime_factor controls overexploration: k_prime = k * k_prime_factor candidates
// are kept internally; only the top-k are returned. Higher factor improves recall.
//
// Sign data for neighbors is prefetched PREFETCH_DIST=16 steps ahead during neighbor
// iteration, overlapping sign_mag_data_ DRAM latency with distance computation.
#pragma once

#include "arcflare/SignDistance.hpp"
#include "arcflare/SoAGraph.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include "arcflare/unordered_dense.h"
#include <vector>

namespace ArcFlare {

struct SearchResult {
    uint32_t id;               // SoAGraph node_id
    float    distance;         // final distance after ADC or SQ8 refinement
    float    routing_distance; // signDist from beam routing (before refinement)
};

struct RouteStats {
    uint32_t hop_count = 0;      // nodes popped from the candidate queue
    uint32_t routing_calls  = 0; // signDist evaluations (seeds + expansions)
    uint32_t visited_n = 0;      // total unique nodes touched
};

// Stateless beam searcher — all search state is stack-allocated in route().
class BeamSearcher {
public:
    // Fraction above d_k at which a neighbor is skipped without enqueue.
    // Smaller = more aggressive pruning, fewer signDist calls, lower recall.
    float gamma_enq      = 0.15f;
    // Fraction above d_k at which beam expansion halts.
    // Larger = more thorough search, better recall, more signDist calls.
    float gamma_term     = 0.35f;
    // Overexploration multiplier: keeps k_prime = k * k_prime_factor candidates
    // internally, returning only top-k. Improves recall without changing k.
    float k_prime_factor = 2.0f;

    // Beam-search the graph and return up to k_prime node IDs sorted ascending by signDist.
    // query_bq: interleaved sign+magnitude words from SignQuantizer::encode(),
    //           length = 2 * graph.words() uint64_t.
    // k: result count target; internal pool size is k * k_prime_factor.
    // entry_points: seed nodes injected by Index (cluster members or global entry points).
    // max_visits: cap on nodes expanded (0 = unlimited). Use during graph construction
    //             to bound build time; set 0 at query time for full traversal.
    // Caller re-ranks results with tier-1/tier-2 ADC or SQ8 exact distances.
    std::vector<uint32_t> route(
        const uint64_t* query_bq,
        int k,
        const SoAGraph& graph,
        const std::vector<uint32_t>& entry_points,
        RouteStats* stats = nullptr,
        int max_visits = 0) const
    {
        const int k_prime = static_cast<int>(k * k_prime_factor);
        if (k <= 0) return {};
        if (k_prime <= 0) return {};
        const int words   = graph.words();
        const int D       = words * 64;

        using Entry = std::pair<float, uint32_t>;

        // cand_heap: min-heap of candidates to expand; always processes the closest first.
        // Reserved upfront to avoid reallocations.
        std::vector<Entry> cand_heap;
        cand_heap.reserve(static_cast<size_t>(k_prime));
        auto cand_push = [&](Entry e) {
            cand_heap.push_back(e);
            std::push_heap(cand_heap.begin(), cand_heap.end(), std::greater<Entry>{});
        };
        auto cand_pop = [&]() {
            std::pop_heap(cand_heap.begin(), cand_heap.end(), std::greater<Entry>{});
            cand_heap.pop_back();
        };

        // result_heap: max-heap capped at k_prime; evicts worst when full.
        // Reserved upfront to avoid reallocations.
        std::vector<Entry> result_heap;
        result_heap.reserve(static_cast<size_t>(k_prime));
        auto result_push = [&](Entry e) {
            result_heap.push_back(e);
            std::push_heap(result_heap.begin(), result_heap.end());
        };
        auto result_pop = [&]() {
            std::pop_heap(result_heap.begin(), result_heap.end());
            result_heap.pop_back();
        };
        auto result_top = [&]() -> const Entry& {
            return result_heap.front();
        };

        // dk_arr: flat max-heap of top-k distances seen; front() = current d_k.
        // Fixed capacity reserved upfront — no reallocations for k<=10 typical case.
        std::vector<float> dk_arr;
        dk_arr.reserve(static_cast<size_t>(k));
        auto dk_push = [&](float v) {
            dk_arr.push_back(v);
            std::push_heap(dk_arr.begin(), dk_arr.end());
        };
        auto dk_pop = [&]() {
            std::pop_heap(dk_arr.begin(), dk_arr.end());
            dk_arr.pop_back();
        };

        ankerl::unordered_dense::set<uint32_t> visited;
        visited.reserve(entry_points.size() * 16);

        float d_k = std::numeric_limits<float>::infinity();

        auto update_dk = [&](float dist) {
            if (dk_arr.size() < static_cast<size_t>(k)) {
                dk_push(dist);
                if (dk_arr.size() == static_cast<size_t>(k))
                    d_k = dk_arr.front();
            } else if (dist < dk_arr.front()) {
                dk_pop();
                dk_push(dist);
                d_k = dk_arr.front();
            }
        };

        for (uint32_t ep : entry_points) {
            if (ep >= static_cast<uint32_t>(graph.size()) || graph.isTombstone(ep))
                continue;
            if (visited.count(ep)) continue;
            float d = signDist(query_bq, graph.getNodeSign(ep), words, D);
            if (stats) ++stats->routing_calls;
            cand_push({d, ep});
            visited.insert(ep);
        }

        while (!cand_heap.empty()) {
            auto [dist_qx, x] = cand_heap.front();
            cand_pop();
            if (stats) ++stats->hop_count;

            // Termination: best remaining candidate is beyond the gamma_term frontier.
            if (dk_arr.size() >= static_cast<size_t>(k) &&
                dist_qx > (1.0f + gamma_term) * d_k) {
                break;
            }

            // Hard cap on visited nodes — used during graph construction to bound
            // build time when the graph is large and fully connected.
            if (max_visits > 0 && static_cast<int>(visited.size()) >= max_visits)
                break;

            if (result_heap.size() < static_cast<size_t>(k_prime)) {
                result_push({dist_qx, x});
                update_dk(dist_qx);
            } else if (dist_qx < result_top().first) {
                result_pop();
                result_push({dist_qx, x});
                update_dk(dist_qx);
            }

            auto neighbors = graph.getNeighbors(x);
            constexpr int PREFETCH_DIST = 16;
            for (size_t ni = 0; ni < neighbors.size(); ++ni) {
                uint32_t u = neighbors[ni];
                // Prefetch sign data for a future neighbor to overlap DRAM latency
                // with the current signDist computation.
                if (ni + PREFETCH_DIST < neighbors.size()) {
                    uint32_t nxt = neighbors[ni + PREFETCH_DIST];
                    __builtin_prefetch(graph.getNodeSign(nxt), 0, 1);
                }
                if (graph.isTombstone(u)) continue;
                if (visited.count(u)) continue;
                visited.insert(u);

                float d_qu = signDist(query_bq, graph.getNodeSign(u), words, D);
                if (stats) ++stats->routing_calls;

                // Skip neighbors too far from the current k-th nearest frontier.
                if (dk_arr.size() >= static_cast<size_t>(k) &&
                    d_qu > (1.0f + gamma_enq) * d_k) {
                    continue;
                }

                cand_push({d_qu, u});
            }

            // Overflow backlinks (online-inserted nodes). No co-located codes exist for
            // these, so score via getNodeSign(). Gated on hasAnyOverflow() → zero cost on
            // a static index.
            if (graph.hasAnyOverflow()) {
                auto ov = graph.getOverflow(x);
                for (size_t oi = 0; oi < ov.size(); ++oi) {
                    uint32_t u = ov[oi];
                    if (u >= static_cast<uint32_t>(graph.size()) || graph.isTombstone(u)) continue;
                    if (visited.count(u)) continue;
                    visited.insert(u);
                    float d_qu = signDist(query_bq, graph.getNodeSign(u), words, D);
                    if (stats) ++stats->routing_calls;
                    if (dk_arr.size() >= static_cast<size_t>(k) &&
                        d_qu > (1.0f + gamma_enq) * d_k)
                        continue;
                    cand_push({d_qu, u});
                }
            }
        }

        std::vector<Entry> rv;
        rv.reserve(result_heap.size());
        while (!result_heap.empty()) {
            rv.push_back(result_top());
            result_pop();
        }
        std::sort(rv.begin(), rv.end());

        if (stats) stats->visited_n = static_cast<uint32_t>(visited.size());

        std::vector<uint32_t> ids;
        ids.reserve(rv.size());
        for (auto& [d, id] : rv) ids.push_back(id);
        return ids;
    }

    // SymphonyQG-style beam search using co-located neighbor codes for cache efficiency.
    // Each node's neighbors' sign_mag codes are stored contiguously in graph, so the inner
    // loop walks sequential memory instead of making random accesses into sign_mag_data_.
    // Falls back to standard route() if neighbor codes have not been built.
    std::vector<uint32_t> route_colocated(
        const uint64_t* query_bq,
        int k,
        const SoAGraph& graph,
        const std::vector<uint32_t>& entry_points,
        RouteStats* stats = nullptr,
        int max_visits = 0) const
    {
        if (!graph.hasNeighborCodes()) {
            return route(query_bq, k, graph, entry_points, stats, max_visits);
        }

        const int k_prime = static_cast<int>(k * k_prime_factor);
        if (k <= 0 || k_prime <= 0) return {};
        const int words = graph.words();
        const int D     = words * 64;

        using Entry = std::pair<float, uint32_t>;

        // cand_heap: min-heap of candidates to expand; reserved upfront.
        std::vector<Entry> cand_heap;
        cand_heap.reserve(static_cast<size_t>(k_prime));
        auto cand_push = [&](Entry e) {
            cand_heap.push_back(e);
            std::push_heap(cand_heap.begin(), cand_heap.end(), std::greater<Entry>{});
        };
        auto cand_pop = [&]() {
            std::pop_heap(cand_heap.begin(), cand_heap.end(), std::greater<Entry>{});
            cand_heap.pop_back();
        };

        // result_heap: max-heap capped at k_prime; reserved upfront.
        std::vector<Entry> result_heap;
        result_heap.reserve(static_cast<size_t>(k_prime));
        auto result_push = [&](Entry e) {
            result_heap.push_back(e);
            std::push_heap(result_heap.begin(), result_heap.end());
        };
        auto result_pop = [&]() {
            std::pop_heap(result_heap.begin(), result_heap.end());
            result_heap.pop_back();
        };
        auto result_top = [&]() -> const Entry& {
            return result_heap.front();
        };

        // dk_arr: flat max-heap of top-k distances; front() = current d_k.
        std::vector<float> dk_arr;
        dk_arr.reserve(static_cast<size_t>(k));
        auto dk_push = [&](float v) {
            dk_arr.push_back(v);
            std::push_heap(dk_arr.begin(), dk_arr.end());
        };
        auto dk_pop = [&]() {
            std::pop_heap(dk_arr.begin(), dk_arr.end());
            dk_arr.pop_back();
        };

        ankerl::unordered_dense::set<uint32_t> visited;
        visited.reserve(entry_points.size() * 16);

        float d_k = std::numeric_limits<float>::infinity();

        auto update_dk = [&](float dist) {
            if (dk_arr.size() < static_cast<size_t>(k)) {
                dk_push(dist);
                if (dk_arr.size() == static_cast<size_t>(k))
                    d_k = dk_arr.front();
            } else if (dist < dk_arr.front()) {
                dk_pop();
                dk_push(dist);
                d_k = dk_arr.front();
            }
        };

        for (uint32_t ep : entry_points) {
            if (ep >= static_cast<uint32_t>(graph.size()) || graph.isTombstone(ep)) continue;
            if (visited.count(ep)) continue;
            float d = signDist(query_bq, graph.getNodeSign(ep), words, D);
            if (stats) ++stats->routing_calls;
            cand_push({d, ep});
            visited.insert(ep);
        }

        int no_improvement_count = 0;
        const int no_improvement_limit = k_prime * 2;

        while (!cand_heap.empty()) {
            auto [dist_qx, x] = cand_heap.front();
            cand_pop();
            if (stats) ++stats->hop_count;

            if (dk_arr.size() >= static_cast<size_t>(k) &&
                dist_qx > (1.0f + gamma_term) * d_k) break;
            if (max_visits > 0 && static_cast<int>(visited.size()) >= max_visits) break;

            bool improved = false;
            if (result_heap.size() < static_cast<size_t>(k_prime)) {
                result_push({dist_qx, x}); update_dk(dist_qx); improved = true;
            } else if (dist_qx < result_top().first) {
                result_pop(); result_push({dist_qx, x}); update_dk(dist_qx); improved = true;
            }
            no_improvement_count = improved ? 0 : no_improvement_count + 1;
            if (no_improvement_count >= no_improvement_limit) break;

            auto neighbors = graph.getNeighbors(x);
            // Co-located codes: sequential memory — no random access into sign_mag_data_
            const uint64_t* nbr_codes = graph.getNeighborCodes(x);
            const size_t n_nbrs = neighbors.size();
            const size_t wstride = static_cast<size_t>(words) * 2;

            // Smaller prefetch distance than standard route(): codes are already sequential,
            // so L2 hardware prefetcher handles most of the latency hiding automatically.
            constexpr int PREFETCH_DIST = 8;
            for (size_t ni = 0; ni < n_nbrs; ++ni) {
                uint32_t u = neighbors[ni];
                if (ni + PREFETCH_DIST < n_nbrs) {
                    __builtin_prefetch(nbr_codes + (ni + PREFETCH_DIST) * wstride, 0, 1);
                }
                if (graph.isTombstone(u)) continue;
                if (visited.count(u)) continue;
                visited.insert(u);

                // Use co-located code directly — no random access to sign_mag_data_
                const uint64_t* u_code = nbr_codes + ni * wstride;
                float d_qu = signDist(query_bq, u_code, words, D);
                if (stats) ++stats->routing_calls;

                if (dk_arr.size() >= static_cast<size_t>(k) &&
                    d_qu > (1.0f + gamma_enq) * d_k) continue;
                cand_push({d_qu, u});
            }

            // Overflow backlinks: no co-located codes, score via getNodeSign().
            if (graph.hasAnyOverflow()) {
                auto ov = graph.getOverflow(x);
                for (size_t oi = 0; oi < ov.size(); ++oi) {
                    uint32_t u = ov[oi];
                    if (u >= static_cast<uint32_t>(graph.size()) || graph.isTombstone(u)) continue;
                    if (visited.count(u)) continue;
                    visited.insert(u);
                    float d_qu = signDist(query_bq, graph.getNodeSign(u), words, D);
                    if (stats) ++stats->routing_calls;
                    if (dk_arr.size() >= static_cast<size_t>(k) &&
                        d_qu > (1.0f + gamma_enq) * d_k) continue;
                    cand_push({d_qu, u});
                }
            }
        }

        std::vector<Entry> rv;
        rv.reserve(result_heap.size());
        while (!result_heap.empty()) { rv.push_back(result_top()); result_pop(); }
        std::sort(rv.begin(), rv.end());
        if (stats) stats->visited_n = static_cast<uint32_t>(visited.size());
        std::vector<uint32_t> ids;
        ids.reserve(rv.size());
        for (auto& [d, id] : rv) ids.push_back(id);
        return ids;
    }
};

} // namespace ArcFlare
