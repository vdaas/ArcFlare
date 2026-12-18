// include/arcflare/SmallN.hpp
//
// Small-N repair for ArcFlareIndex::insertBatch(). Own translation unit (src/SmallN.cpp) on purpose: insertBatch()
// only constructs the guard below, so the search and build hot paths keep byte-identical machine code.
//
// Why: insertBatch() adds a batch under one lock, re-picks entry_points_ from ALL nodes (including the batch, which
// has no edges yet) and searches each new node's neighbors from those entries. When the index holds few nodes, most
// entries are edgeless batch nodes, route() returns nothing, and the new nodes get neither forward edges nor
// backlinks (unreachable, recall far below 1 on a few dozen points).
//
// Fix: after such a batch, rebuild the layer-0 graph exactly (rebuildGraphBruteForce, O(N^2 D)). Engaged only for
// a multi-tier index without an HnswUpper whose node count was <= kSmallNMaxBefore before the batch and stays
// <= kSmallNMaxAfter after it; every other insertBatch() is untouched. (docs/design-decisions.md#small-n-insertbatch-exact-rebuild)
#pragma once
#include <cstddef>

namespace ArcFlare {

class ArcFlareIndex;

inline constexpr size_t kSmallNMaxBefore = 64;
inline constexpr size_t kSmallNMaxAfter  = 2048;

class SmallNRepair {
public:
    SmallNRepair(ArcFlareIndex& ix, int n, int n_threads);
    ~SmallNRepair() noexcept(false);
    SmallNRepair(const SmallNRepair&)            = delete;
    SmallNRepair& operator=(const SmallNRepair&) = delete;

private:
    ArcFlareIndex& ix_;
    size_t pre_;       // node count before the batch; 0 = not engaged
    size_t n_;
    int    n_threads_;
    int    uncaught_;  // std::uncaught_exceptions() at construction: no repair while unwinding
};

}  // namespace ArcFlare
