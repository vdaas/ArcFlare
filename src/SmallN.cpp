// src/SmallN.cpp - see include/arcflare/SmallN.hpp
#include "arcflare/SmallN.hpp"
#include "arcflare/Index.hpp"

#include <exception>

namespace ArcFlare {

SmallNRepair::SmallNRepair(ArcFlareIndex& ix, int n, int n_threads)
    : ix_(ix), pre_(0), n_(static_cast<size_t>(n)), n_threads_(n_threads), uncaught_(std::uncaught_exceptions()) {
    const size_t N = ix.nodeCount();
    // max_edges <= 0 is vector-only ingest (HNSW graft / ScanTier-only): there is no graph to repair.
    if (n > 0 && ix.hasMultiTier() && !ix.hasHnswUpper() && ix.prop().max_edges > 0 && N > 0 &&
        N <= kSmallNMaxBefore && N + n_ <= kSmallNMaxAfter)
        pre_ = N;
}

SmallNRepair::~SmallNRepair() noexcept(false) {
    if (pre_ == 0 || std::uncaught_exceptions() > uncaught_) return;
    ix_.rebuildGraphBruteForce(64, n_threads_ > 0 ? n_threads_ : 1);
}

}  // namespace ArcFlare
