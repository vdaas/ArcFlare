// include/arcflare/SoAGraph.hpp
// Structure-of-Arrays proximity graph for ArcFlare.
//
// Three primary data stores per node:
//   1. sign_mag_data_: interleaved sign/magnitude uint64 words for all nodes.
//      Node i occupies indices [i*words_*2 .. (i+1)*words_*2-1].
//      Even offset within the pair = sign word; odd = magnitude word.
//      Matches the layout produced by SignQuantizer::encode().
//
//   2. CSR edge list: offsets_[i..i+1] indexes into edge_ids_ for node i's neighbors.
//      addNode() appends state and sign data but not an offset sentinel; call
//      finalizeCSR() before any getNeighbors/setNeighbors.
//
//   3. node_cids_: cluster assignment (uint32_t centroid ID) per node.
//
// Post-build overlay (invalidated by applyPermutation/rebuild):
//   - rpq_blocks_: neighbor RoutingPQ codes packed in 16-wide blocks for vpshufb.
//
// Concurrency: shared_mutex guards all mutations.
//   search paths hold a shared lock; insert/remove/rebuild hold a unique lock.
#pragma once

#include "arcflare/AlignedAlloc.hpp"
#include "arcflare/BinaryIO.hpp"
#include "arcflare/PagedAdj.hpp"
#include "arcflare/VectorRecord.hpp"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <istream>
#include <memory>
#include <mutex>
#include <ostream>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ArcFlare {

class SoAGraph {
public:
    enum State : uint8_t { ACTIVE = 0, TOMBSTONE = 1 };

    struct NeighborView {
        const uint32_t* data;
        size_t          sz;
        size_t          size()  const { return sz; }
        const uint32_t* begin() const { return data; }
        const uint32_t* end()   const { return data + sz; }
        const uint32_t& operator[](size_t i) const { return data[i]; }
    };

    explicit SoAGraph(int words) : words_(words) {}

    // Append a new node with sign+magnitude words bq (length words_*2).
    // Does NOT push a sentinel offset — call finalizeCSR() before getNeighbors/setNeighbors.
    uint32_t addNode(const uint64_t* bq) {
        uint32_t id = static_cast<uint32_t>(n_nodes_);
        ++n_nodes_;
        ++live_count_;
        const size_t need_words = (n_nodes_ + 63) >> 6;
        if (tomb_bits_.size() < need_words) tomb_bits_.resize(need_words, 0ULL);
        if (words_ > 0) {
            sign_mag_data_.insert(sign_mag_data_.end(), bq, bq + words_ * 2);
        }
        offsets_.push_back(static_cast<uint32_t>(edge_ids_.size()));
        // Keep node_cids_ covering every node id when populated.
        if (!node_cids_.empty()) {
            const size_t need = static_cast<size_t>(id) + 1;
            if (node_cids_.size() < need) {
                if (node_cids_.capacity() < need)
                    node_cids_.reserve(std::max(need, node_cids_.size() + node_cids_.size() / 2));
                node_cids_.resize(need, 0u);
            }
        }

        // Centralized per-node store invariant: every active graph-level per-node store
        // must cover (id + 1) * stride elements on addNode().
        {
            const size_t n = static_cast<size_t>(id) + 1;
            struct StoreInv { bool active; size_t size; size_t stride; const char* name; };
            const StoreInv stores[] = {
                // {active,               container.size(),      stride,                          name}
                {words_ > 0,              sign_mag_data_.size(), static_cast<size_t>(words_) * 2, "sign_mag_data_"},
                {!node_cids_.empty(),     node_cids_.size(),     size_t(1),                       "node_cids_"},
            };
            for (const auto& s : stores) {
                if (s.active && s.size != n * s.stride) {
                    fprintf(stderr,
                        "[ArcFlare][FATAL] graph per-node store '%s' not grown on addNode: "
                        "size=%zu expected=%zu (id=%u, stride=%zu). A per-node store was added "
                        "without growing it in addNode(); grow it there and register it in the "
                        "checklist.\n",
                        s.name, s.size, n * s.stride, id, s.stride);
                    std::abort();
                }
            }
        }
        return id;
    }

    // Seal the CSR with a sentinel offset. Idempotent after the first call.
    // Must be called after the last addNode() and before any getNeighbors/setNeighbors.
    void finalizeCSR() {
        if (offsets_.size() == n_nodes_ + 1) return;
        offsets_.push_back(static_cast<uint32_t>(edge_ids_.size()));
    }

    // Commit neighbor lists for nodes [base_id .. base_id+adj.size()-1] which must all
    // have zero edges (just added via addNode() + finalizeCSR()). Appends edges in order
    // and patches offsets_ in-place. O(total edges in adj) when the batch is the tail of the graph.
    // Nodes added after the batch (another insert()/insertBatch() ran between the batch's allocation and this commit) have their
    // edges moved up behind the new ones and their offsets shifted: O(edges of those later nodes).
    void appendBatchEdges(uint32_t base_id,
                          const std::vector<std::vector<uint32_t>>& adj) {
        const size_t n = adj.size();
        assert(base_id + n + 1 <= offsets_.size());
        const uint32_t pos = offsets_[base_id];
        assert(offsets_[base_id + n] == pos && "batch nodes must have no edges yet");
        size_t total = 0;
        for (const auto& a : adj) total += a.size();
        if (base_id + n + 1 == offsets_.size()) {
            for (size_t i = 0; i < n; ++i) {
                offsets_[base_id + i] = static_cast<uint32_t>(edge_ids_.size());
                edge_ids_.insert(edge_ids_.end(), adj[i].begin(), adj[i].end());
            }
            offsets_.back() = static_cast<uint32_t>(edge_ids_.size());
            return;
        }
        std::vector<uint32_t> flat;
        flat.reserve(total);
        uint32_t off = pos;
        for (size_t i = 0; i < n; ++i) {
            offsets_[base_id + i] = off;
            flat.insert(flat.end(), adj[i].begin(), adj[i].end());
            off += static_cast<uint32_t>(adj[i].size());
        }
        edge_ids_.insert(edge_ids_.begin() + pos, flat.begin(), flat.end());
        for (size_t j = base_id + n; j < offsets_.size(); ++j) offsets_[j] += static_cast<uint32_t>(total);
    }

    // Bulk-replace all CSR edges from an adjacency list. Rebuilds offsets_ and edge_ids_.
    // adj.size() must equal state_.size(). Used by applyPermutation() and rebuild().
    void resetEdges(const std::vector<std::vector<uint32_t>>& adj) {
        assert(adj.size() == n_nodes_);
        const size_t N = n_nodes_;
        size_t total = 0;
        for (const auto& nbrs : adj) total += nbrs.size();
        edge_ids_.clear();
        if (total > edge_ids_.max_size()) {
            fprintf(stderr, "[ArcFlare][FATAL] resetEdges overflow: total_edges=%zu N=%zu max=%zu\n",
                    total, N, edge_ids_.max_size());
            throw std::length_error("resetEdges: total edges exceeds vector max_size");
        }
        edge_ids_.reserve(total);
        offsets_.resize(N + 1);
        offsets_[0] = 0;
        for (size_t i = 0; i < N; ++i) {
            for (uint32_t nbr : adj[i]) edge_ids_.push_back(nbr);
            offsets_[i + 1] = static_cast<uint32_t>(edge_ids_.size());
        }
        // Overflow backlinks refer to the pre-replacement topology and are no longer
        // valid after a wholesale edge replacement; drop them. Callers that must
        // preserve online-inserted backlinks call consolidateOverflow() first.
        decltype(overflow_){}.swap(overflow_);
        overflow_count_ = 0;
    }

    // Reorder node IDs in-place according to old_id → new_id mapping o2n.
    // Remaps sign_mag_data_, node_cids_, and all edge IDs.
    // Invalidates rpq_blocks_ — rebuild after calling.
    // Used by reorderForLocality() (BFS/RCM/GORDER) before the index goes live.
    void applyPermutation(const std::vector<uint32_t>& o2n) {
        consolidatePagedToCSR();
        consolidateOverflow();   // fold backlinks into CSR before renumbering IDs
        const size_t N = n_nodes_;
        // Parallel 2-pass CSR permutation (eliminates N heap allocations).
        decltype(offsets_) new_offsets(N + 1, 0);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (N >= 4096)
#endif
        for (uint32_t old_i = 0; old_i < static_cast<uint32_t>(N); ++old_i) {
            new_offsets[static_cast<size_t>(o2n[old_i]) + 1] = offsets_[old_i + 1] - offsets_[old_i];
        }
        for (size_t i = 0; i < N; ++i) new_offsets[i + 1] += new_offsets[i];
        decltype(edge_ids_) new_edge_ids(new_offsets[N]);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (N >= 4096)
#endif
        for (uint32_t old_i = 0; old_i < static_cast<uint32_t>(N); ++old_i) {
            const uint32_t ni = o2n[old_i];
            const uint32_t b = offsets_[old_i], e = offsets_[old_i + 1];
            uint32_t* dst = new_edge_ids.data() + new_offsets[ni];
            for (uint32_t k = b; k < e; ++k) dst[k - b] = o2n[edge_ids_[k]];
        }
        if (words_ > 0) {
            std::vector<uint64_t> new_bq(sign_mag_data_.size());
            const size_t wstride = (size_t)words_ * 2;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if (N >= 4096)
#endif
            for (uint32_t old_i = 0; old_i < (uint32_t)N; ++old_i) {
                std::memcpy(&new_bq[(size_t)o2n[old_i] * wstride], &sign_mag_data_[(size_t)old_i * wstride],
                            wstride * sizeof(uint64_t));
            }
            sign_mag_data_.swap(new_bq);
        }
        if (live_count_ < n_nodes_) {
            std::vector<uint64_t> new_tomb(tomb_bits_.size(), 0ULL);
            for (uint32_t old_i = 0; old_i < (uint32_t)N; ++old_i) {
                if (isTombstone(old_i)) {
                    const uint32_t ni = o2n[old_i];
                    new_tomb[ni >> 6] |= (uint64_t{1} << (ni & 63));
                }
            }
            tomb_bits_.swap(new_tomb);
        }
        if (!node_cids_.empty()) {
            decltype(node_cids_) new_cids(node_cids_.size(), 0u);
            for (uint32_t old_i = 0; old_i < (uint32_t)N; ++old_i)
                new_cids[o2n[old_i]] = node_cids_[old_i];
            node_cids_.swap(new_cids);
        }
        offsets_.swap(new_offsets);
        edge_ids_.swap(new_edge_ids);
        decltype(overflow_){}.swap(overflow_);
        overflow_count_ = 0;
        finalizeCSR();
        rpq_m_ = 0;
        decltype(rpq_offsets_){}.swap(rpq_offsets_);
        decltype(rpq_blocks_){}.swap(rpq_blocks_);
        rpq_fused_norm_ = false;
    }

    // Replace the neighbor list for node_id. O(|edge_ids_|) worst case due to
    // vector erase/insert and offset fixup. Used during insert(), not on the search path.
    void setNeighbors(uint32_t node_id, std::vector<uint32_t> neighbors) {
        assert(static_cast<size_t>(node_id) + 1 < offsets_.size() && "call finalizeCSR() before setNeighbors()");
        uint32_t begin = offsets_[node_id];
        uint32_t end   = offsets_[node_id + 1];
        const size_t old_count = static_cast<size_t>(end - begin);
        const size_t new_count = neighbors.size();

        if (new_count == old_count) {
            std::copy(neighbors.begin(), neighbors.end(), edge_ids_.begin() + begin);
        } else {
            edge_ids_.erase(edge_ids_.begin() + begin, edge_ids_.begin() + end);
            edge_ids_.insert(edge_ids_.begin() + begin, neighbors.begin(), neighbors.end());
            if (new_count > old_count) {
                const uint32_t add = static_cast<uint32_t>(new_count - old_count);
                for (size_t i = static_cast<size_t>(node_id) + 1; i < offsets_.size(); ++i)
                    offsets_[i] += add;
            } else {
                const uint32_t sub = static_cast<uint32_t>(old_count - new_count);
                for (size_t i = static_cast<size_t>(node_id) + 1; i < offsets_.size(); ++i)
                    offsets_[i] -= sub;
            }
        }
    }

    NeighborView getNeighbors(uint32_t node_id) const {
        assert(static_cast<size_t>(node_id) + 1 < offsets_.size() && "call finalizeCSR() before getNeighbors()");
        uint32_t begin = offsets_[node_id];
        uint32_t end   = offsets_[node_id + 1];
        return {edge_ids_.data() + begin, end - begin};
    }

    // Cache prefetch hints for the beam loop (no observable effect). prefetchAdjacency loads the CSR edge list of
    // node_id and the header of its overflow vector; prefetchOverflowData then loads the overflow ids themselves
    // (the header must already be cached, otherwise this stalls on it).
    void prefetchAdjacency(uint32_t node_id) const {
        if (static_cast<size_t>(node_id) + 1 >= offsets_.size()) return;
        const uint32_t b = offsets_[node_id], e = offsets_[node_id + 1];
        const char* p = reinterpret_cast<const char*>(edge_ids_.data() + b);
        const size_t nb = static_cast<size_t>(e - b) * sizeof(uint32_t) + (reinterpret_cast<uintptr_t>(p) & 63u);
        for (size_t i = 0; i < nb; i += 64) __builtin_prefetch(p + i, 0, 3);
        if (overflow_count_ != 0 && node_id < overflow_.size()) __builtin_prefetch(&overflow_[node_id], 0, 3);
    }
    void prefetchOverflowData(uint32_t node_id) const {
        if (overflow_count_ == 0 || node_id >= overflow_.size() || overflow_[node_id].empty()) return;
        const char* p = reinterpret_cast<const char*>(overflow_[node_id].data());
        const size_t nb = overflow_[node_id].size() * sizeof(uint32_t);
        for (size_t i = 0; i < nb; i += 64) __builtin_prefetch(p + i, 0, 3);
    }

    uint32_t neighborCount(uint32_t node_id) const {
        if (static_cast<size_t>(node_id) + 1 >= offsets_.size()) return 0;
        return offsets_[node_id + 1] - offsets_[node_id];
    }
    uint32_t edgeOffset(uint32_t node_id) const {
        return (static_cast<size_t>(node_id) + 1 < offsets_.size()) ? offsets_[node_id] : 0u;
    }
    size_t edgeCount() const { return edge_ids_.size(); }
    const uint32_t* edgeIdsData() const { return edge_ids_.data(); }

    // ---- Overflow adjacency (online-insert backlinks) ----
    // CSR edge lists are dense, so extending a mid-graph node's neighbor list via
    // setNeighbors() shifts all downstream edges — O(E) per call, catastrophic when
    // insert() adds a backlink to each of ~34 neighbors. addOverflowEdge() appends the
    // backlink target to a per-node side list in O(1). Overflow neighbors are surfaced
    // during search (route()/beam loops iterate them when hasAnyOverflow()) and folded
    // back into the CSR by consolidateOverflow() before rebuild/serialize.
    //
    // Hot path cost: a single `overflow_count_ != 0` branch. On a static index (no
    // online inserts) overflow_count_ == 0, so search takes the identical path as before.
    void addOverflowEdge(uint32_t node, uint32_t target) {
        assert(node < n_nodes_);
        if (overflow_.size() < n_nodes_) overflow_.resize(n_nodes_);
        auto& row = overflow_[node];
        if (row.empty()) ++overflow_count_;
        else if (std::find(row.begin(), row.end(), target) != row.end()) return;
        row.push_back(target);
    }

    // Primitives for a grouped parallel commit of backlinks (insertBatch phase 4): after reserveOverflowRows() the rows of distinct
    // nodes may be appended to by different threads through overflowRowRaw(); the caller reports how many rows went from empty to
    // non-empty with addOverflowNonEmpty() (what addOverflowEdge() counts one row at a time).
    void reserveOverflowRows() { if (overflow_.size() < n_nodes_) overflow_.resize(n_nodes_); }
    std::vector<uint32_t>& overflowRowRaw(uint32_t node) { return overflow_[node]; }
    void addOverflowNonEmpty(size_t k) { overflow_count_ += k; }

    // True when at least one node has overflow backlinks. Single-branch hot-path gate.
    bool hasAnyOverflow() const { return overflow_count_ != 0; }

    // Overflow backlink list for node_id (empty view when none). Parallel to getNeighbors()
    // but points into the per-node overflow vector rather than the CSR.
    NeighborView getOverflow(uint32_t node_id) const {
        if (overflow_count_ == 0 || node_id >= overflow_.size() || overflow_[node_id].empty())
            return {nullptr, 0};
        return {overflow_[node_id].data(), overflow_[node_id].size()};
    }

    // Fold all overflow backlinks into the CSR edge list and clear the overflow store.
    // O(N + E). Idempotent; a no-op when no overflow is present. Must be called before
    // any operation that rebuilds overlays from the CSR or persists the graph, so the
    // online-inserted backlinks are not lost. Invalidates edge_lens_ (like setNeighbors).
    void consolidateOverflow() {
        if (overflow_count_ == 0) return;
        finalizeCSR();
        const size_t N = n_nodes_;
        decltype(offsets_) new_offsets(N + 1, 0);
        for (uint32_t v = 0; v < static_cast<uint32_t>(N); ++v) {
            const uint32_t csr_len = offsets_[v + 1] - offsets_[v];
            const uint32_t ov_len  = (v < overflow_.size()) ? static_cast<uint32_t>(overflow_[v].size()) : 0u;
            new_offsets[v + 1] = new_offsets[v] + csr_len + ov_len;
        }
        decltype(edge_ids_) new_edges(new_offsets[N]);
        for (uint32_t v = 0; v < static_cast<uint32_t>(N); ++v) {
            uint32_t dst = new_offsets[v];
            const uint32_t b = offsets_[v], e = offsets_[v + 1];
            const uint32_t csr_len = e - b;
            if (csr_len) {
                std::memcpy(new_edges.data() + dst, edge_ids_.data() + b, csr_len * sizeof(uint32_t));
                dst += csr_len;
            }
            if (v < overflow_.size() && !overflow_[v].empty()) {
                const auto& ov = overflow_[v];
                std::memcpy(new_edges.data() + dst, ov.data(), ov.size() * sizeof(uint32_t));
            }
        }
        offsets_.swap(new_offsets);
        edge_ids_.swap(new_edges);
        decltype(overflow_){}.swap(overflow_);
        overflow_count_ = 0;
        finalizeCSR();
    }

    // Pointer into sign_mag_data_ for node_id. Length = words_*2 uint64_t.
    // Interleaved layout: [sign_word_0, mag_word_0, sign_word_1, mag_word_1, ...].
    const uint64_t* getNodeSign(uint32_t node_id) const {
        assert(node_id < n_nodes_ && words_ > 0);
        return sign_mag_data_.data() + static_cast<size_t>(node_id) * words_ * 2;
    }

    void releaseSignMag() {
        words_ = 0;
        std::vector<uint64_t>().swap(sign_mag_data_);
    }

    void removeNode(uint32_t node_id) {
        if (node_id >= n_nodes_)
            throw std::out_of_range("SoAGraph::removeNode: node_id out of range");
        const size_t w = static_cast<size_t>(node_id) >> 6;
        const uint64_t m = uint64_t{1} << (node_id & 63);
        if ((tomb_bits_[w] & m) == 0) {
            tomb_bits_[w] |= m;
            --live_count_;
            ++tombstone_gen_;
        }
    }
    // Number of ACTIVE -> TOMBSTONE transitions so far. Lets a cache built from the live set tell, in O(1), whether a
    // removal happened since it was built (rebuild() renumbers ids and is handled by its callers).
    uint64_t tombstoneGen() const { return tombstone_gen_; }

    bool isTombstone(uint32_t node_id) const {
        assert(node_id < n_nodes_);
        return ((tomb_bits_[static_cast<size_t>(node_id) >> 6] >> (node_id & 63)) & 1ULL) != 0ULL;
    }

    bool hasTombstones() const { return live_count_ < n_nodes_; }
    size_t size() const { return n_nodes_; }
    size_t activeCount() const { return live_count_; }

    int words() const { return words_; }

    // Compact the graph by removing all tombstoned nodes and renumbering IDs.
    // Caller must update external id_to_external_ and cluster_members_ tables
    // using the new contiguous IDs. Invalidates rpq_blocks_.
    void rebuild() {
        const int saved_paged_deg = paged_adj_ ? static_cast<int>(paged_adj_->maxDeg()) : 0;
        consolidatePagedToCSR();
        consolidateOverflow();   // preserve online-inserted backlinks through compaction
        finalizeCSR();
        size_t N = n_nodes_;
        std::vector<uint32_t> old_to_new(N, UINT32_MAX);
        uint32_t new_id = 0;
        for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i)
            if (!isTombstone(i)) old_to_new[i] = new_id++;

        SoAGraph fresh(words_);
        if (words_ > 0)
            fresh.sign_mag_data_.reserve(static_cast<size_t>(new_id) * words_ * 2);
        fresh.n_nodes_ = new_id;
        fresh.live_count_ = new_id;
        fresh.tomb_bits_.assign((static_cast<size_t>(new_id) + 63) >> 6, 0ULL);
        fresh.offsets_.reserve(static_cast<size_t>(new_id) + 1);

        for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i) {
            if (isTombstone(i)) continue;
            if (words_ > 0) {
                const uint64_t* bq = getNodeSign(i);
                fresh.sign_mag_data_.insert(fresh.sign_mag_data_.end(), bq, bq + words_ * 2);
            }
            fresh.offsets_.push_back(static_cast<uint32_t>(fresh.edge_ids_.size()));

            auto nbrs = getNeighbors(i);
            for (uint32_t ki = 0; ki < static_cast<uint32_t>(nbrs.size()); ++ki) {
                uint32_t nbr = nbrs[ki];
                if (nbr >= static_cast<uint32_t>(N)) continue;
                if (!isTombstone(nbr)) {
                    fresh.edge_ids_.push_back(old_to_new[nbr]);
                }
            }
        }
        fresh.offsets_.push_back(static_cast<uint32_t>(fresh.edge_ids_.size()));

        if (!node_cids_.empty()) {
            fresh.node_cids_.resize(new_id, 0u);
            uint32_t dst = 0;
            for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i) {
                if (isTombstone(i)) continue;
                if (i < node_cids_.size()) fresh.node_cids_[dst] = node_cids_[i];
                ++dst;
            }
        }

        words_           = fresh.words_;
        n_nodes_         = fresh.n_nodes_;
        live_count_      = fresh.live_count_;
        tomb_bits_       = std::move(fresh.tomb_bits_);
        offsets_         = std::move(fresh.offsets_);
        edge_ids_        = std::move(fresh.edge_ids_);
        sign_mag_data_   = std::move(fresh.sign_mag_data_);
        node_cids_       = std::move(fresh.node_cids_);
        rpq_m_ = 0;
        decltype(rpq_offsets_){}.swap(rpq_offsets_);
        decltype(rpq_blocks_){}.swap(rpq_blocks_);
        rpq_fused_norm_ = false;
        if (saved_paged_deg > 0) {
            paged_adj_.reset();
            enablePagedAdj(saved_paged_deg);
        }
    }

    std::shared_mutex& mutex() { return mutex_; }
    // glibc's shared_mutex is reader-preferring: a writer only gets in when no reader holds the lock, and readers that keep
    // overlapping (saturated searchers, concurrent insert() planners) never leave such a moment. Writers therefore take the lock
    // through lockExclusive(), which announces them while they wait, and readers call yieldToWriters() before locking shared: they
    // hold off while a writer is announced, for at most kWriterBackoffUs so that a stream of writers cannot starve the readers.
    std::unique_lock<std::shared_mutex> lockExclusive() {
        struct Announce {   // released once the lock is held, or when locking throws
            std::atomic<int>& c;
            explicit Announce(std::atomic<int>& x) : c(x) { c.fetch_add(1, std::memory_order_acq_rel); }
            ~Announce() { c.fetch_sub(1, std::memory_order_acq_rel); }
        } announce(commit_waiters_);
        return std::unique_lock<std::shared_mutex>(mutex_);
    }
    void yieldToWriters() const {
        if (commit_waiters_.load(std::memory_order_relaxed) == 0) return;
        const auto t0 = std::chrono::steady_clock::now();
        while (commit_waiters_.load(std::memory_order_acquire) > 0 &&
               std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(kWriterBackoffUs))
            std::this_thread::yield();
    }
    static constexpr int kWriterBackoffUs = 1000;

    void serialize(std::ostream& os) {
        consolidatePagedToCSR();
        consolidateOverflow();   // persist online-inserted backlinks in the CSR
        finalizeCSR();
        auto n     = static_cast<uint32_t>(n_nodes_);
        auto w     = static_cast<uint32_t>(words_);
        auto edges = static_cast<uint32_t>(edge_ids_.size());

        const size_t expected_sign = static_cast<size_t>(n) * words_ * 2;
        if (sign_mag_data_.size() < expected_sign) {
            fprintf(stderr, "[SoAGraph::serialize] FATAL: sign_mag_data_.size()=%zu < expected %zu (n=%u w=%d)\n",
                    sign_mag_data_.size(), expected_sign, n, words_);
            throw std::runtime_error("SoAGraph::serialize: sign_mag_data_ undersized");
        }

        auto check = [&](const char* label) {
            if (!os) {
                fprintf(stderr, "[SoAGraph::serialize] write error after %s\n", label);
                throw std::runtime_error(std::string("SoAGraph::serialize: write error after ") + label);
            }
        };

        os.write(reinterpret_cast<const char*>(&n),     sizeof(n));
        os.write(reinterpret_cast<const char*>(&w),     sizeof(w));
        os.write(reinterpret_cast<const char*>(&edges), sizeof(edges));
        check("header");
        {
            constexpr size_t kStateChunk = 65536;
            std::vector<State> buf(std::min<size_t>(n, kStateChunk));
            for (size_t base = 0; base < n; base += kStateChunk) {
                const size_t chunk = std::min<size_t>(kStateChunk, n - base);
                for (size_t i = 0; i < chunk; ++i)
                    buf[i] = isTombstone(static_cast<uint32_t>(base + i)) ? TOMBSTONE : ACTIVE;
                os.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(chunk * sizeof(State)));
            }
        }
        check("state");
        os.write(reinterpret_cast<const char*>(offsets_.data()),  (n + 1) * sizeof(uint32_t));
        check("offsets");
        os.write(reinterpret_cast<const char*>(edge_ids_.data()), edges * sizeof(uint32_t));
        check("edge_ids");
        if (expected_sign > 0) {
            os.write(reinterpret_cast<const char*>(sign_mag_data_.data()),
                     static_cast<std::streamsize>(expected_sign * sizeof(uint64_t)));
            check("sign_mag_data");
        }
    }

    void deserialize(std::istream& is) {
        uint32_t n = 0, w = 0, edges = 0;
        is.read(reinterpret_cast<char*>(&n),     sizeof(n));
        is.read(reinterpret_cast<char*>(&w),     sizeof(w));
        is.read(reinterpret_cast<char*>(&edges), sizeof(edges));
        if (!is) return;
        const size_t n_sz = static_cast<size_t>(n);
        const size_t w_sz = static_cast<size_t>(w);
        if (w_sz > (size_t{1} << 20) || (w_sz > 0 && n_sz > sign_mag_data_.max_size() / (w_sz * 2))) {
            is.setstate(std::ios::failbit);
            return;
        }
        const size_t sign_elems = n_sz * w_sz * 2;
        const uint64_t need = static_cast<uint64_t>(n_sz) * sizeof(State) +
                              (static_cast<uint64_t>(n_sz) + 1) * sizeof(uint32_t) +
                              static_cast<uint64_t>(edges) * sizeof(uint32_t) +
                              static_cast<uint64_t>(sign_elems) * sizeof(uint64_t);
        if (!io::check_remaining_bytes(is, need)) {
            is.setstate(std::ios::failbit);
            return;
        }
        decltype(overflow_){}.swap(overflow_);
        overflow_count_ = 0;
        decltype(node_cids_){}.swap(node_cids_);
        rpq_m_ = 0;
        decltype(rpq_offsets_){}.swap(rpq_offsets_);
        decltype(rpq_blocks_){}.swap(rpq_blocks_);
        rpq_fused_norm_ = false;
        paged_adj_.reset();
        words_ = static_cast<int>(w);
        n_nodes_ = n_sz;
        live_count_ = n_sz;
        tomb_bits_.assign((n_sz + 63) >> 6, 0ULL);
        offsets_.resize(n_sz + 1);
        edge_ids_.resize(edges);
        sign_mag_data_.resize(sign_elems);
        {
            constexpr size_t kStateChunk = 65536;
            std::vector<State> buf(std::min<size_t>(n_sz, kStateChunk));
            for (size_t base = 0; base < n_sz; base += kStateChunk) {
                const size_t chunk = std::min<size_t>(kStateChunk, n_sz - base);
                is.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(chunk * sizeof(State)));
                for (size_t i = 0; i < chunk; ++i) {
                    if (buf[i] != ACTIVE) {
                        const size_t id = base + i;
                        tomb_bits_[id >> 6] |= (uint64_t{1} << (id & 63));
                        --live_count_;
                    }
                }
            }
        }
        is.read(reinterpret_cast<char*>(offsets_.data()),  (n_sz + 1) * sizeof(uint32_t));
        is.read(reinterpret_cast<char*>(edge_ids_.data()), static_cast<size_t>(edges) * sizeof(uint32_t));
        if (sign_elems > 0) {
            is.read(reinterpret_cast<char*>(sign_mag_data_.data()),
                    static_cast<std::streamsize>(sign_elems * sizeof(uint64_t)));
        }
        bool ok = static_cast<bool>(is);
        if (ok && n_sz > 0) {
            size_t i = 0;
#if defined(__AVX512F__)
            for (; i + 16 <= n_sz; i += 16) {
                const __m512i a = _mm512_loadu_si512(reinterpret_cast<const void*>(offsets_.data() + i));
                const __m512i b = _mm512_loadu_si512(reinterpret_cast<const void*>(offsets_.data() + i + 1));
                if (_mm512_cmpgt_epu32_mask(a, b) != 0) { ok = false; break; }
            }
#elif defined(__AVX2__)
            const __m256i sign = _mm256_set1_epi32(static_cast<int>(0x80000000u));
            for (; i + 8 <= n_sz; i += 8) {
                const __m256i a = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(offsets_.data() + i)), sign);
                const __m256i b = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(offsets_.data() + i + 1)), sign);
                if (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(a, b))) != 0) { ok = false; break; }
            }
#endif
            for (; ok && i < n_sz; ++i) {
                if (offsets_[i] > offsets_[i + 1]) ok = false;
            }
        }
        if (ok && !offsets_.empty() && offsets_.back() > edges) ok = false;
        if (ok && !edge_ids_.empty()) {
            const uint32_t* ep = edge_ids_.data();
            const size_t ne = edge_ids_.size();
            uint32_t max_id = 0;
            size_t e = 0;
#if defined(__AVX512F__)
            if (ne >= 64) {
                __m512i m0 = _mm512_setzero_si512(), m1 = m0, m2 = m0, m3 = m0;
                for (; e + 64 <= ne; e += 64) {
                    m0 = _mm512_max_epu32(m0, _mm512_loadu_si512(reinterpret_cast<const void*>(ep + e)));
                    m1 = _mm512_max_epu32(m1, _mm512_loadu_si512(reinterpret_cast<const void*>(ep + e + 16)));
                    m2 = _mm512_max_epu32(m2, _mm512_loadu_si512(reinterpret_cast<const void*>(ep + e + 32)));
                    m3 = _mm512_max_epu32(m3, _mm512_loadu_si512(reinterpret_cast<const void*>(ep + e + 48)));
                }
                const __m512i mall = _mm512_max_epu32(_mm512_max_epu32(m0, m1), _mm512_max_epu32(m2, m3));
                max_id = _mm512_reduce_max_epu32(mall);
            }
#elif defined(__AVX2__)
            if (ne >= 32) {
                __m256i m0 = _mm256_setzero_si256(), m1 = m0, m2 = m0, m3 = m0;
                for (; e + 32 <= ne; e += 32) {
                    m0 = _mm256_max_epu32(m0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ep + e)));
                    m1 = _mm256_max_epu32(m1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ep + e + 8)));
                    m2 = _mm256_max_epu32(m2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ep + e + 16)));
                    m3 = _mm256_max_epu32(m3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ep + e + 24)));
                }
                __m256i mall = _mm256_max_epu32(_mm256_max_epu32(m0, m1), _mm256_max_epu32(m2, m3));
                __m128i m128 = _mm_max_epu32(_mm256_castsi256_si128(mall), _mm256_extracti128_si256(mall, 1));
                m128 = _mm_max_epu32(m128, _mm_shuffle_epi32(m128, _MM_SHUFFLE(1, 0, 3, 2)));
                m128 = _mm_max_epu32(m128, _mm_shuffle_epi32(m128, _MM_SHUFFLE(2, 3, 0, 1)));
                max_id = static_cast<uint32_t>(_mm_cvtsi128_si32(m128));
            }
#endif
            for (; e < ne; ++e) max_id = std::max(max_id, ep[e]);
            if (max_id >= n) ok = false;
        }
        if (!ok) {
            n_nodes_ = 0; live_count_ = 0; tomb_bits_.clear();
            offsets_.clear(); edge_ids_.clear();
            sign_mag_data_.clear();
            words_ = 0;
            is.setstate(std::ios::failbit);
        }
    }

    // ---- Per-node cluster assignment store ----
    void reserveCids(size_t n, uint32_t fill = 0u) {
        node_cids_.assign(n, fill);
    }
    bool     hasCids() const { return !node_cids_.empty(); }
    uint32_t centroidId(uint32_t node_id) const { return node_cids_[node_id]; }
    void     setCentroidId(uint32_t node_id, uint32_t cid) { node_cids_[node_id] = cid; }

    // Prefetch all 4 cache lines (256 bytes) covering a full M=64 neighbor list.
    // HW prefetcher does not help for random DRAM access; issue all lines explicitly.
    void prefetchNeighborsFull(uint32_t node_id) const {
        if (static_cast<size_t>(node_id) + 1 < offsets_.size()) {
            const uint32_t begin = offsets_[node_id];
            const uint32_t cnt   = offsets_[node_id + 1] - begin;
            const uint32_t* p    = edge_ids_.data() + begin;
            const size_t ncl     = std::min<size_t>(4, (static_cast<size_t>(cnt) * 4 + 63) / 64);
            for (size_t c = 0; c < ncl; ++c)
                __builtin_prefetch(p + 16 * c, 0, 2);
        }
    }
    void prefetchOffset(uint32_t node_id) const {
        if (static_cast<size_t>(node_id) + 1 < offsets_.size())
            __builtin_prefetch(&offsets_[node_id], 0, 3);
    }

    // ---- Routing PQ: contiguous per-node neighbor-code store ----
    // rpq_blocks_ packs each node's neighbors' RoutingPQ codes in 16-wide blocks
    // for vpshufb batch scoring. See buildRoutingPQ() for the block layout.
    bool hasRoutingPQ() const { return !rpq_blocks_.empty() && rpq_m_ > 0; }
    int rpqM() const { return rpq_m_; }
    size_t rpqBlockBytes() const { return static_cast<size_t>((rpq_m_ + 1) / 2) * 16 + 32; }
    bool rpqFusedNorm() const { return rpq_fused_norm_; }
    float rpqBlockNorm(const uint8_t* block, int n) const {
        uint16_t raw = 0;
        std::memcpy(&raw,
                    block + (size_t)((rpq_m_ + 1) / 2) * 16 + static_cast<size_t>(n) * sizeof(uint16_t),
                    sizeof(raw));
        return bf16_to_float(raw);
    }

    void buildRoutingPQ(int M, const uint8_t* node_codes, const float* node_norm_sq);

    const uint8_t* rpqBlocks(uint32_t id) const {
        if (!hasRoutingPQ() || (size_t)id + 1 >= rpq_offsets_.size()) return nullptr;
        return rpq_blocks_.data() + (size_t)rpq_offsets_[id] * rpqBlockBytes();
    }
    uint32_t rpqNumBlocks(uint32_t id) const {
        if ((size_t)id + 1 >= rpq_offsets_.size()) return 0;
        return rpq_offsets_[id + 1] - rpq_offsets_[id];
    }
    // Issue prefetch hints for all rpq_blocks_ cache lines belonging to node id.
    // Call during beam expansion for the NEXT node to be scored, hiding latency.
    void prefetchRoutingPQ(uint32_t id) const {
        if (!hasRoutingPQ() || (size_t)id + 1 >= rpq_offsets_.size()) return;
        const uint8_t* p = rpq_blocks_.data() + (size_t)rpq_offsets_[id] * rpqBlockBytes();
        const uint8_t* e = rpq_blocks_.data() + (size_t)rpq_offsets_[id + 1] * rpqBlockBytes();
        for (const uint8_t* c = p; c < e; c += 64) __builtin_prefetch(c, 0, 2);
    }

    void saveRoutingPQ(const std::string& path) const {
        io::UniqueFile f(std::fopen(path.c_str(), "wb"));
        if (!f) throw std::runtime_error("SoAGraph::saveRoutingPQ: cannot open " + path);
        uint64_t n_off = rpq_offsets_.size();
        uint64_t n_blk_bytes = rpq_blocks_.size();
        uint32_t hdr[2] = {(uint32_t)rpq_m_, (uint32_t)1};
        const bool ok =
            std::fwrite(hdr, sizeof(hdr), 1, f.get()) == 1 &&
            std::fwrite(&n_off, sizeof(n_off), 1, f.get()) == 1 &&
            (n_off == 0 || std::fwrite(rpq_offsets_.data(), sizeof(uint32_t), n_off, f.get()) == n_off) &&
            std::fwrite(&n_blk_bytes, sizeof(n_blk_bytes), 1, f.get()) == 1 &&
            (n_blk_bytes == 0 || std::fwrite(rpq_blocks_.data(), 1, n_blk_bytes, f.get()) == n_blk_bytes);
        std::FILE* raw = f.release();
        if (std::fclose(raw) != 0 || !ok)
            throw std::runtime_error("SoAGraph::saveRoutingPQ: write error on " + path);
    }
    bool loadRoutingPQ(const std::string& path) {
        auto reset_rpq = [&]() {
            decltype(rpq_blocks_){}.swap(rpq_blocks_);
            decltype(rpq_offsets_){}.swap(rpq_offsets_);
            rpq_m_ = 0;
            rpq_fused_norm_ = false;
            return false;
        };
        io::UniqueFile f(std::fopen(path.c_str(), "rb"));
        if (!f) return false;
        uint32_t hdr[2] = {0, 0};
        if (std::fread(hdr, sizeof(hdr), 1, f.get()) != 1 || hdr[0] == 0 || hdr[0] > 4096) {
            return reset_rpq();
        }
        rpq_m_ = static_cast<int>(hdr[0]);
        rpq_fused_norm_ = (hdr[1] == 1);
        uint64_t n_off = 0;
        if (std::fread(&n_off, sizeof(n_off), 1, f.get()) != 1 ||
            (n_nodes_ > 0 && n_off != n_nodes_ + 1) ||
            n_off > rpq_offsets_.max_size()) {
            return reset_rpq();
        }
        rpq_offsets_.resize(n_off);
        if (n_off && std::fread(rpq_offsets_.data(), sizeof(uint32_t), n_off, f.get()) != n_off) {
            return reset_rpq();
        }
        for (size_t i = 0; i + 1 < rpq_offsets_.size(); ++i) {
            if (rpq_offsets_[i] > rpq_offsets_[i + 1]) return reset_rpq();
        }
        if (!offsets_.empty() && offsets_.size() == rpq_offsets_.size()) {
            for (size_t i = 0; i + 1 < offsets_.size(); ++i) {
                const uint32_t deg = offsets_[i + 1] - offsets_[i];
                const uint32_t expect_blk = (deg + 15u) / 16u;
                if (rpq_offsets_[i + 1] - rpq_offsets_[i] != expect_blk) return reset_rpq();
            }
        }
        const size_t blk_bytes = rpqBlockBytes();
        const uint64_t back_blocks = (!rpq_offsets_.empty()) ? static_cast<uint64_t>(rpq_offsets_.back()) : 0u;
        if (blk_bytes > 0 && back_blocks > rpq_blocks_.max_size() / blk_bytes) {
            return reset_rpq();
        }
        uint64_t n_blk_bytes = 0;
        const size_t min_blk_bytes = static_cast<size_t>(back_blocks) * blk_bytes;
        if (std::fread(&n_blk_bytes, sizeof(n_blk_bytes), 1, f.get()) != 1 ||
            n_blk_bytes > rpq_blocks_.max_size() || n_blk_bytes < min_blk_bytes) {
            return reset_rpq();
        }
        rpq_blocks_.resize(n_blk_bytes);
        if (n_blk_bytes && std::fread(rpq_blocks_.data(), 1, n_blk_bytes, f.get()) != n_blk_bytes) {
            return reset_rpq();
        }
        return true;
    }

    void saveCids(const std::string& path) const {
        io::UniqueFile f(std::fopen(path.c_str(), "wb"));
        if (!f) throw std::runtime_error("SoAGraph::saveCids: cannot open " + path);
        const uint32_t n = static_cast<uint32_t>(node_cids_.size());
        const bool ok = std::fwrite(&n, sizeof(n), 1, f.get()) == 1 &&
                        (n == 0 || std::fwrite(node_cids_.data(), sizeof(uint32_t), n, f.get()) == n);
        std::FILE* raw = f.release();
        if (std::fclose(raw) != 0 || !ok) {
            throw std::runtime_error("SoAGraph::saveCids: write error " + path);
        }
    }

    void loadCids(const std::string& path) {
        io::UniqueFile f(std::fopen(path.c_str(), "rb"));
        if (!f) throw std::runtime_error("SoAGraph::loadCids: cannot open " + path);
        uint32_t n = 0;
        if (std::fread(&n, sizeof(n), 1, f.get()) != 1) {
            throw std::runtime_error("SoAGraph::loadCids: corrupt header in " + path);
        }
        if (static_cast<size_t>(n) != n_nodes_) {
            throw std::runtime_error("SoAGraph::loadCids: node count mismatch in " + path);
        }
        node_cids_.resize(n);
        if (n > 0 && std::fread(node_cids_.data(), sizeof(uint32_t), n, f.get()) != n) {
            node_cids_.clear();
            throw std::runtime_error("SoAGraph::loadCids: truncated data in " + path);
        }
    }

private:
    int                   words_;              // sign-plane words per node: dim/64 (0 when released)
    size_t                n_nodes_ = 0;        // total node slots
    size_t                live_count_ = 0;     // active (non-tombstoned) node slots
    std::vector<uint64_t> tomb_bits_;          // 1 bit per node: 1=tombstone, 0=active
    uint64_t              tombstone_gen_     = 0;
    // CSR edge list: node i's neighbors are edge_ids_[offsets_[i]..offsets_[i+1]-1].
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> offsets_;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> edge_ids_;
    // Overflow backlink lists for online insert() — see addOverflowEdge()/consolidateOverflow().
    // overflow_[i] holds neighbor IDs appended to node i after CSR finalization without
    // shifting edge_ids_. overflow_count_ tracks the number of non-empty rows so hot paths
    // gate all overflow work on a single `overflow_count_ != 0` branch.
    std::vector<std::vector<uint32_t>> overflow_;
    size_t overflow_count_ = 0;
    // Interleaved sign/magnitude words: node i at index i*words_*2.
    // Pairs: (sign_word_j, mag_word_j) for j in [0, words_). Matches SignQuantizer layout.
    std::vector<uint64_t> sign_mag_data_;
    alignas(64) mutable std::shared_mutex mutex_;          // shared=search, unique=insert/remove/rebuild
    mutable std::atomic<int> commit_waiters_{0};
    // Per-node coarse cluster IDs (populated by buildMultiTier / loadMultiTier).
    alignas(64) std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> node_cids_;

    int                   rpq_m_ = 0;            // RoutingPQ subspace count M
    bool                  rpq_fused_norm_ = false; // true: bf16 norms fused into each block
    // CSR-style offsets into rpq_blocks_: node i uses blocks [rpq_offsets_[i], rpq_offsets_[i+1]).
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> rpq_offsets_;
    // Packed neighbor RoutingPQ code blocks, 16 neighbors per block.
    // Block layout: ((M+1)/2)*16 bytes of 4-bit codes + 32 bytes of 16 × bf16 norms.
    // Enables vpshufb batch scoring of 16 neighbors with M/2 shuffles per block.
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> rpq_blocks_;
public:
    bool hasPagedAdj() const noexcept { return paged_adj_ != nullptr; }
    PagedAdj* pagedAdj() const noexcept { return paged_adj_.get(); }

    void enablePagedAdj(int max_deg) {
        consolidateOverflow();
        finalizeCSR();
        const int deg = std::max(1, max_deg);
        auto p = std::make_unique<PagedAdj>(static_cast<uint32_t>(deg));
        for (uint32_t i = 0; i < static_cast<uint32_t>(n_nodes_); ++i) {
            p->ensureNode(i);
            p->setTombstone(i, isTombstone(i));
            const uint32_t b = offsets_[i], e = offsets_[i + 1];
            const uint32_t cnt = std::min<uint32_t>(e - b, static_cast<uint32_t>(deg));
            p->setRow(i, edge_ids_.data() + b, cnt);
        }
        paged_adj_ = std::move(p);
    }

    void consolidatePagedToCSR() {
        if (!paged_adj_) return;
        const size_t N = n_nodes_;
        const uint32_t max_d = paged_adj_->maxDeg();
        std::vector<uint32_t> buf(max_d);
        decltype(offsets_) new_offsets(N + 1, 0);
        decltype(edge_ids_) new_edges;
        new_edges.reserve(N * std::min<uint32_t>(max_d, 32u));
        for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i) {
            const uint32_t deg = paged_adj_->readRow(i, buf.data(), max_d);
            new_edges.insert(new_edges.end(), buf.begin(), buf.begin() + deg);
            new_offsets[i + 1] = static_cast<uint32_t>(new_edges.size());
            if (paged_adj_->isTombstone(i) != isTombstone(i)) {
                if (paged_adj_->isTombstone(i)) removeNode(i);
            }
        }
        offsets_.swap(new_offsets);
        edge_ids_.swap(new_edges);
        decltype(overflow_){}.swap(overflow_);
        overflow_count_ = 0;
        finalizeCSR();
    }

    void reuseNode(uint32_t slot_id, const uint64_t* bq) {
        assert(slot_id < n_nodes_);
        const size_t w = static_cast<size_t>(slot_id) >> 6;
        const uint64_t m = uint64_t{1} << (slot_id & 63);
        if ((tomb_bits_[w] & m) != 0ULL) {
            tomb_bits_[w] &= ~m;
            ++live_count_;
            ++tombstone_gen_;
        }
        if (words_ > 0 && bq != nullptr) {
            std::memcpy(sign_mag_data_.data() + static_cast<size_t>(slot_id) * static_cast<size_t>(words_) * 2,
                        bq, static_cast<size_t>(words_) * 2 * sizeof(uint64_t));
        }
        if (paged_adj_) paged_adj_->setTombstone(slot_id, false);
    }
private:
    std::unique_ptr<PagedAdj> paged_adj_;
};

// Pack neighbor RoutingPQ codes into 16-wide blocks for vpshufb batch scoring.
//
// Block format (blk_bytes = M*8 + 32 bytes per block of up to BLK=16 neighbors):
//   [0 .. planes*16-1]:  4-bit nibble codes for all subspaces × all neighbors.
//     planes = (M+1)/2. Subspace s occupies bytes [s/2 * 16 .. s/2*16+15].
//     Within a plane: byte (s&1)*8 + n/2 holds the nibble pair for neighbors 2n, 2n+1.
//     This interleaving lets _mm256_shuffle_epi8 (vpshufb) score 32 neighbors per subspace.
//   [planes*16 .. planes*16+31]: 16 × uint16_t bfloat16 values = ||x_neighbor||²
//     Fused norm allows ADC to skip a separate norm gather during rerank.
//
// rpq_offsets_[i..i+1] gives the block range for node i in rpq_blocks_.
inline void SoAGraph::buildRoutingPQ(int M, const uint8_t* node_codes, const float* node_norm_sq) {
    finalizeCSR();
    rpq_m_ = M;
    rpq_fused_norm_ = true;
    constexpr uint32_t BLK = 16;
    const size_t N = n_nodes_;
    const int planes = (M + 1) / 2;
    const size_t blk_bytes = static_cast<size_t>(planes) * 16 + 32;
    rpq_offsets_.assign(N + 1, 0);
    for (size_t i = 0; i < N; ++i) {
        uint32_t nn = offsets_[i + 1] - offsets_[i];
        rpq_offsets_[i + 1] = rpq_offsets_[i] + (nn + BLK - 1) / BLK;
    }
    const size_t total_blocks = rpq_offsets_[N];
    if (blk_bytes && total_blocks > rpq_blocks_.max_size() / blk_bytes) {
        fprintf(stderr, "[ArcFlare][FATAL] buildRoutingPQ overflow: total_blocks=%zu blk_bytes=%zu N=%zu M=%d\n",
                total_blocks, blk_bytes, N, M);
        throw std::length_error("buildRoutingPQ: total_blocks*blk_bytes exceeds vector max_size");
    }
    rpq_blocks_.assign(total_blocks * blk_bytes, 0);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1024) if (N >= 4096)
#endif
    for (int64_t ii = 0; ii < static_cast<int64_t>(N); ++ii) {
        const size_t i = static_cast<size_t>(ii);
        uint32_t b = offsets_[i];
        uint32_t nn = offsets_[i + 1] - b;
        uint8_t* base = rpq_blocks_.data() + (size_t)rpq_offsets_[i] * blk_bytes;
        for (uint32_t blk = 0; blk * BLK < nn; ++blk) {
            uint8_t* blkp = base + (size_t)blk * blk_bytes;
            uint8_t* codep = blkp;
            uint8_t* normp = blkp + (size_t)planes * 16;
            int n_real = (int)std::min<uint32_t>(BLK, nn - blk * BLK);
            for (int n = 0; n < n_real; ++n) {
                uint32_t nbr = edge_ids_[b + blk * BLK + n];
                const uint8_t* nc = node_codes + (size_t)nbr * M;
                for (int s = 0; s < M; ++s) {
                    const int plane = s / 2;
                    const int half  = (s & 1) * 8;
                    const uint8_t code = nc[s] & 0x0f;
                    uint8_t* dst = codep + (size_t)plane * 16 + half + (n / 2);
                    if (n & 1) *dst |= (code << 4);
                    else       *dst |= code;
                }
                const uint16_t bf = float_to_bf16(node_norm_sq[nbr]);
                std::memcpy(normp + static_cast<size_t>(n) * sizeof(uint16_t), &bf, sizeof(bf));
            }
        }
    }
}

} // namespace ArcFlare
