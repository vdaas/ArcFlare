// include/arcflare/SoAGraph.h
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
//   3. vrec_flat_: flat byte store for VectorRecord per node (tier1 + tier2 + metadata).
//      Stride = vrec_tier1_n_ + vrec_tier2_n_ + 6 bytes.
//
// Two optional post-build overlays (invalidated by applyPermutation/rebuild):
//   - rpq_blocks_: neighbor RoutingPQ codes packed in 16-wide blocks for vpshufb.
//   - packed_nodes_: cache-line-aligned PackedGraphNode for DiskANN-style ADC.
//
// Concurrency: shared_mutex guards all mutations.
//   search paths hold a shared lock; insert/remove/rebuild hold a unique lock.
#pragma once

#include "arcflare/AlignedAlloc.hpp"
#include "arcflare/VectorRecord.hpp"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <shared_mutex>
#include <stdexcept>
#include <string>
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
        uint32_t id = static_cast<uint32_t>(state_.size());
        state_.push_back(ACTIVE);
        sign_mag_data_.insert(sign_mag_data_.end(), bq, bq + words_ * 2);
        offsets_.push_back(static_cast<uint32_t>(edge_ids_.size()));
        // Keep the VectorRecord store covering every node id. reserveVrecords() sizes it to
        // exactly N at buildMultiTier time and does NOT grow per-insert; without this a later
        // insert()'s encodeNewNodeMultiTier → getRecordMutView(id)/set_centroid_id would write
        // out of bounds (task #4). Only grow once the store is active (empty ⇒ pre-buildMultiTier
        // batch build, where reserveVrecords sizes it afterwards). Geometric growth avoids the
        // O(N²) realloc storm of one-by-one insert() (mirrors raw_flat_'s policy).
        if (!vrec_flat_.empty()) {
            // A non-empty store always has a positive stride (set by reserveVrecords/loadVrecords);
            // guard against a corrupt stride before it feeds an unbounded size_t multiply.
            assert(vrec_stride_ > 0);
            const size_t need = (static_cast<size_t>(id) + 1) * static_cast<size_t>(vrec_stride_);
            if (vrec_flat_.size() < need) {
                if (vrec_flat_.capacity() < need)
                    vrec_flat_.reserve(std::max(need, vrec_flat_.size() + vrec_flat_.size() / 2));
                vrec_flat_.resize(need, 0);
            }
        }

        // Centralized per-node store invariant (task #4 mechanization; mirrors the Step 11
        // checklist in ArcFlareIndex::encodeNewNodeMultiTier). Every graph-level per-node
        // store must cover the just-appended node exactly:
        //     active ⇒ container.size() == (id + 1) * stride
        // vrec_flat_ was task #4's OOB (reserveVrecords sized it to N at build, addNode did
        // not grow it per-insert). To add a NEW graph-level per-node store, append ONE row
        // below and grow it above. Always-on abort: guards heap corruption, not just a debug
        // build. Cost is O(#stores) integer comparisons — negligible vs the insert itself.
        {
            const size_t n = static_cast<size_t>(id) + 1;
            struct StoreInv { bool active; size_t size; size_t stride; const char* name; };
            const StoreInv stores[] = {
                // {active,               container.size(),      stride,                            name}
                {true,                    sign_mag_data_.size(), static_cast<size_t>(words_) * 2,   "sign_mag_data_"},
                {!vrec_flat_.empty(),     vrec_flat_.size(),     static_cast<size_t>(vrec_stride_), "vrec_flat_"},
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
        if (offsets_.size() == state_.size() + 1) return;
        offsets_.push_back(static_cast<uint32_t>(edge_ids_.size()));
    }

    // Commit neighbor lists for nodes [base_id .. base_id+adj.size()-1] which must all
    // have zero edges (just added via addNode() + finalizeCSR()). Appends edges in order
    // and patches offsets_ in-place. O(total edges in adj) — no shifting of existing data.
    void appendBatchEdges(uint32_t base_id,
                          const std::vector<std::vector<uint32_t>>& adj) {
        assert(base_id + adj.size() + 1 == offsets_.size());
        for (size_t i = 0; i < adj.size(); ++i) {
            offsets_[base_id + i] = static_cast<uint32_t>(edge_ids_.size());
            edge_ids_.insert(edge_ids_.end(), adj[i].begin(), adj[i].end());
        }
        offsets_.back() = static_cast<uint32_t>(edge_ids_.size());
    }

    // Add backlinks for a batch of newly-inserted nodes and rebuild CSR in one pass.
    // Must be called AFTER appendBatchEdges for the same batch.
    // new_adj[i] = neighbor list for node (base_id + i); only existing nodes (< base_id)
    // receive backlinks. A node v receives a backlink only if its current degree <
    // max_degree (simple cap, no re-pruning — caller may run rebuildGraphSelf if needed).
    // Complexity: O(N * avg_degree) for the full CSR rebuild.
    void addBacklinksForBatch(
        uint32_t base_id,
        const std::vector<std::vector<uint32_t>>& new_adj,
        int max_degree)
    {
        // Collect (v → new_id) pairs sorted by v for sequential access.
        std::vector<std::pair<uint32_t, uint32_t>> backlinks;
        backlinks.reserve(new_adj.size() * 8);
        for (size_t i = 0; i < new_adj.size(); ++i) {
            uint32_t new_id = base_id + static_cast<uint32_t>(i);
            for (uint32_t v : new_adj[i])
                if (v < base_id) backlinks.emplace_back(v, new_id);
        }
        if (backlinks.empty()) return;
        std::sort(backlinks.begin(), backlinks.end());

        // Build full adjacency list (includes newly appended nodes).
        const size_t N = state_.size();
        std::vector<std::vector<uint32_t>> full_adj(N);
        for (uint32_t v = 0; v < static_cast<uint32_t>(N); ++v) {
            uint32_t b = offsets_[v], e = offsets_[v + 1];
            full_adj[v].assign(edge_ids_.begin() + b, edge_ids_.begin() + e);
        }

        // Insert backlinks, capped at max_degree per node.
        size_t bi = 0;
        while (bi < backlinks.size()) {
            uint32_t v = backlinks[bi].first;
            size_t bj = bi;
            while (bj < backlinks.size() && backlinks[bj].first == v) ++bj;
            for (size_t k = bi; k < bj; ++k) {
                if (static_cast<int>(full_adj[v].size()) < max_degree)
                    full_adj[v].push_back(backlinks[k].second);
            }
            bi = bj;
        }

        resetEdges(full_adj);
    }

    // Bulk-replace all CSR edges from an adjacency list. Rebuilds offsets_ and edge_ids_.
    // adj.size() must equal state_.size(). Used by applyPermutation() and rebuild().
    void resetEdges(const std::vector<std::vector<uint32_t>>& adj) {
        assert(adj.size() == state_.size());
        const size_t N = state_.size();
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
        // Edge lens are invalidated by any topology change — caller must rebuild via buildEdgeLens().
        edge_lens_.clear();
        // Overflow backlinks refer to the pre-replacement topology and are no longer
        // valid after a wholesale edge replacement; drop them. Callers that must
        // preserve online-inserted backlinks call consolidateOverflow() first.
        overflow_.clear();
        overflow_count_ = 0;
    }

    // Reorder node IDs in-place according to old_id → new_id mapping o2n.
    // Remaps sign_mag_data_, vrec_flat_, and all edge IDs.
    // Invalidates rpq_blocks_ and packed_nodes_ — rebuild them after calling.
    // Used by reorderForLocality() (BFS/RCM/GORDER) before the index goes live.
    void applyPermutation(const std::vector<uint32_t>& o2n) {
        consolidateOverflow();   // fold backlinks into CSR before renumbering IDs
        const size_t N = state_.size();
        std::vector<std::vector<uint32_t>> adj(N);
        // Permute edge_lens_ (fp16 per-edge distances) in lock-step with edge_ids_.
        const bool has_lens = !edge_lens_.empty();
        std::vector<std::vector<uint16_t>> adj_lens(has_lens ? N : 0);
        for (uint32_t old_i = 0; old_i < (uint32_t)N; ++old_i) {
            uint32_t ni = o2n[old_i];
            uint32_t b = offsets_[old_i], e = offsets_[old_i + 1];
            adj[ni].reserve(e - b);
            for (uint32_t k = b; k < e; ++k) adj[ni].push_back(o2n[edge_ids_[k]]);
            if (has_lens) {
                adj_lens[ni].reserve(e - b);
                for (uint32_t k = b; k < e; ++k) adj_lens[ni].push_back(edge_lens_[k]);
            }
        }
        std::vector<uint64_t> new_bq(sign_mag_data_.size());
        const size_t wstride = (size_t)words_ * 2;
        for (uint32_t old_i = 0; old_i < (uint32_t)N; ++old_i) {
            std::memcpy(&new_bq[(size_t)o2n[old_i] * wstride], &sign_mag_data_[(size_t)old_i * wstride],
                        wstride * sizeof(uint64_t));
        }
        sign_mag_data_.swap(new_bq);
        if (!vrec_flat_.empty()) {
            std::vector<uint8_t> new_rec(vrec_flat_.size());
            const size_t rs = (size_t)vrec_stride_;
            for (uint32_t old_i = 0; old_i < (uint32_t)N; ++old_i)
                std::memcpy(&new_rec[(size_t)o2n[old_i] * rs], &vrec_flat_[(size_t)old_i * rs], rs);
            vrec_flat_.swap(new_rec);
        }
        resetEdges(adj);   // also clears edge_lens_
        if (has_lens) {
            // Repack permuted per-edge distances in the same CSR order as edge_ids_.
            edge_lens_.reserve(edge_ids_.size());
            for (const auto& row : adj_lens)
                for (uint16_t v : row) edge_lens_.push_back(v);
        }
        finalizeCSR();
        rpq_m_ = 0; rpq_offsets_.clear(); rpq_blocks_.clear(); rpq_fused_norm_ = false;
        packed_nodes_.clear();
    }

    // Replace the neighbor list for node_id. O(|edge_ids_|) worst case due to
    // vector erase/insert and offset fixup. Used during insert(), not on the search path.
    void setNeighbors(uint32_t node_id, std::vector<uint32_t> neighbors) {
        assert(static_cast<size_t>(node_id) + 1 < offsets_.size() && "call finalizeCSR() before setNeighbors()");
        uint32_t begin = offsets_[node_id];
        uint32_t end   = offsets_[node_id + 1];
        int old_count  = static_cast<int>(end - begin);
        int new_count  = static_cast<int>(neighbors.size());
        int delta      = new_count - old_count;

        if (delta == 0) {
            std::copy(neighbors.begin(), neighbors.end(), edge_ids_.begin() + begin);
        } else {
            edge_ids_.erase(edge_ids_.begin() + begin, edge_ids_.begin() + end);
            edge_ids_.insert(edge_ids_.begin() + begin, neighbors.begin(), neighbors.end());
            for (uint32_t i = node_id + 1; i < offsets_.size(); ++i)
                offsets_[i] = static_cast<uint32_t>(static_cast<int>(offsets_[i]) + delta);
        }
    }

    NeighborView getNeighbors(uint32_t node_id) const {
        assert(static_cast<size_t>(node_id) + 1 < offsets_.size() && "call finalizeCSR() before getNeighbors()");
        uint32_t begin = offsets_[node_id];
        uint32_t end   = offsets_[node_id + 1];
        return {edge_ids_.data() + begin, end - begin};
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
        assert(node < state_.size());
        if (overflow_.size() < state_.size()) overflow_.resize(state_.size());
        auto& row = overflow_[node];
        if (row.empty()) ++overflow_count_;
        row.push_back(target);
    }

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
        const size_t N = state_.size();
        std::vector<std::vector<uint32_t>> full_adj(N);
        for (uint32_t v = 0; v < static_cast<uint32_t>(N); ++v) {
            uint32_t b = offsets_[v], e = offsets_[v + 1];
            const size_t ov = (v < overflow_.size()) ? overflow_[v].size() : 0;
            auto& row = full_adj[v];
            row.reserve((e - b) + ov);
            row.assign(edge_ids_.begin() + b, edge_ids_.begin() + e);
            if (ov) row.insert(row.end(), overflow_[v].begin(), overflow_[v].end());
        }
        resetEdges(full_adj);   // clears overflow_ + overflow_count_ + edge_lens_
        finalizeCSR();
    }

    // Pointer into sign_mag_data_ for node_id. Length = words_*2 uint64_t.
    // Interleaved layout: [sign_word_0, mag_word_0, sign_word_1, mag_word_1, ...].
    const uint64_t* getNodeSign(uint32_t node_id) const {
        assert(node_id < state_.size());
        return sign_mag_data_.data() + static_cast<size_t>(node_id) * words_ * 2;
    }

    void removeNode(uint32_t node_id) {
        assert(node_id < state_.size());
        state_[node_id] = TOMBSTONE;
        any_tombstone_ = true; tombstone_scanned_ = true;
    }

    bool isTombstone(uint32_t node_id) const {
        assert(node_id < state_.size());
        return state_[node_id] == TOMBSTONE;
    }

    bool hasTombstones() const {
        if (!tombstone_scanned_) {
            any_tombstone_ = (std::find(state_.begin(), state_.end(), (State)TOMBSTONE) != state_.end());
            tombstone_scanned_ = true;
        }
        return any_tombstone_;
    }
    size_t size() const { return state_.size(); }

    size_t activeCount() const {
        return static_cast<size_t>(
            std::count(state_.begin(), state_.end(), ACTIVE));
    }

    int words() const { return words_; }

    // Compact the graph by removing all tombstoned nodes and renumbering IDs.
    // Caller must update external id_to_external_ and cluster_members_ tables
    // using the new contiguous IDs. Invalidates rpq_blocks_.
    void rebuild() {
        consolidateOverflow();   // preserve online-inserted backlinks through compaction
        finalizeCSR();
        size_t N = state_.size();
        std::vector<uint32_t> old_to_new(N, UINT32_MAX);
        uint32_t new_id = 0;
        for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i)
            if (state_[i] == ACTIVE) old_to_new[i] = new_id++;

        SoAGraph fresh(words_);
        fresh.sign_mag_data_.reserve(static_cast<size_t>(new_id) * words_ * 2);
        fresh.state_.reserve(new_id);
        fresh.offsets_.reserve(static_cast<size_t>(new_id) + 1);

        const bool has_lens = !edge_lens_.empty();
        for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i) {
            if (state_[i] != ACTIVE) continue;
            const uint64_t* bq = getNodeSign(i);
            fresh.sign_mag_data_.insert(fresh.sign_mag_data_.end(), bq, bq + words_ * 2);
            fresh.state_.push_back(ACTIVE);
            fresh.offsets_.push_back(static_cast<uint32_t>(fresh.edge_ids_.size()));

            auto nbrs = getNeighbors(i);
            uint32_t b = offsets_[i];
            for (uint32_t ki = 0; ki < static_cast<uint32_t>(nbrs.size()); ++ki) {
                uint32_t nbr = nbrs[ki];
                if (nbr >= static_cast<uint32_t>(N)) continue;
                if (state_[nbr] == ACTIVE) {
                    fresh.edge_ids_.push_back(old_to_new[nbr]);
                    if (has_lens) fresh.edge_lens_.push_back(edge_lens_[b + ki]);
                }
            }
        }
        fresh.offsets_.push_back(static_cast<uint32_t>(fresh.edge_ids_.size()));

        if (!vrec_flat_.empty()) {
            fresh.vrec_tier1_n_    = vrec_tier1_n_;
            fresh.vrec_tier2_n_    = vrec_tier2_n_;
            fresh.vrec_stride_ = vrec_stride_;
            fresh.vrec_flat_.resize((size_t)new_id * vrec_stride_, 0);
            uint32_t dst = 0;
            for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i) {
                if (state_[i] != ACTIVE) continue;
                if ((size_t)i * vrec_stride_ + vrec_stride_ <= vrec_flat_.size())
                    memcpy(fresh.vrec_flat_.data() + (size_t)dst * vrec_stride_,
                           vrec_flat_.data()       + (size_t)i   * vrec_stride_,
                           vrec_stride_);
                ++dst;
            }
        }

        words_           = fresh.words_;
        state_           = std::move(fresh.state_);
        any_tombstone_ = false; tombstone_scanned_ = true;
        offsets_         = std::move(fresh.offsets_);
        edge_ids_        = std::move(fresh.edge_ids_);
        edge_lens_       = std::move(fresh.edge_lens_);
        sign_mag_data_         = std::move(fresh.sign_mag_data_);
        vrec_flat_ = std::move(fresh.vrec_flat_);
        vrec_tier1_n_      = fresh.vrec_tier1_n_;
        vrec_tier2_n_      = fresh.vrec_tier2_n_;
        vrec_stride_   = fresh.vrec_stride_;
        rpq_m_ = 0;
        rpq_offsets_.clear();
        rpq_blocks_.clear();
    }

    std::shared_mutex& mutex() { return mutex_; }

    void serialize(std::ostream& os) {
        consolidateOverflow();   // persist online-inserted backlinks in the CSR
        finalizeCSR();
        auto n     = static_cast<uint32_t>(state_.size());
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
        os.write(reinterpret_cast<const char*>(state_.data()),    n * sizeof(State));
        check("state");
        os.write(reinterpret_cast<const char*>(offsets_.data()),  (n + 1) * sizeof(uint32_t));
        check("offsets");
        os.write(reinterpret_cast<const char*>(edge_ids_.data()), edges * sizeof(uint32_t));
        check("edge_ids");
        os.write(reinterpret_cast<const char*>(sign_mag_data_.data()),
                 static_cast<std::streamsize>(expected_sign * sizeof(uint64_t)));
        check("sign_mag_data");
    }

    void deserialize(std::istream& is) {
        uint32_t n = 0, w = 0, edges = 0;
        is.read(reinterpret_cast<char*>(&n),     sizeof(n));
        is.read(reinterpret_cast<char*>(&w),     sizeof(w));
        is.read(reinterpret_cast<char*>(&edges), sizeof(edges));
        if (!is) return;
        words_ = static_cast<int>(w);
        state_.resize(n);
        offsets_.resize(static_cast<size_t>(n) + 1);
        edge_ids_.resize(edges);
        sign_mag_data_.resize(static_cast<size_t>(n) * words_ * 2);
        is.read(reinterpret_cast<char*>(state_.data()),    n * sizeof(State));
        is.read(reinterpret_cast<char*>(offsets_.data()),  (n + 1) * sizeof(uint32_t));
        is.read(reinterpret_cast<char*>(edge_ids_.data()), edges * sizeof(uint32_t));
        is.read(reinterpret_cast<char*>(sign_mag_data_.data()),
                static_cast<std::streamsize>(static_cast<size_t>(n) * words_ * 2 * sizeof(uint64_t)));
        if (!is) {
            state_.clear(); offsets_.clear(); edge_ids_.clear();
            sign_mag_data_.clear();
            words_ = 0;
        }
    }

    // PackedGraphNode: cache-line-aligned structure co-locating VectorRecord and neighbor IDs.
    // 5 cache lines (320 bytes total) — prefetchPackedNode() warms all 5 in one call before ADC.
    static constexpr int PACKED_NODE_MAX_NBRS = 64;

    struct alignas(64) PackedGraphNode {
        VectorRecord rec;                          // 38 bytes [0..37]: tier1 + tier2 + metadata
        uint8_t  n_nbrs;                           //  1 byte  [38]: actual neighbor count (≤ 64)
        uint8_t  _pad0;                            //  1 byte  [39]
        uint32_t nbrs[PACKED_NODE_MAX_NBRS];       // 256 bytes [40..295]: neighbor node IDs
        uint8_t  _pad1[24];                        //  24 bytes [296..319]: pad to 320 bytes
    };
    static_assert(sizeof(PackedGraphNode) == 320, "PackedGraphNode must be 320 bytes");

    // Build packed_nodes_ from the current CSR and vrec_flat_.
    // Must be called after buildMultiTier() and before any prefetchPackedNode() use.
    void buildPackedNodes() {
        const size_t N = state_.size();
        packed_nodes_.resize(N);
        for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i) {
            auto& pn = packed_nodes_[i];
            if ((size_t)i * 38 + 38 <= vrec_flat_.size())
                memcpy(&pn.rec, vrec_flat_.data() + (size_t)i * 38, 38);
            uint32_t off_b = offsets_[i];
            uint32_t off_e = (i + 1 < offsets_.size()) ? offsets_[i + 1] : off_b;
            uint32_t cnt = static_cast<uint32_t>(
                std::min<size_t>(off_e - off_b, PACKED_NODE_MAX_NBRS));
            pn.n_nbrs = static_cast<uint8_t>(cnt);
            pn._pad0 = 0;
            if (cnt > 0)
                std::memcpy(pn.nbrs, edge_ids_.data() + off_b, cnt * sizeof(uint32_t));
        }
    }

    bool hasPackedNodes() const { return !packed_nodes_.empty(); }

    const PackedGraphNode* getPackedNode(uint32_t id) const {
        return packed_nodes_.data() + id;
    }

    // Issue 5 prefetch hints covering all 320 bytes (5 × 64-byte cache lines).
    // Call 1-2 nodes ahead of ADC scoring to fully hide DRAM latency.
    void prefetchPackedNode(uint32_t id) const {
        const char* p = reinterpret_cast<const char*>(packed_nodes_.data() + id);
        __builtin_prefetch(p,       0, 1);
        __builtin_prefetch(p +  64, 0, 1);
        __builtin_prefetch(p + 128, 0, 1);
        __builtin_prefetch(p + 192, 0, 1);
        __builtin_prefetch(p + 256, 0, 1);
    }

    // ---- VectorRecord flat byte storage ----
    // Allocate vrec_flat_ for n nodes. Stride = tier1_n + tier2_n + 6 bytes.
    // Call before any setRecordMutView()/getRecordConstView() access.
    void reserveVrecords(size_t n, int tier1_n = 16, int tier2_n = 16) {
        vrec_tier1_n_    = tier1_n;
        vrec_tier2_n_    = tier2_n;
        vrec_stride_ = tier1_n + tier2_n + 6;
        const size_t bytes = n * (size_t)vrec_stride_;
        if (n > vrec_flat_.max_size() / (size_t)vrec_stride_) {
            fprintf(stderr, "[ArcFlare][FATAL] reserveVrecords overflow: n=%zu stride=%d bytes=%zu max=%zu\n",
                    n, vrec_stride_, bytes, vrec_flat_.max_size());
            throw std::length_error("reserveVrecords: n*stride exceeds vector max_size");
        }
        vrec_flat_.assign(bytes, 0);
    }

    VectorRecordConstView getRecordConstView(uint32_t node_id) const {
        return vrec_const_view(vrec_flat_.data(), node_id, vrec_tier1_n_, vrec_tier2_n_);
    }

    VectorRecordView getRecordMutView(uint32_t node_id) {
        return vrec_view(vrec_flat_.data(), node_id, vrec_tier1_n_, vrec_tier2_n_);
    }

    void prefetchRecord(uint32_t node_id) const {
        if ((size_t)node_id * vrec_stride_ < vrec_flat_.size())
            __builtin_prefetch(vrec_flat_.data() + (size_t)node_id * vrec_stride_, 0, 3);
    }
    void prefetchNeighbors(uint32_t node_id) const {
        if (static_cast<size_t>(node_id) + 1 < offsets_.size())
            __builtin_prefetch(edge_ids_.data() + offsets_[node_id], 0, 2);
    }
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

    bool hasVrecords() const { return !vrec_flat_.empty(); }

    // ---- SymphonyQG: co-located neighbor sign_mag codes ----
    // buildNeighborCodes() concatenates each node's neighbors' sign_mag data into
    // a single contiguous array. After calling it, getNeighborCodes(node_id) returns
    // a pointer to [n_neighbors * words_*2] uint64_t in sequential memory, enabling
    // cache-efficient beam search without random accesses into sign_mag_data_.
    // Must be called after finalizeCSR(). Not serialized — rebuild after load().
    void buildNeighborCodes() {
        finalizeCSR();
        const size_t N = static_cast<size_t>(state_.size());
        size_t total = 0;
        for (size_t i = 0; i < N; ++i)
            total += getNeighbors(static_cast<uint32_t>(i)).size();
        neighbor_codes_.resize(total * static_cast<size_t>(words_) * 2);
        neighbor_codes_offsets_.resize(N + 1);

        size_t off = 0;
        const size_t wstride = static_cast<size_t>(words_) * 2;
        for (size_t i = 0; i < N; ++i) {
            neighbor_codes_offsets_[i] = off;
            auto nbrs = getNeighbors(static_cast<uint32_t>(i));
            for (uint32_t nbr : nbrs) {
                const uint64_t* src = sign_mag_data_.data() + static_cast<size_t>(nbr) * wstride;
                std::copy(src, src + wstride, neighbor_codes_.data() + off);
                off += wstride;
            }
        }
        neighbor_codes_offsets_[N] = off;
    }

    // Returns pointer to sequential sign_mag codes for all neighbors of node_id.
    // Length = getNeighbors(node_id).size() * words_*2 uint64_t.
    // Returns nullptr if buildNeighborCodes() was not called.
    const uint64_t* getNeighborCodes(uint32_t node_id) const {
        if (neighbor_codes_.empty()) return nullptr;
        return neighbor_codes_.data() + neighbor_codes_offsets_[node_id];
    }

    bool hasNeighborCodes() const { return !neighbor_codes_.empty(); }

    // ---- FINGER: per-edge squared-distance overlay (fp16) ----
    // Stores d(pivot, neighbor)² as fp16 for every edge, parallel to edge_ids_.
    // Used in triangle-inequality early-exit during beam search:
    //   lb = (sqrt(d_qx) - sqrt(d_xu))²  ≤  d(q,u)²  (sound lower bound)
    // adj_dists[i][j] = float squared L2 distance from node i to its j-th neighbor.
    // adj_dists.size() must equal state_.size(); adj_dists[i].size() must equal degree(i).
    void buildEdgeLens(const std::vector<std::vector<float>>& adj_dists) {
        finalizeCSR();
        const size_t N = state_.size();
        assert(adj_dists.size() == N);
        edge_lens_.resize(edge_ids_.size());
        for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i) {
            uint32_t b = offsets_[i], e = offsets_[i + 1];
            assert(adj_dists[i].size() == static_cast<size_t>(e - b));
            for (uint32_t k = b; k < e; ++k)
                edge_lens_[k] = float_to_fp16(adj_dists[i][k - b]);
        }
    }

    bool hasEdgeLens() const { return !edge_lens_.empty(); }

    // Save edge_lens_ to binary stream (separate sidecar file).
    void saveEdgeLens(std::ostream& os) const {
        uint64_t sz = static_cast<uint64_t>(edge_lens_.size());
        os.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
        if (sz > 0)
            os.write(reinterpret_cast<const char*>(edge_lens_.data()),
                     static_cast<std::streamsize>(sz * sizeof(uint16_t)));
    }

    // Load edge_lens_ from binary stream. Returns true on success.
    bool loadEdgeLens(std::istream& is) {
        uint64_t sz = 0;
        is.read(reinterpret_cast<char*>(&sz), sizeof(sz));
        if (!is || sz == 0) return false;
        edge_lens_.resize(sz);
        is.read(reinterpret_cast<char*>(edge_lens_.data()),
                static_cast<std::streamsize>(sz * sizeof(uint16_t)));
        if (!is) { edge_lens_.clear(); return false; }
        return true;
    }

    // Pointer to the fp16 per-edge distances for node_id's neighbor list.
    // Parallel to getNeighbors(node_id): edge_lens_[k] = d(node_id, neighbors[k])².
    // Returns nullptr if buildEdgeLens() was not called.
    const uint16_t* getEdgeLens(uint32_t node_id) const {
        if (edge_lens_.empty() || static_cast<size_t>(node_id) + 1 >= offsets_.size())
            return nullptr;
        return edge_lens_.data() + offsets_[node_id];
    }

    // ---- Routing PQ: contiguous per-node neighbor-code store ----
    // rpq_blocks_ packs each node's neighbors' RoutingPQ codes in 16-wide blocks
    // for vpshufb batch scoring. See buildRoutingPQ() for the block layout.
    int rpqM() const { return rpq_m_; }
    bool hasRoutingPQ() const { return !rpq_blocks_.empty() && rpq_m_ > 0; }
    size_t rpqBlockBytes() const { return (size_t)rpq_m_ * 8 + 32; }
    bool rpqFusedNorm() const { return rpq_fused_norm_; }
    float rpqBlockNorm(const uint8_t* block, int n) const {
        const uint16_t* normp = reinterpret_cast<const uint16_t*>(
            block + (size_t)((rpq_m_ + 1) / 2) * 16);
        return bf16_to_float(normp[n]);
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
        FILE* f = fopen(path.c_str(), "wb");
        if (!f) throw std::runtime_error("SoAGraph::saveRoutingPQ: cannot open " + path);
        uint64_t n_off = rpq_offsets_.size();
        uint64_t n_blk_bytes = rpq_blocks_.size();
        uint32_t hdr[2] = {(uint32_t)rpq_m_, (uint32_t)1};
        fwrite(hdr, sizeof(hdr), 1, f);
        fwrite(&n_off, sizeof(n_off), 1, f);
        fwrite(rpq_offsets_.data(), sizeof(uint32_t), n_off, f);
        fwrite(&n_blk_bytes, sizeof(n_blk_bytes), 1, f);
        fwrite(rpq_blocks_.data(), 1, n_blk_bytes, f);
        fclose(f);
    }
    bool loadRoutingPQ(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return false;
        uint32_t hdr[2] = {0, 0};
        if (fread(hdr, sizeof(hdr), 1, f) != 1) { fclose(f); return false; }
        rpq_m_ = (int)hdr[0];
        rpq_fused_norm_ = (hdr[1] == 1);
        uint64_t n_off = 0;
        if (fread(&n_off, sizeof(n_off), 1, f) != 1) { fclose(f); return false; }
        rpq_offsets_.resize(n_off);
        if (n_off && fread(rpq_offsets_.data(), sizeof(uint32_t), n_off, f) != n_off) {
            fclose(f); rpq_offsets_.clear(); rpq_m_ = 0; return false;
        }
        uint64_t n_blk_bytes = 0;
        if (fread(&n_blk_bytes, sizeof(n_blk_bytes), 1, f) != 1) { fclose(f); return false; }
        rpq_blocks_.resize(n_blk_bytes);
        if (n_blk_bytes && fread(rpq_blocks_.data(), 1, n_blk_bytes, f) != n_blk_bytes) {
            fclose(f); rpq_blocks_.clear(); rpq_offsets_.clear(); rpq_m_ = 0; return false;
        }
        fclose(f);
        return true;
    }

    void saveVrecords(const std::string& path) const {
        FILE* f = fopen(path.c_str(), "wb");
        if (!f) throw std::runtime_error("SoAGraph::saveVrecords: cannot open " + path);
        int stride = std::max(vrec_stride_, 1);
        uint32_t n_recs = (uint32_t)(vrec_flat_.size() / stride);
        uint32_t hdr[4] = {n_recs, (uint32_t)vrec_tier1_n_, (uint32_t)vrec_tier2_n_, (uint32_t)vrec_stride_};
        fwrite(hdr, sizeof(hdr), 1, f);
        fwrite(vrec_flat_.data(), 1, vrec_flat_.size(), f);
        fclose(f);
    }

    void loadVrecords(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("loadVrecords: cannot open " + path);
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        uint32_t hdr[4] = {0, 16, 16, 38};
        bool got_hdr = (fread(hdr, sizeof(hdr), 1, f) == 1);
        bool new_fmt = got_hdr
            && hdr[3] == (uint32_t)(hdr[1] + hdr[2] + 6)
            && hdr[1] >= 1 && hdr[1] <= 128
            && (hdr[1] & (hdr[1] - 1)) == 0
            && hdr[2] >= 1 && hdr[2] <= 64
            && sz == (long)(16 + (uint64_t)hdr[0] * hdr[3]);
        if (new_fmt) {
            vrec_tier1_n_    = (int)hdr[1];
            vrec_tier2_n_    = (int)hdr[2];
            vrec_stride_ = (int)hdr[3];
            vrec_flat_.resize((size_t)hdr[0] * vrec_stride_);
            fread(vrec_flat_.data(), 1, vrec_flat_.size(), f);
        } else {
            fseek(f, 0, SEEK_SET);
            vrec_tier1_n_ = 16; vrec_tier2_n_ = 16; vrec_stride_ = 38;
            vrec_flat_.resize(sz);
            fread(vrec_flat_.data(), 1, sz, f);
        }
        fclose(f);
    }

private:
    int                   words_;              // sign-plane words per node: dim/64
    std::vector<State>    state_;              // per-node ACTIVE/TOMBSTONE flag
    mutable bool          tombstone_scanned_ = false; // lazy scan flag for hasTombstones()
    mutable bool          any_tombstone_     = false;
    // CSR edge list: node i's neighbors are edge_ids_[offsets_[i]..offsets_[i+1]-1].
    std::vector<uint32_t> offsets_;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> edge_ids_;
    // FINGER per-edge overlay: edge_lens_[k] = fp16(d(node_i, neighbor_k)²), parallel to edge_ids_.
    // Empty unless buildEdgeLens() was called. Cleared by resetEdges().
    std::vector<uint16_t> edge_lens_;
    // Overflow backlink lists for online insert() — see addOverflowEdge()/consolidateOverflow().
    // overflow_[i] holds neighbor IDs appended to node i after CSR finalization without
    // shifting edge_ids_. overflow_count_ tracks the number of non-empty rows so hot paths
    // gate all overflow work on a single `overflow_count_ != 0` branch.
    std::vector<std::vector<uint32_t>> overflow_;
    size_t overflow_count_ = 0;
    // Interleaved sign/magnitude words: node i at index i*words_*2.
    // Pairs: (sign_word_j, mag_word_j) for j in [0, words_). Matches SignQuantizer layout.
    std::vector<uint64_t> sign_mag_data_;
    mutable std::shared_mutex mutex_;          // shared=search, unique=insert/remove/rebuild
    // Flat VectorRecord store: node i at byte offset i*vrec_stride_.
    // Layout per node: vrec_tier1_n_ bytes (tier-1 sign bits) +
    //                  vrec_tier2_n_ bytes (tier-2 4-bit PQ nibbles) + 6 bytes metadata.
    std::vector<uint8_t>  vrec_flat_;
    int vrec_tier1_n_    = 16;  // tier-1 byte count = dim/8
    int vrec_tier2_n_    = 16;  // tier-2 byte count = m_pq/2
    int vrec_stride_ = 38;      // vrec_tier1_n_ + vrec_tier2_n_ + 6
    std::vector<PackedGraphNode> packed_nodes_; // optional DiskANN-style cache-aligned overlay

    int                   rpq_m_ = 0;            // RoutingPQ subspace count M
    bool                  rpq_fused_norm_ = false; // true: bf16 norms fused into each block
    // CSR-style offsets into rpq_blocks_: node i uses blocks [rpq_offsets_[i], rpq_offsets_[i+1]).
    std::vector<uint32_t> rpq_offsets_;
    // Packed neighbor RoutingPQ code blocks, 16 neighbors per block.
    // Block layout: ((M+1)/2)*16 bytes of 4-bit codes + 32 bytes of 16 × bf16 norms.
    // Enables vpshufb batch scoring of 16 neighbors with M/2 shuffles per block.
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> rpq_blocks_;

    // SymphonyQG co-located neighbor codes:
    // neighbor_codes_[neighbor_codes_offsets_[i] .. neighbor_codes_offsets_[i+1]-1] holds
    // the sign_mag words for all neighbors of node i in edge order.
    // Length per neighbor = words_*2 uint64_t. Built by buildNeighborCodes().
    // Not serialized — rebuild after load() via buildNeighborCodes().
    std::vector<uint64_t> neighbor_codes_;
    std::vector<size_t>   neighbor_codes_offsets_;  // [N+1] offsets into neighbor_codes_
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
    const size_t N = state_.size();
    const size_t blk_bytes = (size_t)M * 8 + 32;
    const int planes = (M + 1) / 2;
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
    for (size_t i = 0; i < N; ++i) {
        uint32_t b = offsets_[i];
        uint32_t nn = offsets_[i + 1] - b;
        uint8_t* base = rpq_blocks_.data() + (size_t)rpq_offsets_[i] * blk_bytes;
        for (uint32_t blk = 0; blk * BLK < nn; ++blk) {
            uint8_t* blkp = base + (size_t)blk * blk_bytes;
            uint8_t* codep = blkp;
            uint16_t* normp = reinterpret_cast<uint16_t*>(blkp + (size_t)planes * 16);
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
                normp[n] = float_to_bf16(node_norm_sq[nbr]);
            }
        }
    }
}

} // namespace ArcFlare
