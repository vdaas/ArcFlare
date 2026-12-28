// src/IndexBuild.cpp — Graph/multi-tier construction, quantization training, compaction, and reorder.
#include "arcflare/Index.hpp"
#include "arcflare/AnisoPQ.hpp"
#include "arcflare/DiskRawStore.hpp"
#include "arcflare/PCAProjector.hpp"
#include "arcflare/QueryNorm.hpp"
#include "arcflare/Sq42u.hpp"
#include "IndexInternal.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ArcFlare {
void ArcFlareIndex::invalidateUpperCaches() {
    hnsw_upper_.invalidateDense();
    upper_sq4u_once_ = std::make_unique<std::once_flag>();
    freeVecMem(upper_sq4u_codes_);
    upper_pdsq8_once_ = std::make_unique<std::once_flag>();
    freeVecMem(upper_pdsq8_codes_);
}

size_t ArcFlareIndex::buildNativeUpper(const HnswUpper::NativeParams& p) {
    if (!graph_) throw std::runtime_error("buildNativeUpper: no graph loaded");
    if (!p.valid()) throw std::invalid_argument("buildNativeUpper: invalid HnswUpper::NativeParams");
    if (is_inner_product_ || prop_.metric == ArcFlare::MetricType::InnerProduct)
        throw std::runtime_error("buildNativeUpper: inner-product metric is not supported");
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    const size_t N = graph_->size();
    const size_t D = static_cast<size_t>(prop_.dimension);
    if (N == 0 || raw_flat_.size() < N * D)
        throw std::runtime_error("buildNativeUpper: index has no fp16 vector store");
    const bool ang = prop_.metric == ArcFlare::MetricType::Angular || prop_.metric == ArcFlare::MetricType::Cosine;
    UpperRawDist dist(raw_flat_.data(), prop_.dimension, ang);
    auto alive = [&](uint32_t id) { return !graph_->isTombstone(id); };
    auto eligible = [&](uint32_t id) { return upperRowEligible(raw_flat_.data(), prop_.dimension, ang, id); };
    HnswUpper u = HnswUpper::buildNative(N, p, dist, alive, eligible);
    if (u.empty()) throw std::runtime_error("buildNativeUpper: no live node to build a hierarchy from");
    const size_t n_up = u.n_nodes;
    setHnswUpper(std::move(u));
    return n_up;
}

// (AF_INDEX_PER_NODE_STORES moved to IndexInternal.hpp)

// ---------------------------------------------------------------------------
// rebuild
//
// Compacts tombstoned (removed) nodes from the graph and raw_flat_ store.
//
// Steps:
//   1. Build old_to_new mapping: maps each live node's old ID → new contiguous ID.
//      Tombstoned nodes receive sentinel (uint32_t)-1 and are skipped.
//   2. Copy raw_flat_ rows for live nodes only, into a compacted new_flat.
//   3. Call SoAGraph::rebuild() to compact sign bits and CSR neighbour lists,
//      remapping all stored neighbour IDs via old_to_new internally.
//   4. Re-select entry_points from the rebuilt graph (k-means++ style).
// ---------------------------------------------------------------------------
void ArcFlareIndex::rebuild() {
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    ++struct_epoch_;
    ensureRpqLoaded();
    const bool u8_only = raw_flat_.empty() && has_raw_u8_ && raw_u8_dpad_ >= prop_.dimension;
    if (!u8_only) ensureRawFp16();
    const size_t N = graph_->size();
    const int D = prop_.dimension;
    // Step 1: Build old→new contiguous ID mapping; skip tombstoned nodes.
    std::vector<uint32_t> old_to_new(N, static_cast<uint32_t>(-1));
    uint32_t next_id = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i) {
        if (!graph_->isTombstone(i)) old_to_new[i] = next_id++;
    }
    const bool has_compaction = (next_id != N);
    hnsw_upper_.remap(old_to_new, next_id); // B1: drop compacted-away nodes, re-key survivors
    upper_has_tombstones_ = false;
    invalidateUpperCaches();

    // Compact per-node code arrays using old_to_new mapping
    auto compact_codes = [&](auto& vec, size_t stride) {
        if (vec.empty() || !has_compaction) return;
        using T = typename std::decay_t<decltype(vec)>::value_type;
        std::decay_t<decltype(vec)> new_vec((size_t)next_id * stride);
        for (uint32_t i = 0; i < (uint32_t)N; ++i) {
            if (old_to_new[i] == static_cast<uint32_t>(-1)) continue;
            std::memcpy(&new_vec[(size_t)old_to_new[i] * stride], &vec[(size_t)i * stride], stride * sizeof(T));
        }
        vec.swap(new_vec);
    };

    if (u8_only) {
        if (has_compaction) {
            compact_codes(raw_s8_, static_cast<size_t>(raw_u8_dpad_));
            compact_codes(raw_u8_nsq_, static_cast<size_t>(1));
        }
    } else if (has_compaction) {
        std::decay_t<decltype(raw_flat_)> new_flat(static_cast<size_t>(next_id) * D);
        for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i) {
            if (old_to_new[i] == static_cast<uint32_t>(-1)) continue;
            size_t src_off = static_cast<size_t>(i) * D;
            size_t dst_off = static_cast<size_t>(old_to_new[i]) * D;
            if (src_off + D <= raw_flat_.size()) {
                std::copy(raw_flat_.begin() + static_cast<ptrdiff_t>(src_off),
                          raw_flat_.begin() + static_cast<ptrdiff_t>(src_off + D),
                          new_flat.begin() + static_cast<ptrdiff_t>(dst_off));
            }
        }
        raw_flat_ = std::move(new_flat);
    }

    // Compact EVERY per-node store from the single registry (raw_flat_ handled above).
    // Driving the loop from AF_INDEX_PER_NODE_STORES makes it structurally impossible to
    // forget a registered store here — this closes the task #3 gap where sq4_codes_/
    // sq4_meta_/sq2_codes_/sq2_meta_/rabitq_x0_ were silently left un-compacted (same
    // root-cause family as task #4/#6). compact_codes() no-ops on an empty store.
#define AF_COMPACT(active, cont, stride, name)                                                                         \
    if (active) compact_codes(cont, (stride));
    AF_INDEX_PER_NODE_STORES(AF_COMPACT)
#undef AF_COMPACT

    graph_->rebuild();

    // Rebuild RoutingPQ contiguous store post-compaction
    if (has_routing_pq_ && !routing_pq_codes_.empty()) {
        graph_->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(), routing_pq_norm_sq_.data());
    }

    // Invalidate lazy cluster cache and ext->internal lookup after structural changes
    invalidateClusterTables();
    if (!id_to_external_.empty()) {
        uint32_t mx = next_external_id_;
        for (uint32_t ext_id : id_to_external_) {
            if (ext_id != UINT32_MAX && ext_id >= mx) mx = ext_id + 1u;
        }
        next_external_id_ = mx;
    } else {
        next_external_id_ = static_cast<uint32_t>(graph_->size());
    }
    if (ext_to_internal_mtx_) {
        std::lock_guard<std::mutex> g(*ext_to_internal_mtx_);
        ext_to_internal_.clear();
    }

    int n_ep = std::min(prop_.n_entry_points, static_cast<int>(graph_->size()));
    entry_points_ = selectEntryPoints(*graph_, n_ep);
}

std::vector<uint32_t> ArcFlareIndex::selectEntryPoints(const SoAGraph& graph, int n, uint32_t seed) {
    if (n <= 0 || graph.size() == 0) return {};

    const int words = graph.words();
    const int D = words * 64;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> pick(0, static_cast<uint32_t>(graph.size()) - 1);

    std::vector<uint32_t> selected;
    selected.reserve(static_cast<size_t>(n));

    for (int attempt = 0; attempt < 1000 && selected.empty(); ++attempt) {
        uint32_t c = pick(rng);
        if (!graph.isTombstone(c)) selected.push_back(c);
    }
    if (selected.empty()) return {};

    if (graph.words() == 0) {
        for (int attempt = 0; attempt < 2000 && static_cast<int>(selected.size()) < n; ++attempt) {
            uint32_t c = pick(rng);
            if (graph.isTombstone(c)) continue;
            bool already = false;
            for (uint32_t s : selected) {
                if (s == c) {
                    already = true;
                    break;
                }
            }
            if (!already) selected.push_back(c);
        }
        return selected;
    }

    // activeCount() is O(1) and the graph does not change in here: evaluate it once. The candidate draws do not depend
    // on the selection either, so each round draws all of them first and prefetches their rows (the same rng sequence
    // as drawing one per iteration): the loop is bound by cache misses on random nodes, not by signDist.
    const int cand_size =
        static_cast<int>(selected.size()) < n ? std::min(200, static_cast<int>(graph.activeCount())) : 0;
    std::vector<uint32_t> cands(static_cast<size_t>(cand_size));
    while (static_cast<int>(selected.size()) < n) {
        if (cand_size == 0) break;
        float best_min_dist = -1.0f;
        uint32_t best_id = selected[0];

        for (uint32_t& c : cands) {
            c = pick(rng);
            __builtin_prefetch(graph.getNodeSign(c), 0, 1);
        }
        for (const uint32_t c : cands) {
            if (graph.isTombstone(c)) continue;

            bool already = false;
            for (uint32_t s : selected) {
                if (s == c) {
                    already = true;
                    break;
                }
            }
            if (already) continue;

            float min_d = std::numeric_limits<float>::infinity();
            for (uint32_t s : selected) {
                float d = signDist(graph.getNodeSign(s), graph.getNodeSign(c), words, D);
                if (d < min_d) min_d = d;
            }
            if (min_d > best_min_dist) {
                best_min_dist = min_d;
                best_id = c;
            }
        }
        if (best_min_dist < 0.0f) break;
        selected.push_back(best_id);
    }
    return selected;
}

void ArcFlareIndex::reorderForLocality(ReorderMode mode) {
    std::unique_lock<std::shared_mutex> lock;
    if (graph_) lock = std::unique_lock<std::shared_mutex>(graph_->mutex());
    ++struct_epoch_;
    const size_t N = graph_->size();
    if (N == 0) return;
    ensureRpqLoaded();
    const bool u8_only = raw_flat_.empty() && has_raw_u8_ && raw_u8_dpad_ >= prop_.dimension;
    if (!u8_only) ensureRawFp16();
    // Fold online-inserted backlinks into the CSR before computing the locality
    // ordering — the BFS/RCM/GORDER passes below read getNeighbors() (CSR only).
    graph_->consolidateOverflow();
    // A small number of tombstones (e.g. zero-norm holes fixed at load) is
    // harmless: they are permuted like live nodes, skip to UINT32_MAX in
    // search, and do not affect recall.  Only reject when tombstones are
    // numerous enough to waste significant memory (>0.1% of N).
    if (graph_->hasTombstones()) {
        size_t n_tomb = 0;
        for (size_t i = 0; i < N; ++i)
            if (graph_->isTombstone(i)) ++n_tomb;
        if (n_tomb > N / 1000)
            throw std::runtime_error("reorderForLocality: too many tombstones, call compact_tombstones() first");
    }

    std::vector<uint32_t> o2n(N, UINT32_MAX);
    uint32_t next_id = 0;
    auto place = [&](uint32_t old_id) {
        if (o2n[old_id] == UINT32_MAX) {
            o2n[old_id] = next_id++;
            return true;
        }
        return false;
    };

    if (mode == ReorderMode::GORDER) {
        constexpr int W = 5;
        uint32_t seed = 0, best_deg = 0;
        for (uint32_t i = 0; i < (uint32_t)N; ++i) {
            const uint32_t d = graph_->neighborCount(i);
            if (d > best_deg) {
                best_deg = d;
                seed = i;
            }
        }
        std::vector<uint8_t> gain(N, 0);
        std::vector<uint32_t> buckets[W + 1];
        for (int g = 1; g <= W; ++g) buckets[g].reserve(256);
        auto add_to_window = [&](uint32_t x) {
            for (uint32_t u : graph_->getNeighbors(x)) {
                if (u >= N || o2n[u] != UINT32_MAX) continue;
                const uint8_t ng = static_cast<uint8_t>(gain[u] + 1);
                gain[u] = ng;
                if (ng <= W) buckets[ng].push_back(u);
            }
        };
        auto remove_from_window = [&](uint32_t x) {
            for (uint32_t u : graph_->getNeighbors(x)) {
                if (u >= N || o2n[u] != UINT32_MAX) continue;
                const uint8_t g = gain[u];
                if (g > 0) {
                    const uint8_t ng = static_cast<uint8_t>(g - 1);
                    gain[u] = ng;
                    if (ng > 0) buckets[ng].push_back(u);
                }
            }
        };
        uint32_t win[W];
        int win_sz = 0, win_pos = 0;
        uint32_t scan_cursor = 0;
        place(seed);
        add_to_window(seed);
        win[win_pos] = seed;
        win_pos = (win_pos + 1) % W;
        ++win_sz;
        for (size_t step = 1; step < N; ++step) {
            uint32_t best = UINT32_MAX;
            for (int g = W; g >= 1 && best == UINT32_MAX; --g) {
                auto& b = buckets[g];
                while (!b.empty()) {
                    const uint32_t c = b.back();
                    b.pop_back();
                    if (o2n[c] == UINT32_MAX && gain[c] == g) {
                        best = c;
                        break;
                    }
                }
            }
            if (best == UINT32_MAX) {
                while (scan_cursor < (uint32_t)N && o2n[scan_cursor] != UINT32_MAX) ++scan_cursor;
                best = scan_cursor;
            }
            place(best);
            if (win_sz == W) {
                remove_from_window(win[win_pos]);
            } else {
                ++win_sz;
            }
            win[win_pos] = best;
            win_pos = (win_pos + 1) % W;
            add_to_window(best);
        }
    } else {
        std::vector<uint32_t> queue;
        queue.reserve(N);
        auto push = [&](uint32_t old_id) {
            if (place(old_id)) queue.push_back(old_id);
        };
        if (mode == ReorderMode::RCM) {
            uint32_t seed = 0, mind = UINT32_MAX;
            for (uint32_t i = 0; i < (uint32_t)N; ++i) {
                uint32_t d = graph_->neighborCount(i);
                if (d < mind) {
                    mind = d;
                    seed = i;
                }
            }
            push(seed);
            std::vector<uint32_t> nb;
            for (size_t head = 0; head < queue.size(); ++head) {
                uint32_t x = queue[head];
                nb.clear();
                for (uint32_t u : graph_->getNeighbors(x))
                    if (u < N && o2n[u] == UINT32_MAX) nb.push_back(u);
                std::sort(nb.begin(), nb.end(),
                          [&](uint32_t a, uint32_t b) { return graph_->neighborCount(a) < graph_->neighborCount(b); });
                for (uint32_t u : nb) push(u);
            }
        } else {
            if (hnsw_upper_.entry < N) push(hnsw_upper_.entry);
            for (uint32_t ep : entry_points_)
                if (ep < N) push(ep);
            if (next_id == 0) push(0);
            for (size_t head = 0; head < queue.size(); ++head) {
                uint32_t x = queue[head];
                for (uint32_t u : graph_->getNeighbors(x))
                    if (u < N) push(u);
            }
        }
        for (uint32_t i = 0; i < (uint32_t)N; ++i)
            if (o2n[i] == UINT32_MAX) o2n[i] = next_id++;
        if (mode == ReorderMode::RCM) {
            for (uint32_t i = 0; i < (uint32_t)N; ++i) o2n[i] = (uint32_t)(N - 1) - o2n[i];
        }
    }

    // Repair BEFORE permuting anything: permute_rows() below writes N rows, so a short
    // id_to_external_ (a path that appended nodes without growing it) would be a heap overflow.
    extendExternalIdentity(id_to_external_, N, next_external_id_);
    if (!id_to_external_.empty() && id_to_external_.size() != N)
        throw std::logic_error("reorderForLocality: id_to_external_ larger than node count");

    graph_->applyPermutation(o2n);

    auto permute_rows = [&](auto& vec, size_t stride) {
        if (vec.empty()) return;
        // A sidecar loaded for an index with trailing tombstones covers only the live prefix;
        // pad with zero rows (tombstones are never scored) so all N rows can be moved safely.
        if (vec.size() < N * stride) vec.resize(N * stride);
        using T = typename std::decay_t<decltype(vec)>::value_type;
        if (vec.size() * sizeof(T) >= (size_t{256} << 20)) {
            // In-place cycle-following permutation avoids doubling multi-GB raw vector stores.
            std::vector<uint64_t> done((N + 63u) >> 6, 0u);
            std::vector<T> tmp_a(stride), tmp_b(stride);
            const size_t row_bytes = stride * sizeof(T);
            for (uint32_t start = 0; start < static_cast<uint32_t>(N); ++start) {
                if ((done[start >> 6] >> (start & 63u)) & 1u) continue;
                uint32_t cur = o2n[start];
                if (cur == start) {
                    done[start >> 6] |= 1ull << (start & 63u);
                    continue;
                }
                std::memcpy(tmp_a.data(), &vec[static_cast<size_t>(start) * stride], row_bytes);
                while (cur != start) {
                    std::memcpy(tmp_b.data(), &vec[static_cast<size_t>(cur) * stride], row_bytes);
                    std::memcpy(&vec[static_cast<size_t>(cur) * stride], tmp_a.data(), row_bytes);
                    done[cur >> 6] |= 1ull << (cur & 63u);
                    tmp_a.swap(tmp_b);
                    cur = o2n[cur];
                }
                std::memcpy(&vec[static_cast<size_t>(start) * stride], tmp_a.data(), row_bytes);
                done[start >> 6] |= 1ull << (start & 63u);
            }
            return;
        }
        std::decay_t<decltype(vec)> nv(vec.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N * stride >= 65536)
#endif
        for (uint32_t i = 0; i < (uint32_t)N; ++i)
            std::memcpy(&nv[(size_t)o2n[i] * stride], &vec[(size_t)i * stride], stride * sizeof(T));
        vec.swap(nv);
    };
    permute_rows(raw_flat_, (size_t)prop_.dimension); // stride = original dim, not d_eff_
    if (u8_only) {
        permute_rows(raw_s8_, static_cast<size_t>(raw_u8_dpad_));
        permute_rows(raw_u8_nsq_, static_cast<size_t>(1));
    }
    // Every other per-node store comes from the AF_INDEX_PER_NODE_STORES registry, so a
    // newly registered store cannot be forgotten here (rabitq_x0_/secondary_cid_/
    // global_sign_codes_ were, when this was a hand-written list). id_to_external_ is
    // permuted by the same loop when present; it is (re)built below only when empty.
    const bool had_external = !id_to_external_.empty();
#define AF_PERMUTE(active, cont, stride, name)                                                                         \
    if (active) permute_rows(cont, (stride));
    AF_INDEX_PER_NODE_STORES(AF_PERMUTE)
#undef AF_PERMUTE
    for (auto& ep : entry_points_)
        if (ep < N) ep = o2n[ep];
    hnsw_upper_.remap(o2n, o2n.size());
    if (!medoid_router_.empty()) medoid_router_.remap(o2n, o2n.size());
    invalidateUpperCaches(); // dense uid order / per-uid codes depend on the old ids
    invalidateClusterTables();

    if (has_routing_pq_) graph_->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(), routing_pq_norm_sq_.data());
    syncRaBitQAfterReorder();

    if (!had_external) {
        id_to_external_.assign(N, 0);
        for (uint32_t old_i = 0; old_i < (uint32_t)N; ++old_i) id_to_external_[o2n[old_i]] = old_i;
    }
    if (ext_to_internal_mtx_) {
        std::lock_guard<std::mutex> g(*ext_to_internal_mtx_);
        ext_to_internal_.clear();
    }
}

// (AF_INDEX_PER_NODE_STORES stays defined in IndexInternal.hpp)

void ArcFlareIndex::releaseSignMag() {
    if (graph_) graph_->releaseSignMag();
}

void ArcFlareIndex::releaseRedundantRawFp16() {
    if (is_angular_ || is_inner_product_ || raw_flat_.empty()) return;
    ensureRawU8();
    if (!has_raw_u8_ || !graph_) return;
    const size_t N = graph_->size();
    if (raw_u8_dpad_ < prop_.dimension || raw_u8_nsq_.size() < N ||
        raw_s8_.size() < N * static_cast<size_t>(raw_u8_dpad_))
        return;
    std::vector<uint16_t, AlignedAlloc<uint16_t, 64>>().swap(raw_flat_);
}

void ArcFlareIndex::ensureRawFp16() const {
    if (!raw_flat_.empty()) return;
    if (disk_raw_store_ && graph_) {
        const size_t N = disk_raw_store_->size();
        const int D = prop_.dimension;
        raw_flat_.resize(N * static_cast<size_t>(D));
        for (size_t i = 0; i < N; ++i) {
            const uint16_t* row = disk_raw_store_->rowPtr(static_cast<uint32_t>(i));
            if (row)
                std::memcpy(raw_flat_.data() + i * static_cast<size_t>(D), row,
                            static_cast<size_t>(D) * sizeof(uint16_t));
        }
        return;
    }
    if (!has_raw_u8_ || !graph_) return;
    const int D = prop_.dimension;
    const size_t N = rawNodeCount();
    if (D <= 0 || N == 0) return;
    raw_flat_.resize(N * static_cast<size_t>(D));
    const bool has_perm = (raw_u8_perm_.size() == static_cast<size_t>(D));
    const size_t dpad = static_cast<size_t>(raw_u8_dpad_);
    for (size_t i = 0; i < N; ++i) {
        const int8_t* src = raw_s8_.data() + i * dpad;
        uint16_t* dst = raw_flat_.data() + i * static_cast<size_t>(D);
        if (has_perm) {
            for (int j = 0; j < D; ++j) {
                dst[raw_u8_perm_[static_cast<size_t>(j)]] =
                    float_to_fp16(static_cast<float>(static_cast<int>(src[j]) + 128));
            }
        } else {
            for (int j = 0; j < D; ++j) {
                dst[j] = float_to_fp16(static_cast<float>(static_cast<int>(src[j]) + 128));
            }
        }
    }
}

__attribute__((noinline, cold)) void ArcFlareIndex::setRawFlat(const float* data, int n, int d) {
    if (d <= 0 || d != prop_.dimension) throw std::runtime_error("setRawFlat: dimension mismatch");
    if (n < 0 || (n > 0 && !data)) throw std::runtime_error("setRawFlat: invalid count or null data");
    if (static_cast<size_t>(n) > raw_flat_.max_size() / static_cast<size_t>(d))
        throw std::runtime_error("setRawFlat: size overflow");
    std::unique_lock<std::shared_mutex> lock;
    if (graph_) lock = std::unique_lock<std::shared_mutex>(graph_->mutex());
    ++struct_epoch_;
    if (graph_ && graph_->size() > 0 && static_cast<size_t>(n) != graph_->size())
        throw std::runtime_error("setRawFlat: vector count does not match graph size");
    const bool norm_unit = isAngularMetric(prop_.metric);
    raw_flat_.resize(static_cast<size_t>(n) * d);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 4096)
#endif
    for (int i = 0; i < n; ++i) {
        encode_fp16_row(data + static_cast<size_t>(i) * d, d, norm_unit, raw_flat_.data() + static_cast<size_t>(i) * d);
    }
    resetRawU8();
}

void ArcFlareIndex::setRawU8(const uint8_t* data, size_t n, int d, int n_threads) {
    if (is_angular_ || is_inner_product_) throw std::invalid_argument("setRawU8: only L2 metric is supported");
    if (d <= 0 || d != prop_.dimension || d > 4096)
        throw std::invalid_argument("setRawU8: invalid dimension (must match prop and be <= 4096)");
    if (n > 0 && !data) throw std::invalid_argument("setRawU8: data is null");
    const int d_pad = (d + 63) & ~63;
    if (n > 0 && n > raw_s8_.max_size() / static_cast<size_t>(d_pad))
        throw std::length_error("setRawU8: size overflow");

    std::unique_lock<std::shared_mutex> lock;
    if (graph_) lock = std::unique_lock<std::shared_mutex>(graph_->mutex());
    ++struct_epoch_;

    if (graph_) {
        if (graph_->size() == 0 && n > 0) {
            if (graph_->words() > 0)
                throw std::logic_error("setRawU8: call releaseSignMag() before populating empty graph");
            for (size_t i = 0; i < n; ++i) graph_->addNode(nullptr);
            graph_->finalizeCSR();
        } else if (graph_->size() != n) {
            throw std::runtime_error("setRawU8: vector count does not match graph size");
        }
    }

    freeVecMem(raw_flat_);
    raw_u8_once_ = std::make_unique<std::once_flag>();
    freeVecMem(raw_u8_perm_);
    raw_u8_dpad_ = d_pad;
    raw_s8_.assign(n * static_cast<size_t>(d_pad), int8_t{0});
    raw_u8_nsq_.assign(n, 0);
#ifdef _OPENMP
    const int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nt) if (n >= 4096)
#else
    (void)n_threads;
#endif
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* src = data + i * static_cast<size_t>(d);
        int8_t* dst = raw_s8_.data() + i * static_cast<size_t>(d_pad);
        int32_t nsq = 0;
        for (int j = 0; j < d; ++j) {
            const int v = static_cast<int>(src[j]);
            dst[j] = static_cast<int8_t>(v - 128);
            nsq += v * v;
        }
        raw_u8_nsq_[i] = nsq;
    }
    has_raw_u8_ = true;
    resetSq4uProjI8();
    resetRawPerDimU8();
    if (graph_ && n > 0) {
        entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);
        extendExternalIdentity(id_to_external_, graph_->size(), next_external_id_);
    }
}

void ArcFlareIndex::appendRawBuildChunk(const float* data, size_t n, int src_dim, bool normalize_unit, int n_threads) {
    if (n == 0) return;
    if (!data) throw std::invalid_argument("appendRawBuildChunk: data is null");
    const int D = prop_.dimension;
    if (src_dim <= 0 || src_dim > D) throw std::invalid_argument("appendRawBuildChunk: invalid src_dim");
    std::unique_lock<std::shared_mutex> lock;
    if (graph_) lock = std::unique_lock<std::shared_mutex>(graph_->mutex());
    if (graph_ && graph_->words() > 0)
        throw std::logic_error("appendRawBuildChunk: call releaseSignMag() before streaming ingest");
    const size_t base_n = raw_flat_.size() / static_cast<size_t>(D);
    if (n > raw_flat_.max_size() / static_cast<size_t>(D) - base_n)
        throw std::length_error("appendRawBuildChunk: size overflow");
    const size_t new_elems = (base_n + n) * static_cast<size_t>(D);
    if (raw_flat_.capacity() < new_elems) {
        raw_flat_.reserve(std::max(new_elems, raw_flat_.capacity() + raw_flat_.capacity() / 2));
    }
    raw_flat_.resize(new_elems);
    if (graph_) {
        for (size_t i = 0; i < n; ++i) graph_->addNode(nullptr);
    }
    uint16_t* dst_base = raw_flat_.data() + base_n * static_cast<size_t>(D);
#ifdef _OPENMP
    const int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nt) if (n >= 4096)
#else
    (void)n_threads;
#endif
    for (size_t i = 0; i < n; ++i) {
        const float* src = data + i * static_cast<size_t>(src_dim);
        uint16_t* dst = dst_base + i * static_cast<size_t>(D);
        if (src_dim == D) {
            encode_fp16_row(src, D, normalize_unit, dst);
        } else {
            // Un-normalized staging for spherical IP transform: store raw dims and zero-pad tail.
            for (int d = 0; d < src_dim; ++d) dst[d] = float_to_fp16(src[d]);
            for (int d = src_dim; d < D; ++d) dst[d] = 0u;
        }
    }
    resetRawU8();
}

void ArcFlareIndex::finalizeRawSphericalIP(float max_norm, int n_threads) {
    const int D = prop_.dimension;
    if (D < 2) return;
    const int dim = D - 1;
    std::unique_lock<std::shared_mutex> lock;
    if (graph_) lock = std::unique_lock<std::shared_mutex>(graph_->mutex());
    ++struct_epoch_;
    const size_t N = raw_flat_.size() / static_cast<size_t>(D);
    if (N == 0) return;
    const float denom = (max_norm > 0.0f) ? max_norm : 1.0f;
    const float inv = 1.0f / denom;
#ifdef _OPENMP
    const int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nt) if (N >= 4096)
#else
    (void)n_threads;
#endif
    for (size_t i = 0; i < N; ++i) {
        uint16_t* row = raw_flat_.data() + i * static_cast<size_t>(D);
        float s2 = 0.0f;
        for (int d = 0; d < dim; ++d) {
            const float v = fp16_to_float(row[d]) * inv;
            row[d] = float_to_fp16(v);
            s2 += v * v;
        }
        const float rem = 1.0f - s2;
        row[dim] = float_to_fp16((rem > 0.0f) ? std::sqrt(rem) : 0.0f);
    }
    resetRawU8();
}

void ArcFlareIndex::finalizeRawBuild() {
    std::unique_lock<std::shared_mutex> lock;
    if (graph_) lock = std::unique_lock<std::shared_mutex>(graph_->mutex());
    ++struct_epoch_;
    if (graph_) {
        graph_->finalizeCSR();
        if (graph_->size() > 0) {
            entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);
            extendExternalIdentity(id_to_external_, graph_->size(), next_external_id_);
        }
    }
}

void ArcFlareIndex::saveCompatible(const std::string& path) {
    const int expected_words = (prop_.dimension + 63) / 64;
    if (!graph_ || graph_->words() == expected_words) {
        save(path);
        return;
    }
    // IndexIO::load() requires graph_->words() == (D + 63) / 64. Populate a temporary SoAGraph with
    // encoded sign words for serialization only, then restore the zero-word graph so RAM stays lean.
    std::unique_ptr<SoAGraph> tmp_graph;
    {
        std::unique_lock<std::shared_mutex> lock(graph_->mutex());
        graph_->consolidateOverflow();
        const size_t N = graph_->size();
        const int D = prop_.dimension;
        const bool u8_only = raw_flat_.empty() && has_raw_u8_ && raw_u8_dpad_ >= D;
        const bool u8_has_perm = u8_only && (raw_u8_perm_.size() == static_cast<size_t>(D));
        const size_t bq_stride = static_cast<size_t>(expected_words) * 2u;
        tmp_graph = std::make_unique<SoAGraph>(expected_words);
        std::vector<uint64_t> bq_buf(bq_stride, 0u);
        std::vector<float> row_f32(static_cast<size_t>(D), 0.0f);
        std::vector<std::vector<uint32_t>> adj(N);
        for (size_t i = 0; i < N; ++i) {
            const uint32_t id = static_cast<uint32_t>(i);
            bool have_vec = false;
            if (u8_only && i < rawNodeCount()) {
                const int8_t* s8 = raw_s8_.data() + i * static_cast<size_t>(raw_u8_dpad_);
                if (u8_has_perm) {
                    for (int j = 0; j < D; ++j)
                        row_f32[raw_u8_perm_[static_cast<size_t>(j)]] =
                            static_cast<float>(static_cast<int>(s8[j]) + 128);
                } else {
                    for (int j = 0; j < D; ++j) row_f32[j] = static_cast<float>(static_cast<int>(s8[j]) + 128);
                }
                have_vec = true;
            } else if (raw_flat_.size() >= (i + 1) * static_cast<size_t>(D)) {
                decode_fp16_row(raw_flat_.data() + i * static_cast<size_t>(D), row_f32.data(), D);
                have_vec = true;
            }
            if (have_vec) {
                std::fill(bq_buf.begin(), bq_buf.end(), 0u);
                bq_.encode(row_f32.data(), bq_buf.data());
            } else {
                std::fill(bq_buf.begin(), bq_buf.end(), 0u);
            }
            tmp_graph->addNode(bq_buf.data());
            if (graph_->isTombstone(id)) tmp_graph->removeNode(id);
            const auto nb = graph_->getNeighbors(id);
            adj[i].assign(nb.begin(), nb.end());
        }
        tmp_graph->resetEdges(adj);
        tmp_graph->finalizeCSR();
        if (graph_->hasCids()) {
            tmp_graph->reserveCids(N, 0u);
            for (size_t i = 0; i < N; ++i)
                tmp_graph->setCentroidId(static_cast<uint32_t>(i), graph_->centroidId(static_cast<uint32_t>(i)));
        }
        if (has_routing_pq_ && !routing_pq_codes_.empty()) {
            tmp_graph->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(), routing_pq_norm_sq_.data());
        }
    }
    graph_.swap(tmp_graph);
    struct RestoreGuard {
        std::unique_ptr<SoAGraph>& dst;
        std::unique_ptr<SoAGraph>& orig;
        ~RestoreGuard() { dst.swap(orig); }
    } guard{graph_, tmp_graph};
    save(path);
}

// fixHoleTombstones
//
// Scans raw_flat_ for nodes whose stored fp16 row is exactly zero (all +-0).
// Zero rows are uninitialized slots or all-zero Angular inputs (build/insertBatch store zeros for them) that
// would otherwise produce NaN distances and flood the beam pool. Tiny non-zero rows are legitimate vectors
// and stay live. Each zero row is tombstoned via removeNode() and counted.
// ---------------------------------------------------------------------------
int ArcFlareIndex::fixHoleTombstones() {
    const int D = prop_.dimension; // raw_flat_ stride is always original dim
    const size_t N = graph_->size();
    if (N > 0 && raw_flat_.size() < N * static_cast<size_t>(D))
        throw std::runtime_error("fixHoleTombstones: raw_flat_ shorter than graph size * dim");
    int n_fixed = 0;
    std::vector<uint32_t> hole_ids;
#ifdef _OPENMP
#pragma omp parallel if (N >= 4096)
    {
        std::vector<uint32_t> local_holes;
#pragma omp for schedule(static, 4096) nowait
#endif
        for (int64_t ii = 0; ii < static_cast<int64_t>(N); ++ii) {
            const size_t i = static_cast<size_t>(ii);
            if (graph_->isTombstone(static_cast<uint32_t>(i))) continue;
            const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(D);
            if ((h[0] & 0x7fffu) != 0) continue;
            bool zero_row = true;
            int d = 1;
#if defined(__AVX512F__) && defined(__AVX512BW__)
            if (D >= 32) {
                const __m512i vmask512 = _mm512_set1_epi16(static_cast<short>(0x7fff));
                __m512i acc = _mm512_setzero_si512();
                for (int dd = 0; dd + 32 <= D; dd += 32)
                    acc = _mm512_or_si512(acc, _mm512_loadu_si512(reinterpret_cast<const void*>(h + dd)));
                if (_mm512_test_epi16_mask(acc, vmask512) != 0) zero_row = false;
                d = (D & ~31);
            }
#elif defined(__AVX2__)
        if (D >= 16) {
            const __m256i vmask256 = _mm256_set1_epi16(static_cast<short>(0x7fff));
            __m256i acc = _mm256_setzero_si256();
            for (int dd = 0; dd + 16 <= D; dd += 16)
                acc = _mm256_or_si256(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h + dd)));
            if (!_mm256_testz_si256(acc, vmask256)) zero_row = false;
            d = (D & ~15);
        }
#endif
            for (; d < D && zero_row; ++d) zero_row = (h[d] & 0x7fffu) == 0;
            if (zero_row) {
#ifdef _OPENMP
                local_holes.push_back(static_cast<uint32_t>(i));
#else
            hole_ids.push_back(static_cast<uint32_t>(i));
#endif
            }
        }
#ifdef _OPENMP
        if (!local_holes.empty()) {
#pragma omp critical
            hole_ids.insert(hole_ids.end(), local_holes.begin(), local_holes.end());
        }
    }
#endif
    for (uint32_t id : hole_ids) {
        graph_->removeNode(id);
        ++n_fixed;
    }
    fprintf(stderr, "[fixHoleTombstones] tombstoned %d zero-norm (hole) nodes\n", n_fixed);
    return n_fixed;
}

void ArcFlareIndex::injectOodEdges(const int32_t* learn_nbrs, size_t n_learn, int k_nbrs, int k_use, int max_extra_deg,
                                   int max_total_deg) {
    if (!graph_ || !learn_nbrs || n_learn == 0 || k_nbrs <= 1 || k_use <= 1 || max_extra_deg <= 0) return;
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    ++struct_epoch_;
    const size_t N = graph_->size();
    if (N == 0) return;

    const int eff_k = std::min(k_nbrs, k_use);
    auto valid_id = [&](int32_t id) -> bool {
        return id >= 0 && static_cast<size_t>(id) < N && !graph_->isTombstone(static_cast<uint32_t>(id));
    };

    int n_threads = 1;
#ifdef _OPENMP
    if (N >= 4096 && n_learn >= 1024) {
        n_threads = std::min(omp_get_max_threads(), 64);
    }
#endif
    const size_t B = (n_threads > 1) ? std::min<size_t>(N, 64) : 1;
    const size_t bucket_sz = (N + B - 1) / B;
    auto bucket_of = [bucket_sz, B](uint32_t u) -> size_t {
        const size_t b = static_cast<size_t>(u) / bucket_sz;
        return (b < B) ? b : (B - 1);
    };

    using EdgePair = std::pair<uint32_t, uint32_t>;
    std::vector<std::vector<std::vector<EdgePair>>> t_buckets(static_cast<size_t>(n_threads),
                                                              std::vector<std::vector<EdgePair>>(B));
#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads) if (n_threads > 1)
#endif
    {
#ifdef _OPENMP
        const int tid = (n_threads > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        auto& local = t_buckets[static_cast<size_t>(tid)];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (size_t j = 0; j < n_learn; ++j) {
            const int32_t* row = learn_nbrs + j * static_cast<size_t>(k_nbrs);
            const int32_t anchor = row[0];
            if (!valid_id(anchor)) continue;
            const uint32_t u0 = static_cast<uint32_t>(anchor);
            const size_t b0 = bucket_of(u0);
            for (int r = 1; r < eff_k; ++r) {
                const int32_t nb = row[r];
                if (!valid_id(nb)) continue;
                const uint32_t ur = static_cast<uint32_t>(nb);
                const size_t br = bucket_of(ur);
                if (ur != u0) {
                    local[b0].emplace_back(u0, ur);
                    local[br].emplace_back(ur, u0);
                }
                if (r <= 8 && valid_id(row[r - 1])) {
                    const uint32_t up = static_cast<uint32_t>(row[r - 1]);
                    if (up != ur) {
                        local[bucket_of(up)].emplace_back(up, ur);
                        local[br].emplace_back(ur, up);
                    }
                }
            }
            // RoarGraph multi-hub projection: link rank-1 and rank-2 GT hubs to their top co-occurring neighbors.
            if (eff_k > 2 && valid_id(row[1])) {
                const uint32_t u1 = static_cast<uint32_t>(row[1]);
                const size_t b1 = bucket_of(u1);
                const int k1 = std::min(eff_k, 16);
                for (int r = 2; r < k1; ++r) {
                    const int32_t nb = row[r];
                    if (!valid_id(nb)) continue;
                    const uint32_t ur = static_cast<uint32_t>(nb);
                    if (ur != u1) {
                        local[b1].emplace_back(u1, ur);
                        local[bucket_of(ur)].emplace_back(ur, u1);
                    }
                }
            }
            if (eff_k > 3 && valid_id(row[2])) {
                const uint32_t u2 = static_cast<uint32_t>(row[2]);
                const size_t b2 = bucket_of(u2);
                const int k2 = std::min(eff_k, 12);
                for (int r = 3; r < k2; ++r) {
                    const int32_t nb = row[r];
                    if (!valid_id(nb)) continue;
                    const uint32_t ur = static_cast<uint32_t>(nb);
                    if (ur != u2) {
                        local[b2].emplace_back(u2, ur);
                        local[bucket_of(ur)].emplace_back(ur, u2);
                    }
                }
            }
        }
    }

    std::vector<std::vector<uint32_t>> adj(N);
    const bool has_raw = (raw_flat_.size() >= N * static_cast<size_t>(prop_.dimension));
    const float alpha_ood = (prop_.alpha > 1.0f) ? prop_.alpha : 1.2f;
    const float alpha_ood_sq = alpha_ood * alpha_ood;
    const int D_ood = prop_.dimension;
    const bool prioritize_ood = (n_learn >= N / 4);
    size_t max_deg = 0;

#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1) reduction(max : max_deg) if (n_threads > 1)
#endif
    for (size_t b = 0; b < B; ++b) {
        size_t total_pairs = 0;
        for (int t = 0; t < n_threads; ++t) total_pairs += t_buckets[static_cast<size_t>(t)][b].size();
        std::vector<EdgePair> pairs;
        pairs.reserve(total_pairs);
        for (int t = 0; t < n_threads; ++t) {
            auto& src = t_buckets[static_cast<size_t>(t)][b];
            pairs.insert(pairs.end(), src.begin(), src.end());
            std::vector<EdgePair>().swap(src);
        }
        std::sort(pairs.begin(), pairs.end());

        const size_t u_lo = b * bucket_sz;
        const size_t u_hi = std::min(N, (b + 1 == B) ? N : (b + 1) * bucket_sz);
        std::vector<std::pair<uint32_t, uint32_t>> ranked;
        std::vector<std::pair<uint32_t, float>> unique_cands;
        std::vector<std::pair<uint32_t, float>> added_ood;
        std::vector<float> added_vecs;
        std::vector<uint32_t> occluded_keep;

        size_t p_idx = 0;
        for (size_t u = u_lo; u < u_hi; ++u) {
            auto cur = graph_->getNeighbors(static_cast<uint32_t>(u));
            adj[u].assign(cur.begin(), cur.end());
            while (p_idx < pairs.size() && pairs[p_idx].first < static_cast<uint32_t>(u)) ++p_idx;
            const size_t p_start = p_idx;
            while (p_idx < pairs.size() && pairs[p_idx].first == static_cast<uint32_t>(u)) ++p_idx;

            const int room = max_total_deg - static_cast<int>(adj[u].size());
            const int budget = std::min(max_extra_deg, room);
            if (p_start < p_idx && budget > 0) {
                std::vector<uint32_t> ood_first;
                ranked.clear();
                for (size_t i = p_start; i < p_idx;) {
                    const uint32_t cand = pairs[i].second;
                    size_t j = i + 1;
                    while (j < p_idx && pairs[j].second == cand) ++j;
                    ranked.emplace_back(static_cast<uint32_t>(j - i), cand);
                    i = j;
                }
                std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
                    return a.first > b.first || (a.first == b.first && a.second < b.second);
                });

                if (has_raw && ranked.size() > static_cast<size_t>(budget)) {
                    // RoarGraph-style diversity pruning over top frequent OOD candidates, with keep-pruned backfill.
                    const size_t cand_lim = std::min<size_t>(ranked.size(), static_cast<size_t>(budget) * 3);
                    unique_cands.clear();
                    for (size_t ri = 0; ri < ranked.size() && unique_cands.size() < cand_lim; ++ri) {
                        const uint32_t cand = ranked[ri].second;
                        bool dup = false;
                        if (!prioritize_ood) {
                            for (uint32_t x : adj[u]) {
                                if (x == cand) {
                                    dup = true;
                                    break;
                                }
                            }
                        }
                        if (!dup) {
                            unique_cands.emplace_back(cand, rawDistNodes(static_cast<uint32_t>(u), cand));
                        }
                    }
                    added_ood.clear();
                    added_vecs.clear();
                    occluded_keep.clear();
                    added_vecs.reserve(static_cast<size_t>(budget) * static_cast<size_t>(D_ood));
                    for (const auto& [cand, d_uc] : unique_cands) {
                        if (static_cast<int>(added_ood.size()) >= budget) break;
                        const uint16_t* cand_row =
                            raw_flat_.data() + static_cast<size_t>(cand) * static_cast<size_t>(D_ood);
                        bool occluded = false;
                        for (size_t pi = 0; pi < added_ood.size(); ++pi) {
                            const float d_pc = eval_fp16_metric(added_vecs.data() + pi * static_cast<size_t>(D_ood),
                                                                cand_row, D_ood, is_angular_, is_inner_product_);
                            if (((d_uc > 0.0f) ? (alpha_ood_sq * d_pc) : d_pc) < d_uc) {
                                occluded = true;
                                break;
                            }
                        }
                        if (!occluded) {
                            added_ood.emplace_back(cand, d_uc);
                            const size_t off = added_vecs.size();
                            added_vecs.resize(off + static_cast<size_t>(D_ood));
                            decode_fp16_row(cand_row, added_vecs.data() + off, D_ood);
                        } else {
                            occluded_keep.push_back(cand);
                        }
                    }
                    for (const auto& [cand, d_uc] : added_ood) {
                        (void)d_uc;
                        if (prioritize_ood)
                            ood_first.push_back(cand);
                        else
                            adj[u].push_back(cand);
                    }
                    for (size_t ki = 0; ki < occluded_keep.size() && static_cast<int>(added_ood.size()) < budget;
                         ++ki) {
                        if (prioritize_ood)
                            ood_first.push_back(occluded_keep[ki]);
                        else
                            adj[u].push_back(occluded_keep[ki]);
                        added_ood.emplace_back(occluded_keep[ki], 0.0f);
                    }
                } else {
                    int added = 0;
                    for (const auto& [cnt, cand] : ranked) {
                        (void)cnt;
                        if (added >= budget) break;
                        bool dup = false;
                        if (!prioritize_ood) {
                            for (uint32_t x : adj[u]) {
                                if (x == cand) {
                                    dup = true;
                                    break;
                                }
                            }
                        }
                        if (!dup) {
                            if (prioritize_ood)
                                ood_first.push_back(cand);
                            else
                                adj[u].push_back(cand);
                            ++added;
                        }
                    }
                }
                if (prioritize_ood && !ood_first.empty()) {
                    const size_t base_lim = static_cast<size_t>(max_total_deg);
                    for (uint32_t x : adj[u]) {
                        if (ood_first.size() >= base_lim) break;
                        bool dup = false;
                        for (uint32_t ox : ood_first) {
                            if (ox == x) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) ood_first.push_back(x);
                    }
                    adj[u].swap(ood_first);
                }
            }
            if (adj[u].size() > max_deg) max_deg = adj[u].size();
        }
    }

    if (static_cast<int>(max_deg) > prop_.max_edges) {
        prop_.max_edges = static_cast<int>(max_deg);
    }
    graph_->resetEdges(adj);
    graph_->finalizeCSR();
    if (has_routing_pq_ && !routing_pq_codes_.empty()) {
        graph_->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(), routing_pq_norm_sq_.data());
    }
    invalidateClusterTables();
    invalidateUpperCaches();
}

void ArcFlareIndex::injectOodBridgeEdges(const float* learn_data, const int32_t* learn_nbrs, size_t n_learn, int k_nbrs,
                                         int ef_bridge, int max_extra_deg, int max_total_deg) {
    if (!graph_ || !learn_data || !learn_nbrs || n_learn == 0 || k_nbrs <= 0) return;
    const size_t N = graph_->size();
    const int D = prop_.dimension;
    if (N == 0 || D <= 0 || raw_flat_.size() < N * static_cast<size_t>(D)) return;

    const int per_node = (max_extra_deg > 0) ? max_extra_deg : std::max(1, prop_.max_edges / 4);
    const int total_cap = (max_total_deg > 0) ? max_total_deg : std::max(64, prop_.max_edges * 2);
    const int k_check = std::min(k_nbrs, 32);
    const size_t max_samples = std::min<size_t>(n_learn, 50000);

    auto valid_id = [&](int32_t id) -> bool {
        return id >= 0 && static_cast<size_t>(id) < N && !graph_->isTombstone(static_cast<uint32_t>(id));
    };

    int n_threads = 1;
#ifdef _OPENMP
    if (N >= 512 && max_samples >= 64) {
        n_threads = std::min(omp_get_max_threads(), 64);
    }
#endif
    const size_t B = (n_threads > 1) ? std::min<size_t>(N, 64) : 1;
    const size_t bucket_sz = (N + B - 1) / B;
    auto bucket_of = [bucket_sz, B](uint32_t u) -> size_t {
        const size_t b = static_cast<size_t>(u) / bucket_sz;
        return (b < B) ? b : (B - 1);
    };

    using EdgePair = std::pair<uint32_t, uint32_t>;
    std::vector<std::vector<std::vector<EdgePair>>> t_buckets(static_cast<size_t>(n_threads),
                                                              std::vector<std::vector<EdgePair>>(B));

    SearchParameters sp;
    sp.k = k_check;
    sp.ef = std::max(ef_bridge, k_check);
    sp.beam_mode = BeamMode::FP16;
    sp.rerank_n = 0;

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads) if (n_threads > 1)
#endif
    {
#ifdef _OPENMP
        const int tid = (n_threads > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        auto& local = t_buckets[static_cast<size_t>(tid)];
        SearchContext ctx;
        std::vector<float> q_buf(static_cast<size_t>(D));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
        for (size_t s_idx = 0; s_idx < max_samples; ++s_idx) {
            const size_t j = (max_samples == n_learn) ? s_idx : (s_idx * n_learn) / max_samples;
            const float* q_src = learn_data + j * static_cast<size_t>(D);
            std::memcpy(q_buf.data(), q_src, static_cast<size_t>(D) * sizeof(float));
            auto met = search(q_buf, sp, ctx);
            if (met.empty()) continue;

            const int32_t* row = learn_nbrs + j * static_cast<size_t>(k_nbrs);
            for (int r = 0; r < k_check; ++r) {
                const int32_t gt = row[r];
                if (!valid_id(gt)) continue;
                const uint32_t a = static_cast<uint32_t>(gt);
                bool found = false;
                for (const auto& m : met) {
                    if (m.id == a) {
                        found = true;
                        break;
                    }
                }
                if (found) continue;

                uint32_t best_u = met[0].id;
                float best_d = std::numeric_limits<float>::infinity();
                for (const auto& m : met) {
                    if (m.id >= N || m.id == a) continue;
                    const float d = rawDistNodes(m.id, a);
                    if (d < best_d) {
                        best_d = d;
                        best_u = m.id;
                    }
                }
                if (best_u != a && best_u < N) {
                    local[bucket_of(best_u)].emplace_back(best_u, a);
                }
            }
        }
    }

    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    ++struct_epoch_;
    std::vector<std::vector<uint32_t>> adj(N);
    const bool has_raw = (raw_flat_.size() >= N * static_cast<size_t>(prop_.dimension));
    const float alpha_ood = (prop_.alpha > 1.0f) ? prop_.alpha : 1.2f;
    const float alpha_ood_sq = alpha_ood * alpha_ood;
    const int D_ood = prop_.dimension;
    size_t max_deg = 0;

#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1) reduction(max : max_deg) if (n_threads > 1)
#endif
    for (size_t b = 0; b < B; ++b) {
        size_t total_pairs = 0;
        for (int t = 0; t < n_threads; ++t) total_pairs += t_buckets[static_cast<size_t>(t)][b].size();
        std::vector<EdgePair> pairs;
        pairs.reserve(total_pairs);
        for (int t = 0; t < n_threads; ++t) {
            auto& src = t_buckets[static_cast<size_t>(t)][b];
            pairs.insert(pairs.end(), src.begin(), src.end());
            std::vector<EdgePair>().swap(src);
        }
        std::sort(pairs.begin(), pairs.end());

        const size_t u_lo = b * bucket_sz;
        const size_t u_hi = std::min(N, (b + 1 == B) ? N : (b + 1) * bucket_sz);
        struct CandScore {
            uint32_t freq;
            float dist;
            uint32_t id;
        };
        std::vector<CandScore> ranked;
        std::vector<std::pair<uint32_t, float>> added_bridge;
        std::vector<float> added_vecs;
        std::vector<uint32_t> occluded_keep;

        size_t p_idx = 0;
        for (size_t u = u_lo; u < u_hi; ++u) {
            auto cur = graph_->getNeighbors(static_cast<uint32_t>(u));
            adj[u].assign(cur.begin(), cur.end());
            while (p_idx < pairs.size() && pairs[p_idx].first < static_cast<uint32_t>(u)) ++p_idx;
            const size_t p_start = p_idx;
            while (p_idx < pairs.size() && pairs[p_idx].first == static_cast<uint32_t>(u)) ++p_idx;

            const int room = total_cap - static_cast<int>(adj[u].size());
            const int budget = std::min(per_node, room);
            if (p_start >= p_idx || budget <= 0) continue;

            ranked.clear();
            for (size_t i = p_start; i < p_idx;) {
                const uint32_t cand = pairs[i].second;
                size_t j = i + 1;
                while (j < p_idx && pairs[j].second == cand) ++j;
                bool dup = false;
                for (uint32_t x : adj[u]) {
                    if (x == cand) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    ranked.push_back(
                        CandScore{static_cast<uint32_t>(j - i), rawDistNodes(static_cast<uint32_t>(u), cand), cand});
                }
                i = j;
            }
            std::sort(ranked.begin(), ranked.end(), [](const CandScore& a, const CandScore& b) {
                if (a.freq != b.freq) return a.freq > b.freq;
                if (a.dist != b.dist) return a.dist < b.dist;
                return a.id < b.id;
            });
            if (has_raw && ranked.size() > static_cast<size_t>(budget)) {
                // Alpha-relaxed diversity pruning over bridge candidates (matching injectOodEdges),
                // with keep-pruned backfill so budget is still met when clusters are tight.
                const size_t cand_lim = std::min<size_t>(ranked.size(), static_cast<size_t>(budget) * 3);
                added_bridge.clear();
                added_vecs.clear();
                occluded_keep.clear();
                added_vecs.reserve(static_cast<size_t>(budget) * static_cast<size_t>(D_ood));
                for (size_t ci = 0; ci < cand_lim; ++ci) {
                    if (static_cast<int>(added_bridge.size()) >= budget) break;
                    const uint32_t cand = ranked[ci].id;
                    const float d_uc = ranked[ci].dist;
                    const uint16_t* cand_row =
                        raw_flat_.data() + static_cast<size_t>(cand) * static_cast<size_t>(D_ood);
                    bool occluded = false;
                    for (size_t pi = 0; pi < added_bridge.size(); ++pi) {
                        const float d_pc = eval_fp16_metric(added_vecs.data() + pi * static_cast<size_t>(D_ood),
                                                            cand_row, D_ood, is_angular_, is_inner_product_);
                        if (((d_uc > 0.0f) ? (alpha_ood_sq * d_pc) : d_pc) < d_uc) {
                            occluded = true;
                            break;
                        }
                    }
                    if (!occluded) {
                        added_bridge.emplace_back(cand, d_uc);
                        const size_t off = added_vecs.size();
                        added_vecs.resize(off + static_cast<size_t>(D_ood));
                        decode_fp16_row(cand_row, added_vecs.data() + off, D_ood);
                    } else {
                        occluded_keep.push_back(cand);
                    }
                }
                for (const auto& [cand, d_uc] : added_bridge) {
                    (void)d_uc;
                    adj[u].push_back(cand);
                }
                for (size_t ki = 0; ki < occluded_keep.size() && static_cast<int>(added_bridge.size()) < budget; ++ki) {
                    adj[u].push_back(occluded_keep[ki]);
                    added_bridge.emplace_back(occluded_keep[ki], 0.0f);
                }
            } else {
                const int add_n = std::min(budget, static_cast<int>(ranked.size()));
                for (int i = 0; i < add_n; ++i) adj[u].push_back(ranked[static_cast<size_t>(i)].id);
            }
            if (adj[u].size() > max_deg) max_deg = adj[u].size();
        }
    }

    if (static_cast<int>(max_deg) > prop_.max_edges) {
        prop_.max_edges = static_cast<int>(max_deg);
    }
    graph_->resetEdges(adj);
    graph_->finalizeCSR();
    if (has_routing_pq_ && !routing_pq_codes_.empty()) {
        graph_->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(), routing_pq_norm_sq_.data());
    }
    invalidateClusterTables();
    invalidateUpperCaches();
}

// ---------------------------------------------------------------------------
// replaceGraphEdges / rebuildGraphSelf
//
// replaceGraphEdges replaces the CSR edge lists cleanly and rebuilds downstream overlays.
// rebuildGraphSelf rebuilds the neighbour graph by re-searching each node against the
// current index and re-running α-RNG pruning (α-RNG pruning + cross-cluster edges).
// ---------------------------------------------------------------------------
void ArcFlareIndex::replaceGraphEdges(const std::vector<std::vector<uint32_t>>& adj) {
    if (!graph_) throw std::runtime_error("replaceGraphEdges: no graph loaded");
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    if (adj.size() != graph_->size()) throw std::runtime_error("replaceGraphEdges: adj.size() != graph size");
    hnsw_upper_.clear();

    if (prop_.max_edges <= 0) {
        size_t max_deg = 0;
        for (const auto& nbrs : adj) {
            if (nbrs.size() > max_deg) max_deg = nbrs.size();
        }
        prop_.max_edges = static_cast<int>(max_deg);
    }

    graph_->resetEdges(adj);
    graph_->finalizeCSR();

    if (has_routing_pq_ && !routing_pq_codes_.empty())
        graph_->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(), routing_pq_norm_sq_.data());

    invalidateClusterTables();
}

// ---------------------------------------------------------------------------
// rebuildGraphSelf
//
// Rebuilds the neighbour graph by re-searching each node against the current
// index and re-running α-RNG pruning.  Useful after bulk insertion (when the
// graph was built with degraded quality) or after parameter changes (new_alpha,
// new_max_edges).
//
// Flow per node:
//   1. Decode the fp16-stored vector back to float.
//   2. Call search() with k = k_search+1 (excludes self from results).
//   3. Split candidates into in-cluster and cross-cluster sets.
//   4. Re-score in-cluster candidates with signDist (cheaper than exact L2).
//   5. Run AlphaRNGPruner::prune() on in-cluster candidates.
//      α-RNG ensures the pruned set forms an α-ε-RNG: node u is pruned if
//      there exists an accepted v with d(v,u) < (1/α_eff)·(d(p,u)-(α_eff+1)·τ).
//   6. Append cross-cluster candidates up to max_edges without pruning
//      (cross-cluster edges preserve global graph connectivity).
//
// Parallelism: OMP parallel for with schedule(dynamic, 512) — node cost varies
// significantly based on cluster membership, so dynamic scheduling prevents
// thread stalls on imbalanced partitions.
// ---------------------------------------------------------------------------
void ArcFlareIndex::rebuildGraphSelf(int k_search, float gamma, int n_threads, float new_alpha, int new_max_edges) {
    (void)gamma;
#ifndef _OPENMP
    (void)n_threads;
#endif
    {
        std::unique_lock<std::shared_mutex> lock;
        if (graph_) lock = std::unique_lock<std::shared_mutex>(graph_->mutex());
        hnsw_upper_.clear();
        if (new_alpha > 0.0f) prop_.alpha = new_alpha;
        if (new_max_edges > 0) prop_.max_edges = new_max_edges;

        graph_->consolidateOverflow();
    }
    const size_t N = graph_->size();
    const int D = prop_.dimension;
    const int words = (D + 63) / 64;

    AlphaRNGPruner pruner(prop_.alpha, prop_.kappa);
    const float tau = bq_.tau();

    int rebuild_n_probe = 0;
    {
        const int K_clusters = static_cast<int>(kmeans_ ? kmeans_->num_clusters() : 0);
        if (K_clusters > 0) {
            rebuild_n_probe = K_clusters;
        }
    }

    SearchParameters rebuild_params;
    rebuild_params.k = k_search + 1;
    rebuild_params.rerank_factor = 0;
    rebuild_params.n_probe = rebuild_n_probe;
    rebuild_params.cap_cluster_members = (prop_.n_cluster_seeds > 0) ? prop_.n_cluster_seeds : 32;

    if (N == 0) return;
    if (raw_flat_.size() < N * static_cast<size_t>(D))
        throw std::runtime_error("rebuildGraphSelf: raw_flat_ smaller than N*D");
    if (!raw_flat_.empty()) {
        invalidateClusterTables();
        std::vector<float> dummy(D);
        const uint16_t* h = raw_flat_.data();
        for (int d = 0; d < D; ++d) dummy[d] = fp16_to_float(h[d]);
        SearchContext wctx;
        search(dummy, rebuild_params, wctx);
    }

    std::vector<std::vector<uint32_t>> adj(N);

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads)
#endif
    {
        SearchContext ctx;
        std::vector<float> q(D);
        std::vector<std::pair<uint32_t, float>> candidates;
        std::vector<std::pair<uint32_t, float>> in_cluster_cands;
        std::vector<uint32_t> cross_cluster_ids;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 512)
#endif
        for (size_t i = 0; i < N; ++i) {
            if (graph_->isTombstone(static_cast<uint32_t>(i))) continue;
            const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(D);
            decode_fp16_row(h, q.data(), D);
            auto results = search(q, rebuild_params, ctx);

            candidates.clear();
            candidates.reserve(results.size());
            for (auto& r : results) {
                if (r.id == static_cast<uint32_t>(i)) continue;
                candidates.push_back({r.id, r.distance});
            }

            std::sort(candidates.begin(), candidates.end(),
                      [](const auto& a, const auto& b) { return a.second < b.second; });
            if (static_cast<int>(candidates.size()) > prop_.max_edges)
                candidates.resize(static_cast<size_t>(prop_.max_edges));

            const uint32_t cid_i = graph_->hasCids() ? graph_->centroidId(static_cast<uint32_t>(i)) : 0u;

            in_cluster_cands.clear();
            cross_cluster_ids.clear();
            in_cluster_cands.reserve(candidates.size());
            for (auto& c : candidates) {
                const uint32_t cid_c = graph_->hasCids() ? graph_->centroidId(c.first) : 0u;
                const float bq_d =
                    signDist(graph_->getNodeSign(static_cast<uint32_t>(i)), graph_->getNodeSign(c.first), words, D);
                if (cid_c == cid_i) {
                    in_cluster_cands.push_back({c.first, bq_d});
                } else {
                    cross_cluster_ids.push_back(c.first);
                }
            }

            std::sort(in_cluster_cands.begin(), in_cluster_cands.end(),
                      [](const auto& a, const auto& b) { return a.second < b.second; });

            auto dist_fn = [&](uint32_t v, uint32_t u) -> float {
                return signDist(graph_->getNodeSign(v), graph_->getNodeSign(u), words, D);
            };

            adj[i] = pruner.prune(in_cluster_cands, tau, dist_fn);

            const int max_adj = prop_.max_edges;
            for (uint32_t ccid : cross_cluster_ids) {
                if (static_cast<int>(adj[i].size()) >= max_adj) break;
                adj[i].push_back(ccid);
            }
        }
    }

    {
        std::unique_lock<std::shared_mutex> lock;
        if (graph_) lock = std::unique_lock<std::shared_mutex>(graph_->mutex());
        graph_->resetEdges(adj);

        if (has_routing_pq_) graph_->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(), routing_pq_norm_sq_.data());
        syncRaBitQAfterReorder();

        int n_ep = std::min(prop_.n_entry_points, static_cast<int>(N));
        entry_points_ = selectEntryPoints(*graph_, n_ep);

        invalidateClusterTables();
    }
}

// ---------------------------------------------------------------------------
// rebuildGraphBruteForce
//
// Constructs a new adjacency list without relying on the existing graph's
// navigability. For each node, in-cluster neighbors are found via brute-force
// ADC distance to all members of the same cluster. Cross-cluster edges use
// the entry_points to add long-range connectivity.
//
// This breaks the "bad graph → bad search → bad rebuild" cycle that
// rebuildGraphSelf suffers from when the initial graph quality is poor.
// ---------------------------------------------------------------------------
void ArcFlareIndex::rebuildGraphBruteForce(int k_neighbors, int n_threads, float new_alpha, int new_max_edges,
                                           int k_cross, int n_check) {
#ifndef _OPENMP
    (void)n_threads;
#endif
    if (!has_multi_tier_) {
        throw std::runtime_error("rebuildGraphBruteForce requires has_multi_tier_ (call buildMultiTier first)");
    }
    std::unique_lock<std::shared_mutex> lock;
    if (graph_) lock = std::unique_lock<std::shared_mutex>(graph_->mutex());
    hnsw_upper_.clear(); // B1 hierarchy was built for the old graph
    if (new_alpha > 0.0f) prop_.alpha = new_alpha;
    if (new_max_edges > 0) prop_.max_edges = new_max_edges;

    graph_->consolidateOverflow(); // fold online backlinks into CSR before re-pruning
    const size_t N = graph_->size();
    const int D = prop_.dimension;
    const int words = (D + 63) / 64;
    const int max_adj = prop_.max_edges;
    AlphaRNGPruner pruner(prop_.alpha, prop_.kappa);
    const float tau = bq_.tau();

    // Build cluster membership: cluster_id → list of node IDs
    const int K = static_cast<int>(kmeans_ ? kmeans_->num_clusters() : 0);
    if (K <= 0) return;

    std::vector<std::vector<uint32_t>> members(K);
    for (uint32_t id = 0; id < static_cast<uint32_t>(N); ++id) {
        if (graph_->isTombstone(id)) continue;
        uint32_t cid = graph_->hasCids() ? graph_->centroidId(id) : 0u;
        if (static_cast<int>(cid) < K) members[cid].push_back(id);
    }

    // Pairwise raw_flat_ (fp16) brute-force neighbor search per cluster.

    std::vector<std::vector<uint32_t>> adj(N);

#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1)
#endif
    for (int c = 0; c < K; ++c) {
        const auto& mbrs = members[c];
        const size_t M = mbrs.size();
        if (M == 0) continue;

        // Cache fp32 vectors contiguously for this cluster (avoids repeated fp16->fp32 per pair).
        std::vector<float> vecs(M * static_cast<size_t>(D), 0.f);
        for (size_t ii = 0; ii < M; ++ii) {
            uint32_t qi = mbrs[ii];
            if (graph_->isTombstone(qi)) continue;
            const uint16_t* fp = raw_flat_.data() + static_cast<size_t>(qi) * D;
            float* dst = vecs.data() + ii * static_cast<size_t>(D);
            decode_fp16_row(fp, dst, D);
        }

        // Map node id -> local index in cluster for O(1) fp32 lookup inside pruner.
        std::vector<std::pair<uint32_t, uint32_t>> id_to_local(M);
        for (size_t ii = 0; ii < M; ++ii) id_to_local[ii] = {mbrs[ii], static_cast<uint32_t>(ii)};
        std::sort(id_to_local.begin(), id_to_local.end());
        auto find_local = [&](uint32_t id) -> const float* {
            auto it = std::lower_bound(id_to_local.begin(), id_to_local.end(), id,
                                       [](const auto& p, uint32_t v) { return p.first < v; });
            return vecs.data() + static_cast<size_t>(it->second) * D;
        };

        // Precompute symmetric pairwise L2 distances (upper triangle only -> 2x fewer l2_sq calls).
        std::vector<float> dist_mat(M * M, 0.f);
        for (size_t ii = 0; ii < M; ++ii) {
            if (graph_->isTombstone(mbrs[ii])) continue;
            const float* vii = vecs.data() + ii * static_cast<size_t>(D);
            for (size_t jj = ii + 1; jj < M; ++jj) {
                if (graph_->isTombstone(mbrs[jj])) continue;
                const float d = l2_sq(vii, vecs.data() + jj * static_cast<size_t>(D), D);
                dist_mat[ii * M + jj] = d;
                dist_mat[jj * M + ii] = d;
            }
        }

        // For each node, select topk cluster members using precomputed symmetric distances.
        std::vector<std::pair<float, uint32_t>> scores;
        std::vector<std::pair<uint32_t, float>> cands;
        for (size_t ii = 0; ii < M; ++ii) {
            uint32_t qi = mbrs[ii];
            if (graph_->isTombstone(qi)) continue;

            const int topk = std::min(static_cast<int>(M) - 1, k_neighbors);
            scores.clear();
            scores.reserve(M - 1);
            const float* drow = dist_mat.data() + ii * M;
            for (size_t jj = 0; jj < M; ++jj) {
                if (jj == ii) continue;
                uint32_t qj = mbrs[jj];
                if (graph_->isTombstone(qj)) continue;
                scores.push_back({drow[jj], qj});
            }
            if (scores.empty()) continue;

            const int take = std::min(topk, static_cast<int>(scores.size()));
            if (take < static_cast<int>(scores.size())) {
                std::nth_element(scores.begin(), scores.begin() + take, scores.end());
                scores.resize(static_cast<size_t>(take));
            }
            std::sort(scores.begin(), scores.end());

            cands.clear();
            cands.reserve(scores.size());
            for (auto& [d, id] : scores) cands.push_back({id, d});

            auto dist_fn = [&](uint32_t v, uint32_t u) -> float { return l2_sq(find_local(v), find_local(u), D); };
            adj[qi] = pruner.prune(cands, tau, dist_fn, static_cast<size_t>(max_adj));
        }
    }

    // Add reverse edges in-place on adj to avoid a full N-vector copy (saves ~1GB
    // committed virtual memory in overcommit_memory=2 environments). For each
    // forward edge u→v, we add v→u if not already present and adj[v] has room.
    // Sequential (not parallel) to avoid race conditions on adj[v].
    for (uint32_t u = 0; u < static_cast<uint32_t>(N); ++u) {
        if (graph_->isTombstone(u)) continue;
        for (uint32_t v : adj[u]) {
            if (graph_->isTombstone(v)) continue;
            bool have = false;
            for (uint32_t x : adj[v])
                if (x == u) {
                    have = true;
                    break;
                }
            if (!have && static_cast<int>(adj[v].size()) < max_adj * 2) adj[v].push_back(u);
        }
    }

    // Prune in-cluster + reverse edges to max_adj using sign distance (in-place on adj).
    // Sign-based sort preserves geometrically diverse edges across sign-subspaces
    // better than L2-only sort or alpha-RNG re-prune (experiments confirmed L2-RNG
    // causes 15x more zero-in-degree nodes and -0.002 ceiling regression).
#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) schedule(static, 512)
#endif
    for (size_t u = 0; u < N; ++u) {
        if (graph_->isTombstone(static_cast<uint32_t>(u))) continue;
        auto& nbrs = adj[u];
        if (static_cast<int>(nbrs.size()) > max_adj) {
            const uint64_t* u_sign = graph_->getNodeSign(static_cast<uint32_t>(u));
            std::sort(nbrs.begin(), nbrs.end(), [&](uint32_t a, uint32_t b) {
                return signDist(u_sign, graph_->getNodeSign(a), words, D) <
                       signDist(u_sign, graph_->getNodeSign(b), words, D);
            });
            nbrs.resize(static_cast<size_t>(max_adj));
        }
    }

    // Fix zero-in-degree nodes after sign-based pruning.
    // Asymmetric pruning can eliminate all incoming edges to node X while
    // retaining its outgoing edges, making X unreachable by greedy beam search.
    // For each such X, inject it into its nearest same-cluster neighbor's adj
    // so beam search can reach X via at least one path.
    // Runs before cross-cluster edges so the injected edge survives into the final graph.
    {
        std::vector<int> in_deg(N, 0);
        for (size_t u = 0; u < N; ++u) {
            if (graph_->isTombstone(static_cast<uint32_t>(u))) continue;
            for (uint32_t v : adj[u]) in_deg[v]++;
        }
        int n_fixed = 0;
        // K_back: number of nearest same-cluster neighbors to inject as backlinks.
        // A single backlink (K_back=1) often fails because the sole neighbor Y may not
        // appear among the seeding top-ncs candidates (RoutingPQ score miss).
        // With K_back=32 at least one of the 32 nearest neighbors is almost certain
        // (~96%) to rank in the per-cluster seeding window, giving beam search a path
        // to X without degrading graph quality elsewhere.
        const int K_back = 32;
        for (uint32_t X = 0; X < static_cast<uint32_t>(N); ++X) {
            if (graph_->isTombstone(X) || in_deg[X] > 0) continue;
            uint32_t own_cid = graph_->hasCids() ? graph_->centroidId(X) : 0u;
            if (static_cast<int>(own_cid) >= K) continue;
            const auto& mbrs = members[own_cid];
            const uint16_t* xf = raw_flat_.data() + static_cast<size_t>(X) * D;
            std::vector<float> x_dec(static_cast<size_t>(D));
            decode_fp16_row(xf, x_dec.data(), D);
            // Collect distances to all same-cluster members.
            std::vector<std::pair<float, uint32_t>> nbr_dists;
            nbr_dists.reserve(mbrs.size());
            for (uint32_t Y : mbrs) {
                if (Y == X || graph_->isTombstone(Y)) continue;
                const uint16_t* yf = raw_flat_.data() + static_cast<size_t>(Y) * D;
                nbr_dists.emplace_back(l2_sq_f32_fp16(x_dec.data(), yf, D), Y);
            }
            if (nbr_dists.empty()) continue;
            const int n_back = std::min(K_back, static_cast<int>(nbr_dists.size()));
            std::partial_sort(nbr_dists.begin(), nbr_dists.begin() + n_back, nbr_dists.end());
            for (int k = 0; k < n_back; ++k) {
                uint32_t Y = nbr_dists[k].second;
                bool have = false;
                for (uint32_t x : adj[Y])
                    if (x == X) {
                        have = true;
                        break;
                    }
                if (!have && static_cast<int>(adj[Y].size()) < max_adj * 2) adj[Y].push_back(X);
            }
            ++n_fixed;
        }
        if (n_fixed > 0)
            fprintf(stderr, "[rebuildGraphBruteForce] fixed %d zero-in-degree nodes (K_back=%d)\n", n_fixed, K_back);
    }

    // Add cross-cluster navigability edges + finalize graph.
    // Cross-cluster edges are added AFTER the proximity prune so they are not
    // discarded. Without them the graph consists of K disconnected islands and
    // beam search cannot cross cluster boundaries regardless of max_visits.
    {
        // adj2 is an alias view reusing adj data (no copy).
        // We refer to adj directly in the cross-cluster section below.
        auto& adj2 = adj; // In-place: no separate adj2 allocation

        // Add cross-cluster navigability edges AFTER proximity prune so they survive.
        // Without them the graph consists of K disconnected islands: beam search cannot
        // cross cluster boundaries and rebuildGraphSelf sees recall < 0.35 regardless
        // of n_probe. Strategy: sort each cluster's members by distance to centroid,
        // then for each node attach the centroid-nearest member of its K_cross nearest
        // clusters (by centroid-to-centroid L2). This gives each node high-quality
        // long-range edges that span cluster boundaries.
        {
            const int K_cross = (k_cross > 0) ? k_cross : std::max(4, max_adj / 4);

            // Sort each cluster's member list by centroid distance (nearest first)
            // so members[c][0..N_check-1] are the highest-quality representatives.
            for (int c = 0; c < K; ++c) {
                auto& mbrs = members[c];
                if (mbrs.size() <= 1) continue;
                const float* cc = kmeans_->centroid(c);
                std::vector<std::pair<float, uint32_t>> dv;
                dv.reserve(mbrs.size());
                for (uint32_t mid : mbrs) {
                    if (graph_->isTombstone(mid)) continue;
                    const uint16_t* h = raw_flat_.data() + static_cast<size_t>(mid) * D;
                    float dist = 0.f;
                    for (int d = 0; d < D; ++d) {
                        float v = fp16_to_float(h[d]) - cc[d];
                        dist += v * v;
                    }
                    dv.push_back({dist, mid});
                }
                std::sort(dv.begin(), dv.end());
                for (size_t j = 0; j < mbrs.size(); ++j) mbrs[j] = (j < dv.size()) ? dv[j].second : mbrs[j];
            }

            // Pre-compute K_cross nearest clusters for each cluster (centroid L2).
            // Use K_cross*4 candidates to increase the chance of finding high-quality
            // cross-cluster edges when the closest clusters by centroid don't have good
            // individual node matches.
            const int K_near = std::min(K - 1, K_cross * 4);
            std::vector<std::vector<uint32_t>> near_clusters(K);
            for (int c = 0; c < K; ++c) {
                const float* cc = kmeans_->centroid(c);
                std::vector<std::pair<float, uint32_t>> dists;
                dists.reserve(static_cast<size_t>(K - 1));
                for (int c2 = 0; c2 < K; ++c2) {
                    if (c2 == c) continue;
                    const float* cc2 = kmeans_->centroid(c2);
                    float d = 0.f;
                    for (int dd = 0; dd < D; ++dd) {
                        float v = cc[dd] - cc2[dd];
                        d += v * v;
                    }
                    dists.push_back({d, static_cast<uint32_t>(c2)});
                }
                const int take = std::min(static_cast<int>(dists.size()), K_near);
                std::nth_element(dists.begin(), dists.begin() + take, dists.end());
                dists.resize(static_cast<size_t>(take));
                std::sort(dists.begin(), dists.end());
                near_clusters[c].reserve(static_cast<size_t>(take));
                for (auto& [_, cid] : dists) near_clusters[c].push_back(cid);
            }

#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) schedule(dynamic, 512)
#endif
            for (uint32_t id = 0; id < static_cast<uint32_t>(N); ++id) {
                if (graph_->isTombstone(id)) continue;
                uint32_t own_cid = graph_->hasCids() ? graph_->centroidId(id) : 0u;
                if (static_cast<int>(own_cid) >= K) continue;

                const uint16_t* qi_h = raw_flat_.data() + static_cast<size_t>(id) * D;

                int added = 0;
                for (uint32_t nc : near_clusters[own_cid]) {
                    if (added >= K_cross) break;
                    const auto& nc_mbrs = members[nc];
                    if (nc_mbrs.empty()) continue;

                    // Check top N_check centroid-nearest members for best exact-L2 match.
                    const int N_check = (n_check > 0) ? n_check : 128;
                    float best_d = std::numeric_limits<float>::infinity();
                    uint32_t best_id = UINT32_MAX;
                    const int check_n = std::min(static_cast<int>(nc_mbrs.size()), N_check);
                    for (int mi = 0; mi < check_n; ++mi) {
                        uint32_t nid = nc_mbrs[mi];
                        if (nid == id || graph_->isTombstone(nid)) continue;
                        const uint16_t* nf = raw_flat_.data() + static_cast<size_t>(nid) * D;
                        float d = 0.f;
                        for (int dd = 0; dd < D; ++dd) {
                            float v = fp16_to_float(qi_h[dd]) - fp16_to_float(nf[dd]);
                            d += v * v;
                        }
                        if (d < best_d) {
                            best_d = d;
                            best_id = nid;
                        }
                    }
                    if (best_id == UINT32_MAX) continue;

                    bool dup = false;
                    for (uint32_t x : adj2[id])
                        if (x == best_id) {
                            dup = true;
                            break;
                        }
                    if (!dup) {
                        adj2[id].push_back(best_id);
                        ++added;
                    }
                }
            }

            // Cross-cluster backlinks disabled: experiments (kn=192/96, nc=128/512)
            // show they degrade recall (0.9729→0.9718/0.9723) by injecting non-optimal
            // edges into adj. The zero-in-degree fix above handles unreachable nodes.
        }

        graph_->resetEdges(adj2);
    }

    if (has_routing_pq_) graph_->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(), routing_pq_norm_sq_.data());
    syncRaBitQAfterReorder();

    int n_ep = std::min(prop_.n_entry_points, static_cast<int>(N));
    entry_points_ = selectEntryPoints(*graph_, n_ep);

    invalidateClusterTables();
}

// ---------------------------------------------------------------------------
// pca_subspace
//
// Compute the PCA rotation for N D-dim samples in `data` (row-major, N×D).
// Writes the D×D rotation matrix R^T into `rot_out` (row-major), where
// columns of R are the eigenvectors sorted by descending eigenvalue.
// Applying y = R^T × x projects x into the decorrelated eigenvector basis.
// Uses Jacobi iteration — converges fast for D ≤ 32.
static void pca_subspace(const float* data, int N, int D, float* rot_out) {
    if (N == 0) {
        // Degenerate: return identity rotation.
        for (int i = 0; i < D * D; ++i) rot_out[i] = 0.f;
        for (int i = 0; i < D; ++i) rot_out[i * D + i] = 1.f;
        return;
    }
    // Center: subtract per-dim mean
    std::vector<double> mean(D, 0.0);
    for (int i = 0; i < N; ++i)
        for (int d = 0; d < D; ++d) mean[d] += data[i * D + d];
    for (int d = 0; d < D; ++d) mean[d] /= N;

    // Covariance C (D×D symmetric, double precision for stability)
    std::vector<double> C(D * D, 0.0);
    for (int i = 0; i < N; ++i) {
        for (int a = 0; a < D; ++a) {
            double xa = data[i * D + a] - mean[a];
            for (int b = a; b < D; ++b) {
                C[a * D + b] += xa * (data[i * D + b] - mean[b]);
            }
        }
    }
    double inv_n = 1.0 / N;
    for (int a = 0; a < D; ++a)
        for (int b = a; b < D; ++b) {
            C[a * D + b] *= inv_n;
            C[b * D + a] = C[a * D + b];
        }

    // Jacobi eigendecomposition: R accumulates the rotation (eigenvectors in columns)
    std::vector<double> R(D * D, 0.0);
    for (int i = 0; i < D; ++i) R[i * D + i] = 1.0;

    for (int iter = 0; iter < 200 * D * D; ++iter) {
        // Find largest off-diagonal element
        double max_off = 0.0;
        int p = 0, q_idx = 1;
        for (int i = 0; i < D; ++i)
            for (int j = i + 1; j < D; ++j)
                if (std::abs(C[i * D + j]) > max_off) {
                    max_off = std::abs(C[i * D + j]);
                    p = i;
                    q_idx = j;
                }
        if (max_off < 1e-12) break;

        double theta = 0.5 * std::atan2(2.0 * C[p * D + q_idx], C[p * D + p] - C[q_idx * D + q_idx]);
        double cs = std::cos(theta), sn = std::sin(theta);

        // Update C: Givens rotation on rows/cols p and q_idx
        double Cpp = cs * cs * C[p * D + p] + 2 * cs * sn * C[p * D + q_idx] + sn * sn * C[q_idx * D + q_idx];
        double Cqq = sn * sn * C[p * D + p] - 2 * cs * sn * C[p * D + q_idx] + cs * cs * C[q_idx * D + q_idx];
        C[p * D + p] = Cpp;
        C[q_idx * D + q_idx] = Cqq;
        C[p * D + q_idx] = C[q_idx * D + p] = 0.0;
        for (int i = 0; i < D; ++i) {
            if (i == p || i == q_idx) continue;
            double aip = C[i * D + p], aiq = C[i * D + q_idx];
            C[i * D + p] = C[p * D + i] = cs * aip + sn * aiq;
            C[i * D + q_idx] = C[q_idx * D + i] = -sn * aip + cs * aiq;
        }
        // Accumulate rotation: R = R * G
        for (int i = 0; i < D; ++i) {
            double rip = R[i * D + p], riq = R[i * D + q_idx];
            R[i * D + p] = cs * rip + sn * riq;
            R[i * D + q_idx] = -sn * rip + cs * riq;
        }
    }

    // Sort columns of R by descending eigenvalue (diagonal of C)
    std::vector<int> idx(D);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return C[a * D + a] > C[b * D + b]; });

    // Write R^T into rot_out (row j = j-th eigenvector = column idx[j] of R)
    for (int j = 0; j < D; ++j)
        for (int i = 0; i < D; ++i) rot_out[j * D + i] = (float)R[i * D + idx[j]];
}

// ---------------------------------------------------------------------------
// buildMultiTier
//
// Offline construction of multi-tier structures from raw_flat_ vectors.
// Flow: SRHT rotation → KMeans coarse quantizer → RoutingPQ (K=16) training →
//       node centroid/code assignment → graph_->buildRoutingPQ() packed store
//       → optional HnswUpper / SQ4U sidecars.
//
// After this call, has_multi_tier_ == true and search() can use multi-tier routing.
// ---------------------------------------------------------------------------
__attribute__((noinline, cold)) std::vector<float, AlignedAlloc<float, 64>> ArcFlareIndex::rotateAllRowsSrht(
    size_t N, int D, int dE) const {
    std::vector<float, AlignedAlloc<float, 64>> all_rotated(N * static_cast<size_t>(dE), 0.f);
#ifdef _OPENMP
#pragma omp parallel if (N >= 2048)
    {
        std::vector<float> tmp(static_cast<size_t>(dE), 0.f);
#pragma omp for schedule(static)
        for (size_t i = 0; i < N; ++i) {
            if (graph_->isTombstone(static_cast<uint32_t>(i))) continue;
            const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(D);
            decode_fp16_row(h, tmp.data(), D);
            if (dE > D) std::fill(tmp.data() + D, tmp.data() + dE, 0.f);
            srht_->apply(tmp.data(), all_rotated.data() + i * static_cast<size_t>(dE));
        }
    }
#else
    std::vector<float> tmp(static_cast<size_t>(dE), 0.f);
    for (size_t i = 0; i < N; ++i) {
        if (graph_->isTombstone(static_cast<uint32_t>(i))) continue;
        const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(D);
        decode_fp16_row(h, tmp.data(), D);
        if (dE > D) std::fill(tmp.data() + D, tmp.data() + dE, 0.f);
        srht_->apply(tmp.data(), all_rotated.data() + i * static_cast<size_t>(dE));
    }
#endif
    return all_rotated;
}

static std::vector<int> computeBapqPerm(const float* all_rotated, size_t N, int d_eff,
                                        const std::vector<char>* alive = nullptr) {
    std::vector<double> mean(d_eff, 0.0), var(d_eff, 0.0);
    size_t nlive = 0;
    for (size_t i = 0; i < N; ++i) {
        if (alive && !(*alive)[i]) continue;
        const float* xr = all_rotated + i * static_cast<size_t>(d_eff);
        for (int d = 0; d < d_eff; ++d) mean[d] += xr[d];
        ++nlive;
    }
    if (nlive > 0) {
        const double inv = 1.0 / static_cast<double>(nlive);
        for (int d = 0; d < d_eff; ++d) mean[d] *= inv;
    }
    for (size_t i = 0; i < N; ++i) {
        if (alive && !(*alive)[i]) continue;
        const float* xr = all_rotated + i * static_cast<size_t>(d_eff);
        for (int d = 0; d < d_eff; ++d) {
            const double v = xr[d] - mean[d];
            var[d] += v * v;
        }
    }
    std::vector<int> perm(d_eff);
    std::iota(perm.begin(), perm.end(), 0);
    std::stable_sort(perm.begin(), perm.end(), [&](int a, int b) { return var[a] > var[b]; });
    return perm;
}

static void extractAndRotateSubspace(const float* all_rotated, size_t N, int d_eff, int s, int D_sub,
                                     const std::vector<int>& bapq_perm, const std::vector<char>* alive, float* sub_out,
                                     float* R_T_out, float* tmp) {
    for (size_t i = 0; i < N; ++i) {
        if (alive && !(*alive)[i]) continue;
        const float* xr = all_rotated + i * static_cast<size_t>(d_eff);
        float* dst = sub_out + i * static_cast<size_t>(D_sub);
        if (bapq_perm.empty()) {
            std::copy(xr + s * D_sub, xr + (s + 1) * D_sub, dst);
        } else {
            for (int k = 0; k < D_sub; ++k) dst[k] = xr[bapq_perm[s * D_sub + k]];
        }
    }
    pca_subspace(sub_out, static_cast<int>(N), D_sub, R_T_out);
    for (size_t i = 0; i < N; ++i) {
        if (alive && !(*alive)[i]) continue;
        float* v = sub_out + i * static_cast<size_t>(D_sub);
        for (int j = 0; j < D_sub; ++j) {
            float acc = 0.f;
            for (int k = 0; k < D_sub; ++k) acc += R_T_out[j * D_sub + k] * v[k];
            tmp[j] = acc;
        }
        std::copy(tmp, tmp + D_sub, v);
    }
}

void ArcFlareIndex::buildMultiTier() {
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    ++struct_epoch_;
    rpq_deferred_ = false;

    graph_->consolidateOverflow();
    const size_t N = graph_->size();
    const int D = prop_.dimension;
    if (N == 0) throw std::runtime_error("buildMultiTier: index is empty");
    if (raw_flat_.size() < N * static_cast<size_t>(D))
        throw std::runtime_error("buildMultiTier: raw_flat_ smaller than N*D");

    is_angular_ = (prop_.metric == MetricType::Angular || prop_.metric == MetricType::Cosine);
    is_inner_product_ = (prop_.metric == MetricType::InnerProduct);
    d_eff_ = SRHT::effectiveDim(D);
    if (routing_pq_m_ <= 0) {
        routing_pq_m_ = std::max(1, std::min(d_eff_ / 8, 64));
    }
    if (routing_pq_m_ > d_eff_) throw std::invalid_argument("buildMultiTier: routing_pq_m exceeds effective dimension");

    const int D_sub_rpq = d_eff_ / routing_pq_m_;
    rpq_raw_space_ = false;
    rpq_residual_ = false;
    rpq_raw_centroids_.clear();
    clearRpqRawCentroidCaches();
    routing_pq_d_sub_ = D_sub_rpq;

    fprintf(stderr, "[buildMultiTier] N=%zu D=%d d_eff=%d routing_pq_m=%d D_sub_rpq=%d\n", N, D, d_eff_, routing_pq_m_,
            D_sub_rpq);

    srht_ = std::make_unique<SRHT>(d_eff_, 42ULL);
    auto all_rotated = rotateAllRowsSrht(N, D, d_eff_);
    fprintf(stderr, "[buildMultiTier] SRHT rotation done\n");

    const int K_clusters = (prop_.k_clusters > 0) ? prop_.k_clusters : static_cast<int>(ArcFlare::select_k(N));
    fprintf(stderr, "[buildMultiTier] Training KMeans K=%d on %zu vectors...\n", K_clusters, N);
    kmeans_ = std::make_unique<KMeansCentering>(K_clusters, d_eff_, 0);
    kmeans_->train(all_rotated.data(), N, 262144, 25, /*spherical=*/is_angular_);
    kmeans_->buildCoarseQuantizer();
    fprintf(stderr, "[buildMultiTier] KMeans done\n");

    graph_->reserveCids(N, 0u);

    bapq_perm_ = computeBapqPerm(all_rotated.data(), N, d_eff_);

    fprintf(stderr, "[buildMultiTier] Training RoutingPQ (M=%d K=16 D_sub=%d)...\n", routing_pq_m_, D_sub_rpq);
    routing_pq_codebook_.resize((size_t)routing_pq_m_ * ROUTING_PQ_K * D_sub_rpq);
    saq_rots_.resize((size_t)routing_pq_m_ * D_sub_rpq * D_sub_rpq);
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<float> sub_s((size_t)N * D_sub_rpq);
        std::vector<float> tmp(D_sub_rpq);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int s = 0; s < routing_pq_m_; ++s) {
            float* R_T = saq_rots_.data() + (size_t)s * D_sub_rpq * D_sub_rpq;
            extractAndRotateSubspace(all_rotated.data(), N, d_eff_, s, D_sub_rpq, bapq_perm_, nullptr, sub_s.data(),
                                     R_T, tmp.data());
            KMeansCentering km(ROUTING_PQ_K, D_sub_rpq, (uint64_t)(s + 1000));
            km.train(sub_s.data(), N, 262144, 25);
            const float* c = km.centroids_data().data();
            std::copy(c, c + (size_t)ROUTING_PQ_K * D_sub_rpq,
                      routing_pq_codebook_.data() + (size_t)s * ROUTING_PQ_K * D_sub_rpq);
        }
    }
    routing_pq_codebook_T_.resize(routing_pq_codebook_.size());
    build_routing_pq_codebook_T(routing_pq_codebook_.data(), routing_pq_m_, ROUTING_PQ_K, D_sub_rpq,
                                routing_pq_codebook_T_.data());
    fprintf(stderr, "[buildMultiTier] RoutingPQ done\n");

    routing_pq_codes_.assign((size_t)N * routing_pq_m_, uint8_t(0));
    routing_pq_norm_sq_.assign(N, 0.f);
    fprintf(stderr, "[buildMultiTier] Encoding %zu vectors...\n", N);

    std::vector<float> cb_normsq(static_cast<size_t>(routing_pq_m_) * ROUTING_PQ_K, 0.f);
    for (int s = 0; s < routing_pq_m_; ++s) {
        const float* cb = routing_pq_codebook_.data() + static_cast<size_t>(s) * ROUTING_PQ_K * D_sub_rpq;
        float* nsq_s = cb_normsq.data() + static_cast<size_t>(s) * ROUTING_PQ_K;
        for (int c = 0; c < ROUTING_PQ_K; ++c) {
            float ns = 0.f;
            for (int d = 0; d < D_sub_rpq; ++d) {
                const float v = cb[static_cast<size_t>(c) * D_sub_rpq + d];
                ns += v * v;
            }
            nsq_s[c] = ns;
        }
    }
    std::vector<uint32_t> cids(N, 0u);
    kmeans_->assign(all_rotated.data(), N, cids.data());
#ifdef _OPENMP
#pragma omp parallel
    {
        std::vector<float> rpq_sub(D_sub_rpq);
        std::vector<float> saq_sub(D_sub_rpq);
#pragma omp for schedule(dynamic, 1024)
#else
    {
        std::vector<float> rpq_sub(D_sub_rpq);
        std::vector<float> saq_sub(D_sub_rpq);
#endif
        for (size_t i = 0; i < N; ++i) {
            if (graph_->isTombstone((uint32_t)i)) continue;

            const float* xrot = all_rotated.data() + i * d_eff_;
            graph_->setCentroidId(static_cast<uint32_t>(i), cids[i]);

            float rpq_nsq = 0.f;
            for (int s = 0; s < routing_pq_m_; ++s) {
                const float* cbT_s = routing_pq_codebook_T_.data() + static_cast<size_t>(s) * D_sub_rpq * ROUTING_PQ_K;
                const float* nsq_s = cb_normsq.data() + static_cast<size_t>(s) * ROUTING_PQ_K;
                float recon_nsq = 0.f;
                for (int k = 0; k < D_sub_rpq; ++k) rpq_sub[k] = xrot[bapq_perm_[s * D_sub_rpq + k]];
                const float* R_T = saq_rots_.data() + (size_t)s * D_sub_rpq * D_sub_rpq;
                for (int j = 0; j < D_sub_rpq; ++j) {
                    float acc = 0.f;
                    for (int k = 0; k < D_sub_rpq; ++k) acc += R_T[j * D_sub_rpq + k] * rpq_sub[k];
                    saq_sub[j] = acc;
                }
                routing_pq_codes_[i * routing_pq_m_ + s] =
                    gpq4_encode_sub_T(saq_sub.data(), cbT_s, nsq_s, D_sub_rpq, recon_nsq);
                rpq_nsq += recon_nsq;
            }
            routing_pq_norm_sq_[i] = rpq_nsq;
        }
    }
    fprintf(stderr, "[buildMultiTier] Encoding done\n");

    graph_->buildRoutingPQ(routing_pq_m_, routing_pq_codes_.data(), routing_pq_norm_sq_.data());
    has_routing_pq_ = !routing_pq_codes_.empty() && !routing_pq_codebook_.empty();
    clearSQ4U();
    invalidateClusterTables();

    has_multi_tier_ = true;
    fprintf(stderr, "[buildMultiTier] Done. has_routing_pq=%d\n", (int)has_routing_pq_);
}

void ArcFlareIndex::buildMultiTierLight() {
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    ++struct_epoch_;
    rpq_deferred_ = false;

    graph_->consolidateOverflow();
    const size_t N = graph_->size();
    const int D = prop_.dimension;
    if (N == 0) throw std::runtime_error("buildMultiTierLight: index is empty");
    const bool has_u8_only = raw_flat_.empty() && has_raw_u8_ && rawNodeCount() >= N;
    if (!has_u8_only && raw_flat_.size() < N * static_cast<size_t>(D))
        throw std::runtime_error("buildMultiTierLight: raw_flat_ smaller than N*D");

    is_angular_ = (prop_.metric == MetricType::Angular || prop_.metric == MetricType::Cosine);
    is_inner_product_ = (prop_.metric == MetricType::InnerProduct);
    d_eff_ = SRHT::effectiveDim(D);

    kmeans_.reset();
    has_routing_pq_ = false;
    routing_pq_m_ = 0;
    routing_pq_d_sub_ = 0;
    rpq_raw_space_ = false;
    rpq_residual_ = false;
    routing_pq_codebook_.clear();
    routing_pq_codebook_T_.clear();
    routing_pq_codes_.clear();
    routing_pq_norm_sq_.clear();
    bapq_perm_.clear();
    saq_rots_.clear();
    rpq_raw_centroids_.clear();
    clearRpqRawCentroidCaches();
    clearSQ4U();
    invalidateClusterTables();

    srht_ = std::make_unique<SRHT>(d_eff_, 42ULL);
    has_multi_tier_ = true;
}

// ---------------------------------------------------------------------------
// rebuildRoutingPQ
//
// Re-trains the RoutingPQ codebook and re-encodes all nodes with a new
// routing_pq_m without touching KMeans or graph edges.
// ---------------------------------------------------------------------------
void ArcFlareIndex::rebuildRoutingPQ(int new_routing_pq_m, float avq_threshold, bool raw_space, bool residual) {
    if (!has_multi_tier_) throw std::runtime_error("rebuildRoutingPQ requires buildMultiTier first");
    std::unique_lock<std::shared_mutex> lock;
    if (graph_) lock = std::unique_lock<std::shared_mutex>(graph_->mutex());
    ++struct_epoch_;
    rpq_deferred_ = false;
    ensureRawFp16();

    // Fold online-inserted backlinks into the CSR before rebuilding RPQ blocks
    // (buildRoutingPQ reads offsets_/edge_ids_ directly) so the packed neighbor
    // codes match the live graph topology.
    graph_->consolidateOverflow();
    if (residual) {
        if (!is_angular_ && !is_inner_product_)
            throw std::invalid_argument(
                "rebuildRoutingPQ: residual mode only supported for angular/inner_product metrics");
        raw_space = true;
    }

    const size_t N = graph_->size();
    if (N == 0) throw std::runtime_error("rebuildRoutingPQ: index is empty");
    const int D = (int)(raw_flat_.size() / N);

    if (new_routing_pq_m > 0)
        routing_pq_m_ = new_routing_pq_m;
    else if (raw_space)
        routing_pq_m_ = std::max(1, (D + 1) / 2);
    if (routing_pq_m_ <= 0) routing_pq_m_ = std::max(1, std::min(d_eff_ / 8, 64));

    rpq_raw_space_ = raw_space;
    rpq_residual_ = residual;
    rpq_raw_centroids_.clear();
    clearRpqRawCentroidCaches();
    if (!raw_space && routing_pq_m_ > d_eff_)
        throw std::invalid_argument("rebuildRoutingPQ: routing_pq_m exceeds effective dimension");
    const int D_sub_rpq = raw_space ? std::max(1, (D + routing_pq_m_ - 1) / routing_pq_m_) : (d_eff_ / routing_pq_m_);
    routing_pq_d_sub_ = D_sub_rpq;

    // Train new RoutingPQ codebook.
    fprintf(stderr, "[rebuildRoutingPQ] Training RoutingPQ (M=%d K=%d D_sub=%d raw=%d res=%d avq_threshold=%.3f)...\n",
            routing_pq_m_, ROUTING_PQ_K, D_sub_rpq, (int)raw_space, (int)residual, avq_threshold);
    routing_pq_codebook_.resize((size_t)routing_pq_m_ * ROUTING_PQ_K * D_sub_rpq);

    std::vector<char> alive(N, 0);
    for (size_t i = 0; i < N; ++i) alive[i] = graph_->isTombstone((uint32_t)i) ? 0 : 1;

    std::vector<std::vector<float>> sub_data(routing_pq_m_);
    for (int s = 0; s < routing_pq_m_; ++s) sub_data[s].assign((size_t)N * D_sub_rpq, 0.f);

    std::vector<std::vector<float>> orig_sub_data;
    if (raw_space && residual && !std::isnan(avq_threshold)) {
        orig_sub_data.resize(routing_pq_m_);
        for (int s = 0; s < routing_pq_m_; ++s) orig_sub_data[s].assign((size_t)N * D_sub_rpq, 0.f);
    }

    if (raw_space) {
        // Direct raw_flat_ subspaces (skip SRHT, BAPQ, SAQ so non-pow2 dimensions incur zero padding overhead).
        bapq_perm_.clear();
        saq_rots_.clear();
        const int rpq_dim = routing_pq_m_ * D_sub_rpq;
        if (residual) {
            if (!kmeans_ || kmeans_->num_clusters() == 0)
                throw std::runtime_error("rebuildRoutingPQ: residual mode requires kmeans_");
            const uint32_t K_res = kmeans_->num_clusters();
            std::vector<double> csum(static_cast<size_t>(K_res) * rpq_dim, 0.0);
            std::vector<uint32_t> ccnt(K_res, 0u);
            for (size_t i = 0; i < N; ++i) {
                if (!alive[i]) continue;
                const uint32_t cid = graph_->hasCids() ? graph_->centroidId(static_cast<uint32_t>(i)) : 0u;
                if (cid >= K_res) continue;
                ++ccnt[cid];
                const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(D);
                double* cd = csum.data() + static_cast<size_t>(cid) * rpq_dim;
                const int dlim = std::min(D, rpq_dim);
                for (int d = 0; d < dlim; ++d) cd[d] += static_cast<double>(fp16_to_float(h[d]));
            }
            rpq_raw_centroids_.assign(static_cast<size_t>(K_res) * rpq_dim, 0.f);
            for (uint32_t c = 0; c < K_res; ++c) {
                if (ccnt[c] == 0) continue;
                const double inv = 1.0 / static_cast<double>(ccnt[c]);
                const double* cs = csum.data() + static_cast<size_t>(c) * rpq_dim;
                float* cf = rpq_raw_centroids_.data() + static_cast<size_t>(c) * rpq_dim;
                for (int d = 0; d < rpq_dim; ++d) cf[d] = static_cast<float>(cs[d] * inv);
            }
            for (size_t i = 0; i < N; ++i) {
                if (!alive[i]) continue;
                const uint32_t cid = graph_->hasCids() ? graph_->centroidId(static_cast<uint32_t>(i)) : 0u;
                const float* cc =
                    (cid < K_res) ? (rpq_raw_centroids_.data() + static_cast<size_t>(cid) * rpq_dim) : nullptr;
                const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(D);
                for (int s = 0; s < routing_pq_m_; ++s) {
                    float* dst = sub_data[s].data() + i * static_cast<size_t>(D_sub_rpq);
                    float* odst = orig_sub_data.empty()
                                      ? nullptr
                                      : (orig_sub_data[s].data() + i * static_cast<size_t>(D_sub_rpq));
                    const int d0 = s * D_sub_rpq;
                    for (int k = 0; k < D_sub_rpq; ++k) {
                        const int dd = d0 + k;
                        const float xv = (dd < D) ? fp16_to_float(h[dd]) : 0.f;
                        const float cv = cc ? cc[dd] : 0.f;
                        dst[k] = xv - cv;
                        if (odst) odst[k] = xv;
                    }
                }
            }
        } else {
            for (size_t i = 0; i < N; ++i) {
                if (!alive[i]) continue;
                const uint16_t* h = raw_flat_.data() + i * (size_t)D;
                for (int s = 0; s < routing_pq_m_; ++s) {
                    float* dst = sub_data[s].data() + i * (size_t)D_sub_rpq;
                    const int d0 = s * D_sub_rpq;
                    for (int k = 0; k < D_sub_rpq && (d0 + k) < D; ++k) dst[k] = fp16_to_float(h[d0 + k]);
                }
            }
        }
    } else {
        // Re-apply SRHT rotation using the same srht_ as buildMultiTier.
        auto all_rotated = rotateAllRowsSrht(N, D, d_eff_);

        if (bapq_perm_.empty()) {
            bapq_perm_ = computeBapqPerm(all_rotated.data(), N, d_eff_, &alive);
        }

        saq_rots_.assign((size_t)routing_pq_m_ * D_sub_rpq * D_sub_rpq, 0.f);
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            std::vector<float> tmp(D_sub_rpq);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int s = 0; s < routing_pq_m_; ++s) {
                float* R_T = saq_rots_.data() + (size_t)s * D_sub_rpq * D_sub_rpq;
                extractAndRotateSubspace(all_rotated.data(), N, d_eff_, s, D_sub_rpq, bapq_perm_, &alive,
                                         sub_data[s].data(), R_T, tmp.data());
            }
        }
    }

    // Train + encode. avq_threshold=NaN → historical per-subspace min-L2 (bit-identical to
    // plain k-means on this data). Otherwise → ScaNN score-aware AVQ (T = avq_threshold).
    if (std::isnan(avq_threshold)) {
        rpq_train_minL2(sub_data, N, routing_pq_m_, D_sub_rpq, ROUTING_PQ_K, routing_pq_codebook_);
        rpq_encode_minL2(sub_data, N, routing_pq_m_, D_sub_rpq, ROUTING_PQ_K, routing_pq_codebook_, alive,
                         routing_pq_codes_, routing_pq_norm_sq_);
    } else {
        avq_train_and_assign(sub_data, N, routing_pq_m_, D_sub_rpq, ROUTING_PQ_K, avq_threshold, alive,
                             routing_pq_codebook_, routing_pq_codes_, routing_pq_norm_sq_,
                             /*seed=*/12345ull, /*train_rounds=*/10, /*final_rounds=*/3,
                             /*max_train=*/262144, orig_sub_data.empty() ? nullptr : &orig_sub_data);
        fprintf(stderr, "[rebuildRoutingPQ] AVQ done (T=%.3f eta=%.3f, d_used=%d)\n", avq_threshold,
                avq_eta(routing_pq_m_ * D_sub_rpq, avq_threshold), routing_pq_m_ * D_sub_rpq);
    }

    routing_pq_codebook_T_.resize(routing_pq_codebook_.size());
    build_routing_pq_codebook_T(routing_pq_codebook_.data(), routing_pq_m_, ROUTING_PQ_K, D_sub_rpq,
                                routing_pq_codebook_T_.data());

    // Rebuild the contiguous neighbor-code store in the graph.
    graph_->buildRoutingPQ(routing_pq_m_, routing_pq_codes_.data(), routing_pq_norm_sq_.data());
    has_routing_pq_ = !routing_pq_codes_.empty() && !routing_pq_codebook_.empty();

    // cluster_local_blocks_ depends on routing_pq_codes_: invalidate so it is
    // rebuilt on the next search call with the updated codes.
    invalidateClusterTables();

    fprintf(stderr, "[rebuildRoutingPQ] Done. routing_pq_m=%d has_routing_pq=%d\n", routing_pq_m_,
            (int)has_routing_pq_);
}

void ArcFlareIndex::retrainKMeans(int new_k_clusters) {
    if (!has_multi_tier_ || !srht_ || raw_flat_.empty() || !graph_)
        throw std::runtime_error("retrainKMeans requires loaded multi-tier index with raw_flat_");
    if (new_k_clusters < 1) throw std::invalid_argument("retrainKMeans requires new_k_clusters >= 1");
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    ++struct_epoch_;
    ensureRpqLoaded();
    ensureRawFp16();
    const size_t N = graph_->size();
    const int D = prop_.dimension;
    auto all_rotated = rotateAllRowsSrht(N, D, d_eff_);
    std::vector<float> live_rotated;
    const float* train_data = all_rotated.data();
    size_t n_live = N;
    if (graph_->hasTombstones()) {
        live_rotated.reserve((size_t)N * d_eff_);
        for (size_t i = 0; i < N; ++i) {
            if (graph_->isTombstone((uint32_t)i)) continue;
            const float* src = all_rotated.data() + i * (size_t)d_eff_;
            live_rotated.insert(live_rotated.end(), src, src + d_eff_);
        }
        n_live = live_rotated.size() / (size_t)d_eff_;
        train_data = live_rotated.data();
    }
    if (n_live == 0) throw std::runtime_error("retrainKMeans: no live vectors");
    prop_.k_clusters = new_k_clusters;
    kmeans_ = std::make_unique<KMeansCentering>(static_cast<uint32_t>(new_k_clusters), d_eff_, 0);
    kmeans_->train(train_data, n_live, std::min<size_t>(n_live, 2000000), 25, /*spherical=*/is_angular_);
    if (n_live > 0) (void)kmeans_->nearest_fp16(all_rotated.data());
    kmeans_->buildCoarseQuantizer();

    std::vector<uint32_t> cids(N, 0u);
    kmeans_->assign(all_rotated.data(), N, cids.data());
    graph_->reserveCids(N, 0u);
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 4096)
#endif
    for (size_t i = 0; i < N; ++i) {
        if (graph_->isTombstone((uint32_t)i)) continue;
        graph_->setCentroidId(static_cast<uint32_t>(i), cids[i]);
    }
    rpq_residual_ = false;
    rpq_raw_centroids_.clear();
    clearRpqRawCentroidCaches();
    invalidateClusterTables();
    fprintf(stderr, "[retrainKMeans] K=%d spherical=%d n_live=%zu done\n", new_k_clusters, (int)is_angular_, n_live);
}

// ---------------------------------------------------------------------------
// buildSQ4U: meta-less global-scale SQ4 (opt-in, see Sq4u.hpp), trained over
// rotated live rows (x_rot via SRHT on raw_flat_). Training uses a deterministic stride
// sample of <=100k live rows; every live row is then encoded. Tombstoned rows stay zero (never read: beam/descent
// skip them).
void ArcFlareIndex::buildSQ4U(int pca_dim, const float* pca_train_data, size_t pca_train_n) {
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    ++struct_epoch_;
    const bool u8_only = raw_flat_.empty() && has_raw_u8_ && raw_u8_dpad_ >= prop_.dimension;
    if (!u8_only) ensureRawFp16();
    const size_t N = graph_->size();
    const int Draw = prop_.dimension;
    if (u8_only) {
        if (rawNodeCount() < N) throw std::runtime_error("buildSQ4U: raw_s8_ is shorter than N");
    } else if (raw_flat_.size() < N * static_cast<size_t>(Draw)) {
        throw std::runtime_error("buildSQ4U: raw_flat_ is required");
    }
    std::vector<uint32_t> live;
    live.reserve(N);
    for (size_t i = 0; i < N; ++i)
        if (!graph_->isTombstone((uint32_t)i)) live.push_back((uint32_t)i);
    if (live.empty()) throw std::runtime_error("buildSQ4U: no live nodes");

    const bool u8_has_perm = u8_only && (raw_u8_perm_.size() == static_cast<size_t>(Draw));
    auto recover_raw = [&](uint32_t id, float* out) {
        if (u8_only) {
            const int8_t* s8 = raw_s8_.data() + static_cast<size_t>(id) * static_cast<size_t>(raw_u8_dpad_);
            if (u8_has_perm) {
                for (int j = 0; j < Draw; ++j)
                    out[raw_u8_perm_[static_cast<size_t>(j)]] = static_cast<float>(static_cast<int>(s8[j]) + 128);
            } else {
                for (int j = 0; j < Draw; ++j) out[j] = static_cast<float>(static_cast<int>(s8[j]) + 128);
            }
            return;
        }
        decode_fp16_row(raw_flat_.data() + static_cast<size_t>(id) * Draw, out, Draw);
    };

    const sq42u::Sq4uLayout req_layout = sq42u::pending_build_layout_ref();
    const bool use_pca = (pca_dim != 0);
    const sq42u::LayoutSpec spec = use_pca ? sq42u::resolve_layout(req_layout, pca_dim)
                                           : ((req_layout == sq42u::Sq4uLayout::Compact2b)
                                                  ? sq42u::make_spec(sq42u::Sq4uLayout::Compact2b, 0, d_eff_)
                                                  : sq42u::make_spec(sq42u::Sq4uLayout::Uniform4b, d_eff_, 0));
    const bool is_uniform4b = spec.is_uniform4b();

    if (use_pca) {
        if (is_uniform4b) {
            if (pca_dim < 16 || !std::has_single_bit(static_cast<unsigned>(pca_dim)) || pca_dim > Draw)
                throw std::invalid_argument("buildSQ4U: pca_dim must be a power of 2 in [16, D]");
        } else if (spec.layout == sq42u::Sq4uLayout::Compact2b) {
            if (spec.d_lo < 16 || !std::has_single_bit(static_cast<unsigned>(spec.d_lo)) || spec.d_lo > Draw)
                throw std::invalid_argument("buildSQ4U(Compact2b): pca_dim must be a power of 2 in [16, D]");
        } else {
            if (spec.d_hi < 16 || spec.d_lo < 16 || !std::has_single_bit(static_cast<unsigned>(spec.d_hi)) ||
                !std::has_single_bit(static_cast<unsigned>(spec.d_lo)) || spec.udim() > Draw)
                throw std::invalid_argument(
                    "buildSQ4U(Mixed42b): tier dims must each be a power of 2 >= 16 with d_hi + d_lo <= D");
        }
        if (live.size() <= static_cast<size_t>(Draw))
            throw std::runtime_error("buildSQ4U(pca_dim): need more live nodes than dimension");

        const bool ext_pca = (pca_train_data != nullptr && pca_train_n > static_cast<size_t>(Draw));
        const size_t src_n = ext_pca ? pca_train_n : live.size();
        const size_t nsamp_pca = std::min<size_t>(src_n, 32768);
        std::vector<float> pca_sample(nsamp_pca * static_cast<size_t>(Draw));
        if (ext_pca) {
            for (size_t k = 0; k < nsamp_pca; ++k) {
                const size_t row_idx = k * pca_train_n / nsamp_pca;
                std::memcpy(pca_sample.data() + k * static_cast<size_t>(Draw),
                            pca_train_data + row_idx * static_cast<size_t>(Draw),
                            static_cast<size_t>(Draw) * sizeof(float));
            }
        } else {
            for (size_t k = 0; k < nsamp_pca; ++k)
                recover_raw(live[k * live.size() / nsamp_pca], pca_sample.data() + k * static_cast<size_t>(Draw));
        }

        const int udim_pca = spec.udim();
        PCAProjector pca_fit(Draw, udim_pca, 42ULL);
        pca_fit.fit(pca_sample.data(), nsamp_pca);
        pca_sample.clear();
        pca_sample.shrink_to_fit();

        const std::vector<float>& comp = pca_fit.components();
        sq4u_dim_ = udim_pca;
        has_sq4u_proj_ = true;
        sq4u_proj_mat_.assign(static_cast<size_t>(udim_pca) * Draw, 0.f);
        if (spec.layout == sq42u::Sq4uLayout::Mixed42b) {
            // Fold two independent intra-tier SRHTs into sq4u_proj_mat_ (zero extra query projection cost).
            const SRHT srht_hi(spec.d_hi, 42ULL);
            const SRHT srht_lo(spec.d_lo, 42ULL ^ 0x9E3779B97F4A7C15ULL);
            std::vector<float> hi_in(static_cast<size_t>(spec.d_hi)), hi_out(static_cast<size_t>(spec.d_hi));
            std::vector<float> lo_in(static_cast<size_t>(spec.d_lo)), lo_out(static_cast<size_t>(spec.d_lo));
            for (int c = 0; c < Draw; ++c) {
                for (int r = 0; r < spec.d_hi; ++r) hi_in[r] = comp[static_cast<size_t>(r) * Draw + c];
                srht_hi.apply(hi_in.data(), hi_out.data());
                for (int r = 0; r < spec.d_hi; ++r) sq4u_proj_mat_[static_cast<size_t>(r) * Draw + c] = hi_out[r];
                for (int r = 0; r < spec.d_lo; ++r) lo_in[r] = comp[static_cast<size_t>(spec.d_hi + r) * Draw + c];
                srht_lo.apply(lo_in.data(), lo_out.data());
                for (int r = 0; r < spec.d_lo; ++r)
                    sq4u_proj_mat_[static_cast<size_t>(spec.d_hi + r) * Draw + c] = lo_out[r];
            }
        } else {
            const SRHT srht_pca(udim_pca, 42ULL);
            std::vector<float> col_in(static_cast<size_t>(udim_pca)), col_out(static_cast<size_t>(udim_pca));
            for (int c = 0; c < Draw; ++c) {
                for (int r = 0; r < udim_pca; ++r) col_in[r] = comp[static_cast<size_t>(r) * Draw + c];
                srht_pca.apply(col_in.data(), col_out.data());
                for (int r = 0; r < udim_pca; ++r) sq4u_proj_mat_[static_cast<size_t>(r) * Draw + c] = col_out[r];
            }
        }
    } else {
        if (!srht_) throw std::runtime_error("buildSQ4U: SRHT must be built first (call buildMultiTier/loadMultiTier)");
        sq4u_dim_ = d_eff_;
        has_sq4u_proj_ = false;
        sq4u_proj_mat_.clear();
    }
    resetSq4uProjI8();

    const int udim = sq4u_dim_;
    auto recover_transformed = [&](uint32_t id, float* tmp, float* x) {
        recover_raw(id, tmp);
        if (use_pca) {
            sq4uProjectQuery(tmp, x);
        } else {
            if (udim > Draw) std::fill(tmp + Draw, tmp + udim, 0.f);
            srht_->apply(tmp, x);
        }
    };

    const size_t nsamp = std::min<size_t>(live.size(), 100000);
    std::vector<float> sample(nsamp * static_cast<size_t>(udim));
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<float> tmp(static_cast<size_t>(std::max(udim, Draw)), 0.f);
#ifdef _OPENMP
#pragma omp for schedule(static, 256)
#endif
        for (int64_t ki = 0; ki < static_cast<int64_t>(nsamp); ++ki) {
            const size_t k = static_cast<size_t>(ki);
            recover_transformed(live[k * live.size() / nsamp], tmp.data(), &sample[k * static_cast<size_t>(udim)]);
        }
    }
    if (is_uniform4b) {
        const sq4u::Codebook cb = sq4u::train(sample.data(), nsamp, udim);
        sample.clear();
        sample.shrink_to_fit();
        if (!(cb.step > 0.f) || !std::isfinite(cb.step))
            throw std::runtime_error("buildSQ4U: degenerate training sample (step <= 0)");

        sq4u_stride_ = sq4u::stride_for(udim);
        sq4u_step_ = cb.step;
        sq4u_lo_ = cb.lo;
        sq4u_rec_.assign(N * static_cast<size_t>(sq4u_stride_), uint8_t(0));
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            std::vector<float> tmp(static_cast<size_t>(std::max(udim, Draw)), 0.f);
            std::vector<float> x(static_cast<size_t>(udim));
#ifdef _OPENMP
#pragma omp for schedule(static, 256)
#endif
            for (int64_t li = 0; li < static_cast<int64_t>(live.size()); ++li) {
                const uint32_t id = live[static_cast<size_t>(li)];
                recover_transformed(id, tmp.data(), x.data());
                sq4u::encode(x.data(), cb, sq4u_rec_.data() + static_cast<size_t>(id) * sq4u_stride_, sq4u_stride_);
            }
        }
        has_sq4u_ = true;
        sq4u_nbr_once_ = std::make_unique<std::once_flag>();
        freeVecMem(sq4u_nbr_blocks_);
        invalidateUpperCaches();
        fprintf(stderr, "[buildSQ4U] N=%zu live=%zu pca_dim=%d stride=%d step=%g sigma_ratio=%.3f isa=%s\n", N,
                live.size(), pca_dim, sq4u_stride_, (double)cb.step, (double)cb.sigma_ratio, sq4u::kernel_isa());
        return;
    }

    // Compact2b (SQ2U) or Mixed42b (SQ42U) path.
    float step_hi = 0.f, step_lo = 0.f, sigma_ratio = 0.f;
    std::vector<float> lo_all(static_cast<size_t>(udim), 0.f);
    if (spec.d_hi > 0) {
        std::vector<float> hi_sample(nsamp * static_cast<size_t>(spec.d_hi));
        for (size_t k = 0; k < nsamp; ++k) {
            std::memcpy(hi_sample.data() + k * static_cast<size_t>(spec.d_hi),
                        sample.data() + k * static_cast<size_t>(udim), static_cast<size_t>(spec.d_hi) * sizeof(float));
        }
        const sq4u::Codebook cb_hi = sq4u::train(hi_sample.data(), nsamp, spec.d_hi);
        if (!(cb_hi.step > 0.f) || !std::isfinite(cb_hi.step))
            throw std::runtime_error("buildSQ4U(Mixed42b): degenerate hi training sample (step <= 0)");
        step_hi = cb_hi.step;
        sigma_ratio = cb_hi.sigma_ratio;
        std::memcpy(lo_all.data(), cb_hi.lo.data(), static_cast<size_t>(spec.d_hi) * sizeof(float));
    }
    if (spec.d_lo > 0) {
        const sq42u::Codebook2b cb_lo =
            sq42u::train_2b(sample.data(), nsamp, spec.d_lo, static_cast<size_t>(udim), spec.d_hi);
        if (!(cb_lo.step > 0.f) || !std::isfinite(cb_lo.step))
            throw std::runtime_error("buildSQ4U(SQ2U/SQ42U): degenerate lo training sample (step <= 0)");
        step_lo = cb_lo.step;
        if (spec.d_hi == 0) sigma_ratio = cb_lo.sigma_ratio;
        std::memcpy(lo_all.data() + spec.d_hi, cb_lo.lo.data(), static_cast<size_t>(spec.d_lo) * sizeof(float));
    }
    sample.clear();
    sample.shrink_to_fit();

    sq42u::Sq42uMeta meta;
    meta.layout = spec.layout;
    meta.d_hi = spec.d_hi;
    meta.d_lo = spec.d_lo;
    meta.step_hi = step_hi;
    meta.step_lo = step_lo;
    sq42u::compute_q10_weights(step_hi, step_lo, spec.d_hi, spec.d_lo, meta.w_hi_q10, meta.w_lo_q10);

    sq4u_stride_ = spec.stride;
    sq4u_step_ = (spec.d_hi > 0) ? step_hi : step_lo;
    sq4u_lo_ = lo_all;
    sq42u::append_meta_footer(sq4u_lo_, meta);
    sq4u_rec_.assign(N * static_cast<size_t>(sq4u_stride_), uint8_t(0));
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<float> tmp(static_cast<size_t>(std::max(udim, Draw)), 0.f);
        std::vector<float> x(static_cast<size_t>(udim));
#ifdef _OPENMP
#pragma omp for schedule(static, 256)
#endif
        for (int64_t li = 0; li < static_cast<int64_t>(live.size()); ++li) {
            const uint32_t id = live[static_cast<size_t>(li)];
            recover_transformed(id, tmp.data(), x.data());
            sq42u::encode_42(x.data(), spec, lo_all.data(), step_hi, step_lo,
                             sq4u_rec_.data() + static_cast<size_t>(id) * sq4u_stride_);
        }
    }
    has_sq4u_ = true;
    sq4u_nbr_once_ = std::make_unique<std::once_flag>();
    freeVecMem(sq4u_nbr_blocks_);
    invalidateUpperCaches();
    fprintf(stderr,
            "[buildSQ4U] N=%zu live=%zu layout=%u d_hi=%d d_lo=%d stride=%d step_hi=%g step_lo=%g w_hi=%d w_lo=%d "
            "sigma_ratio=%.3f isa=%s\n",
            N, live.size(), static_cast<unsigned>(spec.layout), spec.d_hi, spec.d_lo, sq4u_stride_, (double)step_hi,
            (double)step_lo, meta.w_hi_q10, meta.w_lo_q10, (double)sigma_ratio, sq42u::kernel_isa());
}

} // namespace ArcFlare
