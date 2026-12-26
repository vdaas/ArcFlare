// src/IndexDynamic.cpp — Dynamic insert/insertBatch/remove/update and paged dynamic search.
#include "arcflare/Index.hpp"
#include "arcflare/DiskRawStore.hpp"
#include "arcflare/QueryNorm.hpp"
#include "arcflare/SmallN.hpp"
#include "arcflare/TlsVisited.hpp"
#include "IndexInternal.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ArcFlare {
void ArcFlareIndex::prepareSq4uQueryFloat(const float* q_f32, std::vector<int8_t, AlignedAlloc<int8_t, 64>>& qbuf,
                                          int32_t& qq2) const {
    const int D = prop_.dimension;
    const int dE = d_eff_;
    const int udim = static_cast<int>(sq4u_lo_.size());
    const size_t stride = static_cast<size_t>(sq4u_stride_);
    const bool use_proj =
        has_sq4u_proj_ && sq4u_dim_ > 0 && sq4u_proj_mat_.size() == static_cast<size_t>(sq4u_dim_) * D;
    const size_t buf_n = static_cast<size_t>(use_proj ? sq4u_dim_ : dE);
    StackOrHeapBuf<float, 4096, 64> buf_a(buf_n);
    const float* q_u = nullptr;
    if (use_proj) {
        sq4uProjectQuery(q_f32, buf_a.data());
        q_u = buf_a.data();
    } else {
        StackOrHeapBuf<float, 4096, 64> buf_b(buf_n);
        float* tmp = buf_a.data();
        float* xrot = buf_b.data();
        std::memcpy(tmp, q_f32, static_cast<size_t>(D) * sizeof(float));
        if (dE > D) std::memset(tmp + D, 0, static_cast<size_t>(dE - D) * sizeof(float));
        srht_->apply(tmp, xrot);
        q_u = xrot;
    }
    qbuf.resize(2 * stride);
    sq4u::prepare_query(q_u, udim, sq4u_lo_.data(), sq4u_step_, sq4u_stride_, nullptr, qbuf.data(), &qq2);
}

__attribute__((noinline, cold)) void ArcFlareIndex::prepareSq4uQueryFp16(
    const uint16_t* row_fp16, std::vector<int8_t, AlignedAlloc<int8_t, 64>>& qbuf, int32_t& qq2) const {
    const int D = prop_.dimension;
    StackOrHeapBuf<float, 4096, 64> q_f(static_cast<size_t>(D));
    decode_fp16_row(row_fp16, q_f.data(), D);
    prepareSq4uQueryFloat(q_f.data(), qbuf, qq2);
}

template <class FirstLiveNbrFn, class IsTombFn>
void ArcFlareIndex::repairEntryPointsOnRemove(uint32_t removed_id, FirstLiveNbrFn&& first_live_nbr,
                                              IsTombFn&& is_tomb) {
    for (size_t ei = 0; ei < entry_points_.size(); ++ei) {
        if (entry_points_[ei] != removed_id) continue;
        uint32_t rep = first_live_nbr(removed_id);
        if (rep == UINT32_MAX && graph_->activeCount() > 0) {
            const size_t N = graph_->size();
            const size_t step = std::max<size_t>(1, N / 64);
            for (size_t off = 0; off < N; off += step) {
                const uint32_t cand = static_cast<uint32_t>((removed_id + 1u + off) % N);
                if (!is_tomb(cand)) {
                    rep = cand;
                    break;
                }
            }
        }
        if (rep != UINT32_MAX) {
            entry_points_[ei] = rep;
        } else {
            entry_points_.erase(entry_points_.begin() + static_cast<ptrdiff_t>(ei));
            --ei;
        }
    }
}

// ---------------------------------------------------------------------------
// insert
//
// Snapshot (shared lock): candidate search (route() / SQ4U beam), distance
// re-score, alpha-RNG prune against the current graph.
// Commit (exclusive lock): node allocation, edges, backlinks, multi-tier encode,
// and upper-layer maintenance.
// Nodes committed by other threads between the two phases are merged into the
// candidate list (up to kInsertMaxWindow; nodes without out-edges are skipped)
// and re-pruned; a larger window, a tombstoned neighbor, or a changed
// struct_epoch_ falls back to an in-lock search.
// ---------------------------------------------------------------------------
uint32_t ArcFlareIndex::insert(const std::vector<float>& vec) {
    InsertPlan plan;
    insertPlan(vec, plan);
    return insertCommit(plan);
}

static inline bool isIntegerU8Vec(const float* v, int D) {
    for (int d = 0; d < D; ++d) {
        const float x = v[d];
        if (!std::isfinite(x) || x < 0.0f || x > 255.0f || x != std::floor(x)) return false;
    }
    return true;
}

void ArcFlareIndex::insertPlan(const std::vector<float>& vec, InsertPlan& plan) const {
    if (static_cast<int>(vec.size()) < prop_.dimension)
        throw std::invalid_argument("ArcFlareIndex::insert: vector dimension mismatch");
    const int D = prop_.dimension;
    const int words = (D + 63) / 64;

    // 2-plane sign encoding for graph routing (ceil(D/64)*2 words so encode() can write all dim_ bits).
    const bool need_bq = (graph_ && graph_->words() > 0);
    if (need_bq) {
        plan.bq.assign(static_cast<size_t>(words) * 2, 0u);
        bq_.encode(vec.data(), plan.bq.data());
    } else {
        plan.bq.clear();
    }

    plan.is_u8 =
        (!is_angular_ && !is_inner_product_ && has_raw_u8_ && raw_flat_.empty() && isIntegerU8Vec(vec.data(), D));
    if (plan.is_u8) {
        plan.fvec.assign(vec.begin(), vec.begin() + D);
    } else {
        plan.fvec.clear();
    }

    // fp16 row stored in raw_flat_. Angular/Cosine metrics: normalize in fp32 and round to fp16 once,
    // matching insertBatch() and setRawFlat() (single rounding + tiny-vector preservation).
    plan.row.resize(static_cast<size_t>(D));
    encode_fp16_row(vec.data(), D, isAngularMetric(prop_.metric), plan.row.data());

    plan.ok = false;
    plan.enc = NodeEncoding{};
    plan.cands.clear();
    plan.pruned.clear();
    if (graph_ && graph_->hasPagedAdj()) {
        auto& ps = *paged_state_;
        EpochManager::Guard eg(ps.epoch_mgr);
        const uint32_t S = ps.node_count.load(std::memory_order_acquire);
        if (S <= 1 || entry_points_.empty()) return;
        const bool use_fast_sq4u = hasSQ4U() && !is_inner_product_;
        thread_local std::vector<uint32_t> cand_ids;
        thread_local std::vector<float> cand_dists;
        cand_ids.clear();
        cand_dists.clear();
        const int ef_cand = insert_sq4u_ef_ > 0 ? insert_sq4u_ef_ : std::max(prop_.max_edges, 48);
        const bool got_sq4u_cands =
            use_fast_sq4u && sq4uInsertCandidatesPaged(plan.row.data(), S, ef_cand, cand_ids, &cand_dists);
        if (!got_sq4u_cands) {
            const uint32_t lim = std::min<uint32_t>(S, static_cast<uint32_t>(prop_.max_edges * 2));
            for (uint32_t ep : entry_points_)
                if (ep < S) cand_ids.push_back(ep);
            for (uint32_t i = 0; i < lim && cand_ids.size() < lim; ++i)
                if (!graph_->pagedAdj()->isTombstone(i)) cand_ids.push_back(i);
        }
        const uint8_t* sq4_base = ps.sq4u_ptr.load(std::memory_order_acquire);
        plan.cands.reserve(cand_ids.size());
        if (got_sq4u_cands && cand_dists.size() == cand_ids.size()) {
            for (size_t i = 0; i < cand_ids.size(); ++i) plan.cands.push_back({cand_ids[i], cand_dists[i]});
        } else if (use_fast_sq4u && sq4_base != nullptr) {
            std::vector<int8_t, AlignedAlloc<int8_t, 64>> qbuf;
            int32_t qq2 = 0;
            prepareSq4uQueryFp16(plan.row.data(), qbuf, qq2);
            const int cnt = static_cast<int>(cand_ids.size());
            std::vector<float> dists(static_cast<size_t>(cnt));
            sq4uDistNBase(sq4_base, cand_ids.data(), cnt, qbuf.data(), qq2, dists.data());
            for (int i = 0; i < cnt; ++i)
                plan.cands.push_back({cand_ids[static_cast<size_t>(i)], dists[static_cast<size_t>(i)]});
        } else {
            for (uint32_t cid : cand_ids) {
                plan.cands.push_back({cid, rawDistRowNode(plan.row.data(), cid)});
            }
        }
        std::sort(plan.cands.begin(), plan.cands.end(),
                  [](const auto& a, const auto& b) { return a.second < b.second; });
        auto dist_fn = [&](uint32_t v, uint32_t u) -> float {
            if (use_fast_sq4u && sq4_base != nullptr) {
                return sq4u::rec_l2_sq(sq4_base + static_cast<size_t>(v) * sq4u_stride_,
                                       sq4_base + static_cast<size_t>(u) * sq4u_stride_, sq4u_stride_, sq4u_step_);
            }
            return rawDistNodes(v, u);
        };
        plan.pruned = pruner_.prune(plan.cands, bq_.tau(), dist_fn);
        plan.size = S;
        plan.epoch = struct_epoch_;
        plan.ok = true;
        if (has_multi_tier_) {
            if (plan.is_u8)
                prepareNodeEncodingFloat(plan.fvec.data(), plan.enc);
            else
                prepareNodeEncoding(plan.row.data(), plan.enc);
            plan.enc_epoch = struct_epoch_;
        }
        return;
    }
    graph_->yieldToWriters();
    std::shared_lock<std::shared_mutex> slock(graph_->mutex());
    const uint32_t S = static_cast<uint32_t>(graph_->size());
    if (S <= 1 || entry_points_.empty()) return;

    const bool use_fast_sq4u = (fast_dynamic_ || !need_bq) && hasSQ4U() &&
                               sq4u_rec_.size() >= static_cast<size_t>(S) * static_cast<size_t>(sq4u_stride_) &&
                               !is_inner_product_;
    const bool use_sq4u_cands = hasSQ4U() && (use_fast_sq4u || insert_sq4u_cand_);
    std::vector<uint32_t> cand_ids;
    std::vector<float> cand_dists;
    const int ef_cand =
        insert_sq4u_ef_ > 0 ? insert_sq4u_ef_ : (use_fast_sq4u ? std::max(prop_.max_edges, 48) : prop_.max_edges);
    const bool got_sq4u = use_sq4u_cands && sq4uInsertCandidatesRow(plan.row.data(), S, ef_cand, cand_ids,
                                                                    use_fast_sq4u ? &cand_dists : nullptr);
    if (!got_sq4u) {
        if (need_bq) {
            cand_ids =
                searcher_.route(plan.bq.data(), std::min(prop_.max_edges, static_cast<int>(S)), *graph_, entry_points_);
        } else {
            const uint32_t lim = std::min<uint32_t>(S, static_cast<uint32_t>(prop_.max_edges * 2));
            for (uint32_t ep : entry_points_) cand_ids.push_back(ep);
            for (uint32_t i = 0; i < lim && cand_ids.size() < lim; ++i)
                if (!graph_->isTombstone(i)) cand_ids.push_back(i);
        }
    }
    plan.cands.reserve(cand_ids.size());
    if (use_fast_sq4u) {
        if (got_sq4u && cand_dists.size() == cand_ids.size()) {
            for (size_t i = 0; i < cand_ids.size(); ++i) plan.cands.push_back({cand_ids[i], cand_dists[i]});
        } else {
            std::vector<int8_t, AlignedAlloc<int8_t, 64>> qbuf;
            int32_t qq2 = 0;
            prepareSq4uQueryFp16(plan.row.data(), qbuf, qq2);
            const int8_t* qperm = qbuf.data();
            const int cnt = static_cast<int>(cand_ids.size());
            std::vector<float> dists(static_cast<size_t>(cnt));
            sq4uDistN(cand_ids.data(), cnt, qperm, qq2, dists.data());
            for (int i = 0; i < cnt; ++i)
                plan.cands.push_back({cand_ids[static_cast<size_t>(i)], dists[static_cast<size_t>(i)]});
        }
    } else {
        for (uint32_t cid : cand_ids) {
            const float d = need_bq ? signDist(plan.bq.data(), graph_->getNodeSign(cid), words, D)
                                    : rawDistRowNode(plan.row.data(), cid);
            plan.cands.push_back({cid, d});
        }
    }
    std::sort(plan.cands.begin(), plan.cands.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    auto dist_fn = [&](uint32_t v, uint32_t u) -> float {
        if (use_fast_sq4u) return sq4u::rec_l2_sq(sq4uAt(v), sq4uAt(u), sq4u_stride_, sq4u_step_);
        return need_bq ? signDist(graph_->getNodeSign(v), graph_->getNodeSign(u), words, D) : rawDistNodes(v, u);
    };
    plan.pruned = pruner_.prune(plan.cands, bq_.tau(), dist_fn);
    plan.size = S;
    plan.epoch = struct_epoch_;
    plan.ok = true;
    if (has_multi_tier_) {
        if (plan.is_u8)
            prepareNodeEncodingFloat(plan.fvec.data(), plan.enc);
        else
            prepareNodeEncoding(plan.row.data(), plan.enc);
        plan.enc_epoch = struct_epoch_;
    }
}

uint32_t ArcFlareIndex::insertCommit(InsertPlan& plan) {
    if (graph_ && graph_->hasPagedAdj()) return insertPagedCommit(plan);
    const bool keep_rpq_deferred = fast_dynamic_ && hasSQ4U();
    if (rpq_deferred_ && !keep_rpq_deferred) ensureRpqLoaded();
    const int D = prop_.dimension;
    const int words = (D + 63) / 64;
    using Cand = std::pair<uint32_t, float>;
    auto by_dist = [](const Cand& a, const Cand& b) { return a.second < b.second; };
    const bool need_bq = (graph_->words() > 0);

    std::unique_lock<std::shared_mutex> lock = graph_->lockExclusive();
    const bool stay_u8_only = plan.is_u8 && raw_flat_.empty() && has_raw_u8_;
    const bool use_disk_raw = (disk_raw_store_ != nullptr) && raw_flat_.empty() && !stay_u8_only;
    if (!stay_u8_only && !use_disk_raw) ensureRawFp16();
    uint32_t new_id = graph_->addNode(need_bq ? plan.bq.data() : nullptr);

    if (stay_u8_only) {
        appendRawU8FromFloat(new_id, 1, plan.fvec.data());
        appendRawPerDimU8FromFloat(new_id, 1, plan.fvec.data());
    } else if (use_disk_raw) {
        disk_raw_store_->appendRow(plan.row.data());
    } else {
        // Geometric growth: an exact-fit reserve(size+D) caps capacity at size+D,
        // forcing a full O(N) realloc+copy of raw_flat_ (~256MB at 1M×D128) on
        // EVERY subsequent insert. Let capacity grow by 1.5x instead.
        if (raw_flat_.capacity() < raw_flat_.size() + static_cast<size_t>(D))
            raw_flat_.reserve(
                std::max(raw_flat_.size() + static_cast<size_t>(D), raw_flat_.size() + raw_flat_.size() / 2));
        raw_flat_.insert(raw_flat_.end(), plan.row.begin(), plan.row.end());
        appendRawU8(new_id, 1);
        appendRawPerDimU8(new_id, 1);
    }

    const bool use_fast_sq4u = (fast_dynamic_ || !need_bq) && hasSQ4U() &&
                               sq4u_rec_.size() >= static_cast<size_t>(new_id) * static_cast<size_t>(sq4u_stride_) &&
                               !is_inner_product_;
    auto dist_fn = [&](uint32_t v, uint32_t u) -> float {
        if (use_fast_sq4u) return sq4u::rec_l2_sq(sq4uAt(v), sq4uAt(u), sq4u_stride_, sq4u_step_);
        return need_bq ? signDist(graph_->getNodeSign(v), graph_->getNodeSign(u), words, D) : rawDistNodes(v, u);
    };

    if (graph_->size() > 1) {
        graph_->finalizeCSR();

        // Populate entry_points_ on first use so route() has valid seeds.
        // insert() is called one-by-one; unlike insertBatch(), it never refreshed
        // entry_points_, leaving it empty and making all route() calls return nothing.
        if (entry_points_.empty()) entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);

        std::vector<uint32_t> pruned;
        bool have = false;
        if (plan.ok && plan.epoch == struct_epoch_ && new_id >= plan.size && new_id - plan.size <= kInsertMaxWindow) {
            bool stale = new_id != plan.size;
            for (size_t i = 0; !stale && i < plan.pruned.size(); ++i) stale = graph_->isTombstone(plan.pruned[i]);
            if (!stale) {
                pruned = std::move(plan.pruned);
            } else {
                std::vector<Cand> merged;
                merged.reserve(plan.cands.size() + kInsertMaxWindow);
                for (const auto& c : plan.cands)
                    if (!graph_->isTombstone(c.first)) merged.push_back(c);
                for (uint32_t w = plan.size; w < new_id; ++w) {
                    if (graph_->isTombstone(w) ||
                        (graph_->getNeighbors(w).size() == 0 && graph_->getOverflow(w).size() == 0))
                        continue;
                    const float d = need_bq && !use_fast_sq4u
                                        ? signDist(plan.bq.data(), graph_->getNodeSign(w), words, D)
                                        : rawDistRowNode(plan.row.data(), w);
                    merged.push_back({w, d});
                }
                std::sort(merged.begin(), merged.end(), by_dist);
                pruned = pruner_.prune(merged, bq_.tau(), dist_fn);
            }
            have = true;
        }
        if (!have) {
            std::vector<uint32_t> cand_ids;
            const bool use_sq4u_cands = hasSQ4U() && (use_fast_sq4u || insert_sq4u_cand_);
            const int ef_cand = insert_sq4u_ef_ > 0 ? insert_sq4u_ef_
                                                    : (use_fast_sq4u ? std::max(prop_.max_edges, 48) : prop_.max_edges);
            if (!use_sq4u_cands || !sq4uInsertCandidatesRow(plan.row.data(), new_id, ef_cand, cand_ids)) {
                if (need_bq) {
                    cand_ids =
                        searcher_.route(plan.bq.data(), std::min(prop_.max_edges, static_cast<int>(graph_->size()) - 1),
                                        *graph_, entry_points_);
                } else {
                    const uint32_t lim = std::min<uint32_t>(new_id, static_cast<uint32_t>(prop_.max_edges * 2));
                    for (uint32_t ep : entry_points_)
                        if (ep < new_id) cand_ids.push_back(ep);
                    for (uint32_t i = 0; i < lim && cand_ids.size() < lim; ++i)
                        if (!graph_->isTombstone(i)) cand_ids.push_back(i);
                }
            }
            std::vector<Cand> cands;
            cands.reserve(cand_ids.size());
            for (uint32_t cid : cand_ids) {
                if (cid == new_id) continue;
                const float d = need_bq && !use_fast_sq4u ? signDist(plan.bq.data(), graph_->getNodeSign(cid), words, D)
                                                          : rawDistRowNode(plan.row.data(), cid);
                cands.push_back({cid, d});
            }
            std::sort(cands.begin(), cands.end(), by_dist);
            pruned = pruner_.prune(cands, bq_.tau(), dist_fn);
        }
        graph_->setNeighbors(new_id, pruned);

        // Backlinks: add new_id to each neighbor's adjacency list so that future
        // routing from old nodes can reach newly-inserted nodes. Without this,
        // the directed graph degrades to a star (all nodes → node 0), making
        // recall nearly zero for sequential insert() builds.
        // Use addOverflowEdge() (O(1) per backlink) instead of setNeighbors() (O(E) CSR
        // shift per backlink). ~34 backlinks × O(E) memmove dominated insert() at
        // seconds/insert; overflow lists make each backlink a push_back. Overflow edges
        // are surfaced during search and folded into the CSR by consolidateOverflow()
        // (rebuild/serialize). addOverflowEdge() does not touch edge_ids_, so the live
        // NeighborView for new_id remains valid across the loop — no copy needed.
        // No degree cap here: navigability requires all nodes be reachable; the
        // caller can run rebuildGraphSelf() later to prune excess backlinks.
        {
            auto view = graph_->getNeighbors(new_id);
            for (uint32_t nbr : view) graph_->addOverflowEdge(nbr, new_id);
        }

        // Periodically refresh entry_points_ to keep them representative as the
        // graph grows — mirrors insertBatch()'s end-of-phase refresh pattern.
        if (!hasHnswUpper() && graph_->size() % static_cast<size_t>(std::max(1, prop_.n_entry_points * 4)) == 0)
            entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);
    } else {
        graph_->finalizeCSR();
        // Seed entry_points_ from the very first node so subsequent inserts
        // and searches have a valid traversal start point.
        entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);
    }
    extendExternalIdentity(id_to_external_, graph_->size(), next_external_id_);
    if (!id_to_external_.empty() && ext_to_internal_mtx_) {
        std::lock_guard<std::mutex> g(*ext_to_internal_mtx_);
        if (!ext_to_internal_.empty()) {
            const uint32_t ext_id = id_to_external_[new_id];
            if (ext_to_internal_.size() <= ext_id)
                ext_to_internal_.resize(static_cast<size_t>(ext_id) + 1u, UINT32_MAX);
            ext_to_internal_[ext_id] = new_id;
        }
    }
    // Encode multi-tier codes for newly inserted node
    if (has_multi_tier_) {
        if (plan.enc.valid && plan.enc_epoch == struct_epoch_)
            applyNodeEncoding(new_id, plan.enc);
        else
            encodeNewNodeMultiTier(new_id);
    }
    maintainUpperInsert(new_id, 1);

    return new_id;
}

// ---------------------------------------------------------------------------
// sq4uInsertCandidates (opt-in, see setInsertSq4uCandidates)
//
// Best-first beam of width ef over CSR + overflow edges using the asymmetric SQ4U distance to the stored fp16 row
// of `row_id` (decoded, SRHT-rotated and projected exactly like encodeNewNodeMultiTier encodes its SQ4U record).
// Only ids < limit are visited: batch-mates and the node itself have no in-edges yet. Seed: the upper hierarchy's
// greedy descent when present, else every live global entry point.
// ---------------------------------------------------------------------------
bool ArcFlareIndex::sq4uInsertCandidates(uint32_t row_id, uint32_t limit, int ef, std::vector<uint32_t>& out) const {
    if (raw_flat_.size() < (static_cast<size_t>(row_id) + 1) * static_cast<size_t>(prop_.dimension)) {
        out.clear();
        return false;
    }
    return sq4uInsertCandidatesRow(raw_flat_.data() + static_cast<size_t>(row_id) * prop_.dimension, limit, ef, out);
}

template <class AliveFn, class PrefetchRowFn, class Dist1Fn, class DistNFn, class PrefetchAdjFn, class ExpandFn>
bool ArcFlareIndex::sq4uInsertCandidatesImpl(const HnswUpper* upper, const uint16_t* h, uint32_t limit, int ef,
                                             AliveFn&& alive, PrefetchRowFn&& prefetch_row, Dist1Fn&& d1, DistNFn&& dN,
                                             PrefetchAdjFn&& prefetch_adj, ExpandFn&& expand,
                                             std::vector<uint32_t>& out, std::vector<float>* out_dists) const {
    thread_local std::vector<int8_t, AlignedAlloc<int8_t, 64>> qbuf;
    int32_t qq2 = 0;
    prepareSq4uQueryFp16(h, qbuf, qq2);
    const int8_t* qperm = qbuf.data();

    using Entry = std::pair<float, uint32_t>;
    struct Scratch {
        std::vector<Entry> cand, res;
        TlsVisitedState vis;
        std::vector<uint32_t> ids;
        std::vector<float> dist;
    };
    thread_local Scratch tls;
    ScopedVisitedBitset visited(tls.vis, limit);
    const size_t stride = static_cast<size_t>(sq4u_stride_);
    const int pf_cl = static_cast<int>(std::min<size_t>(4, (stride + 63) / 64));

    auto& cand = tls.cand;
    auto& res = tls.res;
    cand.clear();
    res.clear();
    auto seed = [&](uint32_t id, float d) {
        if (visited.test_and_set(id)) return;
        cand.push_back({d, id});
        std::push_heap(cand.begin(), cand.end(), std::greater<Entry>{});
        res.push_back({d, id});
        std::push_heap(res.begin(), res.end());
    };
    auto d1_q = [&](uint32_t id) { return d1(id, qperm, qq2); };
    auto dN_q = [&](const uint32_t* ids, int cnt, float* o) { dN(ids, cnt, qperm, qq2, o); };
    auto pf_q = [&](uint32_t id) { prefetch_row(id, pf_cl); };

    bool seeded = false;
    if (upper != nullptr && !upper->empty()) {
        const auto r = upper->descendBatch(d1_q, dN_q, pf_q, alive);
        if (r.id != HnswUpper::kNone) {
            seed(r.id, r.dist);
            seeded = true;
        }
    }
    if (!seeded) {
        for (uint32_t ep : entry_points_)
            if (alive(ep)) seed(ep, d1_q(ep));
        if (cand.empty()) return false;
    }

    runColdBestFirstBeam(
        static_cast<size_t>(ef), cand, res, tls.ids, tls.dist, prefetch_adj,
        [&](uint32_t x, std::vector<uint32_t>& out_ids) {
            auto try_add = [&](uint32_t u) {
                if (alive(u) && !visited.test_and_set(u)) out_ids.push_back(u);
            };
            expand(x, try_add);
        },
        [&](const uint32_t* ids, int cnt, float* out_d) {
            for (int i = 0; i < cnt; ++i) pf_q(ids[i]);
            dN_q(ids, cnt, out_d);
        });
    out.reserve(res.size());
    if (out_dists) out_dists->reserve(res.size());
    for (const auto& e : res) {
        out.push_back(e.second);
        if (out_dists) out_dists->push_back(e.first);
    }
    return true;
}

bool ArcFlareIndex::sq4uInsertCandidatesRow(const uint16_t* h, uint32_t limit, int ef, std::vector<uint32_t>& out,
                                            std::vector<float>* out_dists) const {
    out.clear();
    if (out_dists) out_dists->clear();
    // SQ4U ranks by L2 in the rotated space; raw inner-product indexes are not ordered by it (the query path disables
    // SQ4U for them too).
    if (ef <= 0 || limit == 0 || !has_multi_tier_ || srht_ == nullptr || !hasSQ4U() || is_inner_product_) return false;
    const size_t stride = static_cast<size_t>(sq4u_stride_);
    if (sq4u_rec_.size() < static_cast<size_t>(limit) * stride) return false;

    return sq4uInsertCandidatesImpl(
        hasHnswUpper() ? &hnsw_upper_ : nullptr, h, limit, ef,
        [&](uint32_t id) { return id < limit && !graph_->isTombstone(id); },
        [&](uint32_t id, int pf_cl) {
            const uint8_t* p = sq4uAt(id);
            for (int cl = 0; cl < pf_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
        },
        [&](uint32_t id, const int8_t* qp, int32_t qq2) { return sq4uDist1(id, qp, qq2); },
        [&](const uint32_t* ids, int cnt, const int8_t* qp, int32_t qq2, float* o) { sq4uDistN(ids, cnt, qp, qq2, o); },
        [&](uint32_t next_id) { graph_->prefetchAdjacency(next_id); },
        [&](uint32_t x, auto& try_add) {
            graph_->prefetchOverflowData(x);
            const auto nb = graph_->getNeighbors(x);
            for (size_t i = 0; i < nb.size(); ++i) try_add(nb[i]);
            if (graph_->hasAnyOverflow()) {
                const auto ov = graph_->getOverflow(x);
                for (size_t i = 0; i < ov.size(); ++i) try_add(ov[i]);
            }
        },
        out, out_dists);
}

// ---------------------------------------------------------------------------
// addBatchBacklinks: appends reverse overflow edges for insertBatch.
// Every overflow row receives its new ids in increasing batch order. Rows are independent, so with several threads
// the pairs are binned by owner thread (chunks of i in thread order, so each owner sees its rows' ids in increasing
// order) and every thread appends to the rows it owns. Exclusive lock held by the caller.
// ---------------------------------------------------------------------------
void ArcFlareIndex::reserveRaw(size_t n_vectors) {
    if (!graph_ || n_vectors == 0) return;
    std::unique_lock<std::shared_mutex> lock = graph_->lockExclusive();
    const size_t D = static_cast<size_t>(prop_.dimension);
    if (D == 0 || n_vectors > raw_flat_.max_size() / D) return;
    const size_t need = n_vectors * D;
    if (raw_flat_.capacity() < need) {
        raw_flat_.reserve(need);
    }
}

void ArcFlareIndex::addBatchBacklinks(uint32_t base_id, const std::vector<std::vector<uint32_t>>& adj, int n_threads) {
    const int n = static_cast<int>(adj.size());
    // Cap overflow backlinks per node to prevent runaway hub fan-out on clustered batches.
    // SQ4U fast-dynamic paths use a tighter bound; non-SQ4U keeps extra headroom for full backlink coverage.
    const size_t max_ov = (prop_.max_edges > 0) ? (hasSQ4U() ? static_cast<size_t>(std::max(prop_.max_edges * 4, 128))
                                                             : static_cast<size_t>(std::max(prop_.max_edges * 16, 512)))
                                                : 512u;
    size_t total = 0;
    for (const auto& a : adj) total += a.size();
    int P = n_threads;
#ifdef _OPENMP
    if (P <= 0) P = omp_get_max_threads();
#endif
    if (P <= 1 || total < 4096) {
        for (int i = 0; i < n; ++i)
            for (uint32_t nbr : adj[static_cast<size_t>(i)]) {
                if (graph_->getOverflow(nbr).size() < max_ov)
                    graph_->addOverflowEdge(nbr, base_id + static_cast<uint32_t>(i));
            }
        return;
    }
    graph_->reserveOverflowRows();
    using Pair = std::pair<uint32_t, uint32_t>; // (target row, new node id)
    auto owner = [P](uint32_t target) { return static_cast<int>((target >> 4) % static_cast<uint32_t>(P)); };
    std::vector<std::vector<std::vector<Pair>>> bins(static_cast<size_t>(P),
                                                     std::vector<std::vector<Pair>>(static_cast<size_t>(P)));
#ifdef _OPENMP
#pragma omp parallel for num_threads(P) schedule(static, 1)
#endif
    for (int t = 0; t < P; ++t) {
        auto& mine = bins[static_cast<size_t>(t)];
        for (int i = static_cast<int>(static_cast<int64_t>(n) * t / P);
             i < static_cast<int>(static_cast<int64_t>(n) * (t + 1) / P); ++i)
            for (uint32_t nbr : adj[static_cast<size_t>(i)])
                mine[static_cast<size_t>(owner(nbr))].push_back({nbr, base_id + static_cast<uint32_t>(i)});
    }
    size_t newly_nonempty = 0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(P) schedule(static, 1) reduction(+ : newly_nonempty)
#endif
    for (int o = 0; o < P; ++o)
        for (int t = 0; t < P; ++t)
            for (const Pair& pr : bins[static_cast<size_t>(t)][static_cast<size_t>(o)]) {
                auto& row = graph_->overflowRowRaw(pr.first);
                if (row.size() >= max_ov) continue;
                if (row.empty()) ++newly_nonempty;
                row.push_back(pr.second);
            }
    graph_->addOverflowNonEmpty(newly_nonempty);
}

// ---------------------------------------------------------------------------
// insertBatch
// ---------------------------------------------------------------------------
void ArcFlareIndex::insertBatch(const float* flat, int n, int n_threads) {
#ifndef _OPENMP
    (void)n_threads;
#endif
    if (n <= 0) return;
    const bool keep_rpq_deferred = fast_dynamic_ && hasSQ4U();
    if (rpq_deferred_ && !keep_rpq_deferred) ensureRpqLoaded();
    SmallNRepair smalln_repair_(*this, n, n_threads); // src/SmallN.cpp: exact graph rebuild after a small-N batch
    const int D = prop_.dimension;
    // Encode output must hold ceil(D/64)*2 words; when D is not a multiple of 64,
    // SignQuantizer::encode iterates to dim_ and writes beyond words*2, so we
    // allocate the rounded-up count to avoid heap corruption in parallel contexts.
    const int bq_words = (D + 63) / 64;

    // Bootstrap: when the index is empty, insert the first BOOT vectors sequentially
    // so they form a navigable subgraph. Without this, the first batch gets 0 edges
    // (no pre-existing nodes to link to) and all subsequent beam searches dead-end at
    // entry_points_ that have no outgoing edges, producing a disconnected graph.
    if (graph_->size() == 0 && prop_.max_edges > 0) {
        const int BOOT = std::min(n, 2000);
        for (int i = 0; i < BOOT; ++i) {
            std::vector<float> v(flat + static_cast<size_t>(i) * D, flat + static_cast<size_t>(i + 1) * D);
            insert(v);
        }
        flat += static_cast<size_t>(BOOT) * D;
        n -= BOOT;
        if (n <= 0) return;
    }

    // Encode all vectors in parallel (no lock; SignQuantizer::encode uses thread_local scratch).
    const bool need_bq = (graph_->words() > 0);
    const size_t bq_stride = static_cast<size_t>(bq_words) * 2;
    std::vector<uint64_t> bq_bufs;
    if (need_bq) {
        bq_bufs.assign(static_cast<size_t>(n) * bq_stride, 0u);
#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            bq_.encode(flat + static_cast<size_t>(i) * D, bq_bufs.data() + static_cast<size_t>(i) * bq_stride);
        }
    }

    // Compute fp16 rows once and reuse across multi-tier encoding, node allocation, and neighbor search.
    const bool unit_rows = isAngularMetric(prop_.metric);
    auto make_row = [&](int i, uint16_t* out) {
        encode_fp16_row(flat + static_cast<size_t>(i) * D, D, unit_rows, out);
    };

    std::vector<uint16_t> batch_rows(static_cast<size_t>(n) * static_cast<size_t>(D));
    int all_u8_int = (!unit_rows && !is_inner_product_ && has_raw_u8_ && raw_flat_.empty()) ? 1 : 0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) schedule(static) reduction(&& : all_u8_int)
#endif
    for (int i = 0; i < n; ++i) {
        make_row(i, batch_rows.data() + static_cast<size_t>(i) * D);
        if (all_u8_int && !isIntegerU8Vec(flat + static_cast<size_t>(i) * D, D)) all_u8_int = 0;
    }

    // Precompute multi-tier encodings in parallel under shared lock; discarded if struct_epoch_ changes before commit.
    const bool skip_legacy_rpq_p1b = fast_dynamic_ && rpq_deferred_ && hasSQ4U();
    std::vector<uint32_t> enc_cids;
    std::vector<uint8_t> enc_sq4u;
    std::vector<uint8_t> enc_rpq;
    std::vector<float> enc_rpq_nsq;
    int all_enc_valid = 0;
    uint64_t enc_epoch = 0;
    size_t enc_sq4u_stride = 0;
    int enc_rpq_m = 0;
    bool enc_has_rpq = false;
    bool enc_has_sq4u = false;
    {
        std::shared_lock<std::shared_mutex> slock(graph_->mutex());
        if (has_multi_tier_ && srht_ != nullptr && (kmeans_ != nullptr || (fast_dynamic_ && hasSQ4U()))) {
            enc_epoch = struct_epoch_;
            enc_cids.resize(static_cast<size_t>(n), 0u);
            enc_has_sq4u = has_sq4u_ && sq4u_stride_ > 0;
            enc_sq4u_stride = enc_has_sq4u ? static_cast<size_t>(sq4u_stride_) : 0;
            if (enc_has_sq4u) enc_sq4u.resize(static_cast<size_t>(n) * enc_sq4u_stride, uint8_t(0));
            enc_has_rpq = has_routing_pq_ && !skip_legacy_rpq_p1b;
            enc_rpq_m = enc_has_rpq ? routingPQM() : 0;
            if (enc_has_rpq) {
                enc_rpq.resize(static_cast<size_t>(n) * static_cast<size_t>(enc_rpq_m), uint8_t(0));
                enc_rpq_nsq.resize(static_cast<size_t>(n), 0.0f);
            }
            all_enc_valid = 1;
#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) schedule(static) reduction(&& : all_enc_valid)
#endif
            for (int i = 0; i < n; ++i) {
                thread_local NodeEncoding tls_enc;
                prepareNodeEncoding(batch_rows.data() + static_cast<size_t>(i) * D, tls_enc);
                if (!tls_enc.valid) {
                    all_enc_valid = 0;
                    continue;
                }
                enc_cids[static_cast<size_t>(i)] = tls_enc.cid;
                if (enc_has_sq4u && tls_enc.has_sq4u) {
                    std::memcpy(enc_sq4u.data() + static_cast<size_t>(i) * enc_sq4u_stride, tls_enc.sq4u.data(),
                                enc_sq4u_stride);
                }
                if (enc_has_rpq && tls_enc.has_rpq) {
                    std::memcpy(enc_rpq.data() + static_cast<size_t>(i) * static_cast<size_t>(enc_rpq_m),
                                tls_enc.rpq.data(), static_cast<size_t>(enc_rpq_m));
                    enc_rpq_nsq[static_cast<size_t>(i)] = tls_enc.rpq_nsq;
                }
            }
        }
    }

    // Allocate node IDs and append fp16 / multi-tier stores under a brief exclusive lock.
    uint32_t base_id;
    {
        std::unique_lock<std::shared_mutex> lock = graph_->lockExclusive();
        const bool stay_u8_only = (all_u8_int != 0) && raw_flat_.empty() && has_raw_u8_;
        if (!stay_u8_only) ensureRawFp16();
        base_id = static_cast<uint32_t>(graph_->size());
        if (!stay_u8_only) {
            // Geometric growth (see insert()): avoid exact-fit capacity that would
            // force an O(N) realloc on the next insert call.
            if (raw_flat_.capacity() < raw_flat_.size() + static_cast<size_t>(n) * D)
                raw_flat_.reserve(
                    std::max(raw_flat_.size() + static_cast<size_t>(n) * D, raw_flat_.size() + raw_flat_.size() / 2));
        }
        const bool use_encs = (all_enc_valid != 0) && enc_epoch == struct_epoch_;
        const bool has_bq_words = (graph_->words() > 0);
        const size_t final_n = static_cast<size_t>(base_id) + static_cast<size_t>(n);
        if (has_multi_tier_) {
            if (has_routing_pq_) {
                const size_t needed_rpq = final_n * static_cast<size_t>(routingPQM());
                if (routing_pq_codes_.capacity() < needed_rpq) {
                    routing_pq_codes_.reserve(std::max(needed_rpq, routing_pq_codes_.capacity() * 2));
                }
                if (routing_pq_norm_sq_.capacity() < final_n) {
                    routing_pq_norm_sq_.reserve(std::max(final_n, routing_pq_norm_sq_.capacity() * 2));
                }
            }
            if (has_sq4u_ && sq4u_stride_ > 0) {
                const size_t needed_sq4u = final_n * static_cast<size_t>(sq4u_stride_);
                if (sq4u_rec_.capacity() < needed_sq4u) {
                    sq4u_rec_.reserve(std::max(needed_sq4u, sq4u_rec_.capacity() * 2));
                }
            }
        }
        for (int i = 0; i < n; ++i) {
            graph_->addNode(has_bq_words ? (bq_bufs.data() + static_cast<size_t>(i) * bq_stride) : nullptr);
        }
        if (!stay_u8_only) {
            raw_flat_.insert(raw_flat_.end(), batch_rows.begin(), batch_rows.end());
        }
        if (has_multi_tier_) {
            if (use_encs) {
                if (!id_to_external_.empty() && id_to_external_.size() < final_n) {
                    const size_t old_sz = id_to_external_.size();
                    id_to_external_.resize(final_n);
                    for (size_t k = old_sz; k < final_n; ++k) id_to_external_[k] = static_cast<uint32_t>(k);
                }
                if (has_routing_pq_) {
                    const size_t rpq_m = static_cast<size_t>(routingPQM());
                    const size_t needed_rpq = final_n * rpq_m;
                    if (routing_pq_codes_.size() < needed_rpq) routing_pq_codes_.resize(needed_rpq, uint8_t(0));
                    if (routing_pq_norm_sq_.size() < final_n) routing_pq_norm_sq_.resize(final_n, 0.f);
                    if (enc_has_rpq && static_cast<size_t>(enc_rpq_m) == rpq_m) {
                        std::memcpy(routing_pq_codes_.data() + static_cast<size_t>(base_id) * rpq_m, enc_rpq.data(),
                                    static_cast<size_t>(n) * rpq_m);
                        std::memcpy(routing_pq_norm_sq_.data() + base_id, enc_rpq_nsq.data(),
                                    static_cast<size_t>(n) * sizeof(float));
                    }
                }
                if (has_sq4u_ && sq4u_stride_ > 0) {
                    const size_t stride = static_cast<size_t>(sq4u_stride_);
                    const size_t needed_sq4u = final_n * stride;
                    if (sq4u_rec_.size() < needed_sq4u) sq4u_rec_.resize(needed_sq4u, uint8_t(0));
                    if (enc_has_sq4u && enc_sq4u_stride == stride) {
                        std::memcpy(sq4u_rec_.data() + static_cast<size_t>(base_id) * stride, enc_sq4u.data(),
                                    static_cast<size_t>(n) * stride);
                    }
                }
                if (graph_->hasCids()) {
                    for (int i = 0; i < n; ++i)
                        graph_->setCentroidId(base_id + static_cast<uint32_t>(i), enc_cids[static_cast<size_t>(i)]);
                }
                if (!(fast_dynamic_ && rpq_deferred_ && hasSQ4U())) {
                    for (int i = 0; i < n; ++i) {
                        const uint32_t cid = graph_->hasCids() ? enc_cids[static_cast<size_t>(i)] : 0u;
                        extendClusterTables(base_id + static_cast<uint32_t>(i), cid);
                    }
                }
            } else {
                for (int i = 0; i < n; ++i) {
                    encodeNewNodeMultiTier(base_id + static_cast<uint32_t>(i));
                }
            }
            scan_blocks32_once_ = std::make_unique<std::once_flag>();
            freeVecMem(scan_flat_blocks32_);
            scan_flat_off32_.clear();
            scan_flat_n32_.clear();
            sq4u_nbr_once_ = std::make_unique<std::once_flag>();
            freeVecMem(sq4u_nbr_blocks_);
        }
        if (stay_u8_only) {
            appendRawU8FromFloat(base_id, static_cast<size_t>(n), flat);
            appendRawPerDimU8FromFloat(base_id, static_cast<size_t>(n), flat);
        } else {
            appendRawU8(base_id, static_cast<size_t>(n));
            appendRawPerDimU8(base_id, static_cast<size_t>(n));
        }
        extendExternalIdentity(id_to_external_, graph_->size(), next_external_id_);
        if (!id_to_external_.empty() && ext_to_internal_mtx_) {
            std::lock_guard<std::mutex> g(*ext_to_internal_mtx_);
            ext_to_internal_.clear();
        }
        graph_->finalizeCSR();
        if (entry_points_.empty() && graph_->size() > 0)
            entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);
        else if (base_id > 0 && base_id % 65536 < static_cast<uint32_t>(n))
            entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);
    }

    // Upper-layer maintenance must run after level-0 edges are committed so descended searches have out-edges.
    auto maintain_upper = [&]() {
        std::unique_lock<std::shared_mutex> lk = graph_->lockExclusive();
        maintainUpperInsert(base_id, static_cast<uint32_t>(n));
    };
    if (base_id == 0 && n <= 1) {
        maintain_upper();
        return;
    } // first node has no neighbors
    if (prop_.max_edges <= 0) {
        maintain_upper();
        return;
    } // vector-only ingest (for HNSW graft or ScanTier-only)

    // Process large inserts in internal micro-waves so later waves of a clustered batch
    // can link against earlier waves of the same cluster instead of only pre-existing clusters.
    constexpr int kInsertWave = 4096;
    constexpr int kPhase3Chunk = 32;
    for (int w_off = 0; w_off < n; w_off += kInsertWave) {
        const int wave_n = std::min(kInsertWave, n - w_off);
        const uint32_t wave_base = base_id + static_cast<uint32_t>(w_off);
        std::vector<std::vector<uint32_t>> wave_adj(static_cast<size_t>(wave_n));
        const int n_chunks = (wave_n + kPhase3Chunk - 1) / kPhase3Chunk;
#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1)
#endif
        for (int ch = 0; ch < n_chunks; ++ch) {
            const int i_begin = ch * kPhase3Chunk;
            const int i_end = std::min(wave_n, i_begin + kPhase3Chunk);
            graph_->yieldToWriters();
            std::shared_lock<std::shared_mutex> lock(graph_->mutex());
            thread_local std::vector<uint32_t> cand_ids;
            thread_local std::vector<float> cand_dists;
            thread_local std::vector<std::pair<uint32_t, float>> cands;
            for (int i = i_begin; i < i_end; ++i) {
                const uint32_t new_id = wave_base + static_cast<uint32_t>(i);
                if (new_id == 0) continue; // very first node ever has no neighbors

                const int g_idx = w_off + i;
                // Limit k to already-committed nodes (0..wave_base-1); intra-wave mates lack edges.
                int k = std::min(prop_.max_edges * 2, static_cast<int>(std::max<uint32_t>(1u, wave_base)));
                const bool has_bq = (graph_->words() > 0);
                const bool use_fast_sq4u = (fast_dynamic_ || !has_bq) && hasSQ4U() &&
                                           sq4u_rec_.size() >= (static_cast<size_t>(base_id) + static_cast<size_t>(n)) *
                                                                   static_cast<size_t>(sq4u_stride_) &&
                                           !is_inner_product_;
                const bool use_sq4u_cands = hasSQ4U() && (use_fast_sq4u || insert_sq4u_cand_);
                const int ef_cand = insert_sq4u_ef_ > 0
                                        ? insert_sq4u_ef_
                                        : (use_fast_sq4u ? std::max(prop_.max_edges, 48) : prop_.max_edges);
                const uint16_t* row_ptr = batch_rows.data() + static_cast<size_t>(g_idx) * D;
                cand_ids.clear();
                cand_dists.clear();
                const bool got_sq4u = use_sq4u_cands && sq4uInsertCandidatesRow(row_ptr, wave_base, ef_cand, cand_ids,
                                                                                use_fast_sq4u ? &cand_dists : nullptr);
                if (!got_sq4u) {
                    if (has_bq) {
                        cand_ids = searcher_.route(bq_bufs.data() + static_cast<size_t>(g_idx) * bq_stride, k, *graph_,
                                                   entry_points_);
                    } else {
                        const uint32_t lim = std::min<uint32_t>(wave_base, static_cast<uint32_t>(k));
                        for (uint32_t ep : entry_points_)
                            if (ep < wave_base) cand_ids.push_back(ep);
                        for (uint32_t u = 0; u < lim && cand_ids.size() < lim; ++u)
                            if (!graph_->isTombstone(u)) cand_ids.push_back(u);
                    }
                }

                cands.clear();
                cands.reserve(cand_ids.size());
                const bool use_pre_dists = got_sq4u && use_fast_sq4u && cand_dists.size() == cand_ids.size();
                for (size_t ci = 0; ci < cand_ids.size(); ++ci) {
                    const uint32_t cid = cand_ids[ci];
                    if (cid == new_id || cid >= wave_base) continue; // skip self + intra-wave mates
                    float d = use_pre_dists
                                  ? cand_dists[ci]
                                  : (use_fast_sq4u
                                         ? sq4u::rec_l2_sq(sq4uAt(new_id), sq4uAt(cid), sq4u_stride_, sq4u_step_)
                                         : (has_bq ? signDist(bq_bufs.data() + static_cast<size_t>(g_idx) * bq_stride,
                                                              graph_->getNodeSign(cid), bq_words, D)
                                                   : rawDistRowNode(row_ptr, cid)));
                    cands.push_back({cid, d});
                }
                std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.second < b.second; });

                auto dist_fn = [&](uint32_t v, uint32_t u) -> float {
                    if (use_fast_sq4u) return sq4u::rec_l2_sq(sq4uAt(v), sq4uAt(u), sq4u_stride_, sq4u_step_);
                    return has_bq ? signDist(graph_->getNodeSign(v), graph_->getNodeSign(u), bq_words, D)
                                  : rawDistNodes(v, u);
                };
                {
                    auto pruned = pruner_.prune(cands, bq_.tau(), dist_fn);
                    if (static_cast<int>(pruned.size()) > prop_.max_edges)
                        pruned.resize(static_cast<size_t>(prop_.max_edges));
                    wave_adj[static_cast<size_t>(i)] = std::move(pruned);
                }
            }
        }

        // Commit wave forward edges and capped reverse overflow backlinks under exclusive lock.
        {
            std::unique_lock<std::shared_mutex> lock = graph_->lockExclusive();
            graph_->appendBatchEdges(wave_base, wave_adj);
            addBatchBacklinks(wave_base, wave_adj, n_threads);
            if (w_off + wave_n >= n) {
                if (hasSQ4U()) {
                    sq4u_nbr_once_ = std::make_unique<std::once_flag>();
                    freeVecMem(sq4u_nbr_blocks_);
                }
                entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);
            } else if (entry_points_.empty() || (wave_base % 65536u) < static_cast<uint32_t>(wave_n)) {
                entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);
            }
            maintainUpperInsert(wave_base, static_cast<uint32_t>(wave_n));
        }
    }
}

// ---------------------------------------------------------------------------
// remove
// ---------------------------------------------------------------------------
void ArcFlareIndex::remove(uint32_t id) {
    if (!graph_) return;
    if (graph_->hasPagedAdj()) {
        removePaged(id);
        return;
    }
    std::unique_lock<std::shared_mutex> lock = graph_->lockExclusive();
    const bool was_dead = id < graph_->size() && graph_->isTombstone(id);
    graph_->removeNode(id);
    if (!was_dead) {
        maintainUpperRemove(id);
        repairEntryPointsOnRemove(
            id,
            [&](uint32_t removed) -> uint32_t {
                if (removed < graph_->size()) {
                    for (uint32_t u : graph_->getNeighbors(removed)) {
                        if (u < graph_->size() && !graph_->isTombstone(u)) return u;
                    }
                    if (graph_->hasAnyOverflow()) {
                        for (uint32_t u : graph_->getOverflow(removed)) {
                            if (u < graph_->size() && !graph_->isTombstone(u)) return u;
                        }
                    }
                }
                return UINT32_MAX;
            },
            [&](uint32_t cand) { return graph_->isTombstone(cand); });
    }
}

uint32_t ArcFlareIndex::externalIdOf(uint32_t internal_id) const {
    if (!graph_) return internal_id;
    std::shared_lock<std::shared_mutex> lock(graph_->mutex());
    return (!id_to_external_.empty() && internal_id < id_to_external_.size()) ? id_to_external_[internal_id]
                                                                              : internal_id;
}

bool ArcFlareIndex::removeByExternalId(uint32_t ext_id) {
    if (!graph_) return false;
    if (graph_->hasPagedAdj()) {
        std::unique_lock<std::shared_mutex> lock = graph_->lockExclusive();
        removePaged(ext_id);
        return true;
    }
    std::unique_lock<std::shared_mutex> lock = graph_->lockExclusive();
    uint32_t iid = ext_id;
    if (!id_to_external_.empty()) {
        ensureExtToInternal();
        if (ext_id >= ext_to_internal_.size()) return false;
        iid = ext_to_internal_[ext_id];
        if (iid == UINT32_MAX) return false;
    }
    if (iid >= graph_->size() || graph_->isTombstone(iid)) return false;
    graph_->removeNode(iid);
    if (!id_to_external_.empty() && ext_to_internal_mtx_) {
        std::lock_guard<std::mutex> g(*ext_to_internal_mtx_);
        if (ext_id < ext_to_internal_.size()) ext_to_internal_[ext_id] = UINT32_MAX;
    }
    maintainUpperRemove(iid);
    repairEntryPointsOnRemove(
        iid,
        [&](uint32_t removed) -> uint32_t {
            if (removed < graph_->size()) {
                for (uint32_t u : graph_->getNeighbors(removed)) {
                    if (u < graph_->size() && !graph_->isTombstone(u)) return u;
                }
                if (graph_->hasAnyOverflow()) {
                    for (uint32_t u : graph_->getOverflow(removed)) {
                        if (u < graph_->size() && !graph_->isTombstone(u)) return u;
                    }
                }
            }
            return UINT32_MAX;
        },
        [&](uint32_t cand) { return graph_->isTombstone(cand); });
    return true;
}

void ArcFlareIndex::maintainUpperInsert(uint32_t first_id, uint32_t count) {
    if (!hnsw_upper_.native || hnsw_upper_.empty()) return;
    const size_t D = static_cast<size_t>(prop_.dimension);
    const bool ang = prop_.metric == ArcFlare::MetricType::Angular || prop_.metric == ArcFlare::MetricType::Cosine;
    const bool use_sq4u =
        fast_dynamic_ && hasSQ4U() &&
        sq4u_rec_.size() >= (static_cast<size_t>(first_id) + count) * static_cast<size_t>(sq4u_stride_);
    const bool use_raw_u8 =
        raw_flat_.empty() && has_raw_u8_ && !ang && rawNodeCount() >= static_cast<size_t>(first_id) + count;
    const bool use_disk_raw = raw_flat_.empty() && disk_raw_store_ != nullptr &&
                              disk_raw_store_->size() >= static_cast<size_t>(first_id) + count;
    if (!use_sq4u && !use_raw_u8 && !use_disk_raw && raw_flat_.size() < (static_cast<size_t>(first_id) + count) * D)
        throw std::logic_error("maintainUpperInsert: raw_flat_ is shorter than the inserted node range");
    auto alive = [&](uint32_t id) { return !graph_->isTombstone(id); };
    bool changed = false;
    if (use_sq4u) {
        auto dist_sq4u = [&](uint32_t a, uint32_t b) {
            return sq4u::rec_l2_sq(sq4uAt(a), sq4uAt(b), sq4u_stride_, sq4u_step_);
        };
        for (uint32_t id = first_id; id < first_id + count; ++id) {
            const int L = HnswUpper::drawLevel(hnsw_upper_.np.seed, id, hnsw_upper_.np.M);
            if (L < 1) continue;
            if (!alive(id)) continue;
            if (ang && raw_flat_.size() >= (static_cast<size_t>(id) + 1) * D &&
                !upperRowEligible(raw_flat_.data(), prop_.dimension, ang, id))
                continue;
            hnsw_upper_.insertNode(id, L, dist_sq4u, alive);
            changed = true;
        }
    } else if (use_raw_u8 || use_disk_raw) {
        auto dist_u8 = [&](uint32_t a, uint32_t b) { return rawDistNodes(a, b); };
        for (uint32_t id = first_id; id < first_id + count; ++id) {
            const int L = HnswUpper::drawLevel(hnsw_upper_.np.seed, id, hnsw_upper_.np.M);
            if (L < 1 || !alive(id)) continue;
            hnsw_upper_.insertNode(id, L, dist_u8, alive);
            changed = true;
        }
    } else {
        UpperRawDist dist(raw_flat_.data(), prop_.dimension, ang);
        for (uint32_t id = first_id; id < first_id + count; ++id) {
            const int L = HnswUpper::drawLevel(hnsw_upper_.np.seed, id, hnsw_upper_.np.M);
            if (L < 1) continue; // non-promoted: no upper work
            if (!alive(id) || !upperRowEligible(raw_flat_.data(), prop_.dimension, ang, id)) continue;
            hnsw_upper_.insertNode(id, L, dist, alive);
            changed = true;
        }
    }
    if (!changed) return;
    // Patch the dense view and the per-uid SQ4U codes in place when they are built (the next search would otherwise
    // rebuild them from scratch).
    const size_t n_old = hnsw_upper_.hasDense() ? hnsw_upper_.dense().uid_to_gid.size() : 0;
    const size_t stride = static_cast<size_t>(sq4u_stride_);
    const bool codes_ok = !upper_sq4u_codes_.empty() && upper_sq4u_codes_.size() == n_old * stride && hasSQ4U() &&
                          sq4u_rec_.size() >= graph_->size() * stride && !graph_->hasTombstones();
    if (!hnsw_upper_.syncDense()) {
        invalidateUpperCaches();
        return;
    }
    const auto& u2g = hnsw_upper_.dense().uid_to_gid;
    if (codes_ok) {
        upper_sq4u_codes_.resize(u2g.size() * stride);
        for (size_t u = n_old; u < u2g.size(); ++u)
            std::memcpy(upper_sq4u_codes_.data() + u * stride, sq4uAt(u2g[u]), stride);
    } else {
        upper_sq4u_once_ = std::make_unique<std::once_flag>();
        freeVecMem(upper_sq4u_codes_);
    }
    upper_pdsq8_once_ = std::make_unique<std::once_flag>();
    freeVecMem(upper_pdsq8_codes_);
}

void ArcFlareIndex::maintainUpperRemove(uint32_t id) {
    if (!hnsw_upper_.isUpper(id)) return;
    if (!hnsw_upper_.native || raw_flat_.empty()) {
        upper_has_tombstones_ = true;
        return;
    }
    const bool ang = isAngularMetric(prop_.metric);
    UpperRawDist dist(raw_flat_.data(), prop_.dimension, ang);
    auto alive = [&](uint32_t x) { return !graph_->isTombstone(x); };
    hnsw_upper_.removeNode(id, dist, alive);
    invalidateUpperCaches();
}

// ---------------------------------------------------------------------------
// AF_INDEX_PER_NODE_STORES — the SINGLE registry of ArcFlareIndex per-node optional
// stores (everything except raw_flat_, which is structural and handled explicitly).
// Row = X(active_flag, container, stride_in_elems, name).
//
// AF_INDEX_PER_NODE_STORES (defined in IndexInternal.hpp) is the single registry of
// optional per-node stores, driving both applyNodeEncoding() invariant checks and
// rebuild()/reorderForLocality() compaction/permutation so they cannot fall out of sync.
//
// stride notes: routing_pq_codes_ uses routingPQM() (legacy indices may store
// routing_pq_m_==0 meaning "inherit m_pq_"); every stride is > 0 when its flag holds.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// encodeNewNodeMultiTier
//
// Encode a newly inserted node into multi-tier code structures.
// Called from insert() when has_multi_tier_ is true.
// ---------------------------------------------------------------------------
void ArcFlareIndex::encodeNewNodeMultiTier(uint32_t new_id) {
    // Precondition check
    if (!has_multi_tier_ || new_id >= graph_->size() || srht_ == nullptr || kmeans_ == nullptr) {
        return;
    }
    NodeEncoding enc;
    const uint16_t* row_ptr = !raw_flat_.empty() ? (raw_flat_.data() + static_cast<size_t>(new_id) * prop_.dimension)
                                                 : (disk_raw_store_ ? disk_raw_store_->rowPtr(new_id) : nullptr);
    if (!row_ptr) return;
    prepareNodeEncoding(row_ptr, enc);
    applyNodeEncoding(new_id, enc);
}

// Computes the multi-tier codes of one float/fp16 row from the trained (read-only here) quantizers; no per-node store
// is touched, so it can run under a shared lock, or outside the commit section of insert()/insertBatch(). Valid until
// the quantizers change (struct_epoch_).
__attribute__((noinline, cold)) void ArcFlareIndex::prepareNodeEncodingFloat(const float* v, NodeEncoding& enc) const {
    enc = NodeEncoding{};
    if (!has_multi_tier_ || srht_ == nullptr) return;
    if (kmeans_ == nullptr && !hasSQ4U()) return;

    const int D = prop_.dimension;
    float tmp_stack[1024];
    float xrot_stack[1024];
    std::vector<float> tmp_heap, xrot_heap;
    float* tmp = tmp_stack;
    float* xrot = xrot_stack;
    if (d_eff_ > 1024) {
        tmp_heap.assign(static_cast<size_t>(d_eff_), 0.f);
        xrot_heap.resize(static_cast<size_t>(d_eff_));
        tmp = tmp_heap.data();
        xrot = xrot_heap.data();
    } else {
        std::memset(tmp, 0, static_cast<size_t>(d_eff_) * sizeof(float));
    }
    std::memcpy(tmp, v, static_cast<size_t>(D) * sizeof(float));

    srht_->apply(tmp, xrot);

    const bool skip_legacy_rpq = fast_dynamic_ && rpq_deferred_ && hasSQ4U();
    if (!skip_legacy_rpq && kmeans_ != nullptr) {
        enc.cid = kmeans_->nearest_2level(xrot);
    }

    enc.has_rpq = has_routing_pq_ && !skip_legacy_rpq;
    if (enc.has_rpq) {
        float rpq_nsq = 0.f;
        const int rpq_m = routingPQM();
        const int D_sub_rpq = routingPQDSub();
        const float* rpq_src = xrot;
        struct RpqScratch {
            std::vector<float> raw_rpq_buf;
            std::vector<float> rpq_sub;
            std::vector<float> saq_sub;
        };
        thread_local RpqScratch tls_rpq;
        if (rpq_raw_space_) {
            const int rpq_dim = rpq_m * D_sub_rpq;
            tls_rpq.raw_rpq_buf.assign(static_cast<size_t>(rpq_dim), 0.f);
            for (int d = 0; d < std::min(D, rpq_dim); ++d) tls_rpq.raw_rpq_buf[d] = tmp[d];
            if (rpq_residual_ && !rpq_raw_centroids_.empty() &&
                static_cast<size_t>(enc.cid + 1) * rpq_dim <= rpq_raw_centroids_.size()) {
                const float* cc = rpq_raw_centroids_.data() + static_cast<size_t>(enc.cid) * rpq_dim;
                for (int d = 0; d < rpq_dim; ++d) tls_rpq.raw_rpq_buf[d] -= cc[d];
            }
            rpq_src = tls_rpq.raw_rpq_buf.data();
        }
        enc.rpq.resize(static_cast<size_t>(rpq_m));
        if (tls_rpq.rpq_sub.size() < static_cast<size_t>(D_sub_rpq))
            tls_rpq.rpq_sub.resize(static_cast<size_t>(D_sub_rpq));
        if (tls_rpq.saq_sub.size() < static_cast<size_t>(D_sub_rpq))
            tls_rpq.saq_sub.resize(static_cast<size_t>(D_sub_rpq));
        const bool use_bapq_saq = !rpq_raw_space_ && bapq_perm_.size() >= static_cast<size_t>(rpq_m) * D_sub_rpq &&
                                  saq_rots_.size() >= static_cast<size_t>(rpq_m) * D_sub_rpq * D_sub_rpq;
        const bool has_T = (routing_pq_codebook_T_.size() == static_cast<size_t>(rpq_m) * ROUTING_PQ_K * D_sub_rpq);
        static constexpr float kZeroNormSq[ROUTING_PQ_K] = {};
        for (int s = 0; s < rpq_m; ++s) {
            const float* cb = routing_pq_codebook_.data() + (size_t)s * ROUTING_PQ_K * D_sub_rpq;
            const float* sv = rpq_src + (size_t)s * D_sub_rpq;
            if (use_bapq_saq) {
                for (int k = 0; k < D_sub_rpq; ++k)
                    tls_rpq.rpq_sub[k] = rpq_src[bapq_perm_[static_cast<size_t>(s) * D_sub_rpq + k]];
                const float* R_T = saq_rots_.data() + static_cast<size_t>(s) * D_sub_rpq * D_sub_rpq;
                for (int j = 0; j < D_sub_rpq; ++j) {
                    float acc = 0.f;
                    for (int k = 0; k < D_sub_rpq; ++k)
                        acc += R_T[static_cast<size_t>(j) * D_sub_rpq + k] * tls_rpq.rpq_sub[k];
                    tls_rpq.saq_sub[j] = acc;
                }
                sv = tls_rpq.saq_sub.data();
            }
            float recon_nsq = 0.f;
            if (has_T) {
                const float* cbT_s = routing_pq_codebook_T_.data() + static_cast<size_t>(s) * D_sub_rpq * ROUTING_PQ_K;
                float dummy_nsq = 0.f;
                const uint8_t bc = gpq4_encode_sub_T(sv, cbT_s, kZeroNormSq, D_sub_rpq, dummy_nsq);
                const float* c_win = cb + static_cast<size_t>(bc) * D_sub_rpq;
                for (int d = 0; d < D_sub_rpq; ++d) recon_nsq += c_win[d] * c_win[d];
                enc.rpq[s] = bc;
            } else {
                enc.rpq[s] = gpq4_encode_sub(sv, cb, D_sub_rpq, recon_nsq);
            }
            rpq_nsq += recon_nsq;
        }
        enc.rpq_nsq = rpq_nsq;
    }

    // Encode SQ4U codes (when built)
    enc.has_sq4u = has_sq4u_ && sq4u_stride_ > 0;
    if (enc.has_sq4u) {
        enc.sq4u.assign(static_cast<size_t>(sq4u_stride_), uint8_t(0));
        const int sq_d = static_cast<int>(sq4u_lo_.size());
        if (has_sq4u_proj_ && sq4u_dim_ > 0 && sq4u_proj_mat_.size() == static_cast<size_t>(sq4u_dim_) * D) {
            alignas(64) float stack_proj[4096];
            std::vector<float> heap_proj;
            float* proj =
                (sq4u_dim_ <= 4096) ? stack_proj : (heap_proj.resize(static_cast<size_t>(sq4u_dim_)), heap_proj.data());
            sq4uProjectQuery(tmp, proj);
            sq4u::encode(proj, sq4u_lo_.data(), sq4u_step_, sq_d, enc.sq4u.data(), sq4u_stride_);
        } else {
            sq4u::encode(xrot, sq4u_lo_.data(), sq4u_step_, sq_d, enc.sq4u.data(), sq4u_stride_);
        }
    }
    enc.valid = true;
}

void ArcFlareIndex::prepareNodeEncoding(const uint16_t* h, NodeEncoding& enc) const {
    enc = NodeEncoding{};
    if (!has_multi_tier_ || srht_ == nullptr) return;
    if (kmeans_ == nullptr && !hasSQ4U()) return;

    const int D = prop_.dimension;
    float stack_tmp[4096];
    std::vector<float> heap_tmp;
    float* tmp = stack_tmp;
    if (D > 4096) {
        heap_tmp.resize(static_cast<size_t>(D));
        tmp = heap_tmp.data();
    }
    decode_fp16_row(h, tmp, D);
    prepareNodeEncodingFloat(tmp, enc);
}

// Stores a prepared encoding as node `new_id` (the last node; raw_flat_ already holds its row). Exclusive lock held.
void ArcFlareIndex::applyNodeEncoding(uint32_t new_id, const NodeEncoding& enc, bool invalidate_caches) {
    if (!enc.valid || new_id >= graph_->size()) return;
    const int D = prop_.dimension;
    const size_t idx = (size_t)new_id;

    // Extend per-node code arrays
    if (has_routing_pq_) {
        size_t needed_rpq = (idx + 1) * static_cast<size_t>(routingPQM());
        if (routing_pq_codes_.size() < needed_rpq) {
            routing_pq_codes_.resize(needed_rpq, uint8_t(0));
        }
        if (routing_pq_norm_sq_.size() <= idx) {
            routing_pq_norm_sq_.resize(idx + 1, 0.f);
        }
    }

    if (!id_to_external_.empty() && id_to_external_.size() <= idx) {
        id_to_external_.resize(idx + 1);
        id_to_external_[idx] = new_id;
    }

    // RoutingPQ codes
    if (has_routing_pq_) {
        const int rpq_m = routingPQM();
        std::copy(enc.rpq.begin(), enc.rpq.end(), routing_pq_codes_.begin() + static_cast<std::ptrdiff_t>(idx * rpq_m));
        routing_pq_norm_sq_[idx] = enc.rpq_nsq;
    }

    // Step 5: SQ4U codes (when built)
    if (has_sq4u_ && sq4u_stride_ > 0) {
        const size_t needed = (idx + 1) * (size_t)sq4u_stride_;
        if (sq4u_rec_.size() < needed) sq4u_rec_.resize(needed, uint8_t(0));
        std::copy(enc.sq4u.begin(), enc.sq4u.end(),
                  sq4u_rec_.begin() + static_cast<std::ptrdiff_t>(idx * (size_t)sq4u_stride_));
    }

    // Update node CID store if allocated
    if (graph_->hasCids()) {
        graph_->setCentroidId(new_id, enc.cid);
    }

    // Keep lazy per-node caches current; cluster tables and raw u8 grow in place while
    // edge-dependent neighbor/scan-block caches are invalidated.
    if (!(fast_dynamic_ && rpq_deferred_ && hasSQ4U())) {
        extendClusterTables(new_id, graph_->hasCids() ? enc.cid : 0u);
    }
    if (invalidate_caches) {
        scan_blocks32_once_ = std::make_unique<std::once_flag>();
        freeVecMem(scan_flat_blocks32_);
        scan_flat_off32_.clear();
        scan_flat_n32_.clear();
        sq4u_nbr_once_ = std::make_unique<std::once_flag>();
        freeVecMem(sq4u_nbr_blocks_);
    }

    // -----------------------------------------------------------------------
    // Centralized per-node store invariant across insert/remove/rebuild.
    // -----------------------------------------------------------------------
    {
        const size_t n = idx + 1;
        struct StoreInv {
            bool active;
            size_t size;
            size_t stride;
            const char* name;
        };
        const StoreInv stores[] = {{!raw_flat_.empty(), raw_flat_.size(), (size_t)D,
                                    "raw_flat_"}, // structural anchor (may be released when has_raw_u8_)
        // The rest are generated from the single AF_INDEX_PER_NODE_STORES registry,
        // so this check and rebuild()'s compaction can never fall out of sync.
#define AF_CHECK(active, cont, stride, name) {(active), (cont).size(), (stride), (name)},
                                   AF_INDEX_PER_NODE_STORES(AF_CHECK)
#undef AF_CHECK
        };
        for (const auto& s : stores) {
            if (s.active && s.size != n * s.stride) {
                fprintf(stderr,
                        "[ArcFlare][FATAL] per-node store '%s' not grown on insert: "
                        "size=%zu expected=%zu (new_id=%u, stride=%zu). A per-node store was "
                        "added without extending encodeNewNodeMultiTier()'s growth path; grow "
                        "it there and register it in AF_INDEX_PER_NODE_STORES.\n",
                        s.name, s.size, n * s.stride, new_id, s.stride);
                std::abort();
            }
        }
    }
}

template <class ReadDimFn> void ArcFlareIndex::appendRawU8Impl(size_t first, size_t count, ReadDimFn&& read_dim) {
    const size_t D = static_cast<size_t>(prop_.dimension);
    const size_t d_pad = static_cast<size_t>(raw_u8_dpad_);
    if (raw_u8_nsq_.size() < first || raw_s8_.size() < first * d_pad) {
        resetRawU8();
        return;
    }
    const size_t needed_s8 = (first + count) * d_pad;
    if (raw_s8_.size() < needed_s8) {
        if (raw_s8_.capacity() < needed_s8) raw_s8_.reserve(std::max(needed_s8, raw_s8_.size() + raw_s8_.size() / 2));
        raw_s8_.resize(needed_s8, int8_t(0));
    }
    if (raw_u8_nsq_.size() < first + count) {
        raw_u8_nsq_.resize(first + count);
    }
    const uint32_t* perm = raw_u8_perm_.size() == D ? raw_u8_perm_.data() : nullptr;
    int all_ok = 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(&& : all_ok) if (count >= 2048)
#endif
    for (size_t i = 0; i < count; ++i) {
        if (!all_ok) continue;
        int8_t* dst = raw_s8_.data() + (first + i) * d_pad;
        int32_t acc = 0;
        for (size_t d = 0; d < D; ++d) {
            const float v = read_dim(i, perm ? perm[d] : d);
            if (!(v >= 0.f && v <= 255.f) || v != std::floor(v)) {
                all_ok = 0;
                break;
            }
            const int iv = static_cast<int>(v);
            dst[d] = static_cast<int8_t>(iv - 128);
            acc += iv * iv;
        }
        if (all_ok) raw_u8_nsq_[first + i] = acc;
    }
    if (!all_ok) {
        resetRawU8();
        return;
    }
}

void ArcFlareIndex::appendRawU8(size_t first, size_t count) {
    if (!has_raw_u8_) return;
    const size_t D = static_cast<size_t>(prop_.dimension);
    if (raw_flat_.size() < (first + count) * D) {
        resetRawU8();
        return;
    }
    appendRawU8Impl(first, count,
                    [&](size_t i, size_t dim_idx) { return fp16_to_float(raw_flat_[(first + i) * D + dim_idx]); });
}

__attribute__((noinline, cold)) void ArcFlareIndex::appendRawU8FromFloat(size_t first, size_t count,
                                                                         const float* flat) {
    if (!has_raw_u8_) return;
    const size_t D = static_cast<size_t>(prop_.dimension);
    appendRawU8Impl(first, count, [&](size_t i, size_t dim_idx) { return flat[i * D + dim_idx]; });
}

template <class ReadDimFn> void ArcFlareIndex::appendRawPerDimU8Impl(size_t first, size_t count, ReadDimFn&& read_dim) {
    if (raw_pdsq8_dmain_ <= 0 || raw_pdsq8_codes_.empty()) return;
    const size_t d_main = static_cast<size_t>(raw_pdsq8_dmain_);
    const int d_active =
        (prop_.dimension > 64 && (prop_.dimension % 64) == 1) ? (prop_.dimension - 1) : prop_.dimension;
    if (raw_pdsq8_lo_.size() < d_main || raw_pdsq8_step_.size() < d_main || raw_pdsq8_codes_.size() < first * d_main) {
        resetRawPerDimU8();
        return;
    }
    const size_t needed_codes = (first + count) * d_main;
    if (raw_pdsq8_codes_.size() < needed_codes) {
        if (raw_pdsq8_codes_.capacity() < needed_codes) {
            raw_pdsq8_codes_.reserve(std::max(needed_codes, raw_pdsq8_codes_.size() + raw_pdsq8_codes_.size() / 2));
        }
        raw_pdsq8_codes_.resize(needed_codes, uint8_t(0));
    }
    if (raw_pdsq8_inv_step_.size() != static_cast<size_t>(d_active)) {
        raw_pdsq8_inv_step_.resize(static_cast<size_t>(d_active));
        for (int j = 0; j < d_active; ++j)
            raw_pdsq8_inv_step_[static_cast<size_t>(j)] = 1.0f / raw_pdsq8_step_[static_cast<size_t>(j)];
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 2048)
#endif
    for (size_t i = 0; i < count; ++i) {
        uint8_t* dst = raw_pdsq8_codes_.data() + (first + i) * d_main;
        for (int j = 0; j < d_active; ++j) {
            const int q = static_cast<int>(
                std::lround((read_dim(i, static_cast<size_t>(j)) - raw_pdsq8_lo_[static_cast<size_t>(j)]) *
                            raw_pdsq8_inv_step_[static_cast<size_t>(j)]));
            dst[j] = static_cast<uint8_t>(std::clamp(q, 0, 255));
        }
    }
}

__attribute__((noinline, cold)) void ArcFlareIndex::appendRawPerDimU8FromFloat(size_t first, size_t count,
                                                                               const float* flat) {
    const size_t Draw = static_cast<size_t>(prop_.dimension);
    appendRawPerDimU8Impl(first, count, [&](size_t i, size_t j) { return flat[i * Draw + j]; });
}

void ArcFlareIndex::appendRawPerDimU8(size_t first, size_t count) {
    if (raw_pdsq8_dmain_ <= 0 || raw_pdsq8_codes_.empty()) return;
    const size_t Draw = static_cast<size_t>(prop_.dimension);
    if (raw_flat_.size() < (first + count) * Draw) {
        resetRawPerDimU8();
        return;
    }
    appendRawPerDimU8Impl(first, count,
                          [&](size_t i, size_t j) { return fp16_to_float(raw_flat_[(first + i) * Draw + j]); });
}

float ArcFlareIndex::evalExactStoreDist(const float* q_ptr, uint32_t id, const uint16_t* raw_override) const noexcept {
    const int D = prop_.dimension;
    const bool ip = is_inner_product_ || prop_.metric == ArcFlare::MetricType::InnerProduct;
    const bool ang = !ip && (is_angular_ || isAngularMetric(prop_.metric));
    if (raw_override != nullptr) {
        return eval_fp16_metric(q_ptr, raw_override + static_cast<size_t>(id) * D, D, ang, ip);
    }
    if ((static_cast<size_t>(id) + 1) * static_cast<size_t>(D) <= raw_flat_.size()) {
        return eval_fp16_metric(q_ptr, raw_flat_.data() + static_cast<size_t>(id) * D, D, ang, ip);
    }
    if (has_raw_u8_ && static_cast<size_t>(id) < rawNodeCount()) {
        return evalRawS8Float(id, q_ptr);
    }
    if (disk_raw_store_ && static_cast<size_t>(id) < disk_raw_store_->size()) {
        const uint16_t* vp = disk_raw_store_->rowPtr(id);
        if (vp) return eval_fp16_metric(q_ptr, vp, D, ang, ip);
    }
    return std::numeric_limits<float>::max();
}

__attribute__((noinline, cold)) float ArcFlareIndex::rawDistRowNode(const uint16_t* row, uint32_t id) const {
    const int D = prop_.dimension;
    float stack_q[4096];
    std::vector<float> heap_q;
    float* q = stack_q;
    if (D > 4096) {
        heap_q.resize(static_cast<size_t>(D));
        q = heap_q.data();
    }
    decode_fp16_row(row, q, D);
    return evalExactStoreDist(q, id);
}

__attribute__((noinline, cold)) float ArcFlareIndex::rawDistNodes(uint32_t v, uint32_t u) const {
    const int D = prop_.dimension;
    if ((static_cast<size_t>(v) + 1) * static_cast<size_t>(D) <= raw_flat_.size() &&
        (static_cast<size_t>(u) + 1) * static_cast<size_t>(D) <= raw_flat_.size()) {
        return rawDistRowNode(raw_flat_.data() + static_cast<size_t>(v) * D, u);
    }
    if (has_raw_u8_ && static_cast<size_t>(v) < rawNodeCount() && static_cast<size_t>(u) < rawNodeCount()) {
        const int8_t* sv = raw_s8_.data() + static_cast<size_t>(v) * static_cast<size_t>(raw_u8_dpad_);
        const int8_t* su = raw_s8_.data() + static_cast<size_t>(u) * static_cast<size_t>(raw_u8_dpad_);
        return l2_sq_s8_s8(sv, su, D);
    }
    if (disk_raw_store_ && static_cast<size_t>(v) < disk_raw_store_->size() &&
        static_cast<size_t>(u) < disk_raw_store_->size()) {
        const uint16_t* vp = disk_raw_store_->rowPtr(v);
        if (vp) return rawDistRowNode(vp, u);
    }
    return std::numeric_limits<float>::max();
}

// ===========================================================================
// Paged Fixed-Slot Mutable Level-0 Adjacency + Lock-Free Seqlock/EBR
// ===========================================================================

void ArcFlareIndex::enablePagedDynamic(int max_deg) {
    if (!graph_) throw std::runtime_error("enablePagedDynamic: no graph");
    std::unique_lock<std::shared_mutex> lock = graph_->lockExclusive();
    if (!paged_state_) paged_state_ = std::make_unique<PagedDynState>();
    auto& ps = *paged_state_;
    fast_dynamic_ = true;
    const int deg = max_deg > 0 ? max_deg : (prop_.max_edges > 0 ? prop_.max_edges : 64);
    graph_->enablePagedAdj(deg);
    const size_t N = graph_->size();
    const size_t cap_n = std::max<size_t>(N * 2, N + 65536);
    const size_t D = static_cast<size_t>(prop_.dimension);
    if (!raw_flat_.empty() && raw_flat_.capacity() < cap_n * D) raw_flat_.reserve(cap_n * D);
    if (has_raw_u8_ && raw_u8_dpad_ > 0 && raw_s8_.capacity() < cap_n * static_cast<size_t>(raw_u8_dpad_)) {
        raw_s8_.reserve(cap_n * static_cast<size_t>(raw_u8_dpad_));
        raw_u8_nsq_.reserve(cap_n);
    }
    if (hasSQ4U() && sq4u_stride_ > 0 && sq4u_rec_.capacity() < cap_n * static_cast<size_t>(sq4u_stride_)) {
        sq4u_rec_.reserve(cap_n * static_cast<size_t>(sq4u_stride_));
    }
    ps.node_count.store(static_cast<uint32_t>(N), std::memory_order_release);
    ps.sq4u_ptr.store(hasSQ4U() ? sq4u_rec_.data() : nullptr, std::memory_order_release);
    ps.raw_ptr.store(!raw_flat_.empty() ? raw_flat_.data() : nullptr, std::memory_order_release);
}

void ArcFlareIndex::enableSlotReuse(bool on) {
    if (!paged_state_) paged_state_ = std::make_unique<PagedDynState>();
    auto& ps = *paged_state_;
    std::lock_guard<std::mutex> wlk(ps.write_mtx);
    ps.slot_reuse = on;
    if (!on || !graph_) return;
    const size_t N = graph_->size();
    if (ps.slot_to_ext.size() != N) {
        ps.slot_to_ext.resize(N);
        ps.ext_to_slot.clear();
        ps.ext_to_slot.reserve(N);
        uint32_t max_ext = 0;
        for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i) {
            const uint32_t ext = (i < id_to_external_.size()) ? id_to_external_[i] : i;
            ps.slot_to_ext[i] = ext;
            if (!graph_->isTombstone(i)) ps.ext_to_slot[ext] = i;
            if (ext >= max_ext) max_ext = ext + 1;
        }
        ps.next_ext_id = max_ext;
        ps.slot_to_ext_ptr.store(ps.slot_to_ext.data(), std::memory_order_release);
    }
}

void ArcFlareIndex::pagedEnsureCapacity(size_t needed_nodes) {
    auto& ps = *paged_state_;
    const size_t D = static_cast<size_t>(prop_.dimension);
    bool need_quiescent = false;
    if (!raw_flat_.empty() && raw_flat_.capacity() < needed_nodes * D) {
        const size_t new_cap = std::max(needed_nodes * D, raw_flat_.capacity() * 2);
        std::vector<uint16_t, AlignedAlloc<uint16_t, 64>> fresh;
        fresh.reserve(new_cap);
        fresh.assign(raw_flat_.begin(), raw_flat_.end());
        raw_flat_.swap(fresh);
        ps.raw_ptr.store(raw_flat_.data(), std::memory_order_release);
        need_quiescent = true;
    }
    if (hasSQ4U() && sq4u_stride_ > 0 && sq4u_rec_.capacity() < needed_nodes * static_cast<size_t>(sq4u_stride_)) {
        const size_t new_cap = std::max(needed_nodes * static_cast<size_t>(sq4u_stride_), sq4u_rec_.capacity() * 2);
        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> fresh;
        fresh.reserve(new_cap);
        fresh.assign(sq4u_rec_.begin(), sq4u_rec_.end());
        sq4u_rec_.swap(fresh);
        ps.sq4u_ptr.store(sq4u_rec_.data(), std::memory_order_release);
        need_quiescent = true;
    }
    if (has_raw_u8_ && raw_u8_dpad_ > 0 && raw_s8_.capacity() < needed_nodes * static_cast<size_t>(raw_u8_dpad_)) {
        const size_t dpad = static_cast<size_t>(raw_u8_dpad_);
        const size_t new_cap = std::max(needed_nodes * dpad, raw_s8_.capacity() * 2);
        std::vector<int8_t, AlignedAlloc<int8_t, 64>> fresh_s8;
        fresh_s8.reserve(new_cap);
        fresh_s8.assign(raw_s8_.begin(), raw_s8_.end());
        raw_s8_.swap(fresh_s8);
        std::vector<int32_t, AlignedAlloc<int32_t, 64>> fresh_nsq;
        fresh_nsq.reserve(std::max(needed_nodes, raw_u8_nsq_.capacity() * 2));
        fresh_nsq.assign(raw_u8_nsq_.begin(), raw_u8_nsq_.end());
        raw_u8_nsq_.swap(fresh_nsq);
        need_quiescent = true;
    }
    if (need_quiescent) ps.epoch_mgr.waitForQuiescent();
}

__attribute__((noinline, cold)) bool ArcFlareIndex::sq4uInsertCandidatesPaged(const uint16_t* h, uint32_t limit, int ef,
                                                                              std::vector<uint32_t>& out,
                                                                              std::vector<float>* out_dists) const {
    out.clear();
    if (out_dists) out_dists->clear();
    if (ef <= 0 || limit == 0 || !has_multi_tier_ || srht_ == nullptr || !hasSQ4U() || is_inner_product_) return false;
    const uint8_t* sq4_base = paged_state_->sq4u_ptr.load(std::memory_order_acquire);
    PagedAdj* padj = graph_ ? graph_->pagedAdj() : nullptr;
    if (!sq4_base || !padj) return false;
    const size_t stride = static_cast<size_t>(sq4u_stride_);
    thread_local std::vector<uint32_t> nbr_buf;
    const uint32_t max_d = padj->maxDeg();
    if (nbr_buf.size() < max_d) nbr_buf.resize(max_d);

    return sq4uInsertCandidatesImpl(
        (hasHnswUpper() && !upper_has_tombstones_) ? &hnsw_upper_ : nullptr, h, limit, ef,
        [&](uint32_t id) { return id < limit && !padj->isTombstone(id); },
        [&](uint32_t id, int pf_cl) {
            const uint8_t* p = sq4_base + static_cast<size_t>(id) * stride;
            for (int cl = 0; cl < pf_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
        },
        [&](uint32_t id, const int8_t* qp, int32_t qq2) { return sq4uDist1Base(sq4_base, id, qp, qq2); },
        [&](const uint32_t* ids, int cnt, const int8_t* qp, int32_t qq2, float* o) {
            sq4uDistNBase(sq4_base, ids, cnt, qp, qq2, o);
        },
        [&](uint32_t next_id) { padj->prefetchRow(next_id); },
        [&](uint32_t x, auto& try_add) {
            const uint32_t deg = padj->readRow(x, nbr_buf.data(), max_d);
            for (uint32_t i = 0; i < deg; ++i) try_add(nbr_buf[i]);
        },
        out, out_dists);
}

uint32_t ArcFlareIndex::insertPagedCommit(InsertPlan& plan, uint32_t* fixed_ext_id, bool already_locked) {
    const bool keep_rpq_deferred = fast_dynamic_ && hasSQ4U();
    if (rpq_deferred_ && !keep_rpq_deferred) ensureRpqLoaded();
    const int D = prop_.dimension;
    const int words = (D + 63) / 64;
    const bool need_bq = (graph_->words() > 0);
    PagedAdj* padj = graph_->pagedAdj();
    auto& ps = *paged_state_;

    std::unique_lock<std::mutex> wlk(ps.write_mtx, std::defer_lock);
    if (!already_locked) wlk.lock();
    const bool stay_u8_only = plan.is_u8 && raw_flat_.empty() && has_raw_u8_;
    if (!stay_u8_only && raw_flat_.empty() && has_raw_u8_) ensureRawFp16();

    if (ps.slot_reuse) ps.epoch_mgr.reclaim(ps.free_slots);
    uint32_t slot_id = 0;
    bool reused = false;
    if (ps.slot_reuse && !ps.free_slots.empty()) {
        slot_id = ps.free_slots.back();
        ps.free_slots.pop_back();
        reused = true;
        graph_->reuseNode(slot_id, need_bq ? plan.bq.data() : nullptr);
    } else {
        slot_id = static_cast<uint32_t>(graph_->size());
        pagedEnsureCapacity(static_cast<size_t>(slot_id) + 1);
        graph_->addNode(need_bq ? plan.bq.data() : nullptr);
        graph_->finalizeCSR();
        padj->ensureNode(slot_id);
        padj->setTombstone(slot_id, false);
    }

    if (stay_u8_only) {
        appendRawU8FromFloat(slot_id, 1, plan.fvec.data());
        appendRawPerDimU8FromFloat(slot_id, 1, plan.fvec.data());
    } else {
        if (reused) {
            std::memcpy(raw_flat_.data() + static_cast<size_t>(slot_id) * D, plan.row.data(),
                        static_cast<size_t>(D) * sizeof(uint16_t));
        } else {
            raw_flat_.insert(raw_flat_.end(), plan.row.begin(), plan.row.end());
        }
        appendRawU8(slot_id, 1);
        appendRawPerDimU8(slot_id, 1);
        ps.raw_ptr.store(raw_flat_.data(), std::memory_order_release);
    }

    if (has_multi_tier_) {
        NodeEncoding local_enc;
        const NodeEncoding* enc_ptr = &plan.enc;
        if (!plan.enc.valid || plan.enc_epoch != struct_epoch_) {
            if (plan.is_u8)
                prepareNodeEncodingFloat(plan.fvec.data(), local_enc);
            else
                prepareNodeEncoding(plan.row.data(), local_enc);
            enc_ptr = &local_enc;
        }
        if (enc_ptr->valid && has_sq4u_ && sq4u_stride_ > 0) {
            const size_t stride = static_cast<size_t>(sq4u_stride_);
            if (sq4u_rec_.size() < (static_cast<size_t>(slot_id) + 1) * stride) {
                sq4u_rec_.resize((static_cast<size_t>(slot_id) + 1) * stride, uint8_t(0));
            }
            std::memcpy(sq4u_rec_.data() + static_cast<size_t>(slot_id) * stride, enc_ptr->sq4u.data(), stride);
            ps.sq4u_ptr.store(sq4u_rec_.data(), std::memory_order_release);
        }
        if (graph_->hasCids()) graph_->setCentroidId(slot_id, enc_ptr->cid);
    }

    const uint32_t cur_n = std::max(ps.node_count.load(std::memory_order_relaxed), slot_id + 1);
    ps.node_count.store(cur_n, std::memory_order_release);

    const bool use_fast_sq4u = hasSQ4U() && !is_inner_product_ &&
                               sq4u_rec_.size() >= static_cast<size_t>(cur_n) * static_cast<size_t>(sq4u_stride_);
    auto dist_fn = [&](uint32_t v, uint32_t u) -> float {
        if (use_fast_sq4u) return sq4u::rec_l2_sq(sq4uAt(v), sq4uAt(u), sq4u_stride_, sq4u_step_);
        return need_bq ? signDist(graph_->getNodeSign(v), graph_->getNodeSign(u), words, D) : rawDistNodes(v, u);
    };

    if (cur_n > 1) {
        if (entry_points_.empty()) entry_points_ = {slot_id};
        std::vector<uint32_t> pruned;
        bool ok = plan.ok && plan.epoch == struct_epoch_ && !plan.pruned.empty();
        if (ok) {
            bool has_tomb = false;
            for (uint32_t u : plan.pruned) {
                if (u == slot_id || padj->isTombstone(u)) {
                    has_tomb = true;
                    break;
                }
            }
            if (!has_tomb) {
                pruned = std::move(plan.pruned);
            } else if (!plan.cands.empty()) {
                thread_local std::vector<std::pair<uint32_t, float>> live_cands;
                live_cands.clear();
                for (const auto& c : plan.cands) {
                    if (c.first != slot_id && !padj->isTombstone(c.first)) live_cands.push_back(c);
                }
                if (!live_cands.empty()) {
                    pruned = pruner_.prune(live_cands, bq_.tau(), dist_fn, padj->maxDeg());
                } else {
                    ok = false;
                }
            } else {
                ok = false;
            }
        }
        if (!ok) {
            thread_local std::vector<uint32_t> tls_cand_ids;
            thread_local std::vector<float> tls_cand_dists;
            thread_local std::vector<std::pair<uint32_t, float>> tls_cands;
            tls_cand_ids.clear();
            tls_cand_dists.clear();
            tls_cands.clear();
            const int ef_cand = insert_sq4u_ef_ > 0 ? insert_sq4u_ef_ : std::max(prop_.max_edges, 48);
            const bool got_sq4u = use_fast_sq4u && sq4uInsertCandidatesPaged(plan.row.data(), cur_n, ef_cand,
                                                                             tls_cand_ids, &tls_cand_dists);
            if (!got_sq4u) {
                const uint32_t lim = std::min<uint32_t>(cur_n, static_cast<uint32_t>(prop_.max_edges * 2));
                for (uint32_t ep : entry_points_)
                    if (ep < cur_n && ep != slot_id && !padj->isTombstone(ep)) tls_cand_ids.push_back(ep);
                for (uint32_t i = 0; i < lim && tls_cand_ids.size() < lim; ++i)
                    if (i != slot_id && !padj->isTombstone(i)) tls_cand_ids.push_back(i);
                tls_cands.reserve(tls_cand_ids.size());
                for (uint32_t cid : tls_cand_ids) {
                    if (cid == slot_id) continue;
                    tls_cands.push_back(
                        {cid, use_fast_sq4u ? dist_fn(slot_id, cid) : rawDistRowNode(plan.row.data(), cid)});
                }
            } else {
                tls_cands.reserve(tls_cand_ids.size());
                for (size_t ci = 0; ci < tls_cand_ids.size(); ++ci) {
                    const uint32_t cid = tls_cand_ids[ci];
                    if (cid == slot_id) continue;
                    tls_cands.push_back({cid, tls_cand_dists[ci]});
                }
            }
            std::sort(tls_cands.begin(), tls_cands.end(),
                      [](const auto& a, const auto& b) { return a.second < b.second; });
            pruned = pruner_.prune(tls_cands, bq_.tau(), dist_fn, padj->maxDeg());
        }
        if (pruned.size() > padj->maxDeg()) pruned.resize(padj->maxDeg());
        padj->setRow(slot_id, pruned.data(), static_cast<uint32_t>(pruned.size()));
        for (uint32_t nbr : pruned) {
            if (nbr != slot_id && !padj->isTombstone(nbr)) {
                padj->addEdgeOrPrune(nbr, slot_id, dist_fn, prop_.alpha);
            }
        }
    }

    maintainUpperInsert(slot_id, 1);

    if (ps.slot_reuse) {
        if (ps.slot_to_ext.size() <= slot_id) {
            if (ps.slot_to_ext.capacity() <= slot_id) {
                std::vector<uint32_t> fresh;
                fresh.reserve(std::max<size_t>(static_cast<size_t>(slot_id) + 1, ps.slot_to_ext.capacity() * 2));
                fresh.assign(ps.slot_to_ext.begin(), ps.slot_to_ext.end());
                ps.slot_to_ext.swap(fresh);
                ps.slot_to_ext_ptr.store(ps.slot_to_ext.data(), std::memory_order_release);
                ps.epoch_mgr.waitForQuiescent();
            }
            ps.slot_to_ext.resize(static_cast<size_t>(slot_id) + 1);
            ps.slot_to_ext_ptr.store(ps.slot_to_ext.data(), std::memory_order_release);
        }
        const uint32_t ext_id = fixed_ext_id ? *fixed_ext_id : ps.next_ext_id++;
        std::atomic_ref<uint32_t>(ps.slot_to_ext[slot_id]).store(ext_id, std::memory_order_release);
        ps.ext_to_slot[ext_id] = slot_id;
        if (!id_to_external_.empty()) {
            if (id_to_external_.size() <= slot_id) id_to_external_.resize(static_cast<size_t>(slot_id) + 1);
            id_to_external_[slot_id] = ext_id;
        }
        return ext_id;
    }
    extendExternalIdentity(id_to_external_, graph_->size(), next_external_id_);
    return slot_id;
}

void ArcFlareIndex::removePaged(uint32_t id) {
    PagedAdj* padj = graph_->pagedAdj();
    auto& ps = *paged_state_;
    std::lock_guard<std::mutex> wlk(ps.write_mtx);
    uint32_t slot = id;
    if (ps.slot_reuse) {
        auto it = ps.ext_to_slot.find(id);
        if (it == ps.ext_to_slot.end()) return;
        slot = it->second;
        ps.ext_to_slot.erase(it);
    }
    if (slot >= graph_->size()) return;
    const bool was_dead = graph_->isTombstone(slot);
    graph_->removeNode(slot);
    padj->setTombstone(slot, true);
    if (!was_dead) {
        maintainUpperRemove(slot);
        uint32_t stack_buf[256];
        std::vector<uint32_t> heap_buf;
        uint32_t* row_buf = stack_buf;
        const uint32_t max_d = padj->maxDeg();
        if (max_d > 256u) {
            heap_buf.resize(max_d);
            row_buf = heap_buf.data();
        }
        repairEntryPointsOnRemove(
            slot,
            [&](uint32_t removed) -> uint32_t {
                const uint32_t deg = padj->readRow(removed, row_buf, max_d);
                for (uint32_t i = 0; i < deg; ++i) {
                    if (!padj->isTombstone(row_buf[i])) return row_buf[i];
                }
                return UINT32_MAX;
            },
            [&](uint32_t cand) { return padj->isTombstone(cand); });
        if (ps.slot_reuse) ps.epoch_mgr.retire(slot);
    }
}

void ArcFlareIndex::update(uint32_t ext_id, const std::vector<float>& vec) {
    if (!graph_ || !graph_->hasPagedAdj()) {
        throw std::runtime_error("ArcFlareIndex::update requires enablePagedDynamic()");
    }
    if (!paged_state_->slot_reuse) enableSlotReuse(true);
    auto& ps = *paged_state_;
    InsertPlan plan;
    insertPlan(vec, plan);
    std::lock_guard<std::mutex> wlk(ps.write_mtx);
    auto it = ps.ext_to_slot.find(ext_id);
    if (it != ps.ext_to_slot.end()) {
        const uint32_t old_slot = it->second;
        if (old_slot < graph_->size() && !graph_->isTombstone(old_slot)) {
            graph_->removeNode(old_slot);
            graph_->pagedAdj()->setTombstone(old_slot, true);
            maintainUpperRemove(old_slot);
            ps.epoch_mgr.retire(old_slot);
        }
    }
    uint32_t fixed_id = ext_id;
    insertPagedCommit(plan, &fixed_id, true);
}

__attribute__((noinline)) void ArcFlareIndex::searchPagedImpl(const float* query, int qdim,
                                                              const SearchParameters& params, SearchContext& ctx,
                                                              uint32_t* flat_ids, float* flat_dists) const {
    const int k = params.k;
    ctx.stats = {};
    ctx.final_results.clear();
    if (!has_multi_tier_) throw std::runtime_error("search: call buildMultiTier() first");
    if (qdim < prop_.dimension) throw std::invalid_argument("search: query dimension mismatch");
    if (k <= 0) return;

    auto& ps = *paged_state_;
    EpochManager::Guard eg(ps.epoch_mgr);
    const uint32_t N = ps.node_count.load(std::memory_order_acquire);
    PagedAdj* padj = graph_->pagedAdj();
    if (N == 0 || !padj) {
        write_flat_topk({}, k, flat_ids, flat_dists);
        return;
    }

    const int D = prop_.dimension;
    thread_local std::vector<float> q_work;
    q_work.resize(static_cast<size_t>(D));
    normalize_and_pad_query(query, std::min(qdim, D), D, static_cast<size_t>(D), is_angular_, q_work.data());
    const float* q_ptr = q_work.data();

    const int ef = std::max(k, params.ef > 0 ? params.ef : k * 2);
    const int rerank_n = std::max(k, params.rerank_n > 0 ? params.rerank_n : k * std::max(1, params.rerank_factor));
    const uint8_t* sq4_base = ps.sq4u_ptr.load(std::memory_order_acquire);
    const bool use_sq4u = hasSQ4U() && sq4_base != nullptr && !is_inner_product_;

    thread_local std::vector<int8_t, AlignedAlloc<int8_t, 64>> qbuf;
    const int8_t* qperm = nullptr;
    int32_t qq2 = 0;
    if (use_sq4u) {
        prepareSq4uQueryFloat(q_ptr, qbuf, qq2);
        qperm = qbuf.data();
    }

    const uint16_t* raw_base = ps.raw_ptr.load(std::memory_order_acquire);
    auto exact_dist = [&](uint32_t id) -> float {
        const float d = evalExactStoreDist(q_ptr, id, raw_base);
        if (d != std::numeric_limits<float>::max()) return d;
        return use_sq4u ? sq4uDist1Base(sq4_base, id, qperm, qq2) : std::numeric_limits<float>::max();
    };

    const size_t vis_words = (static_cast<size_t>(N) + 63) / 64;
    bool use_ht = (vis_words >= 4096ULL) && (ef <= 64);
    if (use_ht) {
        const size_t ht_cap = (ef <= 24) ? 2048 : 4096;
        ctx.vis_ht.reset(ht_cap, N);
    } else {
        clear_dirty_vis_bitset(vis_words, ctx.vis, ctx.vis_dirty);
    }

    auto vis_test_and_set = [&](uint32_t id) __attribute__((always_inline)) -> bool {
        if (use_ht) return ctx.vis_ht.check_and_mark(id);
        const uint64_t w = id >> 6;
        const uint64_t bit = 1ULL << (id & 63);
        const uint64_t prev = ctx.vis[w];
        if (prev & bit) return true;
        ctx.vis[w] = prev | bit;
        ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
        return false;
    };

    BeamPool& lp = ctx.lp;
    lp.reset(ef, std::max(ef, rerank_n));
    auto alive = [&](uint32_t id) { return id < N && !padj->isTombstone(id); };
    auto seed = [&](uint32_t id, float d) {
        if (vis_test_and_set(id)) return;
        lp.insert(id, d);
    };

    bool seeded = false;
    if (params.hnsw_seed && hasHnswUpper() && !upper_has_tombstones_ && use_sq4u) {
        const size_t stride = static_cast<size_t>(sq4u_stride_);
        const int pf_cl = static_cast<int>(std::min<size_t>(4, (stride + 63) / 64));
        if (hnsw_upper_.hasDense() && upper_sq4u_codes_.size() >= hnsw_upper_.dense().uid_to_gid.size() * stride) {
            const uint8_t* up_base = upper_sq4u_codes_.data();
            auto pf_row = [&](uint32_t uid) {
                const uint8_t* p = up_base + static_cast<size_t>(uid) * stride;
                for (int cl = 0; cl < pf_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
            };
            auto d1 = [&](uint32_t uid) { return sq4uDist1Base(up_base, uid, qperm, qq2); };
            auto dN = [&](const uint32_t* uids, int cnt, float* o) {
                sq4uDistNBase(up_base, uids, cnt, qperm, qq2, o);
            };
            const auto r = hnsw_upper_.descendDenseBatch(d1, dN, pf_row);
            if (r.id != HnswUpper::kNone) {
                seed(r.id, r.dist);
                seeded = true;
            }
        } else {
            auto pf_row = [&](uint32_t id) {
                const uint8_t* p = sq4_base + static_cast<size_t>(id) * stride;
                for (int cl = 0; cl < pf_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
            };
            auto d1 = [&](uint32_t id) { return sq4uDist1Base(sq4_base, id, qperm, qq2); };
            auto dN = [&](const uint32_t* ids, int cnt, float* o) { sq4uDistNBase(sq4_base, ids, cnt, qperm, qq2, o); };
            const auto r = hnsw_upper_.descendBatch(d1, dN, pf_row, alive);
            if (r.id != HnswUpper::kNone) {
                seed(r.id, r.dist);
                seeded = true;
            }
        }
    }
    if (!seeded) {
        for (uint32_t ep : entry_points_) {
            if (alive(ep)) seed(ep, use_sq4u ? sq4uDist1Base(sq4_base, ep, qperm, qq2) : exact_dist(ep));
        }
        if (lp.size_ == 0) {
            for (uint32_t i = 0; i < N; ++i) {
                if (!padj->isTombstone(i)) {
                    seed(i, use_sq4u ? sq4uDist1Base(sq4_base, i, qperm, qq2) : exact_dist(i));
                    break;
                }
            }
        }
    }

    const uint32_t max_d = padj->maxDeg();
    thread_local std::vector<uint32_t> nbr_buf;
    thread_local std::vector<uint32_t> batch_ids;
    thread_local std::vector<float> batch_dists;
    if (nbr_buf.size() < max_d) nbr_buf.resize(max_d);
    if (batch_ids.size() < max_d) batch_ids.resize(max_d);
    if (batch_dists.size() < max_d) batch_dists.resize(max_d);

    const float term_eps = params.term_eps;
    const float term_coeff = 1.0f + term_eps;
    while (lp.has_next()) {
        const float dx = lp.dists_[lp.cur_];
        if (term_eps >= 0.0f && lp.size_ >= k) {
            const float dk = lp.dists_[k - 1];
            if (dk > 0.0f && dx > term_coeff * dk) break;
        }
        const uint32_t x = lp.pop();
        if (lp.cur_ < lp.size_) {
            padj->prefetchRow(BeamPool::rawid(lp.ids_[lp.cur_]));
            const int64_t nxt2 = lp.next_unchecked_after(lp.cur_ + 1);
            if (nxt2 >= 0) padj->prefetchRow(static_cast<uint32_t>(nxt2));
        }
        const uint32_t deg = padj->readRow(x, nbr_buf.data(), max_d);
        if (deg == 0) continue;
        if (use_ht && !ctx.vis_ht.can_fit(deg)) [[unlikely]] {
            ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
            use_ht = false;
        }
        int cnt = 0;
        for (uint32_t i = 0; i < deg; ++i) {
            const uint32_t u = nbr_buf[i];
            if (u >= N || padj->isTombstone(u) || vis_test_and_set(u)) continue;
            batch_ids[cnt++] = u;
        }
        if (cnt == 0) continue;
        if (use_sq4u) {
            const int pf0 = std::min(cnt, 8);
            for (int i = 0; i < pf0; ++i)
                __builtin_prefetch(sq4_base + static_cast<size_t>(batch_ids[i]) * sq4u_stride_, 0, 1);
            int i = 0;
            for (; i + 8 <= cnt; i += 8) {
                const int pf_hi = std::min(cnt, i + 16);
                for (int p = i + 8; p < pf_hi; ++p)
                    __builtin_prefetch(sq4_base + static_cast<size_t>(batch_ids[p]) * sq4u_stride_, 0, 1);
                sq4uDistNBase(sq4_base, batch_ids.data() + i, 8, qperm, qq2, batch_dists.data() + i);
                lp.insert8(batch_ids.data() + i, batch_dists.data() + i);
            }
            if (i < cnt) {
                sq4uDistNBase(sq4_base, batch_ids.data() + i, cnt - i, qperm, qq2, batch_dists.data() + i);
                for (; i < cnt; ++i) lp.insert(batch_ids[i], batch_dists[i]);
            }
        } else {
            for (int i = 0; i < cnt; ++i) lp.insert(batch_ids[i], exact_dist(batch_ids[i]));
        }
    }

    const int n_rr = std::min<int>(rerank_n, lp.size_);
    thread_local std::vector<SearchResult> exact;
    exact.clear();
    if (static_cast<int>(exact.capacity()) < n_rr) exact.reserve(static_cast<size_t>(n_rr));
    const uint32_t* s2e_ptr = ps.slot_reuse ? ps.slot_to_ext_ptr.load(std::memory_order_acquire) : nullptr;
    const bool metric_ip = is_inner_product_ || prop_.metric == MetricType::InnerProduct;
    const bool metric_ang = !metric_ip && (is_angular_ || isAngularMetric(prop_.metric));
    if (raw_base != nullptr && D >= 8) {
        thread_local std::vector<uint32_t> rr_sids;
        rr_sids.clear();
        for (int i = 0; i < n_rr; ++i) {
            const uint32_t sid = BeamPool::rawid(lp.ids_[i]);
            if (!padj->isTombstone(sid)) rr_sids.push_back(sid);
        }
        const size_t nr = rr_sids.size();
        const size_t pf0 = std::min<size_t>(nr, 8);
        for (size_t p = 0; p < pf0; ++p) __builtin_prefetch(raw_base + static_cast<size_t>(rr_sids[p]) * D, 0, 1);
        auto emit_rr = [&](uint32_t sid, float dist) __attribute__((always_inline)) {
            const uint32_t ext_id =
                (s2e_ptr != nullptr)
                    ? std::atomic_ref<uint32_t>(const_cast<uint32_t&>(s2e_ptr[sid])).load(std::memory_order_acquire)
                    : ((sid < id_to_external_.size()) ? id_to_external_[sid] : sid);
            exact.push_back({ext_id, dist, 0.f});
        };
        size_t ri = 0;
        for (; ri + 8 <= nr; ri += 8) {
            const size_t pf_hi = std::min<size_t>(nr, ri + 16);
            for (size_t p = ri + 8; p < pf_hi; ++p)
                __builtin_prefetch(raw_base + static_cast<size_t>(rr_sids[p]) * D, 0, 1);
            float d8[8];
            const uint16_t* p0 = raw_base + static_cast<size_t>(rr_sids[ri + 0]) * D;
            const uint16_t* p1 = raw_base + static_cast<size_t>(rr_sids[ri + 1]) * D;
            const uint16_t* p2 = raw_base + static_cast<size_t>(rr_sids[ri + 2]) * D;
            const uint16_t* p3 = raw_base + static_cast<size_t>(rr_sids[ri + 3]) * D;
            const uint16_t* p4 = raw_base + static_cast<size_t>(rr_sids[ri + 4]) * D;
            const uint16_t* p5 = raw_base + static_cast<size_t>(rr_sids[ri + 5]) * D;
            const uint16_t* p6 = raw_base + static_cast<size_t>(rr_sids[ri + 6]) * D;
            const uint16_t* p7 = raw_base + static_cast<size_t>(rr_sids[ri + 7]) * D;
            eval_fp16_metric_8x(q_ptr, p0, p1, p2, p3, p4, p5, p6, p7, D, metric_ang, metric_ip, d8);
            for (int b = 0; b < 8; ++b) emit_rr(rr_sids[ri + b], d8[b]);
        }
        if (ri + 4 <= nr) {
            float d4[4];
            const uint16_t* p0 = raw_base + static_cast<size_t>(rr_sids[ri + 0]) * D;
            const uint16_t* p1 = raw_base + static_cast<size_t>(rr_sids[ri + 1]) * D;
            const uint16_t* p2 = raw_base + static_cast<size_t>(rr_sids[ri + 2]) * D;
            const uint16_t* p3 = raw_base + static_cast<size_t>(rr_sids[ri + 3]) * D;
            eval_fp16_metric_4x(q_ptr, p0, p1, p2, p3, D, metric_ang, metric_ip, d4);
            for (int b = 0; b < 4; ++b) emit_rr(rr_sids[ri + b], d4[b]);
            ri += 4;
        }
        for (; ri < nr; ++ri) {
            const uint32_t sid = rr_sids[ri];
            emit_rr(sid, exact_dist(sid));
        }
    } else {
        for (int i = 0; i < n_rr; ++i) {
            const uint32_t sid = BeamPool::rawid(lp.ids_[i]);
            if (padj->isTombstone(sid)) continue;
            const uint32_t ext_id =
                (s2e_ptr != nullptr)
                    ? std::atomic_ref<uint32_t>(const_cast<uint32_t&>(s2e_ptr[sid])).load(std::memory_order_acquire)
                    : ((sid < id_to_external_.size()) ? id_to_external_[sid] : sid);
            exact.push_back({ext_id, exact_dist(sid), 0.f});
        }
    }
    const size_t keep_k = std::min<size_t>(static_cast<size_t>(k), exact.size());
    if (keep_k < exact.size()) {
        std::partial_sort(exact.begin(), exact.begin() + keep_k, exact.end(),
                          [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance; });
        exact.resize(keep_k);
    } else {
        std::sort(exact.begin(), exact.end(),
                  [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance; });
    }
    if (!is_inner_product_) {
        for (auto& r : exact) r.distance = std::sqrt(std::max(0.0f, r.distance));
    }
    ctx.final_results.assign(exact.begin(), exact.end());
    write_flat_topk(ctx.final_results, k, flat_ids, flat_dists);
}

} // namespace ArcFlare
