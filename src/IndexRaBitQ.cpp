#include "arcflare/Index.hpp"
#include "arcflare/QueryNorm.hpp"
#include "arcflare/RaBitQ.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/TlsVisited.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <shared_mutex>
#include <stdexcept>

namespace ArcFlare {

struct SymArena {
    size_t N = 0;
    int d_pad = 0;
    int bits = 2;
    int n_groups = 0;
    size_t blk_bytes = 0;
    std::vector<uint32_t>                               valid_mask;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>>   nbr_ids;
    std::vector<float,    AlignedAlloc<float, 64>>      f_add;
    std::vector<float,    AlignedAlloc<float, 64>>      f_rescale;
    std::vector<float,    AlignedAlloc<float, 64>>      f_qbias;
    std::vector<float,    AlignedAlloc<float, 64>>      err_bound;
    std::vector<int32_t,  AlignedAlloc<int32_t, 64>>    csum;
    std::vector<uint8_t,  AlignedAlloc<uint8_t, 64>>    blk_data;

    void resize(size_t n_nodes, int dp, int b) {
        N = n_nodes;
        d_pad = dp;
        bits = b;
        const int grp_dims = (b == 1) ? 4 : 2;
        n_groups = (dp + grp_dims - 1) / grp_dims;
        blk_bytes = static_cast<size_t>(n_groups) * 16;
        valid_mask.assign(N, 0u);
        nbr_ids.assign(N * 32, UINT32_MAX);
        f_add.assign(N * 32, 0.0f);
        f_rescale.assign(N * 32, 0.0f);
        f_qbias.assign(N * 32, 0.0f);
        err_bound.assign(N * 32, 0.0f);
        csum.assign(N * 32, 0);
        blk_data.assign(N * blk_bytes, uint8_t(0));
    }

    void insertSlot(size_t node, int slot, uint32_t id, const uint8_t* code, const rabitq::QuantMeta& meta) noexcept {
        if (slot < 0 || slot >= 32 || node >= N) return;
        const size_t base = node * 32;
        rabitq::insert_slot_32(
            slot, id, code, meta, bits, d_pad, n_groups,
            nbr_ids.data() + base, f_add.data() + base, f_rescale.data() + base,
            f_qbias.data() + base, err_bound.data() + base, csum.data() + base,
            blk_data.data() + node * blk_bytes);
        valid_mask[node] |= (uint32_t{1} << slot);
    }

    void score32(size_t node, const rabitq::QueryPrep& qp, float out_est[32], float out_lb[32]) const noexcept {
        const size_t base32 = node * 32;
        rabitq::score32_block(blk_data.data() + node * blk_bytes, n_groups, valid_mask[node],
                              f_add.data() + base32, f_rescale.data() + base32,
                              f_qbias.data() + base32, err_bound.data() + base32,
                              csum.data() + base32, qp, out_est, out_lb);
    }
};

struct ArcFlareIndex::Phase3State {
    bool                                        has_rabitq = false;
    int                                         bits = 2;
    bool                                        symphony_dynamic = false;
    bool                                        error_bound_pruning = false;
    rabitq::QuantizerRing                       qring;
    SymArena                                    sym_arena;
};

bool ArcFlareIndex::hasRaBitQ() const noexcept {
    return p3_state_ && p3_state_->has_rabitq;
}

uint32_t ArcFlareIndex::quantizerPageGen(uint32_t page_id) const noexcept {
    return p3_state_ ? p3_state_->qring.activeGenForNode(page_id << 16) : 0u;
}

void ArcFlareIndex::enableSymphonyDynamic(bool on) {
    if (!p3_state_) p3_state_ = std::make_shared<Phase3State>();
    p3_state_->symphony_dynamic = on;
    if (on && p3_state_->has_rabitq && graph_) {
        const size_t N = graph_->size();
        const auto& store = p3_state_->qring.slots[0];
        p3_state_->sym_arena.resize(N, store.d_pad, store.bits);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static, 64)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(N); ++i) {
            const auto nb = graph_->getNeighbors(static_cast<uint32_t>(i));
            const int lim = std::min<int>(32, static_cast<int>(nb.size()));
            for (int s = 0; s < lim; ++s) {
                const uint32_t u = nb[static_cast<size_t>(s)];
                if (u < N) {
                    p3_state_->sym_arena.insertSlot(
                        static_cast<size_t>(i), s, u,
                        store.codes.data() + static_cast<size_t>(u) * store.code_bytes,
                        store.metas[u]);
                }
            }
        }
    }
}

void ArcFlareIndex::enableErrorBoundPruning(bool on) {
    if (!p3_state_) p3_state_ = std::make_shared<Phase3State>();
    p3_state_->error_bound_pruning = on;
}

void ArcFlareIndex::buildRaBitQ(int bits) {
    if (!graph_) throw std::runtime_error("buildRaBitQ: no graph");
    if (bits != 1 && bits != 2) throw std::invalid_argument("buildRaBitQ: bits must be 1 or 2");
    std::unique_lock<std::shared_mutex> lock = graph_->lockExclusive();
    ensureRawFp16();
    if (!p3_state_) p3_state_ = std::make_shared<Phase3State>();
    p3_state_->bits = bits;
    p3_state_->qring.target_gen.store(0, std::memory_order_relaxed);
    for (auto& g : p3_state_->qring.page_gen) g.store(0, std::memory_order_relaxed);

    const size_t N = graph_->size();
    const int D = prop_.dimension;
    const int d_pad = (d_eff_ > 0) ? d_eff_ : ((D + 15) & ~15);
    const int cb = (bits == 1) ? ((d_pad + 7) / 8) : ((d_pad + 3) / 4);

    auto& store = p3_state_->qring.slots[0];
    store.d_pad = d_pad;
    store.bits = bits;
    store.code_bytes = cb;
    store.centroid.assign(static_cast<size_t>(d_pad), 0.0f);
    store.codes.assign(N * static_cast<size_t>(cb), uint8_t(0));
    store.metas.resize(N);

    if (N > 0) {
        std::vector<double> mean(static_cast<size_t>(d_pad), 0.0);
        const size_t samp = std::min<size_t>(N, 4096);
        const size_t step = std::max<size_t>(1, N / samp);
        size_t cnt = 0;
        std::vector<float> tmp(static_cast<size_t>(d_pad), 0.0f), rot(static_cast<size_t>(d_pad), 0.0f);
        for (size_t i = 0; i < N && cnt < samp; i += step) {
            const uint16_t* row = raw_flat_.data() + i * static_cast<size_t>(D);
            std::fill(tmp.begin(), tmp.end(), 0.0f);
            decode_fp16_row(row, tmp.data(), D);
            if (srht_) srht_->apply(tmp.data(), rot.data());
            else std::copy(tmp.begin(), tmp.end(), rot.begin());
            for (int d = 0; d < d_pad; ++d) mean[static_cast<size_t>(d)] += rot[static_cast<size_t>(d)];
            ++cnt;
        }
        if (cnt > 0) {
            for (int d = 0; d < d_pad; ++d) store.centroid[static_cast<size_t>(d)] = static_cast<float>(mean[static_cast<size_t>(d)] / cnt);
        }

#ifdef _OPENMP
        #pragma omp parallel
#endif
        {
            std::vector<float> t(static_cast<size_t>(d_pad), 0.0f), r(static_cast<size_t>(d_pad), 0.0f);
#ifdef _OPENMP
            #pragma omp for schedule(static, 256)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(N); ++i) {
                const uint16_t* row = raw_flat_.data() + static_cast<size_t>(i) * static_cast<size_t>(D);
                decode_fp16_row(row, t.data(), D);
                if (srht_) srht_->apply(t.data(), r.data());
                else std::copy(t.begin(), t.end(), r.begin());
                rabitq::encode_vector(r.data(), store.centroid.data(), d_pad, bits,
                                      store.codes.data() + static_cast<size_t>(i) * static_cast<size_t>(cb),
                                      store.metas[static_cast<size_t>(i)]);
            }
        }
    }
    p3_state_->has_rabitq = true;
    if (p3_state_->symphony_dynamic) enableSymphonyDynamic(true);
}

void ArcFlareIndex::migrateQuantizerPage(uint32_t page_id, const std::vector<float>& new_centroid) {
    if (!p3_state_ || !p3_state_->has_rabitq || !graph_) return;
    ensureRawFp16();
    const size_t N = graph_->size();
    const int D = prop_.dimension;
    const int d_pad = p3_state_->qring.slots[0].d_pad;
    const int bits = p3_state_->bits;
    std::vector<float> tmp(static_cast<size_t>(d_pad), 0.0f);
    p3_state_->qring.migratePage(page_id, N, new_centroid, d_pad, bits, [&](uint32_t id, float* out) {
        const uint16_t* row = raw_flat_.data() + static_cast<size_t>(id) * static_cast<size_t>(D);
        std::fill(tmp.begin(), tmp.end(), 0.0f);
        decode_fp16_row(row, tmp.data(), D);
        if (srht_) srht_->apply(tmp.data(), out);
        else std::copy(tmp.begin(), tmp.end(), out);
    });
}

std::vector<SearchResult> ArcFlareIndex::searchRaBitQ(const std::vector<float>& query,
                                                      const SearchParameters& params,
                                                      SearchContext& ctx) const {
    if (!p3_state_ || !p3_state_->has_rabitq || !graph_) {
        return search(query, params, ctx);
    }
    std::shared_lock<std::shared_mutex> lock(graph_->mutex());
    const int k = params.k;
    if (k <= 0) return {};
    const size_t N = graph_->size();
    const int D = prop_.dimension;
    if (N == 0) return {};

    const auto& ring = p3_state_->qring;
    const auto& s0 = ring.slots[0];
    const int d_pad = s0.d_pad;

    thread_local std::vector<float> q_work, q_rot;
    q_work.resize(static_cast<size_t>(d_pad));
    q_rot.resize(static_cast<size_t>(d_pad));
    normalize_and_pad_query(query.data(), std::min(D, static_cast<int>(query.size())), D,
                            static_cast<size_t>(d_pad), is_angular_, q_work.data());
    if (srht_) srht_->apply(q_work.data(), q_rot.data());
    else std::copy(q_work.begin(), q_work.end(), q_rot.begin());

    const bool has_gen1 = ring.target_gen.load(std::memory_order_acquire) > 0;
    const bool use_sym = p3_state_->symphony_dynamic && p3_state_->sym_arena.N == N && !has_gen1;

    thread_local rabitq::QueryPrep qp0, qp1;
    rabitq::prepare_query(q_rot.data(), ring.slots[0].centroid.data(), d_pad, p3_state_->bits, qp0, use_sym);
    if (has_gen1) {
        rabitq::prepare_query(q_rot.data(), ring.slots[1].centroid.data(), d_pad, p3_state_->bits, qp1, false);
    }

    auto score_node = [&](uint32_t id, float& out_est, float& out_lb) __attribute__((always_inline)) {
        if (!has_gen1) {
            rabitq::dist_single(s0.codes.data() + static_cast<size_t>(id) * s0.code_bytes,
                                s0.metas[id], qp0, out_est, out_lb);
            return;
        }
        const uint32_t g = ring.activeGenForNode(id);
        const auto& st = ring.slots[g & 1u];
        const auto& qp = ((g & 1u) == 0) ? qp0 : qp1;
        rabitq::dist_single(st.codes.data() + static_cast<size_t>(id) * st.code_bytes,
                            st.metas[id], qp, out_est, out_lb);
    };

    const int ef = std::max(k, params.ef > 0 ? params.ef : k * 2);
    const int rerank_n = std::max(k, params.rerank_n > 0 ? params.rerank_n : k * std::max(1, params.rerank_factor));
    const size_t efs = static_cast<size_t>(std::max(ef, rerank_n));

    thread_local TlsVisitedState vtls;
    ScopedVisitedBitset visited(vtls, N);
    using CandEntry = std::pair<float, uint32_t>;
    struct ResEntry {
        float est;
        float lb;
        uint32_t id;
        bool operator<(const ResEntry& o) const noexcept { return est < o.est; }
    };
    thread_local std::vector<CandEntry> cand;
    thread_local std::vector<ResEntry> res;
    cand.clear();
    res.clear();
    auto cand_push = [&](CandEntry e) { cand.push_back(e); std::push_heap(cand.begin(), cand.end(), std::greater<CandEntry>{}); };
    auto res_push  = [&](ResEntry e)  { res.push_back(e);  std::push_heap(res.begin(), res.end()); };
    auto try_visit = [&](uint32_t u, float est, float lb) {
        if (res.size() < efs || est < res.front().est) {
            cand_push({est, u});
            res_push({est, lb, u});
            if (res.size() > efs) { std::pop_heap(res.begin(), res.end()); res.pop_back(); }
        }
    };
    auto seed = [&](uint32_t id) {
        if (id >= N || graph_->isTombstone(id) || visited.test_and_set(id)) return;
        float est = 0.f, lb = 0.f;
        score_node(id, est, lb);
        cand_push({est, id});
        res_push({est, lb, id});
        if (res.size() > efs) { std::pop_heap(res.begin(), res.end()); res.pop_back(); }
    };

    for (uint32_t ep : entry_points_) seed(ep);
    if (cand.empty()) {
        for (uint32_t i = 0; i < N; ++i) {
            if (!graph_->isTombstone(i)) { seed(i); break; }
        }
    }

    while (!cand.empty()) {
        const CandEntry top = cand.front();
        std::pop_heap(cand.begin(), cand.end(), std::greater<CandEntry>{});
        cand.pop_back();
        if (res.size() >= efs && top.first > res.front().est) break;
        const uint32_t x = top.second;

        if (use_sym && !graph_->hasAnyOverflow()) {
            const auto& arena = p3_state_->sym_arena;
            alignas(64) float est32[32], lb32[32];
            arena.score32(x, qp0, est32, lb32);
            const uint32_t vm = arena.valid_mask[x];
            const uint32_t* nids = arena.nbr_ids.data() + static_cast<size_t>(x) * 32;
            uint32_t mask = vm;
            while (mask) {
                const int s = std::countr_zero(mask);
                mask &= mask - 1u;
                const uint32_t u = nids[s];
                if (u >= N || graph_->isTombstone(u) || visited.test_and_set(u)) continue;
                try_visit(u, est32[s], lb32[s]);
            }
        } else {
            auto expand_list = [&](const SoAGraph::NeighborView& view) {
                uint32_t todo[64];
                int nt = 0;
                auto flush_todo = [&]() {
                    if (nt == 0) return;
                    if (!has_gen1) {
                        const uint8_t* base_c = s0.codes.data();
                        const size_t cb = static_cast<size_t>(s0.code_bytes);
                        const rabitq::QuantMeta* base_m = s0.metas.data();
                        for (int i = 0; i < nt; ++i) {
                            if (i + 4 < nt) {
                                const uint32_t pid = todo[i + 4];
                                __builtin_prefetch(base_c + static_cast<size_t>(pid) * cb, 0, 1);
                                __builtin_prefetch(base_m + pid, 0, 1);
                            }
                            float est = 0.f, lb = 0.f;
                            const uint32_t uid = todo[i];
                            rabitq::dist_single(base_c + static_cast<size_t>(uid) * cb, base_m[uid], qp0, est, lb);
                            try_visit(uid, est, lb);
                        }
                    } else {
                        for (int i = 0; i < nt; ++i) {
                            float est = 0.f, lb = 0.f;
                            score_node(todo[i], est, lb);
                            try_visit(todo[i], est, lb);
                        }
                    }
                    nt = 0;
                };
                for (uint32_t u : view) {
                    if (u >= N || graph_->isTombstone(u) || visited.test_and_set(u)) continue;
                    todo[nt++] = u;
                    if (!has_gen1) {
                        __builtin_prefetch(s0.codes.data() + static_cast<size_t>(u) * s0.code_bytes, 0, 1);
                    }
                    if (nt == 64) flush_todo();
                }
                flush_todo();
            };
            expand_list(graph_->getNeighbors(x));
            if (graph_->hasAnyOverflow()) {
                expand_list(graph_->getOverflow(x));
            }
        }
    }

    std::sort(res.begin(), res.end());
    const int n_rr = std::min<int>(rerank_n, static_cast<int>(res.size()));
    std::vector<SearchResult> exact;
    exact.reserve(static_cast<size_t>(p3_state_->error_bound_pruning ? k : n_rr));
    auto exact_max_cmp = [](const SearchResult& a, const SearchResult& b) {
        return a.distance < b.distance;
    };
    float kth_exact = std::numeric_limits<float>::max();
    if (!p3_state_->error_bound_pruning && !raw_flat_.empty()) {
        const uint16_t* rf = raw_flat_.data();
        const size_t stride = static_cast<size_t>(D);
        int i = 0;
        for (; i + 8 <= n_rr; i += 8) {
            const uint16_t* ptrs[8];
            for (int b = 0; b < 8; ++b) {
                ptrs[b] = rf + static_cast<size_t>(res[static_cast<size_t>(i + b)].id) * stride;
                if (i + 8 + b < n_rr) {
                    __builtin_prefetch(rf + static_cast<size_t>(res[static_cast<size_t>(i + 8 + b)].id) * stride, 0, 1);
                }
            }
            float out8[8];
            eval_fp16_metric_8x(q_work.data(),
                                ptrs[0], ptrs[1], ptrs[2], ptrs[3],
                                ptrs[4], ptrs[5], ptrs[6], ptrs[7],
                                D, is_angular_, is_inner_product_, out8);
            for (int b = 0; b < 8; ++b) {
                const auto& re = res[static_cast<size_t>(i + b)];
                const uint32_t ext_id = (re.id < id_to_external_.size()) ? id_to_external_[re.id] : re.id;
                exact.push_back(SearchResult{ext_id, out8[b], re.est});
            }
        }
        for (; i < n_rr; ++i) {
            const auto& re = res[static_cast<size_t>(i)];
            float ed = evalExactStoreDist(q_work.data(), re.id);
            if (ed == std::numeric_limits<float>::max()) ed = re.est;
            const uint32_t ext_id = (re.id < id_to_external_.size()) ? id_to_external_[re.id] : re.id;
            exact.push_back(SearchResult{ext_id, ed, re.est});
        }
    } else {
        for (int i = 0; i < n_rr; ++i) {
            const auto& re = res[static_cast<size_t>(i)];
            if (p3_state_->error_bound_pruning && static_cast<int>(exact.size()) >= k &&
                re.lb > kth_exact) {
                continue;
            }
            float ed = evalExactStoreDist(q_work.data(), re.id);
            if (ed == std::numeric_limits<float>::max()) ed = re.est;
            const uint32_t ext_id = (re.id < id_to_external_.size()) ? id_to_external_[re.id] : re.id;
            const SearchResult sr{ext_id, ed, re.est};
            if (p3_state_->error_bound_pruning) {
                if (static_cast<int>(exact.size()) < k) {
                    exact.push_back(sr);
                    if (static_cast<int>(exact.size()) == k) {
                        std::make_heap(exact.begin(), exact.end(), exact_max_cmp);
                        kth_exact = exact.front().distance;
                    }
                } else if (ed < kth_exact) {
                    std::pop_heap(exact.begin(), exact.end(), exact_max_cmp);
                    exact.back() = sr;
                    std::push_heap(exact.begin(), exact.end(), exact_max_cmp);
                    kth_exact = exact.front().distance;
                }
            } else {
                exact.push_back(sr);
            }
        }
    }
    std::sort(exact.begin(), exact.end(), exact_max_cmp);
    if (static_cast<int>(exact.size()) > k) exact.resize(static_cast<size_t>(k));
    if (!is_inner_product_) {
        for (auto& r : exact) r.distance = std::sqrt(std::max(0.0f, r.distance));
    }
    ctx.final_results = exact;
    return exact;
}

} // namespace ArcFlare
