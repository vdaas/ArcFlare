#include "arcflare/Index.hpp"
#include "arcflare/QueryNorm.hpp"
#include "arcflare/RaBitQ.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/TlsVisited.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <shared_mutex>
#include <stdexcept>
#ifdef _OPENMP
#  include <omp.h>
#endif

namespace ArcFlare {

struct ArcFlareIndex::Phase3State {
    bool                                        has_rabitq = false;
    int                                         bits = 2;
    bool                                        symphony_dynamic = false;
    bool                                        pdx_rerank = false;
    bool                                        error_bound_pruning = false;
    rabitq::QuantizerRing                       qring;
    std::vector<rabitq::MutableSymBlock32>      sym_blocks;
    std::vector<rabitq::PdxBlock32>             pdx_blocks;
    std::vector<uint16_t>                       sq4u_err_norm;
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
        p3_state_->sym_blocks.resize(N);
        for (size_t i = 0; i < N; ++i) {
            auto& blk = p3_state_->sym_blocks[i];
            blk.init(store.d_pad, store.bits);
            const auto nb = graph_->getNeighbors(static_cast<uint32_t>(i));
            const int lim = std::min<int>(32, static_cast<int>(nb.size()));
            for (int s = 0; s < lim; ++s) {
                const uint32_t u = nb[static_cast<size_t>(s)];
                if (u < N) {
                    blk.insertSlot(s, u, store.codes.data() + static_cast<size_t>(u) * store.code_bytes,
                                   store.metas[u]);
                }
            }
        }
    }
}

void ArcFlareIndex::enablePdxRerank(bool on) {
    if (!p3_state_) p3_state_ = std::make_shared<Phase3State>();
    p3_state_->pdx_rerank = on;
    if (on && graph_ && !raw_flat_.empty()) {
        const size_t N = graph_->size();
        const int D = prop_.dimension;
        const size_t nb = (N + 31) / 32;
        p3_state_->pdx_blocks.resize(nb);
        std::vector<float> tmp(static_cast<size_t>(D));
        for (size_t b = 0; b < nb; ++b) {
            p3_state_->pdx_blocks[b].init(D);
            for (int s = 0; s < 32; ++s) {
                const size_t id = b * 32 + static_cast<size_t>(s);
                if (id >= N) break;
                const uint16_t* row = raw_flat_.data() + id * static_cast<size_t>(D);
                decode_fp16_row(row, tmp.data(), D);
                p3_state_->pdx_blocks[b].setVec(s, static_cast<uint32_t>(id), tmp.data());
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
                std::fill(t.begin(), t.end(), 0.0f);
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

    std::vector<float> q_work(static_cast<size_t>(d_pad), 0.0f), q_rot(static_cast<size_t>(d_pad), 0.0f);
    normalize_and_pad_query(query.data(), std::min(D, static_cast<int>(query.size())), D,
                            static_cast<size_t>(d_pad), is_angular_, q_work.data());
    if (srht_) srht_->apply(q_work.data(), q_rot.data());
    else std::copy(q_work.begin(), q_work.end(), q_rot.begin());

    rabitq::QueryPrep qp0, qp1;
    rabitq::prepare_query(q_rot.data(), ring.slots[0].centroid.data(), d_pad, p3_state_->bits, qp0);
    const bool has_gen1 = ring.target_gen.load(std::memory_order_acquire) > 0;
    if (has_gen1) {
        rabitq::prepare_query(q_rot.data(), ring.slots[1].centroid.data(), d_pad, p3_state_->bits, qp1);
    }

    auto score_node = [&](uint32_t id, float& out_est, float& out_lb) {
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
    using Entry = std::pair<float, uint32_t>;
    std::vector<Entry> cand, res;
    std::vector<float> lb_map(N, std::numeric_limits<float>::max());
    auto cand_push = [&](Entry e) { cand.push_back(e); std::push_heap(cand.begin(), cand.end(), std::greater<Entry>{}); };
    auto res_push  = [&](Entry e) { res.push_back(e);  std::push_heap(res.begin(), res.end()); };
    auto try_visit = [&](uint32_t u, float est, float lb) {
        lb_map[u] = lb;
        if (res.size() < efs || est < res.front().first) {
            cand_push({est, u});
            res_push({est, u});
            if (res.size() > efs) { std::pop_heap(res.begin(), res.end()); res.pop_back(); }
        }
    };
    auto seed = [&](uint32_t id) {
        if (id >= N || graph_->isTombstone(id) || visited.test_and_set(id)) return;
        float est = 0.f, lb = 0.f;
        score_node(id, est, lb);
        lb_map[id] = lb;
        cand_push({est, id});
        res_push({est, id});
    };

    for (uint32_t ep : entry_points_) seed(ep);
    if (cand.empty()) {
        for (uint32_t i = 0; i < N; ++i) {
            if (!graph_->isTombstone(i)) { seed(i); break; }
        }
    }

    const bool use_sym = p3_state_->symphony_dynamic && p3_state_->sym_blocks.size() == N && !has_gen1;
    while (!cand.empty()) {
        const Entry top = cand.front();
        std::pop_heap(cand.begin(), cand.end(), std::greater<Entry>{});
        cand.pop_back();
        if (res.size() >= efs && top.first > res.front().first) break;
        const uint32_t x = top.second;

        if (use_sym && !graph_->hasAnyOverflow()) {
            const auto& blk = p3_state_->sym_blocks[x];
            alignas(32) float est32[32], lb32[32];
            blk.score32(qp0, est32, lb32);
            for (int s = 0; s < 32; ++s) {
                if (!((blk.valid_mask >> s) & 1u)) continue;
                const uint32_t u = blk.nbr_ids[static_cast<size_t>(s)];
                if (u >= N || graph_->isTombstone(u) || visited.test_and_set(u)) continue;
                try_visit(u, est32[s], lb32[s]);
            }
        } else {
            auto expand_list = [&](const SoAGraph::NeighborView& view) {
                for (uint32_t u : view) {
                    if (u >= N || graph_->isTombstone(u) || visited.test_and_set(u)) continue;
                    float est = 0.f, lb = 0.f;
                    score_node(u, est, lb);
                    try_visit(u, est, lb);
                }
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
    exact.reserve(static_cast<size_t>(n_rr));
    float kth_exact = std::numeric_limits<float>::max();
    for (int i = 0; i < n_rr; ++i) {
        const uint32_t id = res[static_cast<size_t>(i)].second;
        if (p3_state_->error_bound_pruning && static_cast<int>(exact.size()) >= k &&
            lb_map[id] > kth_exact) {
            continue;
        }
        float ed = evalExactStoreDist(q_work.data(), id);
        if (ed == std::numeric_limits<float>::max()) ed = res[static_cast<size_t>(i)].first;
        const uint32_t ext_id = (id < id_to_external_.size()) ? id_to_external_[id] : id;
        exact.push_back({ext_id, ed, res[static_cast<size_t>(i)].first});
        if (p3_state_->error_bound_pruning && static_cast<int>(exact.size()) >= k) {
            std::sort(exact.begin(), exact.end(), [](const SearchResult& a, const SearchResult& b) {
                return a.distance < b.distance;
            });
            kth_exact = exact[static_cast<size_t>(k - 1)].distance;
        }
    }
    std::sort(exact.begin(), exact.end(), [](const SearchResult& a, const SearchResult& b) {
        return a.distance < b.distance;
    });
    if (static_cast<int>(exact.size()) > k) exact.resize(static_cast<size_t>(k));
    if (!is_inner_product_) {
        for (auto& r : exact) r.distance = std::sqrt(std::max(0.0f, r.distance));
    }
    ctx.final_results = exact;
    return exact;
}

} // namespace ArcFlare
