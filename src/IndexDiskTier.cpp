#include "arcflare/Index.hpp"
#include "arcflare/DiskRawStore.hpp"
#include "arcflare/QueryNorm.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/TlsVisited.hpp"
#include "IndexInternal.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <shared_mutex>
#include <stdexcept>

namespace ArcFlare {

void ArcFlareIndex::enableMmapRawStore(const std::string& path) {
    if (!graph_) throw std::runtime_error("enableMmapRawStore: no graph");
    std::unique_lock<std::shared_mutex> lock = graph_->lockExclusive();
    ensureRawFp16();
    const size_t N = graph_->size();
    const int D = prop_.dimension;
    auto store = std::make_shared<DiskRawStore>();
    store->createFromRaw(path, D, raw_flat_.empty() ? nullptr : raw_flat_.data(), N);
    disk_raw_store_ = std::move(store);
    freeVecMem(raw_flat_);
}

std::vector<SearchResult> ArcFlareIndex::searchDiskRerank(const std::vector<float>& query,
                                                          const SearchParameters& params, SearchContext& ctx) const {
    if (!disk_raw_store_) return search(query, params, ctx);
    std::shared_lock<std::shared_mutex> lock(graph_->mutex());
    const int k = params.k;
    if (k <= 0) return {};
    const size_t N = graph_->size();
    const int D = prop_.dimension;
    if (N == 0) return {};

    thread_local std::vector<float> q_work;
    q_work.resize(static_cast<size_t>(D));
    normalize_and_pad_query(query.data(), std::min(D, static_cast<int>(query.size())), D, static_cast<size_t>(D),
                            is_angular_, q_work.data());
    const float* q_ptr = q_work.data();

    const int ef = std::max(k, params.ef > 0 ? params.ef : k * 2);
    const int rerank_n = std::max(k, params.rerank_n > 0 ? params.rerank_n : k * std::max(1, params.rerank_factor));
    const size_t efs = static_cast<size_t>(std::max(ef, rerank_n));
    const bool use_sq4u = hasSQ4U() && !is_inner_product_ && sq4u_rec_.size() >= N * static_cast<size_t>(sq4u_stride_);

    thread_local std::vector<int8_t, AlignedAlloc<int8_t, 64>> qbuf;
    const int8_t* qperm = nullptr;
    int32_t qq2 = 0;
    if (use_sq4u) {
        prepareSq4uQueryFloat(q_ptr, qbuf, qq2);
        qperm = qbuf.data();
    }

    const DiskRawStore::Snapshot snap = disk_raw_store_->snapshot();
    auto disk_exact = [&](uint32_t id) -> float {
        const uint16_t* vp = snap.rowPtr(id);
        if (!vp) return std::numeric_limits<float>::max();
        return eval_fp16_metric(q_ptr, vp, D, is_angular_, is_inner_product_);
    };

    thread_local TlsVisitedState vtls;
    ScopedVisitedBitset visited(vtls, N);
    using Entry = std::pair<float, uint32_t>;
    thread_local std::vector<Entry> cand, res;
    cand.clear();
    res.clear();
    if (cand.capacity() < efs * 2) cand.reserve(efs * 2);
    if (res.capacity() < efs + 1) res.reserve(efs + 1);
    auto alive = [&](uint32_t id) { return id < N && !graph_->isTombstone(id); };
    auto seed = [&](uint32_t id, float d) {
        if (!alive(id) || visited.test_and_set(id)) return;
        cand.push_back({d, id});
        std::push_heap(cand.begin(), cand.end(), std::greater<Entry>{});
        res.push_back({d, id});
        std::push_heap(res.begin(), res.end());
    };

    bool seeded = false;
    if (params.hnsw_seed && hasHnswUpper() && !upper_has_tombstones_ && use_sq4u) {
        if (hnsw_upper_.hasDense() &&
            upper_sq4u_codes_.size() >= hnsw_upper_.dense().uid_to_gid.size() * static_cast<size_t>(sq4u_stride_)) {
            const uint8_t* up_base = upper_sq4u_codes_.data();
            auto pf_row = [&](uint32_t uid) {
                __builtin_prefetch(up_base + static_cast<size_t>(uid) * sq4u_stride_, 0, 1);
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
            auto pf_row = [&](uint32_t id) { __builtin_prefetch(sq4uAt(id), 0, 1); };
            auto d1 = [&](uint32_t id) { return sq4uDist1(id, qperm, qq2); };
            auto dN = [&](const uint32_t* ids, int cnt, float* o) { sq4uDistN(ids, cnt, qperm, qq2, o); };
            const auto r = hnsw_upper_.descendBatch(d1, dN, pf_row, alive);
            if (r.id != HnswUpper::kNone) {
                seed(r.id, r.dist);
                seeded = true;
            }
        }
    }
    if (!seeded) {
        for (uint32_t ep : entry_points_) {
            if (alive(ep)) seed(ep, use_sq4u ? sq4uDist1(ep, qperm, qq2) : disk_exact(ep));
        }
        if (cand.empty()) {
            for (uint32_t i = 0; i < N; ++i) {
                if (!graph_->isTombstone(i)) {
                    seed(i, use_sq4u ? sq4uDist1(i, qperm, qq2) : disk_exact(i));
                    break;
                }
            }
        }
    }

    thread_local std::vector<uint32_t> batch_ids;
    thread_local std::vector<float> batch_dists;
    batch_ids.clear();
    batch_dists.clear();
    runColdBestFirstBeam(
        efs, cand, res, batch_ids, batch_dists, [&](uint32_t next_id) { graph_->prefetchAdjacency(next_id); },
        [&](uint32_t x, std::vector<uint32_t>& out_ids) {
            for (uint32_t u : graph_->getNeighbors(x)) {
                if (!alive(u) || visited.test_and_set(u)) continue;
                out_ids.push_back(u);
            }
            if (graph_->hasAnyOverflow()) {
                for (uint32_t u : graph_->getOverflow(x)) {
                    if (!alive(u) || visited.test_and_set(u)) continue;
                    out_ids.push_back(u);
                }
            }
        },
        [&](const uint32_t* ids, int cnt, float* out_d) {
            if (use_sq4u) {
                sq4uDistN(ids, cnt, qperm, qq2, out_d);
            } else {
                disk_raw_store_->prefetchBatch(ids, cnt);
                int bi = 0;
                for (; bi + 8 <= cnt; bi += 8) {
                    const uint16_t* vp[8];
                    bool ok8 = true;
                    for (int b = 0; b < 8; ++b) {
                        vp[b] = snap.rowPtr(ids[bi + b]);
                        if (!vp[b]) {
                            ok8 = false;
                            break;
                        }
                    }
                    if (!ok8) break;
                    eval_fp16_metric_8x(q_ptr, vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], D, is_angular_,
                                        is_inner_product_, out_d + bi);
                }
                for (; bi + 4 <= cnt; bi += 4) {
                    const uint16_t* vp[4];
                    bool ok4 = true;
                    for (int b = 0; b < 4; ++b) {
                        vp[b] = snap.rowPtr(ids[bi + b]);
                        if (!vp[b]) {
                            ok4 = false;
                            break;
                        }
                    }
                    if (!ok4) break;
                    eval_fp16_metric_4x(q_ptr, vp[0], vp[1], vp[2], vp[3], D, is_angular_, is_inner_product_,
                                        out_d + bi);
                }
                for (; bi < cnt; ++bi) out_d[bi] = disk_exact(ids[bi]);
            }
        });

    const int n_rr = std::min<int>(rerank_n, static_cast<int>(res.size()));
    thread_local std::vector<std::pair<uint32_t, float>> rr_pairs;
    thread_local std::vector<uint32_t> rr_ids;
    rr_pairs.clear();
    rr_ids.clear();
    if (rr_pairs.capacity() < static_cast<size_t>(n_rr)) rr_pairs.reserve(static_cast<size_t>(n_rr));
    if (rr_ids.capacity() < static_cast<size_t>(n_rr)) rr_ids.reserve(static_cast<size_t>(n_rr));
    for (int i = 0; i < n_rr; ++i)
        rr_pairs.push_back({res[static_cast<size_t>(i)].second, res[static_cast<size_t>(i)].first});
    if (n_rr >= 64 && disk_raw_store_->size() > 65536) {
        std::sort(rr_pairs.begin(), rr_pairs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    for (int i = 0; i < n_rr; ++i) rr_ids.push_back(rr_pairs[static_cast<size_t>(i)].first);
    disk_raw_store_->prefetchBatch(rr_ids.data(), n_rr);

    std::vector<SearchResult> exact;
    exact.reserve(static_cast<size_t>(n_rr));
    for (int pf = 0; pf < std::min(n_rr, 8); ++pf) {
        if (const uint16_t* p = snap.rowPtr(rr_ids[static_cast<size_t>(pf)])) __builtin_prefetch(p, 0, 1);
    }
    int ri = 0;
    for (; ri + 8 <= n_rr; ri += 8) {
        for (int pf = 0; pf < 8 && ri + 8 + pf < n_rr; ++pf) {
            if (const uint16_t* p = snap.rowPtr(rr_ids[static_cast<size_t>(ri + 8 + pf)])) __builtin_prefetch(p, 0, 1);
        }
        const uint16_t* vp[8];
        bool all_ok = true;
        for (int b = 0; b < 8; ++b) {
            vp[b] = snap.rowPtr(rr_ids[static_cast<size_t>(ri + b)]);
            if (!vp[b]) {
                all_ok = false;
                break;
            }
        }
        if (!all_ok) break;
        float d8[8];
        eval_fp16_metric_8x(q_ptr, vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], D, is_angular_,
                            is_inner_product_, d8);
        for (int b = 0; b < 8; ++b) {
            const uint32_t id = rr_ids[static_cast<size_t>(ri + b)];
            const uint32_t ext_id = (id < id_to_external_.size()) ? id_to_external_[id] : id;
            exact.push_back({ext_id, d8[b], rr_pairs[static_cast<size_t>(ri + b)].second});
        }
    }
    for (; ri + 4 <= n_rr; ri += 4) {
        const uint16_t* vp[4];
        bool all_ok = true;
        for (int b = 0; b < 4; ++b) {
            vp[b] = snap.rowPtr(rr_ids[static_cast<size_t>(ri + b)]);
            if (!vp[b]) {
                all_ok = false;
                break;
            }
        }
        if (!all_ok) break;
        float d4[4];
        eval_fp16_metric_4x(q_ptr, vp[0], vp[1], vp[2], vp[3], D, is_angular_, is_inner_product_, d4);
        for (int b = 0; b < 4; ++b) {
            const uint32_t id = rr_ids[static_cast<size_t>(ri + b)];
            const uint32_t ext_id = (id < id_to_external_.size()) ? id_to_external_[id] : id;
            exact.push_back({ext_id, d4[b], rr_pairs[static_cast<size_t>(ri + b)].second});
        }
    }
    for (; ri < n_rr; ++ri) {
        const uint32_t id = rr_ids[static_cast<size_t>(ri)];
        const uint32_t ext_id = (id < id_to_external_.size()) ? id_to_external_[id] : id;
        exact.push_back({ext_id, disk_exact(id), rr_pairs[static_cast<size_t>(ri)].second});
    }
    if (static_cast<int>(exact.size()) > k) {
        std::partial_sort(exact.begin(), exact.begin() + k, exact.end(),
                          [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance; });
        exact.resize(static_cast<size_t>(k));
    } else {
        std::sort(exact.begin(), exact.end(),
                  [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance; });
    }
    if (!is_inner_product_) {
        for (auto& r : exact) r.distance = std::sqrt(std::max(0.0f, r.distance));
    }
    ctx.final_results = exact;
    return exact;
}

} // namespace ArcFlare
