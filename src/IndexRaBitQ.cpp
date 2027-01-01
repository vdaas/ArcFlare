#include "IndexInternal.hpp"
#include "IndexSearchInternal.hpp"
#include "StreamHashInternal.hpp"
#include "arcflare/BinaryIO.hpp"
#include "arcflare/Index.hpp"
#include "arcflare/QueryNorm.hpp"
#include "arcflare/RaBitQ.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/TlsVisited.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <shared_mutex>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ArcFlare {

namespace {

inline bool mark_vis_dirty_rbq(uint32_t id, std::vector<uint64_t, AlignedAlloc<uint64_t, 64>>& vis,
                               std::vector<uint64_t>& vis_dirty) noexcept {
    const size_t w = static_cast<size_t>(id) >> 6;
    const uint64_t bit = 1ULL << (id & 63u);
    uint64_t& word = vis[w];
    if (word & bit) return true;
    word |= bit;
    vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
    return false;
}

} // namespace

struct ArcFlareIndex::Phase3State {
    rabitq::RaBitQFSStore fs;
};

bool ArcFlareIndex::hasRaBitQFS() const noexcept {
    return p3_state_ && p3_state_->fs.ready();
}

bool ArcFlareIndex::hasRaBitQFSNodeCountMismatch() const noexcept {
    return hasRaBitQFS() && graph_ && p3_state_->fs.arena.N != graph_->size();
}

void ArcFlareIndex::buildRaBitQFS(int bits, int d_fs, size_t ram_cap_bytes, bool use_int8_proj) {
    if (!graph_) throw std::runtime_error("buildRaBitQFS: no graph");
    if (bits != 0 && bits != 1 && bits != 2 && bits != 4) {
        throw std::invalid_argument("buildRaBitQFS: bits must be 0 (auto), 1, 2, or 4");
    }
    std::unique_lock<std::shared_mutex> lock = graph_->lockExclusive();
    ensureRawFp16();
    if (!p3_state_) p3_state_ = std::make_shared<Phase3State>();
    const size_t N = graph_->size();
    const int D = prop_.dimension;
    const uint16_t* raw = raw_flat_.data();
    const SoAGraph& g = *graph_;
    const HnswUpper& u = hnsw_upper_;
    p3_state_->fs.build(
        N, D,
        [&](uint32_t id, float* dst) {
            decode_fp16_row(raw + static_cast<size_t>(id) * static_cast<size_t>(D), dst, D);
        },
        [&](uint32_t id) -> size_t { return g.getNeighbors(id).size(); },
        [&](uint32_t id, const uint32_t*& data, size_t& len) {
            const auto nb = g.getNeighbors(id);
            data = nb.data;
            len = nb.size();
        },
        [&](uint32_t id) -> bool { return id < u.off.size() && u.off[id] != HnswUpper::kNone; }, ram_cap_bytes, bits,
        d_fs, use_int8_proj);
}

void ArcFlareIndex::searchRaBitQImpl(const float* query, int qdim, const SearchParameters& params, SearchContext& ctx,
                                     bool acquire_lock, uint32_t* flat_ids, float* flat_dists) const {
    if (!p3_state_ || !p3_state_->fs.ready() || !graph_ || p3_state_->fs.arena.N != graph_->size()) {
        SearchParameters fb = params;
        fb.beam_mode = BeamMode::FP16;
        std::vector<float> qv(query, query + qdim);
        auto res = search(qv, fb, ctx);
        write_flat_topk(res, params.k, flat_ids, flat_dists);
        return;
    }

    std::shared_lock<std::shared_mutex> lock;
    if (acquire_lock) {
        graph_->yieldToWriters();
        lock = std::shared_lock<std::shared_mutex>(graph_->mutex());
    }

    ctx.stats = {};
    ctx.final_results.clear();
    const int k = params.k;
    if (k <= 0) return;
    const size_t N = graph_->size();
    const int D = prop_.dimension;
    if (N == 0 || qdim <= 0) return;

    if (p3_state_->fs.ready() && p3_state_->fs.arena.N == N) {
        thread_local std::vector<float, AlignedAlloc<float, 64>> tl_q_work;
        if (static_cast<int>(tl_q_work.size()) < D) tl_q_work.resize(static_cast<size_t>(D));
        normalize_and_pad_query(query, std::min(D, qdim), D, static_cast<size_t>(D), is_angular_, tl_q_work.data());

        const int ef_req = (params.ef > 0) ? params.ef : k * 2;
        const int lp_ef = std::max(k, ef_req);
        const size_t vis_words = (N + 63u) >> 6;
        bool use_ht = (vis_words >= 512u && lp_ef <= 256);
        const size_t ht_cap = (ef_req <= 64) ? 2048u : 4096u;
        if (use_ht) {
            ctx.vis_ht.reset(ht_cap, N);
        } else {
            clear_dirty_vis_bitset(vis_words, ctx.vis, ctx.vis_dirty);
        }
        auto mark_vis = [&](uint32_t id) __attribute__((always_inline)) -> bool {
            if (use_ht) {
                if (!ctx.vis_ht.can_fit(1)) [[unlikely]] {
                    ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                    use_ht = false;
                    return mark_vis_dirty_rbq(id, ctx.vis, ctx.vis_dirty);
                }
                return ctx.vis_ht.check_and_mark(id);
            }
            return mark_vis_dirty_rbq(id, ctx.vis, ctx.vis_dirty);
        };
        auto alive = [&](uint32_t id)
                         __attribute__((always_inline)) -> bool { return id < N && !graph_->isTombstone(id); };

        rabitq::FsSearchOptions opt;
        opt.k = k;
        opt.ef = ef_req;
        opt.rerank_n =
            params.rerank_n != 0 ? params.rerank_n : (params.rerank_factor > 0 ? k * params.rerank_factor : lp_ef);
        opt.max_visits = params.max_visits;
        opt.term_eps = params.term_eps;
        opt.pf2hop = params.pf2hop;
        opt.is_angular = is_angular_;
        opt.is_inner_product = is_inner_product_;

        const auto& fs = p3_state_->fs;
        rabitq::FsSearchStats fstats;
        rabitq::search_rabitq_fs_single(
            fs, tl_q_work.data(), D, opt, ctx.lp, mark_vis,
            [&](const rabitq::QueryPrepFS& qp, BeamPool& lp) {
                bool seeded = false;
                if (!medoid_router_.empty()) [[unlikely]] {
                    uint32_t seeds[8];
                    const int n_seeds = medoid_router_.select(tl_q_work.data(), 8, seeds);
                    for (int si = 0; si < n_seeds; ++si) {
                        const uint32_t sid = seeds[si];
                        if (!alive(sid) || mark_vis(sid)) continue;
                        const float d = fs.upper_fs_codes.hasNode(sid) ? fs.upper_fs_codes.scoreNode(sid, qp) : 0.0f;
                        lp.insert(sid, d);
                        seeded = true;
                    }
                }
                if (!seeded && params.hnsw_seed && !hnsw_upper_.empty() && !fs.upper_fs_codes.empty() &&
                    !is_inner_product_) {
                    auto sc1 = [&](uint32_t id) { return fs.upper_fs_codes.scoreNode(id, qp); };
                    auto scN = [&](const uint32_t* ids, int cnt, float* ds) {
                        for (int i = 0; i < cnt; ++i) ds[i] = fs.upper_fs_codes.scoreNode(ids[i], qp);
                    };
                    auto pf_u = [&](uint32_t id) { fs.upper_fs_codes.prefetchNode(id); };
                    const auto r = hnsw_upper_.descendBatch(sc1, scN, pf_u, alive);
                    ctx.stats.hnsw_seed_evals = r.evals;
                    if (r.id != HnswUpper::kNone && alive(r.id) && !mark_vis(r.id)) {
                        lp.insert(r.id, r.dist);
                        seeded = true;
                    }
                }
                if (!seeded) {
                    for (uint32_t ep : entry_points_) {
                        if (!alive(ep) || mark_vis(ep)) continue;
                        const float d = fs.upper_fs_codes.hasNode(ep) ? fs.upper_fs_codes.scoreNode(ep, qp) : 0.0f;
                        lp.insert(ep, d);
                    }
                    if (lp.size_ == 0) {
                        for (uint32_t i = 0; i < N; ++i) {
                            if (alive(i) && !mark_vis(i)) {
                                lp.insert(i, 0.0f);
                                break;
                            }
                        }
                    }
                }
            },
            [&](const BeamPool& lp, int rr_n, bool skip_rr, rabitq::FsSearchStats& st) {
                auto& exact = ctx.final_results;
                exact.clear();
                if (skip_rr || raw_flat_.empty()) {
                    const int got = std::min(k, lp.size_);
                    exact.reserve(static_cast<size_t>(got));
                    for (int r = 0; r < got; ++r) {
                        const uint32_t rid = BeamPool::rawid(lp.ids_[r]);
                        exact.push_back(SearchResult{rid, lp.dists_[r], lp.dists_[r]});
                    }
                } else {
                    rabitq::rerank_fs_fp16_early_exit(tl_q_work.data(), raw_flat_.data(), static_cast<size_t>(D),
                                                      is_angular_, is_inner_product_, lp, k, rr_n, exact,
                                                      st.rerank_early_exits);
                }
                const size_t ext_n = id_to_external_.size();
                for (auto& r : exact) {
                    if (!is_inner_product_) r.distance = std::sqrt(std::max(0.0f, r.distance));
                    if (r.id < ext_n) r.id = id_to_external_[r.id];
                }
                if (flat_ids || flat_dists) write_flat_topk(exact, k, flat_ids, flat_dists);
            },
            fstats);
        ctx.stats.visits = fstats.visits;
        ctx.stats.pool = fstats.pool_size;
        return;
    }
    if (lock.owns_lock()) lock.unlock();
    SearchParameters fb = params;
    fb.beam_mode = BeamMode::FP16;
    searchFlat(query, qdim, fb, ctx, flat_ids, flat_dists);
}

std::vector<SearchResult> ArcFlareIndex::searchRaBitQ(const std::vector<float>& query, const SearchParameters& params,
                                                      SearchContext& ctx) const {
    searchRaBitQImpl(query.data(), static_cast<int>(query.size()), params, ctx, true, nullptr, nullptr);
    return std::vector<SearchResult>(ctx.final_results);
}

void ArcFlareIndex::searchBatchRaBitQ(const float* queries, int nq, int dim, const SearchParameters& params,
                                      int n_threads, uint32_t* out_ids, float* out_dists) const {
    if (nq <= 0 || params.k <= 0) return;
    if (!p3_state_ || !p3_state_->fs.ready() || !graph_ || p3_state_->fs.arena.N != graph_->size()) {
        SearchParameters fb = params;
        fb.beam_mode = BeamMode::FP16;
        searchBatchFlat(queries, nq, dim, fb, n_threads, out_ids, out_dists);
        return;
    }
    if (dim < prop_.dimension) {
        throw std::invalid_argument("searchBatchRaBitQ: query dimension mismatch");
    }
    std::shared_lock<std::shared_mutex> batch_lock;
    graph_->yieldToWriters();
    batch_lock = std::shared_lock<std::shared_mutex>(graph_->mutex());

    const int k_out = params.k;
    const int D = prop_.dimension;
    const size_t N = graph_->size();
    const bool use_fs_g4 = p3_state_->fs.ready() && p3_state_->fs.arena.N == N && nq >= 4;
    auto run_fs_g4_chunk = [&](int q_base, SearchContext ctx4[4], std::vector<float, AlignedAlloc<float, 64>> qw4[4]) {
        const auto& fs = p3_state_->fs;
        const int ef_req = (params.ef > 0) ? params.ef : k_out * 2;
        const int lp_ef = std::max(k_out, ef_req);
        const size_t vis_words = (N + 63u) >> 6;
        bool use_ht[4];
        const size_t ht_cap = (ef_req <= 64) ? 2048u : 4096u;
        const float* qptrs[4];
        BeamPool* lps[4];
        for (int g = 0; g < 4; ++g) {
            if (static_cast<int>(qw4[g].size()) < D) qw4[g].resize(static_cast<size_t>(D));
            normalize_and_pad_query(queries + static_cast<size_t>(q_base + g) * dim, D, D, static_cast<size_t>(D),
                                    is_angular_, qw4[g].data());
            qptrs[g] = qw4[g].data();
            lps[g] = &ctx4[g].lp;
            use_ht[g] = (vis_words >= 512u && lp_ef <= 256);
            if (use_ht[g]) {
                ctx4[g].vis_ht.reset(ht_cap, N);
            } else {
                clear_dirty_vis_bitset(vis_words, ctx4[g].vis, ctx4[g].vis_dirty);
            }
        }
        auto alive = [&](uint32_t id)
                         __attribute__((always_inline)) -> bool { return id < N && !graph_->isTombstone(id); };
        auto mark_vis_q = [&](int g, uint32_t id) __attribute__((always_inline)) -> bool {
            if (use_ht[g]) {
                if (!ctx4[g].vis_ht.can_fit(1)) [[unlikely]] {
                    ctx4[g].vis_ht.spill_to_bitset_dirty(vis_words, ctx4[g].vis, ctx4[g].vis_dirty);
                    use_ht[g] = false;
                    return mark_vis_dirty_rbq(id, ctx4[g].vis, ctx4[g].vis_dirty);
                }
                return ctx4[g].vis_ht.check_and_mark(id);
            }
            return mark_vis_dirty_rbq(id, ctx4[g].vis, ctx4[g].vis_dirty);
        };
        rabitq::FsSearchOptions opt;
        opt.k = k_out;
        opt.ef = ef_req;
        opt.rerank_n =
            params.rerank_n != 0 ? params.rerank_n : (params.rerank_factor > 0 ? k_out * params.rerank_factor : lp_ef);
        opt.max_visits = params.max_visits;
        opt.term_eps = params.term_eps;
        opt.pf2hop = params.pf2hop;
        opt.is_angular = is_angular_;
        opt.is_inner_product = is_inner_product_;
        rabitq::FsSearchStats st4[4];
        rabitq::search_rabitq_fs_batch4(
            fs, qptrs, D, opt, lps, mark_vis_q,
            [&](int g, const rabitq::QueryPrepFS& qp, BeamPool& lp) {
                bool seeded = false;
                if (!medoid_router_.empty()) [[unlikely]] {
                    uint32_t seeds[8];
                    const int n_seeds = medoid_router_.select(qw4[g].data(), 8, seeds);
                    for (int si = 0; si < n_seeds; ++si) {
                        const uint32_t sid = seeds[si];
                        if (!alive(sid) || mark_vis_q(g, sid)) continue;
                        const float d = fs.upper_fs_codes.hasNode(sid) ? fs.upper_fs_codes.scoreNode(sid, qp) : 0.0f;
                        lp.insert(sid, d);
                        seeded = true;
                    }
                }
                if (!seeded && params.hnsw_seed && !hnsw_upper_.empty() && !fs.upper_fs_codes.empty() &&
                    !is_inner_product_) {
                    auto sc1 = [&](uint32_t id) { return fs.upper_fs_codes.scoreNode(id, qp); };
                    auto scN = [&](const uint32_t* ids, int cnt, float* ds) {
                        for (int i = 0; i < cnt; ++i) ds[i] = fs.upper_fs_codes.scoreNode(ids[i], qp);
                    };
                    auto pf_u = [&](uint32_t id) { fs.upper_fs_codes.prefetchNode(id); };
                    const auto r = hnsw_upper_.descendBatch(sc1, scN, pf_u, alive);
                    if (r.id != HnswUpper::kNone && alive(r.id) && !mark_vis_q(g, r.id)) {
                        lp.insert(r.id, r.dist);
                        seeded = true;
                    }
                }
                if (!seeded) {
                    for (uint32_t ep : entry_points_) {
                        if (!alive(ep) || mark_vis_q(g, ep)) continue;
                        const float d = fs.upper_fs_codes.hasNode(ep) ? fs.upper_fs_codes.scoreNode(ep, qp) : 0.0f;
                        lp.insert(ep, d);
                    }
                    if (lp.size_ == 0) {
                        for (uint32_t i = 0; i < N; ++i) {
                            if (alive(i) && !mark_vis_q(g, i)) {
                                lp.insert(i, 0.0f);
                                break;
                            }
                        }
                    }
                }
            },
            [&](int g, const BeamPool& lp, int rr_n, bool skip_rr, rabitq::FsSearchStats& st) {
                auto& exact = ctx4[g].final_results;
                exact.clear();
                if (skip_rr || raw_flat_.empty()) {
                    const int got = std::min(k_out, lp.size_);
                    exact.reserve(static_cast<size_t>(got));
                    for (int r = 0; r < got; ++r) {
                        exact.push_back(SearchResult{BeamPool::rawid(lp.ids_[r]), lp.dists_[r], lp.dists_[r]});
                    }
                } else {
                    rabitq::rerank_fs_fp16_early_exit(qw4[g].data(), raw_flat_.data(), static_cast<size_t>(D),
                                                      is_angular_, is_inner_product_, lp, k_out, rr_n, exact,
                                                      st.rerank_early_exits);
                }
                const size_t ext_n = id_to_external_.size();
                for (auto& r : exact) {
                    if (!is_inner_product_) r.distance = std::sqrt(std::max(0.0f, r.distance));
                    if (r.id < ext_n) r.id = id_to_external_[r.id];
                }
                const int qi = q_base + g;
                if (out_ids || out_dists) {
                    write_flat_topk(exact, k_out, out_ids ? (out_ids + static_cast<size_t>(qi) * k_out) : nullptr,
                                    out_dists ? (out_dists + static_cast<size_t>(qi) * k_out) : nullptr);
                }
            },
            st4);
    };

#ifdef _OPENMP
    const int nt = resolveSearchThreads(n_threads);
#pragma omp parallel num_threads(nt)
    {
        thread_local SearchContext ctx;
        thread_local SearchContext ctx4[4];
        thread_local std::vector<float, AlignedAlloc<float, 64>> qw4[4];
        if (use_fs_g4) {
            const int n4 = nq & ~3;
#pragma omp for schedule(dynamic, 4)
            for (int q = 0; q < n4; q += 4) run_fs_g4_chunk(q, ctx4, qw4);
#pragma omp for schedule(dynamic, 1)
            for (int q = n4; q < nq; ++q) {
                searchRaBitQImpl(queries + static_cast<size_t>(q) * dim, dim, params, ctx, false,
                                 out_ids ? (out_ids + static_cast<size_t>(q) * k_out) : nullptr,
                                 out_dists ? (out_dists + static_cast<size_t>(q) * k_out) : nullptr);
            }
        } else {
#pragma omp for schedule(dynamic, 16)
            for (int q = 0; q < nq; ++q) {
                searchRaBitQImpl(queries + static_cast<size_t>(q) * dim, dim, params, ctx, false,
                                 out_ids ? (out_ids + static_cast<size_t>(q) * k_out) : nullptr,
                                 out_dists ? (out_dists + static_cast<size_t>(q) * k_out) : nullptr);
            }
        }
    }
#else
    thread_local SearchContext ctx;
    if (use_fs_g4) {
        thread_local SearchContext ctx4[4];
        thread_local std::vector<float, AlignedAlloc<float, 64>> qw4[4];
        const int n4 = nq & ~3;
        for (int q = 0; q < n4; q += 4) run_fs_g4_chunk(q, ctx4, qw4);
        for (int q = n4; q < nq; ++q) {
            searchRaBitQImpl(queries + static_cast<size_t>(q) * dim, dim, params, ctx, false,
                             out_ids ? (out_ids + static_cast<size_t>(q) * k_out) : nullptr,
                             out_dists ? (out_dists + static_cast<size_t>(q) * k_out) : nullptr);
        }
    } else {
        for (int q = 0; q < nq; ++q) {
            searchRaBitQImpl(queries + static_cast<size_t>(q) * dim, dim, params, ctx, false,
                             out_ids ? (out_ids + static_cast<size_t>(q) * k_out) : nullptr,
                             out_dists ? (out_dists + static_cast<size_t>(q) * k_out) : nullptr);
        }
    }
#endif
}

void ArcFlareIndex::syncRaBitQAfterReorder() {
    if (!p3_state_ || !p3_state_->fs.ready()) return;
    const int bits = p3_state_->fs.cfg.bits;
    const int d_fs = p3_state_->fs.cfg.d_fs;
    const bool use_i8 = p3_state_->fs.use_int8_proj;
    buildRaBitQFS(bits, d_fs, coloc_ram_cap_bytes_, use_i8);
}

__attribute__((noinline, cold)) void ArcFlareIndex::saveRaBitQFS(const std::string& dir) const {
    const std::string path = dir + "/mt_rabitqfs.bin";
    if (!hasRaBitQFS() || !graph_) {
        io::remove_if_exists(path);
        return;
    }
    const auto& fs = p3_state_->fs;
    io::AtomicOutFile out(path, "saveRaBitQFS", size_t{1} << 20);
    std::ofstream& file = out.stream();
    detail::StreamHash hash;
    detail::HashingOutBuf hashing(file.rdbuf(), hash);
    std::ostream os(&hashing);

    auto wr = [&](const auto& v) { io::write_pod(os, v); };
    auto wr_vec = [&](const auto& vec) {
        const uint64_t n = static_cast<uint64_t>(vec.size());
        wr(n);
        if (n > 0) io::write_span(os, vec.data(), static_cast<size_t>(n));
    };

    constexpr uint32_t kMagic = 0x53465152u; // "RQFS"
    constexpr uint32_t kVer = 1u;
    const uint64_t n = static_cast<uint64_t>(graph_->size());
    const uint64_t fp = rawFingerprint();
    wr(kMagic);
    wr(kVer);
    wr(n);
    wr(fp);

    // FsConfig
    wr(static_cast<int32_t>(fs.cfg.dim_in));
    wr(static_cast<int32_t>(fs.cfg.d_fs));
    wr(static_cast<int32_t>(fs.cfg.bits));
    wr(static_cast<int32_t>(fs.cfg.n_groups));
    wr(static_cast<uint8_t>(fs.cfg.use_pca ? 1 : 0));
    wr(static_cast<uint64_t>(fs.cfg.node_code_bytes));
    wr(static_cast<uint64_t>(fs.cfg.block_code_bytes));
    wr(static_cast<uint64_t>(fs.cfg.header_bytes_fp16));
    wr(static_cast<uint64_t>(fs.cfg.header_bytes_fp32));

    // Store scalars
    wr(static_cast<uint8_t>(fs.use_int8_proj ? 1 : 0));
    wr(fs.max_abs_meta);

    // BlockOrthogonalTransform
    wr(static_cast<int32_t>(fs.orth.dim_in));
    wr(static_cast<int32_t>(fs.orth.d_pad));
    wr(static_cast<int32_t>(fs.orth.n_blocks));
    wr_vec(fs.orth.s1_scaled);
    wr_vec(fs.orth.s2_scaled);
    wr_vec(fs.orth.s3_scaled);

    // FusedProjFS
    wr(static_cast<int32_t>(fs.proj.dim_in));
    wr(static_cast<int32_t>(fs.proj.d_fs));
    wr(static_cast<int32_t>(fs.proj.c_pad));
    wr(static_cast<uint8_t>(fs.proj.initialized ? 1 : 0));
    wr(static_cast<uint8_t>(fs.proj.used_pca ? 1 : 0));
    wr_vec(fs.proj.mean);
    wr_vec(fs.proj.proj_f32);
    wr_vec(fs.proj.proj_i8_tile);
    wr_vec(fs.proj.row_scale);
    wr_vec(fs.proj.sum_w_128);

    // Centroid
    wr_vec(fs.centroid);

    // FastScanColocArena
    wr(static_cast<uint64_t>(fs.arena.N));
    wr(static_cast<int32_t>(fs.arena.d_fs));
    wr(static_cast<int32_t>(fs.arena.bits));
    wr(static_cast<int32_t>(fs.arena.n_groups));
    wr(static_cast<uint8_t>(fs.arena.use_fp32_header ? 1 : 0));
    wr(static_cast<uint64_t>(fs.arena.hdr_bytes));
    wr(static_cast<uint64_t>(fs.arena.code_bytes));
    wr(static_cast<uint64_t>(fs.arena.blk_bytes));
    wr(static_cast<uint64_t>(fs.arena.total_blocks));
    {
        const uint64_t n_off = static_cast<uint64_t>(fs.arena.blk_offsets.size());
        wr(n_off);
        for (size_t i = 0; i < fs.arena.blk_offsets.size(); ++i) {
            const uint64_t v = static_cast<uint64_t>(fs.arena.blk_offsets[i]);
            wr(v);
        }
    }
    wr_vec(fs.arena.blocks_);

    // UpperFsCodes
    wr(static_cast<int32_t>(fs.upper_fs_codes.d_fs));
    wr(static_cast<int32_t>(fs.upper_fs_codes.bits));
    wr(static_cast<int32_t>(fs.upper_fs_codes.n_groups));
    wr(static_cast<uint64_t>(fs.upper_fs_codes.code_bytes));
    wr_vec(fs.upper_fs_codes.node_to_slot);
    wr_vec(fs.upper_fs_codes.f_add);
    wr_vec(fs.upper_fs_codes.f_res);
    wr_vec(fs.upper_fs_codes.codes);

    os.flush();
    if (!os) throw std::runtime_error("saveRaBitQFS: write error on " + path);
    const uint64_t digest = hash.finish();
    io::write_pod(file, digest);
    out.commit();
}

__attribute__((noinline, cold)) void ArcFlareIndex::loadRaBitQFS(const std::string& dir) {
    p3_state_.reset();
    const std::string path = dir + "/mt_rabitqfs.bin";
    if (!std::filesystem::exists(path)) return;
    if (!graph_) throw std::runtime_error("loadRaBitQFS: graph not initialized");

    io::BufferedIn bio(path, std::ios::binary, size_t{1} << 20);
    std::ifstream& file = bio.stream;
    if (!file) throw std::runtime_error("loadRaBitQFS: cannot open " + path);
    detail::StreamHash hash;
    detail::HashingInBuf hashing(file.rdbuf(), hash);
    std::istream is(&hashing);

    auto rd = [&](auto& v) -> bool { return io::read_pod(is, v); };
    auto rd_vec = [&](auto& vec, uint64_t max_elems = (uint64_t{1} << 34)) -> bool {
        uint64_t n = 0;
        if (!rd(n) || n > max_elems || n > vec.max_size()) return false;
        vec.resize(static_cast<size_t>(n));
        if (n == 0) return true;
        return io::read_span(is, vec.data(), static_cast<size_t>(n));
    };

    uint32_t magic = 0, ver = 0;
    uint64_t n = 0, fp = 0;
    if (!rd(magic) || !rd(ver) || !rd(n) || !rd(fp)) {
        throw std::runtime_error("loadRaBitQFS: truncated header in " + path);
    }
    if (magic != 0x53465152u || ver != 1u) {
        throw std::runtime_error("loadRaBitQFS: invalid magic/version in " + path);
    }
    if (n != static_cast<uint64_t>(graph_->size())) {
        throw std::runtime_error("loadRaBitQFS: node count mismatch in " + path);
    }
    if (fp != rawFingerprint()) {
        throw std::runtime_error("loadRaBitQFS: raw fingerprint mismatch in " + path);
    }

    auto st = std::make_shared<Phase3State>();
    auto& fs = st->fs;
    int32_t dim_in = 0, d_fs = 0, bits = 0, n_groups = 0;
    uint8_t use_pca = 0, use_i8 = 0, proj_init = 0, proj_used_pca = 0, fp32_hdr = 0;
    uint64_t node_cb = 0, blk_cb = 0, hdr16 = 0, hdr32 = 0;
    if (!rd(dim_in) || !rd(d_fs) || !rd(bits) || !rd(n_groups) || !rd(use_pca) || !rd(node_cb) || !rd(blk_cb) ||
        !rd(hdr16) || !rd(hdr32) || !rd(use_i8) || !rd(fs.max_abs_meta)) {
        throw std::runtime_error("loadRaBitQFS: truncated config in " + path);
    }
    if (dim_in <= 0 || d_fs <= 0 || (bits != 1 && bits != 2 && bits != 4) || n_groups <= 0) {
        throw std::runtime_error("loadRaBitQFS: invalid config in " + path);
    }
    fs.cfg.dim_in = dim_in;
    fs.cfg.d_fs = d_fs;
    fs.cfg.bits = bits;
    fs.cfg.n_groups = n_groups;
    fs.cfg.use_pca = (use_pca != 0);
    fs.cfg.node_code_bytes = static_cast<size_t>(node_cb);
    fs.cfg.block_code_bytes = static_cast<size_t>(blk_cb);
    fs.cfg.header_bytes_fp16 = static_cast<size_t>(hdr16);
    fs.cfg.header_bytes_fp32 = static_cast<size_t>(hdr32);
    fs.use_int8_proj = (use_i8 != 0);

    int32_t o_di = 0, o_dp = 0, o_nb = 0;
    if (!rd(o_di) || !rd(o_dp) || !rd(o_nb) || !rd_vec(fs.orth.s1_scaled) || !rd_vec(fs.orth.s2_scaled) ||
        !rd_vec(fs.orth.s3_scaled)) {
        throw std::runtime_error("loadRaBitQFS: corrupt BlockOrthogonalTransform in " + path);
    }
    fs.orth.dim_in = o_di;
    fs.orth.d_pad = o_dp;
    fs.orth.n_blocks = o_nb;

    int32_t p_di = 0, p_dfs = 0, p_cp = 0;
    if (!rd(p_di) || !rd(p_dfs) || !rd(p_cp) || !rd(proj_init) || !rd(proj_used_pca) || !rd_vec(fs.proj.mean) ||
        !rd_vec(fs.proj.proj_f32) || !rd_vec(fs.proj.proj_i8_tile) || !rd_vec(fs.proj.row_scale) ||
        !rd_vec(fs.proj.sum_w_128)) {
        throw std::runtime_error("loadRaBitQFS: corrupt FusedProjFS in " + path);
    }
    fs.proj.dim_in = p_di;
    fs.proj.d_fs = p_dfs;
    fs.proj.c_pad = p_cp;
    fs.proj.initialized = (proj_init != 0);
    fs.proj.used_pca = (proj_used_pca != 0);

    if (!rd_vec(fs.centroid)) {
        throw std::runtime_error("loadRaBitQFS: corrupt centroid in " + path);
    }

    uint64_t a_n = 0, a_hb = 0, a_cb = 0, a_bb = 0, a_tb = 0, n_off = 0;
    int32_t a_dfs = 0, a_bits = 0, a_ng = 0;
    if (!rd(a_n) || !rd(a_dfs) || !rd(a_bits) || !rd(a_ng) || !rd(fp32_hdr) || !rd(a_hb) || !rd(a_cb) || !rd(a_bb) ||
        !rd(a_tb) || !rd(n_off)) {
        throw std::runtime_error("loadRaBitQFS: truncated arena header in " + path);
    }
    if (a_n != n || n_off != n + 1u || (a_bits != 1 && a_bits != 2 && a_bits != 4) || a_dfs <= 0 || a_ng <= 0) {
        throw std::runtime_error("loadRaBitQFS: invalid arena header in " + path);
    }
    fs.arena.N = static_cast<size_t>(a_n);
    fs.arena.d_fs = a_dfs;
    fs.arena.bits = a_bits;
    fs.arena.n_groups = a_ng;
    fs.arena.use_fp32_header = (fp32_hdr != 0);
    fs.arena.hdr_bytes = static_cast<size_t>(a_hb);
    fs.arena.code_bytes = static_cast<size_t>(a_cb);
    fs.arena.blk_bytes = static_cast<size_t>(a_bb);
    fs.arena.total_blocks = static_cast<size_t>(a_tb);
    fs.arena.blk_offsets.resize(static_cast<size_t>(n_off));
    for (uint64_t i = 0; i < n_off; ++i) {
        uint64_t v = 0;
        if (!rd(v)) throw std::runtime_error("loadRaBitQFS: truncated blk_offsets in " + path);
        fs.arena.blk_offsets[static_cast<size_t>(i)] = static_cast<size_t>(v);
    }
    if (fs.arena.blk_offsets[0] != 0 || fs.arena.blk_offsets[static_cast<size_t>(n)] != fs.arena.total_blocks) {
        throw std::runtime_error("loadRaBitQFS: invalid blk_offsets bounds in " + path);
    }
    if (a_bb > 0 && a_tb > (std::numeric_limits<uint64_t>::max() / a_bb)) {
        throw std::runtime_error("loadRaBitQFS: arena size overflow in " + path);
    }
    if (!rd_vec(fs.arena.blocks_, a_tb * a_bb) || fs.arena.blocks_.size() != static_cast<size_t>(a_tb * a_bb)) {
        throw std::runtime_error("loadRaBitQFS: corrupt arena blocks in " + path);
    }

    int32_t u_dfs = 0, u_bits = 0, u_ng = 0;
    uint64_t u_cb = 0;
    if (!rd(u_dfs) || !rd(u_bits) || !rd(u_ng) || !rd(u_cb) || !rd_vec(fs.upper_fs_codes.node_to_slot) ||
        !rd_vec(fs.upper_fs_codes.f_add) || !rd_vec(fs.upper_fs_codes.f_res) || !rd_vec(fs.upper_fs_codes.codes)) {
        throw std::runtime_error("loadRaBitQFS: corrupt upper_fs_codes in " + path);
    }
    fs.upper_fs_codes.d_fs = u_dfs;
    fs.upper_fs_codes.bits = u_bits;
    fs.upper_fs_codes.n_groups = u_ng;
    fs.upper_fs_codes.code_bytes = static_cast<size_t>(u_cb);

    uint64_t stored_digest = 0;
    if (!io::read_pod(file, stored_digest) || file.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error("loadRaBitQFS: missing/corrupt trailer in " + path);
    }
    if (hash.finish() != stored_digest) {
        throw std::runtime_error("loadRaBitQFS: checksum mismatch in " + path);
    }
    fs.has_fs = !fs.arena.empty();
    p3_state_ = std::move(st);
}

} // namespace ArcFlare
