// src/BinaryIndex.cpp
// Native HNSW implementation for packed binary vectors under exact Hamming distance.
#include "arcflare/BinaryIndex.hpp"
#include "arcflare/HammingSIMD.hpp"
#include "arcflare/HnswUpper.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE__)
#  include <xmmintrin.h>
#endif

namespace ArcFlare {

namespace {

struct DistId {
    uint32_t dist;
    uint32_t id;
};

struct MinDistIdCmp {
    bool operator()(const DistId& a, const DistId& b) const noexcept {
        return a.dist > b.dist;
    }
};

struct MaxDistIdCmp {
    bool operator()(const DistId& a, const DistId& b) const noexcept {
        return a.dist < b.dist;
    }
};

struct VisitedGen {
    std::vector<uint16_t> marks;
    uint16_t gen = 1;

    void prepare(size_t n) {
        if (marks.size() < n) {
            marks.assign(n, 0);
            gen = 1;
            return;
        }
        ++gen;
        if (gen == 0) {
            std::fill(marks.begin(), marks.end(), uint16_t{0});
            gen = 1;
        }
    }

    bool testAndSet(uint32_t id) noexcept {
        if (marks[id] == gen) return false;
        marks[id] = gen;
        return true;
    }
};

inline VisitedGen& tlsVisited() {
    thread_local VisitedGen vt;
    return vt;
}

inline void prefetchCode(const void* p) noexcept {
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE__)
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void)p;
#endif
}

// Standard HNSW RNG heuristic pruning with optional alpha relaxation and keep_pruned backfill.
void selectNeighborsHeuristic(const uint64_t* codes,
                              size_t stride_words,
                              std::vector<DistId>& cands,
                              size_t max_m,
                              float alpha,
                              bool keep_pruned,
                              std::vector<uint32_t>& out) {
    out.clear();
    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const DistId& a, const DistId& b) {
        return a.dist < b.dist || (a.dist == b.dist && a.id < b.id);
    });
    if (cands.size() <= max_m) {
        for (const auto& c : cands) out.push_back(c.id);
        return;
    }

    std::vector<DistId> discarded;
    const bool use_alpha = (alpha > 1.0f);
    for (const auto& c : cands) {
        if (out.size() >= max_m) break;
        const uint64_t* c_ptr = codes + static_cast<size_t>(c.id) * stride_words;
        bool good = true;
        for (uint32_t sel_id : out) {
            const uint32_t d_cs = hammingDist(c_ptr, codes + static_cast<size_t>(sel_id) * stride_words, stride_words);
            if (use_alpha) {
                if (static_cast<float>(d_cs) * alpha < static_cast<float>(c.dist)) {
                    good = false;
                    break;
                }
            } else if (d_cs < c.dist) {
                good = false;
                break;
            }
        }
        if (good) {
            out.push_back(c.id);
        } else if (keep_pruned) {
            discarded.push_back(c);
        }
    }
    if (keep_pruned) {
        for (const auto& d : discarded) {
            if (out.size() >= max_m) break;
            out.push_back(d.id);
        }
    }
}

constexpr size_t kNumLocks = 4096;

struct alignas(64) PaddedMutex {
    std::mutex mu;
};

}  // namespace

BinaryIndex::BinaryIndex(size_t num_bytes)
    : num_bytes_(num_bytes),
      stride_words_((num_bytes + 7) / 8) {
    if (num_bytes == 0) {
        throw std::invalid_argument("BinaryIndex: num_bytes must be positive");
    }
}

void BinaryIndex::packVector(const uint8_t* src, uint64_t* dst) const noexcept {
    dst[stride_words_ - 1] = 0;
    std::memcpy(dst, src, num_bytes_);
}

void BinaryIndex::build(const uint8_t* data, size_t n, const BinaryBuildParams& params) {
    if (n > 0 && data == nullptr) {
        throw std::invalid_argument("BinaryIndex::build: data pointer is null");
    }
    if (params.M < 2) {
        throw std::invalid_argument("BinaryIndex::build: M must be >= 2");
    }
    if (!(params.alpha >= 1.0f)) {
        throw std::invalid_argument("BinaryIndex::build: alpha must be >= 1.0");
    }

    M_           = params.M;
    M_upper_     = params.M_upper > 0 ? std::max(2, params.M_upper) : M_;
    M0_          = params.M0 > 0 ? std::max(2, params.M0) : 2 * M_;
    efc_         = std::max(params.ef_construction, M_);
    alpha_       = params.alpha;
    keep_pruned_ = params.keep_pruned;
    seed_        = params.seed;

    // l0_ row: [deg, nbr_0..nbr_{M0-1}, pad...] 64B-aligned
    l0_stride_ = (static_cast<size_t>(M0_) + 1 + 15) & ~size_t{15};
    up_stride_ = static_cast<size_t>(M_upper_) + 1;

    n_          = n;
    live_count_ = n;
    max_level_  = -1;
    entry_point_ = 0;

    codes_.assign(n * stride_words_, 0);
    l0_.assign(n * l0_stride_, 0);
    levels_.assign(n, 0);
    up_.assign(n, {});
    deleted_.assign(n, 0);
    internal_to_external_.resize(n);
    external_to_internal_.resize(n);

    if (n == 0) return;

    for (size_t i = 0; i < n; ++i) {
        packVector(data + i * num_bytes_, codePtrMut(static_cast<uint32_t>(i)));
        internal_to_external_[i] = static_cast<uint32_t>(i);
        external_to_internal_[i] = static_cast<uint32_t>(i);
        const int lev = HnswUpper::drawLevel(seed_, static_cast<uint32_t>(i), static_cast<uint32_t>(M_upper_));
        levels_[i] = static_cast<uint8_t>(lev);
        if (lev > 0) {
            up_[i].assign(static_cast<size_t>(lev) * up_stride_, 0);
        }
    }

    // Initialize node 0 as initial entry point
    entry_point_ = 0;
    max_level_   = static_cast<int>(levels_[0]);
    if (n == 1) return;

    int n_threads = params.n_threads;
#ifdef _OPENMP
    if (n_threads <= 0) n_threads = omp_get_max_threads();
#else
    n_threads = 1;
#endif
    n_threads = std::max(1, n_threads);

    std::vector<PaddedMutex> locks(n_threads > 1 ? kNumLocks : 0);
    std::mutex ep_mu;
    std::atomic<uint32_t> atomic_ep{entry_point_};
    std::atomic<int>      atomic_max_lev{max_level_};

    auto get_list_ptr = [&](uint32_t node, int level) noexcept -> uint32_t* {
        if (level == 0) return l0_.data() + static_cast<size_t>(node) * l0_stride_;
        return up_[node].data() + static_cast<size_t>(level - 1) * up_stride_;
    };

    auto search_layer_build = [&](const uint64_t* q_ptr, uint32_t enter_id, int level, int ef,
                                  VisitedGen& vt,
                                  std::vector<DistId>& out_cands) {
        out_cands.clear();
        vt.prepare(n_);
        vt.testAndSet(enter_id);

        const uint32_t d0 = hammingDist(q_ptr, codePtr(enter_id), stride_words_);
        std::priority_queue<DistId, std::vector<DistId>, MinDistIdCmp> cand_min;
        std::priority_queue<DistId, std::vector<DistId>, MaxDistIdCmp> top_max;
        cand_min.push({d0, enter_id});
        top_max.push({d0, enter_id});

        std::vector<uint32_t> nbr_buf;
        while (!cand_min.empty()) {
            const DistId cur = cand_min.top();
            cand_min.pop();
            if (cur.dist > top_max.top().dist && static_cast<int>(top_max.size()) >= ef) break;

            nbr_buf.clear();
            if (n_threads > 1) {
                std::lock_guard<std::mutex> lk(locks[cur.id & (kNumLocks - 1)].mu);
                const uint32_t* lst = get_list_ptr(cur.id, level);
                const uint32_t deg = lst[0];
                nbr_buf.assign(lst + 1, lst + 1 + deg);
            } else {
                const uint32_t* lst = get_list_ptr(cur.id, level);
                const uint32_t deg = lst[0];
                nbr_buf.assign(lst + 1, lst + 1 + deg);
            }

            for (uint32_t nb : nbr_buf) {
                if (!vt.testAndSet(nb)) continue;
                const uint32_t d = hammingDist(q_ptr, codePtr(nb), stride_words_);
                if (static_cast<int>(top_max.size()) < ef || d < top_max.top().dist) {
                    cand_min.push({d, nb});
                    top_max.push({d, nb});
                    if (static_cast<int>(top_max.size()) > ef) top_max.pop();
                }
            }
        }
        while (!top_max.empty()) {
            out_cands.push_back(top_max.top());
            top_max.pop();
        }
    };

    auto insert_one = [&](uint32_t id, VisitedGen& vt,
                          std::vector<DistId>& cands,
                          std::vector<uint32_t>& selected,
                          std::vector<DistId>& rev_cands,
                          std::vector<uint32_t>& rev_selected) {
        const uint64_t* q_ptr = codePtr(id);
        const int cur_lev = static_cast<int>(levels_[id]);
        uint32_t ep = (n_threads > 1) ? atomic_ep.load(std::memory_order_acquire) : entry_point_;
        int max_l   = (n_threads > 1) ? atomic_max_lev.load(std::memory_order_acquire) : max_level_;

        uint32_t cur_obj = ep;
        uint32_t cur_dist = hammingDist(q_ptr, codePtr(cur_obj), stride_words_);

        std::vector<uint32_t> nbr_buf;
        for (int lev = max_l; lev > cur_lev; --lev) {
            bool changed = true;
            while (changed) {
                changed = false;
                nbr_buf.clear();
                if (n_threads > 1) {
                    std::lock_guard<std::mutex> lk(locks[cur_obj & (kNumLocks - 1)].mu);
                    const uint32_t* lst = get_list_ptr(cur_obj, lev);
                    nbr_buf.assign(lst + 1, lst + 1 + lst[0]);
                } else {
                    const uint32_t* lst = get_list_ptr(cur_obj, lev);
                    nbr_buf.assign(lst + 1, lst + 1 + lst[0]);
                }
                for (uint32_t nb : nbr_buf) {
                    const uint32_t d = hammingDist(q_ptr, codePtr(nb), stride_words_);
                    if (d < cur_dist) {
                        cur_dist = d;
                        cur_obj = nb;
                        changed = true;
                    }
                }
            }
        }

        const int top_lev = std::min(cur_lev, max_l);
        for (int lev = top_lev; lev >= 0; --lev) {
            search_layer_build(q_ptr, cur_obj, lev, efc_, vt, cands);
            const size_t max_m = (lev == 0) ? static_cast<size_t>(M0_) : static_cast<size_t>(M_upper_);
            selectNeighborsHeuristic(codes_.data(), stride_words_, cands, max_m, alpha_, keep_pruned_, selected);

            if (!selected.empty()) {
                cur_obj = selected[0];
            }

            // Write forward list for `id`
            {
                std::unique_lock<std::mutex> lk;
                if (n_threads > 1) lk = std::unique_lock<std::mutex>(locks[id & (kNumLocks - 1)].mu);
                uint32_t* lst = get_list_ptr(id, lev);
                lst[0] = static_cast<uint32_t>(selected.size());
                std::memcpy(lst + 1, selected.data(), selected.size() * sizeof(uint32_t));
            }

            // Add reverse edges
            for (uint32_t nb : selected) {
                std::unique_lock<std::mutex> lk;
                if (n_threads > 1) lk = std::unique_lock<std::mutex>(locks[nb & (kNumLocks - 1)].mu);
                uint32_t* lst = get_list_ptr(nb, lev);
                const uint32_t deg = lst[0];
                bool already = false;
                for (uint32_t j = 1; j <= deg; ++j) {
                    if (lst[j] == id) { already = true; break; }
                }
                if (already) continue;
                if (deg < max_m) {
                    lst[deg + 1] = id;
                    lst[0] = deg + 1;
                } else {
                    rev_cands.clear();
                    const uint64_t* nb_ptr = codePtr(nb);
                    rev_cands.push_back({hammingDist(nb_ptr, q_ptr, stride_words_), id});
                    for (uint32_t j = 1; j <= deg; ++j) {
                        const uint32_t other = lst[j];
                        rev_cands.push_back({hammingDist(nb_ptr, codePtr(other), stride_words_), other});
                    }
                    selectNeighborsHeuristic(codes_.data(), stride_words_, rev_cands, max_m, alpha_, keep_pruned_, rev_selected);
                    lst[0] = static_cast<uint32_t>(rev_selected.size());
                    std::memcpy(lst + 1, rev_selected.data(), rev_selected.size() * sizeof(uint32_t));
                }
            }
        }

        if (cur_lev > max_l) {
            if (n_threads > 1) {
                std::lock_guard<std::mutex> lk(ep_mu);
                if (cur_lev > atomic_max_lev.load(std::memory_order_relaxed)) {
                    atomic_ep.store(id, std::memory_order_release);
                    atomic_max_lev.store(cur_lev, std::memory_order_release);
                }
            } else {
                entry_point_ = id;
                max_level_   = cur_lev;
            }
        }
    };

    if (n_threads == 1) {
        VisitedGen vt;
        std::vector<DistId> cands, rev_cands;
        std::vector<uint32_t> selected, rev_selected;
        for (size_t i = 1; i < n; ++i) {
            insert_one(static_cast<uint32_t>(i), vt, cands, selected, rev_cands, rev_selected);
        }
    } else {
#ifdef _OPENMP
        #pragma omp parallel num_threads(n_threads)
        {
            VisitedGen vt;
            std::vector<DistId> cands, rev_cands;
            std::vector<uint32_t> selected, rev_selected;
            #pragma omp for schedule(dynamic, 64)
            for (size_t i = 1; i < n; ++i) {
                insert_one(static_cast<uint32_t>(i), vt, cands, selected, rev_cands, rev_selected);
            }
        }
        entry_point_ = atomic_ep.load(std::memory_order_relaxed);
        max_level_   = atomic_max_lev.load(std::memory_order_relaxed);
#endif
    }

    if (params.reorder && n > 2) {
        reorderBFS();
    }
}

void BinaryIndex::reorderBFS() {
    const size_t n = n_;
    std::vector<uint32_t> new_to_old;
    new_to_old.reserve(n);
    std::vector<uint8_t> vis(n, 0);
    std::vector<uint32_t> q;
    q.reserve(n);

    auto push_bfs = [&](uint32_t start) {
        if (vis[start]) return;
        vis[start] = 1;
        size_t head = q.size();
        q.push_back(start);
        while (head < q.size()) {
            const uint32_t u = q[head++];
            new_to_old.push_back(u);
            const uint32_t* lst = l0_.data() + static_cast<size_t>(u) * l0_stride_;
            const uint32_t deg = lst[0];
            for (uint32_t j = 1; j <= deg; ++j) {
                const uint32_t nb = lst[j];
                if (!vis[nb]) {
                    vis[nb] = 1;
                    q.push_back(nb);
                }
            }
        }
    };

    push_bfs(entry_point_);
    for (size_t i = 0; i < n; ++i) {
        if (!vis[i]) push_bfs(static_cast<uint32_t>(i));
    }

    std::vector<uint32_t> old_to_new(n);
    for (size_t ni = 0; ni < n; ++ni) {
        old_to_new[new_to_old[ni]] = static_cast<uint32_t>(ni);
    }

    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> new_codes(n * stride_words_, 0);
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> new_l0(n * l0_stride_, 0);
    std::vector<uint8_t> new_levels(n, 0);
    std::vector<std::vector<uint32_t>> new_up(n);
    std::vector<uint8_t> new_deleted(n, 0);
    std::vector<uint32_t> new_i2e(n);

    for (size_t ni = 0; ni < n; ++ni) {
        const uint32_t oi = new_to_old[ni];
        std::memcpy(new_codes.data() + ni * stride_words_,
                    codes_.data() + static_cast<size_t>(oi) * stride_words_,
                    stride_words_ * sizeof(uint64_t));
        new_levels[ni]  = levels_[oi];
        new_deleted[ni] = deleted_[oi];
        const uint32_t ext = internal_to_external_[oi];
        new_i2e[ni] = ext;
        external_to_internal_[ext] = static_cast<uint32_t>(ni);

        const uint32_t* old_lst = l0_.data() + static_cast<size_t>(oi) * l0_stride_;
        uint32_t* new_lst = new_l0.data() + ni * l0_stride_;
        const uint32_t deg = old_lst[0];
        new_lst[0] = deg;
        for (uint32_t j = 1; j <= deg; ++j) {
            new_lst[j] = old_to_new[old_lst[j]];
        }

        if (levels_[oi] > 0) {
            new_up[ni].resize(up_[oi].size(), 0);
            for (int lev = 1; lev <= static_cast<int>(levels_[oi]); ++lev) {
                const uint32_t* ol = up_[oi].data() + static_cast<size_t>(lev - 1) * up_stride_;
                uint32_t* nl       = new_up[ni].data() + static_cast<size_t>(lev - 1) * up_stride_;
                const uint32_t udeg = ol[0];
                nl[0] = udeg;
                for (uint32_t j = 1; j <= udeg; ++j) {
                    nl[j] = old_to_new[ol[j]];
                }
            }
        }
    }

    codes_.swap(new_codes);
    l0_.swap(new_l0);
    levels_.swap(new_levels);
    up_.swap(new_up);
    deleted_.swap(new_deleted);
    internal_to_external_.swap(new_i2e);
    entry_point_ = old_to_new[entry_point_];
}

uint32_t BinaryIndex::insert(const uint8_t* vec) {
    if (vec == nullptr) {
        throw std::invalid_argument("BinaryIndex::insert: vec pointer is null");
    }
    if (l0_stride_ == 0) {
        l0_stride_ = (static_cast<size_t>(M0_) + 1 + 15) & ~size_t{15};
        up_stride_ = static_cast<size_t>(M_upper_) + 1;
    }

    const uint32_t id = static_cast<uint32_t>(n_);
    const uint32_t ext_id = static_cast<uint32_t>(external_to_internal_.size());
    const int cur_lev = HnswUpper::drawLevel(seed_, id, static_cast<uint32_t>(M_upper_));

    codes_.resize((n_ + 1) * stride_words_, 0);
    packVector(vec, codePtrMut(id));
    l0_.resize((n_ + 1) * l0_stride_, 0);
    levels_.push_back(static_cast<uint8_t>(cur_lev));
    up_.emplace_back(cur_lev > 0 ? static_cast<size_t>(cur_lev) * up_stride_ : 0, 0);
    deleted_.push_back(0);
    internal_to_external_.push_back(ext_id);
    external_to_internal_.push_back(id);
    ++n_;
    ++live_count_;

    if (n_ == 1) {
        entry_point_ = 0;
        max_level_   = cur_lev;
        return ext_id;
    }

    auto get_list_ptr = [&](uint32_t node, int level) noexcept -> uint32_t* {
        if (level == 0) return l0_.data() + static_cast<size_t>(node) * l0_stride_;
        return up_[node].data() + static_cast<size_t>(level - 1) * up_stride_;
    };

    const uint64_t* q_ptr = codePtr(id);
    uint32_t cur_obj = entry_point_;
    uint32_t cur_dist = hammingDist(q_ptr, codePtr(cur_obj), stride_words_);

    for (int lev = max_level_; lev > cur_lev; --lev) {
        bool changed = true;
        while (changed) {
            changed = false;
            const uint32_t* lst = get_list_ptr(cur_obj, lev);
            const uint32_t deg = lst[0];
            for (uint32_t j = 1; j <= deg; ++j) {
                const uint32_t nb = lst[j];
                const uint32_t d = hammingDist(q_ptr, codePtr(nb), stride_words_);
                if (d < cur_dist) {
                    cur_dist = d;
                    cur_obj = nb;
                    changed = true;
                }
            }
        }
    }

    VisitedGen& vt = tlsVisited();
    std::vector<DistId> cands, rev_cands;
    std::vector<uint32_t> selected, rev_selected;
    const int top_lev = std::min(cur_lev, max_level_);

    for (int lev = top_lev; lev >= 0; --lev) {
        cands.clear();
        vt.prepare(n_);
        vt.testAndSet(cur_obj);
        const uint32_t d0 = hammingDist(q_ptr, codePtr(cur_obj), stride_words_);
        std::priority_queue<DistId, std::vector<DistId>, MinDistIdCmp> cand_min;
        std::priority_queue<DistId, std::vector<DistId>, MaxDistIdCmp> top_max;
        cand_min.push({d0, cur_obj});
        top_max.push({d0, cur_obj});

        while (!cand_min.empty()) {
            const DistId cur = cand_min.top();
            cand_min.pop();
            if (cur.dist > top_max.top().dist && static_cast<int>(top_max.size()) >= efc_) break;
            const uint32_t* lst = get_list_ptr(cur.id, lev);
            const uint32_t deg = lst[0];
            for (uint32_t j = 1; j <= deg; ++j) {
                const uint32_t nb = lst[j];
                if (!vt.testAndSet(nb)) continue;
                const uint32_t d = hammingDist(q_ptr, codePtr(nb), stride_words_);
                if (static_cast<int>(top_max.size()) < efc_ || d < top_max.top().dist) {
                    cand_min.push({d, nb});
                    top_max.push({d, nb});
                    if (static_cast<int>(top_max.size()) > efc_) top_max.pop();
                }
            }
        }
        while (!top_max.empty()) {
            cands.push_back(top_max.top());
            top_max.pop();
        }

        const size_t max_m = (lev == 0) ? static_cast<size_t>(M0_) : static_cast<size_t>(M_upper_);
        selectNeighborsHeuristic(codes_.data(), stride_words_, cands, max_m, alpha_, keep_pruned_, selected);
        if (!selected.empty()) cur_obj = selected[0];

        uint32_t* fwd = get_list_ptr(id, lev);
        fwd[0] = static_cast<uint32_t>(selected.size());
        std::memcpy(fwd + 1, selected.data(), selected.size() * sizeof(uint32_t));

        for (uint32_t nb : selected) {
            uint32_t* lst = get_list_ptr(nb, lev);
            const uint32_t deg = lst[0];
            bool already = false;
            for (uint32_t j = 1; j <= deg; ++j) {
                if (lst[j] == id) { already = true; break; }
            }
            if (already) continue;
            if (deg < max_m) {
                lst[deg + 1] = id;
                lst[0] = deg + 1;
            } else {
                rev_cands.clear();
                const uint64_t* nb_ptr = codePtr(nb);
                rev_cands.push_back({hammingDist(nb_ptr, q_ptr, stride_words_), id});
                for (uint32_t j = 1; j <= deg; ++j) {
                    const uint32_t other = lst[j];
                    rev_cands.push_back({hammingDist(nb_ptr, codePtr(other), stride_words_), other});
                }
                selectNeighborsHeuristic(codes_.data(), stride_words_, rev_cands, max_m, alpha_, keep_pruned_, rev_selected);
                lst[0] = static_cast<uint32_t>(rev_selected.size());
                std::memcpy(lst + 1, rev_selected.data(), rev_selected.size() * sizeof(uint32_t));
            }
        }
    }

    if (cur_lev > max_level_) {
        entry_point_ = id;
        max_level_   = cur_lev;
    }
    return ext_id;
}

bool BinaryIndex::remove(uint32_t ext_id) {
    if (ext_id >= external_to_internal_.size()) return false;
    const uint32_t iid = external_to_internal_[ext_id];
    if (deleted_[iid]) return false;
    deleted_[iid] = 1;
    --live_count_;
    return true;
}

int BinaryIndex::searchSingle1T(const uint8_t* query, int k, int ef,
                                int64_t* out_ids, uint32_t* out_dists,
                                float term_eps) const {
    if (k <= 0) return 0;
    if (n_ == 0 || live_count_ == 0) {
        std::fill_n(out_ids, k, int64_t{-1});
        if (out_dists) std::fill_n(out_dists, k, std::numeric_limits<uint32_t>::max());
        return 0;
    }

    alignas(64) std::array<uint64_t, 256> stack_q{};
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> heap_q;
    uint64_t* q_ptr = stack_q.data();
    if (stride_words_ > stack_q.size()) {
        heap_q.assign(stride_words_, 0);
        q_ptr = heap_q.data();
    }
    packVector(query, q_ptr);

    const size_t eff_ef = static_cast<size_t>(std::max(k, ef));
    uint32_t cur_obj = entry_point_;
    uint32_t cur_dist = hammingDist(q_ptr, codePtr(cur_obj), stride_words_);

    for (int lev = max_level_; lev >= 1; --lev) {
        bool changed = true;
        while (changed) {
            changed = false;
            const uint32_t* lst = up_[cur_obj].data() + static_cast<size_t>(lev - 1) * up_stride_;
            const uint32_t deg = lst[0];
            for (uint32_t j = 1; j <= deg; ++j) {
                if (j + 2 <= deg) prefetchCode(codePtr(lst[j + 2]));
                const uint32_t nb = lst[j];
                const uint32_t d = hammingDist(q_ptr, codePtr(nb), stride_words_);
                if (d < cur_dist) {
                    cur_dist = d;
                    cur_obj = nb;
                    changed = true;
                }
            }
        }
    }

    VisitedGen& vt = tlsVisited();
    vt.prepare(n_);
    vt.testAndSet(cur_obj);

    thread_local std::vector<DistId> cand_heap;
    thread_local std::vector<DistId> top_heap;
    cand_heap.clear();
    top_heap.clear();

    cand_heap.push_back({cur_dist, cur_obj});
    top_heap.push_back({cur_dist, cur_obj});

    const float term_scale = (term_eps > 0.0f) ? (1.0f + term_eps) : 1.0f;
    const uint32_t* l0_base = l0_.data();
    const uint64_t* codes_base = codes_.data();
    const size_t sw = stride_words_;
    uint32_t unvis[256];

    auto push_cand = [&](uint32_t id, uint32_t d) noexcept {
        if (top_heap.size() < eff_ef || d < top_heap[0].dist) {
            const DistId item{d, id};
            cand_heap.push_back(item);
            std::push_heap(cand_heap.begin(), cand_heap.end(), MinDistIdCmp{});
            top_heap.push_back(item);
            std::push_heap(top_heap.begin(), top_heap.end(), MaxDistIdCmp{});
            if (top_heap.size() > eff_ef) {
                std::pop_heap(top_heap.begin(), top_heap.end(), MaxDistIdCmp{});
                top_heap.pop_back();
            }
        }
    };

    while (!cand_heap.empty()) {
        std::pop_heap(cand_heap.begin(), cand_heap.end(), MinDistIdCmp{});
        const DistId cur = cand_heap.back();
        cand_heap.pop_back();

        if (top_heap.size() >= eff_ef) {
            const uint32_t bound = top_heap[0].dist;
            if (term_eps > 0.0f) {
                if (static_cast<float>(cur.dist) > static_cast<float>(bound) * term_scale) break;
            } else {
                if (cur.dist > bound) break;
            }
        }

        const uint32_t* lst = l0_base + static_cast<size_t>(cur.id) * l0_stride_;
        const uint32_t deg = lst[0];
        uint32_t nu = 0;
        for (uint32_t j = 1; j <= deg; ++j) {
            const uint32_t nb = lst[j];
            if (vt.testAndSet(nb)) {
                prefetchCode(codes_base + static_cast<size_t>(nb) * sw);
                if (nu < 256) {
                    unvis[nu++] = nb;
                }
            }
        }

        uint32_t j = 0;
        for (; j + 4 <= nu; j += 4) {
            if (j + 8 <= nu) {
                prefetchCode(codes_base + static_cast<size_t>(unvis[j + 4]) * sw);
                prefetchCode(codes_base + static_cast<size_t>(unvis[j + 5]) * sw);
                prefetchCode(codes_base + static_cast<size_t>(unvis[j + 6]) * sw);
                prefetchCode(codes_base + static_cast<size_t>(unvis[j + 7]) * sw);
            }
            uint32_t d4[4];
            const uint32_t id0 = unvis[j], id1 = unvis[j + 1], id2 = unvis[j + 2], id3 = unvis[j + 3];
            hammingDist4x(q_ptr,
                          codes_base + static_cast<size_t>(id0) * sw,
                          codes_base + static_cast<size_t>(id1) * sw,
                          codes_base + static_cast<size_t>(id2) * sw,
                          codes_base + static_cast<size_t>(id3) * sw,
                          sw, d4);
            push_cand(id0, d4[0]);
            push_cand(id1, d4[1]);
            push_cand(id2, d4[2]);
            push_cand(id3, d4[3]);
        }
        for (; j < nu; ++j) {
            const uint32_t nb = unvis[j];
            const uint32_t d = hammingDist(q_ptr, codes_base + static_cast<size_t>(nb) * sw, sw);
            push_cand(nb, d);
        }
    }

    // Filter tombstones & map to external IDs
    size_t write_idx = 0;
    for (size_t i = 0; i < top_heap.size(); ++i) {
        const uint32_t iid = top_heap[i].id;
        if (!deleted_[iid]) {
            top_heap[write_idx++] = {top_heap[i].dist, internal_to_external_[iid]};
        }
    }
    top_heap.resize(write_idx);

    const int out_n = std::min(k, static_cast<int>(top_heap.size()));
    if (out_n > 0) {
        auto cmp = [](const DistId& a, const DistId& b) {
            return a.dist < b.dist || (a.dist == b.dist && a.id < b.id);
        };
        if (out_n < static_cast<int>(top_heap.size())) {
            std::partial_sort(top_heap.begin(), top_heap.begin() + out_n, top_heap.end(), cmp);
        } else {
            std::sort(top_heap.begin(), top_heap.end(), cmp);
        }
        for (int i = 0; i < out_n; ++i) {
            out_ids[i] = static_cast<int64_t>(top_heap[i].id);
            if (out_dists) out_dists[i] = top_heap[i].dist;
        }
    }
    for (int i = out_n; i < k; ++i) {
        out_ids[i] = -1;
        if (out_dists) out_dists[i] = std::numeric_limits<uint32_t>::max();
    }
    return out_n;
}

void BinaryIndex::searchBatch(const uint8_t* queries, size_t nq, int k, int ef,
                              int64_t* out_ids, uint32_t* out_dists,
                              int n_threads, float term_eps) const {
    if (nq == 0 || k <= 0) return;
#ifdef _OPENMP
    if (n_threads <= 0) n_threads = omp_get_max_threads();
#else
    (void)n_threads;
    n_threads = 1;
#endif
    if (n_threads <= 1 || nq <= 1) {
        for (size_t i = 0; i < nq; ++i) {
            searchSingle1T(queries + i * num_bytes_, k, ef,
                           out_ids + i * static_cast<size_t>(k),
                           out_dists ? out_dists + i * static_cast<size_t>(k) : nullptr,
                           term_eps);
        }
        return;
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 16) num_threads(n_threads)
    for (size_t i = 0; i < nq; ++i) {
        searchSingle1T(queries + i * num_bytes_, k, ef,
                       out_ids + i * static_cast<size_t>(k),
                       out_dists ? out_dists + i * static_cast<size_t>(k) : nullptr,
                       term_eps);
    }
#endif
}

void BinaryIndex::save(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("BinaryIndex::save: failed to open " + path);
    const char magic[8] = {'A','F','B','N','0','0','0','1'};
    ofs.write(magic, 8);
    auto wr = [&](const auto& v) { ofs.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    wr(num_bytes_);
    wr(stride_words_);
    wr(n_);
    wr(live_count_);
    wr(M_);
    wr(M0_);
    wr(M_upper_);
    wr(efc_);
    wr(alpha_);
    wr(keep_pruned_);
    wr(seed_);
    wr(l0_stride_);
    wr(up_stride_);
    wr(entry_point_);
    wr(max_level_);
    if (n_ > 0) {
        ofs.write(reinterpret_cast<const char*>(codes_.data()), static_cast<std::streamsize>(codes_.size() * sizeof(uint64_t)));
        ofs.write(reinterpret_cast<const char*>(l0_.data()), static_cast<std::streamsize>(l0_.size() * sizeof(uint32_t)));
        ofs.write(reinterpret_cast<const char*>(levels_.data()), static_cast<std::streamsize>(levels_.size()));
        ofs.write(reinterpret_cast<const char*>(deleted_.data()), static_cast<std::streamsize>(deleted_.size()));
        ofs.write(reinterpret_cast<const char*>(internal_to_external_.data()), static_cast<std::streamsize>(internal_to_external_.size() * sizeof(uint32_t)));
        const uint64_t ext_sz = external_to_internal_.size();
        wr(ext_sz);
        ofs.write(reinterpret_cast<const char*>(external_to_internal_.data()), static_cast<std::streamsize>(ext_sz * sizeof(uint32_t)));
        for (size_t i = 0; i < n_; ++i) {
            if (levels_[i] > 0) {
                ofs.write(reinterpret_cast<const char*>(up_[i].data()),
                          static_cast<std::streamsize>(up_[i].size() * sizeof(uint32_t)));
            }
        }
    }
    if (!ofs) throw std::runtime_error("BinaryIndex::save: write error on " + path);
}

void BinaryIndex::load(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("BinaryIndex::load: failed to open " + path);
    char magic[8]{};
    ifs.read(magic, 8);
    if (std::memcmp(magic, "AFBN0001", 8) != 0) {
        throw std::runtime_error("BinaryIndex::load: invalid magic in " + path);
    }
    auto rd = [&](auto& v) { ifs.read(reinterpret_cast<char*>(&v), sizeof(v)); };
    rd(num_bytes_);
    rd(stride_words_);
    rd(n_);
    rd(live_count_);
    rd(M_);
    rd(M0_);
    rd(M_upper_);
    rd(efc_);
    rd(alpha_);
    rd(keep_pruned_);
    rd(seed_);
    rd(l0_stride_);
    rd(up_stride_);
    rd(entry_point_);
    rd(max_level_);
    if (n_ > 0) {
        codes_.resize(n_ * stride_words_);
        l0_.resize(n_ * l0_stride_);
        levels_.resize(n_);
        deleted_.resize(n_);
        internal_to_external_.resize(n_);
        up_.assign(n_, {});
        ifs.read(reinterpret_cast<char*>(codes_.data()), static_cast<std::streamsize>(codes_.size() * sizeof(uint64_t)));
        ifs.read(reinterpret_cast<char*>(l0_.data()), static_cast<std::streamsize>(l0_.size() * sizeof(uint32_t)));
        ifs.read(reinterpret_cast<char*>(levels_.data()), static_cast<std::streamsize>(levels_.size()));
        ifs.read(reinterpret_cast<char*>(deleted_.data()), static_cast<std::streamsize>(deleted_.size()));
        ifs.read(reinterpret_cast<char*>(internal_to_external_.data()), static_cast<std::streamsize>(internal_to_external_.size() * sizeof(uint32_t)));
        uint64_t ext_sz = 0;
        rd(ext_sz);
        external_to_internal_.resize(ext_sz);
        ifs.read(reinterpret_cast<char*>(external_to_internal_.data()), static_cast<std::streamsize>(ext_sz * sizeof(uint32_t)));
        for (size_t i = 0; i < n_; ++i) {
            if (levels_[i] > 0) {
                up_[i].resize(static_cast<size_t>(levels_[i]) * up_stride_);
                ifs.read(reinterpret_cast<char*>(up_[i].data()),
                         static_cast<std::streamsize>(up_[i].size() * sizeof(uint32_t)));
            }
        }
    } else {
        codes_.clear();
        l0_.clear();
        levels_.clear();
        deleted_.clear();
        internal_to_external_.clear();
        external_to_internal_.clear();
        up_.clear();
    }
    if (!ifs) throw std::runtime_error("BinaryIndex::load: read error on " + path);
}

}  // namespace ArcFlare
