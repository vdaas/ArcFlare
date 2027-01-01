// src/FilteredScan.cpp
// Cold-split Regime A SIMD Filtered Pre-Filter Scan for ArcFlareIndex and BinaryIndex.
// Separated into its own translation unit so unfiltered hot loops incur 0.0% regression.

#include "arcflare/BinaryIndex.hpp"
#include "arcflare/Filter.hpp"
#include "arcflare/HammingSIMD.hpp"
#include "arcflare/Index.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "IndexInternal.hpp"
#include "IndexSearchInternal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace ArcFlare {

namespace detail {
extern thread_local int tl_filtered_scan_ef;
thread_local int tl_filtered_scan_ef = 0;
extern thread_local int tl_filtered_scan_rerank_n;
thread_local int tl_filtered_scan_rerank_n = 0;
} // namespace detail

namespace {

inline float scoreExactFp16(const float* __restrict__ q, const uint16_t* __restrict__ row, int D, bool is_ip) noexcept {
    return is_ip ? (1.0f - ip_f32_fp16(q, row, D)) : l2_sq_f32_fp16(q, row, D);
}

template <int STRIDE, class PrepFn, class FallbackDistFn>
void filteredExactScanSq4u(const ArcFlareIndex* idx, const float* __restrict__ query, int use_dim, int D,
                           const uint16_t* __restrict__ raw_base, bool has_raw, const int8_t* __restrict__ s8_base,
                           size_t s8_stride, bool use_raw_s8, const uint8_t* __restrict__ sq4u_base, float sq4u_step,
                           const uint32_t* __restrict__ ids, size_t n_ids, int k_out,
                           const std::vector<uint32_t>& id_to_external, uint32_t* __restrict__ out_ids,
                           float* __restrict__ out_dists, PrepFn&& prep_fn, FallbackDistFn&& fallback_dist) {
    thread_local std::vector<int8_t, AlignedAlloc<int8_t, 64>> tl_q_sq4u;
    int32_t qq2 = 0;
    prep_fn(query, tl_q_sq4u, qq2);
    const float h2 = (sq4u_step * 0.5f) * (sq4u_step * 0.5f);
    const Sq4uEvalCtx<STRIDE> ec(tl_q_sq4u.data(), qq2, sq4u_step, h2, 0.0);

    const int ef = detail::tl_filtered_scan_ef;
    const int rerank_n = detail::tl_filtered_scan_rerank_n;
    const bool skip_rerank = (rerank_n < 0);
    const size_t rr_cap =
        skip_rerank ? static_cast<size_t>(k_out)
                    : static_cast<size_t>((ef > 0 && ef <= 32) ? std::max(k_out * 2, 24) : std::max(k_out * 4, 48));
    const size_t rr_n = std::min<size_t>(n_ids, rr_cap);
    using SqEntry = std::pair<int32_t, uint32_t>;
    thread_local std::vector<SqEntry> heap;
    heap.clear();
    heap.reserve(rr_n + 1u);

    auto push_sq = [&](int32_t s, uint32_t iid) {
        if (heap.size() < rr_n) {
            heap.emplace_back(s, iid);
            if (heap.size() == rr_n) std::make_heap(heap.begin(), heap.end());
        } else if (s < heap.front().first || (s == heap.front().first && iid < heap.front().second)) {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = {s, iid};
            std::push_heap(heap.begin(), heap.end());
        }
    };

    [[maybe_unused]] constexpr int kRecCl = (STRIDE + 63) / 64;
    size_t i = 0;
#if defined(__AVX512BW__) || defined(__AVX2__)
    const uint8_t* ptrs[8];
    for (; i + 8 <= n_ids; i += 8) {
        if (i + 16 <= n_ids) {
            const size_t pf_end = std::min<size_t>(n_ids, i + 24);
            for (size_t pi = i + 16; pi < pf_end; ++pi) {
                const uint8_t* vp = sq4u_base + static_cast<size_t>(ids[pi]) * static_cast<size_t>(STRIDE);
                for (int c = 0; c < kRecCl; ++c) af_pf_l1(vp + 64 * c);
            }
        }
        for (int b = 0; b < 8; ++b) {
            ptrs[b] = sq4u_base + static_cast<size_t>(ids[i + static_cast<size_t>(b)]) * static_cast<size_t>(STRIDE);
        }
        const __m256i vs8 = ec.eval8_ptrs_i32(ptrs, 0);
        alignas(32) int32_t s8[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vs8);
        const int32_t thr = (heap.size() == rr_n) ? heap.front().first : std::numeric_limits<int32_t>::max();
        int mask =
            (thr == std::numeric_limits<int32_t>::max()) ? 0xFF : af_cmpgt_i32_mask8(_mm256_set1_epi32(thr), vs8);
        while (mask) {
            const int b = std::countr_zero(static_cast<unsigned>(mask));
            mask &= mask - 1;
            push_sq(s8[b], ids[i + static_cast<size_t>(b)]);
        }
    }
#endif
    for (; i < n_ids; ++i) {
        const uint32_t id = ids[i];
        const int32_t s =
            sq4u::S_kernel(sq4u_base + static_cast<size_t>(id) * static_cast<size_t>(STRIDE), ec.uq, STRIDE);
        push_sq(s, id);
    }

    const size_t n_rr = heap.size();
    (void)idx;
    if (skip_rerank) {
        std::sort(heap.begin(), heap.end());
        const int got = std::min<int>(k_out, static_cast<int>(n_rr));
        const bool has_ext = !id_to_external.empty();
        const size_t ext_n = id_to_external.size();
        for (int j = 0; j < got; ++j) {
            const uint32_t iid = heap[static_cast<size_t>(j)].second;
            out_ids[j] = (has_ext && iid < ext_n) ? id_to_external[iid] : iid;
            if (out_dists) out_dists[j] = ec.i32_to_dist1(heap[static_cast<size_t>(j)].first);
        }
        for (int j = got; j < k_out; ++j) {
            out_ids[j] = UINT32_MAX;
            if (out_dists) out_dists[j] = std::numeric_limits<float>::max();
        }
        return;
    }
    thread_local std::vector<std::pair<float, uint32_t>, AlignedAlloc<std::pair<float, uint32_t>, 64>> rr;
    if (use_raw_s8) {
        rr.resize(n_rr);
        for (size_t j = 0; j < n_rr; ++j) {
            if (j + 4u < n_rr) {
                const int8_t* pf = s8_base + static_cast<size_t>(heap[j + 4u].second) * s8_stride;
                af_pf_l1(pf);
                if (s8_stride > 64u) af_pf_l1(pf + 64);
            }
            const uint32_t id = heap[j].second;
            rr[j] = {fallback_dist(id), id};
        }
        const int got = std::min<int>(k_out, static_cast<int>(n_rr));
        if (got > 0) {
            std::partial_sort(rr.begin(), rr.begin() + got, rr.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        const bool has_ext = !id_to_external.empty();
        const size_t ext_n = id_to_external.size();
        for (int j = 0; j < got; ++j) {
            const uint32_t iid = rr[static_cast<size_t>(j)].second;
            out_ids[j] = (has_ext && iid < ext_n) ? id_to_external[iid] : iid;
            if (out_dists) out_dists[j] = rr[static_cast<size_t>(j)].first;
        }
        for (int j = got; j < k_out; ++j) {
            out_ids[j] = UINT32_MAX;
            if (out_dists) out_dists[j] = std::numeric_limits<float>::max();
        }
        return;
    }
    rerankExactFp16AndWriteOut(
        rr, n_rr, k_out, query, use_dim, D, raw_base, has_raw, false, id_to_external, out_ids, out_dists,
        [&](size_t j) noexcept { return heap[j].second; },
        [](const float* q, const uint16_t* r0, const uint16_t* r1, const uint16_t* r2, const uint16_t* r3, int dim,
           float* d4) noexcept { l2_sq_f32_fp16_4x(q, r0, r1, r2, r3, dim, d4); },
        [](const float* q, const uint16_t* r, int dim) noexcept { return l2_sq_f32_fp16(q, r, dim); }, fallback_dist);
}

} // namespace

[[gnu::noinline]] void ArcFlareIndex::filteredExactScanImpl(const float* query, int dim, const uint32_t* ids,
                                                            size_t n_ids, int k_out, uint32_t* out_ids,
                                                            float* out_dists) const {
    if (!out_ids || k_out <= 0) return;
    if (!ids || n_ids == 0 || !graph_) {
        for (int i = 0; i < k_out; ++i) {
            out_ids[i] = UINT32_MAX;
            if (out_dists) out_dists[i] = std::numeric_limits<float>::max();
        }
        return;
    }

    const int D = prop_.dimension;
    const int use_dim = (dim > 0 && dim < D) ? dim : D;
    const bool use_ip = is_angular_ || is_inner_product_;
    const bool has_raw = !raw_flat_.empty();
    const uint16_t* __restrict__ raw_base = has_raw ? raw_flat_.data() : nullptr;
    const bool use_raw_s8 =
        !use_ip && has_raw_u8_ && !raw_s8_.empty() && raw_u8_dpad_ > 0 && rawNodeCount() >= graph_->size();
    const int8_t* __restrict__ s8_base = use_raw_s8 ? raw_s8_.data() : nullptr;
    const size_t s8_stride = use_raw_s8 ? static_cast<size_t>(raw_u8_dpad_) : 0u;

    if (n_ids > 64u && !use_ip && hasSQ4U() && !sq4u_rec_.empty() &&
        (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 || sq4u_stride_ == 128)) {
        auto prep_fn = [&](const float* q, std::vector<int8_t, AlignedAlloc<int8_t, 64>>& qbuf, int32_t& qq2) {
            prepareSq4uQueryFloat(q, qbuf, qq2);
        };
        auto fb_fn = [&](uint32_t id) {
            return use_raw_s8 ? evalRawS8Float(id, query) : evalExactStoreDist(query, id, nullptr);
        };
        if (sq4u_stride_ == 16) {
            filteredExactScanSq4u<16>(this, query, use_dim, D, raw_base, has_raw, s8_base, s8_stride, use_raw_s8,
                                      sq4u_rec_.data(), sq4u_step_, ids, n_ids, k_out, id_to_external_, out_ids,
                                      out_dists, prep_fn, fb_fn);
            return;
        }
        if (sq4u_stride_ == 32) {
            filteredExactScanSq4u<32>(this, query, use_dim, D, raw_base, has_raw, s8_base, s8_stride, use_raw_s8,
                                      sq4u_rec_.data(), sq4u_step_, ids, n_ids, k_out, id_to_external_, out_ids,
                                      out_dists, prep_fn, fb_fn);
            return;
        }
        if (sq4u_stride_ == 64) {
            filteredExactScanSq4u<64>(this, query, use_dim, D, raw_base, has_raw, s8_base, s8_stride, use_raw_s8,
                                      sq4u_rec_.data(), sq4u_step_, ids, n_ids, k_out, id_to_external_, out_ids,
                                      out_dists, prep_fn, fb_fn);
            return;
        }
        filteredExactScanSq4u<128>(this, query, use_dim, D, raw_base, has_raw, s8_base, s8_stride, use_raw_s8,
                                   sq4u_rec_.data(), sq4u_step_, ids, n_ids, k_out, id_to_external_, out_ids, out_dists,
                                   prep_fn, fb_fn);
        return;
    }

    std::vector<std::pair<float, uint32_t>> topk;
    topk.reserve(static_cast<size_t>(k_out) + 1u);
    auto push_cand = [&](float d, uint32_t internal_id) {
        if (static_cast<int>(topk.size()) < k_out) {
            topk.emplace_back(d, internal_id);
            if (static_cast<int>(topk.size()) == k_out) std::make_heap(topk.begin(), topk.end());
        } else if (d < topk.front().first || (d == topk.front().first && internal_id < topk.front().second)) {
            std::pop_heap(topk.begin(), topk.end());
            topk.back() = {d, internal_id};
            std::push_heap(topk.begin(), topk.end());
        }
    };

    if (use_raw_s8) {
        for (size_t i = 0; i < n_ids; ++i) {
            if (i + 8 < n_ids) {
                const int8_t* pf = s8_base + static_cast<size_t>(ids[i + 8]) * s8_stride;
                af_pf_l1(pf);
                if (s8_stride > 64u) af_pf_l1(pf + 64);
            }
            const uint32_t id = ids[i];
            push_cand(evalRawS8Float(id, query), id);
        }
    } else if (has_raw) {
        const size_t d_sz = static_cast<size_t>(D);
        size_t i = 0;
        constexpr size_t kPfDist = 12;
        for (; i + 4 <= n_ids; i += 4) {
            if (i + kPfDist + 3 < n_ids) {
                __builtin_prefetch(raw_base + static_cast<size_t>(ids[i + kPfDist]) * d_sz, 0, 1);
                __builtin_prefetch(raw_base + static_cast<size_t>(ids[i + kPfDist + 1]) * d_sz, 0, 1);
                __builtin_prefetch(raw_base + static_cast<size_t>(ids[i + kPfDist + 2]) * d_sz, 0, 1);
                __builtin_prefetch(raw_base + static_cast<size_t>(ids[i + kPfDist + 3]) * d_sz, 0, 1);
            }
            const uint32_t id0 = ids[i];
            const uint32_t id1 = ids[i + 1];
            const uint32_t id2 = ids[i + 2];
            const uint32_t id3 = ids[i + 3];
            const uint16_t* r0 = raw_base + static_cast<size_t>(id0) * d_sz;
            const uint16_t* r1 = raw_base + static_cast<size_t>(id1) * d_sz;
            const uint16_t* r2 = raw_base + static_cast<size_t>(id2) * d_sz;
            const uint16_t* r3 = raw_base + static_cast<size_t>(id3) * d_sz;
            float d4[4];
            if (use_ip) {
                ip_f32_fp16_4x(query, r0, r1, r2, r3, use_dim, d4);
                d4[0] = 1.0f - d4[0];
                d4[1] = 1.0f - d4[1];
                d4[2] = 1.0f - d4[2];
                d4[3] = 1.0f - d4[3];
            } else {
                l2_sq_f32_fp16_4x(query, r0, r1, r2, r3, use_dim, d4);
            }
            push_cand(d4[0], id0);
            push_cand(d4[1], id1);
            push_cand(d4[2], id2);
            push_cand(d4[3], id3);
        }
        for (; i < n_ids; ++i) {
            const uint32_t id = ids[i];
            const float d = scoreExactFp16(query, raw_base + static_cast<size_t>(id) * d_sz, use_dim, use_ip);
            push_cand(d, id);
        }
    } else {
        for (size_t i = 0; i < n_ids; ++i) {
            const uint32_t id = ids[i];
            const float d = evalExactStoreDist(query, id, nullptr);
            push_cand(d, id);
        }
    }

    std::sort(topk.begin(), topk.end());
    const int got = static_cast<int>(topk.size());
    const bool has_ext = !id_to_external_.empty();
    for (int j = 0; j < got; ++j) {
        const uint32_t iid = topk[static_cast<size_t>(j)].second;
        out_ids[j] = (has_ext && iid < id_to_external_.size()) ? id_to_external_[iid] : iid;
        if (out_dists) out_dists[j] = topk[static_cast<size_t>(j)].first;
    }
    for (int j = got; j < k_out; ++j) {
        out_ids[j] = UINT32_MAX;
        if (out_dists) out_dists[j] = std::numeric_limits<float>::max();
    }
}

[[gnu::noinline]] int BinaryIndex::filteredExactScanImpl(const uint8_t* query, const uint32_t* ids, size_t n_ids,
                                                         int k_out, int64_t* out_ids, uint32_t* out_dists) const {
    if (!out_ids || k_out <= 0) return 0;
    if (!ids || n_ids == 0 || n_ == 0) {
        for (int i = 0; i < k_out; ++i) {
            out_ids[i] = -1;
            if (out_dists) out_dists[i] = UINT32_MAX;
        }
        return 0;
    }

    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> q_words(stride_words_, 0ULL);
    packVector(query, q_words.data());
    const uint64_t* __restrict__ qp = q_words.data();

    std::vector<std::pair<uint32_t, uint32_t>> topk;
    topk.reserve(static_cast<size_t>(k_out) + 1u);
    auto push_cand = [&](uint32_t d, uint32_t internal_id) {
        if (static_cast<int>(topk.size()) < k_out) {
            topk.emplace_back(d, internal_id);
            if (static_cast<int>(topk.size()) == k_out) std::make_heap(topk.begin(), topk.end());
        } else if (d < topk.front().first || (d == topk.front().first && internal_id < topk.front().second)) {
            std::pop_heap(topk.begin(), topk.end());
            topk.back() = {d, internal_id};
            std::push_heap(topk.begin(), topk.end());
        }
    };

    size_t i = 0;
    for (; i + 4 <= n_ids; i += 4) {
        if (i + 15 < n_ids) {
            __builtin_prefetch(codePtr(ids[i + 12]), 0, 1);
            __builtin_prefetch(codePtr(ids[i + 13]), 0, 1);
            __builtin_prefetch(codePtr(ids[i + 14]), 0, 1);
            __builtin_prefetch(codePtr(ids[i + 15]), 0, 1);
        }
        uint32_t d4[4];
        const uint32_t id0 = ids[i], id1 = ids[i + 1], id2 = ids[i + 2], id3 = ids[i + 3];
        hammingDist4x(qp, codePtr(id0), codePtr(id1), codePtr(id2), codePtr(id3), stride_words_, d4);
        push_cand(d4[0], id0);
        push_cand(d4[1], id1);
        push_cand(d4[2], id2);
        push_cand(d4[3], id3);
    }
    for (; i < n_ids; ++i) {
        const uint32_t id = ids[i];
        push_cand(hammingDist(qp, codePtr(id), stride_words_), id);
    }

    std::sort(topk.begin(), topk.end());
    const int got = static_cast<int>(topk.size());
    for (int j = 0; j < got; ++j) {
        const uint32_t iid = topk[static_cast<size_t>(j)].second;
        out_ids[j] = (iid < internal_to_external_.size()) ? static_cast<int64_t>(internal_to_external_[iid])
                                                          : static_cast<int64_t>(iid);
        if (out_dists) out_dists[j] = topk[static_cast<size_t>(j)].first;
    }
    for (int j = got; j < k_out; ++j) {
        out_ids[j] = -1;
        if (out_dists) out_dists[j] = UINT32_MAX;
    }
    return got;
}

} // namespace ArcFlare
