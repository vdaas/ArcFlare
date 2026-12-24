// src/SparseIndex.cpp
// Weighted Sparse Inner-Product ANN index: Seismic/BMP-style Segment Block-Max SIMD Inverted Index.
#include "arcflare/SparseIndex.hpp"

#include "arcflare/AlignedAlloc.hpp"
#include "arcflare/BinaryIO.hpp"
#include "arcflare/unordered_dense.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
#include <emmintrin.h>
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
#include <arm_neon.h>
#endif

namespace ArcFlare {

namespace {

constexpr uint32_t kNone = 0xFFFFFFFFu;
constexpr uint32_t kFlatVocabLimit = 2000000u;

inline int resolveThreads(int n) {
#ifdef _OPENMP
    return n > 0 ? n : omp_get_max_threads();
#else
    (void)n;
    return 1;
#endif
}

inline uint64_t fnv1a64(const void* data, size_t len, uint64_t h = 14695981039346656037ULL) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct BlockEntry {
    uint32_t seg_id;
    uint32_t post_off;
    uint16_t post_len;
    uint16_t block_max_w8;
    float block_max;
};
static_assert(sizeof(BlockEntry) == 16);

// Exact float32 sparse inner product between two strictly ascending (index, value) arrays.
inline float sparseDotExact(const uint32_t* __restrict ai, const float* __restrict av, uint32_t la,
                            const uint32_t* __restrict bi, const float* __restrict bv, uint32_t lb) {
    if (la == 0 || lb == 0 || ai[la - 1] < bi[0] || bi[lb - 1] < ai[0]) return 0.0f;
    if (la > lb) {
        std::swap(ai, bi);
        std::swap(av, bv);
        std::swap(la, lb);
    }
    float sum = 0.0f;
    // Gallop when lengths are very skewed.
    if (static_cast<uint64_t>(la) * 16u < lb) {
        uint32_t pos = 0;
        for (uint32_t i = 0; i < la && pos < lb; ++i) {
            const uint32_t x = ai[i];
            uint32_t lo = pos, hi = pos, step = 1;
            while (hi < lb && bi[hi] < x) {
                lo = hi + 1;
                hi += step;
                step <<= 1;
            }
            const uint32_t end = hi < lb ? hi + 1 : lb;
            pos = static_cast<uint32_t>(std::lower_bound(bi + lo, bi + end, x) - bi);
            if (pos < lb && bi[pos] == x) {
                sum += av[i] * bv[pos];
            }
        }
        return sum;
    }
    uint32_t i = 0, j = 0;
    while (i < la && j < lb) {
        const uint32_t x = ai[i];
        const uint32_t y = bi[j];
        if (x == y) {
            sum += av[i] * bv[j];
            ++i;
            ++j;
        } else if (x < y) {
            ++i;
        } else {
            ++j;
        }
    }
    return sum;
}

// Accumulate q16 * uint8_t weights into L1-resident uint16_t acc16[0..seg_len-1].
inline void accumBlock16(uint16_t* __restrict acc, const uint16_t* __restrict docs, const uint8_t* __restrict weights,
                         uint32_t len, uint16_t q16) {
    uint32_t i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i vq = _mm512_set1_epi16(static_cast<int16_t>(q16));
    alignas(64) uint16_t tmp32[32];
    for (; i + 32 <= len; i += 32) {
        const __m256i w8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weights + i));
        const __m512i w16 = _mm512_cvtepu8_epi16(w8);
        const __m512i prod = _mm512_mullo_epi16(w16, vq);
        _mm512_store_si512(reinterpret_cast<__m512i*>(tmp32), prod);
        for (int k = 0; k < 32; ++k) {
            acc[docs[i + k]] += tmp32[k];
        }
    }
#elif defined(__AVX2__)
    const __m256i vq = _mm256_set1_epi16(static_cast<int16_t>(q16));
    alignas(32) uint16_t tmp16[16];
    for (; i + 16 <= len; i += 16) {
        const __m128i w8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(weights + i));
        const __m256i w16 = _mm256_cvtepu8_epi16(w8);
        const __m256i prod = _mm256_mullo_epi16(w16, vq);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp16), prod);
        for (int k = 0; k < 16; ++k) {
            acc[docs[i + k]] += tmp16[k];
        }
    }
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    const __m128i vq = _mm_set1_epi16(static_cast<int16_t>(q16));
    const __m128i zero = _mm_setzero_si128();
    alignas(16) uint16_t tmp8[8];
    for (; i + 8 <= len; i += 8) {
        const __m128i w8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(weights + i));
        const __m128i w16 = _mm_unpacklo_epi8(w8, zero);
        const __m128i prod = _mm_mullo_epi16(w16, vq);
        _mm_store_si128(reinterpret_cast<__m128i*>(tmp8), prod);
        for (int k = 0; k < 8; ++k) {
            acc[docs[i + k]] += tmp8[k];
        }
    }
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
    const uint16x8_t vq = vdupq_n_u16(q16);
    alignas(16) uint16_t tmp8[8];
    for (; i + 8 <= len; i += 8) {
        const uint8x8_t w8 = vld1_u8(weights + i);
        const uint16x8_t prod = vmulq_u16(vmovl_u8(w8), vq);
        vst1q_u16(tmp8, prod);
        for (int k = 0; k < 8; ++k) {
            acc[docs[i + k]] += tmp8[k];
        }
    }
#endif
    for (; i < len; ++i) {
        acc[docs[i]] += static_cast<uint16_t>(weights[i]) * q16;
    }
}

// Accumulate q_scaled * uint8_t weights into L1-resident acc[0..seg_len-1].
inline void accumBlock(float* __restrict acc, const uint16_t* __restrict docs, const uint8_t* __restrict weights,
                       uint32_t len, float q_scaled) {
    uint32_t i = 0;
#if defined(__AVX512F__)
    const __m512 vqs = _mm512_set1_ps(q_scaled);
    alignas(64) float tmp16[16];
    for (; i + 16 <= len; i += 16) {
        const __m128i w8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(weights + i));
        const __m512i w32 = _mm512_cvtepu8_epi32(w8);
        const __m512 wf = _mm512_mul_ps(_mm512_cvtepi32_ps(w32), vqs);
        _mm512_store_ps(tmp16, wf);
        for (int k = 0; k < 16; ++k) {
            acc[docs[i + k]] += tmp16[k];
        }
    }
#elif defined(__AVX2__)
    const __m256 vqs = _mm256_set1_ps(q_scaled);
    alignas(32) float tmp8[8];
    for (; i + 8 <= len; i += 8) {
        const __m128i w8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(weights + i));
        const __m256i w32 = _mm256_cvtepu8_epi32(w8);
        const __m256 wf = _mm256_mul_ps(_mm256_cvtepi32_ps(w32), vqs);
        _mm256_store_ps(tmp8, wf);
        acc[docs[i + 0]] += tmp8[0];
        acc[docs[i + 1]] += tmp8[1];
        acc[docs[i + 2]] += tmp8[2];
        acc[docs[i + 3]] += tmp8[3];
        acc[docs[i + 4]] += tmp8[4];
        acc[docs[i + 5]] += tmp8[5];
        acc[docs[i + 6]] += tmp8[6];
        acc[docs[i + 7]] += tmp8[7];
    }
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    const __m128 vqs = _mm_set1_ps(q_scaled);
    const __m128i zero = _mm_setzero_si128();
    alignas(16) float tmp4[4];
    for (; i + 4 <= len; i += 4) {
        uint32_t w4_raw = 0;
        std::memcpy(&w4_raw, weights + i, sizeof(w4_raw));
        const __m128i w8 = _mm_cvtsi32_si128(static_cast<int>(w4_raw));
        const __m128i w16 = _mm_unpacklo_epi8(w8, zero);
        const __m128i w32 = _mm_unpacklo_epi16(w16, zero);
        const __m128 wf = _mm_mul_ps(_mm_cvtepi32_ps(w32), vqs);
        _mm_store_ps(tmp4, wf);
        acc[docs[i + 0]] += tmp4[0];
        acc[docs[i + 1]] += tmp4[1];
        acc[docs[i + 2]] += tmp4[2];
        acc[docs[i + 3]] += tmp4[3];
    }
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
    const float32x4_t vqs = vdupq_n_f32(q_scaled);
    alignas(16) float tmp4[4];
    for (; i + 4 <= len; i += 4) {
        uint32_t w4_raw = 0;
        std::memcpy(&w4_raw, weights + i, sizeof(w4_raw));
        const uint8x8_t w8 = vreinterpret_u8_u32(vdup_n_u32(w4_raw));
        const uint32x4_t w32 = vmovl_u16(vget_low_u16(vmovl_u8(w8)));
        const float32x4_t wf = vmulq_f32(vcvtq_f32_u32(w32), vqs);
        vst1q_f32(tmp4, wf);
        acc[docs[i + 0]] += tmp4[0];
        acc[docs[i + 1]] += tmp4[1];
        acc[docs[i + 2]] += tmp4[2];
        acc[docs[i + 3]] += tmp4[3];
    }
#endif
    for (; i < len; ++i) {
        acc[docs[i]] += static_cast<float>(weights[i]) * q_scaled;
    }
}

struct Cand {
    float score;
    uint32_t id;
};

// Min-heap comparator: smallest score at heap[0] (tie-break: largest id evicted first).
struct MinHeapCmp {
    bool operator()(const Cand& a, const Cand& b) const noexcept {
        return a.score != b.score ? a.score > b.score : a.id < b.id;
    }
};

struct SparseData {
    SparseIndexParams p;
    uint32_t n = 0;
    uint32_t dim = 0;
    uint32_t num_segs = 0;
    uint32_t num_terms = 0;
    bool has_negative = false;

    // Exact CSR storage for final float32 rerank (indexed by internal doc ID)
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> doc_off;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> doc_idx;
    std::vector<float, AlignedAlloc<float, 64>> doc_val;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> internal_to_external;

    // Term vocabulary lookup: flat if dim <= kFlatVocabLimit, else hash map
    bool use_flat_vocab = true;
    std::vector<uint32_t> term_to_list;
    ankerl::unordered_dense::map<uint32_t, uint32_t> term_map;

    // Inverted index (per active term)
    std::vector<float, AlignedAlloc<float, 64>> term_scale;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> term_block_off; // size num_terms + 1
    std::vector<BlockEntry, AlignedAlloc<BlockEntry, 64>> blocks;
    std::vector<uint16_t, AlignedAlloc<uint16_t, 64>> post_doc;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> post_w;

    uint32_t lookupTerm(uint32_t term_id) const noexcept {
        if (use_flat_vocab) {
            return term_id < term_to_list.size() ? term_to_list[term_id] : kNone;
        }
        auto it = term_map.find(term_id);
        return it != term_map.end() ? it->second : kNone;
    }
};

struct SparseScratch {
    std::vector<float, AlignedAlloc<float, 64>> acc;
    std::vector<uint16_t, AlignedAlloc<uint16_t, 64>> acc16;
    std::vector<float, AlignedAlloc<float, 64>> seg_ub;
    std::vector<float, AlignedAlloc<float, 64>> seg_w8_ub;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> active_segs;
    struct QTerm {
        uint32_t list_id;
        float q_val;
        float q_scaled;
        uint16_t q16;
    };
    std::vector<QTerm> qterms;
    std::vector<std::pair<uint32_t, float>> q_exact;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> q_idx;
    std::vector<float, AlignedAlloc<float, 64>> q_val;
    std::vector<Cand> heap;
    std::vector<uint8_t> vis; // used only if fallback top-up is needed
};
thread_local SparseScratch tls_sparse;

void validateParams(const SparseIndexParams& p) {
    if (p.block_size == 0 || p.block_size > 65536u) {
        throw std::invalid_argument("SparseIndex: block_size must be in [1, 65536]");
    }
    if (!std::isfinite(p.min_weight) || p.min_weight < 0.0f) {
        throw std::invalid_argument("SparseIndex: min_weight must be finite and >= 0");
    }
    if (!std::isfinite(p.inv_keep_mass) || p.inv_keep_mass <= 0.0f || p.inv_keep_mass > 1.0f) {
        throw std::invalid_argument("SparseIndex: inv_keep_mass must be in (0, 1]");
    }
}

void validateSearchParams(const SparseSearchParams& sp) {
    if (!std::isfinite(sp.query_mass_ratio) || sp.query_mass_ratio <= 0.0f || sp.query_mass_ratio > 1.0f) {
        throw std::invalid_argument("SparseIndex: query_mass_ratio must be in (0, 1]");
    }
    if (!std::isfinite(sp.heap_relax) || sp.heap_relax <= 0.0f || sp.heap_relax > 1.0f) {
        throw std::invalid_argument("SparseIndex: heap_relax must be in (0, 1]");
    }
}

void buildIndex(SparseData& D, const uint64_t* offsets, const uint32_t* indices, const float* values, uint32_t n,
                int nt) {
    (void)nt;
    D.n = n;
    D.num_segs = (n == 0) ? 0u : (n + D.p.block_size - 1u) / D.p.block_size;
    if (n == 0) {
        D.doc_off.assign(1, 0);
        D.dim = 0;
        D.num_terms = 0;
        D.term_block_off.assign(1, 0);
        return;
    }

    // 1. Ingest, sort, deduplicate (sum duplicate term indices), validate finite values.
    std::vector<uint32_t> row_lens(n, 0);
    std::vector<std::vector<std::pair<uint32_t, float>>> rows(n);
    std::atomic<bool> bad_val{false};
    bool any_neg = false;
    uint32_t max_tid = 0;

#ifdef _OPENMP
#pragma omp parallel num_threads(nt) reduction(max : max_tid) reduction(| : any_neg)
#endif
    {
        std::vector<std::pair<uint32_t, float>> tmp;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            const uint64_t beg = offsets[i];
            const uint64_t end = offsets[i + 1];
            const uint64_t len = end - beg;
            if (len == 0) continue;
            tmp.clear();
            tmp.reserve(len);
            for (uint64_t p = beg; p < end; ++p) {
                const float v = values[p];
                if (!std::isfinite(v)) {
                    bad_val.store(true, std::memory_order_relaxed);
                    break;
                }
                tmp.emplace_back(indices[p], v);
            }
            if (bad_val.load(std::memory_order_relaxed)) continue;
            std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            auto& out = rows[i];
            out.reserve(tmp.size());
            for (size_t k = 0; k < tmp.size();) {
                const uint32_t tid = tmp[k].first;
                float sum = tmp[k].second;
                size_t k2 = k + 1;
                while (k2 < tmp.size() && tmp[k2].first == tid) {
                    sum += tmp[k2].second;
                    ++k2;
                }
                if (std::fabs(sum) > D.p.min_weight && sum != 0.0f) {
                    out.emplace_back(tid, sum);
                    if (tid > max_tid) max_tid = tid;
                    if (sum < 0.0f) any_neg = true;
                }
                k = k2;
            }
            row_lens[i] = static_cast<uint32_t>(out.size());
        }
    }
    if (bad_val.load()) {
        throw std::invalid_argument("SparseIndex::build: non-finite (NaN/Inf) value in input");
    }

    D.has_negative = any_neg;

    // 1b. Document-Cluster Reordering (BP / Dominant-Term Grouping):
    // Compute each document's (top1_term_id, top2_term_id) by max |weight| and sort by (top1, top2, orig_id).
    struct DocOrderKey {
        uint32_t top1;
        uint32_t top2;
        uint32_t orig_id;
    };
    std::vector<DocOrderKey> order(n);
#ifdef _OPENMP
#pragma omp parallel for if (nt > 1 && n >= 1024) num_threads(nt) schedule(static)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
        const auto& r = rows[i];
        uint32_t t1 = kNone, t2 = kNone;
        float w1 = -1.0f, w2 = -1.0f;
        for (const auto& [tid, val] : r) {
            const float aw = std::fabs(val);
            if (aw > w1 || (aw == w1 && tid < t1)) {
                w2 = w1;
                t2 = t1;
                w1 = aw;
                t1 = tid;
            } else if (aw > w2 || (aw == w2 && tid < t2)) {
                w2 = aw;
                t2 = tid;
            }
        }
        order[i] = DocOrderKey{t1, t2, static_cast<uint32_t>(i)};
    }
    std::sort(order.begin(), order.end(), [](const DocOrderKey& a, const DocOrderKey& b) {
        if (a.top1 != b.top1) return a.top1 < b.top1;
        if (a.top2 != b.top2) return a.top2 < b.top2;
        return a.orig_id < b.orig_id;
    });

    D.internal_to_external.resize(n);
    D.doc_off.resize(static_cast<size_t>(n) + 1u);
    D.doc_off[0] = 0;
    for (uint32_t int_id = 0; int_id < n; ++int_id) {
        const uint32_t ext_id = order[int_id].orig_id;
        D.internal_to_external[int_id] = ext_id;
        D.doc_off[int_id + 1] = D.doc_off[int_id] + row_lens[ext_id];
    }
    const uint64_t nnz = D.doc_off[n];
    D.doc_idx.resize(nnz);
    D.doc_val.resize(nnz);
    if (nnz == 0) {
        D.dim = 0;
        D.num_terms = 0;
        D.term_block_off.assign(1, 0);
        return;
    }
    D.dim = max_tid + 1u;

#ifdef _OPENMP
#pragma omp parallel for if (nt > 1 && n >= 1024) num_threads(nt) schedule(static)
#endif
    for (int64_t int_id = 0; int_id < static_cast<int64_t>(n); ++int_id) {
        const uint32_t ext_id = D.internal_to_external[int_id];
        const auto& r = rows[ext_id];
        const uint64_t off = D.doc_off[int_id];
        for (size_t k = 0; k < r.size(); ++k) {
            D.doc_idx[off + k] = r[k].first;
            D.doc_val[off + k] = r[k].second;
        }
        std::vector<std::pair<uint32_t, float>>().swap(rows[ext_id]);
    }
    std::vector<std::vector<std::pair<uint32_t, float>>>().swap(rows);

    // 1c. Optional inverted-posting L1-mass pruning (forward D.doc_idx/D.doc_val remain 100% intact for rerank).
    std::vector<uint8_t> inv_keep;
    if (D.p.inv_keep_mass < 1.0f) {
        inv_keep.assign(nnz, 0u);
#ifdef _OPENMP
#pragma omp parallel if (nt > 1 && n >= 1024) num_threads(nt)
#endif
        {
            struct KeepEntry {
                float abs_w;
                uint32_t tid;
                uint64_t pos;
            };
            std::vector<KeepEntry> entries;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
            for (int64_t doc = 0; doc < static_cast<int64_t>(n); ++doc) {
                const uint64_t beg = D.doc_off[doc];
                const uint64_t end = D.doc_off[doc + 1];
                if (beg == end) continue;
                entries.clear();
                entries.reserve(static_cast<size_t>(end - beg));
                double tot_mass = 0.0;
                for (uint64_t p = beg; p < end; ++p) {
                    const float aw = std::fabs(D.doc_val[p]);
                    tot_mass += static_cast<double>(aw);
                    entries.push_back({aw, D.doc_idx[p], p});
                }
                if (tot_mass <= 0.0) continue;
                std::sort(entries.begin(), entries.end(), [](const KeepEntry& a, const KeepEntry& b) {
                    if (a.abs_w != b.abs_w) return a.abs_w > b.abs_w;
                    return a.tid < b.tid;
                });
                const double target = tot_mass * static_cast<double>(D.p.inv_keep_mass);
                double acc_mass = 0.0;
                for (size_t i = 0; i < entries.size(); ++i) {
                    inv_keep[entries[i].pos] = 1u;
                    acc_mass += static_cast<double>(entries[i].abs_w);
                    if (acc_mass >= target) break;
                }
            }
        }
    }

    // 2. Build vocabulary mapping & per-term stats (df, max_w).
    std::vector<uint32_t> list_to_term;
    std::vector<uint32_t> term_df;
    std::vector<float> term_max_w;

    if (D.dim <= kFlatVocabLimit) {
        D.use_flat_vocab = true;
        D.term_to_list.assign(D.dim, kNone);
        for (uint64_t p = 0; p < nnz; ++p) {
            if (!inv_keep.empty() && !inv_keep[p]) continue;
            const uint32_t tid = D.doc_idx[p];
            const float w = std::fabs(D.doc_val[p]);
            uint32_t lid = D.term_to_list[tid];
            if (lid == kNone) {
                lid = static_cast<uint32_t>(list_to_term.size());
                D.term_to_list[tid] = lid;
                list_to_term.push_back(tid);
                term_df.push_back(1u);
                term_max_w.push_back(w);
            } else {
                ++term_df[lid];
                if (w > term_max_w[lid]) term_max_w[lid] = w;
            }
        }
    } else {
        D.use_flat_vocab = false;
        D.term_map.reserve(std::min<size_t>(nnz, 1u << 20));
        for (uint64_t p = 0; p < nnz; ++p) {
            if (!inv_keep.empty() && !inv_keep[p]) continue;
            const uint32_t tid = D.doc_idx[p];
            const float w = std::fabs(D.doc_val[p]);
            auto [it, inserted] = D.term_map.try_emplace(tid, static_cast<uint32_t>(list_to_term.size()));
            if (inserted) {
                list_to_term.push_back(tid);
                term_df.push_back(1u);
                term_max_w.push_back(w);
            } else {
                const uint32_t lid = it->second;
                ++term_df[lid];
                if (w > term_max_w[lid]) term_max_w[lid] = w;
            }
        }
    }

    const uint32_t T = static_cast<uint32_t>(list_to_term.size());
    D.num_terms = T;
    D.term_scale.resize(T);
    for (uint32_t t = 0; t < T; ++t) {
        D.term_scale[t] = (term_max_w[t] > 0.0f) ? (term_max_w[t] / 255.0f) : 1.0f;
    }

    // 3. Build flat postings per term (doc_id ascending because we iterate doc 0..n-1).
    std::vector<uint64_t> raw_off(static_cast<size_t>(T) + 1u, 0);
    for (uint32_t t = 0; t < T; ++t) raw_off[t + 1] = raw_off[t] + term_df[t];
    const uint64_t inv_nnz = raw_off[T];

    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> raw_doc(inv_nnz);
    std::vector<float, AlignedAlloc<float, 64>> raw_val(inv_nnz);
    std::vector<uint64_t> cur_off(raw_off.begin(), raw_off.begin() + T);

    for (uint32_t doc = 0; doc < n; ++doc) {
        const uint64_t beg = D.doc_off[doc];
        const uint64_t end = D.doc_off[doc + 1];
        for (uint64_t p = beg; p < end; ++p) {
            if (!inv_keep.empty() && !inv_keep[p]) continue;
            const uint32_t lid = D.lookupTerm(D.doc_idx[p]);
            const uint64_t dst = cur_off[lid]++;
            raw_doc[dst] = doc;
            raw_val[dst] = D.doc_val[p];
        }
    }

    // 4. Partition each term's postings into segment blocks & quantize weights to uint8_t [1..255].
    const uint32_t B = D.p.block_size;
    D.term_block_off.assign(static_cast<size_t>(T) + 1u, 0u);
    D.post_doc.resize(inv_nnz);
    D.post_w.resize(inv_nnz);

    std::vector<uint32_t> term_nblocks(T, 0);
#ifdef _OPENMP
#pragma omp parallel for if (nt > 1 && T >= 256) num_threads(nt) schedule(dynamic, 64)
#endif
    for (int64_t ti = 0; ti < static_cast<int64_t>(T); ++ti) {
        const uint32_t t = static_cast<uint32_t>(ti);
        const uint64_t beg = raw_off[t];
        const uint64_t end = raw_off[t + 1];
        const float inv_scale = (term_max_w[t] > 0.0f) ? (255.0f / term_max_w[t]) : 0.0f;
        uint32_t nb = 0;
        uint32_t prev_seg = kNone;
        for (uint64_t p = beg; p < end; ++p) {
            const uint32_t doc = raw_doc[p];
            const uint32_t seg = doc / B;
            if (seg != prev_seg) {
                ++nb;
                prev_seg = seg;
            }
            D.post_doc[p] = static_cast<uint16_t>(doc % B);
            const float w = raw_val[p];
            const int q = (w > 0.0f) ? static_cast<int>(std::lround(w * inv_scale)) : 0;
            D.post_w[p] = static_cast<uint8_t>(std::clamp(q, (w > 0.0f ? 1 : 0), 255));
        }
        term_nblocks[t] = nb;
    }

    for (uint32_t t = 0; t < T; ++t) D.term_block_off[t + 1] = D.term_block_off[t] + term_nblocks[t];
    D.blocks.resize(D.term_block_off[T]);

#ifdef _OPENMP
#pragma omp parallel for if (nt > 1 && T >= 256) num_threads(nt) schedule(dynamic, 64)
#endif
    for (int64_t ti = 0; ti < static_cast<int64_t>(T); ++ti) {
        const uint32_t t = static_cast<uint32_t>(ti);
        const uint64_t beg = raw_off[t];
        const uint64_t end = raw_off[t + 1];
        uint32_t b_idx = D.term_block_off[t];
        uint64_t p = beg;
        while (p < end) {
            const uint32_t seg = raw_doc[p] / B;
            uint64_t p2 = p;
            float bmax = 0.0f;
            uint16_t bmax_w8 = 0;
            while (p2 < end && (raw_doc[p2] / B) == seg) {
                if (raw_val[p2] > bmax) bmax = raw_val[p2];
                if (D.post_w[p2] > bmax_w8) bmax_w8 = D.post_w[p2];
                ++p2;
            }
            D.blocks[b_idx++] = BlockEntry{seg, static_cast<uint32_t>(p), static_cast<uint16_t>(p2 - p), bmax_w8, bmax};
            p = p2;
        }
    }
}

} // namespace

struct SparseIndex::Impl : SparseData {};

SparseIndex::SparseIndex(const SparseIndexParams& p) : impl_(new Impl) {
    validateParams(p);
    impl_->p = p;
}

SparseIndex::~SparseIndex() = default;
SparseIndex::SparseIndex(SparseIndex&&) noexcept = default;
SparseIndex& SparseIndex::operator=(SparseIndex&&) noexcept = default;

uint32_t SparseIndex::size() const {
    return impl_->n;
}

uint32_t SparseIndex::dim() const {
    return impl_->dim;
}

void SparseIndex::build(const uint64_t* offsets, const uint32_t* indices, const float* values, uint32_t n,
                        int n_threads) {
    const SparseIndexParams P = impl_->p;
    if (n >= kNone) throw std::invalid_argument("SparseIndex::build: n must be < 2^32 - 1");
    if (!offsets) throw std::invalid_argument("SparseIndex::build: offsets is null");
    if (offsets[0] != 0) throw std::invalid_argument("SparseIndex::build: offsets[0] must be 0");
    for (uint32_t i = 0; i < n; ++i) {
        if (offsets[i + 1] < offsets[i])
            throw std::invalid_argument("SparseIndex::build: offsets must be non-decreasing");
    }
    if (offsets[n] != 0 && (!indices || !values)) {
        throw std::invalid_argument("SparseIndex::build: indices/values null with non-zero offsets[n]");
    }
    const int nt = resolveThreads(n_threads);
    Impl L;
    L.p = P;
    buildIndex(L, offsets, indices, values, n, nt);
    *impl_ = std::move(L);
}

uint32_t SparseIndex::search(const uint32_t* q_indices, const float* q_values, uint32_t qlen, uint32_t k,
                             const SparseSearchParams& sp, uint32_t* out_ids, float* out_scores) const {
    validateSearchParams(sp);
    const Impl& D = *impl_;
    if (k == 0 || D.n == 0) return 0;
    if (qlen > 0 && (!q_indices || !q_values)) {
        throw std::invalid_argument("SparseIndex::search: q_indices/q_values null with qlen > 0");
    }
    const uint32_t kk = std::min(k, D.n);

    if (qlen == 0 || D.num_terms == 0) {
        for (uint32_t i = 0; i < kk; ++i) {
            out_ids[i] = D.internal_to_external[i];
            out_scores[i] = 0.0f;
        }
        return kk;
    }

    SparseScratch& S = tls_sparse;
    // Normalize query: sort & sum duplicate term_ids.
    S.q_exact.clear();
    S.q_exact.reserve(qlen);
    bool strictly_asc = true;
    for (uint32_t i = 0; i < qlen; ++i) {
        const float v = q_values[i];
        if (!std::isfinite(v)) throw std::invalid_argument("SparseIndex::search: non-finite query value");
        if (i > 0 && q_indices[i - 1] >= q_indices[i]) strictly_asc = false;
        if (v != 0.0f) S.q_exact.emplace_back(q_indices[i], v);
    }
    if (!strictly_asc && S.q_exact.size() > 1) {
        std::sort(S.q_exact.begin(), S.q_exact.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        size_t w = 0;
        for (size_t r = 0; r < S.q_exact.size();) {
            const uint32_t tid = S.q_exact[r].first;
            float sum = S.q_exact[r].second;
            size_t r2 = r + 1;
            while (r2 < S.q_exact.size() && S.q_exact[r2].first == tid) {
                sum += S.q_exact[r2].second;
                ++r2;
            }
            if (sum != 0.0f) S.q_exact[w++] = {tid, sum};
            r = r2;
        }
        S.q_exact.resize(w);
    }

    S.q_idx.resize(S.q_exact.size());
    S.q_val.resize(S.q_exact.size());
    for (size_t i = 0; i < S.q_exact.size(); ++i) {
        S.q_idx[i] = S.q_exact[i].first;
        S.q_val[i] = S.q_exact[i].second;
    }

    // Fallback exact scan if dataset has negative weights or all query terms are negative.
    if (D.has_negative) {
        S.heap.clear();
        MinHeapCmp cmp;
        for (uint32_t doc = 0; doc < D.n; ++doc) {
            const uint64_t beg = D.doc_off[doc];
            const uint32_t len = static_cast<uint32_t>(D.doc_off[doc + 1] - beg);
            const float sc = sparseDotExact(S.q_idx.data(), S.q_val.data(), static_cast<uint32_t>(S.q_idx.size()),
                                            D.doc_idx.data() + beg, D.doc_val.data() + beg, len);
            if (S.heap.size() < kk) {
                S.heap.push_back({sc, doc});
                std::push_heap(S.heap.begin(), S.heap.end(), cmp);
            } else if (sc > S.heap[0].score || (sc == S.heap[0].score && doc < S.heap[0].id)) {
                std::pop_heap(S.heap.begin(), S.heap.end(), cmp);
                S.heap.back() = {sc, doc};
                std::push_heap(S.heap.begin(), S.heap.end(), cmp);
            }
        }
        std::sort(S.heap.begin(), S.heap.end(), [&](const Cand& a, const Cand& b) {
            if (a.score != b.score) return a.score > b.score;
            return D.internal_to_external[a.id] < D.internal_to_external[b.id];
        });
        for (uint32_t i = 0; i < kk; ++i) {
            out_ids[i] = D.internal_to_external[S.heap[i].id];
            out_scores[i] = S.heap[i].score;
        }
        return kk;
    }

    // Build active query terms for quantized block-max phase (positive query weights).
    S.qterms.clear();
    double total_mass = 0.0;
    for (size_t i = 0; i < S.q_exact.size(); ++i) {
        const float qv = S.q_exact[i].second;
        if (qv <= 0.0f) continue;
        const uint32_t lid = D.lookupTerm(S.q_exact[i].first);
        if (lid == kNone) continue;
        total_mass += static_cast<double>(qv);
        S.qterms.push_back({lid, qv, qv * D.term_scale[lid], 0u});
    }

    if (S.qterms.empty()) {
        for (uint32_t i = 0; i < kk; ++i) {
            out_ids[i] = D.internal_to_external[i];
            out_scores[i] = 0.0f;
        }
        return kk;
    }

    // Query-term pruning: keep largest q_val terms covering query_mass_ratio of L1 mass.
    if (sp.query_mass_ratio < 1.0f && S.qterms.size() > 1) {
        std::sort(S.qterms.begin(), S.qterms.end(), [](const auto& a, const auto& b) { return a.q_val > b.q_val; });
        const double target = total_mass * static_cast<double>(sp.query_mass_ratio);
        double cum = 0.0;
        size_t keep = 0;
        while (keep < S.qterms.size()) {
            cum += static_cast<double>(S.qterms[keep].q_val);
            ++keep;
            if (cum >= target) break;
        }
        S.qterms.resize(keep);
    }

    // Compute segment upper bounds (exact float seg_ub and quantized-w8 upper bound seg_w8_ub).
    const uint32_t num_segs = D.num_segs;
    if (S.seg_ub.size() < num_segs) S.seg_ub.assign(num_segs, 0.0f);
    if (S.seg_w8_ub.size() < num_segs) S.seg_w8_ub.assign(num_segs, 0.0f);
    S.active_segs.clear();

    const BlockEntry* blocks = D.blocks.data();
    for (const auto& qt : S.qterms) {
        const uint32_t b_beg = D.term_block_off[qt.list_id];
        const uint32_t b_end = D.term_block_off[qt.list_id + 1];
        for (uint32_t b = b_beg; b < b_end; ++b) {
            const uint32_t seg = blocks[b].seg_id;
            if (S.seg_ub[seg] == 0.0f) S.active_segs.push_back(seg);
            S.seg_ub[seg] += qt.q_val * blocks[b].block_max;
            S.seg_w8_ub[seg] += qt.q_scaled * static_cast<float>(blocks[b].block_max_w8);
        }
    }

    float max_w8_ub = 0.0f;
    for (uint32_t seg : S.active_segs) {
        if (S.seg_w8_ub[seg] > max_w8_ub) max_w8_ub = S.seg_w8_ub[seg];
        S.seg_w8_ub[seg] = 0.0f;
    }

    // Sort active segments by upper bound descending.
    std::sort(S.active_segs.begin(), S.active_segs.end(),
              [&](uint32_t a, uint32_t b) { return S.seg_ub[a] > S.seg_ub[b]; });

    const uint32_t B = D.p.block_size;
    const uint32_t rerank_k = std::min(D.n, sp.rerank ? std::max(sp.rerank, kk) : std::max(kk * 4u, 64u));

    S.heap.clear();
    S.heap.reserve(rerank_k + 1u);
    MinHeapCmp cmp;

    const uint16_t* post_doc = D.post_doc.data();
    const uint8_t* post_w = D.post_w.data();

    // Use uint16_t fixed-point accumulator when |qterms| <= 200 and max_w8_ub > 0 (guaranteed <= 65535).
    const bool use_u16 = (S.qterms.size() <= 200u) && (max_w8_ub > 0.0f);
    if (use_u16) {
        const double budget = 65535.0 - 255.0 * static_cast<double>(S.qterms.size());
        const double scale16 = budget / static_cast<double>(max_w8_ub);
        const float inv_scale16 = static_cast<float>(1.0 / scale16);
        for (auto& qt : S.qterms) {
            const double q16_d = std::lround(static_cast<double>(qt.q_scaled) * scale16);
            qt.q16 = static_cast<uint16_t>(std::clamp(q16_d, 1.0, 65280.0));
        }

        const size_t acc_pad16 = static_cast<size_t>(B) + 32u;
        if (S.acc16.size() < acc_pad16) S.acc16.resize(acc_pad16);
        uint16_t* __restrict acc16 = S.acc16.data();

        uint16_t threshold16 = 0;
        float threshold_f = 0.0f;
        const float prune_slack = 64.0f * static_cast<float>(S.qterms.size()) * inv_scale16;

        for (size_t si = 0; si < S.active_segs.size(); ++si) {
            const uint32_t seg = S.active_segs[si];
            const float ub = S.seg_ub[seg];
            S.seg_ub[seg] = 0.0f;

            if (S.heap.size() >= rerank_k && ub * sp.heap_relax <= threshold_f) {
                for (size_t r = si + 1; r < S.active_segs.size(); ++r) S.seg_ub[S.active_segs[r]] = 0.0f;
                break;
            }

            const uint32_t seg_base = seg * B;
            const uint32_t seg_len = std::min(B, D.n - seg_base);
            std::memset(acc16, 0, static_cast<size_t>(seg_len) * sizeof(uint16_t));

            for (const auto& qt : S.qterms) {
                const uint32_t b_beg = D.term_block_off[qt.list_id];
                const uint32_t b_end = D.term_block_off[qt.list_id + 1];
                uint32_t lo = b_beg, hi = b_end;
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1);
                    if (blocks[mid].seg_id < seg)
                        lo = mid + 1;
                    else
                        hi = mid;
                }
                if (lo < b_end && blocks[lo].seg_id == seg) {
                    const auto& blk = blocks[lo];
                    if (lo + 1 < b_end) {
                        __builtin_prefetch(post_doc + blocks[lo + 1].post_off, 0, 3);
                        __builtin_prefetch(post_w + blocks[lo + 1].post_off, 0, 3);
                    }
                    accumBlock16(acc16, post_doc + blk.post_off, post_w + blk.post_off, blk.post_len, qt.q16);
                }
            }

            auto push_cand16 = [&](uint32_t local_d, uint16_t sc16) __attribute__((always_inline)) {
                if (sc16 <= threshold16 && S.heap.size() >= rerank_k) return;
                const uint32_t doc_id = seg_base + local_d;
                const float sc = static_cast<float>(sc16);
                if (S.heap.size() < rerank_k) {
                    S.heap.push_back({sc, doc_id});
                    std::push_heap(S.heap.begin(), S.heap.end(), cmp);
                    if (S.heap.size() == rerank_k) {
                        threshold16 = static_cast<uint16_t>(S.heap[0].score);
                        threshold_f = std::max(0.0f, S.heap[0].score * inv_scale16 - prune_slack);
                    }
                } else if (sc > S.heap[0].score) {
                    std::pop_heap(S.heap.begin(), S.heap.end(), cmp);
                    S.heap.back() = {sc, doc_id};
                    std::push_heap(S.heap.begin(), S.heap.end(), cmp);
                    threshold16 = static_cast<uint16_t>(S.heap[0].score);
                    threshold_f = std::max(0.0f, S.heap[0].score * inv_scale16 - prune_slack);
                }
            };

            uint32_t d = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
            const __m512i vth = _mm512_set1_epi16(static_cast<int16_t>(threshold16));
            for (; d + 32 <= seg_len; d += 32) {
                const __m512i va = _mm512_load_si512(reinterpret_cast<const __m512i*>(acc16 + d));
                uint32_t m = static_cast<uint32_t>(_mm512_cmpgt_epu16_mask(va, vth));
                while (m) {
                    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m));
                    m &= m - 1;
                    push_cand16(d + bit, acc16[d + bit]);
                }
            }
#elif defined(__AVX2__)
            const __m256i bias = _mm256_set1_epi16(static_cast<int16_t>(0x8000));
            const __m256i vth = _mm256_xor_si256(_mm256_set1_epi16(static_cast<int16_t>(threshold16)), bias);
            for (; d + 16 <= seg_len; d += 16) {
                const __m256i va =
                    _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc16 + d)), bias);
                const __m256i cmp16 = _mm256_cmpgt_epi16(va, vth);
                uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(cmp16)) & 0x55555555u;
                while (m) {
                    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m)) >> 1;
                    m &= m - 1;
                    push_cand16(d + bit, acc16[d + bit]);
                }
            }
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
            const __m128i bias = _mm_set1_epi16(static_cast<int16_t>(0x8000));
            const __m128i vth = _mm_xor_si128(_mm_set1_epi16(static_cast<int16_t>(threshold16)), bias);
            for (; d + 8 <= seg_len; d += 8) {
                const __m128i va = _mm_xor_si128(_mm_load_si128(reinterpret_cast<const __m128i*>(acc16 + d)), bias);
                const __m128i cmp16 = _mm_cmpgt_epi16(va, vth);
                uint32_t m = static_cast<uint32_t>(_mm_movemask_epi8(cmp16)) & 0x5555u;
                while (m) {
                    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m)) >> 1;
                    m &= m - 1;
                    push_cand16(d + bit, acc16[d + bit]);
                }
            }
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
            const uint16x8_t vth = vdupq_n_u16(threshold16);
            for (; d + 8 <= seg_len; d += 8) {
                const uint16x8_t cmp16 = vcgtq_u16(vld1q_u16(acc16 + d), vth);
                if (vmaxvq_u16(cmp16) == 0) continue;
                for (uint32_t k = 0; k < 8; ++k) {
                    if (acc16[d + k] > threshold16) push_cand16(d + k, acc16[d + k]);
                }
            }
#endif
            for (; d < seg_len; ++d) {
                if (acc16[d] > threshold16) push_cand16(d, acc16[d]);
            }
        }
    } else {
        const size_t acc_pad = static_cast<size_t>(B) + 16u;
        if (S.acc.size() < acc_pad) S.acc.resize(acc_pad);
        float* __restrict acc = S.acc.data();
        float threshold = 0.0f;

        for (size_t si = 0; si < S.active_segs.size(); ++si) {
            const uint32_t seg = S.active_segs[si];
            const float ub = S.seg_ub[seg];
            S.seg_ub[seg] = 0.0f;

            if (S.heap.size() >= rerank_k && ub * sp.heap_relax <= threshold) {
                for (size_t r = si + 1; r < S.active_segs.size(); ++r) S.seg_ub[S.active_segs[r]] = 0.0f;
                break;
            }

            const uint32_t seg_base = seg * B;
            const uint32_t seg_len = std::min(B, D.n - seg_base);
            std::memset(acc, 0, static_cast<size_t>(seg_len) * sizeof(float));

            for (const auto& qt : S.qterms) {
                const uint32_t b_beg = D.term_block_off[qt.list_id];
                const uint32_t b_end = D.term_block_off[qt.list_id + 1];
                uint32_t lo = b_beg, hi = b_end;
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1);
                    if (blocks[mid].seg_id < seg)
                        lo = mid + 1;
                    else
                        hi = mid;
                }
                if (lo < b_end && blocks[lo].seg_id == seg) {
                    const auto& blk = blocks[lo];
                    if (lo + 1 < b_end) {
                        __builtin_prefetch(post_doc + blocks[lo + 1].post_off, 0, 3);
                        __builtin_prefetch(post_w + blocks[lo + 1].post_off, 0, 3);
                    }
                    accumBlock(acc, post_doc + blk.post_off, post_w + blk.post_off, blk.post_len, qt.q_scaled);
                }
            }

            auto push_cand = [&](uint32_t local_d, float sc) __attribute__((always_inline)) {
                if (sc <= threshold && S.heap.size() >= rerank_k) return;
                const uint32_t doc_id = seg_base + local_d;
                if (S.heap.size() < rerank_k) {
                    S.heap.push_back({sc, doc_id});
                    std::push_heap(S.heap.begin(), S.heap.end(), cmp);
                    if (S.heap.size() == rerank_k) threshold = S.heap[0].score;
                } else if (sc > S.heap[0].score) {
                    std::pop_heap(S.heap.begin(), S.heap.end(), cmp);
                    S.heap.back() = {sc, doc_id};
                    std::push_heap(S.heap.begin(), S.heap.end(), cmp);
                    threshold = S.heap[0].score;
                }
            };

            uint32_t d = 0;
#if defined(__AVX512F__)
            const __m512 vth = _mm512_set1_ps(threshold);
            for (; d + 16 <= seg_len; d += 16) {
                const __m512 va = _mm512_loadu_ps(acc + d);
                uint32_t m = static_cast<uint32_t>(_mm512_cmp_ps_mask(va, vth, _CMP_GT_OQ));
                while (m) {
                    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m));
                    m &= m - 1;
                    push_cand(d + bit, acc[d + bit]);
                }
            }
#elif defined(__AVX2__)
            const __m256 vth = _mm256_set1_ps(threshold);
            for (; d + 8 <= seg_len; d += 8) {
                const __m256 va = _mm256_loadu_ps(acc + d);
                uint32_t m = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(va, vth, _CMP_GT_OQ)));
                while (m) {
                    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m));
                    m &= m - 1;
                    push_cand(d + bit, acc[d + bit]);
                }
            }
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
            const __m128 vth = _mm_set1_ps(threshold);
            for (; d + 4 <= seg_len; d += 4) {
                const __m128 va = _mm_load_ps(acc + d);
                uint32_t m = static_cast<uint32_t>(_mm_movemask_ps(_mm_cmpgt_ps(va, vth)));
                while (m) {
                    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m));
                    m &= m - 1;
                    push_cand(d + bit, acc[d + bit]);
                }
            }
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
            const float32x4_t vth = vdupq_n_f32(threshold);
            for (; d + 4 <= seg_len; d += 4) {
                const uint32x4_t cmp = vcgtq_f32(vld1q_f32(acc + d), vth);
                if (vmaxvq_u32(cmp) == 0) continue;
                for (uint32_t k = 0; k < 4; ++k) {
                    if (acc[d + k] > threshold) push_cand(d + k, acc[d + k]);
                }
            }
#endif
            for (; d < seg_len; ++d) {
                if (acc[d] > threshold) push_cand(d, acc[d]);
            }
        }
    }

    // Exact float32 rerank on candidates in S.heap.
    const uint32_t q_exact_len = static_cast<uint32_t>(S.q_idx.size());
    for (auto& c : S.heap) {
        const uint64_t beg = D.doc_off[c.id];
        const uint32_t len = static_cast<uint32_t>(D.doc_off[c.id + 1] - beg);
        c.score = sparseDotExact(S.q_idx.data(), S.q_val.data(), q_exact_len, D.doc_idx.data() + beg,
                                 D.doc_val.data() + beg, len);
    }

    // Top up if fewer than kk candidates were found.
    if (S.heap.size() < kk) {
        if (S.vis.size() < D.n) S.vis.assign(D.n, 0);
        for (const auto& c : S.heap) S.vis[c.id] = 1;
        for (uint32_t id = 0; id < D.n && S.heap.size() < kk; ++id) {
            if (!S.vis[id]) S.heap.push_back({0.0f, id});
        }
        for (const auto& c : S.heap) S.vis[c.id] = 0;
    }

    std::partial_sort(S.heap.begin(), S.heap.begin() + kk, S.heap.end(), [&](const Cand& a, const Cand& b) {
        if (a.score != b.score) return a.score > b.score;
        return D.internal_to_external[a.id] < D.internal_to_external[b.id];
    });
    for (uint32_t i = 0; i < kk; ++i) {
        out_ids[i] = D.internal_to_external[S.heap[i].id];
        out_scores[i] = S.heap[i].score;
    }
    return kk;
}

void SparseIndex::searchBatch(const uint64_t* q_off, const uint32_t* q_indices, const float* q_values, uint32_t nq,
                              uint32_t k, const SparseSearchParams& sp, int n_threads, uint32_t* out_ids,
                              float* out_scores) const {
    if (nq == 0 || k == 0) return;
    if (!q_off) throw std::invalid_argument("SparseIndex::searchBatch: q_off is null");
    if (q_off[0] != 0) throw std::invalid_argument("SparseIndex::searchBatch: q_off[0] must be 0");
    for (uint32_t i = 0; i < nq; ++i) {
        if (q_off[i + 1] < q_off[i]) {
            throw std::invalid_argument("SparseIndex::searchBatch: q_off must be non-decreasing");
        }
        if (q_off[i + 1] - q_off[i] > UINT32_MAX) {
            throw std::invalid_argument("SparseIndex::searchBatch: query length exceeds UINT32_MAX");
        }
    }
    if (q_off[nq] != 0 && (!q_indices || !q_values)) {
        throw std::invalid_argument("SparseIndex::searchBatch: q_indices/q_values null with non-zero q_off[nq]");
    }
    const int nt = resolveThreads(n_threads);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(dynamic, 4)
#else
    (void)nt;
#endif
    for (int64_t qi = 0; qi < static_cast<int64_t>(nq); ++qi) {
        const uint64_t s = q_off[qi];
        const uint64_t e = q_off[qi + 1];
        const uint32_t qlen = (e > s) ? static_cast<uint32_t>(e - s) : 0u;
        uint32_t* dst_id = out_ids + static_cast<size_t>(qi) * k;
        float* dst_sc = out_scores + static_cast<size_t>(qi) * k;
        const uint32_t got = search(q_indices + s, q_values + s, qlen, k, sp, dst_id, dst_sc);
        for (uint32_t i = got; i < k; ++i) {
            dst_id[i] = UINT32_MAX;
            dst_sc[i] = 0.0f;
        }
    }
}

namespace {
struct SparseHdr {
    char magic[8];
    uint32_t block_size;
    float min_weight;
    uint32_t n;
    uint32_t dim;
    uint32_t num_segs;
    uint32_t num_terms;
    uint64_t nnz;
    uint64_t num_blocks;
    uint32_t has_negative;
    uint32_t use_flat_vocab;
    uint64_t checksum;
};
static_assert(sizeof(SparseHdr) == 64);
constexpr char kSparseMagic[8] = {'A', 'F', 'S', 'P', '0', '0', '0', '2'};
} // namespace

void SparseIndex::save(const std::string& dir) const {
    const Impl& D = *impl_;
    std::filesystem::create_directories(dir);
    const std::filesystem::path file = std::filesystem::path(dir) / "sparseindex.bin";

    std::vector<uint32_t> vocab_pairs;
    if (!D.use_flat_vocab) {
        vocab_pairs.reserve(D.term_map.size() * 2);
        for (const auto& [tid, lid] : D.term_map) {
            vocab_pairs.push_back(tid);
            vocab_pairs.push_back(lid);
        }
    }

    SparseHdr h{};
    std::memcpy(h.magic, kSparseMagic, 8);
    h.block_size = D.p.block_size;
    h.min_weight = D.p.min_weight;
    h.n = D.n;
    h.dim = D.dim;
    h.num_segs = D.num_segs;
    h.num_terms = D.num_terms;
    h.nnz = D.doc_off.empty() ? 0 : D.doc_off.back();
    h.num_blocks = D.blocks.size();
    h.has_negative = D.has_negative ? 1u : 0u;
    h.use_flat_vocab = D.use_flat_vocab ? 1u : 0u;
    h.checksum = 0;

    uint64_t cs = fnv1a64(&h, sizeof(h));
    cs = fnv1a64(D.doc_off.data(), D.doc_off.size() * sizeof(uint64_t), cs);
    cs = fnv1a64(D.doc_idx.data(), D.doc_idx.size() * sizeof(uint32_t), cs);
    cs = fnv1a64(D.doc_val.data(), D.doc_val.size() * sizeof(float), cs);
    if (D.use_flat_vocab) {
        cs = fnv1a64(D.term_to_list.data(), D.term_to_list.size() * sizeof(uint32_t), cs);
    } else {
        cs = fnv1a64(vocab_pairs.data(), vocab_pairs.size() * sizeof(uint32_t), cs);
    }
    cs = fnv1a64(D.term_scale.data(), D.term_scale.size() * sizeof(float), cs);
    cs = fnv1a64(D.term_block_off.data(), D.term_block_off.size() * sizeof(uint32_t), cs);
    cs = fnv1a64(D.blocks.data(), D.blocks.size() * sizeof(BlockEntry), cs);
    cs = fnv1a64(D.post_doc.data(), D.post_doc.size() * sizeof(uint16_t), cs);
    cs = fnv1a64(D.post_w.data(), D.post_w.size() * sizeof(uint8_t), cs);
    cs = fnv1a64(D.internal_to_external.data(), D.internal_to_external.size() * sizeof(uint32_t), cs);
    h.checksum = cs;

    io::AtomicFileWriter w(file, "SparseIndex::save");
    w.write_all(&h, sizeof(h));
    if (!D.doc_off.empty()) w.write_all(D.doc_off.data(), D.doc_off.size() * sizeof(uint64_t));
    if (!D.doc_idx.empty()) w.write_all(D.doc_idx.data(), D.doc_idx.size() * sizeof(uint32_t));
    if (!D.doc_val.empty()) w.write_all(D.doc_val.data(), D.doc_val.size() * sizeof(float));
    if (D.use_flat_vocab && !D.term_to_list.empty()) {
        w.write_all(D.term_to_list.data(), D.term_to_list.size() * sizeof(uint32_t));
    } else if (!D.use_flat_vocab && !vocab_pairs.empty()) {
        w.write_all(vocab_pairs.data(), vocab_pairs.size() * sizeof(uint32_t));
    }
    if (!D.term_scale.empty()) w.write_all(D.term_scale.data(), D.term_scale.size() * sizeof(float));
    if (!D.term_block_off.empty()) w.write_all(D.term_block_off.data(), D.term_block_off.size() * sizeof(uint32_t));
    if (!D.blocks.empty()) w.write_all(D.blocks.data(), D.blocks.size() * sizeof(BlockEntry));
    if (!D.post_doc.empty()) w.write_all(D.post_doc.data(), D.post_doc.size() * sizeof(uint16_t));
    if (!D.post_w.empty()) w.write_all(D.post_w.data(), D.post_w.size() * sizeof(uint8_t));
    if (!D.internal_to_external.empty()) {
        w.write_all(D.internal_to_external.data(), D.internal_to_external.size() * sizeof(uint32_t));
    }
    w.commit();
}

void SparseIndex::load(const std::string& dir) {
    const std::filesystem::path file = std::filesystem::path(dir) / "sparseindex.bin";
    std::error_code ec;
    const uint64_t fsize = std::filesystem::file_size(file, ec);
    if (ec) throw std::runtime_error("SparseIndex::load: cannot stat " + file.string());
    if (fsize < sizeof(SparseHdr)) throw std::runtime_error("SparseIndex::load: file shorter than header");

    io::BufferedIn in(file);
    if (!in) throw std::runtime_error("SparseIndex::load: cannot open " + file.string());

    SparseHdr h{};
    if (!io::read_pod(in.stream, h)) throw std::runtime_error("SparseIndex::load: failed to read header");
    if (std::memcmp(h.magic, kSparseMagic, 8) != 0) throw std::runtime_error("SparseIndex::load: bad magic");

    SparseIndexParams p;
    p.block_size = h.block_size;
    p.min_weight = h.min_weight;
    validateParams(p);

    Impl L;
    L.p = p;
    L.n = h.n;
    L.dim = h.dim;
    L.num_segs = h.num_segs;
    L.num_terms = h.num_terms;
    L.has_negative = (h.has_negative != 0);
    L.use_flat_vocab = (h.use_flat_vocab != 0);

    L.doc_off.resize(static_cast<size_t>(h.n) + 1u);
    L.doc_idx.resize(h.nnz);
    L.doc_val.resize(h.nnz);
    if (!io::read_span(in.stream, L.doc_off.data(), L.doc_off.size()))
        throw std::runtime_error("SparseIndex::load: truncated doc_off");
    if (!io::read_span(in.stream, L.doc_idx.data(), L.doc_idx.size()))
        throw std::runtime_error("SparseIndex::load: truncated doc_idx");
    if (!io::read_span(in.stream, L.doc_val.data(), L.doc_val.size()))
        throw std::runtime_error("SparseIndex::load: truncated doc_val");

    std::vector<uint32_t> vocab_pairs;
    if (L.use_flat_vocab) {
        L.term_to_list.resize(h.dim);
        if (!io::read_span(in.stream, L.term_to_list.data(), L.term_to_list.size()))
            throw std::runtime_error("SparseIndex::load: truncated term_to_list");
    } else {
        vocab_pairs.resize(static_cast<size_t>(h.num_terms) * 2u);
        if (!io::read_span(in.stream, vocab_pairs.data(), vocab_pairs.size()))
            throw std::runtime_error("SparseIndex::load: truncated vocab_pairs");
        L.term_map.reserve(h.num_terms);
        for (uint32_t i = 0; i < h.num_terms; ++i) {
            L.term_map.emplace(vocab_pairs[2 * i], vocab_pairs[2 * i + 1]);
        }
    }

    L.term_scale.resize(h.num_terms);
    L.term_block_off.resize(static_cast<size_t>(h.num_terms) + 1u);
    L.blocks.resize(h.num_blocks);
    L.internal_to_external.resize(h.n);

    if (!io::read_span(in.stream, L.term_scale.data(), L.term_scale.size()))
        throw std::runtime_error("SparseIndex::load: truncated term_scale");
    if (!io::read_span(in.stream, L.term_block_off.data(), L.term_block_off.size()))
        throw std::runtime_error("SparseIndex::load: truncated term_block_off");
    if (!io::read_span(in.stream, L.blocks.data(), L.blocks.size()))
        throw std::runtime_error("SparseIndex::load: truncated blocks");

    uint64_t inv_nnz = 0;
    for (const auto& blk : L.blocks) inv_nnz += blk.post_len;
    L.post_doc.resize(inv_nnz);
    L.post_w.resize(inv_nnz);

    if (!io::read_span(in.stream, L.post_doc.data(), L.post_doc.size()))
        throw std::runtime_error("SparseIndex::load: truncated post_doc");
    if (!io::read_span(in.stream, L.post_w.data(), L.post_w.size()))
        throw std::runtime_error("SparseIndex::load: truncated post_w");
    if (!io::read_span(in.stream, L.internal_to_external.data(), L.internal_to_external.size()))
        throw std::runtime_error("SparseIndex::load: truncated internal_to_external");

    SparseHdr h0 = h;
    h0.checksum = 0;
    uint64_t cs = fnv1a64(&h0, sizeof(h0));
    cs = fnv1a64(L.doc_off.data(), L.doc_off.size() * sizeof(uint64_t), cs);
    cs = fnv1a64(L.doc_idx.data(), L.doc_idx.size() * sizeof(uint32_t), cs);
    cs = fnv1a64(L.doc_val.data(), L.doc_val.size() * sizeof(float), cs);
    if (L.use_flat_vocab) {
        cs = fnv1a64(L.term_to_list.data(), L.term_to_list.size() * sizeof(uint32_t), cs);
    } else {
        cs = fnv1a64(vocab_pairs.data(), vocab_pairs.size() * sizeof(uint32_t), cs);
    }
    cs = fnv1a64(L.term_scale.data(), L.term_scale.size() * sizeof(float), cs);
    cs = fnv1a64(L.term_block_off.data(), L.term_block_off.size() * sizeof(uint32_t), cs);
    cs = fnv1a64(L.blocks.data(), L.blocks.size() * sizeof(BlockEntry), cs);
    cs = fnv1a64(L.post_doc.data(), L.post_doc.size() * sizeof(uint16_t), cs);
    cs = fnv1a64(L.post_w.data(), L.post_w.size() * sizeof(uint8_t), cs);
    cs = fnv1a64(L.internal_to_external.data(), L.internal_to_external.size() * sizeof(uint32_t), cs);
    if (cs != h.checksum) throw std::runtime_error("SparseIndex::load: checksum mismatch");

    *impl_ = std::move(L);
}

} // namespace ArcFlare
