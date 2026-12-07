// src/Index.cpp
#include "arcflare/Index.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/AnisoPQ.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <omp.h>
#include <queue>
#include <random>
#include <shared_mutex>
#include <stdexcept>
#include <unordered_map>

// ---------------------------------------------------------------------------
// AF_PROFILE: compile-time-gated per-region timers for search (diagnostic).
// ---------------------------------------------------------------------------
#ifdef AF_PROFILE
#include <chrono>
namespace { struct SearchProfiler { double seed=0,dabs=0,refine=0,expand=0,rerank=0,setup=0;
  double srht=0,lut=0; double s2lv=0,senc=0; double sscan=0,stopk=0,sresc=0; double hops=0,npops=0; long n=0;
  double stab_sum=0; long stab_n=0; std::vector<int> stab_samples;
  double gather=0;   // B3 Phase 2: candidates rescored by the post-beam fp16 gather (0 ⇒ implicit removed it)
  ~SearchProfiler(){ if(n) { fprintf(stderr, "[AF_GATHER] fp16-rerank rescored/query=%.1f (0 ⇒ implicit gather removed)\n", gather/n);
    fprintf(stderr,
    "[AF_PROFILE] n=%ld setup=%.1f (srht=%.1f 2lv=%.1f enc=%.1f lut=%.1f) seed=%.1f (scan=%.1f topk=%.1f resc=%.1f) dabs=%.1f refine=%.1f expand=%.1f rerank=%.1f us/query | hops=%.1f npops=%.1f ns/hop=%.1f\n",
    n, setup/n, srht/n, s2lv/n, senc/n, lut/n, seed/n, sscan/n, stopk/n, sresc/n, dabs/n, refine/n, expand/n, rerank/n,
    hops/n, npops/n, hops>0?dabs*1000.0/hops:0.0);
    if (stab_n) { auto s = stab_samples; std::sort(s.begin(), s.end());
      auto pc=[&](double p){ return s.empty()?0:s[(size_t)(p*(s.size()-1))]; };
      fprintf(stderr, "[AF_STAB] stabilization-hop mean=%.1f p50=%d p90=%d p99=%d  (vs hops=%.1f) "
        "=> wasted-frac mean=%.2f\n", stab_sum/stab_n, pc(0.50), pc(0.90), pc(0.99),
        hops/n, 1.0 - (stab_sum/stab_n)/(hops/n>0?hops/n:1)); } } } };
  thread_local SearchProfiler g_profiler; }
#define AF_T0() auto _t=std::chrono::steady_clock::now(); auto _ts=_t
#define AF_ADD(f) do{auto _e=std::chrono::steady_clock::now(); \
  g_profiler.f+=std::chrono::duration<double,std::micro>(_e-_t).count(); _t=_e;}while(0)
#define AF_MARK() do{ _ts=std::chrono::steady_clock::now(); }while(0)
#define AF_SUB(f) do{auto _e=std::chrono::steady_clock::now(); \
  g_profiler.f+=std::chrono::duration<double,std::micro>(_e-_ts).count(); _ts=_e;}while(0)
#define AF_CNT(f,v) do{ g_profiler.f += (double)(v); }while(0)
#else
#define AF_T0()
#define AF_ADD(f)
#define AF_MARK()
#define AF_SUB(f)
#define AF_CNT(f,v)
#endif

namespace ArcFlare {

// Exact-distance accounting for SearchContext::stats (used by the QCB tests to prove "no exact fp16 distance
// during traversal; the final rerank scores exactly N vectors"). Every exact fp16 kernel call in this file is
// routed through these counting wrappers by the macros below (kernel name -> wrapper), so these call sites are
// counted wherever they move. Only the five kernels wrapped here are covered: a call to any other exact kernel
// (e.g. ip_f32_fp16_4x/_8x, l2_sq_f32_fp16_8x_thresh) must be added to the wrapper set. Cost: one thread_local
// increment per call; results are untouched.
namespace {
thread_local uint64_t g_exact_n = 0;   // vectors scored by exact fp16 kernels on this thread
template <class... A> inline float cnt_l2_fp16(A... a)        { ++g_exact_n;     return l2_sq_f32_fp16(a...); }
template <class... A> inline float cnt_l2_fp16_thresh(A... a) { ++g_exact_n;     return l2_sq_f32_fp16_thresh(a...); }
template <class... A> inline float cnt_l2_fp16_prog(A... a)   { ++g_exact_n;     return l2_sq_f32_fp16_prog(a...); }
template <class... A> inline float cnt_l2_fp16_ee(A... a)     { ++g_exact_n;     return l2_sq_f32_fp16_early_exit(a...); }
template <class... A> inline float cnt_ip_fp16(A... a)        { ++g_exact_n;     return ip_f32_fp16(a...); }
template <class... A> inline void  cnt_ip_fp16_4x(A... a)     { g_exact_n += 4;  ip_f32_fp16_4x(a...); }
template <class... A> inline void  cnt_ip_fp16_8x(A... a)     { g_exact_n += 8;  ip_f32_fp16_8x(a...); }
template <class... A> inline void  cnt_l2_fp16_4x(A... a)     { g_exact_n += 4;  l2_sq_f32_fp16_4x(a...); }
template <class... A> inline void  cnt_l2_fp16_8x(A... a)     { g_exact_n += 8;  l2_sq_f32_fp16_8x(a...); }
}  // namespace
#define l2_sq_f32_fp16            cnt_l2_fp16
#define l2_sq_f32_fp16_thresh     cnt_l2_fp16_thresh
#define l2_sq_f32_fp16_prog       cnt_l2_fp16_prog
#define l2_sq_f32_fp16_early_exit cnt_l2_fp16_ee
#define ip_f32_fp16           cnt_ip_fp16
#define ip_f32_fp16_4x        cnt_ip_fp16_4x
#define ip_f32_fp16_8x        cnt_ip_fp16_8x
#define l2_sq_f32_fp16_4x     cnt_l2_fp16_4x
#define l2_sq_f32_fp16_8x     cnt_l2_fp16_8x

// ---------------------------------------------------------------------------
// SearchConfig: process-wide search tuning resolved once from AF_* env vars.
//
// Compile-time code-path flags (preprocessor macros, set via CMake -DAF_XXX=ON):
//   AF_BATCH_ROUTING  K=16 RoutingPQ vpshufb batch scoring (default ON).
//   AF_DIST_LUT       Accumulate L2² directly into the LUT (default ON).
//   AF_FP16_BEAM      FP16 exact distance for early-termination gate (default ON).
//   AF_BAPQ           Variance-based dimension permutation for RoutingPQ subspaces (default ON).
//   AF_SAQ            Per-subspace OPQ/PCA rotation for RoutingPQ (default ON).
//   AF_SQ8            SQ8 int8 routing (alternative to fp16 beam; default OFF).
//   AF_SQ4            4-bit SQ4 beam (L2 only; ~4× less DRAM vs fp16; default OFF).
//   AF_SQ2            2-bit SQ2 beam (L2 only; ~8× less DRAM; requires M>=32; default OFF).
//
// Runtime numeric tuning (environment variables, read once at startup):
//   AF_EF, AF_CQ_PROBE, AF_SEEDS, AF_TERM_EPS, AF_TERM_EPS_FP16,
//   AF_REFINE_MULT, AF_RERANK_N, AF_RERANK_SQ8.
// ---------------------------------------------------------------------------

// Compile-time routing path flags.
#ifdef AF_BATCH_ROUTING
static constexpr bool batch_routing_build = true;
#else
static constexpr bool batch_routing_build = false;
#endif
#ifdef AF_DIST_LUT
static constexpr bool dist_lut_build = true;
#else
static constexpr bool dist_lut_build = false;
#endif
#ifdef AF_SQ8
static constexpr bool sq8_routing_build = true;
#else
static constexpr bool sq8_routing_build = false;
#endif
#ifdef AF_FP16_BEAM
static constexpr bool fp16_beam_build = true;
#else
static constexpr bool fp16_beam_build = false;
#endif
#ifdef AF_SQ4
static constexpr bool sq4_routing_build = true;
#else
static constexpr bool sq4_routing_build = false;
#endif
#ifdef AF_SQ2
static constexpr bool sq2_routing_build = true;
#else
static constexpr bool sq2_routing_build = false;
#endif

#ifdef AF_BAPQ
static constexpr bool bapq_build = true;
#else
static constexpr bool bapq_build = false;
#endif

#ifdef AF_SAQ
static constexpr bool saq_build = true;
#else
static constexpr bool saq_build = false;
#endif

namespace {

inline const char* af_env(const char* k) { return std::getenv(k); }
inline int    env_int  (const char* k, int dflt)  { const char* e=af_env(k); return e ? std::atoi(e) : dflt; }
inline float  env_float(const char* k, float dflt){ const char* e=af_env(k); return e ? (float)std::atof(e) : dflt; }

struct SearchConfig {
    int   ef;                 // AF_EF             (beam pool capacity; 0 = auto)
    int   n_cluster_probe;    // AF_CQ_PROBE       (clusters to probe for seeding)
    int   seeds;              // AF_SEEDS          (override seeds per cluster)
    float term_eps;           // AF_TERM_EPS       (early-term coefficient; <0 = off)
    float term_eps_fp16;      // AF_TERM_EPS_FP16  (early-term via fp16 exact dist)
    int   refine_mult;        // AF_REFINE_MULT    (rerank pool = k * mult)
    int   rerank_n;           // AF_RERANK_N       (hard rerank pool size override)
    int   rerank_sq8;              // AF_RERANK_SQ8           (SQ8 pre-filter pool size)
    float fp16_early_exit_factor;  // AF_FP16_EARLY_EXIT_FACTOR (angular expansion midpoint gate)
    float finger_gate_factor;      // AF_FINGER_GATE_FACTOR    (triangle-inequality gate; <0 = off)
    int   implicit_rerank;         // AF_IMPLICIT_RERANK (B3 Phase 2 implicit rerank; DEFAULT 1=on, 0=rollback)
    int   scan_batch;              // AF_SCAN_BATCH (scantier-partition-major-batch-impl Step 3d
                                    // kill-switch; DEFAULT 1=on, 0=fall back to the per-query loop)

    SearchConfig()
        : ef                      (env_int  ("AF_EF",                     0)),
          n_cluster_probe         ([]{ int v = env_int("AF_CQ_PROBE", 4); return v > 0 ? v : 4; }()),
          seeds                   (env_int  ("AF_SEEDS",                  0)),
          term_eps                (env_float("AF_TERM_EPS",               -1.0f)),
          term_eps_fp16           (env_float("AF_TERM_EPS_FP16",          -1.0f)),
          refine_mult             (env_int  ("AF_REFINE_MULT",            0)),
          rerank_n                (env_int  ("AF_RERANK_N",               0)),
          rerank_sq8              (env_int  ("AF_RERANK_SQ8",             0)),
          fp16_early_exit_factor  (env_float("AF_FP16_EARLY_EXIT_FACTOR", -1.0f)),
          finger_gate_factor      (env_float("AF_FINGER_GATE_FACTOR",     -1.0f)),
          implicit_rerank         (env_int  ("AF_IMPLICIT_RERANK",         1)),
          scan_batch              (env_int  ("AF_SCAN_BATCH",              1)) {}
};

inline const SearchConfig& searchConfig() { static const SearchConfig c; return c; }

// Quantize float[0..C-1] -> uint8[0..127] (padded with zeros to C_pad) for zero-saturation maddubs/dpbusd.
inline bool sq4u_quantize_u8_127(const float* q_in, int C, int C_pad,
                                 uint8_t* qu, float* out_min, float* out_step) {
    float q_min = q_in[0], q_max = q_in[0];
    int c_mm = 0;
#if defined(__AVX512F__)
    if (C >= 16) {
        __m512 vmin = _mm512_loadu_ps(q_in);
        __m512 vmax = vmin;
        for (c_mm = 16; c_mm + 16 <= C; c_mm += 16) {
            const __m512 v = _mm512_loadu_ps(q_in + c_mm);
            vmin = _mm512_min_ps(vmin, v);
            vmax = _mm512_max_ps(vmax, v);
        }
        q_min = _mm512_reduce_min_ps(vmin);
        q_max = _mm512_reduce_max_ps(vmax);
    }
#elif defined(__AVX2__)
    if (C >= 8) {
        __m256 vmin = _mm256_loadu_ps(q_in);
        __m256 vmax = vmin;
        for (c_mm = 8; c_mm + 8 <= C; c_mm += 8) {
            const __m256 v = _mm256_loadu_ps(q_in + c_mm);
            vmin = _mm256_min_ps(vmin, v);
            vmax = _mm256_max_ps(vmax, v);
        }
        __m128 lo_mn = _mm_min_ps(_mm256_castps256_ps128(vmin), _mm256_extractf128_ps(vmin, 1));
        lo_mn = _mm_min_ps(lo_mn, _mm_movehl_ps(lo_mn, lo_mn));
        lo_mn = _mm_min_ss(lo_mn, _mm_shuffle_ps(lo_mn, lo_mn, 1));
        q_min = _mm_cvtss_f32(lo_mn);
        __m128 lo_mx = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        lo_mx = _mm_max_ps(lo_mx, _mm_movehl_ps(lo_mx, lo_mx));
        lo_mx = _mm_max_ss(lo_mx, _mm_shuffle_ps(lo_mx, lo_mx, 1));
        q_max = _mm_cvtss_f32(lo_mx);
    }
#endif
    for (int c = c_mm; c < C; ++c) {
        const float v = q_in[c];
        if (v < q_min) q_min = v;
        if (v > q_max) q_max = v;
    }
    *out_min = q_min;
    const float span = q_max - q_min;
    if (!(span > 0.f)) {
        *out_step = 0.f;
        std::memset(qu, 0, static_cast<size_t>(C_pad));
        return false;
    }
    const float q_step = span / 127.0f;
    const float q_inv_f = 127.0f / span;
    int c = 0;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    {
        const __m512 vqmin = _mm512_set1_ps(q_min);
        const __m512 vqinv = _mm512_set1_ps(q_inv_f);
        const __m512i vzero = _mm512_setzero_si512();
        const __m512i v127  = _mm512_set1_epi32(127);
        for (; c + 16 <= C; c += 16) {
            const __m512 scaled = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(q_in + c), vqmin), vqinv);
            __m512i qi = _mm512_cvtps_epi32(scaled);
            qi = _mm512_min_epi32(v127, _mm512_max_epi32(vzero, qi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qu + c), _mm512_cvtusepi32_epi8(qi));
        }
    }
#elif defined(__AVX2__)
    {
        const __m256 vqmin = _mm256_set1_ps(q_min);
        const __m256 vqinv = _mm256_set1_ps(q_inv_f);
        const __m256i vzero = _mm256_setzero_si256();
        const __m256i v127  = _mm256_set1_epi32(127);
        for (; c + 8 <= C; c += 8) {
            const __m256 scaled = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(q_in + c), vqmin), vqinv);
            __m256i qi = _mm256_cvtps_epi32(scaled);
            qi = _mm256_min_epi32(v127, _mm256_max_epi32(vzero, qi));
            const __m128i p16 = _mm_packus_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1));
            const __m128i p8  = _mm_packus_epi16(p16, p16);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(qu + c), p8);
        }
    }
#endif
    for (; c < C; ++c) {
        long qv = std::lrint(static_cast<double>(q_in[c] - q_min) * static_cast<double>(q_inv_f));
        qv = std::max(0L, std::min(127L, qv));
        qu[c] = static_cast<uint8_t>(qv);
    }
    if (C_pad > C)
        std::memset(qu + C, 0, static_cast<size_t>(C_pad - C));
    *out_step = q_step;
    return true;
}

inline int32_t sq4u_dot1_u8_i8(const uint8_t* u, const int8_t* s, int stride16) {
    int32_t dot = 0;
    int c = 0;
#if defined(__AVX512BW__)
    __m512i acc5 = _mm512_setzero_si512();
#if !defined(__AVX512VNNI__)
    const __m512i ones5 = _mm512_set1_epi16(1);
#endif
    for (; c + 64 <= stride16; c += 64) {
        const __m512i vu = _mm512_loadu_si512(reinterpret_cast<const void*>(u + c));
        const __m512i vs = _mm512_loadu_si512(reinterpret_cast<const void*>(s + c));
#if defined(__AVX512VNNI__)
        acc5 = _mm512_dpbusd_epi32(acc5, vu, vs);
#else
        acc5 = _mm512_add_epi32(acc5, _mm512_madd_epi16(_mm512_maddubs_epi16(vu, vs), ones5));
#endif
    }
    dot += _mm512_reduce_add_epi32(acc5);
#endif
#if defined(__AVX2__)
    if (c + 32 <= stride16) {
        __m256i acc2 = _mm256_setzero_si256();
        const __m256i ones2 = _mm256_set1_epi16(1);
        for (; c + 32 <= stride16; c += 32) {
            const __m256i vu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u + c));
            const __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + c));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(vu, vs), ones2));
        }
        __m128i s2 = _mm_add_epi32(_mm256_castsi256_si128(acc2), _mm256_extracti128_si256(acc2, 1));
        s2 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(1, 0, 3, 2)));
        s2 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
        dot += _mm_cvtsi128_si32(s2);
    }
    if (c + 16 <= stride16) {
        const __m128i p = _mm_madd_epi16(
            _mm_maddubs_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u + c)),
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + c))),
            _mm_set1_epi16(1));
        __m128i s1 = _mm_add_epi32(p, _mm_shuffle_epi32(p, _MM_SHUFFLE(1, 0, 3, 2)));
        s1 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, _MM_SHUFFLE(2, 3, 0, 1)));
        dot += _mm_cvtsi128_si32(s1);
        c += 16;
    }
#endif
    for (; c < stride16; ++c)
        dot += static_cast<int32_t>(u[c]) * static_cast<int32_t>(s[c]);
    return dot;
}

template <bool OneU>
inline void sq4u_dot4_u8_i8(
    const uint8_t* u0, const uint8_t* u1, const uint8_t* u2, const uint8_t* u3,
    const int8_t* s0, const int8_t* s1, const int8_t* s2, const int8_t* s3,
    int stride16, int32_t out[4])
{
    int c = 0;
#if defined(__AVX512BW__)
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
#if !defined(__AVX512VNNI__)
    const __m512i ones5 = _mm512_set1_epi16(1);
#endif
    for (; c + 64 <= stride16; c += 64) {
        const __m512i vu0 = _mm512_loadu_si512(reinterpret_cast<const void*>(u0 + c));
        if constexpr (OneU) {
            if (_mm512_test_epi8_mask(vu0, vu0) == 0) continue;
        }
        const __m512i vs0 = _mm512_loadu_si512(reinterpret_cast<const void*>(s0 + c));
        const __m512i vu1 = OneU ? vu0 : _mm512_loadu_si512(reinterpret_cast<const void*>(u1 + c));
        const __m512i vs1 = OneU ? _mm512_loadu_si512(reinterpret_cast<const void*>(s1 + c)) : vs0;
        const __m512i vu2 = OneU ? vu0 : _mm512_loadu_si512(reinterpret_cast<const void*>(u2 + c));
        const __m512i vs2 = OneU ? _mm512_loadu_si512(reinterpret_cast<const void*>(s2 + c)) : vs0;
        const __m512i vu3 = OneU ? vu0 : _mm512_loadu_si512(reinterpret_cast<const void*>(u3 + c));
        const __m512i vs3 = OneU ? _mm512_loadu_si512(reinterpret_cast<const void*>(s3 + c)) : vs0;
#if defined(__AVX512VNNI__)
        a0 = _mm512_dpbusd_epi32(a0, vu0, vs0);
        a1 = _mm512_dpbusd_epi32(a1, vu1, vs1);
        a2 = _mm512_dpbusd_epi32(a2, vu2, vs2);
        a3 = _mm512_dpbusd_epi32(a3, vu3, vs3);
#else
        a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(_mm512_maddubs_epi16(vu0, vs0), ones5));
        a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(_mm512_maddubs_epi16(vu1, vs1), ones5));
        a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(_mm512_maddubs_epi16(vu2, vs2), ones5));
        a3 = _mm512_add_epi32(a3, _mm512_madd_epi16(_mm512_maddubs_epi16(vu3, vs3), ones5));
#endif
    }
    hsum4_i32_avx512(a0, a1, a2, a3, out);
#elif defined(__AVX2__)
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    const __m256i ones2 = _mm256_set1_epi16(1);
    for (; c + 32 <= stride16; c += 32) {
        const __m256i vu0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u0 + c));
        if constexpr (OneU) {
            if (_mm256_testz_si256(vu0, vu0)) continue;
        }
        const __m256i vs0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + c));
        const __m256i vu1 = OneU ? vu0 : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u1 + c));
        const __m256i vs1 = OneU ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + c)) : vs0;
        const __m256i vu2 = OneU ? vu0 : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u2 + c));
        const __m256i vs2 = OneU ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + c)) : vs0;
        const __m256i vu3 = OneU ? vu0 : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u3 + c));
        const __m256i vs3 = OneU ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + c)) : vs0;
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(vu0, vs0), ones2));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(vu1, vs1), ones2));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(vu2, vs2), ones2));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(vu3, vs3), ones2));
    }
    hsum4_i32_avx2(a0, a1, a2, a3, out);
#else
    out[0] = out[1] = out[2] = out[3] = 0;
#endif
    if (c < stride16) {
        const int rem = stride16 - c;
        if constexpr (OneU) {
            out[0] += sq4u_dot1_u8_i8(u0 + c, s0 + c, rem);
            out[1] += sq4u_dot1_u8_i8(u0 + c, s1 + c, rem);
            out[2] += sq4u_dot1_u8_i8(u0 + c, s2 + c, rem);
            out[3] += sq4u_dot1_u8_i8(u0 + c, s3 + c, rem);
        } else {
            out[0] += sq4u_dot1_u8_i8(u0 + c, s0 + c, rem);
            out[1] += sq4u_dot1_u8_i8(u1 + c, s0 + c, rem);
            out[2] += sq4u_dot1_u8_i8(u2 + c, s0 + c, rem);
            out[3] += sq4u_dot1_u8_i8(u3 + c, s0 + c, rem);
        }
    }
}

inline void sq4u_dot4x4_u8_i8(
    const uint8_t* const u[4], const int8_t* const s[4],
    int stride16, int32_t out[4][4])
{
#if defined(__AVX512BW__)
    __m512i a[4][4];
    for (int ri = 0; ri < 4; ++ri)
        for (int bi = 0; bi < 4; ++bi)
            a[ri][bi] = _mm512_setzero_si512();
#if !defined(__AVX512VNNI__)
    const __m512i ones5 = _mm512_set1_epi16(1);
#endif
    int c = 0;
    for (; c + 64 <= stride16; c += 64) {
        const __m512i vu0 = _mm512_loadu_si512(reinterpret_cast<const void*>(u[0] + c));
        const __m512i vu1 = _mm512_loadu_si512(reinterpret_cast<const void*>(u[1] + c));
        const __m512i vu2 = _mm512_loadu_si512(reinterpret_cast<const void*>(u[2] + c));
        const __m512i vu3 = _mm512_loadu_si512(reinterpret_cast<const void*>(u[3] + c));
        const __m512i vany = _mm512_or_si512(_mm512_or_si512(vu0, vu1), _mm512_or_si512(vu2, vu3));
        if (_mm512_test_epi8_mask(vany, vany) == 0) continue;
        for (int ri = 0; ri < 4; ++ri) {
            const __m512i vs = _mm512_loadu_si512(reinterpret_cast<const void*>(s[ri] + c));
#if defined(__AVX512VNNI__)
            a[ri][0] = _mm512_dpbusd_epi32(a[ri][0], vu0, vs);
            a[ri][1] = _mm512_dpbusd_epi32(a[ri][1], vu1, vs);
            a[ri][2] = _mm512_dpbusd_epi32(a[ri][2], vu2, vs);
            a[ri][3] = _mm512_dpbusd_epi32(a[ri][3], vu3, vs);
#else
            a[ri][0] = _mm512_add_epi32(a[ri][0], _mm512_madd_epi16(_mm512_maddubs_epi16(vu0, vs), ones5));
            a[ri][1] = _mm512_add_epi32(a[ri][1], _mm512_madd_epi16(_mm512_maddubs_epi16(vu1, vs), ones5));
            a[ri][2] = _mm512_add_epi32(a[ri][2], _mm512_madd_epi16(_mm512_maddubs_epi16(vu2, vs), ones5));
            a[ri][3] = _mm512_add_epi32(a[ri][3], _mm512_madd_epi16(_mm512_maddubs_epi16(vu3, vs), ones5));
#endif
        }
    }
    for (int ri = 0; ri < 4; ++ri)
        hsum4_i32_avx512(a[ri][0], a[ri][1], a[ri][2], a[ri][3], out[ri]);
    if (c < stride16) {
        const int rem = stride16 - c;
        for (int ri = 0; ri < 4; ++ri)
            for (int bi = 0; bi < 4; ++bi)
                out[ri][bi] += sq4u_dot1_u8_i8(u[bi] + c, s[ri] + c, rem);
    }
#else
    for (int ri = 0; ri < 4; ++ri)
        sq4u_dot4_u8_i8<false>(u[0], u[1], u[2], u[3], s[ri], nullptr, nullptr, nullptr, stride16, out[ri]);
#endif
}

inline void sq4u_dot8_u8_i8(
    const uint8_t* u, const int8_t* const s[8],
    int stride16, int32_t out[8])
{
#if defined(__AVX512BW__)
    __m512i a[8];
    for (int ri = 0; ri < 8; ++ri) a[ri] = _mm512_setzero_si512();
#if !defined(__AVX512VNNI__)
    const __m512i ones5 = _mm512_set1_epi16(1);
#endif
    int c = 0;
    for (; c + 64 <= stride16; c += 64) {
        const __m512i vu = _mm512_loadu_si512(reinterpret_cast<const void*>(u + c));
        if (_mm512_test_epi8_mask(vu, vu) == 0) continue;
        for (int ri = 0; ri < 8; ++ri) {
            const __m512i vs = _mm512_loadu_si512(reinterpret_cast<const void*>(s[ri] + c));
#if defined(__AVX512VNNI__)
            a[ri] = _mm512_dpbusd_epi32(a[ri], vu, vs);
#else
            a[ri] = _mm512_add_epi32(a[ri], _mm512_madd_epi16(_mm512_maddubs_epi16(vu, vs), ones5));
#endif
        }
    }
    hsum4_i32_avx512(a[0], a[1], a[2], a[3], out);
    hsum4_i32_avx512(a[4], a[5], a[6], a[7], out + 4);
    if (c < stride16) {
        const int rem = stride16 - c;
        for (int ri = 0; ri < 8; ++ri)
            out[ri] += sq4u_dot1_u8_i8(u + c, s[ri] + c, rem);
    }
#else
    sq4u_dot4_u8_i8<true>(u, nullptr, nullptr, nullptr, s[0], s[1], s[2], s[3], stride16, out);
    sq4u_dot4_u8_i8<true>(u, nullptr, nullptr, nullptr, s[4], s[5], s[6], s[7], stride16, out + 4);
#endif
}

inline void sq4u_project_fp32_row4(const float* M, int R, int C, const float* q_in, float* out) {
    int r = 0;
#if defined(__AVX512F__)
    for (; r + 4 <= R; r += 4) {
        const float* m0 = M + static_cast<size_t>(r)     * C;
        const float* m1 = M + static_cast<size_t>(r + 1) * C;
        const float* m2 = M + static_cast<size_t>(r + 2) * C;
        const float* m3 = M + static_cast<size_t>(r + 3) * C;
        __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
        __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
        int c = 0;
        for (; c + 16 <= C; c += 16) {
            const __m512 qv = _mm512_loadu_ps(q_in + c);
            s0 = _mm512_fmadd_ps(_mm512_loadu_ps(m0 + c), qv, s0);
            s1 = _mm512_fmadd_ps(_mm512_loadu_ps(m1 + c), qv, s1);
            s2 = _mm512_fmadd_ps(_mm512_loadu_ps(m2 + c), qv, s2);
            s3 = _mm512_fmadd_ps(_mm512_loadu_ps(m3 + c), qv, s3);
        }
        hsum4_ps_avx512(s0, s1, s2, s3, out + r);
        for (; c < C; ++c) {
            const float qv = q_in[c];
            out[r]     += m0[c] * qv;
            out[r + 1] += m1[c] * qv;
            out[r + 2] += m2[c] * qv;
            out[r + 3] += m3[c] * qv;
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; r + 4 <= R; r += 4) {
        const float* m0 = M + static_cast<size_t>(r)     * C;
        const float* m1 = M + static_cast<size_t>(r + 1) * C;
        const float* m2 = M + static_cast<size_t>(r + 2) * C;
        const float* m3 = M + static_cast<size_t>(r + 3) * C;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= C; c += 8) {
            const __m256 qv = _mm256_loadu_ps(q_in + c);
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(m0 + c), qv, s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(m1 + c), qv, s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(m2 + c), qv, s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(m3 + c), qv, s3);
        }
        hsum4_ps_avx2(s0, s1, s2, s3, out + r);
        for (; c < C; ++c) {
            const float qv = q_in[c];
            out[r]     += m0[c] * qv;
            out[r + 1] += m1[c] * qv;
            out[r + 2] += m2[c] * qv;
            out[r + 3] += m3[c] * qv;
        }
    }
#endif
    for (; r < R; ++r) {
        const float* mr = M + static_cast<size_t>(r) * C;
        float acc = 0.f;
        for (int c = 0; c < C; ++c) acc += mr[c] * q_in[c];
        out[r] = acc;
    }
}

inline void insert8_filtered_lp(BeamPool& lp, const uint32_t* ids, const float* dists) {
#if defined(__AVX2__)
    if (lp.size_ == lp.capacity_) {
        const __m256 vd = _mm256_loadu_ps(dists);
        const __m256 vw = _mm256_set1_ps(lp.data_[lp.size_ - 1].dist);
        const int mask  = _mm256_movemask_ps(_mm256_cmp_ps(vd, vw, _CMP_LT_OQ));
        if (!mask) return;
        if (__builtin_popcount(static_cast<unsigned>(mask)) <= 3) {
            int m = mask;
            while (m) {
                const int idx = __builtin_ctz(m);
                m &= m - 1;
                lp.insert(ids[idx], dists[idx]);
            }
            return;
        }
    }
#endif
    lp.insert8(ids, dists);
}

inline void insert4_filtered_lp(BeamPool& lp, const uint32_t* ids, const float* d4) {
#if defined(__AVX2__)
    if (lp.size_ == lp.capacity_) {
        const __m128 vw4 = _mm_set1_ps(lp.data_[lp.size_ - 1].dist);
        int m = _mm_movemask_ps(_mm_cmp_ps(_mm_loadu_ps(d4), vw4, _CMP_LT_OQ));
        while (m) {
            const int idx = __builtin_ctz(m);
            m &= m - 1;
            lp.insert(ids[idx], d4[idx]);
        }
        return;
    }
#endif
    for (int j = 0; j < 4; ++j) lp.insert(ids[j], d4[j]);
}

template <int STRIDE, bool IP_MODE>
inline void sq4u_score_unvis_lp(
    const int8_t* uq, int32_t q_sq4u_qq2, float sq4u_step,
    float q_ip_bias, float q_ip_scale,
    const uint32_t* u_ids, const uint8_t* const* u_ptrs, int u_cnt,
    BeamPool& lp)
{
    if (u_cnt <= 0) return;
    const float h = sq4u_step * 0.5f;
    const __m128 vh2    = _mm_set1_ps(h * h);
    const __m128i vqq2  = _mm_set1_epi32(q_sq4u_qq2);
    const __m128 vbias  = _mm_set1_ps(q_ip_bias);
    const __m128 vscale = _mm_set1_ps(q_ip_scale);
    auto cvt_s = [&](__m128i vs) __attribute__((always_inline)) -> __m128 {
        if constexpr (IP_MODE) {
            return _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(vs), vscale), vbias);
        } else {
            const __m128i arg = _mm_add_epi32(vqq2, _mm_slli_epi32(vs, 2));
            return _mm_mul_ps(vh2, _mm_cvtepi32_ps(arg));
        }
    };
#if defined(__AVX512BW__)
    const __m512i m0F5 = _mm512_set1_epi8(0x0F);
#if !defined(__AVX512VNNI__)
    const __m512i ones5 = _mm512_set1_epi16(1);
#endif
    auto load_q5 = [&]() __attribute__((always_inline)) {
        if constexpr (STRIDE == 16) {
            struct R { __m512i qe, qo, gidx; };
            return R{
                _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq))),
                _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq + 16))),
                _mm512_set_epi32(0,0,0,0, 0,0,0,0, 0,0,0,0, 12,8,4,0)
            };
        } else if constexpr (STRIDE == 32) {
            struct R { __m512i qe, qo, gidx; };
            return R{
                _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq))),
                _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 32))),
                _mm512_set_epi32(0,0,0,0, 0,0,0,0, 0,0,0,0, 24,16,8,0)
            };
        } else if constexpr (STRIDE == 64) {
            struct R { __m512i qe, qo; };
            return R{
                _mm512_loadu_si512(reinterpret_cast<const void*>(uq)),
                _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 64))
            };
        } else {
            struct R { __m512i qe_lo, qo_lo, qe_hi, qo_hi; };
            return R{
                _mm512_loadu_si512(reinterpret_cast<const void*>(uq)),
                _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 64)),
                _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 128)),
                _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 192))
            };
        }
    };
    const auto qr5 = load_q5();
    auto eval_pair5 = [&](__m512i v, __m512i qe, __m512i qo) __attribute__((always_inline)) -> __m512i {
        const __m512i lo = _mm512_and_si512(v, m0F5);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
        const __m512i we = IP_MODE ? qe : _mm512_sub_epi8(lo, qe);
        const __m512i wo = IP_MODE ? qo : _mm512_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__)
        __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, we);
        return _mm512_dpbusd_epi32(p, hi, wo);
#else
        const __m512i a = _mm512_maddubs_epi16(lo, we);
        const __m512i b = _mm512_maddubs_epi16(hi, wo);
        return _mm512_madd_epi16(_mm512_add_epi16(a, b), ones5);
#endif
    };
    auto eval4 = [&](int k) __attribute__((always_inline)) -> __m128 {
        if constexpr (STRIDE == 16) {
            __m512i v = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u_ptrs[k])));
            v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_ptrs[k + 1])), 1);
            v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_ptrs[k + 2])), 2);
            v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_ptrs[k + 3])), 3);
            __m512i t = eval_pair5(v, qr5.qe, qr5.qo);
            t = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, _MM_PERM_CDAB));
            t = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, _MM_PERM_BADC));
            return cvt_s(_mm512_castsi512_si128(_mm512_permutexvar_epi32(qr5.gidx, t)));
        } else if constexpr (STRIDE == 32) {
            __m512i v01 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_ptrs[k])));
            v01 = _mm512_inserti64x4(v01, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_ptrs[k + 1])), 1);
            __m512i v23 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_ptrs[k + 2])));
            v23 = _mm512_inserti64x4(v23, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_ptrs[k + 3])), 1);
            __m512i t01 = eval_pair5(v01, qr5.qe, qr5.qo);
            __m512i t23 = eval_pair5(v23, qr5.qe, qr5.qo);
            t01 = _mm512_add_epi32(t01, _mm512_shuffle_epi32(t01, _MM_PERM_CDAB));
            t23 = _mm512_add_epi32(t23, _mm512_shuffle_epi32(t23, _MM_PERM_CDAB));
            t01 = _mm512_add_epi32(t01, _mm512_shuffle_epi32(t01, _MM_PERM_BADC));
            t23 = _mm512_add_epi32(t23, _mm512_shuffle_epi32(t23, _MM_PERM_BADC));
            t01 = _mm512_add_epi32(t01, _mm512_shuffle_i32x4(t01, t01, _MM_PERM_CDAB));
            t23 = _mm512_add_epi32(t23, _mm512_shuffle_i32x4(t23, t23, _MM_PERM_CDAB));
            return cvt_s(_mm512_castsi512_si128(_mm512_permutex2var_epi32(t01, qr5.gidx, t23)));
        } else if constexpr (STRIDE == 64) {
            const __m512i p0 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(u_ptrs[k])),     qr5.qe, qr5.qo);
            const __m512i p1 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(u_ptrs[k + 1])), qr5.qe, qr5.qo);
            const __m512i p2 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(u_ptrs[k + 2])), qr5.qe, qr5.qo);
            const __m512i p3 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(u_ptrs[k + 3])), qr5.qe, qr5.qo);
            return cvt_s(hsum4_i32_avx512_vec(p0, p1, p2, p3));
        } else {
            auto eval_u128 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m512i {
                const __m512i plo = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptr)),      qr5.qe_lo, qr5.qo_lo);
                const __m512i phi = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptr + 64)), qr5.qe_hi, qr5.qo_hi);
                return _mm512_add_epi32(plo, phi);
            };
            return cvt_s(hsum4_i32_avx512_vec(
                eval_u128(u_ptrs[k]), eval_u128(u_ptrs[k + 1]),
                eval_u128(u_ptrs[k + 2]), eval_u128(u_ptrs[k + 3])));
        }
    };
#elif defined(__AVX2__)
    const __m256i m0F  = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    auto load_q2 = [&]() __attribute__((always_inline)) {
        if constexpr (STRIDE == 16) {
            struct R { __m256i qe, qo; };
            return R{
                _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq))),
                _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq + 16)))
            };
        } else if constexpr (STRIDE == 32) {
            struct R { __m256i qe, qo; };
            return R{
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 32))
            };
        } else if constexpr (STRIDE == 64) {
            struct R { __m256i qe_lo, qo_lo, qe_hi, qo_hi; };
            return R{
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 32)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 64)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 96))
            };
        } else {
            struct R { __m256i q0e, q0o, q1e, q1o, q2e, q2o, q3e, q3o; };
            return R{
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 32)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 64)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 96)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 128)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 160)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 192)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 224))
            };
        }
    };
    const auto qr2 = load_q2();
    auto eval_pair2 = [&](__m256i v, __m256i qe, __m256i qo) __attribute__((always_inline)) -> __m256i {
        const __m256i lo = _mm256_and_si256(v, m0F);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
        const __m256i we = IP_MODE ? qe : _mm256_sub_epi8(lo, qe);
        const __m256i wo = IP_MODE ? qo : _mm256_sub_epi8(hi, qo);
        const __m256i a  = _mm256_maddubs_epi16(lo, we);
        const __m256i b  = _mm256_maddubs_epi16(hi, wo);
        return _mm256_madd_epi16(_mm256_add_epi16(a, b), ones);
    };
    auto eval4 = [&](int k) __attribute__((always_inline)) -> __m128 {
        if constexpr (STRIDE == 16) {
            const __m256i v01 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u_ptrs[k]))),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_ptrs[k + 1])), 1);
            const __m256i v23 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u_ptrs[k + 2]))),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_ptrs[k + 3])), 1);
            const __m256i h1 = _mm256_hadd_epi32(eval_pair2(v01, qr2.qe, qr2.qo),
                                                 eval_pair2(v23, qr2.qe, qr2.qo));
            const __m256i h2 = _mm256_hadd_epi32(h1, h1);
            return cvt_s(_mm_unpacklo_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256(h2, 1)));
        } else if constexpr (STRIDE == 32) {
            const __m256i h01 = _mm256_hadd_epi32(
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_ptrs[k])),     qr2.qe, qr2.qo),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_ptrs[k + 1])), qr2.qe, qr2.qo));
            const __m256i h23 = _mm256_hadd_epi32(
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_ptrs[k + 2])), qr2.qe, qr2.qo),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_ptrs[k + 3])), qr2.qe, qr2.qo));
            const __m256i h = _mm256_hadd_epi32(h01, h23);
            return cvt_s(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)));
        } else if constexpr (STRIDE == 64) {
            auto eval_u64 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m256i {
                const __m256i plo = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)),      qr2.qe_lo, qr2.qo_lo);
                const __m256i phi = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32)), qr2.qe_hi, qr2.qo_hi);
                return _mm256_add_epi32(plo, phi);
            };
            return cvt_s(hsum4_i32_avx2_vec(
                eval_u64(u_ptrs[k]), eval_u64(u_ptrs[k + 1]),
                eval_u64(u_ptrs[k + 2]), eval_u64(u_ptrs[k + 3])));
        } else {
            auto eval_u128 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m256i {
                const __m256i p0 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)),      qr2.q0e, qr2.q0o);
                const __m256i p1 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32)), qr2.q1e, qr2.q1o);
                const __m256i p2 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 64)), qr2.q2e, qr2.q2o);
                const __m256i p3 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 96)), qr2.q3e, qr2.q3o);
                return _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3));
            };
            return cvt_s(hsum4_i32_avx2_vec(
                eval_u128(u_ptrs[k]), eval_u128(u_ptrs[k + 1]),
                eval_u128(u_ptrs[k + 2]), eval_u128(u_ptrs[k + 3])));
        }
    };
#endif
    int ui = 0;
#if defined(__AVX512BW__) || defined(__AVX2__)
    alignas(32) float d8[8];
    for (; ui + 8 <= u_cnt; ui += 8) {
        const __m128 d_lo = eval4(ui);
        const __m128 d_hi = eval4(ui + 4);
        _mm256_store_ps(d8, _mm256_set_m128(d_hi, d_lo));
        insert8_filtered_lp(lp, u_ids + ui, d8);
    }
    if (ui + 4 <= u_cnt) {
        float d4[4];
        _mm_storeu_ps(d4, eval4(ui));
        insert4_filtered_lp(lp, u_ids + ui, d4);
        ui += 4;
    }
#endif
    for (; ui < u_cnt; ++ui) {
        const float d = IP_MODE
            ? sq4u::dist_ip_from_S(sq4u::S_ip_kernel(u_ptrs[ui], uq, STRIDE), q_ip_bias, q_ip_scale)
            : sq4u::dist_from_S(sq4u::S_kernel(u_ptrs[ui], uq, STRIDE), q_sq4u_qq2, sq4u_step);
        lp.insert(u_ids[ui], d);
    }
}

template <int STRIDE, bool IP_MODE, bool USE_HT = false, bool STREAM_PF = true>
inline uint64_t sq4u_score_coloc_sbv_lp(
    const int8_t* uq, int32_t q_sq4u_qq2, float sq4u_step,
    float q_ip_bias, float q_ip_scale,
    const uint32_t* u_ids, const uint8_t* u_blk, size_t u_cnt, size_t N,
    BeamPool& lp, VisitedHashTable& vis_ht,
    std::vector<uint64_t>& vis, std::vector<uint32_t>& vis_list)
{
    size_t ni = 0;
    uint64_t scored = 0;
    auto check_mark_insert = [&](uint32_t u, float dist) __attribute__((always_inline)) {
        if (u >= N) [[unlikely]] return;
        if constexpr (USE_HT) {
            if (vis_ht.check_and_mark(u)) return;
        } else {
            const uint64_t bit = 1ULL << (u & 63);
            uint64_t& word = vis[u >> 6];
            if (word & bit) return;
            word |= bit;
            vis_list.push_back(u);
        }
        lp.insert(u, dist);
    };

    while (ni < u_cnt && lp.size_ < lp.capacity_) {
        const uint32_t u = u_ids[ni];
        if (u < N) [[likely]] {
            bool already = false;
            if constexpr (USE_HT) {
                already = vis_ht.check_and_mark(u);
            } else {
                const uint64_t bit = 1ULL << (u & 63);
                uint64_t& word = vis[u >> 6];
                if (word & bit) {
                    already = true;
                } else {
                    word |= bit;
                    vis_list.push_back(u);
                }
            }
            if (!already) {
                const uint8_t* vp = u_blk + ni * static_cast<size_t>(STRIDE);
                const float d = IP_MODE
                    ? sq4u::dist_ip_from_S(sq4u::S_ip_kernel(vp, uq, STRIDE), q_ip_bias, q_ip_scale)
                    : sq4u::dist_from_S(sq4u::S_kernel(vp, uq, STRIDE), q_sq4u_qq2, sq4u_step);
                lp.insert(u, d);
                ++scored;
            }
        }
        ++ni;
    }
    if (ni >= u_cnt) return scored;

    const float h = sq4u_step * 0.5f;
    const float h2_f = h * h;
#if defined(__AVX512BW__)
    const __m512i m0F5 = _mm512_set1_epi8(0x0F);
#if !defined(__AVX512VNNI__)
    const __m512i ones5 = _mm512_set1_epi16(1);
#endif
    auto load_q5 = [&]() __attribute__((always_inline)) {
        if constexpr (STRIDE == 16) {
            struct R { __m512i qe, qo, gidx; };
            return R{
                _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq))),
                _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq + 16))),
                _mm512_set_epi32(0,0,0,0, 0,0,0,0, 0,0,0,0, 12,8,4,0)
            };
        } else if constexpr (STRIDE == 32) {
            struct R { __m512i qe, qo, gidx; };
            return R{
                _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq))),
                _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 32))),
                _mm512_set_epi32(0,0,0,0, 0,0,0,0, 0,0,0,0, 24,16,8,0)
            };
        } else if constexpr (STRIDE == 64) {
            struct R { __m512i qe, qo; };
            return R{
                _mm512_loadu_si512(reinterpret_cast<const void*>(uq)),
                _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 64))
            };
        } else {
            struct R { __m512i qe_lo, qo_lo, qe_hi, qo_hi; };
            return R{
                _mm512_loadu_si512(reinterpret_cast<const void*>(uq)),
                _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 64)),
                _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 128)),
                _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 192))
            };
        }
    };
    const auto qr5 = load_q5();
    auto eval_pair5 = [&](__m512i v, __m512i qe, __m512i qo) __attribute__((always_inline)) -> __m512i {
        const __m512i lo = _mm512_and_si512(v, m0F5);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
        const __m512i we = IP_MODE ? qe : _mm512_sub_epi8(lo, qe);
        const __m512i wo = IP_MODE ? qo : _mm512_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__)
        __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, we);
        return _mm512_dpbusd_epi32(p, hi, wo);
#else
        const __m512i a = _mm512_maddubs_epi16(lo, we);
        const __m512i b = _mm512_maddubs_epi16(hi, wo);
        return _mm512_madd_epi16(_mm512_add_epi16(a, b), ones5);
#endif
    };
    auto eval4_contig_i32 = [&](const uint8_t* p) __attribute__((always_inline)) -> __m128i {
        if constexpr (STRIDE == 16) {
            __m512i t = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p)), qr5.qe, qr5.qo);
            t = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, _MM_PERM_CDAB));
            t = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, _MM_PERM_BADC));
            return _mm512_castsi512_si128(_mm512_permutexvar_epi32(qr5.gidx, t));
        } else if constexpr (STRIDE == 32) {
            __m512i t01 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p)),      qr5.qe, qr5.qo);
            __m512i t23 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 64)), qr5.qe, qr5.qo);
            t01 = _mm512_add_epi32(t01, _mm512_shuffle_epi32(t01, _MM_PERM_CDAB));
            t23 = _mm512_add_epi32(t23, _mm512_shuffle_epi32(t23, _MM_PERM_CDAB));
            t01 = _mm512_add_epi32(t01, _mm512_shuffle_epi32(t01, _MM_PERM_BADC));
            t23 = _mm512_add_epi32(t23, _mm512_shuffle_epi32(t23, _MM_PERM_BADC));
            t01 = _mm512_add_epi32(t01, _mm512_shuffle_i32x4(t01, t01, _MM_PERM_CDAB));
            t23 = _mm512_add_epi32(t23, _mm512_shuffle_i32x4(t23, t23, _MM_PERM_CDAB));
            return _mm512_castsi512_si128(_mm512_permutex2var_epi32(t01, qr5.gidx, t23));
        } else if constexpr (STRIDE == 64) {
            const __m512i p0 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p)),       qr5.qe, qr5.qo);
            const __m512i p1 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 64)),  qr5.qe, qr5.qo);
            const __m512i p2 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 128)), qr5.qe, qr5.qo);
            const __m512i p3 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 192)), qr5.qe, qr5.qo);
            return hsum4_i32_avx512_vec(p0, p1, p2, p3);
        } else {
            auto eval_u128 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m512i {
                const __m512i plo = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptr)),      qr5.qe_lo, qr5.qo_lo);
                const __m512i phi = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptr + 64)), qr5.qe_hi, qr5.qo_hi);
                return _mm512_add_epi32(plo, phi);
            };
            return hsum4_i32_avx512_vec(eval_u128(p), eval_u128(p + 128), eval_u128(p + 256), eval_u128(p + 384));
        }
    };
#elif defined(__AVX2__)
    const __m256i m0F  = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    auto load_q2 = [&]() __attribute__((always_inline)) {
        if constexpr (STRIDE == 16) {
            struct R { __m256i qe, qo; };
            return R{
                _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq))),
                _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq + 16)))
            };
        } else if constexpr (STRIDE == 32) {
            struct R { __m256i qe, qo; };
            return R{
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 32))
            };
        } else if constexpr (STRIDE == 64) {
            struct R { __m256i qe_lo, qo_lo, qe_hi, qo_hi; };
            return R{
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 32)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 64)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 96))
            };
        } else {
            struct R { __m256i q0e, q0o, q1e, q1o, q2e, q2o, q3e, q3o; };
            return R{
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 32)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 64)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 96)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 128)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 160)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 192)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 224))
            };
        }
    };
    const auto qr2 = load_q2();
    auto eval_pair2 = [&](__m256i v, __m256i qe, __m256i qo) __attribute__((always_inline)) -> __m256i {
        const __m256i lo = _mm256_and_si256(v, m0F);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
        const __m256i we = IP_MODE ? qe : _mm256_sub_epi8(lo, qe);
        const __m256i wo = IP_MODE ? qo : _mm256_sub_epi8(hi, qo);
        const __m256i a  = _mm256_maddubs_epi16(lo, we);
        const __m256i b  = _mm256_maddubs_epi16(hi, wo);
        return _mm256_madd_epi16(_mm256_add_epi16(a, b), ones);
    };
    auto eval4_contig_i32 = [&](const uint8_t* p) __attribute__((always_inline)) -> __m128i {
        if constexpr (STRIDE == 16) {
            const __m256i v01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
            const __m256i v23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32));
            const __m256i h1 = _mm256_hadd_epi32(eval_pair2(v01, qr2.qe, qr2.qo),
                                                 eval_pair2(v23, qr2.qe, qr2.qo));
            const __m256i h2 = _mm256_hadd_epi32(h1, h1);
            return _mm_unpacklo_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256(h2, 1));
        } else if constexpr (STRIDE == 32) {
            const __m256i h01 = _mm256_hadd_epi32(
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)),      qr2.qe, qr2.qo),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)), qr2.qe, qr2.qo));
            const __m256i h23 = _mm256_hadd_epi32(
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64)), qr2.qe, qr2.qo),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 96)), qr2.qe, qr2.qo));
            const __m256i h = _mm256_hadd_epi32(h01, h23);
            return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
        } else if constexpr (STRIDE == 64) {
            auto eval_u64 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m256i {
                const __m256i plo = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)),      qr2.qe_lo, qr2.qo_lo);
                const __m256i phi = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32)), qr2.qe_hi, qr2.qo_hi);
                return _mm256_add_epi32(plo, phi);
            };
            return hsum4_i32_avx2_vec(eval_u64(p), eval_u64(p + 64), eval_u64(p + 128), eval_u64(p + 192));
        } else {
            auto eval_u128 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m256i {
                const __m256i p0 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)),      qr2.q0e, qr2.q0o);
                const __m256i p1 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32)), qr2.q1e, qr2.q1o);
                const __m256i p2 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 64)), qr2.q2e, qr2.q2o);
                const __m256i p3 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 96)), qr2.q3e, qr2.q3o);
                return _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3));
            };
            return hsum4_i32_avx2_vec(eval_u128(p), eval_u128(p + 128), eval_u128(p + 256), eval_u128(p + 384));
        }
    };
#endif

#if defined(__AVX512BW__) || defined(__AVX2__)
    const __m256i vqq2_8  = _mm256_set1_epi32(q_sq4u_qq2);
    const __m256  vh2_8   = _mm256_set1_ps(h2_f);
    const __m256  vbias8  = _mm256_set1_ps(q_ip_bias);
    const __m256  vscale8 = _mm256_set1_ps(q_ip_scale);
    auto cvt_s8 = [&](__m256i vs8) __attribute__((always_inline)) -> __m256 {
        if constexpr (IP_MODE) {
            return _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(vs8), vscale8), vbias8);
        } else {
            const __m256i arg = _mm256_add_epi32(vqq2_8, _mm256_slli_epi32(vs8, 2));
            return _mm256_mul_ps(vh2_8, _mm256_cvtepi32_ps(arg));
        }
    };
    auto cvt_s4 = [&](__m128i vs4) __attribute__((always_inline)) -> __m128 {
        if constexpr (IP_MODE) {
            return _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(vs4), _mm256_castps256_ps128(vscale8)),
                              _mm256_castps256_ps128(vbias8));
        } else {
            const __m128i arg = _mm_add_epi32(_mm256_castsi256_si128(vqq2_8), _mm_slli_epi32(vs4, 2));
            return _mm_mul_ps(_mm256_castps256_ps128(vh2_8), _mm_cvtepi32_ps(arg));
        }
    };

    for (; ni + 8 <= u_cnt; ni += 8) {
        const uint8_t* p = u_blk + ni * static_cast<size_t>(STRIDE);
        if constexpr (STREAM_PF) {
            if (ni + 16 < u_cnt) {
                const uint8_t* pf_p = p + static_cast<size_t>(8) * STRIDE;
                constexpr size_t pf_bytes = (static_cast<size_t>(8) * STRIDE < 512) ? (static_cast<size_t>(8) * STRIDE) : 512;
                for (size_t off = 0; off < pf_bytes; off += 64)
                    __builtin_prefetch(pf_p + off, 0, 1);
            }
        }
        const __m128i s_lo = eval4_contig_i32(p);
        const __m128i s_hi = eval4_contig_i32(p + static_cast<size_t>(4) * STRIDE);
        const __m256  vd8  = cvt_s8(_mm256_set_m128i(s_hi, s_lo));
        const __m256  vw8  = _mm256_set1_ps(lp.data_[lp.size_ - 1].dist);
#if defined(__AVX512VL__)
        int mask = static_cast<int>(_mm256_cmp_ps_mask(vd8, vw8, _CMP_LT_OQ));
#else
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(vd8, vw8, _CMP_LT_OQ));
#endif
        scored += 8;
        if (!mask) continue;
        alignas(32) float d8[8];
        _mm256_store_ps(d8, vd8);
        while (mask) {
            const int idx = __builtin_ctz(mask);
            mask &= mask - 1;
            const float dist_u = d8[idx];
            if (dist_u >= lp.data_[lp.size_ - 1].dist) continue;
            check_mark_insert(u_ids[ni + static_cast<size_t>(idx)], dist_u);
        }
    }
    if (ni + 4 <= u_cnt) {
        const __m128i s4  = eval4_contig_i32(u_blk + ni * static_cast<size_t>(STRIDE));
        const __m128  vd4 = cvt_s4(s4);
        const __m128  vw4 = _mm_set1_ps(lp.data_[lp.size_ - 1].dist);
#if defined(__AVX512VL__)
        int m4 = static_cast<int>(_mm_cmp_ps_mask(vd4, vw4, _CMP_LT_OQ));
#else
        int m4 = _mm_movemask_ps(_mm_cmp_ps(vd4, vw4, _CMP_LT_OQ));
#endif
        scored += 4;
        if (m4) {
            alignas(16) float d4[4];
            _mm_store_ps(d4, vd4);
            while (m4) {
                const int idx = __builtin_ctz(m4);
                m4 &= m4 - 1;
                const float dist_u = d4[idx];
                if (dist_u >= lp.data_[lp.size_ - 1].dist) continue;
                check_mark_insert(u_ids[ni + static_cast<size_t>(idx)], dist_u);
            }
        }
        ni += 4;
    }
#endif
    for (; ni < u_cnt; ++ni) {
        const uint8_t* vp = u_blk + ni * static_cast<size_t>(STRIDE);
        const float d = IP_MODE
            ? sq4u::dist_ip_from_S(sq4u::S_ip_kernel(vp, uq, STRIDE), q_ip_bias, q_ip_scale)
            : sq4u::dist_from_S(sq4u::S_kernel(vp, uq, STRIDE), q_sq4u_qq2, sq4u_step);
        ++scored;
        if (d < lp.data_[lp.size_ - 1].dist) check_mark_insert(u_ids[ni], d);
    }
    return scored;
}

inline int32_t pdsq8_dot_1x(const uint8_t* p, const int8_t* q_pd_i8, int pd_dmain) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (pd_dmain == 64) {
        return _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(
            _mm512_setzero_si512(),
            _mm512_load_si512(reinterpret_cast<const void*>(p)),
            _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8))));
    }
    __m512i acc = _mm512_setzero_si512();
    for (int off = 0; off < pd_dmain; off += 64) {
        acc = _mm512_dpbusd_epi32(
            acc,
            _mm512_load_si512(reinterpret_cast<const void*>(p + off)),
            _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + off)));
    }
    return _mm512_reduce_add_epi32(acc);
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    for (int off = 0; off < pd_dmain; off += 64) {
        const __m256i m0 = _mm256_maddubs_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(p + off)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off)));
        const __m256i m1 = _mm256_maddubs_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(p + off + 32)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off + 32)));
        acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_madd_epi16(m0, ones),
                                                     _mm256_madd_epi16(m1, ones)));
    }
    const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    const __m128i t = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, _MM_SHUFFLE(2, 3, 0, 1))));
#else
    int32_t dot = 0;
    for (int j = 0; j < pd_dmain; ++j)
        dot += static_cast<int32_t>(p[j]) * static_cast<int32_t>(q_pd_i8[j]);
    return dot;
#endif
}

inline void pdsq8_eval_4x_ptrs(const uint8_t* p0, const uint8_t* p1,
                               const uint8_t* p2, const uint8_t* p3,
                               const int8_t* q_pd_i8, int pd_dmain,
                               float pdsq8_bias, float pdsq8_scale,
                               float out[4]) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    if (pd_dmain == 64) {
        const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8));
        a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0)), vq);
        a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1)), vq);
        a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2)), vq);
        a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3)), vq);
    } else {
        for (int off = 0; off < pd_dmain; off += 64) {
            const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + off));
            a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), vq);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), vq);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), vq);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), vq);
        }
    }
    const __m128i s4 = hsum4_i32_avx512_vec(a0, a1, a2, a3);
    const __m128 vb = _mm_set1_ps(pdsq8_bias);
    const __m128 vs = _mm_set1_ps(pdsq8_scale);
    const __m128 vd = _mm_sub_ps(vb, _mm_mul_ps(vs, _mm_cvtepi32_ps(s4)));
    _mm_storeu_ps(out, vd);
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    for (int off = 0; off < pd_dmain; off += 64) {
        const __m256i vq0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off));
        const __m256i vq1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off + 32));
        auto step64 = [&](const uint8_t* ptr, __m256i& acc) __attribute__((always_inline)) {
            const __m256i m0 = _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ptr + off)),      vq0);
            const __m256i m1 = _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ptr + off + 32)), vq1);
            acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_madd_epi16(m0, ones), _mm256_madd_epi16(m1, ones)));
        };
        step64(p0, a0); step64(p1, a1); step64(p2, a2); step64(p3, a3);
    }
    const __m128i s4 = hsum4_i32_avx2_vec(a0, a1, a2, a3);
    const __m128 vb = _mm_set1_ps(pdsq8_bias);
    const __m128 vs = _mm_set1_ps(pdsq8_scale);
    const __m128 vd = _mm_sub_ps(vb, _mm_mul_ps(vs, _mm_cvtepi32_ps(s4)));
    _mm_storeu_ps(out, vd);
#else
    for (int j = 0; j < 4; ++j) {
        const uint8_t* pj = (j == 0) ? p0 : (j == 1) ? p1 : (j == 2) ? p2 : p3;
        out[j] = pdsq8_bias - pdsq8_scale * static_cast<float>(pdsq8_dot_1x(pj, q_pd_i8, pd_dmain));
    }
#endif
}

inline void pdsq8_eval_8x_ptrs(const uint8_t* p0, const uint8_t* p1,
                               const uint8_t* p2, const uint8_t* p3,
                               const uint8_t* p4, const uint8_t* p5,
                               const uint8_t* p6, const uint8_t* p7,
                               const int8_t* q_pd_i8, int pd_dmain,
                               float pdsq8_bias, float pdsq8_scale,
                               float out[8]) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
    __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
    if (pd_dmain == 64) {
        const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8));
        a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0)), vq);
        a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1)), vq);
        a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2)), vq);
        a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3)), vq);
        a4 = _mm512_dpbusd_epi32(a4, _mm512_load_si512(reinterpret_cast<const void*>(p4)), vq);
        a5 = _mm512_dpbusd_epi32(a5, _mm512_load_si512(reinterpret_cast<const void*>(p5)), vq);
        a6 = _mm512_dpbusd_epi32(a6, _mm512_load_si512(reinterpret_cast<const void*>(p6)), vq);
        a7 = _mm512_dpbusd_epi32(a7, _mm512_load_si512(reinterpret_cast<const void*>(p7)), vq);
    } else {
        for (int off = 0; off < pd_dmain; off += 64) {
            const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + off));
            a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), vq);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), vq);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), vq);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), vq);
            a4 = _mm512_dpbusd_epi32(a4, _mm512_load_si512(reinterpret_cast<const void*>(p4 + off)), vq);
            a5 = _mm512_dpbusd_epi32(a5, _mm512_load_si512(reinterpret_cast<const void*>(p5 + off)), vq);
            a6 = _mm512_dpbusd_epi32(a6, _mm512_load_si512(reinterpret_cast<const void*>(p6 + off)), vq);
            a7 = _mm512_dpbusd_epi32(a7, _mm512_load_si512(reinterpret_cast<const void*>(p7 + off)), vq);
        }
    }
    const __m128i s_lo = hsum4_i32_avx512_vec(a0, a1, a2, a3);
    const __m128i s_hi = hsum4_i32_avx512_vec(a4, a5, a6, a7);
    const __m256i vs8  = _mm256_set_m128i(s_hi, s_lo);
    const __m256 vb = _mm256_set1_ps(pdsq8_bias);
    const __m256 vs = _mm256_set1_ps(pdsq8_scale);
    const __m256 vd = _mm256_sub_ps(vb, _mm256_mul_ps(vs, _mm256_cvtepi32_ps(vs8)));
    _mm256_storeu_ps(out, vd);
#else
    pdsq8_eval_4x_ptrs(p0, p1, p2, p3, q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out);
    pdsq8_eval_4x_ptrs(p4, p5, p6, p7, q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + 4);
#endif
}

inline bool prepare_pdsq8_query(const float* __restrict q_ptr, int d_act,
                                const float* __restrict pd_lo,
                                const float* __restrict pd_step,
                                int pd_kmax,
                                int8_t* __restrict q_pd_i8,
                                float& out_bias, float& out_scale) {
    alignas(64) float qt[256];
    float q_bias = 0.0f;
    float q_max = 0.0f;
    int j = 0;
#if defined(__AVX512F__)
    {
        __m512 vbias = _mm512_setzero_ps();
        __m512 vmax  = _mm512_setzero_ps();
        const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
        for (; j + 16 <= d_act; j += 16) {
            const __m512 vq = _mm512_loadu_ps(q_ptr + j);
            const __m512 vl = _mm512_loadu_ps(pd_lo + j);
            const __m512 vs = _mm512_loadu_ps(pd_step + j);
            vbias = _mm512_fmadd_ps(vq, vl, vbias);
            const __m512 vw = _mm512_mul_ps(vq, vs);
            _mm512_store_ps(qt + j, vw);
            vmax = _mm512_max_ps(vmax, _mm512_and_ps(vw, vabs));
        }
        q_bias += _mm512_reduce_add_ps(vbias);
        q_max = std::max(q_max, _mm512_reduce_max_ps(vmax));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    {
        __m256 vbias = _mm256_setzero_ps();
        __m256 vmax  = _mm256_setzero_ps();
        const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        for (; j + 8 <= d_act; j += 8) {
            const __m256 vq = _mm256_loadu_ps(q_ptr + j);
            const __m256 vl = _mm256_loadu_ps(pd_lo + j);
            const __m256 vs = _mm256_loadu_ps(pd_step + j);
            vbias = _mm256_fmadd_ps(vq, vl, vbias);
            const __m256 vw = _mm256_mul_ps(vq, vs);
            _mm256_store_ps(qt + j, vw);
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(vw, vabs));
        }
        alignas(32) float tb[8], tm[8];
        _mm256_store_ps(tb, vbias);
        _mm256_store_ps(tm, vmax);
        for (int k = 0; k < 8; ++k) {
            q_bias += tb[k];
            if (tm[k] > q_max) q_max = tm[k];
        }
    }
#endif
    for (; j < d_act; ++j) {
        const float qv = q_ptr[j];
        q_bias += qv * pd_lo[j];
        const float w = qv * pd_step[j];
        qt[j] = w;
        const float aw = std::fabs(w);
        if (aw > q_max) q_max = aw;
    }
    if (!(q_max > 1e-20f)) return false;
    const float fkmax = static_cast<float>(pd_kmax);
    const float inv_qs = fkmax / q_max;
    int k = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    {
        const __m512 vinv = _mm512_set1_ps(inv_qs);
        const __m512i vlo = _mm512_set1_epi32(-pd_kmax);
        const __m512i vhi = _mm512_set1_epi32(pd_kmax);
        for (; k + 16 <= d_act; k += 16) {
            const __m512 vw = _mm512_mul_ps(_mm512_load_ps(qt + k), vinv);
            const __m512i vi = _mm512_max_epi32(vlo, _mm512_min_epi32(vhi,
                _mm512_cvtps_epi32(_mm512_roundscale_ps(vw, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q_pd_i8 + k), _mm512_cvtepi32_epi8(vi));
        }
    }
#elif defined(__AVX2__)
    {
        const __m256 vinv = _mm256_set1_ps(inv_qs);
        const __m256i vlo = _mm256_set1_epi32(-pd_kmax);
        const __m256i vhi = _mm256_set1_epi32(pd_kmax);
        for (; k + 8 <= d_act; k += 8) {
            const __m256 vw = _mm256_mul_ps(_mm256_load_ps(qt + k), vinv);
            const __m256i vi = _mm256_max_epi32(vlo, _mm256_min_epi32(vhi,
                _mm256_cvtps_epi32(_mm256_round_ps(vw, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
            const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(vi), _mm256_extracti128_si256(vi, 1));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(q_pd_i8 + k), _mm_packs_epi16(p16, p16));
        }
    }
#endif
    for (; k < d_act; ++k) {
        const long qv = std::lround(static_cast<double>(qt[k]) * static_cast<double>(inv_qs));
        q_pd_i8[k] = static_cast<int8_t>(std::clamp<long>(qv, -pd_kmax, pd_kmax));
    }
    out_bias  = 2.0f * (1.0f - q_bias);
    out_scale = 2.0f * (q_max / fkmax);
    return true;
}

inline void pdsq8_score_unvis_lp(
    int pd_dmain, const int8_t* q_pd_i8, float pdsq8_bias, float pdsq8_scale,
    const uint32_t* unvis_ids, const uint8_t* const* unvis_ptrs, int unvis_cnt,
    BeamPool& lp)
{
#if (defined(__AVX512VNNI__) && defined(__AVX512BW__)) || defined(__AVX2__)
    if (pd_dmain == 64) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8));
        auto eval4_i32 = [&](const uint8_t* p0, const uint8_t* p1,
                             const uint8_t* p2, const uint8_t* p3) __attribute__((always_inline)) -> __m128i {
            const __m512i z  = _mm512_setzero_si512();
            const __m512i a0 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p0)), vq);
            const __m512i a1 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p1)), vq);
            const __m512i a2 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p2)), vq);
            const __m512i a3 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p3)), vq);
            return hsum4_i32_avx512_vec(a0, a1, a2, a3);
        };
#else
        const __m256i ones = _mm256_set1_epi16(1);
        const __m256i vq0  = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8));
        const __m256i vq1  = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + 32));
        auto eval4_i32 = [&](const uint8_t* p0, const uint8_t* p1,
                             const uint8_t* p2, const uint8_t* p3) __attribute__((always_inline)) -> __m128i {
            auto dot1 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m256i {
                const __m256i m0 = _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ptr)),      vq0);
                const __m256i m1 = _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ptr + 32)), vq1);
                return _mm256_add_epi32(_mm256_madd_epi16(m0, ones), _mm256_madd_epi16(m1, ones));
            };
            return hsum4_i32_avx2_vec(dot1(p0), dot1(p1), dot1(p2), dot1(p3));
        };
#endif
        const __m256 vbias8  = _mm256_set1_ps(pdsq8_bias);
        const __m256 vscale8 = _mm256_set1_ps(pdsq8_scale);
        const double inv_pd_scale = 1.0 / static_cast<double>(pdsq8_scale);
        float cached_worst = std::numeric_limits<float>::quiet_NaN();
        __m256i vmin8 = _mm256_set1_epi32(INT32_MIN);
        auto update_min8 = [&](float w) __attribute__((always_inline)) {
            if (w != cached_worst) {
                cached_worst = w;
                const double td = (static_cast<double>(pdsq8_bias) - static_cast<double>(w)) * inv_pd_scale;
                const int32_t md = (td <= -2.14e9) ? INT32_MIN
                                 : (td >=  2.14e9) ? INT32_MAX
                                 : static_cast<int32_t>(std::floor(td)) - 1;
                vmin8 = _mm256_set1_epi32(md);
            }
        };
        int ui = 0;
        alignas(32) float d8[8];
        for (; ui + 8 <= unvis_cnt; ui += 8) {
            const __m128i s_lo = eval4_i32(unvis_ptrs[ui],     unvis_ptrs[ui + 1],
                                           unvis_ptrs[ui + 2], unvis_ptrs[ui + 3]);
            const __m128i s_hi = eval4_i32(unvis_ptrs[ui + 4], unvis_ptrs[ui + 5],
                                           unvis_ptrs[ui + 6], unvis_ptrs[ui + 7]);
            const __m256i vs8  = _mm256_set_m128i(s_hi, s_lo);
            if (lp.size_ >= lp.capacity_) {
                update_min8(lp.data_[lp.size_ - 1].dist);
#if defined(__AVX512F__) && defined(__AVX512VL__)
                int imask = static_cast<int>(_mm256_cmpgt_epi32_mask(vs8, vmin8));
#else
                int imask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(vs8, vmin8)));
#endif
                if (!imask) continue;
                const __m256 vd8 = _mm256_sub_ps(vbias8, _mm256_mul_ps(vscale8, _mm256_cvtepi32_ps(vs8)));
                const __m256 vw8 = _mm256_set1_ps(cached_worst);
#if defined(__AVX512F__) && defined(__AVX512VL__)
                int mask = static_cast<int>(_mm256_cmp_ps_mask(vd8, vw8, _CMP_LT_OQ));
#else
                int mask = _mm256_movemask_ps(_mm256_cmp_ps(vd8, vw8, _CMP_LT_OQ));
#endif
                if (!mask) continue;
                _mm256_store_ps(d8, vd8);
                while (mask) {
                    const int idx = __builtin_ctz(mask);
                    mask &= mask - 1;
                    const float dist_u = d8[idx];
                    if (dist_u < lp.data_[lp.size_ - 1].dist)
                        lp.insert(unvis_ids[ui + idx], dist_u);
                }
            } else {
                const __m256 vd8 = _mm256_sub_ps(vbias8, _mm256_mul_ps(vscale8, _mm256_cvtepi32_ps(vs8)));
                _mm256_store_ps(d8, vd8);
                insert8_filtered_lp(lp, unvis_ids + ui, d8);
            }
        }
        if (ui + 4 <= unvis_cnt) {
            const __m128i s4  = eval4_i32(unvis_ptrs[ui],     unvis_ptrs[ui + 1],
                                          unvis_ptrs[ui + 2], unvis_ptrs[ui + 3]);
            const __m128  vd4 = _mm_sub_ps(_mm256_castps256_ps128(vbias8),
                                           _mm_mul_ps(_mm256_castps256_ps128(vscale8), _mm_cvtepi32_ps(s4)));
            if (lp.size_ >= lp.capacity_) {
                const __m128 vw4 = _mm_set1_ps(lp.data_[lp.size_ - 1].dist);
#if defined(__AVX512F__) && defined(__AVX512VL__)
                int m4 = static_cast<int>(_mm_cmp_ps_mask(vd4, vw4, _CMP_LT_OQ));
#else
                int m4 = _mm_movemask_ps(_mm_cmp_ps(vd4, vw4, _CMP_LT_OQ));
#endif
                if (m4) {
                    _mm_store_ps(d8, vd4);
                    while (m4) {
                        const int idx = __builtin_ctz(m4);
                        m4 &= m4 - 1;
                        const float dist_u = d8[idx];
                        if (dist_u < lp.data_[lp.size_ - 1].dist)
                            lp.insert(unvis_ids[ui + idx], dist_u);
                    }
                }
            } else {
                _mm_store_ps(d8, vd4);
                insert4_filtered_lp(lp, unvis_ids + ui, d8);
            }
            ui += 4;
        }
        for (; ui < unvis_cnt; ++ui) {
            const float d = pdsq8_bias - pdsq8_scale * static_cast<float>(
                pdsq8_dot_1x(unvis_ptrs[ui], q_pd_i8, pd_dmain));
            lp.insert(unvis_ids[ui], d);
        }
        return;
    }
#endif
    int ui = 0;
    alignas(32) float d8[8];
    for (; ui + 8 <= unvis_cnt; ui += 8) {
        pdsq8_eval_8x_ptrs(unvis_ptrs[ui],     unvis_ptrs[ui + 1],
                           unvis_ptrs[ui + 2], unvis_ptrs[ui + 3],
                           unvis_ptrs[ui + 4], unvis_ptrs[ui + 5],
                           unvis_ptrs[ui + 6], unvis_ptrs[ui + 7],
                           q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, d8);
        insert8_filtered_lp(lp, unvis_ids + ui, d8);
    }
    if (ui + 4 <= unvis_cnt) {
        float d4[4];
        pdsq8_eval_4x_ptrs(unvis_ptrs[ui],     unvis_ptrs[ui + 1],
                           unvis_ptrs[ui + 2], unvis_ptrs[ui + 3],
                           q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, d4);
        insert4_filtered_lp(lp, unvis_ids + ui, d4);
        ui += 4;
    }
    for (; ui < unvis_cnt; ++ui) {
        const float d = pdsq8_bias - pdsq8_scale * static_cast<float>(
            pdsq8_dot_1x(unvis_ptrs[ui], q_pd_i8, pd_dmain));
        lp.insert(unvis_ids[ui], d);
    }
}

template <bool USE_HT>
inline void pdsq8_score_coloc_sbv_lp(
    const int8_t* q_pd_i8, float pdsq8_bias, float pdsq8_scale,
    const uint32_t* u_ids, const uint8_t* u_blk, size_t u_cnt, size_t N,
    BeamPool& lp, VisitedHashTable& vis_ht,
    std::vector<uint64_t>& vis, std::vector<uint32_t>& vis_list)
{
    size_t ni = 0;
    auto check_mark_insert = [&](uint32_t u, float dist) __attribute__((always_inline)) {
        if (u >= N) [[unlikely]] return;
        if constexpr (USE_HT) {
            if (vis_ht.check_and_mark(u)) return;
        } else {
            const uint64_t bit = 1ULL << (u & 63);
            uint64_t& word = vis[u >> 6];
            if (word & bit) return;
            word |= bit;
            vis_list.push_back(u);
        }
        lp.insert(u, dist);
    };

    while (ni < u_cnt && lp.size_ < lp.capacity_) {
        const uint32_t u = u_ids[ni];
        if (u < N) [[likely]] {
            bool already = false;
            if constexpr (USE_HT) {
                already = vis_ht.check_and_mark(u);
            } else {
                const uint64_t bit = 1ULL << (u & 63);
                uint64_t& word = vis[u >> 6];
                if (word & bit) {
                    already = true;
                } else {
                    word |= bit;
                    vis_list.push_back(u);
                }
            }
            if (!already) {
                const uint8_t* vp = u_blk + ni * static_cast<size_t>(64);
                const float d = pdsq8_bias - pdsq8_scale * static_cast<float>(
                    pdsq8_dot_1x(vp, q_pd_i8, 64));
                lp.insert(u, d);
            }
        }
        ++ni;
    }
    if (ni >= u_cnt) return;

#if (defined(__AVX512VNNI__) && defined(__AVX512BW__)) || defined(__AVX2__)
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8));
    auto eval4_contig_i32 = [&](const uint8_t* p) __attribute__((always_inline)) -> __m128i {
        const __m512i z  = _mm512_setzero_si512();
        const __m512i a0 = _mm512_dpbusd_epi32(z, _mm512_loadu_si512(reinterpret_cast<const void*>(p)),       vq);
        const __m512i a1 = _mm512_dpbusd_epi32(z, _mm512_loadu_si512(reinterpret_cast<const void*>(p + 64)),  vq);
        const __m512i a2 = _mm512_dpbusd_epi32(z, _mm512_loadu_si512(reinterpret_cast<const void*>(p + 128)), vq);
        const __m512i a3 = _mm512_dpbusd_epi32(z, _mm512_loadu_si512(reinterpret_cast<const void*>(p + 192)), vq);
        return hsum4_i32_avx512_vec(a0, a1, a2, a3);
    };
#else
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i vq0  = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8));
    const __m256i vq1  = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + 32));
    auto eval4_contig_i32 = [&](const uint8_t* p) __attribute__((always_inline)) -> __m128i {
        auto dot1 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m256i {
            const __m256i m0 = _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)),      vq0);
            const __m256i m1 = _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32)), vq1);
            return _mm256_add_epi32(_mm256_madd_epi16(m0, ones), _mm256_madd_epi16(m1, ones));
        };
        return hsum4_i32_avx2_vec(dot1(p), dot1(p + 64), dot1(p + 128), dot1(p + 192));
    };
#endif
    const __m256 vbias8  = _mm256_set1_ps(pdsq8_bias);
    const __m256 vscale8 = _mm256_set1_ps(pdsq8_scale);
    for (; ni + 8 <= u_cnt; ni += 8) {
        const uint8_t* p = u_blk + ni * static_cast<size_t>(64);
        if (ni + 16 < u_cnt) {
            const uint8_t* pf_p = p + static_cast<size_t>(512);
            for (size_t off = 0; off < 512; off += 64)
                __builtin_prefetch(pf_p + off, 0, 1);
        }
        const __m128i s_lo = eval4_contig_i32(p);
        const __m128i s_hi = eval4_contig_i32(p + static_cast<size_t>(256));
        const __m256  vd8  = _mm256_sub_ps(vbias8, _mm256_mul_ps(vscale8, _mm256_cvtepi32_ps(_mm256_set_m128i(s_hi, s_lo))));
        const __m256  vw8  = _mm256_set1_ps(lp.data_[lp.size_ - 1].dist);
#if defined(__AVX512F__) && defined(__AVX512VL__)
        int mask = static_cast<int>(_mm256_cmp_ps_mask(vd8, vw8, _CMP_LT_OQ));
#else
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(vd8, vw8, _CMP_LT_OQ));
#endif
        if (!mask) continue;
        alignas(32) float d8[8];
        _mm256_store_ps(d8, vd8);
        while (mask) {
            const int idx = __builtin_ctz(mask);
            mask &= mask - 1;
            const float dist_u = d8[idx];
            if (dist_u >= lp.data_[lp.size_ - 1].dist) continue;
            check_mark_insert(u_ids[ni + static_cast<size_t>(idx)], dist_u);
        }
    }
    if (ni + 4 <= u_cnt) {
        const __m128i s4  = eval4_contig_i32(u_blk + ni * static_cast<size_t>(64));
        const __m128  vd4 = _mm_sub_ps(_mm256_castps256_ps128(vbias8),
                                       _mm_mul_ps(_mm256_castps256_ps128(vscale8), _mm_cvtepi32_ps(s4)));
        const __m128  vw4 = _mm_set1_ps(lp.data_[lp.size_ - 1].dist);
#if defined(__AVX512F__) && defined(__AVX512VL__)
        int m4 = static_cast<int>(_mm_cmp_ps_mask(vd4, vw4, _CMP_LT_OQ));
#else
        int m4 = _mm_movemask_ps(_mm_cmp_ps(vd4, vw4, _CMP_LT_OQ));
#endif
        if (m4) {
            alignas(16) float d4[4];
            _mm_store_ps(d4, vd4);
            while (m4) {
                const int idx = __builtin_ctz(m4);
                m4 &= m4 - 1;
                const float dist_u = d4[idx];
                if (dist_u >= lp.data_[lp.size_ - 1].dist) continue;
                check_mark_insert(u_ids[ni + static_cast<size_t>(idx)], dist_u);
            }
        }
        ni += 4;
    }
#endif
    for (; ni < u_cnt; ++ni) {
        const float d = pdsq8_bias - pdsq8_scale * static_cast<float>(
            pdsq8_dot_1x(u_blk + ni * static_cast<size_t>(64), q_pd_i8, 64));
        if (d < lp.data_[lp.size_ - 1].dist)
            check_mark_insert(u_ids[ni], d);
    }
}

}  // anonymous namespace

// ---------------------------------------------------------------------------
// Private constructor
// ---------------------------------------------------------------------------
ArcFlareIndex::ArcFlareIndex(Property prop, SignQuantizer bq,
                       std::unique_ptr<SoAGraph> graph,
                       std::vector<uint32_t> eps,
                       std::vector<uint16_t> raw_flat)
    : prop_(prop)
    , bq_(std::move(bq))
    , graph_(std::move(graph))
    , pruner_(prop.alpha, prop.kappa)
    , entry_points_(std::move(eps))
    , raw_flat_(raw_flat.begin(), raw_flat.end())
{
    searcher_.gamma_enq      = prop_.gamma_enq;
    searcher_.gamma_term     = prop_.gamma_term;
    searcher_.k_prime_factor = prop_.k_prime_factor;

}

// ---------------------------------------------------------------------------
// search (2-argument dispatch)
//
// Two paths depending on whether the multi-tier index has been built:
//
// has_multi_tier_ == true:
//   Delegates to the full ADC search path (search(query, params, ctx)) using
//   default beam parameters (gamma_enq=0.2, gamma_term=0.4).  This is the
//   primary high-recall path used after buildMultiTier().
//
// has_multi_tier_ == false (fallback):
//   BQ encode → BeamSearcher::route() graph navigation →
//   exact L2/cosine rerank from fp16 raw_flat_.
//   Used for index instances that have not been through the multi-tier build.
//   Prefetches raw_flat_ 8 slots ahead to hide memory latency during rerank.
// ---------------------------------------------------------------------------
std::vector<SearchResult> ArcFlareIndex::search(
    const std::vector<float>& query, int k) const
{
    if (has_multi_tier_) {
        // Full multi-tier ADC path: delegate with default beam parameters.
        SearchParameters p = buildLegacyParams(k, 0.2f, 0.4f, 0, 0);
        SearchContextGuard g(*ctx_pool_);
        return search(query, p, *g);
    }

    if (static_cast<int>(query.size()) < prop_.dimension)
        throw std::invalid_argument("ArcFlareIndex::search: query dimension mismatch");
    const int D = prop_.dimension;
    const int words = (D + 63) / 64;

    // Encode query to 2-plane sign representation for beam navigation.
    std::vector<uint64_t> q_bq(static_cast<size_t>(words) * 2);
    bq_.encode(query.data(), q_bq.data());

    std::shared_lock<std::shared_mutex> lock(graph_->mutex());

    // Navigate the graph using sign-bit routing distances.
    // Use co-located neighbor codes (SymphonyQG) when available for cache efficiency.
    auto cand_ids = searcher_.route_colocated(q_bq.data(), k, *graph_, entry_points_);

    // Prefetch fp16 vectors 8 candidates ahead to overlap memory latency with scoring.
    constexpr int PREFETCH_AHEAD = 8;
    const int n_cands = static_cast<int>(cand_ids.size());
    for (int ci = 0; ci < n_cands; ++ci) {
        if (ci + PREFETCH_AHEAD < n_cands) {
            uint32_t nxt = cand_ids[static_cast<size_t>(ci + PREFETCH_AHEAD)];
            if (nxt * static_cast<size_t>(D) < raw_flat_.size()) {
                __builtin_prefetch(raw_flat_.data() + nxt * static_cast<size_t>(D), 0, 1);
            }
        }
    }

    // For cosine/angular metrics, L2-normalize the query for exact dot product rerank.
    // For InnerProduct (MIPS), skip normalization and rank by -dot(q, x).
    const bool is_cosine = (prop_.metric == ArcFlare::MetricType::Angular ||
                            prop_.metric == ArcFlare::MetricType::Cosine);
    const bool is_ip     = (prop_.metric == ArcFlare::MetricType::InnerProduct);
    std::vector<float> qn;
    if (is_cosine) {
        qn.assign(query.data(), query.data() + D);
        float norm_sq = 0.0f;
        for (float x : qn) norm_sq += x * x;
        if (norm_sq > 0.0f) {
            float inv_norm = 1.0f / std::sqrt(norm_sq);
            for (float& x : qn) x *= inv_norm;
        }
    }

    // Exact rerank: L2² via SIMD fp16→f32 expansion, cosine via 1 - dot, or MIPS via -dot.
    // Both use raw_flat_ (fp16 stored, exact enough for reranking).
    std::vector<SearchResult> results;
    results.reserve(cand_ids.size());
    for (uint32_t id : cand_ids) {
        if (static_cast<size_t>(id) * D + D > raw_flat_.size()) continue;
        const uint16_t* vec = raw_flat_.data() + static_cast<size_t>(id) * D;
        float exact_dist = 0.0f;
        if (is_cosine) {
            exact_dist = 1.0f - ip_f32_fp16(qn.data(), vec, D);
        } else if (is_ip) {
            exact_dist = -ip_f32_fp16(query.data(), vec, D);
        } else {
            exact_dist = std::sqrt(l2_sq_f32_fp16(query.data(), vec, D));
        }
        float bq_dist = signDist(q_bq.data(), graph_->getNodeSign(id), words, D);
        results.push_back({id, exact_dist, bq_dist});
    }

    std::sort(results.begin(), results.end(),
        [](const SearchResult& a, const SearchResult& b) {
            return a.distance < b.distance;
        });
    if (static_cast<int>(results.size()) > k)
        results.resize(static_cast<size_t>(k));
    // Translate permuted internal ids back to external ids (same as the multi-tier path).
    for (auto& r : results)
        if (r.id < id_to_external_.size()) r.id = id_to_external_[r.id];
    return results;
}

// ---------------------------------------------------------------------------
// searchBatch
//
// Parallelises search() across queries using OpenMP.
// schedule(dynamic, 8): queries vary in cost (different beam depths, different
// cluster distributions), so dynamic scheduling prevents load imbalance that
// static chunking would produce.  Chunk size 8 balances scheduling overhead
// against work granularity.
// ---------------------------------------------------------------------------
std::vector<std::vector<SearchResult>> ArcFlareIndex::searchBatch(
    const std::vector<std::vector<float>>& queries, int k) const
{
    const int nq = static_cast<int>(queries.size());
    std::vector<std::vector<SearchResult>> out(static_cast<size_t>(nq));

    const int nt = (prop_.n_search_threads <= 0)
                   ? omp_get_max_threads()
                   : prop_.n_search_threads;

#pragma omp parallel for schedule(dynamic, 8) num_threads(nt)
    for (int qi = 0; qi < nq; ++qi) {
        out[static_cast<size_t>(qi)] = search(queries[static_cast<size_t>(qi)], k);
    }
    return out;
}

// ---------------------------------------------------------------------------
// searchBatch (injected SearchParameters overload)
//
// scantier-partition-major-batch-impl Step 3a. Unlike the (queries, k) overload above
// (which always goes through buildLegacyParams() and can never set scan_reorder -- see the
// header comment / F2), this overload forwards the caller's params verbatim, so the same
// scan-mode condition search() itself uses (Index.cpp's dispatch to searchScanTier(),
// `params.scan_reorder > 0 && hasRoutingPQ() && !raw_flat_.empty()`) determines whether each
// 8-query chunk goes through searchScanTierBatch()'s partition-major batching or the ordinary
// per-query beam path. AF_SCAN_BATCH=0 disables the batched scan_tier path even when the
// scan-mode condition holds (falls back to the plain per-query loop, matching pre-Step-2
// behavior) -- same kill-switch pattern as AF_IMPLICIT_RERANK.
// ---------------------------------------------------------------------------
std::vector<std::vector<SearchResult>> ArcFlareIndex::searchBatch(
    const std::vector<std::vector<float>>& queries,
    const SearchParameters& params, int n_threads) const
{
    const int nq = static_cast<int>(queries.size());
    std::vector<std::vector<SearchResult>> out(static_cast<size_t>(nq));
    if (nq == 0) return out;

    const int nt = (n_threads > 0) ? n_threads
                 : (prop_.n_search_threads > 0) ? prop_.n_search_threads
                 : omp_get_max_threads();

    const bool has_rpq_codes = has_routing_pq_ && !routing_pq_codes_.empty() && !routing_pq_codebook_.empty();
    const bool scan_mode = params.scan_reorder > 0 && has_rpq_codes && !raw_flat_.empty();
    if (scan_mode && searchConfig().scan_batch != 0) {
        static const int env_chunk = []() -> int {
            const char* s = getenv("AF_SCAN_CHUNK");
            return s ? atoi(s) : 0;
        }();
        static const int env_global = []() -> int {
            const char* s = getenv("AF_SCAN_GLOBAL");
            return s ? atoi(s) : -1;
        }();
        const bool use_global = (env_global >= 0) ? (env_global != 0) : (params.n_probe > 0);
#if defined(__AVX2__) && defined(_OPENMP)
        if (use_global && env_chunk <= 0 && nt >= 4 && nq >= 256) {
            searchScanTierBatchGlobal(queries, params, nt, out);
            return out;
        }
#endif
#ifdef _OPENMP
        if (env_chunk <= 0 && nq >= nt * 8) {
            #pragma omp parallel num_threads(nt)
            {
                const int tid = omp_get_thread_num();
                const int nth = omp_get_num_threads();
                const int start = (tid * nq) / nth;
                const int end   = ((tid + 1) * nq) / nth;
                const int n     = end - start;
                if (n > 0) {
                    std::vector<SearchContext> ctxs(static_cast<size_t>(n));
                    std::vector<const float*> qptrs(static_cast<size_t>(n));
                    std::vector<std::vector<SearchResult>> chunk_out(static_cast<size_t>(n));
                    for (int i = 0; i < n; ++i)
                        qptrs[static_cast<size_t>(i)] = queries[static_cast<size_t>(start + i)].data();
                    searchScanTierBatch(qptrs, n, params, ctxs, chunk_out);
                    for (int i = 0; i < n; ++i)
                        out[static_cast<size_t>(start + i)] = std::move(chunk_out[static_cast<size_t>(i)]);
                }
            }
            return out;
        }
#endif
        const int per_t = (nq + nt - 1) / std::max(1, nt);
        const int kChunk = (env_chunk > 0) ? env_chunk : std::max(8, std::min(128, per_t));
#ifdef _OPENMP
        #pragma omp parallel num_threads(nt)
        {
            std::vector<SearchContext> ctxs(kChunk);
            std::vector<const float*> qptrs(kChunk);
            std::vector<std::vector<SearchResult>> chunk_out(kChunk);
            #pragma omp for schedule(dynamic, 1)
            for (int base = 0; base < nq; base += kChunk) {
                const int n = std::min(kChunk, nq - base);
                for (int i = 0; i < n; ++i) qptrs[static_cast<size_t>(i)] = queries[static_cast<size_t>(base + i)].data();
                searchScanTierBatch(qptrs, n, params, ctxs, chunk_out);
                for (int i = 0; i < n; ++i)
                    out[static_cast<size_t>(base + i)] = std::move(chunk_out[static_cast<size_t>(i)]);
            }
        }
#else
        std::vector<SearchContext> ctxs(kChunk);
        std::vector<const float*> qptrs(kChunk);
        std::vector<std::vector<SearchResult>> chunk_out(kChunk);
        for (int base = 0; base < nq; base += kChunk) {
            const int n = std::min(kChunk, nq - base);
            for (int i = 0; i < n; ++i) qptrs[static_cast<size_t>(i)] = queries[static_cast<size_t>(base + i)].data();
            searchScanTierBatch(qptrs, n, params, ctxs, chunk_out);
            for (int i = 0; i < n; ++i)
                out[static_cast<size_t>(base + i)] = std::move(chunk_out[static_cast<size_t>(i)]);
        }
#endif
        return out;
    }

    // Beam path (or AF_SCAN_BATCH=0 fallback): ordinary per-query loop, one SearchContext
    // per OpenMP worker thread, identical structure/scheduling to the existing python/C SDK
    // bindings' manual loops (arcflare_binding.cpp, arcflare_c.cpp).
    if (!has_multi_tier_)
        throw std::runtime_error("search: call buildIndex() first");
    std::shared_lock<std::shared_mutex> batch_lock;
    if (graph_) batch_lock = std::shared_lock<std::shared_mutex>(graph_->mutex());
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
    {
        SearchContextGuard ctx_guard(*ctx_pool_);
        #pragma omp for schedule(dynamic, 32)
        for (int qi = 0; qi < nq; ++qi)
            out[static_cast<size_t>(qi)] = searchImpl(queries[static_cast<size_t>(qi)], params, *ctx_guard, false);
    }
#else
    SearchContextGuard ctx_guard(*ctx_pool_);
    for (int qi = 0; qi < nq; ++qi)
        out[static_cast<size_t>(qi)] = searchImpl(queries[static_cast<size_t>(qi)], params, *ctx_guard, false);
#endif
    return out;
}

void ArcFlareIndex::searchBatchFlat(
    const float* queries, int nq, int dim,
    const SearchParameters& params, int n_threads,
    uint32_t* out_ids, float* out_dists) const
{
    if (nq <= 0 || params.k <= 0) return;
    if (!has_multi_tier_)
        throw std::runtime_error("searchBatchFlat: call buildIndex() first");
    if (dim < prop_.dimension)
        throw std::invalid_argument("searchBatchFlat: query dimension mismatch");

    const int nt = (n_threads > 0) ? n_threads
                 : (prop_.n_search_threads > 0) ? prop_.n_search_threads
                 : omp_get_max_threads();
    const int k_out = params.k;

    const bool has_rpq_codes = has_routing_pq_ && !routing_pq_codes_.empty() && !routing_pq_codebook_.empty();
    const bool scan_mode = params.scan_reorder > 0 && has_rpq_codes && !raw_flat_.empty();
    if (scan_mode && searchConfig().scan_batch != 0) {
        static const int env_chunk = []() -> int {
            const char* s = getenv("AF_SCAN_CHUNK");
            return s ? atoi(s) : 0;
        }();
        static const int env_global = []() -> int {
            const char* s = getenv("AF_SCAN_GLOBAL");
            return s ? atoi(s) : -1;
        }();
        const bool use_global = (env_global >= 0) ? (env_global != 0) : (params.n_probe > 0);
#if defined(__AVX2__) && defined(_OPENMP)
        if (use_global && env_chunk <= 0 && nt >= 4 && nq >= 256) {
            searchScanTierBatchGlobalFlat(queries, nq, dim, params, nt, out_ids, out_dists);
            return;
        }
#endif
        std::vector<std::vector<float>> vqs(static_cast<size_t>(nq));
        for (int qi = 0; qi < nq; ++qi)
            vqs[static_cast<size_t>(qi)].assign(queries + static_cast<size_t>(qi) * dim,
                                                queries + static_cast<size_t>(qi + 1) * dim);
        auto bres = searchBatch(vqs, params, nt);
        for (int qi = 0; qi < nq; ++qi) {
            const auto& r = bres[static_cast<size_t>(qi)];
            uint32_t* dst_i = out_ids   + static_cast<size_t>(qi) * k_out;
            float*    dst_d = out_dists + static_cast<size_t>(qi) * k_out;
            const int got = std::min(k_out, static_cast<int>(r.size()));
            for (int i = 0; i < got; ++i) {
                dst_i[i] = r[i].id;
                dst_d[i] = r[i].distance;
            }
            for (int i = got; i < k_out; ++i) {
                dst_i[i] = UINT32_MAX;
                dst_d[i] = std::numeric_limits<float>::max();
            }
        }
        return;
    }

    std::shared_lock<std::shared_mutex> batch_lock;
    if (graph_) batch_lock = std::shared_lock<std::shared_mutex>(graph_->mutex());
    static const bool env_coloc_on = []() -> bool {
        const char* s = std::getenv("AF_SQ4U_COLOC");
        return s && std::strcmp(s, "1") == 0;
    }();
    if (params.sq4u && params.hnsw_seed && hasSQ4U()) {
        if (sq4u_stride_ <= 32 || env_coloc_on) ensureSq4uNbrBlocks();
        ensureUpperSq4uCodes();
    }
    const bool can_preproj_sq4u = params.sq4u && params.hnsw_seed &&
                                  (params.beam_mode == BeamMode::SQ4) && hasSQ4U() &&
                                  has_sq4u_proj_ && sq4u_dim_ > 0 && !is_angular_ &&
                                  params.finger_gate_factor < 0.f && params.beam_rpq_filter_k == 0 &&
                                  (d_eff_ >= 128 && hasRoutingPQ());
    if (can_preproj_sq4u)
        ensureSq4uProjI8();
    if (!is_angular_ && !is_inner_product_ && !raw_flat_.empty()) {
        ensureRawU8();
        if (prop_.dimension >= 256 && !params.implicit_rerank)
            ensureRawVarSorted();
    }
    if (params.perdim_sq8 && is_angular_ && !is_inner_product_ && !raw_flat_.empty()) {
        ensureRawPerDimU8();
        ensurePdsq8NbrBlocks();
        if (params.hnsw_seed && hasHnswUpper())
            ensureUpperPdsq8Codes();
    }

    static const int env_interleave = []() -> int {
        const char* s = std::getenv("AF_BATCH_INTERLEAVE");
        if (!s) return -1;
        const int v = std::atoi(s);
        return (v == 0 || v == 2 || v == 4) ? v : -1;
    }();
    const size_t N_graph = graph_ ? graph_->size() : 0;
    const int interleave_g = (env_interleave >= 0) ? env_interleave
                           : (N_graph >= 500000 ? 2 : 4);
    const bool interleave_common =
        (interleave_g > 0) && (nq >= interleave_g) &&
        graph_ && N_graph > 0 && params.hnsw_seed && hasHnswUpper() &&
        !is_inner_product_ && hasRoutingPQ() && batch_routing_build &&
        !graph_->hasTombstones() && !graph_->hasAnyOverflow() &&
        !params.implicit_rerank && params.beam_rpq_filter_k == 0 &&
        params.beam_rpq_gate_margin < 0.0f && params.finger_gate_factor < 0.0f &&
        params.fp16_early_exit_factor < 0.0f && params.term_eps_fp16 < 0.0f &&
        params.adaptive_ef_threshold < 0.0f && params.rerank_sq8 <= 0 &&
        params.angular_expand_n == 0 && params.rerank_factor >= 0 &&
        params.nbr_chunk <= 0 && params.max_visits <= 0;

    if (interleave_common && params.sq4u && sq4_routing_build && hasSQ4() && hasSQ8() &&
        params.beam_mode == BeamMode::SQ4 && hasSQ4U() &&
        (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 || sq4u_stride_ == 128)) {
        const bool coloc_ok = (sq4u_stride_ <= 32 || env_coloc_on) &&
            !sq4u_nbr_blocks_.empty() &&
            sq4u_nbr_blocks_.size() == graph_->edgeCount() * static_cast<size_t>(sq4u_stride_);
        if (coloc_ok || sq4u_rec_.size() >= N_graph * static_cast<size_t>(sq4u_stride_)) {
            static const int env_sq4u_ip_b = []() -> int {
                const char* s = std::getenv("AF_SQ4U_IP");
                return s ? std::atoi(s) : 0;
            }();
            const bool ip_mode = is_angular_ && (env_sq4u_ip_b != 0);
            auto launch_sq4u = [&](auto g_c, auto coloc_c, auto ip_c) {
                constexpr int GG = decltype(g_c)::value;
                if      (sq4u_stride_ == 16)  runBatchSq4uInterleaved<GG, 16,  coloc_c(), ip_c()>(queries, nq, dim, params, nt, out_ids, out_dists, can_preproj_sq4u);
                else if (sq4u_stride_ == 32)  runBatchSq4uInterleaved<GG, 32,  coloc_c(), ip_c()>(queries, nq, dim, params, nt, out_ids, out_dists, can_preproj_sq4u);
                else if (sq4u_stride_ == 64)  runBatchSq4uInterleaved<GG, 64,  coloc_c(), ip_c()>(queries, nq, dim, params, nt, out_ids, out_dists, can_preproj_sq4u);
                else                          runBatchSq4uInterleaved<GG, 128, coloc_c(), ip_c()>(queries, nq, dim, params, nt, out_ids, out_dists, can_preproj_sq4u);
            };
            auto dispatch_g = [&](auto coloc_c, auto ip_c) {
                if (interleave_g == 2) launch_sq4u(std::integral_constant<int, 2>{}, coloc_c, ip_c);
                else                   launch_sq4u(std::integral_constant<int, 4>{}, coloc_c, ip_c);
            };
            if (coloc_ok) {
                if (ip_mode) dispatch_g(std::true_type{},  std::true_type{});
                else         dispatch_g(std::true_type{},  std::false_type{});
            } else {
                if (ip_mode) dispatch_g(std::false_type{}, std::true_type{});
                else         dispatch_g(std::false_type{}, std::false_type{});
            }
            return;
        }
    }

    static const int env_pdsq8_interleave = []() -> int {
        const char* s = std::getenv("AF_PDSQ8_INTERLEAVE");
        return s ? std::atoi(s) : -1;
    }();
    static const int env_pdsq8_g = []() -> int {
        const char* s = std::getenv("AF_PDSQ8_G");
        if (!s) return 0;
        const int v = std::atoi(s);
        return (v == 2 || v == 4) ? v : 0;
    }();
    if (interleave_common && params.perdim_sq8 && fp16_beam_build && !raw_flat_.empty() &&
        params.beam_mode == BeamMode::FP16 && is_angular_ && params.term_eps < 0.0f &&
        !raw_pdsq8_codes_.empty() && raw_pdsq8_dmain_ > 0 &&
        (raw_pdsq8_dmain_ % 64 == 0) && raw_pdsq8_dmain_ <= 256 &&
        raw_pdsq8_codes_.size() >= N_graph * static_cast<size_t>(raw_pdsq8_dmain_)) {
        if (env_pdsq8_interleave == 1 ||
            (env_pdsq8_interleave < 0 && raw_pdsq8_codes_.size() > (32ULL << 20))) {
            const int pd_g = (env_pdsq8_g > 0) ? env_pdsq8_g : interleave_g;
            if (pd_g == 2)
                runBatchPdsq8Interleaved<2>(queries, nq, dim, params, nt, out_ids, out_dists);
            else
                runBatchPdsq8Interleaved<4>(queries, nq, dim, params, nt, out_ids, out_dists);
            return;
        }
        static const int env_pdsq8_direct = []() -> int {
            const char* s = std::getenv("AF_PDSQ8_DIRECT");
            return s ? std::atoi(s) : 1;
        }();
        if (env_pdsq8_direct != 0) {
            runBatchPdsq8Direct(queries, nq, dim, params, nt, out_ids, out_dists);
            return;
        }
    }

    constexpr int kProjTile = 16;
    const int n_tiles = (nq + kProjTile - 1) / kProjTile;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
    {
        SearchContext ctx;
        std::vector<float> preproj_tile;
        if (can_preproj_sq4u)
            preproj_tile.resize(static_cast<size_t>(kProjTile) * sq4u_dim_);
        #pragma omp for schedule(dynamic, 1)
        for (int ti = 0; ti < n_tiles; ++ti) {
            const int q0 = ti * kProjTile;
            const int b  = std::min(kProjTile, nq - q0);
            if (can_preproj_sq4u)
                sq4uProjectQueryBatch(queries + static_cast<size_t>(q0) * dim, b, dim, preproj_tile.data());
            for (int bi = 0; bi < b; ++bi) {
                const int qi = q0 + bi;
                const float* pre = can_preproj_sq4u
                    ? (preproj_tile.data() + static_cast<size_t>(bi) * sq4u_dim_)
                    : nullptr;
                searchImplFlat(queries + static_cast<size_t>(qi) * dim, dim, params, ctx, false,
                               out_ids + static_cast<size_t>(qi) * k_out,
                               out_dists + static_cast<size_t>(qi) * k_out,
                               pre);
            }
        }
    }
#else
    SearchContext ctx;
    std::vector<float> preproj_tile;
    if (can_preproj_sq4u)
        preproj_tile.resize(static_cast<size_t>(kProjTile) * sq4u_dim_);
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int q0 = ti * kProjTile;
        const int b  = std::min(kProjTile, nq - q0);
        if (can_preproj_sq4u)
            sq4uProjectQueryBatch(queries + static_cast<size_t>(q0) * dim, b, dim, preproj_tile.data());
        for (int bi = 0; bi < b; ++bi) {
            const int qi = q0 + bi;
            const float* pre = can_preproj_sq4u
                ? (preproj_tile.data() + static_cast<size_t>(bi) * sq4u_dim_)
                : nullptr;
            searchImplFlat(queries + static_cast<size_t>(qi) * dim, dim, params, ctx, false,
                           out_ids + static_cast<size_t>(qi) * k_out,
                           out_dists + static_cast<size_t>(qi) * k_out,
                           pre);
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// insert
//
// Online insertion flow:
//   1. Encode the vector into 2-plane sign bits (SignQuantizer::encode).
//   2. Acquire exclusive write lock on the graph mutex.
//   3. Allocate a new graph node (SoAGraph::addNode) — assigns new_id.
//   4. Append fp16-encoded vector to raw_flat_.
//      Angular/Cosine metrics: L2-normalize the stored fp16 copy so that
//      dot-product rerank and exact distance comparisons are consistent.
//   5. Finalise the CSR neighbour list to include the new node.
//   6. Use BeamSearcher::route() to find up to max_edges candidate neighbours.
//   7. Score candidates with signDist and sort ascending.
//   8. Prune with AlphaRNGPruner (α-RNG occlusion pruning) to bound out-degree
//      while preserving graph navigability.
//   9. Commit pruned neighbour list with SoAGraph::setNeighbors.
// ---------------------------------------------------------------------------
// id_to_external_ is created by reorderForLocality() and must then cover every node
// (empty == identity). Nodes added later get their own internal id as external id, so every
// path that appends nodes extends the map here, whether or not the index is multi-tier.
static void extendExternalIdentity(std::vector<uint32_t>& ext, size_t n_nodes) {
    if (ext.empty()) return;
    for (size_t i = ext.size(); i < n_nodes; ++i) ext.push_back(static_cast<uint32_t>(i));
}

uint32_t ArcFlareIndex::insert(const std::vector<float>& vec) {
    if (static_cast<int>(vec.size()) < prop_.dimension)
        throw std::invalid_argument("ArcFlareIndex::insert: vector dimension mismatch");
    const int D = prop_.dimension;
    const int words = (D + 63) / 64;

    // Step 1: 2-plane sign encoding for graph routing.
    // Allocate ceil(D/64)*2 words so encode() can safely write all dim_ bits.
    const int bq_words_i = (D + 63) / 64;
    std::vector<uint64_t> bq_buf(static_cast<size_t>(bq_words_i) * 2, 0u);
    bq_.encode(vec.data(), bq_buf.data());

    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    uint32_t new_id = graph_->addNode(bq_buf.data());

    // Geometric growth: an exact-fit reserve(size+D) caps capacity at size+D,
    // forcing a full O(N) realloc+copy of raw_flat_ (~256MB at 1M×D128) on
    // EVERY subsequent insert. Let capacity grow by 1.5x instead.
    if (raw_flat_.capacity() < raw_flat_.size() + static_cast<size_t>(D))
        raw_flat_.reserve(std::max(raw_flat_.size() + static_cast<size_t>(D),
                                   raw_flat_.size() + raw_flat_.size() / 2));
    for (int j = 0; j < D; ++j)
        raw_flat_.push_back(float_to_fp16(vec[j]));
    resetRawVarSorted();
    resetRawU8();
    if (prop_.metric == ArcFlare::MetricType::Angular ||
        prop_.metric == ArcFlare::MetricType::Cosine) {
        uint16_t* h = raw_flat_.data() + static_cast<size_t>(new_id) * D;
        float norm_sq = 0.0f;
        for (int j = 0; j < D; ++j) {
            float f = fp16_to_float(h[j]);
            norm_sq += f * f;
        }
        if (norm_sq > 0.0f) {
            float inv_norm = 1.0f / std::sqrt(norm_sq);
            for (int j = 0; j < D; ++j)
                h[j] = float_to_fp16(fp16_to_float(h[j]) * inv_norm);
        }
    }

    if (graph_->size() > 1) {
        graph_->finalizeCSR();

        // Populate entry_points_ on first use so route() has valid seeds.
        // insert() is called one-by-one; unlike insertBatch(), it never refreshed
        // entry_points_, leaving it empty and making all route() calls return nothing.
        if (entry_points_.empty())
            entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);

        auto cand_ids = searcher_.route(bq_buf.data(),
            std::min(prop_.max_edges, static_cast<int>(graph_->size()) - 1),
            *graph_, entry_points_);

        std::vector<std::pair<uint32_t, float>> candidates;
        candidates.reserve(cand_ids.size());
        for (uint32_t cid : cand_ids) {
            if (cid == new_id) continue;
            float d = signDist(graph_->getNodeSign(new_id), graph_->getNodeSign(cid), words, D);
            candidates.push_back({cid, d});
        }
        std::sort(candidates.begin(), candidates.end(),
            [](const auto& a, const auto& b) { return a.second < b.second; });

        auto dist_fn = [&](uint32_t v, uint32_t u) -> float {
            return signDist(graph_->getNodeSign(v), graph_->getNodeSign(u), words, D);
        };
        auto pruned = pruner_.prune(candidates, bq_.tau(), dist_fn);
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
            for (uint32_t nbr : view)
                graph_->addOverflowEdge(nbr, new_id);
        }

        // Periodically refresh entry_points_ to keep them representative as the
        // graph grows — mirrors insertBatch()'s end-of-phase refresh pattern.
        if (graph_->size() % static_cast<size_t>(std::max(1, prop_.n_entry_points * 4)) == 0)
            entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);
    } else {
        graph_->finalizeCSR();
        // Seed entry_points_ from the very first node so subsequent inserts
        // and searches have a valid traversal start point.
        entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);
    }
    extendExternalIdentity(id_to_external_, graph_->size());
    // Encode multi-tier codes for newly inserted node
    if (has_multi_tier_) {
        encodeNewNodeMultiTier(new_id);
    }

    return new_id;
}

// ---------------------------------------------------------------------------
// insertBatch
// ---------------------------------------------------------------------------
void ArcFlareIndex::insertBatch(const float* flat, int n, int n_threads) {
    if (n <= 0) return;
    const int D     = prop_.dimension;
    const int words = (D + 63) / 64;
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
            std::vector<float> v(flat + static_cast<size_t>(i) * D,
                                 flat + static_cast<size_t>(i + 1) * D);
            insert(v);
        }
        flat += static_cast<size_t>(BOOT) * D;
        n    -= BOOT;
        if (n <= 0) return;
    }

    // Phase 1: encode all vectors in parallel (no lock, embarrassingly parallel).
    // SignQuantizer::encode() uses thread_local scratch so this is safe.
    std::vector<std::vector<uint64_t>> bq_bufs(n);
#ifdef _OPENMP
    #pragma omp parallel for num_threads(n_threads) schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        bq_bufs[i].resize(static_cast<size_t>(bq_words) * 2, 0u);
        bq_.encode(flat + static_cast<size_t>(i) * D, bq_bufs[i].data());
    }

    // Phase 2: allocate node IDs and fp16 store (exclusive lock, brief).
    uint32_t base_id;
    {
        std::unique_lock<std::shared_mutex> lock(graph_->mutex());
        base_id = static_cast<uint32_t>(graph_->size());
        // Geometric growth (see insert()): avoid exact-fit capacity that would
        // force an O(N) realloc on the next insert call.
        if (raw_flat_.capacity() < raw_flat_.size() + static_cast<size_t>(n) * D)
            raw_flat_.reserve(std::max(raw_flat_.size() + static_cast<size_t>(n) * D,
                                       raw_flat_.size() + raw_flat_.size() / 2));
        for (int i = 0; i < n; ++i) {
            graph_->addNode(bq_bufs[i].data());
            const float* v = flat + static_cast<size_t>(i) * D;
            if (prop_.metric == ArcFlare::MetricType::Angular ||
                prop_.metric == ArcFlare::MetricType::Cosine) {
                float ns = 0.f;
                for (int j = 0; j < D; ++j) ns += v[j] * v[j];
                if (ns < 1e-12f) {
                    // Zero-norm vector: fixHoleTombstones() will tombstone this node
                    // after load(). Store zeros so the tombstone scan detects it.
                    for (int j = 0; j < D; ++j) raw_flat_.push_back(0u);
                } else {
                    float inv = 1.f / std::sqrt(ns);
                    for (int j = 0; j < D; ++j)
                        raw_flat_.push_back(float_to_fp16(v[j] * inv));
                }
            } else {
                for (int j = 0; j < D; ++j)
                    raw_flat_.push_back(float_to_fp16(v[j]));
            }
            // Same as insert(): encode the new node into the multi-tier stores. Must run
            // per node, right after its raw_flat_ row: encodeNewNodeMultiTier's Step 11
            // invariant requires raw_flat_.size() == (new_id+1)*D at call time.
            if (has_multi_tier_)
                encodeNewNodeMultiTier(base_id + static_cast<uint32_t>(i));
        }
        extendExternalIdentity(id_to_external_, graph_->size());
        graph_->finalizeCSR();
        if (entry_points_.empty() && graph_->size() > 0)
            entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);
        else if (base_id > 0 && base_id % 65536 < static_cast<uint32_t>(n))
            entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);
    }

    if (base_id == 0 && n <= 1) return;  // first node has no neighbors
    if (prop_.max_edges <= 0) return;    // vector-only ingest (for HNSW graft or ScanTier-only)

    // Phase 3: parallel beam search, one per new node (shared lock).
    // std::shared_mutex allows multiple concurrent readers; all OMP threads run
    // their route() calls simultaneously while holding only a shared lock.
    std::vector<std::vector<uint32_t>> new_adj(n);
#ifdef _OPENMP
    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 32)
#endif
    for (int i = 0; i < n; ++i) {
        uint32_t new_id = base_id + static_cast<uint32_t>(i);
        if (new_id == 0) continue;  // very first node ever has no neighbors

        std::shared_lock<std::shared_mutex> lock(graph_->mutex());

        // Limit k to existing nodes (0..base_id-1); batch-mates lack edges.
        int k = std::min(prop_.max_edges * 2,
                         static_cast<int>(std::max<uint32_t>(1u, base_id)));
        auto cand_ids = searcher_.route(bq_bufs[i].data(), k,
                                        *graph_, entry_points_);

        std::vector<std::pair<uint32_t, float>> cands;
        cands.reserve(cand_ids.size());
        for (uint32_t cid : cand_ids) {
            if (cid == new_id || cid >= base_id) continue;  // skip self + batch-mates
            float d = signDist(bq_bufs[i].data(),
                               graph_->getNodeSign(cid), words, D);
            cands.push_back({cid, d});
        }
        std::sort(cands.begin(), cands.end(),
            [](const auto& a, const auto& b) { return a.second < b.second; });

        auto dist_fn = [&](uint32_t v, uint32_t u) -> float {
            return signDist(graph_->getNodeSign(v), graph_->getNodeSign(u), words, D);
        };
        {
            auto pruned = pruner_.prune(cands, bq_.tau(), dist_fn);
            if (static_cast<int>(pruned.size()) > prop_.max_edges)
                pruned.resize(static_cast<size_t>(prop_.max_edges));
            new_adj[i] = std::move(pruned);
        }
    }

    // Phase 4: commit new edges + backlinks (exclusive lock).
    // appendBatchEdges adds forward edges (new→existing). Each forward edge also gets a
    // backlink (existing→new) via addOverflowEdge() — O(1) push_back, same as insert() — so
    // new nodes have in-degree > 0 and are reachable. Do NOT use addBacklinksForBatch():
    // it rebuilds the full N-node adjacency on every batch (O(N) per call). Overflow edges
    // are folded into the CSR by consolidateOverflow() (buildMultiTier/rebuild/save).
    {
        std::unique_lock<std::shared_mutex> lock(graph_->mutex());
        graph_->appendBatchEdges(base_id, new_adj);
        for (int i = 0; i < n; ++i)
            for (uint32_t nbr : new_adj[i])
                graph_->addOverflowEdge(nbr, base_id + static_cast<uint32_t>(i));
        if (hasSQ4U()) {
            sq4u_nbr_once_ = std::make_unique<std::once_flag>();
            sq4u_nbr_blocks_.clear();
            upper_sq4u_once_ = std::make_unique<std::once_flag>();
            upper_sq4u_codes_.clear();
        }
        resetRawVarSorted();
        resetRawU8();
        entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);
    }
}

// ---------------------------------------------------------------------------
// remove
// ---------------------------------------------------------------------------
void ArcFlareIndex::remove(uint32_t id) {
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    graph_->removeNode(id);
}

// ---------------------------------------------------------------------------
// AF_INDEX_PER_NODE_STORES — the SINGLE registry of ArcFlareIndex per-node optional
// stores (everything except raw_flat_, which is structural and handled explicitly).
// Row = X(active_flag, container, stride_in_elems, name).
//
// This is the ONE place to register a new per-node store. The same list drives ALL
// structural mutation paths, so a store can never be maintained on one path but not
// the other — the exact defect that recurred as task #4 (vrec_flat_), task #6
// (sq4/sq2 on insert) and task #3 (sq4/sq2/rabitq_x0 on rebuild):
//   * encodeNewNodeMultiTier (Step 11): asserts active => size == (new_id+1)*stride.
//   * rebuild(): compacts the store (compact_codes no-ops on an empty store).
//   * reorderForLocality(): permutes the store (permute_rows no-ops on an empty store).
// Adding a store = ONE row here, plus its store-specific growth in
// encodeNewNodeMultiTier and its allocation in buildMultiTier/load. A forgotten
// growth then aborts in the insert tests; a forgotten compaction is impossible (the
// compaction loop is generated from this list) and testRebuildCompaction guards it.
//
// stride notes: routing_pq_codes_ uses routingPQM() (legacy indices may store
// routing_pq_m_==0 meaning "inherit m_pq_"); every stride is > 0 when its flag holds.
// ---------------------------------------------------------------------------
#define AF_INDEX_PER_NODE_STORES(X)                                                       \
    X(has_routing_pq_,             routing_pq_codes_,   (size_t)routingPQM(),  "routing_pq_codes_")   \
    X(has_routing_pq_,             routing_pq_norm_sq_, (size_t)1,             "routing_pq_norm_sq_") \
    X(has_sq8_,                    sq8_codes_,          (size_t)sq8_dim_align_,"sq8_codes_")          \
    X(has_sq8_,                    sq8_max_,            (size_t)1,             "sq8_max_")            \
    X(has_sq8_,                    sq8_norm_,           (size_t)1,             "sq8_norm_")           \
    X(has_global_pq_,              global_codes_,       (size_t)m_pq_,         "global_codes_")       \
    X(has_global_pq_,              global_pq_norm_sq_,  (size_t)1,             "global_pq_norm_sq_")  \
    X(has_soar_,                   secondary_cid_,      (size_t)1,             "secondary_cid_")      \
    X(has_global_sign_,            global_sign_codes_,  (size_t)bq_stride_,    "global_sign_codes_")  \
    X(!id_to_external_.empty(),    id_to_external_,     (size_t)1,             "id_to_external_")     \
    X(has_sq4_ && sq4_stride_ > 0, sq4_rec_,            sq4_rstride_,          "sq4_rec_")            \
    X(has_sq4u_ && sq4u_stride_ > 0, sq4u_rec_,         (size_t)sq4u_stride_,  "sq4u_rec_")           \
    X(has_sq2_ && sq2_stride_ > 0, sq2_codes_,          (size_t)sq2_stride_,   "sq2_codes_")          \
    X(has_sq2_ && sq2_stride_ > 0, sq2_meta_,           (size_t)1,             "sq2_meta_")           \
    X(has_rabitq_x0_,              rabitq_x0_,          (size_t)1,             "rabitq_x0_")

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

    const size_t N = graph_->size();
    const int D = prop_.dimension;
    // Step 1: Build old→new contiguous ID mapping; skip tombstoned nodes.
    std::vector<uint32_t> old_to_new(N, static_cast<uint32_t>(-1));
    uint32_t next_id = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i) {
        if (!graph_->isTombstone(i)) old_to_new[i] = next_id++;
    }
    hnsw_upper_.remap(old_to_new, next_id);   // B1: drop compacted-away nodes, re-key survivors
    upper_sq4u_once_ = std::make_unique<std::once_flag>();
    upper_sq4u_codes_.clear();
    upper_pdsq8_once_ = std::make_unique<std::once_flag>();
    upper_pdsq8_codes_.clear();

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

    // Compact per-node code arrays using old_to_new mapping
    auto compact_codes = [&](auto& vec, size_t stride) {
        if (vec.empty()) return;
        using T = typename std::decay_t<decltype(vec)>::value_type;
        std::decay_t<decltype(vec)> new_vec((size_t)next_id * stride);
        for (uint32_t i = 0; i < (uint32_t)N; ++i) {
            if (old_to_new[i] == static_cast<uint32_t>(-1)) continue;
            std::memcpy(&new_vec[(size_t)old_to_new[i] * stride],
                        &vec[(size_t)i * stride], stride * sizeof(T));
        }
        vec.swap(new_vec);
    };

    // Compact EVERY per-node store from the single registry (raw_flat_ handled above).
    // Driving the loop from AF_INDEX_PER_NODE_STORES makes it structurally impossible to
    // forget a registered store here — this closes the task #3 gap where sq4_codes_/
    // sq4_meta_/sq2_codes_/sq2_meta_/rabitq_x0_ were silently left un-compacted (same
    // root-cause family as task #4/#6). compact_codes() no-ops on an empty store.
#define AF_COMPACT(active, cont, stride, name) if (active) compact_codes(cont, (stride));
    AF_INDEX_PER_NODE_STORES(AF_COMPACT)
#undef AF_COMPACT

    graph_->rebuild();

    // Rebuild RoutingPQ contiguous store post-compaction
    if (has_routing_pq_ && !routing_pq_codes_.empty()) {
        graph_->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(), 
                              routing_pq_norm_sq_.data());
    }

    // Invalidate lazy cluster cache after structural changes
    invalidateClusterTables();

    int n_ep = std::min(prop_.n_entry_points, static_cast<int>(graph_->size()));
    entry_points_ = selectEntryPoints(*graph_, n_ep);
}

// ---------------------------------------------------------------------------
// encodeNewNodeMultiTier
//
// Encode a newly inserted node into multi-tier code structures.
// Called from insert() when has_multi_tier_ is true.
// ---------------------------------------------------------------------------
void ArcFlareIndex::encodeNewNodeMultiTier(uint32_t new_id) {
    // Precondition check
    if (!has_multi_tier_ || new_id >= graph_->size() || srht_ == nullptr || 
        kmeans_ == nullptr) {
        return;
    }

    const int D = prop_.dimension;
    const size_t idx = (size_t)new_id;

    // Step 1: Decode and rotate
    std::vector<float> tmp(d_eff_, 0.f);
    const uint16_t* h = raw_flat_.data() + idx * D;
    for (int d = 0; d < D; ++d) tmp[d] = fp16_to_float(h[d]);
    
    std::vector<float> xrot(d_eff_);
    srht_->apply(tmp.data(), xrot.data());

    // Step 2: KMeans assignment
    uint32_t cid = kmeans_->nearest_public(xrot.data());
    
    // Step 3: Compute residual and norms
    std::vector<float> res(d_eff_);
    kmeans_->get_residual(xrot.data(), cid, res.data());
    
    float res_nsq = 0.f;
    for (int d = 0; d < d_eff_; ++d) res_nsq += res[d] * res[d];
    
    float xrot_nsq = 0.f;
    for (int d = 0; d < d_eff_; ++d) xrot_nsq += xrot[d] * xrot[d];

    // Step 4: Extend per-node code arrays
    if (has_routing_pq_) {
        // Use routingPQM() (NOT the raw routing_pq_m_) as the stride: a legacy index
        // loaded from a meta_version<4 save leaves routing_pq_m_==0 ("inherit m_pq_"),
        // and the store/scan/rebuild all key off routingPQM()'s m_pq_ fallback. Keying
        // growth off the raw field would (a) size the store with the wrong stride and
        // (b) below, divide by zero. This is the last routing_pq_m_/routingPQM() stride
        // mismatch in this function (same family as task #3's store-stride bugs).
        size_t needed_rpq = (idx + 1) * static_cast<size_t>(routingPQM());
        if (routing_pq_codes_.size() < needed_rpq) {
            routing_pq_codes_.resize(needed_rpq, uint8_t(0));
        }
        if (routing_pq_norm_sq_.size() <= idx) {
            routing_pq_norm_sq_.resize(idx + 1, 0.f);
        }
    }

    if (has_sq8_) {
        size_t needed_sq8 = (idx + 1) * sq8_dim_align_;
        if (sq8_codes_.size() < needed_sq8) {
            sq8_codes_.resize(needed_sq8, int8_t(0));
        }
        if (sq8_max_.size() <= idx) {
            sq8_max_.resize(idx + 1, 0.f);
        }
        if (sq8_norm_.size() <= idx) {
            sq8_norm_.resize(idx + 1, 0.f);
        }
    }

    if (has_global_pq_) {
        size_t needed_gpq = (idx + 1) * m_pq_;
        if (global_codes_.size() < needed_gpq) {
            global_codes_.resize(needed_gpq, uint8_t(0));
        }
        if (global_pq_norm_sq_.size() <= idx) {
            global_pq_norm_sq_.resize(idx + 1, 0.f);
        }
    }

    if (has_soar_ && secondary_cid_.size() <= idx) {
        secondary_cid_.resize(idx + 1, UINT32_MAX);
    }

    if (has_global_sign_) {
        size_t needed_gs = (idx + 1) * bq_stride_;
        if (global_sign_codes_.size() < needed_gs) {
            global_sign_codes_.resize(needed_gs, uint8_t(0));
        }
    }

    if (!id_to_external_.empty() && id_to_external_.size() <= idx) {
        id_to_external_.resize(idx + 1);
        id_to_external_[idx] = new_id;
    }

    // Step 5: Encode RoutingPQ codes (K=16)
    if (has_routing_pq_) {
        float rpq_nsq = 0.f;
        const int rpq_m = routingPQM();
        const int D_sub_rpq = routingPQDSub();
        const float* rpq_src = xrot.data();
        std::vector<float> raw_rpq_buf;
        if (rpq_raw_space_) {
            const int rpq_dim = rpq_m * D_sub_rpq;
            raw_rpq_buf.assign(static_cast<size_t>(rpq_dim), 0.f);
            for (int d = 0; d < std::min(D, rpq_dim); ++d) raw_rpq_buf[d] = tmp[d];
            if (rpq_residual_ && !rpq_raw_centroids_.empty() &&
                static_cast<size_t>(cid + 1) * rpq_dim <= rpq_raw_centroids_.size()) {
                const float* cc = rpq_raw_centroids_.data() + static_cast<size_t>(cid) * rpq_dim;
                for (int d = 0; d < rpq_dim; ++d) raw_rpq_buf[d] -= cc[d];
            }
            rpq_src = raw_rpq_buf.data();
        }
        for (int s = 0; s < rpq_m; ++s) {
            const float* sv = rpq_src + (size_t)s * D_sub_rpq;
            const float* cb = routing_pq_codebook_.data() +
                             (size_t)s * ROUTING_PQ_K * D_sub_rpq;
            float recon_nsq = 0.f;
            routing_pq_codes_[idx * rpq_m + s] =
                gpq4_encode_sub(sv, cb, D_sub_rpq, recon_nsq);
            rpq_nsq += recon_nsq;
        }
        routing_pq_norm_sq_[idx] = rpq_nsq;
    }

    // Step 6: Encode SQ8 codes
    if (has_sq8_) {
#ifdef AF_LVQ
        static constexpr bool lvq_build = true;
#else
        static constexpr bool lvq_build = false;
#endif
        if (lvq_build) {
            sq8_norm_[idx] = res_nsq;
            sq8_max_[idx] = sq8_encode_sym(res.data(), 
                                          sq8_codes_.data() + idx * sq8_dim_align_,
                                          d_eff_);
        } else {
            sq8_norm_[idx] = xrot_nsq;
            sq8_max_[idx] = sq8_encode_sym(xrot.data(), 
                                          sq8_codes_.data() + idx * sq8_dim_align_,
                                          d_eff_);
        }
    }

    // Step 6b: Encode SQ4 / SQ2 codes (task #6). buildMultiTier sizes sq4_codes_/sq2_codes_ to N
    // and never grows them per-insert; without this an insert() after buildMultiTier() leaves the
    // new node's SQ4/SQ2 slot missing, and any later SQ4/SQ2 beam scan or reorderForLocality
    // permute reads/writes out of bounds (heap corruption). Mirrors the sq8 resize+encode above,
    // gated on the compile-time-optional stores. Encoded from xrot (same source as buildMultiTier).
    // NOTE: these stores exist only in AF_SQ4=ON / AF_SQ2=ON builds, so this path is exercised
    // solely by those build configs (the verification-matrix hole that hid this until now).
    if (has_sq4_ && sq4_stride_ > 0) {
        const size_t needed = (idx + 1) * sq4_rstride_;
        if (sq4_rec_.size() < needed) sq4_rec_.resize(needed, uint8_t(0));
        auto [mn, rng, sum_sq] = sq4_encode_asym(xrot.data(), sq4CodesAt((uint32_t)idx), d_eff_);
        SQ4Meta& sm = sq4MetaAt((uint32_t)idx);
        sm.min = mn; sm.max = rng; sm.norm = sum_sq; sm.inv15 = rng / 15.f;
    }
    if (has_sq4u_ && sq4u_stride_ > 0) {   // SQ4U: same learned codebook; out-of-box values clamp (drift: see Sq4u.hpp)
        const size_t needed = (idx + 1) * (size_t)sq4u_stride_;
        if (sq4u_rec_.size() < needed) sq4u_rec_.resize(needed, uint8_t(0));
        sq4u::Codebook cb; cb.step = sq4u_step_; cb.lo = sq4u_lo_;
        if (has_sq4u_proj_ && sq4u_dim_ > 0 && sq4u_proj_mat_.size() == static_cast<size_t>(sq4u_dim_) * D) {
            std::vector<float> proj(static_cast<size_t>(sq4u_dim_));
            sq4uProjectQuery(tmp.data(), proj.data());
            sq4u::encode(proj.data(), cb, sq4u_rec_.data() + idx * (size_t)sq4u_stride_, sq4u_stride_);
        } else {
            sq4u::encode(xrot.data(), cb, sq4u_rec_.data() + idx * (size_t)sq4u_stride_, sq4u_stride_);
        }
    }
    if (has_sq2_ && sq2_stride_ > 0) {
        const size_t needed = (idx + 1) * static_cast<size_t>(sq2_stride_);
        if (sq2_codes_.size() < needed) sq2_codes_.resize(needed, uint8_t(0));
        if (sq2_meta_.size() <= idx)    sq2_meta_.resize(idx + 1, {0.f, 0.f, 0.f, 0.f});
        auto [mn2, rng2, sum_sq2] = sq2_encode_asym(xrot.data(),
                                                    sq2_codes_.data() + idx * sq2_stride_, d_eff_);
        sq2_meta_[idx] = {mn2, rng2, sum_sq2, rng2 / 3.f};
    }

    // Step 7: Encode global sign codes
    if (has_global_sign_) {
        uint8_t* gs = global_sign_codes_.data() + idx * bq_stride_;
        std::fill(gs, gs + tier1_n_, uint8_t(0));
        for (int b = 0; b < d_eff_; ++b) {
            if (xrot[b] > 0.f) gs[b >> 3] |= (uint8_t)(1u << (b & 7));
        }
        uint16_t nfp16 = float_to_fp16(std::sqrt(xrot_nsq));
        std::memcpy(gs + tier1_n_, &nfp16, 2);
    }

    // Step 8: Encode secondary CID for SOAR
    if (has_soar_ && !secondary_cid_.empty()) {
        secondary_cid_[idx] = kmeans_->nearest_public_except(res.data(), cid);
    }

    // Step 9: Update VectorRecord if present
    if (graph_->hasVrecords()) {
        auto rec = graph_->getRecordMutView(new_id);
        rec.set_centroid_id(cid);
    }

    // Step 9.5: B3 Phase 1 — extend the per-vector RaBitQ x_over_x0 sidecar so dynamic inserts
    // keep the unbiased estimator (build parity). `res` is the SAME residual the tier-1 sign
    // code encodes; the closed form matches buildMultiTier. Removed nodes are tombstoned and
    // never queried, so their stale entry is harmless. Absent sidecar ⇒ constant fallback.
    if (has_rabitq_x0_) {
        if (rabitq_x0_.size() <= idx) rabitq_x0_.resize(idx + 1, 0.f);
        // fp16 round-trip to match the saved/reloaded value (see buildMultiTier).
        rabitq_x0_[idx] = fp16_to_float(float_to_fp16(rabitq_x_over_x0(res.data(), d_eff_)));
    }

    // Step 10: Invalidate lazy cluster cache
    invalidateClusterTables();

    // -----------------------------------------------------------------------
    // Step 11: Centralized per-node store invariant (task #4 / task #6 mechanization).
    //
    // Root cause of task #4 (vrec_flat_) and task #6 (sq4_codes_/sq2_codes_): every
    // time a new per-node optional store was added, its growth had to be hand-wired
    // into this insert path, and a missed store silently wrote/read out of bounds
    // (ASan heap-buffer-overflow) — surfacing only under the build flag that enables
    // that store (task #6 hid behind AF_SQ4=ON, untested in the default build). This
    // single checklist is the choke point that structurally kills the whole family:
    // every per-node store grown above must cover new_id exactly.
    //
    //     active  ⇒  container.size() == (new_id + 1) * stride
    //
    // ── TO ADD A NEW PER-NODE STORE: append ONE {active, size, stride, name} row ──
    // below (and grow it above). Do NOT write a bespoke per-store regression test —
    // the existing insert tests (testMultiTierInsert) drive this check on every
    // insert, so a forgotten growth trips here immediately, in every build config.
    //
    // Always-on (NOT gated on NDEBUG) by design: this guards memory corruption, and
    // NDEBUG-gating would leave exactly the stores that escaped test coverage
    // unprotected in release — the very mechanism that produced task #6. The cost is
    // O(#stores) integer comparisons, negligible next to the graph route/prune that
    // dominates insert(). std::abort() on violation: a loud, deterministic failure is
    // strictly preferable to undefined behaviour from a later out-of-bounds access.
    // -----------------------------------------------------------------------
    {
        const size_t n = idx + 1;
        struct StoreInv { bool active; size_t size; size_t stride; const char* name; };
        const StoreInv stores[] = {
            {true, raw_flat_.size(), (size_t)D, "raw_flat_"},   // structural anchor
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
                    "it there and register it in the Step 11 invariant checklist.\n",
                    s.name, s.size, n * s.stride, new_id, s.stride);
                std::abort();
            }
        }
    }
}



// ---------------------------------------------------------------------------
// size
// ---------------------------------------------------------------------------
size_t ArcFlareIndex::size() const {
    return graph_->activeCount();
}

size_t ArcFlareIndex::nodeCount() const {
    return graph_->size();
}

// ---------------------------------------------------------------------------
// save / load
//
// Binary file layout (single-file index, fp16 raw vectors):
//
//   [4 bytes]  kPropMagicFp16  = 0xAE17AE18  — fp16 format sentinel
//   [4 bytes]  prop_size       — sizeof(Property) at write time
//   [prop_size bytes]  prop_   — Property struct (dimension, metric, alpha, ...)
//   [variable] SignQuantizer   — serialized rotation matrix + tau/sigma
//   [variable] SoAGraph        — sign bits array + CSR + VectorRecord flat store
//   [4 bytes]  n_ep            — entry point count
//   [n_ep × 4 bytes]  entry_points_
//   [8 bytes]  n_elems         — raw_flat_ element count (uint16_t)
//   [n_elems × 2 bytes]  raw_flat_  — fp16-encoded vector store
//
// Forward compatibility: if stored prop_size > sizeof(Property), the excess
// bytes are seeked over so older code can read files written by newer versions.
//
// kPropMagicFp16 = 0xAE17AE18: chosen to be unlikely as a valid dimension value
// and to indicate the fp16 raw_flat_ format unambiguously.
// ---------------------------------------------------------------------------
static constexpr uint32_t kPropMagicFp16 = 0xAE17AE18u;

static_assert(sizeof(std::streamsize) >= 8, "ArcFlare index I/O assumes 64-bit streamsize");

void ArcFlareIndex::save(const std::string& path) const {
    std::ofstream os(path, std::ios::binary);
    if (!os) throw std::runtime_error("ArcFlareIndex::save: cannot open " + path);

    const uint32_t prop_size = sizeof(prop_);
    os.write(reinterpret_cast<const char*>(&kPropMagicFp16), 4);
    os.write(reinterpret_cast<const char*>(&prop_size),  4);
    os.write(reinterpret_cast<const char*>(&prop_), prop_size);

    bq_.serialize(os);
    graph_->serialize(os);

    uint32_t n_ep = static_cast<uint32_t>(entry_points_.size());
    os.write(reinterpret_cast<const char*>(&n_ep), sizeof(n_ep));
    if (n_ep > 0)
        os.write(reinterpret_cast<const char*>(entry_points_.data()),
                 n_ep * sizeof(uint32_t));

    uint64_t n_elems = static_cast<uint64_t>(raw_flat_.size());
    os.write(reinterpret_cast<const char*>(&n_elems), sizeof(n_elems));
    if (n_elems > 0)
        os.write(reinterpret_cast<const char*>(raw_flat_.data()),
                 static_cast<std::streamsize>(n_elems * sizeof(uint16_t)));

    os.flush();
    if (!os) throw std::runtime_error("ArcFlareIndex::save: write error on " + path);
}

ArcFlareIndex ArcFlareIndex::load(const std::string& path) {
    std::ifstream is(path, std::ios::binary);
    if (!is) throw std::runtime_error("ArcFlareIndex::load: cannot open " + path);

    Property prop;
    memset(&prop, 0, sizeof(prop));
    prop.k_clusters       = 0;
    prop.n_cluster_seeds  = 32;
    prop.seeds_per_cluster = 64;

    uint32_t maybe_magic;
    is.read(reinterpret_cast<char*>(&maybe_magic), 4);
    if (!is) throw std::runtime_error("ArcFlareIndex::load: failed to read header from " + path);

    if (maybe_magic != kPropMagicFp16) {
        throw std::runtime_error(
            "index format mismatch; rebuild the index with the current version");
    }

    {
        uint32_t stored_size;
        is.read(reinterpret_cast<char*>(&stored_size), 4);
        if (!is) throw std::runtime_error("ArcFlareIndex::load: failed to read prop_size from " + path);
        const uint32_t read_size = std::min(stored_size, static_cast<uint32_t>(sizeof(prop)));
        is.read(reinterpret_cast<char*>(&prop), read_size);
        if (!is) throw std::runtime_error("ArcFlareIndex::load: failed to read property from " + path);
        if (stored_size > static_cast<uint32_t>(sizeof(prop)))
            is.seekg(static_cast<std::streamoff>(stored_size - sizeof(prop)), std::ios::cur);
    }

    if (prop.dimension <= 0 || prop.dimension > 65536)
        throw std::runtime_error("ArcFlareIndex::load: invalid dimension in file");

    SignQuantizer bq;
    bq.deserialize(is);

    auto graph = std::make_unique<SoAGraph>((prop.dimension + 63) / 64);
    graph->deserialize(is);

    uint32_t n_ep = 0;
    is.read(reinterpret_cast<char*>(&n_ep), sizeof(n_ep));
    if (!is) throw std::runtime_error("ArcFlareIndex::load: failed to read entry point count");
    if (n_ep > static_cast<uint64_t>(graph->size()))
        throw std::runtime_error("ArcFlareIndex::load: n_ep exceeds graph size (file corrupt?)");
    std::vector<uint32_t> entry_points(n_ep);
    if (n_ep > 0)
        is.read(reinterpret_cast<char*>(entry_points.data()), n_ep * sizeof(uint32_t));

    uint64_t n_elems = 0;
    is.read(reinterpret_cast<char*>(&n_elems), sizeof(n_elems));
    if (!is) throw std::runtime_error("ArcFlareIndex::load: failed to read vec count");
    const uint64_t max_reasonable = static_cast<uint64_t>(prop.dimension) * 20000000ULL;
    if (n_elems > max_reasonable)
        throw std::runtime_error("ArcFlareIndex::load: n_elems exceeds limit (file corrupt?)");
    std::vector<uint16_t> raw_flat(n_elems);
    if (n_elems > 0)
        is.read(reinterpret_cast<char*>(raw_flat.data()),
                static_cast<std::streamsize>(n_elems * sizeof(uint16_t)));

    if (!is)
        throw std::runtime_error("ArcFlareIndex::load: stream error reading " + path);

    ArcFlareIndex idx(prop, std::move(bq), std::move(graph),
                      std::move(entry_points), std::move(raw_flat));
    // Tombstone zero-norm vectors: for angular metric, zero-norm training vectors
    // are stored as all-zeros in raw_flat_.  L2(normalized_q, zero_v)^2 = 1.0,
    // which is LESS than L2 to true NN (cos~0.36 → L2^2~1.27), so they flood
    // the beam pool and collapse recall.  fixHoleTombstones() marks them dead.
    idx.fixHoleTombstones();

    // Build co-located neighbor codes for SymphonyQG-style cache-efficient search.
    // Memory estimate: N * avg_degree * words*2 * 8 bytes.
    // For N=1.2M, degree=64, words=2: ~2.4 GB -- skip on OOM.
    if (idx.graph_ && idx.graph_->size() > 0 && !idx.graph_->hasNeighborCodes()) {
        try {
            idx.graph_->buildNeighborCodes();
        } catch (const std::bad_alloc&) {
            fprintf(stderr, "[ArcFlare] buildNeighborCodes: skipped (insufficient memory)\n");
        }
    }

    return idx;
}

// ---------------------------------------------------------------------------
// selectEntryPoints
//
// Selects n graph entry points using an approximate k-means++ strategy:
//   1. Pick a random non-tombstoned node as the first entry point.
//   2. Repeatedly sample up to 200 random candidates.
//      For each candidate, compute its minimum sign distance to the already-
//      selected set.  Select the candidate with the highest minimum distance
//      (maximally spread from existing entry points).
//   3. Repeat until n entry points are selected.
//
// This ensures entry points are well-distributed across the graph, providing
// good seeding coverage for beam search across diverse query directions.
// The 200-candidate limit makes the selection O(n × 200) rather than O(n × N).
// ---------------------------------------------------------------------------
std::vector<uint32_t> ArcFlareIndex::selectEntryPoints(
    const SoAGraph& graph, int n, uint32_t seed)
{
    if (n <= 0 || graph.size() == 0) return {};

    const int words = graph.words();
    const int D = words * 64;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> pick(
        0, static_cast<uint32_t>(graph.size()) - 1);

    std::vector<uint32_t> selected;
    selected.reserve(static_cast<size_t>(n));

    for (int attempt = 0; attempt < 1000 && selected.empty(); ++attempt) {
        uint32_t c = pick(rng);
        if (!graph.isTombstone(c)) selected.push_back(c);
    }
    if (selected.empty()) return {};

    while (static_cast<int>(selected.size()) < n) {
        const int cand_size = std::min(200, static_cast<int>(graph.activeCount()));
        if (cand_size == 0) break;
        float best_min_dist = -1.0f;
        uint32_t best_id = selected[0];

        for (int t = 0; t < cand_size; ++t) {
            uint32_t c = pick(rng);
            if (graph.isTombstone(c)) continue;

            bool already = false;
            for (uint32_t s : selected) {
                if (s == c) { already = true; break; }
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

// ---------------------------------------------------------------------------
// buildGlobalLUT — Stage-A: global PQ (K=256) per-query LUT
//
// Builds a M×256 float LUT for scoring all nodes via the global PQ codebook.
// Flow:
//   1. For angular metrics, L2-normalize the query.
//   2. Zero-pad to d_eff_ and apply SRHT (ensures isotropy in PQ space).
//   3. Call build_tier2_lut_fast_m: computes LUT[m][k] = q_rot·c[m][k] (IP)
//      using the transposed global PQ codebook.
//   4. Return ||q_rot||² for use in the L2² = ||q||² + ||x||² - 2·IP formula.
// ---------------------------------------------------------------------------
float ArcFlareIndex::buildGlobalLUT(const std::vector<float>& query, float* lut,
                                 SearchContext& ctx) const {
    if (!has_global_pq_)
        throw std::runtime_error("buildGlobalLUT: index has no global PQ tier");
    const int D      = (d_eff_ > 0) ? d_eff_ : prop_.dimension;
    const int M_PQ   = (m_pq_ > 0) ? m_pq_ : 16;
    const int D_orig = (int)query.size();

    const float* q_src = query.data();
    if (is_angular_) {
        ctx.q_norm_lut.assign(query.begin(), query.begin() + std::min(D_orig, D));
        float n2 = 0.f;
        for (float x : ctx.q_norm_lut) n2 += x * x;
        if (n2 > 1e-12f) { float inv = 1.f/std::sqrt(n2); for (float& x : ctx.q_norm_lut) x *= inv; }
        q_src = ctx.q_norm_lut.data();
    }

    ctx.q_padded_lut.assign(static_cast<size_t>(D), 0.f);
    std::copy(q_src, q_src + std::min(D_orig, D), ctx.q_padded_lut.begin());
    ctx.q_rot_lut.resize(static_cast<size_t>(D));
    srht_->apply(ctx.q_padded_lut.data(), ctx.q_rot_lut.data());

    build_tier2_lut_fast_m(ctx.q_rot_lut.data(), M_PQ,
                           global_pq_codebook_T_.data(), lut);

    float q_norm_sq = 0.f;
    for (int d = 0; d < D; ++d) q_norm_sq += ctx.q_rot_lut[d] * ctx.q_rot_lut[d];
    return q_norm_sq;
}

float ArcFlareIndex::globalPQDist(uint32_t node_id, const float* lut, float q_norm_sq) const {
    const int M_PQ = (m_pq_ > 0) ? m_pq_ : 16;
    const uint8_t* codes = global_codes_.data() + (size_t)node_id * M_PQ;
    float ip = tier2_adc_pq_m(lut, codes, M_PQ);
    return q_norm_sq + global_pq_norm_sq_[node_id] - 2.0f * ip;
}

// ---------------------------------------------------------------------------
// buildGlobalLUT16 — RoutingPQ (K=16) per-query uint8 batch LUT
//
// Builds the packed uint8 RoutingPQLUT used by gpq4_batch_ip (vpshufb kernel).
// The LUT encodes M×16 scores (one per subspace centroid) as uint8 values so
// that a single _mm_shuffle_epi8 / vpshufb instruction scores all 16 centroids
// for one neighbor across M subspaces in parallel.
//
// Flow:
//   1. For angular metrics, L2-normalize and zero-pad to d_eff_.
//   2. Apply SRHT to rotate into PQ space (same rotation used at encode time).
//   3. If dist_lut:
//        gpq4_dist_table: accumulate ||q_sub - c||² per subspace per centroid.
//        Avoids per-neighbor ||x||² lookup; scoring is a single LUT gather.
//      Else:
//        gpq4_ip_table: compute q_rot·c[m][k] inner products.
//        Per-neighbor L2 = ||q||² + ||x||² - 2·IP requires routing_pq_norm_sq_.
//   4. gpq4_build_lut: quantise float table → uint8 LUT with bias/scale.
//   5. Return ||q_rot||² for the IP-mode L2² formula.
// ---------------------------------------------------------------------------
float ArcFlareIndex::buildGlobalLUT16FromPrepared(const float* q_norm_padded,
                                                   const float* q_rot,
                                                   RoutingPQLUT& lut,
                                                   SearchContext& ctx,
                                                   float* ip_out,
                                                   bool dist_lut,
                                                   bool negate_ip,
                                                   int max_q) const {
    const int D      = (d_eff_ > 0) ? d_eff_ : prop_.dimension;
    const int M_PQ   = routingPQM();
    const int D_sub  = routingPQDSub();

    ctx.routing_pq_ip_scratch.resize((size_t)M_PQ * ROUTING_PQ_K);
    const float* q_rpq = rpq_raw_space_ ? q_norm_padded : q_rot;
    if (!rpq_raw_space_) {
        // BAPQ: permute rotated query before LUT build so subspace assignment matches training.
        if (!bapq_perm_.empty()) {
            ctx.q_bapq.resize(static_cast<size_t>(D));
            for (int d = 0; d < D; ++d) ctx.q_bapq[d] = q_rot[bapq_perm_[d]];
            q_rpq = ctx.q_bapq.data();
        }
        // SAQ: apply per-subspace PCA rotation to query segments before LUT build.
        if (!saq_rots_.empty()) {
            ctx.q_saq.resize(static_cast<size_t>(D));
            for (int s = 0; s < M_PQ; ++s) {
                const float* R_T = saq_rots_.data() + (size_t)s * D_sub * D_sub;
                const float* in  = q_rpq + s * D_sub;
                float*       out = ctx.q_saq.data() + s * D_sub;
                for (int j = 0; j < D_sub; ++j) {
                    float acc = 0.f;
                    for (int k = 0; k < D_sub; ++k)
                        acc += R_T[j * D_sub + k] * in[k];
                    out[j] = acc;
                }
            }
            q_rpq = ctx.q_saq.data();
        }
    }
    if (dist_lut) {
        gpq4_dist_table(q_rpq, M_PQ, routing_pq_codebook_T_.data(), D_sub, ctx.routing_pq_ip_scratch.data());
    } else {
        gpq4_ip_table(q_rpq, M_PQ, routing_pq_codebook_T_.data(), D_sub, ctx.routing_pq_ip_scratch.data());
        if (negate_ip) {
            for (float& v : ctx.routing_pq_ip_scratch) v = -v;
        }
    }
    gpq4_build_lut_q(ctx.routing_pq_ip_scratch.data(), M_PQ, max_q, lut);
    if (ip_out) std::copy(ctx.routing_pq_ip_scratch.begin(), ctx.routing_pq_ip_scratch.end(), ip_out);

    float q_norm_sq = 0.f;
    for (int d = 0; d < D; ++d) q_norm_sq += q_rot[d] * q_rot[d];
    return q_norm_sq;
}

float ArcFlareIndex::buildGlobalLUT16(const float* query, int qdim,
                                      RoutingPQLUT& lut,
                                      SearchContext& ctx,
                                      float* ip_out, bool dist_lut) const {
    const int D      = (d_eff_ > 0) ? d_eff_ : prop_.dimension;
    const int D_orig = qdim;
    const size_t pad_dim = std::max<size_t>(static_cast<size_t>(D),
                                            static_cast<size_t>(routingPQM()) * routingPQDSub());

    const float* q_src = query;
    if (is_angular_) {
        ctx.q_norm_lut.assign(query, query + std::min(D_orig, D));
        float n2 = 0.f;
        for (float x : ctx.q_norm_lut) n2 += x * x;
        if (n2 > 1e-12f) { float inv = 1.f/std::sqrt(n2); for (float& x : ctx.q_norm_lut) x *= inv; }
        q_src = ctx.q_norm_lut.data();
    }
    ctx.q_padded_lut.assign(pad_dim, 0.f);
    std::copy(q_src, q_src + std::min(D_orig, D), ctx.q_padded_lut.begin());
    ctx.q_rot_lut.resize(static_cast<size_t>(D));
    if (!rpq_raw_space_) {
        srht_->apply(ctx.q_padded_lut.data(), ctx.q_rot_lut.data());
    } else {
        std::copy(ctx.q_padded_lut.begin(), ctx.q_padded_lut.begin() + D, ctx.q_rot_lut.begin());
    }

    return buildGlobalLUT16FromPrepared(
        ctx.q_padded_lut.data(), ctx.q_rot_lut.data(), lut, ctx, ip_out, dist_lut, false);
}

// graphLocalityStats: returns (mean_id_gap, mean_degree) over the live CSR.
// mean_id_gap is the average |u - v| across all directed edges; lower values
// indicate better sequential memory access patterns during beam traversal.
std::pair<double,double> ArcFlareIndex::graphLocalityStats() const {
    const size_t N = graph_->size();
    double sum_gap = 0.0, sum_deg = 0.0; size_t cnt = 0;
    for (uint32_t i = 0; i < (uint32_t)N; ++i) {
        if (graph_->isTombstone(i)) continue;
        auto nbrs = graph_->getNeighbors(i);
        sum_deg += (double)nbrs.size();
        for (size_t k = 0; k < nbrs.size(); ++k) {
            uint32_t u = nbrs[k];
            sum_gap += (u > i) ? (double)(u - i) : (double)(i - u);
            ++cnt;
        }
    }
    return { cnt ? sum_gap / cnt : 0.0, N ? sum_deg / N : 0.0 };
}

// ---------------------------------------------------------------------------
// reorderForLocality
//
// Re-numbers all node IDs to improve sequential memory access during beam search.
// Requires a tombstone-free graph (call rebuild() first).
//
// Three reordering strategies:
//
// BFS (default):
//   Traverse from entry_points in breadth-first order.  Nodes visited together
//   during typical queries receive adjacent IDs, improving cache hit rates when
//   iterating neighbour lists.
//
// RCM (Reverse Cuthill-McKee):
//   Start from the minimum-degree node; expand in BFS order sorted by degree
//   (lower-degree neighbours first), then reverse the resulting permutation.
//   Minimises graph bandwidth — the maximum |u - v| over all edges.  Good for
//   reducing L2 cache misses when the graph has high-degree hubs.
//
// GORDER (window-based greedy):
//   Maintains a sliding window of W=5 recently placed nodes.  At each step,
//   selects the unplaced candidate with the highest number of shared neighbours
//   with the current window.  Greedily maximises neighbor co-locality within
//   the window, improving cache reuse for the typical beam traversal pattern
//   without the high cost of SGD-based methods.
//
// After computing the permutation (o2n), all data stores are reordered to match:
//   - SoAGraph (sign bits, CSR, VectorRecord) via graph_->applyPermutation
//   - raw_flat_ and every store in AF_INDEX_PER_NODE_STORES (routing PQ, SQ8/4/2, global PQ,
//     rabitq_x0_, secondary_cid_, global_sign_codes_, id_to_external_)
//   - entry_points_
//   - SoAGraph RoutingPQ contiguous store (rebuilt from reordered codes)
// ---------------------------------------------------------------------------
void ArcFlareIndex::reorderForLocality(ReorderMode mode) {
    const size_t N = graph_->size();
    if (N == 0) return;
    // Fold online-inserted backlinks into the CSR before computing the locality
    // ordering — the BFS/RCM/GORDER passes below read getNeighbors() (CSR only).
    graph_->consolidateOverflow();
    // A small number of tombstones (e.g. zero-norm holes fixed at load) is
    // harmless: they are permuted like live nodes, skip to UINT32_MAX in
    // search, and do not affect recall.  Only reject when tombstones are
    // numerous enough to waste significant memory (>0.1% of N).
    if (graph_->hasTombstones()) {
        size_t n_tomb = 0;
        for (size_t i = 0; i < N; ++i) if (graph_->isTombstone(i)) ++n_tomb;
        if (n_tomb > N / 1000)
            throw std::runtime_error("reorderForLocality: too many tombstones, call compact_tombstones() first");
    }

    std::vector<uint32_t> o2n(N, UINT32_MAX);
    uint32_t next_id = 0;
    auto place = [&](uint32_t old_id) {
        if (o2n[old_id] == UINT32_MAX) { o2n[old_id] = next_id++; return true; }
        return false;
    };

    if (mode == ReorderMode::GORDER) {
        const int W = 5;
        std::vector<uint32_t> order; order.reserve(N);
        uint32_t seed = 0, best_deg = 0;
        for (uint32_t i = 0; i < (uint32_t)N; ++i) {
            uint32_t d = graph_->neighborCount(i);
            if (d > best_deg) { best_deg = d; seed = i; }
        }
        std::vector<uint8_t> in_window(N, 0);
        std::vector<int>     gain(N, 0);
        std::vector<uint32_t> cand;
        auto add_to_window = [&](uint32_t x) {
            in_window[x] = 1;
            for (uint32_t u : graph_->getNeighbors(x)) {
                if (u >= N || o2n[u] != UINT32_MAX) continue;
                if (gain[u] == 0) cand.push_back(u);
                ++gain[u];
            }
        };
        auto remove_from_window = [&](uint32_t x) {
            in_window[x] = 0;
            for (uint32_t u : graph_->getNeighbors(x)) {
                if (u >= N || o2n[u] != UINT32_MAX) continue;
                if (gain[u] > 0) --gain[u];
            }
        };
        std::vector<uint32_t> window;
        place(seed); order.push_back(seed); add_to_window(seed); window.push_back(seed);
        for (size_t step = 1; step < N; ++step) {
            uint32_t best = UINT32_MAX; int bg = -1;
            for (uint32_t c : cand) {
                if (o2n[c] != UINT32_MAX) continue;
                if (gain[c] > bg) { bg = gain[c]; best = c; }
            }
            if (best == UINT32_MAX) {
                for (uint32_t i = 0; i < (uint32_t)N; ++i) if (o2n[i] == UINT32_MAX) { best = i; break; }
            }
            place(best); order.push_back(best);
            if ((int)window.size() == W) { remove_from_window(window.front());
                                           window.erase(window.begin()); }
            add_to_window(best); window.push_back(best);
            if ((step & 1023) == 0) {
                cand.erase(std::remove_if(cand.begin(), cand.end(),
                    [&](uint32_t c){ return o2n[c] != UINT32_MAX || gain[c] == 0; }), cand.end());
            }
        }
    } else {
        std::vector<uint32_t> queue; queue.reserve(N);
        auto push = [&](uint32_t old_id){ if (place(old_id)) queue.push_back(old_id); };
        if (mode == ReorderMode::RCM) {
            uint32_t seed = 0, mind = UINT32_MAX;
            for (uint32_t i = 0; i < (uint32_t)N; ++i) {
                uint32_t d = graph_->neighborCount(i);
                if (d < mind) { mind = d; seed = i; }
            }
            push(seed);
            for (size_t head = 0; head < queue.size(); ++head) {
                uint32_t x = queue[head];
                std::vector<uint32_t> nb;
                for (uint32_t u : graph_->getNeighbors(x)) if (u < N && o2n[u] == UINT32_MAX) nb.push_back(u);
                std::sort(nb.begin(), nb.end(), [&](uint32_t a, uint32_t b){
                    return graph_->neighborCount(a) < graph_->neighborCount(b); });
                for (uint32_t u : nb) push(u);
            }
        } else {
            if (hnsw_upper_.entry < N) push(hnsw_upper_.entry);
            for (uint32_t ep : entry_points_) if (ep < N) push(ep);
            if (next_id == 0) push(0);
            for (size_t head = 0; head < queue.size(); ++head) {
                uint32_t x = queue[head];
                for (uint32_t u : graph_->getNeighbors(x)) if (u < N) push(u);
            }
        }
        for (uint32_t i = 0; i < (uint32_t)N; ++i) if (o2n[i] == UINT32_MAX) o2n[i] = next_id++;
        if (mode == ReorderMode::RCM) {
            for (uint32_t i = 0; i < (uint32_t)N; ++i) o2n[i] = (uint32_t)(N - 1) - o2n[i];
        }
    }

    // Repair BEFORE permuting anything: permute_rows() below writes N rows, so a short
    // id_to_external_ (a path that appended nodes without growing it) would be a heap overflow.
    extendExternalIdentity(id_to_external_, N);
    if (!id_to_external_.empty() && id_to_external_.size() != N)
        throw std::logic_error("reorderForLocality: id_to_external_ larger than node count");

    graph_->applyPermutation(o2n);

    auto permute_rows = [&](auto& vec, size_t stride) {
        if (vec.empty()) return;
        // A sidecar loaded for an index with trailing tombstones covers only the live prefix;
        // pad with zero rows (tombstones are never scored) so all N rows can be moved safely.
        if (vec.size() < N * stride) vec.resize(N * stride);
        using T = typename std::decay_t<decltype(vec)>::value_type;
        std::decay_t<decltype(vec)> nv(vec.size());
        for (uint32_t i = 0; i < (uint32_t)N; ++i)
            std::memcpy(&nv[(size_t)o2n[i] * stride], &vec[(size_t)i * stride], stride * sizeof(T));
        vec.swap(nv);
    };
    permute_rows(raw_flat_,          (size_t)prop_.dimension);  // stride = original dim, not d_eff_
    // Every other per-node store comes from the AF_INDEX_PER_NODE_STORES registry, so a
    // newly registered store cannot be forgotten here (rabitq_x0_/secondary_cid_/
    // global_sign_codes_ were, when this was a hand-written list). id_to_external_ is
    // permuted by the same loop when present; it is (re)built below only when empty.
    const bool had_external = !id_to_external_.empty();
#define AF_PERMUTE(active, cont, stride, name) if (active) permute_rows(cont, (stride));
    AF_INDEX_PER_NODE_STORES(AF_PERMUTE)
#undef AF_PERMUTE
    for (auto& ep : entry_points_) if (ep < N) ep = o2n[ep];
    hnsw_upper_.remap(o2n, o2n.size());
    coarse_entry_points_ = entry_points_;
    invalidateClusterTables();

    if (has_routing_pq_)
        graph_->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(), routing_pq_norm_sq_.data());

    if (!had_external) {
        id_to_external_.assign(N, 0);
        for (uint32_t old_i = 0; old_i < (uint32_t)N; ++old_i) id_to_external_[o2n[old_i]] = old_i;
    }
}

#undef AF_INDEX_PER_NODE_STORES

// Diagnostic: rotate a raw query through SRHT
void ArcFlareIndex::rotateForDiag(const float* q, int q_dim, float* out) const {
    const int D = (d_eff_ > 0) ? d_eff_ : prop_.dimension;
    std::vector<float> padded(static_cast<size_t>(D), 0.f);
    std::copy(q, q + std::min(q_dim, D), padded.begin());
    srht_->apply(padded.data(), out);
}

// ---------------------------------------------------------------------------
// search (full multi-tier ADC path)
//
// Implements the complete ArcFlare search pipeline:
//
// Phase 1 — Query setup:
//   Angular: L2-normalize the query.  Zero-pad to d_eff_.  Apply SRHT to rotate
//   into PQ space (same transform applied at build time; ensures that sign-bit
//   and PQ encodings are comparable with the query representation).
//
// Phase 2 — Coarse routing:
//   KMeans::nearest_2level or nearest_public → active_cid (primary cluster).
//   Selects n_probe nearest clusters for multi-probe seeding.
//
// Phase 3 — ADC query state (non-coarse path):
//   compute_residual_and_tier1: q_res = q_rot - centroid; encode q_res as int8
//   (scaled by 127/max) for asymmetric distance computation (Tier-1 ADC).
//   q_sum = Σ q_int8[i] is pre-computed for the VNNI 2·sum_pos - q_sum trick.
//
// Phase 4 — Visited set:
//   versioned_vis: uint16 version-stamped array; no memset between queries.
//   bitset: 1-bit flat array; requires N/64 word zeroing per query.
//
// Phase 5 — RoutingPQ LUT (batch path):
//   buildGlobalLUT16 builds the M×16 uint8 LUT used by gpq4_batch_ip.
//   dist_lut mode: LUT already encodes L2² so no per-neighbor norm lookup.
//
// Phase 6 — SQ8 encoding (if enabled):
//   sq8_encode_sym encodes q_rot to symmetric int8 (max-abs scale, [-127,127]).
//   Used as a cheaper scoring stage before exact fp16 rerank.
//
// Phase 7 — Seeding:
//   graph_entry mode: score entry_points_ directly and enqueue into BeamPool.
//   Standard mode: score cluster members from n_probe clusters using coarse_dist
//   (RoutingPQ) or ADC tier-2.  Sort and insert top seeds into BeamPool/cand_q.
//
// Phase 8 — Beam loop (use_batch path, BeamPool):
//   Pop the best node from BeamPool → prefetch its RoutingPQ block and neighbours.
//   For each block of 16 neighbours: gpq4_batch_ip scores all 16 with one vpshufb.
//   dist_lut: insert score directly.  IP path: L2 = q_ns + nsq - 2·IP.
//   SQ8 path: replace RoutingPQ scoring with dot_s8_s8 VNNI for all neighbours.
//   Early termination: stop if frontier distance > (1 + term_eps) × d_k.
//
// Phase 8 — Beam loop (cand_q path, non-batch):
//   Priority queue with gamma_enq / gamma_term gates.  Per-neighbor:
//   maybe_rebuild_adc swaps the cached ADC state when the centroid changes.
//   tier1_adc_fast_d: VNNI/AVX2 sign-bit ADC with RABITQ_SCALE correction.
//   Neighbours grouped by centroid_id and sorted to minimize ADC state swaps.
//
// Phase 9 — Exact rerank:
//   SQ8 pre-filter (if rerank_sq8 > 0): rescore with dot_s8_s8 and trim pool.
//   Angular expansion: traverse neighbours of top-200 results to find missed
//   true neighbours (necessary because angular space clusters are sparse).
//   Final: l2_sq_f32_fp16 for each surviving candidate → partial_sort → top-k.
//
// Phase 10 — ID remapping:
//   If id_to_external_ is non-empty (set by reorderForLocality), translate
//   internal permuted IDs back to the original user-visible external IDs.
// ---------------------------------------------------------------------------
SearchParameters ArcFlareIndex::buildLegacyParams(int k, float gamma_enq, float gamma_term,
        int rerank_factor, int max_visits) const {
    SearchParameters p;
    p.k = k; p.gamma_enq = gamma_enq; p.gamma_term = gamma_term;
    p.rerank_factor = rerank_factor; p.max_visits = max_visits;
    const auto& c = searchConfig();
    p.ef = c.ef; p.rerank_n = c.rerank_n; p.refine_mult = c.refine_mult;
    p.rerank_sq8 = c.rerank_sq8; p.n_cluster_probe = c.n_cluster_probe; p.seeds = c.seeds;
    p.seed_cap_topk = false; p.term_eps = c.term_eps; p.term_eps_fp16 = c.term_eps_fp16;
    p.implicit_rerank = (c.implicit_rerank != 0);   // B3 Phase 2 (AF_IMPLICIT_RERANK; 0 = off)
    p.fp16_early_exit_factor = c.fp16_early_exit_factor;
    p.finger_gate_factor = c.finger_gate_factor;
    p.k_prime_factor    = searcher_.k_prime_factor;
    p.n_cluster_seeds   = prop_.n_cluster_seeds;
    p.seeds_per_cluster = prop_.seeds_per_cluster;
    p.n_probe           = 0;
    return p;
}

// Branch-free SoA→AoS emit of one full 16-neighbor seed block.
// Interleaves 16 float scores with 16 uint32 ids into 16 consecutive {score,id}
// SeedScore pairs using vpunpckl/hdq + vperm2i128 (4 loads / 4 stores per 16),
// replacing 16 scalar push_backs. Caller guarantees wp has room for 16 entries and
// that every id is valid (< N, not tombstoned) — used only on the no-tombstone path.
static_assert(sizeof(SeedScore) == 8, "SeedScore must be {float,uint32_t} for SIMD emit");
static inline void af_emit16(SeedScore* __restrict wp,
                             const float* __restrict bip,
                             const uint32_t* __restrict mp) {
#if defined(__AVX2__)
    for (int h = 0; h < 16; h += 8) {
        __m256i s  = _mm256_castps_si256(_mm256_loadu_ps(bip + h));
        __m256i d  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mp + h));
        __m256i lo = _mm256_unpacklo_epi32(s, d);   // [s0 d0 s1 d1 | s4 d4 s5 d5]
        __m256i hi = _mm256_unpackhi_epi32(s, d);   // [s2 d2 s3 d3 | s6 d6 s7 d7]
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(wp + h),
                            _mm256_permute2x128_si256(lo, hi, 0x20));  // pairs 0..3
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(wp + h + 4),
                            _mm256_permute2x128_si256(lo, hi, 0x31));  // pairs 4..7
    }
#else
    for (int i = 0; i < 16; ++i) { wp[i].score = bip[i]; wp[i].id = mp[i]; }
#endif
}

std::vector<SearchResult> ArcFlareIndex::search(const std::vector<float>& query, int k,
        float gamma_enq, float gamma_term, int rerank_factor, int max_visits) const {
    SearchParameters p = buildLegacyParams(k, gamma_enq, gamma_term, rerank_factor, max_visits);
    SearchContextGuard g(*ctx_pool_);
    return search(query, p, *g);
}

// ---- Round-5C: prefetch-depth auto-tuner ------------------------------------------
// Deterministic selection core (no clock). Adopts argmax(qps) subject to the min_gain
// gate vs the default; ties break toward the smaller grid value (assumes ascending grid).
int ArcFlareIndex::selectPrefetchDepth(const std::vector<int>& grid,
                                       const std::vector<double>& qps,
                                       int default_idx, float min_gain) {
    if (grid.empty() || grid.size() != qps.size()) return (default_idx >= 0) ? default_idx : 0;
    if (default_idx < 0 || default_idx >= (int)grid.size()) default_idx = 0;
    // Fast-path guard: a non-positive default QPS (unmeasurable / toy index whose loop never
    // ran) makes the relative gate meaningless — anything would "beat" it. Keep the default.
    if (qps[default_idx] <= 0.0) return default_idx;
    const double thresh = qps[default_idx] * (1.0 + (double)min_gain);
    int    best     = default_idx;
    double best_qps = qps[default_idx];
    for (int i = 0; i < (int)grid.size(); ++i) {
        if (i == default_idx) continue;
        if (qps[i] < thresh) continue;                 // must clear the adoption gate
        if (qps[i] > best_qps ||                        // argmax
            (qps[i] == best_qps && grid[i] < grid[best])) {  // tie → smaller depth
            best = i; best_qps = qps[i];
        }
    }
    return best;
}

// Deterministic stability contract (no clock). Given the per-run coordinate-descent results,
// adopt the config ONLY if every run is identical (thermal/contention-robust, design §3);
// otherwise fall back to all-default. `active` is set iff the adopted config has any non-default
// depth (so an all-default winner is a genuine no-op). Exposed so the "unstable → all-default"
// integration contract can be unit-tested with hand-built run tables (no timing needed).
PrefetchTune ArcFlareIndex::selectStableConfig(const std::vector<PrefetchTune>& runs,
                                               bool& stable_out) {
    auto same = [](const PrefetchTune& a, const PrefetchTune& b) {
        return a.beam_pfah == b.beam_pfah && a.seed_pfah == b.seed_pfah &&
               a.sq8_pfah  == b.sq8_pfah  && a.sq4_pfah  == b.sq4_pfah  &&
               a.sq2_pfah  == b.sq2_pfah  && a.scan_pf_dist == b.scan_pf_dist &&
               a.beam_pl   == b.beam_pl;
    };
    bool stable = !runs.empty();
    for (size_t i = 1; i < runs.size(); ++i)
        if (!same(runs[0], runs[i])) { stable = false; break; }
    stable_out = stable;

    PrefetchTune chosen;                                  // all-zero = constexpr defaults
    if (stable && !runs.empty()) chosen = runs.back();
    const bool any = chosen.beam_pfah || chosen.seed_pfah || chosen.sq8_pfah ||
                     chosen.sq4_pfah  || chosen.sq2_pfah  || chosen.scan_pf_dist ||
                     chosen.beam_pl;
    chosen.active = any;                                  // all-default → active=false (no-op)
    return chosen;
}

PrefetchTuneResult ArcFlareIndex::optimizePrefetch(
        const std::vector<std::vector<float>>& cal_queries,
        const SearchParameters& base,
        const PrefetchTuneOptions& opt) const
{
    PrefetchTuneResult result;
    if (cal_queries.empty()) {
        result.log.push_back("optimizePrefetch: no calibration queries; keeping defaults");
        prefetch_tune_ = PrefetchTune{};
        return result;
    }

    const std::vector<int> po_grid = opt.po_grid.empty()
        ? std::vector<int>{8, 12, 16, 24, 32, 36, 48} : opt.po_grid;
    const std::vector<int> pl_grid = opt.pl_grid.empty()
        ? std::vector<int>{0} : opt.pl_grid;
    const int repeats = std::max(1, opt.repeats);

    // Which axes does the calibration workload actually exercise? Measuring dead axes is
    // safe (no gain → default) but wastes time, so tune only the active path.
    const bool has_rpq_codes = has_routing_pq_ && !routing_pq_codes_.empty() && !routing_pq_codebook_.empty();
    const bool scan_mode = (base.scan_reorder > 0) && has_rpq_codes && !raw_flat_.empty();
    const bool cap_fp16  = fp16_beam_build && !raw_flat_.empty();
    const bool cap_sq8   = sq8_routing_build && hasSQ8();
    bool ax_beam = false, ax_sq8 = false, ax_sq4 = false, ax_sq2 = false, ax_scan = false;
    if (scan_mode) {
        ax_scan = true;                                   // seeding (seed_pfah) also always on
    } else {
        switch (base.beam_mode) {
            case BeamMode::FP16: ax_beam = true; break;
            case BeamMode::SQ8:  ax_sq8  = true; break;
            case BeamMode::SQ4:  ax_sq4  = true; break;
            case BeamMode::SQ2:  ax_sq2  = true; break;
            case BeamMode::RPQ:  break;                       // QCB: no per-axis prefetch tuning
            case BeamMode::Auto:
            default:
                // Mirror search()'s Auto preference: fp16 first, then sq8.
                if (cap_fp16)      ax_beam = true;
                else if (cap_sq8)  ax_sq8  = true;
                else               ax_beam = true;        // harmless fallback
                break;
        }
    }

    // measure(): median QPS over `repeats` single-thread passes of all cal_queries under
    // config `t`. The ONLY non-deterministic part of tuning (timing); selection is pure.
    auto measure = [&](const PrefetchTune& t) -> double {
        const PrefetchTune saved = prefetch_tune_;
        prefetch_tune_ = t;
        SearchContext mctx;
        std::vector<double> samples;
        samples.reserve((size_t)repeats);
        for (int r = 0; r < repeats; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            for (const auto& q : cal_queries) (void)search(q, base, mctx);
            const auto t1 = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            samples.push_back(sec > 0.0 ? (double)cal_queries.size() / sec : 0.0);
        }
        prefetch_tune_ = saved;
        // median-of-R: sort + middle element. Deterministic aggregation given the samples
        // (only the raw timings are non-deterministic; the reduction is a pure function).
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];               // median
    };

    // Coordinate descent over one axis: sweep {0(=constexpr default)} ∪ grid IN A FIXED
    // ORDER (0 first, then the input grid verbatim), adopt via the pure selectPrefetchDepth()
    // (argmax + MIN_GAIN gate + (po小,pl小) tie-break), fold the winner into `cur`. The
    // enumeration order, aggregation, and stability comparison below are all deterministic;
    // only the measured QPS values carry timing noise. Logs the decision.
    auto tune_axis = [&](PrefetchTune& cur, int PrefetchTune::* field,
                         const std::vector<int>& grid, const char* name, int def_depth) {
        std::vector<int> g;
        g.reserve(grid.size() + 1);
        g.push_back(0);                                   // default anchor (ascending: 0 first)
        for (int v : grid) if (v != 0) g.push_back(v);
        std::vector<double> qps(g.size());
        for (size_t i = 0; i < g.size(); ++i) {
            PrefetchTune t = cur;
            t.*field = g[i];
            qps[i] = measure(t);
        }
        const int sel = selectPrefetchDepth(g, qps, 0, opt.min_gain);
        cur.*field = g[sel];
        char buf[192];
        std::snprintf(buf, sizeof buf,
            "%s: chose %d (0=constexpr %d); qps[default]=%.0f qps[chosen]=%.0f",
            name, g[sel], def_depth, qps[0], qps[sel]);
        result.log.push_back(buf);
    };

    // Run the full descent `stability_runs` times; the config must be identical across
    // runs to be considered stable (thermal/contention robustness, per design §3).
    const int sruns = std::max(1, opt.stability_runs);
    std::vector<PrefetchTune> run_results;
    run_results.reserve((size_t)sruns);
    for (int s = 0; s < sruns; ++s) {
        PrefetchTune cur;                                 // all-zero = constexpr defaults
        cur.active = true;
        // Coordinate descent in design §2.1 priority order: fp16 beam (dominant path) first,
        // then seeding, then SQ tiers, then scan; beam_pl last.
        if (ax_beam) tune_axis(cur, &PrefetchTune::beam_pfah,   po_grid, "beam_pfah", 36);
        tune_axis(cur, &PrefetchTune::seed_pfah, po_grid, "seed_pfah", 16);
        if (ax_sq8)  tune_axis(cur, &PrefetchTune::sq8_pfah,    po_grid, "sq8_pfah",  20);
        if (ax_sq4)  tune_axis(cur, &PrefetchTune::sq4_pfah,    po_grid, "sq4_pfah",  32);
        if (ax_sq2)  tune_axis(cur, &PrefetchTune::sq2_pfah,    po_grid, "sq2_pfah",  48);
        if (ax_scan) tune_axis(cur, &PrefetchTune::scan_pf_dist,po_grid, "scan_pf_dist", 12);
        if (ax_beam && pl_grid.size() > 1)
            tune_axis(cur, &PrefetchTune::beam_pl, pl_grid, "beam_pl", 0);
        run_results.push_back(cur);
    }

    // Adopt only when the descent is stable across runs; otherwise all-default (never a
    // regression). Delegates to the pure, unit-tested contract helper.
    bool stable = false;
    PrefetchTune chosen = selectStableConfig(run_results, stable);
    result.stable = stable;
    if (!stable) result.log.push_back("unstable across stability_runs → keeping defaults");
    const bool any = chosen.active;
    result.chosen = chosen;

    // Record default vs chosen QPS for honest reporting.
    PrefetchTune def_cfg;  def_cfg.active = true;         // all-zero = constexpr defaults
    result.default_qps = measure(def_cfg);
    result.chosen_qps  = any ? measure(chosen) : result.default_qps;

    prefetch_tune_ = chosen;                              // adopt into the mutable member
    return result;
}

std::vector<SearchResult> ArcFlareIndex::search(const std::vector<float>& query,
        const SearchParameters& params, SearchContext& ctx) const
{
    return searchImpl(query, params, ctx, true);
}

std::vector<SearchResult> ArcFlareIndex::searchImpl(const std::vector<float>& query,
        const SearchParameters& params, SearchContext& ctx, bool acquire_graph_lock) const
{
    searchImplFlat(query.data(), static_cast<int>(query.size()), params, ctx, acquire_graph_lock, nullptr, nullptr);
    return std::vector<SearchResult>(ctx.final_results);
}

void ArcFlareIndex::searchImplFlat(const float* query, int qdim,
        const SearchParameters& params, SearchContext& ctx, bool acquire_graph_lock,
        uint32_t* flat_ids, float* flat_dists, const float* preproj_sq4u) const
{
    int   k             = params.k;
    float gamma_enq     = params.gamma_enq;
    float gamma_term    = params.gamma_term;
    int   rerank_factor = params.rerank_factor;
    int   max_visits    = params.max_visits;
    const uint64_t exact_n0 = g_exact_n;
    ctx.stats = {};
    ctx.final_results.clear();

    if (!has_multi_tier_)
        throw std::runtime_error("search: call buildIndex() first");
    if (qdim < prop_.dimension)
        throw std::invalid_argument("search: query dimension mismatch");

    // WS-A / A3: partition-scan search mode (ScanTier.cpp). Bypasses the graph beam
    // entirely — centroid route → gpq4 LUT16 dist-mode scan → dynamic-ε top-N → fp16 rerank.
    if (params.scan_reorder > 0 && has_routing_pq_ && !routing_pq_codes_.empty() && !routing_pq_codebook_.empty() && !raw_flat_.empty()) {
        std::vector<float> tmpq(query, query + qdim);
        ctx.final_results = searchScanTier(tmpq, params, ctx);
        if (flat_ids && flat_dists) {
            const int got = std::min(k, static_cast<int>(ctx.final_results.size()));
            for (int i = 0; i < got; ++i) {
                flat_ids[i]   = ctx.final_results[i].id;
                flat_dists[i] = ctx.final_results[i].distance;
            }
            for (int i = got; i < k; ++i) {
                flat_ids[i]   = UINT32_MAX;
                flat_dists[i] = std::numeric_limits<float>::max();
            }
        }
        return;
    }

    AF_T0();

    // A SearchContext is reused across queries and indexes: drop per-query state that is
    // otherwise only (re)written under some paths but read under others (lp is reset only
    // on the batch path; probe_dists/q_sq8 are gated by .empty()).
    ctx.lp.size_ = ctx.lp.cur_ = 0;
    ctx.probe_dists.clear();
    ctx.probe_clusters.clear();
    ctx.q_sq8.clear();

    int k_beam = (rerank_factor > 1) ? k * rerank_factor : k;
    const int k_out  = k;

    const int D     = (d_eff_ > 0) ? d_eff_ : prop_.dimension;
    const int Draw  = prop_.dimension;  // raw_flat_ stride: always original dim, not d_eff_
    const int M_PQ  = (m_pq_ > 0) ? m_pq_ : 16;
    const int D_orig = qdim;

    // use_batch_e governs seeding-phase LUT build — always true when RoutingPQ present
    // so that coarse_dist can use routingPQDist even when d_eff < 128.
    const bool use_batch_e  = hasRoutingPQ() && batch_routing_build;
    const bool use_coarse_e = use_batch_e;
    // Runtime beam mode: capability flags determined here, selection logic below.
    const bool can_fp16      = fp16_beam_build && !raw_flat_.empty();
    const bool can_sq8       = sq8_routing_build && hasSQ8();
    const bool use_fp16_beam = can_fp16 &&
                               (params.beam_mode == BeamMode::FP16 ||
                                params.beam_mode == BeamMode::Auto);
    // B1 hnsw_seed: explicit FP16/SQ4 batch beam or RPQ QCB beam.
    // Auto stays excluded so existing tests expecting Auto to remain legacy-seeded stay valid.
    const bool hnsw_seed_active = params.hnsw_seed && hasHnswUpper() && !is_inner_product_ && use_batch_e &&
                                  ((use_fp16_beam && params.beam_mode == BeamMode::FP16) ||
                                   (sq4_routing_build && hasSQ4() && hasSQ8() && params.beam_mode == BeamMode::SQ4) ||
                                   (params.beam_mode == BeamMode::RPQ));
    const bool pf2hop_active = params.pf2hop && hnsw_seed_active;
    uint64_t n_pf2hop = 0;
    // D6/B2 stage 2: SQ4U (meta-less global-scale SQ4) ranking for descent + beam. The FINGER gate and the RPQ
    // top-K filter are not ported to the sq4u block (they stay on the SQ4 path), hence the exclusions.
    uint64_t n_sq4u = 0, n_sq4u_beam = 0, n_sq4u_tomb = 0;   // sq4u_active itself is decided below, under the graph lock
    if (params.hnsw_seed && !hnsw_seed_active) {
        static std::atomic<bool> hnsw_warned{false};
        if (!hnsw_warned.exchange(true))
            std::fprintf(stderr, "[arcflare] hnsw_seed requested but not applicable (%s); using legacy seeding\n",
                         !hasHnswUpper() ? "index has no mt_hnsw_upper.bin section"
                                         : "needs beam_mode=fp16/sq4/rpq + RoutingPQ batch path");
    }
    const bool skip_fp16_rpq = hnsw_seed_active && use_fp16_beam &&
                               params.beam_rpq_filter_k == 0 && params.beam_rpq_gate_margin < 0.0f;
    const bool may_skip_qrot_sq4u = params.sq4u && hnsw_seed_active && !use_fp16_beam && hasSQ4U() &&
                                    has_sq4u_proj_ && params.beam_mode == BeamMode::SQ4 &&
                                    params.finger_gate_factor < 0.f && params.beam_rpq_filter_k == 0 &&
                                    (d_eff_ >= 128 && hasRoutingPQ());
    const bool may_skip_qrot_rpq  = hnsw_seed_active && rpq_raw_space_ &&
                                    params.beam_mode == BeamMode::RPQ &&
                                    hasRoutingPQ() && batch_routing_build;
    // SQ8 hybrid: tier-2 ADC seeding when SQ8 is the active beam mode.
    // QCB (RPQ) skips the tier-2/SQ8 residual state like the plain coarse path: it never reads it.
    const bool use_sq8_e     = use_batch_e && can_sq8 && !use_fp16_beam &&
                               params.beam_mode != BeamMode::RPQ;

    // --- Phase 1: Query setup ---
    // Angular: L2-normalize so inner products equal cosines.
    const float* q_src = query;
    if (is_angular_) {
        ctx.q_normalized.assign(query, query + std::min(D_orig, D));
        float norm2 = 0.f;
        for (float x : ctx.q_normalized) norm2 += x * x;
        if (norm2 > 1e-12f) {
            float inv = 1.f / std::sqrt(norm2);
            for (float& x : ctx.q_normalized) x *= inv;
        }
        q_src = ctx.q_normalized.data();
    }

    // Zero-pad to d_eff_ (or raw_rpq dim when rpq_raw_space_) so SRHT / raw RoutingPQ sees zeros in tail.
    const size_t qpad_dim = std::max<size_t>(
        static_cast<size_t>(D),
        rpq_raw_space_ ? static_cast<size_t>(routingPQM()) * routingPQDSub() : 0u);
    ctx.q_padded.assign(qpad_dim, 0.f);
    std::copy(q_src, q_src + std::min(D_orig, D), ctx.q_padded.begin());
    const float* q_ptr = ctx.q_padded.data();
    bool q_u8_ok = false;
    int32_t q_u8_nsq = 0;
    int32_t q_u8_sum128 = 0;
    int q_u8_dpad_eff = 0;

    auto eval_fp16_1x = [&](const float* qp, const uint16_t* vp, int d) -> float {
        if (is_inner_product_) [[unlikely]] return -ip_f32_fp16(qp, vp, d);
        if (is_angular_) return std::max(0.0f, 2.0f - 2.0f * ip_f32_fp16(qp, vp, d));
        return l2_sq_f32_fp16(qp, vp, d);
    };
    auto eval_fp16_4x = [&](const float* qp, const uint16_t* v0, const uint16_t* v1,
                             const uint16_t* v2, const uint16_t* v3, int d, float* out) {
        if (is_inner_product_) [[unlikely]] {
            ip_f32_fp16_4x(qp, v0, v1, v2, v3, d, out);
            for (int i = 0; i < 4; ++i) out[i] = -out[i];
        } else if (is_angular_) {
            ip_f32_fp16_4x(qp, v0, v1, v2, v3, d, out);
            for (int i = 0; i < 4; ++i) out[i] = std::max(0.0f, 2.0f - 2.0f * out[i]);
        } else {
            l2_sq_f32_fp16_4x(qp, v0, v1, v2, v3, d, out);
        }
    };
    auto eval_fp16_8x = [&](const float* qp, const uint16_t* v0, const uint16_t* v1,
                             const uint16_t* v2, const uint16_t* v3, const uint16_t* v4,
                             const uint16_t* v5, const uint16_t* v6, const uint16_t* v7,
                             int d, float* out) {
        if (is_inner_product_) [[unlikely]] {
            ip_f32_fp16_8x(qp, v0, v1, v2, v3, v4, v5, v6, v7, d, out);
            for (int i = 0; i < 8; ++i) out[i] = -out[i];
        } else if (is_angular_) {
            ip_f32_fp16_8x(qp, v0, v1, v2, v3, v4, v5, v6, v7, d, out);
            for (int i = 0; i < 8; ++i) out[i] = std::max(0.0f, 2.0f - 2.0f * out[i]);
        } else {
            l2_sq_f32_fp16_8x(qp, v0, v1, v2, v3, v4, v5, v6, v7, d, out);
        }
    };
    auto eval_raw_1x = [&](uint32_t id) -> float {
        if (q_u8_ok) {
            const int8_t* p = raw_s8_.data() + static_cast<size_t>(id) * raw_u8_dpad_;
            return (q_u8_dpad_eff >= 256)
                ? l2_sq_u8_s8<true>(ctx.q_u8.data(), q_u8_nsq, q_u8_sum128, p, raw_u8_nsq_[id], q_u8_dpad_eff)
                : l2_sq_u8_s8<false>(ctx.q_u8.data(), q_u8_nsq, q_u8_sum128, p, raw_u8_nsq_[id], q_u8_dpad_eff);
        }
        return eval_fp16_1x(q_ptr, raw_flat_.data() + static_cast<size_t>(id) * Draw, Draw);
    };
    auto eval_raw_4x = [&](const uint32_t ids[4], float out[4]) {
        if (q_u8_ok) {
            const int32_t nsq4[4] = {raw_u8_nsq_[ids[0]], raw_u8_nsq_[ids[1]],
                                     raw_u8_nsq_[ids[2]], raw_u8_nsq_[ids[3]]};
            const int8_t* p0 = raw_s8_.data() + static_cast<size_t>(ids[0]) * raw_u8_dpad_;
            const int8_t* p1 = raw_s8_.data() + static_cast<size_t>(ids[1]) * raw_u8_dpad_;
            const int8_t* p2 = raw_s8_.data() + static_cast<size_t>(ids[2]) * raw_u8_dpad_;
            const int8_t* p3 = raw_s8_.data() + static_cast<size_t>(ids[3]) * raw_u8_dpad_;
            if (q_u8_dpad_eff >= 256)
                l2_sq_u8_s8_4x<true>(ctx.q_u8.data(), q_u8_nsq, q_u8_sum128, p0, p1, p2, p3, nsq4, q_u8_dpad_eff, out);
            else
                l2_sq_u8_s8_4x<false>(ctx.q_u8.data(), q_u8_nsq, q_u8_sum128, p0, p1, p2, p3, nsq4, q_u8_dpad_eff, out);
            return;
        }
        eval_fp16_4x(q_ptr,
                     raw_flat_.data() + static_cast<size_t>(ids[0]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[1]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[2]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[3]) * Draw,
                     Draw, out);
    };
    auto eval_raw_8x = [&](const uint32_t ids[8], float out[8]) {
        if (q_u8_ok) {
            const int8_t* ptrs[8] = {
                raw_s8_.data() + static_cast<size_t>(ids[0]) * raw_u8_dpad_,
                raw_s8_.data() + static_cast<size_t>(ids[1]) * raw_u8_dpad_,
                raw_s8_.data() + static_cast<size_t>(ids[2]) * raw_u8_dpad_,
                raw_s8_.data() + static_cast<size_t>(ids[3]) * raw_u8_dpad_,
                raw_s8_.data() + static_cast<size_t>(ids[4]) * raw_u8_dpad_,
                raw_s8_.data() + static_cast<size_t>(ids[5]) * raw_u8_dpad_,
                raw_s8_.data() + static_cast<size_t>(ids[6]) * raw_u8_dpad_,
                raw_s8_.data() + static_cast<size_t>(ids[7]) * raw_u8_dpad_
            };
            const int32_t nsq8[8] = {
                raw_u8_nsq_[ids[0]], raw_u8_nsq_[ids[1]], raw_u8_nsq_[ids[2]], raw_u8_nsq_[ids[3]],
                raw_u8_nsq_[ids[4]], raw_u8_nsq_[ids[5]], raw_u8_nsq_[ids[6]], raw_u8_nsq_[ids[7]]
            };
            if (q_u8_dpad_eff >= 256)
                l2_sq_u8_s8_8x<true>(ctx.q_u8.data(), q_u8_nsq, q_u8_sum128, ptrs, nsq8, q_u8_dpad_eff, out);
            else
                l2_sq_u8_s8_8x<false>(ctx.q_u8.data(), q_u8_nsq, q_u8_sum128, ptrs, nsq8, q_u8_dpad_eff, out);
            return;
        }
        eval_fp16_8x(q_ptr,
                     raw_flat_.data() + static_cast<size_t>(ids[0]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[1]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[2]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[3]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[4]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[5]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[6]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[7]) * Draw,
                     Draw, out);
    };
    auto exceeds_rel_bound = [&](float d, float mult, float ref) -> bool {
        if (is_inner_product_ && ref <= 0.f) return false;
        return d > mult * ref;
    };

    // Apply SRHT: diag × WHT × (1/√D) rotation into PQ space (skipped when hnsw_seed + fp16, raw-RPQ, or PCA-projected SQ4U).
    if (!skip_fp16_rpq && !may_skip_qrot_sq4u && !may_skip_qrot_rpq) {
        ctx.q_rot.resize(static_cast<size_t>(D));
        AF_MARK();
        srht_->apply(q_ptr, ctx.q_rot.data());
        AF_SUB(srht);
    }

    // SymphonyQG: build sign+mag interleaved query encoding for co-located neighbor scoring.
    // Used in the non-batch beam loop when neighbor codes are available.
    // Encodes ctx.q_rot (already SRHT-rotated) directly — bq_.encode() would double-rotate.
    // Skip when d_eff>=128 with RoutingPQ: those use the batch beam loop (rpqBlocks),
    // which already provides co-located access — the non-batch path is never reached.
    if (!skip_fp16_rpq && !may_skip_qrot_sq4u && !may_skip_qrot_rpq && (d_eff_ < 128 || !hasRoutingPQ()) && graph_ && graph_->hasNeighborCodes() && bq_.words() > 0) {
        const int words_sm = (D + 63) / 64;
        ctx.q_sign_mag.assign(static_cast<size_t>(words_sm) * 2, uint64_t(0));
        const float tau_raw = bq_.tau() * bq_.sigma();
        for (int b = 0; b < D; ++b) {
            float v = ctx.q_rot[b];
            if (v < 0.f)
                ctx.q_sign_mag[static_cast<size_t>(b >> 6) * 2]     |= (uint64_t(1) << (b & 63));
            if (std::abs(v) > tau_raw)
                ctx.q_sign_mag[static_cast<size_t>(b >> 6) * 2 + 1] |= (uint64_t(1) << (b & 63));
        }
    } else if (!ctx.q_sign_mag.empty()) {
        ctx.q_sign_mag.clear();
    }

    // --- Phase 2: Coarse cluster routing ---
    // nearest_2level uses two-level quantizer to find the nearest fine-centroid.
    // probe controls how many super-centroids are expanded; with S = sqrt(K) super-centroids,
    // probe must be >= S to guarantee the true nearest cluster is found.
    // Default params.n_cluster_probe=4 is only safe when K < ~16; for K=256, S=16 so
    // probe=4 covers only 25% of super-centroids and routinely misses the true nearest cluster.
    // Fix: auto-scale to S (full super-centroid scan) unless the caller set probe > 4 explicitly.
    const int n_cluster_probe = hnsw_seed_active ? 0 : [&]() -> int {
        if (params.n_cluster_probe > 4) return params.n_cluster_probe;   // explicit override
        if (!kmeans_) return params.n_cluster_probe;
        const uint32_t K = kmeans_->num_clusters();
        if (K < 64) return params.n_cluster_probe;                        // no 2-level built
        const int S = static_cast<int>(std::lround(std::sqrt(static_cast<double>(K))));
        return std::min(S, 32);   // clamp to nearest_2level's MAXP=32
    }();
    uint32_t active_cid = hnsw_seed_active ? 0u
                        : is_inner_product_ ? kmeans_->nearest_ip_fp16(ctx.q_rot.data())
                        : use_coarse_e ? kmeans_->nearest_2level(ctx.q_rot.data(), n_cluster_probe)
                                       : kmeans_->nearest_public(ctx.q_rot.data());
    AF_SUB(s2lv);

    // --- Phase 3: Tier-1 ADC query state ---
    // compute_residual_and_tier1: q_res = q_rot - centroid[active_cid],
    // then encodes q_res into int8 (127/max scale) for asymmetric distance.
    // q_sum = Σ q_int8[i]; used to recover signed dot from unsigned VNNI:
    //   signed_dot = 2 * sum_pos_bits - q_sum.
    AsymDistQueryState& adc = ctx.adc;
    adc.q_norm_sq = 0.f; adc.q_norm = 0.f; adc.q_sum = 0;
    float q_norm_sq = 0.f;
    const bool need_adc_state = (!use_coarse_e || use_sq8_e) && !hnsw_seed_active;
    if (!hnsw_seed_active) {
        ctx.q_res.resize(static_cast<size_t>(D));
        if (static_cast<int>(ctx.adc.q_int8.size()) < D)
            ctx.adc.q_int8.assign(static_cast<size_t>(D), int8_t(0));
    }
    if (need_adc_state) {
        compute_residual_and_tier1(
            ctx.q_rot.data(), kmeans_->centroid(active_cid), D,
            ctx.q_res.data(), adc.q_norm_sq, adc.q_int8.data(), adc.q_sum);
        adc.q_norm = std::sqrt(adc.q_norm_sq);
        q_norm_sq = adc.q_norm_sq;
    }
    const float inv_sqrt_D = hnsw_seed_active ? 0.f : (1.f / std::sqrt((float)D));

    AF_SUB(senc);
    const uint32_t initial_cid = active_cid;
    if (need_adc_state)
        ctx.q_res_init.assign(ctx.q_res.begin(), ctx.q_res.end());
    const float q_norm_sq_initial = q_norm_sq;

    std::shared_lock<std::shared_mutex> lock;
    if (acquire_graph_lock) {
        lock = std::shared_lock<std::shared_mutex>(graph_->mutex());
    }
    const size_t N = graph_->size();

    static const int env_pdsq8_direct_flat = []() -> int {
        const char* s = std::getenv("AF_PDSQ8_DIRECT");
        return s ? std::atoi(s) : 1;
    }();
    if (env_pdsq8_direct_flat != 0 && fp16_beam_build && !raw_flat_.empty() &&
        params.perdim_sq8 && params.hnsw_seed && hasHnswUpper() && is_angular_ &&
        !is_inner_product_ && !graph_->hasTombstones() && !graph_->hasAnyOverflow() &&
        params.beam_mode == BeamMode::FP16 && params.term_eps < 0.0f && params.term_eps_fp16 < 0.0f &&
        params.scan_reorder <= 0 && params.adaptive_ef_threshold < 0.0f && params.rerank_sq8 <= 0 &&
        params.angular_expand_n == 0 && params.rerank_factor >= 0 &&
        params.nbr_chunk <= 0 && params.max_visits <= 0 &&
        params.beam_rpq_filter_k == 0 && params.beam_rpq_gate_margin < 0.0f) {
        ensureRawPerDimU8();
        ensurePdsq8NbrBlocks();
        ensureUpperPdsq8Codes();
        if (raw_pdsq8_dmain_ > 0 && (raw_pdsq8_dmain_ % 64 == 0) && raw_pdsq8_dmain_ <= 256 &&
            raw_pdsq8_codes_.size() >= N * static_cast<size_t>(raw_pdsq8_dmain_) &&
            runPdsq8DirectOne(query, qdim, params, ctx, flat_ids, flat_dists)) {
            return;
        }
    }

    static const int env_raw_u8 = []() -> int {
        const char* s = std::getenv("AF_RAW_U8");
        return s ? std::atoi(s) : 1;
    }();
    if (env_raw_u8 != 0 && !is_angular_ && !is_inner_product_ && !raw_flat_.empty()) {
        ensureRawU8();
        if (has_raw_u8_ && raw_u8_dpad_ >= Draw && raw_u8_nsq_.size() >= N &&
            raw_s8_.size() >= N * static_cast<size_t>(raw_u8_dpad_)) {
            ctx.q_u8.resize(static_cast<size_t>(raw_u8_dpad_));
            const uint32_t* perm_ptr = (raw_u8_perm_.size() == static_cast<size_t>(Draw))
                ? raw_u8_perm_.data() : nullptr;
            q_u8_ok = try_quantize_query_u8_exact_perm(
                q_ptr, Draw, raw_u8_dpad_, perm_ptr, ctx.q_u8.data(),
                &q_u8_nsq, &q_u8_sum128, &q_u8_dpad_eff);
        }
    }

    // sq4u_active is read under the shared lock: buildSQ4U()/clear take the unique lock, so the store (stride, lo,
    // records) cannot change between this decision and its use below.
    const bool sq4u_active = params.sq4u && hnsw_seed_active && !use_fp16_beam && hasSQ4U() &&
                             params.finger_gate_factor < 0.f && params.beam_rpq_filter_k == 0;
    static const int env_sq4u_ip = []() -> int {
        const char* s = std::getenv("AF_SQ4U_IP");
        return s ? std::atoi(s) : 0;
    }();
    const bool sq4u_ip_active = sq4u_active && is_angular_ && (env_sq4u_ip != 0);
    const bool sq4u_proj_active = sq4u_active && has_sq4u_proj_ && sq4u_dim_ > 0 &&
                                  sq4u_proj_mat_.size() == static_cast<size_t>(sq4u_dim_) * Draw;
    if (may_skip_qrot_sq4u && !sq4u_proj_active && !skip_fp16_rpq) {
        ctx.q_rot.resize(static_cast<size_t>(D));
        AF_MARK();
        srht_->apply(q_ptr, ctx.q_rot.data());
        AF_SUB(srht);
    }
    if (params.sq4u && !sq4u_active) {
        static std::atomic<bool> sq4u_warned{false};
        if (!sq4u_warned.exchange(true))
            std::fprintf(stderr, "[arcflare] sq4u requested but not applicable (%s); using the SQ4 path\n",
                         !hnsw_seed_active ? "needs an active hnsw_seed"
                         : !hasSQ4U()      ? "index has no SQ4U store (buildSQ4U / mt_sq4u.bin)"
                                           : "FINGER gate / RPQ filter are not supported");
    }

    // Build cluster membership and cluster-neighbourhood tables once per index load.
    // Protected by std::call_once to be thread-safe for concurrent search() calls.
    // cluster_members_[cid]: list of node IDs assigned to cluster cid.
    // cluster_neighbors_[cid]: nearest CLUSTER_NBRS other clusters to cid
    //   (used for multi-probe seeding to cover n_probe neighbouring clusters).
    // WS-A: extracted to ensureClusterTables() so scan_tier (ScanTier.cpp) can
    // trigger the same one-time build via the shared cluster_members_once_ flag.
    if (!hnsw_seed_active) ensureClusterTables();
    if (sq4u_active) {
        ensureSq4uNbrBlocks();
        if (hnsw_seed_active) ensureUpperSq4uCodes();
    }

    // Per-dim zero-metadata SQ8 beam for angular FP16 indices (e.g. lastfm-64-dot).
    bool pdsq8_active = false;
    int pd_dmain = 0;
    float pdsq8_bias = 0.0f;
    float pdsq8_scale = 0.0f;
    alignas(64) int8_t q_pd_i8[256] = {};
    if (params.perdim_sq8 && use_fp16_beam && hnsw_seed_active && is_angular_ &&
        !is_inner_product_ && !raw_flat_.empty() && !graph_->hasTombstones() &&
        !graph_->hasAnyOverflow() && params.term_eps_fp16 < 0.0f && params.term_eps < 0.0f) {
        ensureRawPerDimU8();
        ensureUpperPdsq8Codes();
        pd_dmain = raw_pdsq8_dmain_;
        const bool pd_tail_ok = (pd_dmain >= Draw) || (Draw == pd_dmain + 1 && q_ptr[Draw - 1] == 0.0f);
        if (pd_dmain > 0 && (pd_dmain % 64 == 0) && pd_dmain <= 256 && pd_tail_ok &&
            raw_pdsq8_codes_.size() >= N * static_cast<size_t>(pd_dmain)) {
            const int d_act = std::min(Draw, pd_dmain);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
            constexpr int kPdQMax = 127;
#else
            constexpr int kPdQMax = 63;
#endif
            if (prepare_pdsq8_query(q_ptr, d_act, raw_pdsq8_lo_.data(), raw_pdsq8_step_.data(),
                                    kPdQMax, q_pd_i8, pdsq8_bias, pdsq8_scale)) {
                pdsq8_active = true;
            }
        }
    }

    auto dot_pdsq8_1x = [&](const uint8_t* p) __attribute__((always_inline)) -> int32_t {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (pd_dmain == 64) {
            return _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(
                _mm512_setzero_si512(),
                _mm512_load_si512(reinterpret_cast<const void*>(p)),
                _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8))));
        }
        __m512i acc = _mm512_setzero_si512();
        for (int off = 0; off < pd_dmain; off += 64) {
            acc = _mm512_dpbusd_epi32(
                acc,
                _mm512_load_si512(reinterpret_cast<const void*>(p + off)),
                _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + off)));
        }
        return _mm512_reduce_add_epi32(acc);
#elif defined(__AVX2__)
        const __m256i ones = _mm256_set1_epi16(1);
        __m256i acc = _mm256_setzero_si256();
        for (int off = 0; off < pd_dmain; off += 64) {
            const __m256i m0 = _mm256_maddubs_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(p + off)),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off)));
            const __m256i m1 = _mm256_maddubs_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(p + off + 32)),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off + 32)));
            acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_madd_epi16(m0, ones),
                                                         _mm256_madd_epi16(m1, ones)));
        }
        const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        const __m128i t = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
        return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, _MM_SHUFFLE(2, 3, 0, 1))));
#else
        int32_t dot = 0;
        for (int j = 0; j < pd_dmain; ++j)
            dot += static_cast<int32_t>(p[j]) * static_cast<int32_t>(q_pd_i8[j]);
        return dot;
#endif
    };
    auto eval_pdsq8_1x = [&](const uint8_t* p) __attribute__((always_inline)) -> float {
        return pdsq8_bias - pdsq8_scale * static_cast<float>(dot_pdsq8_1x(p));
    };
    auto eval_pdsq8_4x_ptrs = [&](const uint8_t* p0, const uint8_t* p1,
                                  const uint8_t* p2, const uint8_t* p3,
                                  float out[4]) __attribute__((always_inline)) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        if (pd_dmain == 64) {
            const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8));
            a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0)), vq);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1)), vq);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2)), vq);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3)), vq);
        } else {
            for (int off = 0; off < pd_dmain; off += 64) {
                const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + off));
                a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), vq);
                a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), vq);
                a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), vq);
                a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), vq);
            }
        }
        alignas(16) int32_t d4i[4];
        hsum4_i32_avx512(a0, a1, a2, a3, d4i);
        const __m128 vb = _mm_set1_ps(pdsq8_bias);
        const __m128 vs = _mm_set1_ps(pdsq8_scale);
        const __m128 vd = _mm_sub_ps(vb, _mm_mul_ps(vs, _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d4i)))));
        _mm_storeu_ps(out, vd);
#elif defined(__AVX2__)
        const __m256i ones = _mm256_set1_epi16(1);
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        for (int off = 0; off < pd_dmain; off += 64) {
            const __m256i vq0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off));
            const __m256i vq1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off + 32));
            auto step64 = [&](const uint8_t* ptr, __m256i& acc) __attribute__((always_inline)) {
                const __m256i m0 = _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ptr + off)),      vq0);
                const __m256i m1 = _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ptr + off + 32)), vq1);
                acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_madd_epi16(m0, ones), _mm256_madd_epi16(m1, ones)));
            };
            step64(p0, a0);
            step64(p1, a1);
            step64(p2, a2);
            step64(p3, a3);
        }
        alignas(16) int32_t d4i[4];
        hsum4_i32_avx2(a0, a1, a2, a3, d4i);
        const __m128 vb = _mm_set1_ps(pdsq8_bias);
        const __m128 vs = _mm_set1_ps(pdsq8_scale);
        const __m128 vd = _mm_sub_ps(vb, _mm_mul_ps(vs, _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d4i)))));
        _mm_storeu_ps(out, vd);
#else
        out[0] = eval_pdsq8_1x(p0);
        out[1] = eval_pdsq8_1x(p1);
        out[2] = eval_pdsq8_1x(p2);
        out[3] = eval_pdsq8_1x(p3);
#endif
    };

    using Entry = std::pair<float, uint32_t>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> cand_q;
    std::priority_queue<float> dk_tracker;
    BeamPool& lp = ctx.lp;
    ctx.results.clear();
    if (ctx.results.capacity() < static_cast<size_t>(k_beam * 30))
        ctx.results.reserve(static_cast<size_t>(k_beam * 30));
    auto& results = ctx.results;

    const size_t visit_budget = (max_visits > 0)
        ? static_cast<size_t>(max_visits)
        : std::numeric_limits<size_t>::max();
    size_t n_visits = 0;

    const int ef_env = params.ef;
    int lp_ef = (ef_env > 0) ? ef_env
              : (max_visits > 0 ? std::max(k_beam * 4, max_visits)
                                : std::max(k_beam * 16, 128));
    if (lp_ef < k_out) lp_ef = k_out;

    // --- Phase 4: Visited set initialisation ---
    const size_t vis_words = (static_cast<size_t>(N) + 63) / 64;
    bool use_vis_ht = VisitedHashTable::enabled() && use_batch_e && hnsw_seed_active &&
                      params.angular_expand_n == 0 && params.adaptive_ef_threshold < 0.0f &&
                      params.term_eps_fp16 < 0.0f && !params.implicit_rerank &&
                      !ctx.sq4u_trace && !graph_->hasAnyOverflow() &&
                      (pdsq8_active || sq4u_active) &&
                      (vis_words >= 32768ULL) && (lp_ef <= 48);
    if (use_vis_ht) {
        const size_t ht_cap = (lp_ef <= 24) ? 2048 : 4096;
        ctx.vis_ht.reset(ht_cap);
    } else {
        if (ctx.vis.size() != vis_words) {
            ctx.vis.assign(vis_words, 0ULL);
        } else {
            for (uint32_t id : ctx.vis_list) ctx.vis[id >> 6] = 0ULL;
        }
        ctx.vis_list.clear();
        if (ctx.vis_list.capacity() < 16384) ctx.vis_list.reserve(16384);
    }
    auto ensure_vis_room = [&](size_t extra) __attribute__((always_inline)) {
        if (use_vis_ht && !ctx.vis_ht.can_fit(extra)) [[unlikely]] {
            ctx.vis_ht.spill_to_bitset(vis_words, ctx.vis, ctx.vis_list);
            use_vis_ht = false;
        }
    };
    auto is_visited = [&](uint32_t id) -> bool {
        if (use_vis_ht) return ctx.vis_ht.contains(id);
        return (ctx.vis[id >> 6] >> (id & 63)) & 1ULL;
    };
    auto check_and_mark_visited = [&](uint32_t id) __attribute__((always_inline)) -> bool {
        if (use_vis_ht) return ctx.vis_ht.check_and_mark(id);
        const uint64_t bit = 1ULL << (id & 63);
        uint64_t& word = ctx.vis[id >> 6];
        if (word & bit) return true;
        word |= bit;
        ctx.vis_list.push_back(id);
        return false;
    };
    auto mark_visited = [&](uint32_t id) {
        if (use_vis_ht) {
            ensure_vis_room(1);
            if (use_vis_ht) { ctx.vis_ht.check_and_mark(id); return; }
        }
        ctx.vis_list.push_back(id);  // before the bit: a throwing push_back must not leave an unrecorded set bit
        ctx.vis[id >> 6] |= 1ULL << (id & 63);
    };
    float d_k = std::numeric_limits<float>::infinity();
    // Angular: ef < max_edges causes a recall cliff because the beam frontier
    // cannot hold all neighbors of each expanded node (max_edges slots), so
    // the bridge node at rank max_edges-1 is never expanded and the true NN is
    // unreachable.  Clamp lp_ef to max_edges so the bridge is always expanded.
    // L2 is unaffected; only the angular (inner-product) path hits this cliff.
    // RPQ (QCB) is exempt: measured on glove-100 M96, no cliff under QCB (recall is
    // monotone down to ef=16) because the result_expansion*k rerank pool is
    // independent of ef; the clamp only blocked the lower-recall end of the Pareto front.
    if (is_angular_ && params.beam_mode != BeamMode::RPQ && !hnsw_seed_active && lp_ef < (int)prop_.max_edges)
        lp_ef = (int)prop_.max_edges;
    if (use_batch_e) lp.reset(lp_ef, params.pool_extra);
    // Non-batch (cand_q) beam: the enqueue bound must track the lp_ef-th best
    // visited node (HNSW candidate-set semantics), not the k-th. k_beam==k
    // over-prunes exploration to a near-greedy walk and caps recall regardless
    // of ef (observed on glove-25: recall saturates at 0.977 from ef>=256).
    if (!use_batch_e && lp_ef > k_beam) k_beam = lp_ef;

    int adc_cache_hand = 1;
    if (need_adc_state) {
        ctx.adc_int8.resize(static_cast<size_t>(ASYMDIST_SLOTS) * static_cast<size_t>(D));
        for (auto& m : ctx.adc_meta) m.cid = UINT32_MAX;
        ctx.adc_meta[0] = {active_cid, adc.q_norm_sq, adc.q_norm, adc.q_sum};
        std::memcpy(ctx.adc_int8.data(), adc.q_int8.data(), static_cast<size_t>(D));
    }

    // adc_dist: Tier-1 asymmetric distance estimate using RaBitQ scaling.
    //   t1 = Σ q_int8[i] * sign_x[i]  (tier1_adc_fast_d via VNNI/AVX2)
    //   IP_est = ||q|| * ||x|| * √(π/2) * t1 / (127 * √D)
    //   dist²  = ||q||² + ||x||² - 2 * IP_est
    // RABITQ_SCALE = √(π/2) ≈ 1.2533 corrects for the expected magnitude of a
    // 1-bit sign encoding of a Gaussian-distributed rotated component.
    // B3 Phase 1 (1a): per-vector RaBitQ scale. When the mt_rabitq_x0 sidecar is present (and
    // not disabled via AF_RABITQ_X0=0), the constant norm_x·√(π/2) is replaced by the node's
    // x_over_x0 = ‖r_x‖/x₀ (unbiased estimator). Absent ⇒ the exact legacy constant path
    // (bit-identical). Node-indexed (id must be the graph node, not centroid_id).
    static const bool rabitq_x0_env_off = []() {
        const char* e = getenv("AF_RABITQ_X0"); return e && e[0] == '0';
    }();
    const bool rabitq_x0_active = hasRabitqX0() && !rabitq_x0_env_off;
    auto adc_dist = [&](uint32_t node_id, const VectorRecordConstView& rec) -> float {
        if (is_inner_product_ && (size_t)node_id * Draw + Draw <= raw_flat_.size())
            return -ip_f32_fp16(q_ptr, raw_flat_.data() + (size_t)node_id * Draw, Draw);
        float norm_x = fp16_to_float(rec.norm_fp16());
        float t1 = tier1_adc_fast_d(adc.q_int8.data(), rec.tier1(), adc.q_sum, D);
        float scale = (rabitq_x0_active && node_id < rabitq_x0_.size())
                          ? rabitq_x0_[node_id]          // x_over_x0 = ‖r_x‖/x₀ (unbiased)
                          : norm_x * RABITQ_SCALE;        // legacy constant (bit-identical)
        float t1_ip = adc.q_norm * scale * t1 * inv_sqrt_D / 127.f;
        return adc.q_norm_sq + norm_x * norm_x - 2.0f * t1_ip;
    };

    // Forward-declared here so maybe_rebuild_adc can capture them by reference.
    // Assigned in Phase 6 (SQ8 query encoding) below.
    float q_max_sq8 = 0.f, q_nsq_sq8 = 0.f;
    int32_t q_sq8_sum = 0;  // Σ ctx.q_sq8[d]; needed for SQ4 asymmetric distance

    // maybe_rebuild_adc: switches the ADC query state when the active centroid changes.
    // ASYMDIST_SLOTS cached states avoid recomputing residuals for recently seen clusters.
    // Cache miss: recompute residual q_rot - centroid[cid] → int8 encoding, then
    // store in a round-robin slot for future reuse within the same query.
    auto maybe_rebuild_adc = [&](uint32_t cid) {
        if (cid == active_cid) return;
        for (int s = 0; s < ASYMDIST_SLOTS; ++s) {
            if (ctx.adc_meta[s].cid == cid) {
                active_cid    = cid;
                q_norm_sq     = ctx.adc_meta[s].q_norm_sq;
                adc.q_norm_sq = ctx.adc_meta[s].q_norm_sq;
                adc.q_norm    = ctx.adc_meta[s].q_norm;
                adc.q_sum     = ctx.adc_meta[s].q_sum;
                std::memcpy(adc.q_int8.data(),
                            ctx.adc_int8.data() + static_cast<size_t>(s) * static_cast<size_t>(D),
                            static_cast<size_t>(D));
                return;
            }
        }
        active_cid = cid;
        compute_residual_and_tier1(
            ctx.q_rot.data(), kmeans_->centroid(active_cid), D,
            ctx.q_res.data(), adc.q_norm_sq, adc.q_int8.data(), adc.q_sum);
        adc.q_norm = std::sqrt(adc.q_norm_sq);
        q_norm_sq = adc.q_norm_sq;
        const int slot = adc_cache_hand;
        adc_cache_hand = (adc_cache_hand + 1) % ASYMDIST_SLOTS;
        ctx.adc_meta[slot] = {cid, adc.q_norm_sq, adc.q_norm, adc.q_sum};
        std::memcpy(ctx.adc_int8.data() + static_cast<size_t>(slot) * static_cast<size_t>(D),
                    adc.q_int8.data(), static_cast<size_t>(D));
    };

    if (need_adc_state) {
        ctx.t2_lut.resize(static_cast<size_t>(M_PQ) * 256);
        build_tier2_lut_fast_m(ctx.q_res_init.data(), M_PQ,
                               tier2_codebook_T_.data(),
                               ctx.t2_lut.data());
    }

    // BeamPool for all d_eff: the old d_eff >= 128 gate predates the fp16-exact
    // beam; at small d_eff the legacy cand_q path degenerates to seeds-only
    // (glove-25: hops=0, recall capped by np coverage at 0.977 regardless of ef).
    // RoutingPQ is still built and used for coarse_dist seeding regardless.
    const bool use_batch = hasRoutingPQ() && batch_routing_build;

    // --- Phase 5: Build routing LUT ---
    // RoutingPQ (K=16): packed uint8 LUT for vpshufb batch scoring.
    // dist_lut mode encodes L2² directly; IP mode needs per-node norm_sq.
    // use_rpq_neg_ip (QCB v2 angular): encodes -IP(q, x_hat) directly (unit vectors, no norm_sq needed).
    float q_ns_batch = 0.f;
    const bool use_dist_lut   = use_batch && dist_lut_build && !is_inner_product_;
    const bool use_rpq_neg_ip = may_skip_qrot_rpq && is_angular_ && !is_inner_product_;
    const bool use_direct_lut = use_dist_lut || use_rpq_neg_ip;
    // Build RoutingPQ LUT when BeamPool is active OR when RoutingPQ drives coarse seeding
    // (use_batch=false but hasRoutingPQ=true).  Without this, ctx.batch_ip is empty and
    // batch_dist1/routingPQDist would access a zero-size buffer → segfault.
    const bool need_routing_lut = use_batch || hasRoutingPQ();
    if (need_routing_lut && !skip_fp16_rpq && !sq4u_active) {
        ctx.batch_ip.resize((size_t)routingPQM() * ROUTING_PQ_K);
        AF_MARK();
        if (may_skip_qrot_rpq) {
            q_ns_batch = buildGlobalLUT16FromPrepared(
                q_ptr, q_ptr, ctx.batch_lut, ctx, ctx.batch_ip.data(),
                use_dist_lut && !use_rpq_neg_ip, use_rpq_neg_ip);
        } else {
            q_ns_batch = buildGlobalLUT16(query, qdim, ctx.batch_lut, ctx, ctx.batch_ip.data(), use_dist_lut);
        }
        AF_SUB(lut);
    }
    // --- Phase 6: SQ8 query encoding ---
    // sq8_encode_sym: per-vector max-abs scale → int8 ∈ [-127, 127].
    // Encodes q_rot; q_nsq_sq8 = ||q_rot||².
    // Runtime beam mode selection: Auto picks fp16 > sq8 > sq4 > sq2 by availability.
    // Explicit BeamMode forces the requested quantization regardless of fp16 availability.
    // can_fp16 / can_sq8 were computed above alongside use_fp16_beam.
    const bool can_sq4      = sq4_routing_build && hasSQ4();
    // SQ2 beam requires enough subspaces for meaningful proximity signal.
    // routing_pq_m=16 (SIFT-128) → 32-bit codes, too coarse (-4% QPS vs SQ4).
    // routing_pq_m=128 (GIST-960) → 256-bit codes, +69% QPS vs fp16 at same recall.
    const bool can_sq2      = sq2_routing_build && hasSQ2() && routing_pq_m_ >= 32;

    // fp16 beam disables SQ8 encoding: seeds are fp16-rescored anyway and
    // sq8_encode + tier-2 LUT build per query is redundant overhead.
    const bool use_sq8      = use_batch && can_sq8 &&
                              (params.beam_mode == BeamMode::SQ8 ||
                               (params.beam_mode == BeamMode::Auto && !use_fp16_beam));
    // SQ8 beam: L2²(norm_x) = 2(1-cos), valid for Angular. sq8Dist≈ADC asymmetric.
    const bool use_sq8_beam = use_sq8;
    // SQ4/SQ2: same angular validity as SQ8 (L2² on SRHT-rotated unit vectors).
    const bool use_sq4_beam = use_batch && can_sq4 &&
                              (params.beam_mode == BeamMode::SQ4 ||
                               (params.beam_mode == BeamMode::Auto && !use_fp16_beam && !use_sq8));
    const bool use_sq2_beam = use_batch && can_sq2 &&
                              (params.beam_mode == BeamMode::SQ2 ||
                               (params.beam_mode == BeamMode::Auto && !use_fp16_beam && !use_sq8 && !use_sq4_beam));
    // QCB: RoutingPQ-only traversal (see BeamMode::RPQ). The other use_* flags are all false for it
    // (their beam_mode/Auto conditions exclude RPQ), so the coarse RPQ block-scoring branch runs.
    const bool use_rpq_beam = use_batch && params.beam_mode == BeamMode::RPQ;
    if (params.beam_mode == BeamMode::RPQ && !use_batch) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            std::fprintf(stderr, "[arcflare] beam_mode=rpq requested but the index has no RoutingPQ batch path; "
                                 "falling back to the default beam\n");
    }
    // q_max_sq8 / q_nsq_sq8 forward-declared before maybe_rebuild_adc (which captures them).
    const bool need_sq8_q = (use_sq8 || (use_sq4_beam && !sq4u_active) || use_sq2_beam ||
                              (params.rerank_sq8 > 0 && use_batch)) && hasSQ8();
    if (need_sq8_q) {
        ctx.q_sq8.assign((size_t)sq8_dim_align_, 0);
        q_max_sq8 = sq8_encode_sym(ctx.q_rot.data(), ctx.q_sq8.data(), D);
        for (int d = 0; d < D; ++d) q_nsq_sq8 += ctx.q_rot[d] * ctx.q_rot[d];
        if (can_sq4 || can_sq2) {
            for (int d = 0; d < D; ++d) q_sq8_sum += (int32_t)ctx.q_sq8[d];
        }
    }
    auto sq8_dist1 = [&](uint32_t id) -> float {
        return sq8Dist(id, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8);
    };
    auto sq4_dist1 = [&](uint32_t id) -> float {
        return sq4Dist(id, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, q_sq8_sum);
    };
    auto sq2_dist1 = [&](uint32_t id) -> float {
        return sq2Dist(id, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, q_sq8_sum);
    };
    // SQ4U query: half-step integer query in [even|odd]-per-chunk order, plus sum qq^2. The natural-order copy lives
    // in the tail of the same buffer (no per-query allocation).
    int32_t q_sq4u_qq2 = 0;
    float   q_sq4u_ip_bias = 0.f;
    float   q_sq4u_ip_scale = 0.f;
    if (sq4u_active) {
        const int udim = sq4u_proj_active ? sq4u_dim_ : D;
        const float* q_u = ctx.q_rot.data();
        if (sq4u_proj_active) {
            if (preproj_sq4u != nullptr) {
                q_u = preproj_sq4u;
            } else {
                ctx.q_sq4u_proj.resize(static_cast<size_t>(udim));
                sq4uProjectQuery(q_ptr, ctx.q_sq4u_proj.data(),
                                 q_u8_ok ? ctx.q_u8.data() : nullptr,
                                 q_u8_ok ? q_u8_dpad_eff : -1);
                q_u = ctx.q_sq4u_proj.data();
            }
        }
        ctx.q_sq4u.resize(static_cast<size_t>(2) * sq4u_stride_ + static_cast<size_t>(udim));
        if (sq4u_ip_active) {
            sq4u::prepare_query_ip(q_u, udim, sq4u_lo_.data(), sq4u_step_, sq4u_stride_,
                                   ctx.q_sq4u.data() + static_cast<size_t>(2) * sq4u_stride_,
                                   ctx.q_sq4u.data(), &q_sq4u_ip_bias, &q_sq4u_ip_scale);
        } else {
            sq4u::prepare_query(q_u, udim, sq4u_lo_.data(), sq4u_step_, sq4u_stride_,
                                ctx.q_sq4u.data() + static_cast<size_t>(2) * sq4u_stride_,
                                ctx.q_sq4u.data(), &q_sq4u_qq2);
        }
    }
    auto batch_dist1 = [&](uint32_t id) -> float {
        if (use_sq8 && !use_fp16_beam) return sq8_dist1(id);
        if (use_direct_lut) return routingPQDistL2(id, ctx.batch_ip.data());
        return routingPQDist(id, ctx.batch_ip.data(), q_ns_batch);
    };
    auto coarse_dist = [&](uint32_t id) -> float { return batch_dist1(id); };
    // use_coarse: true when RoutingPQ drives seeding.
    const bool use_coarse = use_batch || hasRoutingPQ();

    // B3 Phase 2 (2a): implicit rerank — batch beams whose pool distances are APPROXIMATE
    // (SQ4/SQ8/coarse). fp16 batch already stores exact distances (its end-rerank is a no-op),
    // so implicit is redundant there. Requires an fp16 store. Declared at function scope because
    // both the batch beam loop and the post_dabs rerank block read it.
    // QCB never computes exact distances during traversal, so implicit rerank is off for it.
    const bool implicit_active = params.implicit_rerank && use_batch && !use_fp16_beam
                                 && !use_rpq_beam && !raw_flat_.empty();

    AF_ADD(setup);

    const int coarse_seeds_env = params.seeds;
    // In batch/coarse mode, honor prop_.n_cluster_seeds (set at build time).
    // The old fallback of 32 was too small for high-dimensional angular datasets
    // (e.g. GloVe-100: ~4700 members/cluster, top-32 misses many true neighbors).
    const int coarse_seeds_default = (params.n_cluster_seeds > 0) ? params.n_cluster_seeds
                                                                   : prop_.n_cluster_seeds;
    const int N_CLUSTER_SEEDS =
        use_coarse ? (coarse_seeds_env > 0 ? coarse_seeds_env : coarse_seeds_default)
                   : coarse_seeds_default;
    const bool batch_angular = is_angular_ && use_coarse;
    // For angular in batch/coarse mode (RoutingPQ), use n_cluster_probe as the default
    // probe count so that nearest_n_fp16 scans the same number of clusters as the
    // 2-level quantizer used to find initial_cid.  The old default of 1 caused
    // catastrophically low recall for large K (K=1024: 9%) because only one cluster
    // was seeded instead of the n_cluster_probe clusters the caller requested.
    const int angular_default = batch_angular ? n_cluster_probe : 20;
    const int n_probe = (params.n_probe > 0) ? params.n_probe
                                             : (is_angular_ ? angular_default : 3);

    // --- Phase 7: Seeding ---
    // Inserts initial candidates into the beam pool before the main loop.
    //
    // graph_entry mode: score pre-selected entry_points directly; skip cluster routing.
    // Standard mode: probe n_probe nearest clusters, score members with coarse_dist
    //   (RoutingPQ batch dist or ADC tier-2), sort, and insert top seeds.
    //   Angular + seed_cap_topk: use nth_element within each cluster to select
    //   top seeds_per_cluster instead of taking a contiguous prefix — avoids
    //   bias toward nodes ordered early in the cluster members list.
    // n_probe < 0: bypass K-means cluster seeding, seed directly from global entry_points.
    // ArcFlare's graph is built with IVF-assisted Vamana, so it lacks the long-range
    // cross-cluster edges that HNSW uses for navigation. Benchmarks confirm that
    // graph-only entry from 32 distributed entry_points_ cannot route to true NNs
    // across cluster boundaries (recall stalls at ~0.015 even at ef=5000).
    // The d_eff<=48 auto-bypass was removed: IVF centroid routing is required for recall.
    // graph_entry scores seeds with coarse_dist() == routingPQDist(), which reads
    // routing_pq_codes_ — empty when the RoutingPQ sidecars are absent (e.g. missing at
    // loadMultiTier), so without RoutingPQ fall back to the standard cluster seeding
    // below (n_probe < 0 then resolves to the default probe count, like n_probe == 0).
    const bool graph_entry = (params.n_probe < 0) && hasRoutingPQ();
    assert(!hnsw_seed_active || use_fp16_beam || sq4u_active || (use_sq4_beam && !ctx.q_sq8.empty()) || use_rpq_beam);
    if (hnsw_seed_active) {
        // B1: hnswlib upper-layer phase on FP16/RAW_U8/CSQ8/SQ4U/SQ4 or RoutingPQ ADC, then ONE level-0 beam entry.
        auto alive = [&](uint32_t id) { return id < N && !graph_->isTombstone(id); };
        auto fp16_d1 = [&](uint32_t id) -> float {
            if ((size_t)id * Draw + Draw <= raw_flat_.size())
                return eval_raw_1x(id);
            return std::numeric_limits<float>::infinity();
        };
        // One quantizer for every distance in the pool: switch descent and fallback together.
        auto seed_d1 = [&](uint32_t id) -> float {
            if (pdsq8_active) {
                return (id < N)
                    ? eval_pdsq8_1x(raw_pdsq8_codes_.data() + static_cast<size_t>(id) * static_cast<size_t>(pd_dmain))
                    : std::numeric_limits<float>::infinity();
            }
            if (use_fp16_beam) return fp16_d1(id);
            if (sq4u_active)   {
                ++n_sq4u;
                return sq4u_ip_active
                    ? sq4uDist1Ip(id, ctx.q_sq4u.data(), q_sq4u_ip_bias, q_sq4u_ip_scale)
                    : sq4uDist1(id, ctx.q_sq4u.data(), q_sq4u_qq2);
            }
            if (use_rpq_beam)  return batch_dist1(id);
            return sq4_dist1(id);
        };
        static const bool env_upper_dense = []() -> bool {
            const char* s = std::getenv("AF_UPPER_DENSE");
            return !s || std::atoi(s) != 0;
        }();
        HnswUpper::DescendResult r;
        if (pdsq8_active) {
            const int pd_cl = std::min(4, pd_dmain / 64);
            if (env_upper_dense && hnsw_upper_.hasDense() &&
                upper_pdsq8_codes_.size() >= hnsw_upper_.dense().uid_to_gid.size() * static_cast<size_t>(pd_dmain)) {
                const uint8_t* up_base = upper_pdsq8_codes_.data();
                auto pd_d1 = [&](uint32_t uid) -> float {
                    return eval_pdsq8_1x(up_base + static_cast<size_t>(uid) * static_cast<size_t>(pd_dmain));
                };
                auto pf_pd = [&](uint32_t uid) {
                    const uint8_t* p = up_base + static_cast<size_t>(uid) * static_cast<size_t>(pd_dmain);
                    for (int cl = 0; cl < pd_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                };
                auto pd_dN = [&](const uint32_t* uids, int cnt, float* out) {
                    int k = 0;
                    for (; k + 4 <= cnt; k += 4) {
                        eval_pdsq8_4x_ptrs(up_base + static_cast<size_t>(uids[k])     * static_cast<size_t>(pd_dmain),
                                           up_base + static_cast<size_t>(uids[k + 1]) * static_cast<size_t>(pd_dmain),
                                           up_base + static_cast<size_t>(uids[k + 2]) * static_cast<size_t>(pd_dmain),
                                           up_base + static_cast<size_t>(uids[k + 3]) * static_cast<size_t>(pd_dmain),
                                           out + k);
                    }
                    for (; k < cnt; ++k) out[k] = pd_d1(uids[k]);
                };
                r = hnsw_upper_.descendDenseBatch(pd_d1, pd_dN, pf_pd);
            } else {
                const uint8_t* pd_base = raw_pdsq8_codes_.data();
                auto pd_d1 = [&](uint32_t id) -> float {
                    if (id < N)
                        return eval_pdsq8_1x(pd_base + static_cast<size_t>(id) * static_cast<size_t>(pd_dmain));
                    return std::numeric_limits<float>::infinity();
                };
                auto pf_pd = [&](uint32_t id) {
                    if (id < N) {
                        const uint8_t* p = pd_base + static_cast<size_t>(id) * static_cast<size_t>(pd_dmain);
                        for (int cl = 0; cl < pd_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                    }
                };
                auto pd_dN = [&](const uint32_t* ids, int cnt, float* out) {
                    int k = 0;
                    for (; k + 4 <= cnt; k += 4) {
                        eval_pdsq8_4x_ptrs(pd_base + static_cast<size_t>(ids[k])     * static_cast<size_t>(pd_dmain),
                                           pd_base + static_cast<size_t>(ids[k + 1]) * static_cast<size_t>(pd_dmain),
                                           pd_base + static_cast<size_t>(ids[k + 2]) * static_cast<size_t>(pd_dmain),
                                           pd_base + static_cast<size_t>(ids[k + 3]) * static_cast<size_t>(pd_dmain),
                                           out + k);
                    }
                    for (; k < cnt; ++k) out[k] = pd_d1(ids[k]);
                };
                r = hnsw_upper_.descendBatch(pd_d1, pd_dN, pf_pd, alive);
            }
        } else if (use_fp16_beam) {
            const int fp16_cl = std::min(4, q_u8_ok ? ((q_u8_dpad_eff + 63) / 64) : ((Draw * 2 + 63) / 64));
            auto pf_fp16 = [&](uint32_t id) {
                if (q_u8_ok) {
                    if (id < N) {
                        const int8_t* p = raw_s8_.data() + static_cast<size_t>(id) * raw_u8_dpad_;
                        for (int cl = 0; cl < fp16_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                    }
                    return;
                }
                if ((size_t)id * Draw + Draw <= raw_flat_.size()) {
                    const uint16_t* p = raw_flat_.data() + (size_t)id * Draw;
                    for (int cl = 0; cl < fp16_cl; ++cl) __builtin_prefetch(p + 32 * cl, 0, 1);
                }
            };
            auto fp16_dN = [&](const uint32_t* ids, int cnt, float* out) {
                int k = 0;
                for (; k + 4 <= cnt; k += 4)
                    eval_raw_4x(ids + k, out + k);
                for (; k < cnt; ++k) out[k] = fp16_d1(ids[k]);
            };
            r = hnsw_upper_.descendBatch(fp16_d1, fp16_dN, pf_fp16, alive);
        } else if (sq4u_active) {
            const int sq4u_cl = std::min(4, (sq4u_stride_ + 63) / 64);
            if (env_upper_dense && !graph_->hasTombstones() && hnsw_upper_.hasDense() &&
                upper_sq4u_codes_.size() >= hnsw_upper_.dense().uid_to_gid.size() * static_cast<size_t>(sq4u_stride_)) {
                const uint8_t* up_base = upper_sq4u_codes_.data();
                auto pf_sq4u = [&](uint32_t uid) {
                    const uint8_t* p = up_base + static_cast<size_t>(uid) * static_cast<size_t>(sq4u_stride_);
                    for (int cl = 0; cl < sq4u_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                };
                auto sq4u_d1 = [&](uint32_t uid) {
                    return sq4u_ip_active
                        ? sq4uDist1IpBase(up_base, uid, ctx.q_sq4u.data(), q_sq4u_ip_bias, q_sq4u_ip_scale)
                        : sq4uDist1Base(up_base, uid, ctx.q_sq4u.data(), q_sq4u_qq2);
                };
                auto sq4u_dN = [&](const uint32_t* uids, int cnt, float* out) {
                    if (sq4u_ip_active)
                        sq4uDistNIpBase(up_base, uids, cnt, ctx.q_sq4u.data(), q_sq4u_ip_bias, q_sq4u_ip_scale, out);
                    else
                        sq4uDistNBase(up_base, uids, cnt, ctx.q_sq4u.data(), q_sq4u_qq2, out);
                };
                r = hnsw_upper_.descendDenseBatch(sq4u_d1, sq4u_dN, pf_sq4u);
            } else {
                auto pf_sq4u = [&](uint32_t id) {
                    if (id < N) {
                        const uint8_t* p = sq4uAt(id);
                        for (int cl = 0; cl < sq4u_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                    }
                };
                auto sq4u_d1 = [&](uint32_t id) {
                    return sq4u_ip_active
                        ? sq4uDist1Ip(id, ctx.q_sq4u.data(), q_sq4u_ip_bias, q_sq4u_ip_scale)
                        : sq4uDist1(id, ctx.q_sq4u.data(), q_sq4u_qq2);
                };
                auto sq4u_dN = [&](const uint32_t* ids, int cnt, float* out) {
                    if (sq4u_ip_active)
                        sq4uDistNIp(ids, cnt, ctx.q_sq4u.data(), q_sq4u_ip_bias, q_sq4u_ip_scale, out);
                    else
                        sq4uDistN(ids, cnt, ctx.q_sq4u.data(), q_sq4u_qq2, out);
                };
                r = hnsw_upper_.descendBatch(sq4u_d1, sq4u_dN, pf_sq4u, alive);
            }
        }
        else if (use_rpq_beam) {
            const int rpq_cl = std::min(2, (routingPQM() + 63) / 64);
            auto pf_rpq = [&](uint32_t id) {
                if (id < N && !routing_pq_codes_.empty()) {
                    const uint8_t* p = routing_pq_codes_.data() + static_cast<size_t>(id) * routing_pq_m_;
                    for (int cl = 0; cl < rpq_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                }
            };
            auto rpq_d1 = [&](uint32_t id) { return batch_dist1(id); };
            auto rpq_dN = [&](const uint32_t* ids, int cnt, float* out) {
                for (int k = 0; k < cnt; ++k) out[k] = batch_dist1(ids[k]);
            };
            r = hnsw_upper_.descendBatch(rpq_d1, rpq_dN, pf_rpq, alive);
        }
        else                   r = hnsw_upper_.descend([&](uint32_t id) { return sq4_dist1(id); }, alive);
        ctx.stats.hnsw_seed_evals = r.evals;
        if (sq4u_active) n_sq4u += r.evals;
        if (r.id == HnswUpper::kNone) {      // every upper node is tombstoned: best live global entry point
            float bd = std::numeric_limits<float>::infinity();
            for (uint32_t ep : entry_points_) {
                if (!alive(ep)) continue;
                const float d = seed_d1(ep);
                if (d < bd) { bd = d; r.id = ep; r.dist = d; }
            }
            for (uint32_t id = 0; r.id == HnswUpper::kNone && id < N; ++id)
                if (alive(id)) { r.id = id; r.dist = seed_d1(id); }
        }
        ctx.stats.hnsw_seed_id = r.id;
        ctx.stats.hnsw_seed_dist = r.dist;
        if (r.id != HnswUpper::kNone) {
            mark_visited(r.id);
            lp.insert(r.id, r.dist);
        }
        goto seeds_done;
    }
    if (graph_entry) {
        auto& scored = ctx.scored;
        scored.clear();
        for (uint32_t ep : entry_points_) {
            if (ep >= N || graph_->isTombstone(ep)) continue;
            scored.push_back({coarse_dist(ep), ep});
        }
        if (scored.empty() && N > 0) scored.push_back({coarse_dist(0u), 0u});
        std::sort(scored.begin(), scored.end(),
                  [](const SeedScore& a, const SeedScore& b){ return a.score < b.score; });
        for (const auto& s : scored) {
            if (is_visited(s.id)) continue;
            mark_visited(s.id);
            if (use_batch) lp.insert(s.id, s.score);
            else                cand_q.push({s.score, s.id});
        }
        goto seeds_done;
    }
    {
        auto& probe_clusters = ctx.probe_clusters;
        probe_clusters.clear();
        // Exact top-n_probe clusters via exhaustive fp16 centroid scan.
        // For K=256 this is ~2μs but guarantees truly nearest clusters,
        // avoiding coverage gaps from "neighbors of initial_cid" expansion.
        if (use_coarse_e && n_probe > 1 && kmeans_ &&
            kmeans_->num_clusters() >= static_cast<uint32_t>(n_probe)) {
            probe_clusters.resize(static_cast<size_t>(n_probe));
            // Only populate probe_dists when adaptive_probe_ratio or weighted_seed_budget is active.
            float* pd_out = nullptr;
            if (params.adaptive_probe_ratio > 0.0f || params.weighted_seed_budget) {
                auto& probe_dists = ctx.probe_dists;
                probe_dists.resize(static_cast<size_t>(n_probe));
                pd_out = probe_dists.data();
            } else {
                ctx.probe_dists.clear();
            }
            if (is_inner_product_)
                kmeans_->nearest_n_ip_fp16(ctx.q_rot.data(), n_probe,
                                           probe_clusters.data(), pd_out);
            else
                kmeans_->nearest_n_fp16(ctx.q_rot.data(), n_probe,
                                        probe_clusters.data(), pd_out);
        } else {
            probe_clusters.push_back(initial_cid);
            if (initial_cid < cluster_neighbors_.size()) {
                for (uint32_t c2 : cluster_neighbors_[initial_cid]) {
                    if (static_cast<int>(probe_clusters.size()) >= n_probe) break;
                    probe_clusters.push_back(c2);
                }
            }
        }

        // Adaptive n_probe: trim tail probe clusters whose centroid distance exceeds
        // dist[0] * (1 + adaptive_probe_ratio).  Only active when probe_dists was
        // populated (use_coarse_e && n_probe > 1) and ratio > 0.
        if (params.adaptive_probe_ratio > 0.0f && !ctx.probe_dists.empty() &&
            probe_clusters.size() > 1 && !(is_inner_product_ && ctx.probe_dists[0] <= 0.f)) {
            const float* pd = ctx.probe_dists.data();
            const float threshold = pd[0] * (1.0f + params.adaptive_probe_ratio);
            size_t keep = 1;
            while (keep < probe_clusters.size() &&
                   keep < ctx.probe_dists.size() &&
                   pd[keep] <= threshold)
                ++keep;
            if (keep < probe_clusters.size())
                probe_clusters.resize(keep);
        }

        auto& scored = ctx.scored;
        scored.clear();
        {
            const uint32_t K_clust_pre = kmeans_ ? kmeans_->num_clusters() : 0;
            const size_t avg_sz_pre = (N > 0 && K_clust_pre > 0)
                ? N / static_cast<size_t>(K_clust_pre) : 200;
            const size_t need = static_cast<size_t>(n_probe) * avg_sz_pre;
            if (scored.capacity() < need) scored.reserve(need);
        }

        if (is_angular_ && !use_coarse)
            ctx.t2_lut_probe.resize(static_cast<size_t>(M_PQ) * 256);
        // Pre-compute block byte size for probe-to-probe prefetch.
        const int rpq_blk_bytes_pf = ((routingPQM() + 1) / 2) * 16;
        const size_t n_probes_outer = probe_clusters.size();
        // Adaptive seed selection: skip the per-cluster nth_element cap when it is redundant.
        // The global RoutingPQ presort below culls seeds to lp_ef*presort_seed_mult before the
        // fp16 rescore. When per-cluster capping would still leave more seeds than that
        // (n_probe*N_CLUSTER_SEEDS >= presort_cap), the presort re-culls to the same count
        // regardless, so the per-cluster nth_element — O(sum of cluster sizes), the dominant
        // scan cost on high-n_probe angular workloads (e.g. GloVe: 128 probes x ~1155) — is
        // pure overhead. Emit every member straight into `scored` and let one global
        // nth_element select. When the cap actually shrinks the seed set below presort_cap
        // (low-n_probe L2, e.g. SIFT graft), keep it so the fp16 rescore stays small.
        const bool global_presort_active =
            (use_fp16_beam || use_sq8_beam || use_sq4_beam || use_sq2_beam) &&
            params.presort_seed_mult > 0;
        const size_t presort_cap_est =
            static_cast<size_t>(lp_ef) * static_cast<size_t>(params.presort_seed_mult);
        const bool prefer_single_global = global_presort_active &&
            static_cast<size_t>(n_probe) * static_cast<size_t>(N_CLUSTER_SEEDS)
                >= presort_cap_est;
        // Single-global emits every probed member into `scored`, so reserve the exact
        // total up front. The avg-based reserve above can undershoot when the probed
        // (nearest) clusters are denser than average, forcing a mid-loop reallocation —
        // which can fail under memory pressure. Summing the actual sizes is O(n_probe).
        if (prefer_single_global) {
            size_t sg_total = 0;
            for (uint32_t cid : probe_clusters)
                if (cid < cluster_members_.size())
                    sg_total += cluster_members_[cid].size();
            if (scored.capacity() < sg_total) scored.reserve(sg_total);
        }
        AF_MARK();
        for (size_t pi_outer = 0; pi_outer < n_probes_outer; ++pi_outer) {
            const uint32_t cid_p = probe_clusters[pi_outer];
            // Prefetch next probe's leading cluster_local_blocks_ blocks into L2 to hide the
            // inter-probe cache-miss latency on the leading blocks of each new cluster.
            // Warm up 8 blocks (8KB for M=128) to cover the first 128 neighbors immediately.
            if (pi_outer + 1 < n_probes_outer) {
                const uint32_t next_cid = probe_clusters[pi_outer + 1];
                if (next_cid < cluster_local_blocks_.size() &&
                    !cluster_local_blocks_[next_cid].empty()) {
                    const uint8_t* nb = cluster_local_blocks_[next_cid].data();
                    const size_t nb_bytes = cluster_local_blocks_[next_cid].size();
                    static constexpr int N_WARM = 8;
                    for (int wi = 0; wi < N_WARM; ++wi) {
                        const size_t off = static_cast<size_t>(wi) * rpq_blk_bytes_pf;
                        if (off < nb_bytes)
                            __builtin_prefetch(nb + off, 0, 1);
                    }
                }
            }
            if (cid_p >= cluster_members_.size()) continue;
            const auto& members = cluster_members_[cid_p];
            if (members.empty()) continue;

            if (is_angular_ && !use_coarse) {
                maybe_rebuild_adc(cid_p);
                build_tier2_lut_fast_m(ctx.q_res.data(), M_PQ,
                                       tier2_codebook_T_.data(),
                                       ctx.t2_lut_probe.data());
            }
            const float q_ns  = is_angular_ ? adc.q_norm_sq : q_norm_sq_initial;
            const float* lut_p = is_angular_ ? ctx.t2_lut_probe.data() : ctx.t2_lut.data();
            const bool seed_cap_topk = params.seed_cap_topk;
            const int seed_cap = params.seeds_per_cluster;
            // angular_capped is disabled: cluster_members_ is sorted by
            // L2(raw_flat_[id], srht_centroid) which mixes original-space vectors
            // with SRHT-rotated centroids, producing wrong "centroid-nearest" order.
            // Correct fix: score all members with RoutingPQ (correct SRHT space),
            // then select top-N_CLUSTER_SEEDS via nth_element — same as L2 batch mode.
            const bool angular_capped = false;
            const int cap_mbrs = params.cap_cluster_members;
            // For angular: always score all members so RoutingPQ selects top seeds
            // from the full cluster (not from a wrongly-sorted prefix).
            // For L2: cap_mbrs > 0 limits to first N centroid-nearest members.
            const size_t take = is_angular_
                ? members.size()
                : (cap_mbrs > 0
                       ? std::min(members.size(), static_cast<size_t>(cap_mbrs))
                       : members.size());
            // Apply nth_element when a coarse quantizer (RoutingPQ or global PQ) is available
            // and average cluster size is small enough that nth_element selects reliably.
            // Gate on avg_cluster_size <= N_CLUSTER_SEEDS*10: K=256 (avg~4600) exceeds
            // this threshold and RoutingPQ at d_eff=32 has insufficient precision to pick
            // top-128 accurately, collapsing recall.  K=1024 (avg~1155) is within bounds.
            const uint32_t K_clust = kmeans_ ? kmeans_->num_clusters() : 0;
            const size_t avg_cluster_size = (N > 0 && K_clust > 0)
                ? N / static_cast<size_t>(K_clust) : take;
            const bool topk_cluster_safe =
                (avg_cluster_size <= static_cast<size_t>(N_CLUSTER_SEEDS) * 10);
            // nth_element: apply when:
            //   (a) use_batch (BeamPool, d_eff>=128): original condition, always safe, OR
            //   (b) use_coarse && topk_cluster_safe: extends to angular K>=1024 where
            //       avg_cluster_size <= N_CLUSTER_SEEDS*10 (avg~1155 <= 1280 for K=1024).
            //       K=256 angular (avg~4600) is excluded to avoid recall collapse.
            const bool l2_batch_topk = !use_sq8_beam &&
                                       take > static_cast<size_t>(N_CLUSTER_SEEDS) &&
                                       (use_batch || (use_coarse && topk_cluster_safe));
            if (!use_coarse) {
                for (size_t mi = 0; mi < take; ++mi)
                    if (members[mi] < N) graph_->prefetchRecord(members[mi]);
            } else if (!use_dist_lut && (use_batch || need_routing_lut)) {
                // Skip when use_dist_lut=true: use_local_batch path scores via gpq4_batch_ip
                // using cluster_local_blocks_ and never reads routing_pq_norm_sq_.
                // Prefetching ~3906 random routing_pq_norm_sq_ entries per probe only
                // evicts cluster_local_blocks_ cache lines, hurting the actual hot path.
                for (size_t mi = 0; mi < take; ++mi)
                    if (members[mi] < N) __builtin_prefetch(&routing_pq_norm_sq_[members[mi]], 0, 1);
            }
            const bool stage_topk = !prefer_single_global &&
                ((angular_capped && seed_cap_topk) || l2_batch_topk);
            auto& clus_buf = ctx.clus_buf;
            if (stage_topk) { clus_buf.clear(); clus_buf.reserve(take); }
            // Fast path: batch vpshufb seeding using cluster-local packed blocks.
            // Scores 16 nodes per vpshufb pass instead of one random-access scalar loop.
            // Requires dist_lut mode (ctx.batch_lut populated) and prebuilt local blocks.
            const bool use_local_batch = use_coarse && use_dist_lut &&
                cid_p < cluster_local_blocks_.size() &&
                !cluster_local_blocks_[cid_p].empty();
            if (use_local_batch) {
                const int M_rpq = routingPQM();
                const int blk_bytes_rpq = ((M_rpq + 1) / 2) * 16;
                const auto& local_blocks = cluster_local_blocks_[cid_p];
                const int n_blocks = static_cast<int>((take + 15) / 16);
                float bip0[16], bip1[16], bip2[16], bip3[16];
                const RoutingPQLUT* seed_lut = &ctx.batch_lut;
                // Process blocks in groups of 4 to maximise MLP and LUT broadcast reuse.
                // PF_DIST=12: for M=128 (1KB/block), 12 blocks ahead ≈ 3-4 DRAM latencies on next-gen machines.
                static constexpr int PF_DIST = 12;
                const uint8_t* base_ptr = local_blocks.data();
                // Emit fast path: when the graph carries no tombstones, every cluster
                // member is a valid seed (ids < N by construction, none removed), so we
                // pre-size the destination once and write {score,id} pairs branch-free via
                // af_emit16 — eliminating the per-element bounds/tombstone tests and the
                // push_back bookkeeping that dominate this scan. Tombstoned indices fall
                // back to the checked scalar emit.
                const bool fast_emit = !graph_->hasTombstones();
                std::vector<SeedScore>& out_buf = stage_topk ? clus_buf : scored;
                SeedScore* wp = nullptr;
                if (fast_emit) {
                    const size_t emit_base = out_buf.size();
                    out_buf.resize(emit_base + take);
                    wp = out_buf.data() + emit_base;
                }
                auto emit_block = [&](const float* bip, int bi)
                        __attribute__((always_inline)) {
                    const int cnt = std::min(16, static_cast<int>(take) - bi * 16);
                    if (cnt <= 0) return;
                    const uint32_t* mp = members.data() + static_cast<size_t>(bi) * 16;
                    if (fast_emit) {
                        if (cnt == 16) { af_emit16(wp, bip, mp); wp += 16; }
                        else for (int i = 0; i < cnt; ++i) {
                            wp->score = bip[i]; wp->id = mp[i]; ++wp;
                        }
                    } else {
                        for (int i = 0; i < cnt; ++i) {
                            uint32_t ep = mp[i];
                            if (ep >= N || graph_->isTombstone(ep)) continue;
                            out_buf.push_back({bip[i], ep});
                        }
                    }
                };
                int b = 0;
                // 4-block loop
                for (; b + 3 < n_blocks; b += 4) {
                    for (int k = 0; k < 4; ++k) {
                        if (b + PF_DIST + k < n_blocks) {
                            const uint8_t* pf = base_ptr +
                                static_cast<size_t>(b + PF_DIST + k) * blk_bytes_rpq;
                            __builtin_prefetch(pf,       0, 1);
                            __builtin_prefetch(pf + 512, 0, 1);
                        }
                    }
                    gpq4_batch_ip_4block(
                        base_ptr + static_cast<size_t>(b)     * blk_bytes_rpq,
                        base_ptr + static_cast<size_t>(b + 1) * blk_bytes_rpq,
                        base_ptr + static_cast<size_t>(b + 2) * blk_bytes_rpq,
                        base_ptr + static_cast<size_t>(b + 3) * blk_bytes_rpq,
                        *seed_lut, bip0, bip1, bip2, bip3);
                    emit_block(bip0, b);
                    emit_block(bip1, b + 1);
                    emit_block(bip2, b + 2);
                    emit_block(bip3, b + 3);
                }
                // 2-block tail
                for (; b + 1 < n_blocks; b += 2) {
                    if (b + PF_DIST < n_blocks) {
                        const uint8_t* pf = base_ptr +
                            static_cast<size_t>(b + PF_DIST) * blk_bytes_rpq;
                        __builtin_prefetch(pf,       0, 1);
                        __builtin_prefetch(pf + 512, 0, 1);
                    }
                    if (b + PF_DIST + 1 < n_blocks) {
                        const uint8_t* pf = base_ptr +
                            static_cast<size_t>(b + PF_DIST + 1) * blk_bytes_rpq;
                        __builtin_prefetch(pf,       0, 1);
                        __builtin_prefetch(pf + 512, 0, 1);
                    }
                    gpq4_batch_ip_2block(base_ptr + static_cast<size_t>(b) * blk_bytes_rpq,
                                         base_ptr + static_cast<size_t>(b + 1) * blk_bytes_rpq,
                                         *seed_lut, bip0, bip1);
                    emit_block(bip0, b);
                    emit_block(bip1, b + 1);
                }
                // 1-block tail
                if (b < n_blocks) {
                    if (b + PF_DIST < n_blocks) {
                        const uint8_t* pf = base_ptr +
                            static_cast<size_t>(b + PF_DIST) * blk_bytes_rpq;
                        __builtin_prefetch(pf,       0, 1);
                        __builtin_prefetch(pf + 512, 0, 1);
                    }
                    gpq4_batch_ip(base_ptr + static_cast<size_t>(b) * blk_bytes_rpq,
                                  *seed_lut, bip0);
                    emit_block(bip0, b);
                }
            } else {
                for (size_t mi = 0; mi < take; ++mi) {
                    uint32_t ep = members[mi];
                    if (ep >= N || graph_->isTombstone(ep)) continue;
                    float d_approx;
                    if (use_coarse) {
                        d_approx = coarse_dist(ep);
                    } else {
                        auto rec = graph_->getRecordConstView(ep);
                        float norm_x = fp16_to_float(rec.norm_fp16());
                        float t2_ip  = tier2_adc_pq_m(lut_p, rec.tier2(), M_PQ);
                        d_approx = q_ns + norm_x * norm_x - 2.0f * t2_ip;
                    }
                    (stage_topk ? clus_buf : scored).push_back({d_approx, ep});
                }
            }
            if (stage_topk) {
                const int topk_base = (angular_capped && seed_cap_topk) ? seed_cap
                                                                         : N_CLUSTER_SEEDS;
                // Weighted seed budget: scale each cluster's budget by dist_min/dist[ci].
                // Nearest cluster gets topk_base (weight=1.0); farther clusters get fewer.
                // Requires probe_dists populated (use_coarse_e && n_probe > 1).
                int topk_limit = topk_base;
                if (params.weighted_seed_budget && !ctx.probe_dists.empty()) {
                    const auto& pc = ctx.probe_clusters;
                    const auto it = std::find(pc.begin(), pc.end(), cid_p);
                    if (it != pc.end()) {
                        const size_t ci = static_cast<size_t>(it - pc.begin());
                        if (ci < ctx.probe_dists.size() && ctx.probe_dists.size() > 1) {
                            const float dmin = ctx.probe_dists[0];
                            const float d_ci = ctx.probe_dists[ci];
                            const float w = (d_ci > 0.0f) ? (dmin / d_ci) : 1.0f;
                            topk_limit = std::max(1,
                                std::min(topk_base * 2,
                                    static_cast<int>(static_cast<float>(topk_base) * 2.0f * w)));
                        }
                    }
                }
                if (clus_buf.size() > static_cast<size_t>(topk_limit)) {
                    std::nth_element(clus_buf.begin(),
                                     clus_buf.begin() + topk_limit,
                                     clus_buf.end(),
                                     [](const SeedScore& a, const SeedScore& b){
                                         return a.score < b.score; });
                    clus_buf.resize(static_cast<size_t>(topk_limit));
                }
                scored.insert(scored.end(), clus_buf.begin(), clus_buf.end());
            }
        }

        AF_SUB(sscan);
        // Seed pre-filter (primary only): cull primary seeds to top (lp_ef × presort_seed_mult)
        // by RoutingPQ score BEFORE SOAR secondary seeds are added. SOAR secondary seeds are
        // boundary nodes whose RoutingPQ score is intentionally high (they live in a different
        // primary cluster) but which are true near-neighbors — culling them by RoutingPQ score
        // destroys their recall contribution. Primary seeds within each probed cluster are
        // RoutingPQ-comparable (same global LUT), so global nth_element is valid here.
        if ((use_fp16_beam || use_sq8_beam || use_sq4_beam || use_sq2_beam) && params.presort_seed_mult > 0 && !scored.empty()) {
            const size_t presort_cap =
                static_cast<size_t>(lp_ef) * static_cast<size_t>(params.presort_seed_mult);
            const size_t n_sc = scored.size();
            const auto seed_lt = [](const SeedScore& a, const SeedScore& b){
                return a.score < b.score; };
            if (n_sc > presort_cap * 4) {
                // Large scan (single-global seed path): a full nth_element over
                // n_sc entries is the dominant presort cost (GloVe np=128:
                // 148k entries, ~875us). Estimate the cap-quantile threshold
                // from a 2048-point strided sample, compact in one predictable
                // pass, then exact-select within the survivors.
                //
                // B2 (Round-5B): the legacy overshoot 1.3x let an unlucky sample keep
                // w < cap survivors, losing recall (WS-1: sift np48 exact 0.7792 vs 0.7749
                // = +0.0043). The undershoot is a SAMPLE-VARIANCE effect: when the target
                // sample rank `srank` is tiny (small cap relative to n_sc), the quantile
                // estimate from a handful of order statistics is noisy and biases low.
                // B2 (Round-5B, adopted): keep the 1.3x overshoot at large cap (robust
                // estimate, unchanged) but bump it to 2.0x ONLY when the config is
                // undershoot-prone — i.e. when the 1.3x target sample rank is tiny
                // (< B2_SMALL_SRANK), the small-cap / low-recall regime where a handful of
                // order statistics gives a noisy, low-biased quantile that keeps w < cap
                // seeds and loses recall (WS-1: sift np48 0.7749 vs exact 0.7792). At 2.0x
                // the survivor count lands just above cap there (measured w~1.3x cap on sift
                // np48 → cheap nth_element, EXACT top-cap: +0.0035 recall @ −1.5% QPS),
                // while large-cap workloads (glove np128, srank~117) stay on the 1.3x path
                // byte-for-byte — 0% regression (measured 405→405 QPS, recall identical).
                constexpr size_t PRESORT_SAMPLE = 2048;
                constexpr size_t B2_SMALL_SRANK = 32;
                float smp[PRESORT_SAMPLE];
                const size_t stride = n_sc / PRESORT_SAMPLE;
                for (size_t i = 0; i < PRESORT_SAMPLE; ++i)
                    smp[i] = scored[i * stride].score;
                const size_t srank13 = static_cast<size_t>(
                    (double)presort_cap / (double)n_sc * 1.3 * (double)PRESORT_SAMPLE);
                const double overshoot = (srank13 < B2_SMALL_SRANK) ? 2.0 : 1.3;
                const size_t srank = std::min(PRESORT_SAMPLE - 1,
                    static_cast<size_t>((double)presort_cap / (double)n_sc * overshoot
                                        * (double)PRESORT_SAMPLE));
                std::nth_element(smp, smp + srank, smp + PRESORT_SAMPLE);
                const float thr = smp[srank];
                size_t w = 0;
                for (size_t i = 0; i < n_sc; ++i)
                    if (scored[i].score <= thr) scored[w++] = scored[i];
                if (w > presort_cap) {
                    std::nth_element(scored.begin(),
                                     scored.begin() + static_cast<ptrdiff_t>(presort_cap),
                                     scored.begin() + static_cast<ptrdiff_t>(w),
                                     seed_lt);
                    scored.resize(presort_cap);
                } else {
                    // Residual undershoot: keep the w survivors (rare at 2.0x overshoot).
                    scored.resize(w);
                }
            } else if (n_sc > presort_cap) {
                std::nth_element(scored.begin(),
                                 scored.begin() + static_cast<ptrdiff_t>(presort_cap),
                                 scored.end(),
                                 seed_lt);
                scored.resize(presort_cap);
            }
        }

        // SOAR secondary seeds: score boundary vectors whose secondary cluster
        // matches one of the probed clusters.  Added after primary presort so the
        // RoutingPQ culling step does not discard them (boundary vectors have high
        // primary-cluster RPQ distance but are true near-neighbors of the query).
        if (has_soar_ && use_dist_lut &&
            !cluster_secondary_local_blocks_.empty() &&
            !secondary_cluster_members_.empty()) {
            const int M_rpq_s = routingPQM();
            const int blk_bytes_s = ((M_rpq_s + 1) / 2) * 16;
            float sbip[16];
            for (uint32_t cid_p : probe_clusters) {
                if (cid_p >= cluster_secondary_local_blocks_.size() ||
                    cluster_secondary_local_blocks_[cid_p].empty()) continue;
                const auto& smems   = secondary_cluster_members_[cid_p];
                const auto& sblocks = cluster_secondary_local_blocks_[cid_p];
                const int ns = static_cast<int>(smems.size());
                const int ns_blocks = (ns + 15) / 16;
                const uint8_t* sbase = sblocks.data();
                for (int b = 0; b < ns_blocks; ++b) {
                    gpq4_batch_ip(sbase + static_cast<size_t>(b) * blk_bytes_s,
                                  ctx.batch_lut, sbip);
                    const int cnt = std::min(16, ns - b * 16);
                    for (int i = 0; i < cnt; ++i) {
                        uint32_t ep = smems[static_cast<size_t>(b * 16 + i)];
                        if (ep >= N || graph_->isTombstone(ep)) continue;
                        scored.push_back({sbip[i], ep});
                    }
                }
            }
        }

        if (scored.empty()) {
            for (uint32_t ep : entry_points_) {
                if (ep < N && !graph_->isTombstone(ep)) {
                    scored.push_back({std::numeric_limits<float>::infinity(), ep});
                }
            }
        }

        // fp16/sq8/sq4/sq2 beam always rescores all seeds then partial_sorts, so the
        // RoutingPQ-order pre-sort adds cost without changing the result.
        // Only sort when trimming is needed (rebuild_max_seeds_ > 0) or when the beam
        // will consume scored directly without rescoring.
        if (rebuild_max_seeds_ > 0 || (!use_fp16_beam && !use_sq8_beam && !use_sq4_beam && !use_sq2_beam)) {
            std::sort(scored.begin(), scored.end(),
                      [](const SeedScore& a, const SeedScore& b){ return a.score < b.score; });
            if (rebuild_max_seeds_ > 0 &&
                static_cast<int>(scored.size()) > rebuild_max_seeds_)
                scored.resize(static_cast<size_t>(rebuild_max_seeds_));
        }

        AF_SUB(stopk);
        // fp16 beam: re-score seeds before insertion to replace approximate RoutingPQ
        // rankings with metric-consistent distances, enabling faster beam convergence.
        // SQ8 path (preferred): ~50% bandwidth vs fp16 (960B vs 1920B per vector).
        // fp16 fallback: exact L2, 4-way batch to amortise query vector load.
        if (use_fp16_beam) {
            // fp16 beam inserts seeds with d = s.score; mixing SQ8 distances (which
            // underestimate true L2) with fp16 L2 from beam expansion corrupts pool
            // ordering and suppresses good neighbors.  SQ8 rescore is only valid when
            // the beam itself uses SQ8 distances (use_sq8_beam=true, i.e. !fp16_beam_build).
            const bool sq8_rescore = hasSQ8() && need_sq8_q && !ctx.q_sq8.empty() && !use_fp16_beam;
            if (sq8_rescore) {
                for (auto& s : scored) {
                    if (s.id < static_cast<uint32_t>(N))
                        s.score = sq8_dist1(s.id);
                }
            } else if (!raw_flat_.empty()) {
                // seed_rpq_gate (SRG): sort seeds by RPQ ascending before fp16 rescore,
                // track ef-th best fp16 dist in a max-heap, and gate remaining seeds when
                // rpq_score > efth_best * (1+srg). Saves bandwidth proportional to how
                // many seeds are skipped (up to ~20× for large n_probe on GIST-960).
                const size_t ns_orig = scored.size();
                const bool do_srg = (params.seed_rpq_gate >= 0.0f) &&
                                    ns_orig > static_cast<size_t>(lp_ef);
                std::vector<float> srg_rpq; // RPQ scores before fp16 overwrites them
                if (do_srg) {
                    std::sort(scored.begin(), scored.end(),
                              [](const SeedScore& a, const SeedScore& b){
                                  return a.score < b.score; });
                    srg_rpq.resize(ns_orig);
                    for (size_t i = 0; i < ns_orig; ++i) srg_rpq[i] = scored[i].score;
                }
                size_t ns = ns_orig; // mutable: SRG may shrink this
                // SRG ef-th-best tracking via max-heap of size lp_ef.
                // Early provisional threshold: after lp_ef/4 seeds, set efth = heap_max * 1.5
                // so gate can fire ~150 seeds earlier (saves ~3 batch-of-8 rescore rounds).
                float srg_efth = std::numeric_limits<float>::infinity();
                std::vector<float> srg_heap;
                if (do_srg) srg_heap.reserve(static_cast<size_t>(lp_ef) + 1);
                const int srg_warmup = lp_ef / 4;
                auto srg_push = [&](float d) __attribute__((always_inline)) {
                    if ((int)srg_heap.size() < lp_ef) {
                        srg_heap.push_back(d);
                        std::push_heap(srg_heap.begin(), srg_heap.end());
                        const int hsz = (int)srg_heap.size();
                        if (hsz == lp_ef)
                            srg_efth = srg_heap[0]; // final threshold
                        else if (hsz == srg_warmup)
                            srg_efth = srg_heap[0] * 1.5f; // provisional: relax by 50%
                    } else if (d < srg_efth) {
                        std::pop_heap(srg_heap.begin(), srg_heap.end());
                        srg_heap.back() = d;
                        std::push_heap(srg_heap.begin(), srg_heap.end());
                        srg_efth = srg_heap[0];
                    }
                };
                // After each batch: check if remaining seeds fail the RPQ gate.
                auto srg_check = [&](size_t next_i) __attribute__((always_inline)) {
                    if (!do_srg || srg_efth == std::numeric_limits<float>::infinity()) return;
                    if (next_i < ns && srg_rpq[next_i] > srg_efth * (1.0f + params.seed_rpq_gate))
                        ns = next_i; // truncate: remaining seeds all have RPQ ≥ this
                };

                // SEED_PFAH=16: D=960 fp16 = 30 cache lines; compute ~240 cycles/batch-of-4;
                // 4 batches ahead hides ~960 cycles of DRAM latency per vector.
                // Round-5C: tunable node-ahead (params.seed_pfah > tune > 16). pf_seed()
                // guards `idx >= ns` before any pointer math, so any depth is clamp-safe.
                const int SEED_PFAH = af_resolve_pfah(params.seed_pfah, prefetch_tune_.seed_pfah,
                                                      prefetch_tune_.active, 16);
                const int n_cl_s = (Draw * 2 + 63) / 64;
                auto pf_seed = [&](size_t idx) __attribute__((always_inline)) {
                    if (idx >= ns) return;
                    uint32_t pid = scored[idx].id;
                    if (pid < static_cast<uint32_t>(N) &&
                        static_cast<size_t>(pid) * Draw + Draw <= raw_flat_.size()) {
                        const uint16_t* pp = raw_flat_.data() + static_cast<size_t>(pid) * Draw;
                        for (int cl = 0; cl < n_cl_s; ++cl)
                            __builtin_prefetch(pp + 32 * cl, 0, 1);
                    }
                };
                // Prime the prefetch pipeline for the first SEED_PFAH vectors.
                for (int pf = 0; pf < SEED_PFAH; ++pf) pf_seed(pf);
                size_t ni = 0;
                float bd[8];
                for (; ni + 8 <= ns; ni += 8) {
                    // Advance prefetch: issue 8 vectors at ni+SEED_PFAH.
                    for (int k = 0; k < 8; ++k) pf_seed(ni + SEED_PFAH + k);
                    if (scored[ni].id   < static_cast<uint32_t>(N) && static_cast<size_t>(scored[ni].id)   * Draw + Draw <= raw_flat_.size() &&
                        scored[ni+1].id < static_cast<uint32_t>(N) && static_cast<size_t>(scored[ni+1].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni+2].id < static_cast<uint32_t>(N) && static_cast<size_t>(scored[ni+2].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni+3].id < static_cast<uint32_t>(N) && static_cast<size_t>(scored[ni+3].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni+4].id < static_cast<uint32_t>(N) && static_cast<size_t>(scored[ni+4].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni+5].id < static_cast<uint32_t>(N) && static_cast<size_t>(scored[ni+5].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni+6].id < static_cast<uint32_t>(N) && static_cast<size_t>(scored[ni+6].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni+7].id < static_cast<uint32_t>(N) && static_cast<size_t>(scored[ni+7].id) * Draw + Draw <= raw_flat_.size()) {
                        eval_fp16_8x(q_ptr,
                            raw_flat_.data() + static_cast<size_t>(scored[ni].id)   * Draw,
                            raw_flat_.data() + static_cast<size_t>(scored[ni+1].id) * Draw,
                            raw_flat_.data() + static_cast<size_t>(scored[ni+2].id) * Draw,
                            raw_flat_.data() + static_cast<size_t>(scored[ni+3].id) * Draw,
                            raw_flat_.data() + static_cast<size_t>(scored[ni+4].id) * Draw,
                            raw_flat_.data() + static_cast<size_t>(scored[ni+5].id) * Draw,
                            raw_flat_.data() + static_cast<size_t>(scored[ni+6].id) * Draw,
                            raw_flat_.data() + static_cast<size_t>(scored[ni+7].id) * Draw,
                            Draw, bd);
                        for (int k = 0; k < 8; ++k) {
                            scored[ni + k].score = bd[k];
                            if (do_srg) srg_push(bd[k]);
                        }
                    } else {
                        for (int k = 0; k < 8; ++k) {
                            auto& s = scored[ni + k];
                            if (s.id < static_cast<uint32_t>(N) &&
                                static_cast<size_t>(s.id) * Draw + Draw <= raw_flat_.size()) {
                                s.score = eval_fp16_1x(q_ptr, raw_flat_.data() + static_cast<size_t>(s.id) * Draw, Draw);
                                if (do_srg) srg_push(s.score);
                            }
                        }
                    }
                    srg_check(ni + 8); // may shrink ns → loop exits
                }
                for (; ni + 4 <= ns; ni += 4) {
                    // Advance prefetch: issue 4 vectors at ni+SEED_PFAH.
                    for (int k = 0; k < 4; ++k) pf_seed(ni + SEED_PFAH + k);
                    if (scored[ni].id   < static_cast<uint32_t>(N) && static_cast<size_t>(scored[ni].id)   * Draw + Draw <= raw_flat_.size() &&
                        scored[ni+1].id < static_cast<uint32_t>(N) && static_cast<size_t>(scored[ni+1].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni+2].id < static_cast<uint32_t>(N) && static_cast<size_t>(scored[ni+2].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni+3].id < static_cast<uint32_t>(N) && static_cast<size_t>(scored[ni+3].id) * Draw + Draw <= raw_flat_.size()) {
                        eval_fp16_4x(q_ptr,
                            raw_flat_.data() + static_cast<size_t>(scored[ni].id)   * Draw,
                            raw_flat_.data() + static_cast<size_t>(scored[ni+1].id) * Draw,
                            raw_flat_.data() + static_cast<size_t>(scored[ni+2].id) * Draw,
                            raw_flat_.data() + static_cast<size_t>(scored[ni+3].id) * Draw,
                            Draw, bd);
                        scored[ni].score   = bd[0];
                        scored[ni+1].score = bd[1];
                        scored[ni+2].score = bd[2];
                        scored[ni+3].score = bd[3];
                        if (do_srg) { srg_push(bd[0]); srg_push(bd[1]); srg_push(bd[2]); srg_push(bd[3]); }
                    } else {
                        for (int k = 0; k < 4; ++k) {
                            auto& s = scored[ni + k];
                            if (s.id < static_cast<uint32_t>(N) &&
                                static_cast<size_t>(s.id) * Draw + Draw <= raw_flat_.size()) {
                                s.score = eval_fp16_1x(q_ptr, raw_flat_.data() + static_cast<size_t>(s.id) * Draw, Draw);
                                if (do_srg) srg_push(s.score);
                            }
                        }
                    }
                    srg_check(ni + 4);
                }
                for (; ni < ns; ++ni) {
                    auto& s = scored[ni];
                    if (s.id < static_cast<uint32_t>(N) &&
                        static_cast<size_t>(s.id) * Draw + Draw <= raw_flat_.size()) {
                        s.score = eval_fp16_1x(q_ptr, raw_flat_.data() + static_cast<size_t>(s.id) * Draw, Draw);
                        if (do_srg) srg_push(s.score);
                    }
                    srg_check(ni + 1);
                }
                if (do_srg && ns < ns_orig) scored.resize(ns);
            }
            if (sq8_rescore || !raw_flat_.empty()) {
                // partial_sort: only the top (lp_ef×4) entries need precise order.
                // The beam loop breaks early once the beam is full (d_is_score_ordered=true),
                // so entries beyond lp_ef×4 are never reached in practice.
                const size_t ns_s = scored.size();
                const size_t top_k = static_cast<size_t>(lp_ef) * 4;
                if (ns_s > top_k) {
                    std::partial_sort(scored.begin(),
                                      scored.begin() + static_cast<ptrdiff_t>(top_k),
                                      scored.end(),
                                      [](const SeedScore& a, const SeedScore& b){
                                          return a.score < b.score; });
                } else {
                    std::sort(scored.begin(), scored.end(),
                              [](const SeedScore& a, const SeedScore& b){ return a.score < b.score; });
                }
            }
        }

        // Helper macro: shared SRG state setup used by SQ8/SQ4/SQ2 re-score blocks.
        // Declares: do_srg_XX, srg_XX_rpq, ns_XX, srg_XX_efth, srg_XX_heap,
        //           srg_XX_warmup, srg_XX_push, srg_XX_check.
        // Requires: NS_ORIG already computed from scored.size(), LPE = lp_ef.
#define DECL_SRG(XX, NS_ORIG, LPE) \
        const bool do_srg_##XX = (params.seed_rpq_gate >= 0.0f) && \
                                   (NS_ORIG) > static_cast<size_t>(LPE); \
        std::vector<float> srg_##XX##_rpq; \
        if (do_srg_##XX) { \
            std::sort(scored.begin(), scored.end(), \
                      [](const SeedScore& a, const SeedScore& b){ return a.score < b.score; }); \
            srg_##XX##_rpq.resize(NS_ORIG); \
            for (size_t i = 0; i < (NS_ORIG); ++i) srg_##XX##_rpq[i] = scored[i].score; \
        } \
        size_t ns_##XX = (NS_ORIG); \
        float srg_##XX##_efth = std::numeric_limits<float>::infinity(); \
        std::vector<float> srg_##XX##_heap; \
        if (do_srg_##XX) srg_##XX##_heap.reserve(static_cast<size_t>(LPE) + 1); \
        const int srg_##XX##_warmup = (LPE) / 4; \
        auto srg_##XX##_push = [&](float d_) __attribute__((always_inline)) { \
            if ((int)srg_##XX##_heap.size() < (LPE)) { \
                srg_##XX##_heap.push_back(d_); \
                std::push_heap(srg_##XX##_heap.begin(), srg_##XX##_heap.end()); \
                const int hsz_ = (int)srg_##XX##_heap.size(); \
                if (hsz_ == (LPE))              srg_##XX##_efth = srg_##XX##_heap[0]; \
                else if (hsz_ == srg_##XX##_warmup) srg_##XX##_efth = srg_##XX##_heap[0] * 1.5f; \
            } else if (d_ < srg_##XX##_efth) { \
                std::pop_heap(srg_##XX##_heap.begin(), srg_##XX##_heap.end()); \
                srg_##XX##_heap.back() = d_; \
                std::push_heap(srg_##XX##_heap.begin(), srg_##XX##_heap.end()); \
                srg_##XX##_efth = srg_##XX##_heap[0]; \
            } \
        }; \
        auto srg_##XX##_check = [&](size_t ni_) __attribute__((always_inline)) { \
            if (!do_srg_##XX || srg_##XX##_efth == std::numeric_limits<float>::infinity()) return; \
            if (ni_ < ns_##XX && srg_##XX##_rpq[ni_] > srg_##XX##_efth * (1.0f + params.seed_rpq_gate)) \
                ns_##XX = ni_; \
        };

        // Helper macro: partial_sort after re-score (shared by SQ8/SQ4/SQ2).
#define RESCORE_FINAL_SORT(XX) \
        if (do_srg_##XX && ns_##XX < scored.size()) scored.resize(ns_##XX); \
        { \
            const size_t top_k_ = static_cast<size_t>(lp_ef) * 4; \
            const size_t cur_   = scored.size(); \
            if (cur_ > top_k_) \
                std::partial_sort(scored.begin(), scored.begin() + static_cast<ptrdiff_t>(top_k_), \
                                  scored.end(), \
                                  [](const SeedScore& a, const SeedScore& b){ return a.score < b.score; }); \
            else \
                std::sort(scored.begin(), scored.end(), \
                          [](const SeedScore& a, const SeedScore& b){ return a.score < b.score; }); \
        }

        // SQ8 beam: 16-way batch rescoring (sq8Dist16x) + SRG gate, 8-way tail, scalar tail.
        // Invariant: scored contains only ids < N; sq8Dist16x unchecked access is safe.
        if (use_sq8_beam && !ctx.q_sq8.empty()) {
            const size_t ns_sq8_orig = scored.size();
            DECL_SRG(sq8, ns_sq8_orig, lp_ef)
            size_t ni = 0;
            for (; ni + 16 <= ns_sq8; ni += 16) {
                uint32_t ids[16];
                for (int k = 0; k < 16; ++k) ids[k] = scored[ni+k].id;
                float d16[16];
                sq8Dist16x(ids, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, d16);
                for (int k = 0; k < 16; ++k) {
                    scored[ni+k].score = d16[k];
                    if (do_srg_sq8) srg_sq8_push(d16[k]);
                }
                srg_sq8_check(ni + 16);
            }
            for (; ni + 8 <= ns_sq8; ni += 8) {
                uint32_t ids[8];
                for (int k = 0; k < 8; ++k) ids[k] = scored[ni+k].id;
                float d8[8];
                sq8Dist8x(ids, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, d8);
                for (int k = 0; k < 8; ++k) {
                    scored[ni+k].score = d8[k];
                    if (do_srg_sq8) srg_sq8_push(d8[k]);
                }
                srg_sq8_check(ni + 8);
            }
            for (; ni < ns_sq8; ++ni) {
                uint32_t u = scored[ni].id;
                if (u < static_cast<uint32_t>(N)) {
                    float d = sq8_dist1(u);
                    scored[ni].score = d;
                    if (do_srg_sq8) srg_sq8_push(d);
                }
                srg_sq8_check(ni + 1);
            }
            RESCORE_FINAL_SORT(sq8)
        }

        // SQ4 beam: 16-way batch rescoring (2×sq4Dist8x per flush), then 8-way tail, then scalar.
        if (use_sq4_beam && !ctx.q_sq8.empty()) {
            const size_t ns_sq4_orig = scored.size();
            DECL_SRG(sq4, ns_sq4_orig, lp_ef)
            size_t ni = 0;
            for (; ni + 16 <= ns_sq4; ni += 16) {
                uint32_t ids[16];
                for (int k = 0; k < 16; ++k) ids[k] = scored[ni+k].id;
                float d16[16];
                sq4Dist16x(ids, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, q_sq8_sum, d16);
                for (int k = 0; k < 16; ++k) {
                    scored[ni+k].score = d16[k];
                    if (do_srg_sq4) srg_sq4_push(d16[k]);
                }
                srg_sq4_check(ni + 16);
            }
            for (; ni + 8 <= ns_sq4; ni += 8) {
                uint32_t ids[8];
                for (int k = 0; k < 8; ++k) ids[k] = scored[ni+k].id;
                float d8[8];
                sq4Dist8x(ids, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, q_sq8_sum, d8);
                for (int k = 0; k < 8; ++k) {
                    scored[ni+k].score = d8[k];
                    if (do_srg_sq4) srg_sq4_push(d8[k]);
                }
                srg_sq4_check(ni + 8);
            }
            for (; ni < ns_sq4; ++ni) {
                uint32_t u = scored[ni].id;
                if (u < static_cast<uint32_t>(N)) {
                    float d = sq4_dist1(u);
                    scored[ni].score = d;
                    if (do_srg_sq4) srg_sq4_push(d);
                }
                srg_sq4_check(ni + 1);
            }
            RESCORE_FINAL_SORT(sq4)
        }

        // SQ2 beam: 32-way batch rescoring (4×sq2Dist8x per flush), then 8-way tail, then scalar.
        if (use_sq2_beam && !ctx.q_sq8.empty()) {
            const size_t ns_sq2_orig = scored.size();
            DECL_SRG(sq2, ns_sq2_orig, lp_ef)
            size_t ni = 0;
            for (; ni + 32 <= ns_sq2; ni += 32) {
                uint32_t ids[32];
                for (int k = 0; k < 32; ++k) ids[k] = scored[ni+k].id;
                float d32[32];
                sq2Dist32x(ids, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, q_sq8_sum, d32);
                for (int k = 0; k < 32; ++k) {
                    scored[ni+k].score = d32[k];
                    if (do_srg_sq2) srg_sq2_push(d32[k]);
                }
                srg_sq2_check(ni + 32);
            }
            for (; ni + 8 <= ns_sq2; ni += 8) {
                uint32_t ids[8];
                for (int k = 0; k < 8; ++k) ids[k] = scored[ni+k].id;
                float d8[8];
                sq2Dist8x(ids, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, q_sq8_sum, d8);
                for (int k = 0; k < 8; ++k) {
                    scored[ni+k].score = d8[k];
                    if (do_srg_sq2) srg_sq2_push(d8[k]);
                }
                srg_sq2_check(ni + 8);
            }
            for (; ni < ns_sq2; ++ni) {
                uint32_t u = scored[ni].id;
                if (u < static_cast<uint32_t>(N)) {
                    float d = sq2_dist1(u);
                    scored[ni].score = d;
                    if (do_srg_sq2) srg_sq2_push(d);
                }
                srg_sq2_check(ni + 1);
            }
            RESCORE_FINAL_SORT(sq2)
        }

#undef DECL_SRG
#undef RESCORE_FINAL_SORT

        {
            // sq8_hybrid_insert=false: sq8 scores already set in re-score phase above.
            // d == s.score and sorted order enable early-break on first rejected insert.
            // use_sq8_beam implies use_batch (BeamPool), so early-break fires on lp.insert.
            const bool sq8_hybrid_insert = false;
            for (const auto& s : scored) {
                if (is_visited(s.id)) continue;
                float d;
                if (use_fp16_beam && !raw_flat_.empty()) {
                    d = s.score;  // already exact fp16 L2 from re-scoring above
                } else if (sq8_hybrid_insert) {
                    d = sq8_dist1(s.id);
                } else if (use_coarse) {
                    d = s.score;
                } else {
                    auto rec = graph_->getRecordConstView(s.id);
                    maybe_rebuild_adc(rec.centroid_id());
                    d = adc_dist(s.id, rec);
                }
                if (use_batch) {
                    // scored is sorted by s.score.  When d == s.score (fp16-beam and coarse
                    // paths), a rejected insert means all subsequent entries are also worse →
                    // break early to avoid O(N) mark_visited calls that starve the beam loop.
                    if (!lp.insert(s.id, d)) {
                        if (!sq8_hybrid_insert) break;
                        continue;
                    }
                    mark_visited(s.id);
                } else {
                    mark_visited(s.id);
                    cand_q.push({d, s.id});
                }
                graph_->prefetchOffset(s.id);
            }

            if (is_angular_ && !use_coarse) {
                build_tier2_lut_fast_m(ctx.q_res_init.data(), M_PQ,
                                       tier2_codebook_T_.data(),
                                       ctx.t2_lut.data());
                maybe_rebuild_adc(initial_cid);
            }
        }
    }
    AF_SUB(sresc);

seeds_done:
    AF_ADD(seed);

    // Adaptive ef: if best seed fp16 L2² exceeds threshold, extend ef before beam.
    // Hard queries (distant nearest-neighbor) benefit from a wider beam; easy queries
    // finish at the base ef with no extra cost.
    if (use_fp16_beam && params.adaptive_ef_threshold >= 0.0f && !is_inner_product_ &&
        params.adaptive_ef_extended > lp_ef && lp.size_ > 0) {
        uint32_t best_id  = BeamPool::rawid(lp.data_[0].id);
        float    best_seed = ((size_t)best_id * Draw + Draw <= raw_flat_.size())
            ? eval_raw_1x(best_id)
            : std::numeric_limits<float>::max();
        if (best_seed > params.adaptive_ef_threshold) {
            lp.extend(params.adaptive_ef_extended, params.pool_extra);
        }
    }

    // Exact fp16 distance (-dot for InnerProduct, L2² otherwise) for a stored vector id vs. the query.
    // Used in beam loop early termination, pool flush, and angular expansion.
    auto exact_fp16 = [&](uint32_t id) -> float {
        if ((size_t)id * Draw + Draw > raw_flat_.size()) return std::numeric_limits<float>::max();
        return eval_raw_1x(id);
    };

    // --- Phase 8: Beam loop ---
    if (use_batch) {
        // RoutingPQ batch beam loop.
        // Each iteration pops the nearest unvisited node, scores all its
        // neighbours in blocks of 16 using gpq4_batch_ip (single vpshufb per block),
        // and inserts unvisited neighbours into the sorted BeamPool.
        //
        // Early termination (term_eps path):
        //   Stop when the frontier distance exceeds (1+term_eps) × d_{k_out-1}.
        //   Works because BeamPool is a sorted array: once the best remaining
        //   candidate is already worse than the k-th result by this margin, no
        //   further improvement is possible.
        //
        // fp16 gate (term_eps_fp16):
        //   Compute exact fp16 L2 of the frontier node; stop if it already
        //   exceeds the k-th fp16 distance by (1+term_eps_fp16).  Provides a
        //   tighter gate when routing PQ distances under-estimate true distances.
        const bool use_packed = graph_->hasPackedNodes();
        const bool has_tomb = graph_->hasTombstones();
        const bool sq4u_coloc_active =
            sq4u_active && !has_tomb && !graph_->hasAnyOverflow() &&
            !sq4u_nbr_blocks_.empty() &&
            sq4u_nbr_blocks_.size() == graph_->edgeCount() * static_cast<size_t>(sq4u_stride_);
        const float term_eps = params.term_eps;
        const float term_coeff = 1.0f + term_eps;
        float       term_coeff_cur = term_coeff;   // adaptive tightening (案B)
        float       d_k_prev       = std::numeric_limits<float>::max();
        int         no_improve_cnt = 0;
        const int   NO_IMPROVE_LIMIT = (params.crinn_no_improve_limit > 0)
            ? params.crinn_no_improve_limit
            : std::max(1, lp.ef_ * 2 / 3);  // CRINN-style: 2/3 of ef; uses lp.ef_ to respect adaptive_ef extension
        const float term_eps_fp16 = params.term_eps_fp16;
        const bool use_fp16_gate = (term_eps_fp16 >= 0.0f) && use_batch && !use_rpq_beam &&
                                   !is_inner_product_ && !raw_flat_.empty();
        const float term_coeff_fp16 = 1.0f + term_eps_fp16;
        // Compute the visited node's exact fp16 distance once when either the fp16 gate
        // (term_eps_fp16) or implicit rerank (function-scope implicit_active) needs it.
        const bool want_dxf = use_fp16_gate || implicit_active;
        std::priority_queue<float> dk_fp16;
        auto insert8_filtered_buf = [&](const uint32_t* ids, const float* dists) __attribute__((always_inline)) {
#if defined(__AVX2__)
            if (lp.size_ == lp.capacity_) {
                const __m256 vd   = _mm256_loadu_ps(dists);
                const __m256 vw   = _mm256_set1_ps(lp.data_[lp.size_ - 1].dist);
                const int mask    = _mm256_movemask_ps(_mm256_cmp_ps(vd, vw, _CMP_LT_OQ));
                if (!mask) return;
                if (__builtin_popcount(static_cast<unsigned>(mask)) <= 3) {
                    int m = mask;
                    while (m) {
                        const int idx = __builtin_ctz(m);
                        m &= m - 1;
                        lp.insert(ids[idx], dists[idx]);
                    }
                    return;
                }
            }
#endif
            lp.insert8(ids, dists);
        };
#if defined(__AVX512BW__) || defined(__AVX2__)
        const bool sq4u_fast_eligible =
            sq4u_active && !want_dxf && !ctx.sq4u_trace &&
            !graph_->hasAnyOverflow() &&
            (sq4u_coloc_active || sq4u_rec_.size() >= static_cast<size_t>(N) * static_cast<size_t>(sq4u_stride_)) &&
            (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 || sq4u_stride_ == 128);
#else
        const bool sq4u_fast_eligible = false;
#endif
        const bool fp16_fast_eligible =
            use_fp16_beam && !pdsq8_active && !want_dxf && term_eps < 0.0f && !has_tomb && !graph_->hasAnyOverflow() &&
            !raw_flat_.empty() && params.finger_gate_factor < 0.f && params.beam_rpq_filter_k == 0 &&
            params.beam_rpq_gate_margin < 0.f && params.nbr_chunk == 0 && !q_u8_ok &&
            static_cast<size_t>(N) * static_cast<size_t>(Draw) <= raw_flat_.size();
#if defined(__AVX2__)
        const bool rpq_fast_eligible =
            use_rpq_beam && hnsw_seed_active && use_direct_lut &&
            ctx.batch_lut.M <= 128 && !use_fp16_gate && !implicit_active && !use_packed;
#else
        const bool rpq_fast_eligible = false;
#endif
        if (sq4u_fast_eligible) {
#if defined(__AVX512BW__) || defined(__AVX2__)
            auto run_sq4u_fast = [&]<int STRIDE, bool COLOC, bool IP_MODE, bool HAS_TOMB>(
                std::integral_constant<int, STRIDE>, std::bool_constant<COLOC>,
                std::bool_constant<IP_MODE>, std::bool_constant<HAS_TOMB>) {
                const int8_t* uq = ctx.q_sq4u.data();
                const float   h  = sq4u_step_ * 0.5f;
                const __m128  vh2    = _mm_set1_ps(h * h);
                const __m128i vqq2   = _mm_set1_epi32(q_sq4u_qq2);
                const __m128  vbias  = _mm_set1_ps(q_sq4u_ip_bias);
                const __m128  vscale = _mm_set1_ps(q_sq4u_ip_scale);
                static const int coloc_vis_pf_env = []() -> int {
                    const char* s = getenv("AF_COLOC_VIS_PF");
                    return s ? std::max(0, atoi(s)) : -1;
                }();
                const int coloc_vis_pf = (coloc_vis_pf_env >= 0) ? coloc_vis_pf_env : (N > 4194304 ? 8 : 0);
                const uint8_t* sq4u_base = sq4u_rec_.data();
                constexpr int rec_cl = (STRIDE + 63) / 64;
                const int U_PFAH = af_resolve_pfah(params.sq4_pfah, prefetch_tune_.sq4_pfah,
                                                   prefetch_tune_.active, 32);
                const int eff_pfah = (params.sq4_pfah > 0 || prefetch_tune_.active)
                                         ? U_PFAH
                                         : std::max(4, 32 / rec_cl);
                auto prefetch_u_fast = [&](uint32_t id) __attribute__((always_inline)) {
                    if (id < N) {
                        const uint8_t* p = sq4u_base + static_cast<size_t>(id) * static_cast<size_t>(STRIDE);
                        for (int c = 0; c < rec_cl; ++c) __builtin_prefetch(p + 64 * c, 0, 1);
                    }
                };

                auto cvt_s = [&](__m128i vs) __attribute__((always_inline)) -> __m128 {
                    if constexpr (IP_MODE) {
                        return _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(vs), vscale), vbias);
                    } else {
                        const __m128i arg = _mm_add_epi32(vqq2, _mm_slli_epi32(vs, 2));
                        return _mm_mul_ps(vh2, _mm_cvtepi32_ps(arg));
                    }
                };

#if defined(__AVX512BW__)
                const __m512i m0F5 = _mm512_set1_epi8(0x0F);
#if !defined(__AVX512VNNI__)
                const __m512i ones5 = _mm512_set1_epi16(1);
#endif
                auto load_q5 = [&]() __attribute__((always_inline)) {
                    if constexpr (STRIDE == 16) {
                        struct R { __m512i qe, qo, gidx; };
                        return R{
                            _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq))),
                            _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq + 16))),
                            _mm512_set_epi32(0,0,0,0, 0,0,0,0, 0,0,0,0, 12,8,4,0)
                        };
                    } else if constexpr (STRIDE == 32) {
                        struct R { __m512i qe, qo, gidx; };
                        return R{
                            _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq))),
                            _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 32))),
                            _mm512_set_epi32(0,0,0,0, 0,0,0,0, 0,0,0,0, 24,16,8,0)
                        };
                    } else if constexpr (STRIDE == 64) {
                        struct R { __m512i qe, qo; };
                        return R{
                            _mm512_loadu_si512(reinterpret_cast<const void*>(uq)),
                            _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 64))
                        };
                    } else {
                        struct R { __m512i qe_lo, qo_lo, qe_hi, qo_hi; };
                        return R{
                            _mm512_loadu_si512(reinterpret_cast<const void*>(uq)),
                            _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 64)),
                            _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 128)),
                            _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 192))
                        };
                    }
                };
                const auto qr5 = load_q5();
                auto eval_pair5 = [&](__m512i v, __m512i qe, __m512i qo) __attribute__((always_inline)) -> __m512i {
                    const __m512i lo = _mm512_and_si512(v, m0F5);
                    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
                    const __m512i we = IP_MODE ? qe : _mm512_sub_epi8(lo, qe);
                    const __m512i wo = IP_MODE ? qo : _mm512_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__)
                    __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, we);
                    return _mm512_dpbusd_epi32(p, hi, wo);
#else
                    const __m512i a = _mm512_maddubs_epi16(lo, we);
                    const __m512i b = _mm512_maddubs_epi16(hi, wo);
                    return _mm512_madd_epi16(_mm512_add_epi16(a, b), ones5);
#endif
                };
                auto eval4 = [&](const uint8_t* const* ptrs, int k) __attribute__((always_inline)) -> __m128 {
                    if constexpr (STRIDE == 16) {
                        __m512i v = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k])));
                        v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 1])), 1);
                        v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 2])), 2);
                        v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 3])), 3);
                        __m512i t = eval_pair5(v, qr5.qe, qr5.qo);
                        t = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, _MM_PERM_CDAB));
                        t = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, _MM_PERM_BADC));
                        return cvt_s(_mm512_castsi512_si128(_mm512_permutexvar_epi32(qr5.gidx, t)));
                    } else if constexpr (STRIDE == 32) {
                        __m512i v01 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k])));
                        v01 = _mm512_inserti64x4(v01, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 1])), 1);
                        __m512i v23 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 2])));
                        v23 = _mm512_inserti64x4(v23, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 3])), 1);
                        __m512i t01 = eval_pair5(v01, qr5.qe, qr5.qo);
                        __m512i t23 = eval_pair5(v23, qr5.qe, qr5.qo);
                        t01 = _mm512_add_epi32(t01, _mm512_shuffle_epi32(t01, _MM_PERM_CDAB));
                        t23 = _mm512_add_epi32(t23, _mm512_shuffle_epi32(t23, _MM_PERM_CDAB));
                        t01 = _mm512_add_epi32(t01, _mm512_shuffle_epi32(t01, _MM_PERM_BADC));
                        t23 = _mm512_add_epi32(t23, _mm512_shuffle_epi32(t23, _MM_PERM_BADC));
                        t01 = _mm512_add_epi32(t01, _mm512_shuffle_i32x4(t01, t01, _MM_PERM_CDAB));
                        t23 = _mm512_add_epi32(t23, _mm512_shuffle_i32x4(t23, t23, _MM_PERM_CDAB));
                        return cvt_s(_mm512_castsi512_si128(_mm512_permutex2var_epi32(t01, qr5.gidx, t23)));
                    } else if constexpr (STRIDE == 64) {
                        const __m512i p0 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptrs[k])),     qr5.qe, qr5.qo);
                        const __m512i p1 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptrs[k + 1])), qr5.qe, qr5.qo);
                        const __m512i p2 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptrs[k + 2])), qr5.qe, qr5.qo);
                        const __m512i p3 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptrs[k + 3])), qr5.qe, qr5.qo);
                        alignas(16) int32_t s4[4];
                        hsum4_i32_avx512(p0, p1, p2, p3, s4);
                        return cvt_s(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s4)));
                    } else {
                        auto eval_u128 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m512i {
                            const __m512i plo = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptr)),      qr5.qe_lo, qr5.qo_lo);
                            const __m512i phi = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptr + 64)), qr5.qe_hi, qr5.qo_hi);
                            return _mm512_add_epi32(plo, phi);
                        };
                        alignas(16) int32_t s4[4];
                        hsum4_i32_avx512(eval_u128(ptrs[k]), eval_u128(ptrs[k + 1]),
                                         eval_u128(ptrs[k + 2]), eval_u128(ptrs[k + 3]), s4);
                        return cvt_s(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s4)));
                    }
                };
#else
                const __m256i m0F  = _mm256_set1_epi8(0x0F);
                const __m256i ones = _mm256_set1_epi16(1);
                auto load_q2 = [&]() __attribute__((always_inline)) {
                    if constexpr (STRIDE == 16) {
                        struct R { __m256i qe, qo; };
                        return R{
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq))),
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq + 16)))
                        };
                    } else if constexpr (STRIDE == 32) {
                        struct R { __m256i qe, qo; };
                        return R{
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq)),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 32))
                        };
                    } else if constexpr (STRIDE == 64) {
                        struct R { __m256i qe_lo, qo_lo, qe_hi, qo_hi; };
                        return R{
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq)),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 32)),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 64)),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 96))
                        };
                    } else {
                        struct R { __m256i q0e, q0o, q1e, q1o, q2e, q2o, q3e, q3o; };
                        return R{
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq)),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 32)),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 64)),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 96)),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 128)),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 160)),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 192)),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 224))
                        };
                    }
                };
                const auto qr2 = load_q2();
                auto eval_pair2 = [&](__m256i v, __m256i qe, __m256i qo) __attribute__((always_inline)) -> __m256i {
                    const __m256i lo = _mm256_and_si256(v, m0F);
                    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
                    const __m256i we = IP_MODE ? qe : _mm256_sub_epi8(lo, qe);
                    const __m256i wo = IP_MODE ? qo : _mm256_sub_epi8(hi, qo);
                    const __m256i a  = _mm256_maddubs_epi16(lo, we);
                    const __m256i b  = _mm256_maddubs_epi16(hi, wo);
                    return _mm256_madd_epi16(_mm256_add_epi16(a, b), ones);
                };
                auto eval4 = [&](const uint8_t* const* ptrs, int k) __attribute__((always_inline)) -> __m128 {
                    if constexpr (STRIDE == 16) {
                        const __m256i v01 = _mm256_inserti128_si256(
                            _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k]))),
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 1])), 1);
                        const __m256i v23 = _mm256_inserti128_si256(
                            _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 2]))),
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 3])), 1);
                        const __m256i h1 = _mm256_hadd_epi32(eval_pair2(v01, qr2.qe, qr2.qo),
                                                             eval_pair2(v23, qr2.qe, qr2.qo));
                        const __m256i h2 = _mm256_hadd_epi32(h1, h1);
                        return cvt_s(_mm_unpacklo_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256(h2, 1)));
                    } else if constexpr (STRIDE == 32) {
                        const __m256i h01 = _mm256_hadd_epi32(
                            eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k])),     qr2.qe, qr2.qo),
                            eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 1])), qr2.qe, qr2.qo));
                        const __m256i h23 = _mm256_hadd_epi32(
                            eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 2])), qr2.qe, qr2.qo),
                            eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 3])), qr2.qe, qr2.qo));
                        const __m256i h = _mm256_hadd_epi32(h01, h23);
                        return cvt_s(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)));
                    } else if constexpr (STRIDE == 64) {
                        auto eval_u64 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m256i {
                            const __m256i plo = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)),      qr2.qe_lo, qr2.qo_lo);
                            const __m256i phi = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32)), qr2.qe_hi, qr2.qo_hi);
                            return _mm256_add_epi32(plo, phi);
                        };
                        alignas(16) int32_t s4[4];
                        hsum4_i32_avx2(eval_u64(ptrs[k]), eval_u64(ptrs[k + 1]),
                                       eval_u64(ptrs[k + 2]), eval_u64(ptrs[k + 3]), s4);
                        return cvt_s(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s4)));
                    } else {
                        auto eval_u128 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m256i {
                            const __m256i p0 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)),      qr2.q0e, qr2.q0o);
                            const __m256i p1 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32)), qr2.q1e, qr2.q1o);
                            const __m256i p2 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 64)), qr2.q2e, qr2.q2o);
                            const __m256i p3 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 96)), qr2.q3e, qr2.q3o);
                            return _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3));
                        };
                        alignas(16) int32_t s4[4];
                        hsum4_i32_avx2(eval_u128(ptrs[k]), eval_u128(ptrs[k + 1]),
                                       eval_u128(ptrs[k + 2]), eval_u128(ptrs[k + 3]), s4);
                        return cvt_s(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s4)));
                    }
                };
#endif

                uint32_t u_batch[8];
                const uint8_t* u_ptrs[8];
                alignas(32) float u_d8[8];

                while (lp.has_next()) {
                    const float dx = lp.data_[lp.cur_].dist;
                    if (term_eps >= 0.0f && lp.size_ >= k_out) {
                        const float d_k_cur = lp.data_[k_out - 1].dist;
                        if (d_k_cur > 0.0f && dx > term_coeff * d_k_cur) break;
                    }
                    const uint32_t x = lp.pop();
                    uint32_t pf2_pred = UINT32_MAX;
                    if (lp.cur_ < lp.size_) {
                        const uint32_t nxt = BeamPool::rawid(lp.data_[lp.cur_].id);
                        pf2_pred = nxt;
                        if (use_packed) graph_->prefetchPackedNode(nxt);
                        else            graph_->prefetchNeighborsFull(nxt);
                        if (!use_packed) {
                            for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                                if (!BeamPool::checked(lp.data_[p].id)) {
                                    graph_->prefetchNeighborsFull(BeamPool::rawid(lp.data_[p].id));
                                    break;
                                }
                            }
                        }
                    }
                    results.push_back({dx, x});
                    ++n_visits;
                    if (lp.size_ >= k_out) {
                        const float d_k_cur = lp.data_[k_out - 1].dist;
                        if (d_k_cur < d_k_prev - 1e-8f) {
                            d_k_prev = d_k_cur;
                            no_improve_cnt = 0;
                        } else if (++no_improve_cnt >= NO_IMPROVE_LIMIT) {
                            break;
                        }
                    }

                    const SoAGraph::NeighborView u_csr = graph_->getNeighbors(x);
                    const uint32_t* u_ids = u_csr.data;
                    const size_t    u_cnt = u_csr.size();
                    if (u_cnt == 0) continue;
                    ensure_vis_room(u_cnt);

                    static const int env_sq4u_vfp = []() -> int {
                        const char* s = std::getenv("AF_SQ4U_VFP");
                        return s ? std::atoi(s) : 1;
                    }();
                    bool ran_sbv = false;
                    const uint8_t* u_blk = nullptr;
                    if constexpr (COLOC) {
                        u_blk = sq4u_nbr_blocks_.data() + graph_->edgeOffset(x) * static_cast<size_t>(STRIDE);
                        if (!pf2hop_active) {
                            const size_t blk_bytes = std::min<size_t>(u_cnt * static_cast<size_t>(STRIDE), 1024);
                            for (size_t off = 0; off < blk_bytes; off += 64)
                                __builtin_prefetch(u_blk + off, 0, 1);
                        }
                        static const int env_coloc_sbv = []() -> int {
                            const char* s = std::getenv("AF_COLOC_SBV");
                            return s ? std::atoi(s) : 1;
                        }();
                        if (env_coloc_sbv != 0) {
                            const uint64_t ns = use_vis_ht
                                ? sq4u_score_coloc_sbv_lp<STRIDE, IP_MODE, true>(
                                    uq, q_sq4u_qq2, sq4u_step_, q_sq4u_ip_bias, q_sq4u_ip_scale,
                                    u_ids, u_blk, u_cnt, N, lp, ctx.vis_ht, ctx.vis, ctx.vis_list)
                                : sq4u_score_coloc_sbv_lp<STRIDE, IP_MODE, false>(
                                    uq, q_sq4u_qq2, sq4u_step_, q_sq4u_ip_bias, q_sq4u_ip_scale,
                                    u_ids, u_blk, u_cnt, N, lp, ctx.vis_ht, ctx.vis, ctx.vis_list);
                            n_sq4u += ns;
                            n_sq4u_beam += ns;
                            ran_sbv = true;
                        }
                    } else if (env_sq4u_vfp == 0) {
                        for (int pf = 0; pf < eff_pfah && static_cast<size_t>(pf) < u_cnt; ++pf)
                            prefetch_u_fast(u_ids[pf]);
                    }

                    if (!ran_sbv) {
                        auto flush_sq4u_tail = [&](const uint32_t* ids, const uint8_t* const* ptrs, int cnt) __attribute__((always_inline)) {
                            int k = 0;
                            int m4_skip = -1;
                            if (cnt >= 4) {
                                const __m128 d4 = eval4(ptrs, 0);
                                if (lp.size_ == lp.capacity_) {
                                    const __m128 vw4 = _mm_set1_ps(lp.data_[lp.size_ - 1].dist);
                                    m4_skip = _mm_movemask_ps(_mm_cmp_ps(d4, vw4, _CMP_LT_OQ));
                                }
                                _mm_store_ps(u_d8, d4);
                                k = 4;
                            }
                            for (; k < cnt; ++k) {
                                if constexpr (IP_MODE) {
                                    u_d8[k] = sq4u::dist_ip_from_S(sq4u::S_ip_kernel(ptrs[k], uq, STRIDE),
                                                                   q_sq4u_ip_bias, q_sq4u_ip_scale);
                                } else {
                                    u_d8[k] = sq4u::dist_from_S(sq4u::S_kernel(ptrs[k], uq, STRIDE),
                                                                q_sq4u_qq2, sq4u_step_);
                                }
                            }
                            if (m4_skip >= 0) {
                                int m = m4_skip;
                                while (m) {
                                    const int idx = __builtin_ctz(m);
                                    m &= m - 1;
                                    lp.insert(ids[idx], u_d8[idx]);
                                }
                                for (int i = 4; i < cnt; ++i) lp.insert(ids[i], u_d8[i]);
                            } else {
                                for (int i = 0; i < cnt; ++i) lp.insert(ids[i], u_d8[i]);
                            }
                            n_sq4u += static_cast<uint64_t>(cnt);
                            n_sq4u_beam += static_cast<uint64_t>(cnt);
                        };
                        if constexpr (!COLOC) {
                            if (env_sq4u_vfp != 0) {
                                uint32_t unvis_ids[128];
                                const uint8_t* unvis_ptrs[128];
                                auto run_vfp_chunks = [&](auto use_ht_c) {
                                    constexpr bool kUseHt = decltype(use_ht_c)::value;
                                    for (size_t chunk_start = 0; chunk_start < u_cnt; chunk_start += 128) {
                                        const size_t chunk_end = std::min(u_cnt, chunk_start + 128);
                                        int unvis_cnt = 0;
                                        for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
                                            const uint32_t u = u_ids[ni];
                                            if (u >= N) [[unlikely]] continue;
                                            if constexpr (HAS_TOMB) {
                                                if (graph_->isTombstone(u)) [[unlikely]] {
                                                    ++n_sq4u_tomb;
                                                    continue;
                                                }
                                            }
                                            if constexpr (kUseHt) {
                                                if (ctx.vis_ht.check_and_mark(u)) continue;
                                            } else {
                                                if (check_and_mark_visited(u)) continue;
                                            }
                                            const uint8_t* vp = sq4u_base + static_cast<size_t>(u) * static_cast<size_t>(STRIDE);
                                            for (int c = 0; c < rec_cl; ++c) __builtin_prefetch(vp + 64 * c, 0, 1);
                                            unvis_ids[unvis_cnt]  = u;
                                            unvis_ptrs[unvis_cnt] = vp;
                                            ++unvis_cnt;
                                        }
                                        int ui = 0;
                                        for (; ui + 8 <= unvis_cnt; ui += 8) {
                                            const __m128 d_lo = eval4(unvis_ptrs + ui, 0);
                                            const __m128 d_hi = eval4(unvis_ptrs + ui, 4);
                                            const __m256 vd   = _mm256_set_m128(d_hi, d_lo);
                                            _mm256_store_ps(u_d8, vd);
                                            insert8_filtered_buf(unvis_ids + ui, u_d8);
                                            n_sq4u += 8; n_sq4u_beam += 8;
                                        }
                                        if (ui < unvis_cnt)
                                            flush_sq4u_tail(unvis_ids + ui, unvis_ptrs + ui, unvis_cnt - ui);
                                    }
                                };
                                if (use_vis_ht) run_vfp_chunks(std::true_type{});
                                else            run_vfp_chunks(std::false_type{});
                            }
                        }
                        if (COLOC || env_sq4u_vfp == 0) {
                            int u_bcnt = 0;
                            for (size_t ni = 0; ni < u_cnt; ++ni) {
                                if constexpr (COLOC) {
                                    if (!use_vis_ht && coloc_vis_pf > 0 && ni + static_cast<size_t>(coloc_vis_pf) < u_cnt) {
                                        const uint32_t pfu = u_ids[ni + static_cast<size_t>(coloc_vis_pf)];
                                        if (pfu < N) __builtin_prefetch(&ctx.vis[pfu >> 6], 0, 1);
                                    }
                                } else {
                                    if (ni + static_cast<size_t>(eff_pfah) < u_cnt)
                                        prefetch_u_fast(u_ids[ni + static_cast<size_t>(eff_pfah)]);
                                }
                                const uint32_t u = u_ids[ni];
                                if (u >= N) [[unlikely]] continue;
                                if constexpr (HAS_TOMB) {
                                    if (graph_->isTombstone(u)) [[unlikely]] {
                                        ++n_sq4u_tomb;
                                        continue;
                                    }
                                }
                                if (check_and_mark_visited(u)) continue;
                                u_batch[u_bcnt] = u;
                                if constexpr (COLOC) {
                                    u_ptrs[u_bcnt] = u_blk + ni * static_cast<size_t>(STRIDE);
                                } else {
                                    u_ptrs[u_bcnt] = sq4u_base + static_cast<size_t>(u) * static_cast<size_t>(STRIDE);
                                }
                                if (++u_bcnt == 8) {
                                    const __m128 d_lo = eval4(u_ptrs, 0);
                                    const __m128 d_hi = eval4(u_ptrs, 4);
                                    const __m256 vd   = _mm256_set_m128(d_hi, d_lo);
                                    _mm256_store_ps(u_d8, vd);
                                    insert8_filtered_buf(u_batch, u_d8);
                                    n_sq4u += 8; n_sq4u_beam += 8;
                                    u_bcnt = 0;
                                }
                            }
                            if (u_bcnt > 0) flush_sq4u_tail(u_batch, u_ptrs, u_bcnt);
                        }
                    }

                    if (pf2hop_active && lp.cur_ < lp.size_) {
                        ++n_pf2hop;
                        if constexpr (COLOC) {
                            auto pf_coloc_u = [&](uint32_t f, size_t max_bytes) {
                                if (f >= N) return;
                                const SoAGraph::NeighborView v = graph_->getNeighbors(f);
                                const uint8_t* fblk =
                                    sq4u_nbr_blocks_.data() + graph_->edgeOffset(f) * static_cast<size_t>(STRIDE);
                                const size_t fbytes = std::min<size_t>(v.size() * static_cast<size_t>(STRIDE), max_bytes);
                                for (size_t off = 0; off < fbytes; off += 64)
                                    __builtin_prefetch(fblk + off, 0, 1);
                            };
                            const uint32_t nf = BeamPool::rawid(lp.data_[lp.cur_].id);
                            if (nf != pf2_pred) graph_->prefetchNeighborsFull(nf);
                            pf_coloc_u(nf, 1024);
                            for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                                if (!BeamPool::checked(lp.data_[p].id)) {
                                    pf_coloc_u(BeamPool::rawid(lp.data_[p].id), 512);
                                    break;
                                }
                            }
                        } else {
                            auto pf_records_u = [&](uint32_t f) {
                                if (f >= N) return;
                                const SoAGraph::NeighborView v = graph_->getNeighbors(f);
                                const size_t pf_lim = std::min<size_t>(v.size(), static_cast<size_t>(std::max(8, 32 / rec_cl)));
                                for (size_t i = 0; i < pf_lim; ++i) prefetch_u_fast(v.data[i]);
                            };
                            const uint32_t nf = BeamPool::rawid(lp.data_[lp.cur_].id);
                            if (nf != pf2_pred) graph_->prefetchNeighborsFull(nf);
                            pf_records_u(nf);
                            for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                                if (!BeamPool::checked(lp.data_[p].id)) {
                                    pf_records_u(BeamPool::rawid(lp.data_[p].id));
                                    break;
                                }
                            }
                        }
                    }
                }
            };
            auto dispatch_sq4u = [&](auto coloc_c, auto ip_c, auto tomb_c) {
                if      (sq4u_stride_ == 16)  run_sq4u_fast(std::integral_constant<int, 16>{},  coloc_c, ip_c, tomb_c);
                else if (sq4u_stride_ == 32)  run_sq4u_fast(std::integral_constant<int, 32>{},  coloc_c, ip_c, tomb_c);
                else if (sq4u_stride_ == 64)  run_sq4u_fast(std::integral_constant<int, 64>{},  coloc_c, ip_c, tomb_c);
                else                          run_sq4u_fast(std::integral_constant<int, 128>{}, coloc_c, ip_c, tomb_c);
            };
            auto dispatch_sq4u_tomb = [&](auto coloc_c, auto ip_c) {
                if (has_tomb) dispatch_sq4u(coloc_c, ip_c, std::true_type{});
                else          dispatch_sq4u(coloc_c, ip_c, std::false_type{});
            };
            if (sq4u_coloc_active) {
                if (sq4u_ip_active) dispatch_sq4u(std::true_type{},  std::true_type{},  std::false_type{});
                else                dispatch_sq4u(std::true_type{},  std::false_type{}, std::false_type{});
            } else {
                if (sq4u_ip_active) dispatch_sq4u_tomb(std::false_type{}, std::true_type{});
                else                dispatch_sq4u_tomb(std::false_type{}, std::false_type{});
            }
#endif
        } else if (pdsq8_active) {
            const uint8_t* const pd_base = raw_pdsq8_codes_.data();
            const int pd_cl = pd_dmain / 64;
            uint32_t unvis_ids[128];
            const uint8_t* unvis_ptrs[128];

            while (lp.has_next()) {
                const float dx = lp.data_[lp.cur_].dist;
                if (term_eps >= 0.0f && lp.size_ >= k_out) {
                    const float d_k_cur = lp.data_[k_out - 1].dist;
                    if (d_k_cur > 0.0f && dx > term_coeff * d_k_cur) break;
                }
                const uint32_t x = lp.pop();
                uint32_t pf2_pred = UINT32_MAX;
                if (lp.cur_ < lp.size_) {
                    const uint32_t nxt = BeamPool::rawid(lp.data_[lp.cur_].id);
                    pf2_pred = nxt;
                    if (use_packed) graph_->prefetchPackedNode(nxt);
                    else            graph_->prefetchNeighborsFull(nxt);
                    if (!use_packed) {
                        for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                            if (!BeamPool::checked(lp.data_[p].id)) {
                                graph_->prefetchNeighborsFull(BeamPool::rawid(lp.data_[p].id));
                                break;
                            }
                        }
                    }
                }
                results.push_back({dx, x});
                ++n_visits;
                if (lp.size_ >= k_out) {
                    const float d_k_cur = lp.data_[k_out - 1].dist;
                    if (d_k_cur < d_k_prev - 1e-8f) {
                        d_k_prev = d_k_cur;
                        no_improve_cnt = 0;
                    } else if (++no_improve_cnt >= NO_IMPROVE_LIMIT) {
                        break;
                    }
                }

                const SoAGraph::NeighborView pd_nbrs = graph_->getNeighbors(x);
                const uint32_t* pd_ids = pd_nbrs.data;
                const size_t    pd_cnt = pd_nbrs.size();
                if (pd_cnt == 0) continue;
                ensure_vis_room(pd_cnt);

                for (size_t chunk_start = 0; chunk_start < pd_cnt; chunk_start += 128) {
                    const size_t chunk_end = std::min(pd_cnt, chunk_start + 128);
                    int unvis_cnt = 0;
                    if (use_vis_ht) {
                        for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
                            const uint32_t u = pd_ids[ni];
                            if (u >= N) [[unlikely]] continue;
                            if (ctx.vis_ht.check_and_mark(u)) continue;
                            const uint8_t* vp = pd_base + static_cast<size_t>(u) * static_cast<size_t>(pd_dmain);
                            for (int cl = 0; cl < pd_cl; ++cl)
                                __builtin_prefetch(vp + 64 * cl, 0, 1);
                            unvis_ids[unvis_cnt]  = u;
                            unvis_ptrs[unvis_cnt] = vp;
                            ++unvis_cnt;
                        }
                    } else {
                        for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
                            const uint32_t u = pd_ids[ni];
                            if (u >= N) [[unlikely]] continue;
                            if (check_and_mark_visited(u)) continue;
                            const uint8_t* vp = pd_base + static_cast<size_t>(u) * static_cast<size_t>(pd_dmain);
                            for (int cl = 0; cl < pd_cl; ++cl)
                                __builtin_prefetch(vp + 64 * cl, 0, 1);
                            unvis_ids[unvis_cnt]  = u;
                            unvis_ptrs[unvis_cnt] = vp;
                            ++unvis_cnt;
                        }
                    }
                    pdsq8_score_unvis_lp(pd_dmain, q_pd_i8, pdsq8_bias, pdsq8_scale,
                                         unvis_ids, unvis_ptrs, unvis_cnt, lp);
                }

                if (lp.cur_ < lp.size_) {
                    const uint32_t new_front = BeamPool::rawid(lp.data_[lp.cur_].id);
                    if (new_front != pf2_pred) graph_->prefetchNeighborsFull(new_front);
                    for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                        if (!BeamPool::checked(lp.data_[p].id)) {
                            graph_->prefetchNeighborsFull(BeamPool::rawid(lp.data_[p].id));
                            break;
                        }
                    }
                }
            }
        } else if (fp16_fast_eligible) {
            int d_ip_eff = Draw;
            if (is_angular_ || is_inner_product_) {
                while (d_ip_eff > 0 && q_ptr[d_ip_eff - 1] == 0.0f) --d_ip_eff;
            }
            const int n_cl_full = (d_ip_eff * 2 + 63) / 64;
            const int beam_pl   = af_resolve_pfah(params.beam_pl, prefetch_tune_.beam_pl, prefetch_tune_.active, 0);
            const int n_cl      = (beam_pl > 0 && beam_pl < n_cl_full) ? beam_pl : n_cl_full;
            const uint16_t* raw_base = raw_flat_.data();
            uint32_t unvis_ids[128];
            const uint16_t* unvis_ptrs[128];
            alignas(32) float d8[8];

            while (lp.has_next()) {
                const float dx = lp.data_[lp.cur_].dist;
                const uint32_t x = lp.pop();
                uint32_t pf2_pred = UINT32_MAX;
                if (lp.cur_ < lp.size_) {
                    const uint32_t nxt = BeamPool::rawid(lp.data_[lp.cur_].id);
                    pf2_pred = nxt;
                    if (use_packed) graph_->prefetchPackedNode(nxt);
                    else            graph_->prefetchNeighborsFull(nxt);
                    if (!use_packed) {
                        for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                            if (!BeamPool::checked(lp.data_[p].id)) {
                                graph_->prefetchNeighborsFull(BeamPool::rawid(lp.data_[p].id));
                                break;
                            }
                        }
                    }
                }
                results.push_back({dx, x});
                ++n_visits;
                if (lp.size_ >= k_out) {
                    const float d_k_cur = lp.data_[k_out - 1].dist;
                    if (d_k_cur < d_k_prev - 1e-8f) {
                        d_k_prev = d_k_cur;
                        no_improve_cnt = 0;
                    } else if (++no_improve_cnt >= NO_IMPROVE_LIMIT) {
                        break;
                    }
                }

                const SoAGraph::NeighborView fp_nbrs = graph_->getNeighbors(x);
                const uint32_t* fp_ids = fp_nbrs.data;
                const size_t    fp_cnt = fp_nbrs.size();
                if (fp_cnt == 0) continue;

                for (size_t chunk_start = 0; chunk_start < fp_cnt; chunk_start += 128) {
                    const size_t chunk_end = std::min(fp_cnt, chunk_start + 128);
                    int unvis_cnt = 0;
                    for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
                        const uint32_t u = fp_ids[ni];
                        if (u >= N) [[unlikely]] continue;
                        if (check_and_mark_visited(u)) continue;
                        const uint16_t* vp = raw_base + static_cast<size_t>(u) * static_cast<size_t>(Draw);
                        for (int cl = 0; cl < n_cl; ++cl)
                            __builtin_prefetch(vp + 32 * cl, 0, 1);
                        unvis_ids[unvis_cnt]  = u;
                        unvis_ptrs[unvis_cnt] = vp;
                        ++unvis_cnt;
                    }
                    int ui = 0;
                    for (; ui + 8 <= unvis_cnt; ui += 8) {
                        eval_fp16_8x(q_ptr,
                                     unvis_ptrs[ui],     unvis_ptrs[ui + 1],
                                     unvis_ptrs[ui + 2], unvis_ptrs[ui + 3],
                                     unvis_ptrs[ui + 4], unvis_ptrs[ui + 5],
                                     unvis_ptrs[ui + 6], unvis_ptrs[ui + 7],
                                     d_ip_eff, d8);
                        insert8_filtered_buf(unvis_ids + ui, d8);
                    }
                    if (ui + 4 <= unvis_cnt) {
                        float d4[4];
                        eval_fp16_4x(q_ptr,
                                     unvis_ptrs[ui],     unvis_ptrs[ui + 1],
                                     unvis_ptrs[ui + 2], unvis_ptrs[ui + 3],
                                     d_ip_eff, d4);
                        int m4 = -1;
                        if (lp.size_ == lp.capacity_) {
                            const __m128 vw4 = _mm_set1_ps(lp.data_[lp.size_ - 1].dist);
                            m4 = _mm_movemask_ps(_mm_cmp_ps(_mm_loadu_ps(d4), vw4, _CMP_LT_OQ));
                        }
                        if (m4 >= 0) {
                            int m = m4;
                            while (m) {
                                const int idx = __builtin_ctz(m);
                                m &= m - 1;
                                lp.insert(unvis_ids[ui + idx], d4[idx]);
                            }
                        } else {
                            for (int j = 0; j < 4; ++j) lp.insert(unvis_ids[ui + j], d4[j]);
                        }
                        ui += 4;
                    }
                    for (; ui < unvis_cnt; ++ui)
                        lp.insert(unvis_ids[ui], eval_fp16_1x(q_ptr, unvis_ptrs[ui], d_ip_eff));
                }

                if (lp.cur_ < lp.size_) {
                    const uint32_t new_front = BeamPool::rawid(lp.data_[lp.cur_].id);
                    if (new_front != pf2_pred) graph_->prefetchNeighborsFull(new_front);
                    for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                        if (!BeamPool::checked(lp.data_[p].id)) {
                            graph_->prefetchNeighborsFull(BeamPool::rawid(lp.data_[p].id));
                            break;
                        }
                    }
                }
            }
        } else if (rpq_fast_eligible) {
#if defined(__AVX2__)
            const RoutingPQLUT& lut = ctx.batch_lut;
            const float  lut_scale     = lut.scale;
            const float  lut_toff      = lut.total_offset;
            const double inv_lut_scale = 1.0 / static_cast<double>(lut_scale);
            const size_t blk_bytes     = graph_->rpqBlockBytes();
            const bool   has_ov        = graph_->hasAnyOverflow();
            auto get_worst_q16 = [&]() -> int16_t {
                if (lp.size_ < lp.capacity_) return 32767;
                const double w = static_cast<double>(lp.data_[lp.capacity_ - 1].dist);
                const double q = std::ceil((w - static_cast<double>(lut_toff)) * inv_lut_scale) + 1.0;
                if (q >= 32767.0) return 32767;
                if (q < 0.0) return -1;
                return static_cast<int16_t>(q);
            };
            alignas(32) int16_t accbuf[16];
            auto emit_i16_blocks = [&](uint32_t b_start, int nb, const __m256i* accs,
                                       const uint32_t* nbr_ids, size_t n_nbrs) __attribute__((always_inline)) {
                int16_t wq = get_worst_q16();
                if (wq < 32767) {
                    for (int bi = 0; bi < nb; ++bi) {
                        if (bi > 0) wq = get_worst_q16();
                        const __m256i vwq   = _mm256_set1_epi16(wq);
                        const uint32_t base = (b_start + static_cast<uint32_t>(bi)) * 16u;
                        const uint32_t cnt  = static_cast<uint32_t>(std::min<size_t>(16, n_nbrs - base));
#if defined(__AVX512BW__) && defined(__AVX512VL__)
                        uint32_t m = static_cast<uint32_t>(_mm256_cmpgt_epi16_mask(vwq, accs[bi]));
                        if (cnt < 16) m &= (1u << cnt) - 1u;
                        if (!m) continue;
                        _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf), accs[bi]);
                        while (m) {
                            const uint32_t pos = static_cast<uint32_t>(__builtin_ctz(m));
                            m &= m - 1;
#else
                        uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi16(vwq, accs[bi])));
                        if (cnt < 16) m &= (1u << (2 * cnt)) - 1u;
                        m &= 0x55555555u;
                        if (!m) continue;
                        _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf), accs[bi]);
                        while (m) {
                            const int bit = __builtin_ctz(m);
                            m &= m - 1;
                            const uint32_t pos = static_cast<uint32_t>(bit >> 1);
#endif
                            const uint32_t u = nbr_ids[base + pos];
                            if (u >= N) [[unlikely]] continue;
                            if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                            if (check_and_mark_visited(u)) continue;
                            const float f = static_cast<float>(static_cast<uint16_t>(accbuf[pos])) * lut_scale + lut_toff;
                            if (lp.insert(u, f)) {
                                graph_->prefetchRoutingPQ(u);
                                graph_->prefetchNeighborsFull(u);
                            }
                        }
                    }
                } else {
                    for (int bi = 0; bi < nb; ++bi) {
                        _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf), accs[bi]);
                        const uint32_t base = (b_start + static_cast<uint32_t>(bi)) * 16u;
                        const uint32_t cnt  = static_cast<uint32_t>(std::min<size_t>(16, n_nbrs - base));
                        for (uint32_t pos = 0; pos < cnt; ++pos) {
                            const uint32_t u = nbr_ids[base + pos];
                            if (u >= N) [[unlikely]] continue;
                            if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                            if (check_and_mark_visited(u)) continue;
                            const float f = static_cast<float>(static_cast<uint16_t>(accbuf[pos])) * lut_scale + lut_toff;
                            if (lp.insert(u, f)) {
                                graph_->prefetchRoutingPQ(u);
                                graph_->prefetchNeighborsFull(u);
                            }
                        }
                    }
                }
            };

            while (lp.has_next()) {
                const float dx = lp.data_[lp.cur_].dist;
                if (term_eps >= 0.0f && lp.size_ >= k_out &&
                    pool_eps_stop(dx, term_coeff_cur, lp.data_[k_out - 1].dist, true))
                    break;
                const uint32_t x = lp.pop();
                if (lp.cur_ < lp.size_) {
                    const uint32_t nxt = BeamPool::rawid(lp.data_[lp.cur_].id);
                    graph_->prefetchRoutingPQ(nxt);
                    graph_->prefetchNeighborsFull(nxt);
                    for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                        if (!BeamPool::checked(lp.data_[p].id)) {
                            const uint32_t u2 = BeamPool::rawid(lp.data_[p].id);
                            graph_->prefetchRoutingPQ(u2);
                            graph_->prefetchNeighborsFull(u2);
                            break;
                        }
                    }
                }
                results.push_back({dx, x});
                ++n_visits;
                if (has_ov) {
                    auto ov = graph_->getOverflow(x);
                    for (size_t oi = 0; oi < ov.size(); ++oi) {
                        const uint32_t u = ov[oi];
                        if (u >= N) continue;
                        if (has_tomb && graph_->isTombstone(u)) continue;
                        if (check_and_mark_visited(u)) continue;
                        lp.insert(u, exact_fp16(u));
                    }
                }
                if (lp.size_ >= k_out) {
                    const float d_k_cur = lp.data_[k_out - 1].dist;
                    if (d_k_cur < d_k_prev - 1e-8f) {
                        term_coeff_cur = term_coeff;
                        d_k_prev = d_k_cur;
                        no_improve_cnt = 0;
                    } else {
                        ++no_improve_cnt;
                        if (no_improve_cnt == k_out && term_eps >= 0.0f)
                            term_coeff_cur = 1.0f + (term_eps * 0.7f);
                        if (no_improve_cnt >= NO_IMPROVE_LIMIT)
                            break;
                    }
                }

                const uint8_t* blocks = graph_->rpqBlocks(x);
                const uint32_t nblk   = graph_->rpqNumBlocks(x);
                if (!blocks || nblk == 0) continue;
                const SoAGraph::NeighborView csr_nbrs = graph_->getNeighbors(x);
                const uint32_t* nbr_ids = csr_nbrs.data;
                const size_t    n_nbrs  = csr_nbrs.size();
                if (n_nbrs == 0) continue;

                for (uint32_t pb = 1; pb < nblk; ++pb)
                    __builtin_prefetch(blocks + static_cast<size_t>(pb) * blk_bytes, 0, 0);

                uint32_t b = 0;
                for (; b + 3 < nblk; b += 4) {
                    __m256i accs[4];
                    gpq4_batch_i16_4block(blocks + static_cast<size_t>(b)     * blk_bytes,
                                          blocks + static_cast<size_t>(b + 1) * blk_bytes,
                                          blocks + static_cast<size_t>(b + 2) * blk_bytes,
                                          blocks + static_cast<size_t>(b + 3) * blk_bytes,
                                          lut, accs[0], accs[1], accs[2], accs[3]);
                    emit_i16_blocks(b, 4, accs, nbr_ids, n_nbrs);
                }
                if (b + 1 < nblk) {
                    __m256i accs[2];
                    gpq4_batch_i16_2block(blocks + static_cast<size_t>(b)     * blk_bytes,
                                          blocks + static_cast<size_t>(b + 1) * blk_bytes,
                                          lut, accs[0], accs[1]);
                    emit_i16_blocks(b, 2, accs, nbr_ids, n_nbrs);
                    b += 2;
                }
                if (b < nblk) {
                    __m256i acc0;
                    gpq4_batch_i16_1block(blocks + static_cast<size_t>(b) * blk_bytes, lut, acc0);
                    emit_i16_blocks(b, 1, &acc0, nbr_ids, n_nbrs);
                }
            }
#endif
        } else
        while (lp.has_next()) {
            float dx = lp.data_[lp.cur_].dist;
            if (term_eps >= 0.0f && lp.size_ >= k_out &&
                pool_eps_stop(dx, term_coeff_cur, lp.data_[k_out - 1].dist,
                              use_rpq_beam || is_inner_product_ || sq4u_ip_active))
                break;
            uint32_t frontier_id = BeamPool::rawid(lp.data_[lp.cur_].id);
            float dxf = 0.f;
            if (want_dxf) {
                dxf = exact_fp16(frontier_id);
                if (use_fp16_gate &&
                    (int)dk_fp16.size() >= k_out && dxf > term_coeff_fp16 * dk_fp16.top())
                    break;
            }
            uint32_t x = lp.pop();
            uint32_t nxt_prefetched = UINT32_MAX; // track which fp16 vector was prefetched for next frontier
            uint32_t pf2_pred = UINT32_MAX;       // pf2hop: frontier whose adjacency was prefetched at hop start
            if (lp.cur_ < lp.size_) {
                uint32_t nxt = BeamPool::rawid(lp.data_[lp.cur_].id);
                pf2_pred = nxt;
                if (want_dxf && !raw_flat_.empty()) {
                    nxt_prefetched = nxt;
                    if ((size_t)nxt * Draw + Draw <= raw_flat_.size()) {
                        const uint16_t* p = raw_flat_.data() + (size_t)nxt * Draw;
                        const int n_cl_f = (Draw * 2 + 63) / 64;  // fp16 bytes, ceil to 64B lines
                        for (int cl = 0; cl < n_cl_f; ++cl)
                            __builtin_prefetch(p + 32 * cl, 0, 1);  // p is uint16_t*, +32 = +64B
                    }
                } else if (!use_fp16_beam && !use_sq4_beam && !use_sq8_beam && !use_sq2_beam) {
                    // Coarse-only beam: prefetch RPQ blocks for next frontier(s).
                    // Skip for quantized beams (sq4/sq8/sq2): RPQ is unused during expansion,
                    // prefetching it wastes memory bandwidth.
                    graph_->prefetchRoutingPQ(nxt);
                    for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                        if (!BeamPool::checked(lp.data_[p].id)) {
                            graph_->prefetchRoutingPQ(BeamPool::rawid(lp.data_[p].id));
                            break;
                        }
                    }
                }
                if (use_packed)         graph_->prefetchPackedNode(nxt);
                else                    graph_->prefetchNeighborsFull(nxt);
                // All non-packed beams: second-level neighbor-list lookahead (4 lines each).
                if (!use_packed) {
                    for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                        if (!BeamPool::checked(lp.data_[p].id)) {
                            graph_->prefetchNeighborsFull(BeamPool::rawid(lp.data_[p].id));
                            break;
                        }
                    }
                }
            }
            // Implicit rerank seeds results with the EXACT fp16 distance computed at visit;
            // legacy path keeps the approximate pool distance dx (reranked later).
            results.push_back({implicit_active ? dxf : dx, x});
            ++n_visits;

            // Overflow backlinks (online-inserted nodes). These have no RoutingPQ/SQ/packed
            // overlay entry, so score them with exact fp16 L2² from raw_flat_ (always live and
            // grown on insert) and push into the beam pool. Gated on hasAnyOverflow() → a single
            // branch and zero cost on a static index. Reaching re-inserted nodes during search
            // requires traversing these backlinks, since a re-inserted node's only in-edges live
            // in its neighbors' overflow lists until consolidateOverflow().
            if (graph_->hasAnyOverflow()) {
                auto ov = graph_->getOverflow(x);
                for (size_t oi = 0; oi < ov.size(); ++oi) {
                    uint32_t u = ov[oi];
                    if (u >= N) continue;
                    if (has_tomb && graph_->isTombstone(u)) continue;
                    if (is_visited(u)) continue;
                    mark_visited(u);
                    lp.insert(u, exact_fp16(u));
                }
            }
            // CRINN-style convergence detection (arXiv:2508.02091) + adaptive tightening (案B)
            // Active regardless of gamma_term: unlike gamma_term gate (distance-based),
            // CRINN detects frontier stagnation and is useful even when gamma_term=-1 (no distance gate).
            if (lp.size_ >= k_out) {
                float d_k_cur = lp.data_[k_out - 1].dist;
                if (d_k_cur < d_k_prev - 1e-8f) {
                    term_coeff_cur = term_coeff;  // relax gate if k-th improved
                    d_k_prev = d_k_cur;
                    no_improve_cnt = 0;
                } else {
                    ++no_improve_cnt;
                    // Tighten term_coeff once at k_out stagnation steps (term_eps ON only)
                    if (no_improve_cnt == k_out && term_eps >= 0.0f)
                        term_coeff_cur = 1.0f + (term_eps * 0.7f);
                    // x is already recorded in results; skipping its neighbors is safe
                    // because NO_IMPROVE_LIMIT iterations of stagnation indicate the
                    // k-th frontier is no longer improving (CRINN arXiv:2508.02091).
                    if (no_improve_cnt >= NO_IMPROVE_LIMIT)
                        break;
                }
            }
            // dk_fp16 is consumed only by the use_fp16_gate termination check above; maintain it
            // only then (implicit-pure drives termination on the approx pool, not dk_fp16).
            if (use_fp16_gate) {
                if ((int)dk_fp16.size() < k_out) dk_fp16.push(dxf);
                else if (dxf < dk_fp16.top()) { dk_fp16.pop(); dk_fp16.push(dxf); }
            }

            // Exact fp16 beam: score each neighbor with true fp16 L2² instead of RoutingPQ.
            // PFAH=12: DRAM latency ~300 cycles / fp16-L2 compute ~25 cycles = need ~12 ahead.
            // All 4 cache lines of each 256-byte (D=128 fp16) vector are prefetched.
            if (use_fp16_beam) {
                SoAGraph::NeighborView fp_nbrs = graph_->getNeighbors(x);
                const uint32_t* fp_ids = fp_nbrs.data;
                const size_t    fp_cnt = fp_nbrs.size();
                if (fp_cnt == 0) continue;

                // PFAH=36: ~900 cycle effective DRAM latency (DDR5/next-gen; 600 cycles compute overlap needed) / 25 cycles compute.
                // Round-5C: tunable node-ahead (params.beam_pfah > tune > 36). All fp_ids[]
                // accesses below are index-guarded (`< fp_cnt`) before any pointer math.
                const int PFAH = af_resolve_pfah(params.beam_pfah, prefetch_tune_.beam_pfah,
                                                 prefetch_tune_.active, 36);
                // Stride in uint16_t units per cache line (64 bytes / 2 bytes = 32 elements)
                constexpr int CL = 32;
                // Number of cache lines per fp16 vector: D fp16s = D*2 bytes, ceil to 64B lines.
                // Round-5C pl (beam_pl): SW-prefetch only the first pl lines and leave the tail
                // to the HW prefetcher. 0 = full vector (default). This only changes which lines
                // are HINTED, never which are read by l2_sq_f32_fp16 → results are bit-identical.
                const int n_cl_full = q_u8_ok ? ((q_u8_dpad_eff + 63) / 64) : ((Draw * 2 + 63) / 64);
                const int beam_pl   = af_resolve_pfah(params.beam_pl, prefetch_tune_.beam_pl,
                                                      prefetch_tune_.active, 0);
                const int n_cl = (beam_pl > 0 && beam_pl < n_cl_full) ? beam_pl : n_cl_full;
                auto prefetch_vec = [&](uint32_t id) __attribute__((always_inline)) {
                    if (q_u8_ok) {
                        if (id < N) {
                            const int8_t* p = raw_s8_.data() + static_cast<size_t>(id) * raw_u8_dpad_;
                            for (int cl = 0; cl < n_cl; ++cl)
                                __builtin_prefetch(p + 64 * cl, 0, 1);
                        }
                        return;
                    }
                    if (id < N && (size_t)id * Draw + Draw <= raw_flat_.size()) {
                        const uint16_t* p = raw_flat_.data() + (size_t)id * Draw;
                        for (int cl = 0; cl < n_cl; ++cl)
                            __builtin_prefetch(p + CL * cl, 0, 1);
                    }
                };
                // beam_rpq_filter_k (brpqk): RPQ pre-filter — score all M neighbors with RPQ ADC,
                // keep only top-K for exact fp16 L2² scoring. Reduces random fp16 bandwidth by ~(M-K)/M.
                // 0 = disabled (score all M neighbors with fp16, original path).
                const int  brpqk = params.beam_rpq_filter_k;
                const bool do_rpq_filter = (brpqk > 0 &&
                                             need_routing_lut &&
                                             graph_->hasRoutingPQ() &&
                                             (int)fp_cnt > brpqk);
                // beam_rpq_gate_margin (rpqgm): dynamic RPQ gate — skip fp16 for neighbors whose
                // RPQ estimate exceeds (1+gamma_enq+margin)*d_k. Unlike brpqk, gated neighbors are
                // NOT marked visited (can be re-scored via other paths). Gate only active after k_out
                // candidates found (d_k meaningful). margin=-1 = disabled.
                const float rpqgm = params.beam_rpq_gate_margin;
                const bool do_rpq_gate = (!do_rpq_filter &&
                                           rpqgm >= 0.0f &&
                                           need_routing_lut &&
                                           graph_->hasRoutingPQ() &&
                                           lp.size_ >= k_out);
                const uint16_t* batch_ptrs[8];
                uint32_t        batch_ids[8];
                int             batch_cnt = 0;
                float           d8[8];
                if (do_rpq_filter) {
                    // RPQ pre-filter path: sequential RPQ reads → nth_element → fp16 for top-K.
                    // All unvisited neighbors are marked visited (prevents future revisits).
                    const uint8_t* xrpq = graph_->rpqBlocks(x);
                    if (xrpq) {
                        const size_t   rpq_blk_bytes = graph_->rpqBlockBytes();
                        const uint32_t rpq_nblk      = graph_->rpqNumBlocks(x);
                        const bool     rpq_fused      = graph_->rpqFusedNorm();
                        // Cap to actual fp_cnt blocks: nodes with fewer than max_edges neighbors
                        // would cause fp_cnt - b*16 to underflow (unsigned) if b*16 >= fp_cnt.
                        const uint32_t fp_nblk = (uint32_t)((fp_cnt + 15) / 16);
                        const uint32_t nblk    = std::min(rpq_nblk, fp_nblk);
                        std::pair<float, uint32_t> rpq_cands[256];
                        int rpq_cnt = 0;
                        for (uint32_t b = 1; b < nblk; ++b)
                            __builtin_prefetch(xrpq + (size_t)b * rpq_blk_bytes, 0, 1);
                        alignas(64) float bip0[16], bip1[16], bip2[16], bip3[16];
                        {
                            uint32_t b = 0;
                            // 4-block loop: one LUT broadcast per 64 neighbors
                            for (; b + 3 < nblk; b += 4) {
                                gpq4_batch_ip_4block(
                                    xrpq + (size_t)b       * rpq_blk_bytes,
                                    xrpq + (size_t)(b + 1) * rpq_blk_bytes,
                                    xrpq + (size_t)(b + 2) * rpq_blk_bytes,
                                    xrpq + (size_t)(b + 3) * rpq_blk_bytes,
                                    ctx.batch_lut, bip0, bip1, bip2, bip3);
                                const float* bips[4] = {bip0, bip1, bip2, bip3};
                                for (int bi = 0; bi < 4; ++bi) {
                                    const uint32_t bbase = (b + (uint32_t)bi) * 16u;
                                    const uint32_t cnt = (uint32_t)std::min<size_t>(16, fp_cnt - bbase);
                                    for (uint32_t i = 0; i < cnt; ++i) {
                                        uint32_t u = fp_ids[bbase + i];
                                        if (u >= N) [[unlikely]] continue;
                                        if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                                        if (is_visited(u)) continue;
                                        mark_visited(u);
                                        if ((size_t)u * Draw + Draw > raw_flat_.size()) [[unlikely]] {
                                            lp.insert(u, std::numeric_limits<float>::max());
                                            continue;
                                        }
                                        const float rpq_est = use_dist_lut ? bips[bi][i]
                                            : (q_ns_batch + (rpq_fused
                                                ? graph_->rpqBlockNorm(xrpq + (size_t)(b + (uint32_t)bi) * rpq_blk_bytes, (int)i)
                                                : routing_pq_norm_sq_[u]) - 2.0f * bips[bi][i]);
                                        rpq_cands[rpq_cnt++] = {rpq_est, u};
                                    }
                                }
                            }
                            // 2-block tail
                            if (b + 1 < nblk) {
                                gpq4_batch_ip_2block(
                                    xrpq + (size_t)b       * rpq_blk_bytes,
                                    xrpq + (size_t)(b + 1) * rpq_blk_bytes,
                                    ctx.batch_lut, bip0, bip1);
                                for (int bi = 0; bi < 2; ++bi) {
                                    const float* bp = (bi == 0) ? bip0 : bip1;
                                    const uint32_t bbase = (b + (uint32_t)bi) * 16u;
                                    const uint32_t cnt = (uint32_t)std::min<size_t>(16, fp_cnt - bbase);
                                    for (uint32_t i = 0; i < cnt; ++i) {
                                        uint32_t u = fp_ids[bbase + i];
                                        if (u >= N) [[unlikely]] continue;
                                        if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                                        if (is_visited(u)) continue;
                                        mark_visited(u);
                                        if ((size_t)u * Draw + Draw > raw_flat_.size()) [[unlikely]] {
                                            lp.insert(u, std::numeric_limits<float>::max());
                                            continue;
                                        }
                                        const float rpq_est = use_dist_lut ? bp[i]
                                            : (q_ns_batch + (rpq_fused
                                                ? graph_->rpqBlockNorm(xrpq + (size_t)(b + (uint32_t)bi) * rpq_blk_bytes, (int)i)
                                                : routing_pq_norm_sq_[u]) - 2.0f * bp[i]);
                                        rpq_cands[rpq_cnt++] = {rpq_est, u};
                                    }
                                }
                                b += 2;
                            }
                            // 1-block tail
                            if (b < nblk) {
                                gpq4_batch_ip(xrpq + (size_t)b * rpq_blk_bytes, ctx.batch_lut, bip0);
                                const uint32_t cnt = (uint32_t)std::min<size_t>(16, fp_cnt - (size_t)b * 16);
                                for (uint32_t i = 0; i < cnt; ++i) {
                                    uint32_t u = fp_ids[b * 16 + i];
                                    if (u >= N) [[unlikely]] continue;
                                    if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                                    if (is_visited(u)) continue;
                                    mark_visited(u);
                                    if ((size_t)u * Draw + Draw > raw_flat_.size()) [[unlikely]] {
                                        lp.insert(u, std::numeric_limits<float>::max());
                                        continue;
                                    }
                                    const float rpq_est = use_dist_lut ? bip0[i]
                                        : (q_ns_batch + (rpq_fused
                                            ? graph_->rpqBlockNorm(xrpq + (size_t)b * rpq_blk_bytes, (int)i)
                                            : routing_pq_norm_sq_[u]) - 2.0f * bip0[i]);
                                    rpq_cands[rpq_cnt++] = {rpq_est, u};
                                }
                            }
                        }
                        const int filter_k = std::min(brpqk, rpq_cnt);
                        if (rpq_cnt > filter_k)
                            std::nth_element(rpq_cands, rpq_cands + filter_k, rpq_cands + rpq_cnt,
                                             [](const auto& a, const auto& b){ return a.first < b.first; });
                        constexpr int RPQ_PFAH = 4;
                        for (int pf = 0; pf < std::min(RPQ_PFAH, filter_k); ++pf)
                            prefetch_vec(rpq_cands[pf].second);
                        for (int ni = 0; ni < filter_k; ++ni) {
                            if (ni + RPQ_PFAH < filter_k)
                                prefetch_vec(rpq_cands[ni + RPQ_PFAH].second);
                            uint32_t u = rpq_cands[ni].second;
                            batch_ptrs[batch_cnt] = raw_flat_.data() + (size_t)u * Draw;
                            batch_ids[batch_cnt]  = u;
                            if (++batch_cnt == 8) {
                                eval_fp16_8x(q_ptr,
                                    batch_ptrs[0], batch_ptrs[1], batch_ptrs[2], batch_ptrs[3],
                                    batch_ptrs[4], batch_ptrs[5], batch_ptrs[6], batch_ptrs[7],
                                    Draw, d8);
                                lp.insert8(batch_ids, d8);
                                batch_cnt = 0;
                            }
                        }
                    }
                } else if (do_rpq_gate) {
                    // Dynamic RPQ gate path: per-neighbor RPQ estimate vs d_k threshold.
                    // Gated neighbors are skipped (not marked visited); they can be re-scored via
                    // other paths if they are truly close. Gate threshold tightens intra-expansion
                    // as batch flushes improve d_k, allowing later blocks to gate more aggressively.
                    float d_k_now = lp.data_[k_out - 1].dist;
                    float gate_thresh = (1.0f + gamma_enq + rpqgm) * d_k_now;
                    const bool skip_rpq_gate = is_inner_product_ && d_k_now <= 0.f;
                    const uint8_t* xrpq = graph_->rpqBlocks(x);
                    if (xrpq) {
                        const size_t   rpq_blk_bytes = graph_->rpqBlockBytes();
                        const uint32_t rpq_nblk      = graph_->rpqNumBlocks(x);
                        const bool     rpq_fused      = graph_->rpqFusedNorm();
                        const uint32_t fp_nblk = (uint32_t)((fp_cnt + 15) / 16);
                        const uint32_t nblk    = std::min(rpq_nblk, fp_nblk);
                        for (uint32_t b = 1; b < nblk; ++b)
                            __builtin_prefetch(xrpq + (size_t)b * rpq_blk_bytes, 0, 1);
                        // Pre-warm L3: issue prefetch for data beyond the first line for large blocks
                        if (nblk >= 4)
                            __builtin_prefetch(xrpq + (size_t)std::min(nblk - 1u, 3u) * rpq_blk_bytes + 64, 0, 1);
                        alignas(64) float bip[16];
                        for (uint32_t b = 0; b < nblk; ++b) {
                            gpq4_batch_ip(xrpq + (size_t)b * rpq_blk_bytes, ctx.batch_lut, bip);
                            const uint32_t cnt = (uint32_t)std::min<size_t>(16, fp_cnt - (size_t)b * 16);
                            for (uint32_t i = 0; i < cnt; ++i) {
                                uint32_t u = fp_ids[b * 16 + i];
                                if (u >= N) [[unlikely]] continue;
                                if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                                // RPQ gate: skip fp16 scoring for clearly-far neighbors.
                                // NOT marking visited: gated nodes can be re-encountered via other paths.
                                // dist_lut: bip[i] IS the L2² estimate directly.
                                // IP mode: L2² = q²+x²-2*IP (or -IP for InnerProduct).
                                const float rpq_est = is_inner_product_ ? -bip[i]
                                    : use_dist_lut ? bip[i]
                                    : (q_ns_batch + (rpq_fused
                                        ? graph_->rpqBlockNorm(xrpq + (size_t)b * rpq_blk_bytes, (int)i)
                                        : routing_pq_norm_sq_[u]) - 2.0f * bip[i]);
                                if (!skip_rpq_gate && !(is_inner_product_ && d_k_now <= 0.f) && rpq_est > gate_thresh) continue;
                                if (is_visited(u)) continue;
                                mark_visited(u);
                                if ((size_t)u * Draw + Draw > raw_flat_.size()) [[unlikely]] {
                                    lp.insert(u, std::numeric_limits<float>::max());
                                    continue;
                                }
                                if (b + 1 < nblk || i + 1 < cnt)
                                    prefetch_vec(fp_ids[std::min((size_t)(b * 16 + i + 1), fp_cnt - 1)]);
                                batch_ptrs[batch_cnt] = raw_flat_.data() + (size_t)u * Draw;
                                batch_ids[batch_cnt]  = u;
                                if (++batch_cnt == 8) {
                                    eval_fp16_8x(q_ptr,
                                        batch_ptrs[0], batch_ptrs[1], batch_ptrs[2], batch_ptrs[3],
                                        batch_ptrs[4], batch_ptrs[5], batch_ptrs[6], batch_ptrs[7],
                                        Draw, d8);
                                    lp.insert8(batch_ids, d8);
                                    batch_cnt = 0;
                                    // Intra-expansion gate tightening: if batch improved d_k,
                                    // tighten gate_thresh for remaining neighbors in this expansion.
                                    const float new_dk = lp.data_[k_out - 1].dist;
                                    if (new_dk < d_k_now) {
                                        d_k_now    = new_dk;
                                        gate_thresh = (1.0f + gamma_enq + rpqgm) * new_dk;
                                    }
                                }
                            }
                        }
                    } else {
                        // Fallback: no RPQ blocks available, use standard path.
                        for (int pf = 0; pf < PFAH && (size_t)pf < fp_cnt; ++pf)
                            prefetch_vec(fp_ids[pf]);
                        for (size_t ni = 0; ni < fp_cnt; ++ni) {
                            if ((size_t)(ni + PFAH) < fp_cnt)
                                prefetch_vec(fp_ids[ni + PFAH]);
                            uint32_t u = fp_ids[ni];
                            if (u >= N) [[unlikely]] continue;
                            if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                            if (is_visited(u)) continue;
                            mark_visited(u);
                            if ((size_t)u * Draw + Draw > raw_flat_.size()) [[unlikely]] {
                                lp.insert(u, std::numeric_limits<float>::max());
                                continue;
                            }
                            batch_ptrs[batch_cnt] = raw_flat_.data() + (size_t)u * Draw;
                            batch_ids[batch_cnt]  = u;
                            if (++batch_cnt == 8) {
                                eval_raw_8x(batch_ids, d8);
                                lp.insert8(batch_ids, d8);
                                batch_cnt = 0;
                            }
                        }
                    }
                } else {
                    // Standard fp16 path: prefetch pipeline + score ALL M neighbors with fp16.
                    // FINGER triangle-inequality gate: skip neighbor u when
                    //   lb = (sqrt(d_qx) - sqrt(d_xu))²  >  fgf * d_k
                    // Sound: lb ≤ d(q,u)² by triangle inequality → no false pruning.
                    const float fgf = params.finger_gate_factor;
                    const uint16_t* finger_elens = nullptr;
                    float finger_thresh = std::numeric_limits<float>::max();
                    float sqrt_dx = 0.f;
                    if (fgf >= 0.f && !is_inner_product_ && graph_->hasEdgeLens() && lp.size_ >= k_out && k_out > 0) {
                        finger_elens = graph_->getEdgeLens(x);
                        finger_thresh = fgf * lp.data_[k_out - 1].dist;
                        sqrt_dx = std::sqrt(dx);
                    }
                    const int nchunk = params.nbr_chunk;
                    if (nchunk > 0) {
                        // Chunked near-neighbor scan with early bound (nbr_chunk).
                        // Evaluate neighbors in graph-storage order in blocks of `nchunk`.
                        // After each block: if the pool is full and the block produced no
                        // improvement (no size growth and no worst-distance decrease) for
                        // NBR_CHUNK_SKIP_STREAK consecutive blocks, skip the remaining (farther)
                        // neighbors. Skipped neighbors are left UNVISITED → reachable later →
                        // recall preserved. Prefetch horizon is clamped to the current chunk so
                        // no bandwidth is spent on neighbors that may be skipped.
                        constexpr int NBR_CHUNK_SKIP_STREAK = 2;   // skip after N consecutive no-gain chunks (1 = immediate)
                        const int chunk_pf = std::min(nchunk, PFAH);
                        auto flush_batch = [&]() __attribute__((always_inline)) {
                            if (batch_cnt >= 4) {
                                float d4[4];
                                eval_raw_4x(batch_ids, d4);
                                for (int j = 0; j < 4; ++j) lp.insert(batch_ids[j], d4[j]);
                                for (int j = 4; j < batch_cnt; ++j)
                                    lp.insert(batch_ids[j], eval_raw_1x(batch_ids[j]));
                            } else {
                                for (int j = 0; j < batch_cnt; ++j)
                                    lp.insert(batch_ids[j], eval_raw_1x(batch_ids[j]));
                            }
                            batch_cnt = 0;
                        };
                        int no_gain_streak = 0;
                        for (size_t base = 0; base < fp_cnt; base += (size_t)nchunk) {
                            const size_t chunk_end = std::min(fp_cnt, base + (size_t)nchunk);
                            for (size_t pf = base; pf < base + (size_t)chunk_pf && pf < chunk_end; ++pf)
                                prefetch_vec(fp_ids[pf]);
                            const int   sz0    = lp.size_;
                            const float worst0 = (lp.size_ > 0) ? lp.data_[lp.size_ - 1].dist
                                                                : std::numeric_limits<float>::max();
                            for (size_t ni = base; ni < chunk_end; ++ni) {
                                if (ni + (size_t)chunk_pf < chunk_end)
                                    prefetch_vec(fp_ids[ni + chunk_pf]);
                                uint32_t u = fp_ids[ni];
                                if (u >= N) [[unlikely]] continue;
                                if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                                if (is_visited(u)) continue;
                                if (finger_elens) {
                                    float d_xu = fp16_to_float(finger_elens[ni]);
                                    float diff = sqrt_dx - std::sqrt(d_xu);
                                    if (diff * diff > finger_thresh) continue;
                                }
                                mark_visited(u);
                                if ((size_t)u * Draw + Draw > raw_flat_.size()) [[unlikely]] {
                                    lp.insert(u, std::numeric_limits<float>::max());
                                    continue;
                                }
                                batch_ptrs[batch_cnt] = raw_flat_.data() + (size_t)u * Draw;
                                batch_ids[batch_cnt]  = u;
                                if (++batch_cnt == 8) {
                                    eval_raw_8x(batch_ids, d8);
                                    lp.insert8(batch_ids, d8);
                                    batch_cnt = 0;
                                }
                            }
                            flush_batch();  // drain partial batch → pool state reflects this chunk
                            const bool full   = (lp.size_ == lp.capacity_);
                            const bool gained = (lp.size_ > sz0) ||
                                                 (full && lp.data_[lp.size_ - 1].dist < worst0);
                            if (full && !gained) {
                                if (++no_gain_streak >= NBR_CHUNK_SKIP_STREAK) break;
                            } else {
                                no_gain_streak = 0;
                            }
                        }
                        // batch_cnt == 0 here (drained by flush_batch); shared tail flush is a no-op.
                    } else if (!finger_elens) {
                        uint32_t unvis_ids[128];
                        for (size_t chunk_start = 0; chunk_start < fp_cnt; chunk_start += 128) {
                            const size_t chunk_end = std::min(fp_cnt, chunk_start + 128);
                            int unvis_cnt = 0;
                            for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
                                uint32_t u = fp_ids[ni];
                                if (u >= N) [[unlikely]] continue;
                                if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                                if (check_and_mark_visited(u)) continue;
                                if ((size_t)u * Draw + Draw > raw_flat_.size()) [[unlikely]] {
                                    lp.insert(u, std::numeric_limits<float>::max());
                                    continue;
                                }
                                prefetch_vec(u);
                                unvis_ids[unvis_cnt++] = u;
                            }
                            int ui = 0;
                            for (; ui + 8 <= unvis_cnt; ui += 8) {
                                eval_raw_8x(unvis_ids + ui, d8);
                                lp.insert8(unvis_ids + ui, d8);
                            }
                            if (ui + 4 <= unvis_cnt) {
                                float d4[4];
                                eval_raw_4x(unvis_ids + ui, d4);
                                for (int j = 0; j < 4; ++j) lp.insert(unvis_ids[ui + j], d4[j]);
                                ui += 4;
                            }
                            for (; ui < unvis_cnt; ++ui)
                                lp.insert(unvis_ids[ui], eval_raw_1x(unvis_ids[ui]));
                        }
                    } else {
                    for (int pf = 0; pf < PFAH && (size_t)pf < fp_cnt; ++pf)
                        prefetch_vec(fp_ids[pf]);
                    for (size_t ni = 0; ni < fp_cnt; ++ni) {
                        if ((size_t)(ni + PFAH) < fp_cnt)
                            prefetch_vec(fp_ids[ni + PFAH]);
                        uint32_t u = fp_ids[ni];
                        if (u >= N) [[unlikely]] continue;
                        if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                        if (is_visited(u)) continue;
                        // FINGER gate: triangle inequality lower bound on d(q,u).
                        // Not marked visited when gated so the node can enter via another path.
                        float d_xu = fp16_to_float(finger_elens[ni]);
                        float diff = sqrt_dx - std::sqrt(d_xu);
                        if (diff * diff > finger_thresh) continue;
                        mark_visited(u);
                        if ((size_t)u * Draw + Draw > raw_flat_.size()) [[unlikely]] {
                            lp.insert(u, std::numeric_limits<float>::max());
                            continue;
                        }
                        batch_ptrs[batch_cnt] = raw_flat_.data() + (size_t)u * Draw;
                        batch_ids[batch_cnt]  = u;
                        if (++batch_cnt == 8) {
                            eval_raw_8x(batch_ids, d8);
                            lp.insert8(batch_ids, d8);
                            batch_cnt = 0;
                        }
                    }
                    }
                }
                if (batch_cnt >= 4) {
                    float d4[4];
                    eval_raw_4x(batch_ids, d4);
                    for (int j = 0; j < 4; ++j) lp.insert(batch_ids[j], d4[j]);
                    for (int j = 4; j < batch_cnt; ++j)
                        lp.insert(batch_ids[j], eval_raw_1x(batch_ids[j]));
                } else {
                    for (int j = 0; j < batch_cnt; ++j)
                        lp.insert(batch_ids[j], eval_raw_1x(batch_ids[j]));
                }
                // Re-prefetch actual next frontier if insertion reset lp.cur_ to a new node.
                // The prefetch issued earlier targeted `nxt` but lp.insert() may have moved
                // lp.cur_ to a newly inserted node with better distance.
                if (lp.cur_ < lp.size_) {
                    uint32_t new_front = BeamPool::rawid(lp.data_[lp.cur_].id);
                    if (new_front != nxt_prefetched) {
                        if (want_dxf) prefetch_vec(new_front);
                        graph_->prefetchNeighborsFull(new_front);
                        nxt_prefetched = new_front;
                    }
                    // Second-level lookahead: prefetch the 2nd-best unchecked node's
                    // neighbor list (all 4 cache lines) to overlap DRAM latency.
                    for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                        if (!BeamPool::checked(lp.data_[p].id)) {
                            graph_->prefetchNeighborsFull(BeamPool::rawid(lp.data_[p].id));
                            break;
                        }
                    }
                }
                continue;
            }

            // SQ8 fast path: use getNeighbors() directly, skipping RoutingPQ block overhead.
            // fp16 beam: 1 DRAM access (raw_flat_); SQ8 should be 1 (sq8_codes_), not 2 (rpqBlocks + sq8_codes_).
            if (use_sq8_beam) {
                const SoAGraph::PackedGraphNode* sq8_pn = use_packed ? graph_->getPackedNode(x) : nullptr;
                const uint32_t sq8_deg = graph_->neighborCount(x);
                const uint32_t* sq8_ids;
                size_t sq8_cnt;
                SoAGraph::NeighborView sq8_csr{nullptr, 0};
                if (sq8_pn && sq8_deg <= SoAGraph::PACKED_NODE_MAX_NBRS && sq8_pn->n_nbrs == sq8_deg) {
                    sq8_ids = sq8_pn->nbrs;
                    sq8_cnt = sq8_pn->n_nbrs;
                } else {
                    sq8_csr = graph_->getNeighbors(x);
                    sq8_ids = sq8_csr.data;
                    sq8_cnt = sq8_csr.size();
                }
                if (sq8_cnt == 0) continue;
                const int SQ8_PFAH = af_resolve_pfah(params.sq8_pfah, prefetch_tune_.sq8_pfah,
                                                     prefetch_tune_.active, 20);
                const int sq8_cl = (sq8_dim_align_ + 63) / 64;
                auto prefetch_sq8 = [&](uint32_t id) __attribute__((always_inline)) {
                    if (id < N) {
                        const int8_t* p = sq8_codes_.data() + (size_t)id * sq8_dim_align_;
                        for (int cl = 0; cl < sq8_cl; ++cl)
                            __builtin_prefetch(p + 64 * cl, 0, 1);
                    }
                };
                for (int pf = 0; pf < SQ8_PFAH && (size_t)pf < sq8_cnt; ++pf)
                    prefetch_sq8(sq8_ids[pf]);
                // Batch pool: accumulate unvisited nodes; flush every 32 with sq8Dist32x.
                uint32_t sq8_batch[32]; int sq8_bcnt = 0;
                float sq8_d32[32];
                auto flush_sq8 = [&]() __attribute__((always_inline)) {
                    sq8Dist32x(sq8_batch, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, sq8_d32);
                    lp.insert8(sq8_batch,      sq8_d32);
                    lp.insert8(sq8_batch +  8, sq8_d32 +  8);
                    lp.insert8(sq8_batch + 16, sq8_d32 + 16);
                    lp.insert8(sq8_batch + 24, sq8_d32 + 24);
                    sq8_bcnt = 0;
                };
                auto sq8_tail = [&]() __attribute__((always_inline)) {
                    int k = 0;
                    if (sq8_bcnt - k >= 16) {
                        float sq8_d16[16];
                        sq8Dist16x(sq8_batch + k, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, sq8_d16);
                        lp.insert8(sq8_batch + k,     sq8_d16);
                        lp.insert8(sq8_batch + k + 8, sq8_d16 + 8);
                        k += 16;
                    }
                    if (sq8_bcnt - k >= 8) {
                        float sq8_d8[8];
                        sq8Dist8x(sq8_batch + k, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, sq8_d8);
                        lp.insert8(sq8_batch + k, sq8_d8);
                        k += 8;
                    }
                    for (; k < sq8_bcnt; ++k) lp.insert(sq8_batch[k], sq8_dist1(sq8_batch[k]));
                };
                for (size_t ni = 0; ni < sq8_cnt; ++ni) {
                    if (ni + SQ8_PFAH < sq8_cnt)
                        prefetch_sq8(sq8_ids[ni + SQ8_PFAH]);
                    uint32_t u = sq8_ids[ni];
                    if (u >= N) [[unlikely]] continue;
                    if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                    if (is_visited(u)) continue;
                    mark_visited(u);
                    sq8_batch[sq8_bcnt++] = u;
                    if (sq8_bcnt == 32) flush_sq8();
                }
                sq8_tail();
                continue;
            }

            // SQ4U beam (D6/B2 stage 2, opt-in): the standard SQ4 path below on the meta-less global-scale store
            // (one record per eval, no per-vector meta). FINGER gate / RPQ filter are excluded by sq4u_active.
            // DUPLICATED from the standard SQ4 path on purpose (its body stays untouched): a change to that path's
            // traversal (visited/tombstone handling, batching, pf2hop) must be mirrored here.
            if (sq4u_active) {
                SoAGraph::NeighborView u_csr = graph_->getNeighbors(x);
                const uint32_t* u_ids = u_csr.data;
                const size_t    u_cnt = u_csr.size();
                if (u_cnt == 0) continue;
                const int U_PFAH = af_resolve_pfah(params.sq4_pfah, prefetch_tune_.sq4_pfah,
                                                   prefetch_tune_.active, 32);
                const int8_t* uq = ctx.q_sq4u.data();
                if (sq4u_coloc_active) {
                    const uint8_t* u_blk =
                        sq4u_nbr_blocks_.data() + graph_->edgeOffset(x) * static_cast<size_t>(sq4u_stride_);
                    {
                        const size_t blk_bytes = u_cnt * static_cast<size_t>(sq4u_stride_);
                        for (size_t off = 0; off < blk_bytes; off += 64)
                            __builtin_prefetch(u_blk + off, 0, 1);
                    }

                    uint32_t u_batch[32];
                    const uint8_t* u_ptrs[32];
                    int u_bcnt = 0;
                    alignas(32) float u_d32[32];

                    constexpr int flush_thr = 32;
                    static const int coloc_vis_pf_env = []() -> int {
                        const char* s = getenv("AF_COLOC_VIS_PF");
                        return s ? std::max(0, atoi(s)) : -1;
                    }();
                    const int coloc_vis_pf = (coloc_vis_pf_env >= 0) ? coloc_vis_pf_env : (N > 4194304 ? 8 : 0);

                    auto flush_coloc = [&]() __attribute__((always_inline)) {
#if defined(__AVX2__)
                        const float h = sq4u_step_ * 0.5f;
                        const __m128 vh2    = _mm_set1_ps(h * h);
                        const __m128i vqq2  = _mm_set1_epi32(q_sq4u_qq2);
                        const __m128 vbias  = _mm_set1_ps(q_sq4u_ip_bias);
                        const __m128 vscale = _mm_set1_ps(q_sq4u_ip_scale);
                        for (int k = 0; k < 32; k += 4) {
                            alignas(16) int32_t s4[4];
                            if (sq4u_ip_active) {
                                sq4u::S4x_ip_kernel(u_ptrs[k], u_ptrs[k + 1], u_ptrs[k + 2], u_ptrs[k + 3],
                                                    uq, sq4u_stride_, s4);
                                const __m128 vs = _mm_cvtepi32_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(s4)));
                                _mm_storeu_ps(u_d32 + k, _mm_add_ps(vbias, _mm_mul_ps(vscale, vs)));
                            } else {
                                sq4u::S4x_kernel(u_ptrs[k], u_ptrs[k + 1], u_ptrs[k + 2], u_ptrs[k + 3],
                                                 uq, sq4u_stride_, s4);
                                const __m128i vs = _mm_load_si128(reinterpret_cast<const __m128i*>(s4));
                                const __m128i arg = _mm_add_epi32(vqq2, _mm_slli_epi32(vs, 2));
                                _mm_storeu_ps(u_d32 + k, _mm_mul_ps(vh2, _mm_cvtepi32_ps(arg)));
                            }
                        }
#else
                        for (int k = 0; k < 32; k += 4) {
                            int32_t s4[4];
                            if (sq4u_ip_active) {
                                sq4u::S4x_ip_kernel(u_ptrs[k], u_ptrs[k + 1], u_ptrs[k + 2], u_ptrs[k + 3],
                                                    uq, sq4u_stride_, s4);
                                for (int j = 0; j < 4; ++j)
                                    u_d32[k + j] = sq4u::dist_ip_from_S(s4[j], q_sq4u_ip_bias, q_sq4u_ip_scale);
                            } else {
                                sq4u::S4x_kernel(u_ptrs[k], u_ptrs[k + 1], u_ptrs[k + 2], u_ptrs[k + 3],
                                                 uq, sq4u_stride_, s4);
                                for (int j = 0; j < 4; ++j)
                                    u_d32[k + j] = sq4u::dist_from_S(s4[j], q_sq4u_qq2, sq4u_step_);
                            }
                        }
#endif
                        if (ctx.sq4u_trace) for (int k = 0; k < 32; ++k) ctx.sq4u_trace->emplace_back(u_batch[k], u_d32[k]);
                        lp.insert8(u_batch,      u_d32);
                        lp.insert8(u_batch + 8,  u_d32 + 8);
                        lp.insert8(u_batch + 16, u_d32 + 16);
                        lp.insert8(u_batch + 24, u_d32 + 24);
                        n_sq4u += 32; n_sq4u_beam += 32;
                        u_bcnt = 0;
                    };
                    auto tail_coloc = [&]() __attribute__((always_inline)) {
                        if (u_bcnt == 0) return;
                        int k = 0;
                        {
#if defined(__AVX2__)
                            const float h = sq4u_step_ * 0.5f;
                            const __m128 vh2    = _mm_set1_ps(h * h);
                            const __m128i vqq2  = _mm_set1_epi32(q_sq4u_qq2);
                            const __m128 vbias  = _mm_set1_ps(q_sq4u_ip_bias);
                            const __m128 vscale = _mm_set1_ps(q_sq4u_ip_scale);
                            for (; k + 4 <= u_bcnt; k += 4) {
                                alignas(16) int32_t s4[4];
                                if (sq4u_ip_active) {
                                    sq4u::S4x_ip_kernel(u_ptrs[k], u_ptrs[k + 1], u_ptrs[k + 2], u_ptrs[k + 3],
                                                        uq, sq4u_stride_, s4);
                                    const __m128 vs = _mm_cvtepi32_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(s4)));
                                    _mm_storeu_ps(u_d32 + k, _mm_add_ps(vbias, _mm_mul_ps(vscale, vs)));
                                } else {
                                    sq4u::S4x_kernel(u_ptrs[k], u_ptrs[k + 1], u_ptrs[k + 2], u_ptrs[k + 3],
                                                     uq, sq4u_stride_, s4);
                                    const __m128i vs = _mm_load_si128(reinterpret_cast<const __m128i*>(s4));
                                    const __m128i arg = _mm_add_epi32(vqq2, _mm_slli_epi32(vs, 2));
                                    _mm_storeu_ps(u_d32 + k, _mm_mul_ps(vh2, _mm_cvtepi32_ps(arg)));
                                }
                            }
#else
                            for (; k + 4 <= u_bcnt; k += 4) {
                                int32_t s4[4];
                                if (sq4u_ip_active) {
                                    sq4u::S4x_ip_kernel(u_ptrs[k], u_ptrs[k + 1], u_ptrs[k + 2], u_ptrs[k + 3],
                                                        uq, sq4u_stride_, s4);
                                    for (int j = 0; j < 4; ++j)
                                        u_d32[k + j] = sq4u::dist_ip_from_S(s4[j], q_sq4u_ip_bias, q_sq4u_ip_scale);
                                } else {
                                    sq4u::S4x_kernel(u_ptrs[k], u_ptrs[k + 1], u_ptrs[k + 2], u_ptrs[k + 3],
                                                     uq, sq4u_stride_, s4);
                                    for (int j = 0; j < 4; ++j)
                                        u_d32[k + j] = sq4u::dist_from_S(s4[j], q_sq4u_qq2, sq4u_step_);
                                }
                            }
#endif
                        }
                        for (; k < u_bcnt; ++k)
                            u_d32[k] = sq4u_ip_active
                                ? sq4u::dist_ip_from_S(sq4u::S_ip_kernel(u_ptrs[k], uq, sq4u_stride_),
                                                       q_sq4u_ip_bias, q_sq4u_ip_scale)
                                : sq4u::dist_from_S(sq4u::S_kernel(u_ptrs[k], uq, sq4u_stride_),
                                                    q_sq4u_qq2, sq4u_step_);
                        if (ctx.sq4u_trace) for (int m = 0; m < u_bcnt; ++m) ctx.sq4u_trace->emplace_back(u_batch[m], u_d32[m]);
                        int i = 0;
                        for (; i + 8 <= u_bcnt; i += 8) lp.insert8(u_batch + i, u_d32 + i);
                        for (; i < u_bcnt; ++i) lp.insert(u_batch[i], u_d32[i]);
                        n_sq4u += static_cast<uint64_t>(u_bcnt);
                        n_sq4u_beam += static_cast<uint64_t>(u_bcnt);
                        u_bcnt = 0;
                    };

                    for (size_t ni = 0; ni < u_cnt; ++ni) {
                        if (coloc_vis_pf > 0 && ni + static_cast<size_t>(coloc_vis_pf) < u_cnt) {
                            const uint32_t pfu = u_ids[ni + static_cast<size_t>(coloc_vis_pf)];
                            if (pfu < N) __builtin_prefetch(&ctx.vis[pfu >> 6], 0, 1);
                        }
                        uint32_t u = u_ids[ni];
                        if (u >= N) [[unlikely]] continue;
                        if (check_and_mark_visited(u)) continue;
                        u_batch[u_bcnt] = u;
                        u_ptrs[u_bcnt]  = u_blk + ni * static_cast<size_t>(sq4u_stride_);
                        ++u_bcnt;
                        if (u_bcnt == flush_thr) flush_coloc();
                    }
                    tail_coloc();

                    if (pf2hop_active && lp.cur_ < lp.size_) {
                        ++n_pf2hop;
                        auto pf_coloc_u = [&](uint32_t f, size_t max_bytes) {
                            if (f >= N) return;
                            const SoAGraph::NeighborView v = graph_->getNeighbors(f);
                            const uint8_t* fblk =
                                sq4u_nbr_blocks_.data() + graph_->edgeOffset(f) * static_cast<size_t>(sq4u_stride_);
                            const size_t fbytes = std::min<size_t>(v.size() * static_cast<size_t>(sq4u_stride_), max_bytes);
                            for (size_t off = 0; off < fbytes; off += 64)
                                __builtin_prefetch(fblk + off, 0, 1);
                        };
                        const uint32_t nf = BeamPool::rawid(lp.data_[lp.cur_].id);
                        if (nf != pf2_pred) graph_->prefetchNeighborsFull(nf);
                        pf_coloc_u(nf, 1024);
                        for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                            if (!BeamPool::checked(lp.data_[p].id)) {
                                pf_coloc_u(BeamPool::rawid(lp.data_[p].id), 512);
                                break;
                            }
                        }
                    }
                    continue;
                }

                auto prefetch_u = [&](uint32_t id) __attribute__((always_inline)) {
                    if (id < N) {
                        const uint8_t* p = sq4uAt(id);
                        const int cl = (int)((((uintptr_t)p & 63) + (size_t)sq4u_stride_ + 63) / 64);
                        for (int c = 0; c < cl; ++c) __builtin_prefetch(p + 64 * c, 0, 1);
                    }
                };
                uint32_t u_batch[32]; int u_bcnt = 0;
                float u_d32[32];
                // Observation only: tombstoned ids that reached the evaluation (the skip above must prevent it).
                auto count_tomb = [&](int n) {
                    if (has_tomb) for (int k = 0; k < n; ++k) n_sq4u_tomb += graph_->isTombstone(u_batch[k]) ? 1u : 0u;
                };
                auto insert8_filtered = [&](const uint32_t* ids, const float* dists) __attribute__((always_inline)) {
#if defined(__AVX2__)
                    if (!ctx.sq4u_trace && lp.size_ == lp.capacity_) {
                        const __m256 vd   = _mm256_loadu_ps(dists);
                        const __m256 vw   = _mm256_set1_ps(lp.data_[lp.size_ - 1].dist);
                        const int mask    = _mm256_movemask_ps(_mm256_cmp_ps(vd, vw, _CMP_LT_OQ));
                        if (!mask) return;
                        if (__builtin_popcount(static_cast<unsigned>(mask)) <= 3) {
                            int m = mask;
                            while (m) {
                                const int idx = __builtin_ctz(m);
                                m &= m - 1;
                                lp.insert(ids[idx], dists[idx]);
                            }
                            return;
                        }
                    }
#endif
                    lp.insert8(ids, dists);
                };
                auto flush_u = [&]() __attribute__((always_inline)) {
                    count_tomb(32);
                    if (sq4u_ip_active)
                        sq4uDistNIp(u_batch, 32, uq, q_sq4u_ip_bias, q_sq4u_ip_scale, u_d32);
                    else
                        sq4uDistN(u_batch, 32, uq, q_sq4u_qq2, u_d32);
                    if (ctx.sq4u_trace) for (int k = 0; k < 32; ++k) ctx.sq4u_trace->emplace_back(u_batch[k], u_d32[k]);
                    insert8_filtered(u_batch,      u_d32);
                    insert8_filtered(u_batch + 8,  u_d32 + 8);
                    insert8_filtered(u_batch + 16, u_d32 + 16);
                    insert8_filtered(u_batch + 24, u_d32 + 24);
                    n_sq4u += 32; n_sq4u_beam += 32;
                    u_bcnt = 0;
                };
                auto tail_u = [&]() __attribute__((always_inline)) {
                    count_tomb(u_bcnt);
                    if (sq4u_ip_active)
                        sq4uDistNIp(u_batch, u_bcnt, uq, q_sq4u_ip_bias, q_sq4u_ip_scale, u_d32);
                    else
                        sq4uDistN(u_batch, u_bcnt, uq, q_sq4u_qq2, u_d32);
                    if (ctx.sq4u_trace) for (int k = 0; k < u_bcnt; ++k) ctx.sq4u_trace->emplace_back(u_batch[k], u_d32[k]);
                    int k = 0;
                    for (; k + 8 <= u_bcnt; k += 8) lp.insert8(u_batch + k, u_d32 + k);
                    for (; k < u_bcnt; ++k) lp.insert(u_batch[k], u_d32[k]);
                    n_sq4u += (uint64_t)u_bcnt; n_sq4u_beam += (uint64_t)u_bcnt;
                    u_bcnt = 0;
                };
                const int rec_cl = std::max(1, (sq4u_stride_ + 63) / 64);
                const int eff_pfah = (params.sq4_pfah > 0 || prefetch_tune_.active)
                                         ? U_PFAH
                                         : std::max(4, 32 / rec_cl);
                for (int pf = 0; pf < eff_pfah && (size_t)pf < u_cnt; ++pf)
                    prefetch_u(u_ids[pf]);
                for (size_t ni = 0; ni < u_cnt; ++ni) {
                    if ((size_t)(ni + eff_pfah) < u_cnt)
                        prefetch_u(u_ids[ni + eff_pfah]);
                    uint32_t u = u_ids[ni];
                    if (u >= N) [[unlikely]] continue;
                    if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                    if (is_visited(u)) continue;
                    mark_visited(u);
                    u_batch[u_bcnt++] = u;
                    if (u_bcnt == 32) flush_u();
                }
                tail_u();
                // pf2hop equivalent (prefetch only): see the standard SQ4 path below for the rationale.
                if (pf2hop_active && lp.cur_ < lp.size_) {
                    ++n_pf2hop;
                    auto pf_records_u = [&](uint32_t f) {
                        if (f >= N) return;
                        const SoAGraph::NeighborView v = graph_->getNeighbors(f);
                        const size_t pf_lim = std::min<size_t>(v.size(), (size_t)std::max(8, 32 / rec_cl));
                        for (size_t i = 0; i < pf_lim; ++i) prefetch_u(v.data[i]);
                    };
                    const uint32_t nf = BeamPool::rawid(lp.data_[lp.cur_].id);
                    if (nf != pf2_pred) graph_->prefetchNeighborsFull(nf);
                    pf_records_u(nf);
                    for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                        if (!BeamPool::checked(lp.data_[p].id)) {
                            pf_records_u(BeamPool::rawid(lp.data_[p].id));
                            break;
                        }
                    }
                }
                continue;
            }

            // SQ4 beam: 4-bit nibble codes (~4× less DRAM than fp16).
            if (use_sq4_beam) {
                SoAGraph::NeighborView sq4_csr = graph_->getNeighbors(x);
                const uint32_t* sq4_ids = sq4_csr.data;
                const size_t    sq4_cnt = sq4_csr.size();
                if (sq4_cnt == 0) continue;
                const int SQ4_PFAH = af_resolve_pfah(params.sq4_pfah, prefetch_tune_.sq4_pfah,
                                                     prefetch_tune_.active, 32);
                const size_t sq4_rec_bytes = (size_t)sq4_stride_ + sizeof(SQ4Meta);  // codes + meta
                auto prefetch_sq4 = [&](uint32_t id) __attribute__((always_inline)) {
                    if (id < N) {
                        const uint8_t* p = sq4CodesAt(id);
                        // Records are only 16B-aligned: count lines from the actual address.
                        const int sq4_cl = (int)((((uintptr_t)p & 63) + sq4_rec_bytes + 63) / 64);
                        for (int cl = 0; cl < sq4_cl; ++cl)
                            __builtin_prefetch(p + 64 * cl, 0, 1);
                    }
                };
                uint32_t sq4_batch[32]; int sq4_bcnt = 0;
                float sq4_d32[32];
                auto flush_sq4 = [&]() __attribute__((always_inline)) {
                    sq4Dist32x(sq4_batch, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, q_sq8_sum, sq4_d32);
                    lp.insert8(sq4_batch,      sq4_d32);
                    lp.insert8(sq4_batch + 8,  sq4_d32 + 8);
                    lp.insert8(sq4_batch + 16, sq4_d32 + 16);
                    lp.insert8(sq4_batch + 24, sq4_d32 + 24);
                    sq4_bcnt = 0;
                };
                auto sq4_tail = [&]() __attribute__((always_inline)) {
                    int k = 0;
                    if (sq4_bcnt - k >= 16) {
                        float sq4_d16[16];
                        sq4Dist16x(sq4_batch + k, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, q_sq8_sum, sq4_d16);
                        lp.insert8(sq4_batch + k,     sq4_d16);
                        lp.insert8(sq4_batch + k + 8, sq4_d16 + 8);
                        k += 16;
                    }
                    if (sq4_bcnt - k >= 8) {
                        float sq4_d8[8];
                        sq4Dist8x(sq4_batch + k, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, q_sq8_sum, sq4_d8);
                        lp.insert8(sq4_batch + k, sq4_d8);
                        k += 8;
                    }
                    for (; k < sq4_bcnt; ++k) lp.insert(sq4_batch[k], sq4_dist1(sq4_batch[k]));
                };
                // SQ4 RPQ top-K pre-filter: rank unvisited neighbors by RPQ, eval SQ4 for top-K only.
                // Uses beam_rpq_filter_k parameter. Reduces SQ4 DRAM by ~(sq4_cnt-K)/sq4_cnt.
                // All unvisited neighbors are marked visited (prevents re-visits, same as fp16 filter).
                const int sq4_rpqk = params.beam_rpq_filter_k;
                const bool do_sq4_rpq_filter = (sq4_rpqk > 0 &&
                                                 need_routing_lut &&
                                                 graph_->hasRoutingPQ() &&
                                                 (int)sq4_cnt > sq4_rpqk);
                if (do_sq4_rpq_filter) {
                    const uint8_t* xrpq = graph_->rpqBlocks(x);
                    if (xrpq) {
                        const size_t   rpq_blk_bytes = graph_->rpqBlockBytes();
                        const uint32_t rpq_nblk      = graph_->rpqNumBlocks(x);
                        const bool     rpq_fused     = graph_->rpqFusedNorm();
                        const uint32_t sq4_nblk = (uint32_t)((sq4_cnt + 15) / 16);
                        const uint32_t nblk = std::min(rpq_nblk, sq4_nblk);
                        // Collect all unvisited candidates with RPQ estimates into rpq_cands.
                        std::pair<float, uint32_t> rpq_cands[256];
                        int rpq_cnt = 0;
                        alignas(64) float bip[16];
                        for (uint32_t b = 0; b < nblk; ++b) {
                            gpq4_batch_ip(xrpq + (size_t)b * rpq_blk_bytes, ctx.batch_lut, bip);
                            const uint32_t cnt = (uint32_t)std::min<size_t>(16, sq4_cnt - (size_t)b * 16);
                            for (uint32_t i = 0; i < cnt; ++i) {
                                uint32_t u = sq4_ids[b * 16 + i];
                                if (u >= N) [[unlikely]] continue;
                                if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                                if (is_visited(u)) continue;
                                mark_visited(u);
                                const float rpq_est = use_dist_lut ? bip[i]
                                    : (q_ns_batch + (rpq_fused
                                        ? graph_->rpqBlockNorm(xrpq + (size_t)b * rpq_blk_bytes, (int)i)
                                        : routing_pq_norm_sq_[u]) - 2.0f * bip[i]);
                                rpq_cands[rpq_cnt++] = {rpq_est, u};
                            }
                        }
                        // nth_element selects top-K by RPQ score; O(n) with no full sort.
                        const int filter_k = std::min(sq4_rpqk, rpq_cnt);
                        if (rpq_cnt > filter_k)
                            std::nth_element(rpq_cands, rpq_cands + filter_k, rpq_cands + rpq_cnt,
                                             [](const auto& a, const auto& b){ return a.first < b.first; });
                        // Build pass_buf from top-K, then SQ4 eval with PFAH prefetch.
                        uint32_t pass_buf[256];
                        for (int ni = 0; ni < filter_k; ++ni)
                            pass_buf[ni] = rpq_cands[ni].second;
                        for (int pf = 0; pf < SQ4_PFAH && pf < filter_k; ++pf)
                            prefetch_sq4(pass_buf[pf]);
                        for (int ni = 0; ni < filter_k; ++ni) {
                            if (ni + SQ4_PFAH < filter_k)
                                prefetch_sq4(pass_buf[ni + SQ4_PFAH]);
                            sq4_batch[sq4_bcnt++] = pass_buf[ni];
                            if (sq4_bcnt == 32) flush_sq4();
                        }
                        sq4_tail();
                        continue;
                    }
                }
                // Standard SQ4 path (filter disabled or no RPQ blocks): processes all unvisited neighbors.
                // FINGER triangle-inequality gate: skip neighbor u when
                //   lb = (sqrt(d_qx) - sqrt(d_xu))²  >  fgf * d_k
                // Uses same formula as fp16 beam. Applied only to this standard path
                // (not RPQ filter path where neighbor order is shuffled).
                const float fgf_sq4 = params.finger_gate_factor;
                const uint16_t* sq4_finger_elens = nullptr;
                float sq4_finger_thresh = std::numeric_limits<float>::max();
                float sq4_sqrt_dx = 0.f;
                if (fgf_sq4 >= 0.f && graph_->hasEdgeLens() && lp.size_ >= k_out && k_out > 0) {
                    sq4_finger_elens = graph_->getEdgeLens(x);
                    sq4_finger_thresh = fgf_sq4 * lp.data_[k_out - 1].dist;
                    sq4_sqrt_dx = std::sqrt(dx);
                }
                for (int pf = 0; pf < SQ4_PFAH && (size_t)pf < sq4_cnt; ++pf)
                    prefetch_sq4(sq4_ids[pf]);
                for (size_t ni = 0; ni < sq4_cnt; ++ni) {
                    if ((size_t)(ni + SQ4_PFAH) < sq4_cnt)
                        prefetch_sq4(sq4_ids[ni + SQ4_PFAH]);
                    uint32_t u = sq4_ids[ni];
                    if (u >= N) [[unlikely]] continue;
                    if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                    // FINGER gate: triangle inequality lower bound on d(q,u).
                    // Not marked visited when gated so the node may enter via another path.
                    if (sq4_finger_elens) {
                        float d_xu = fp16_to_float(sq4_finger_elens[ni]);
                        float diff = sq4_sqrt_dx - std::sqrt(d_xu);
                        if (diff * diff > sq4_finger_thresh) continue;
                    }
                    if (is_visited(u)) continue;
                    mark_visited(u);
                    sq4_batch[sq4_bcnt++] = u;
                    if (sq4_bcnt == 32) flush_sq4();
                }
                sq4_tail();
                // pf2hop (prefetch only, results unchanged): the beam pool is final for this hop, so lp.cur_ is
                // the real next frontier. Re-prefetch its adjacency if the hop-start prediction missed, then
                // prefetch the SQ4 records of its neighbours and of the 2nd-best unchecked candidate.
                if (pf2hop_active && lp.cur_ < lp.size_) {
                    ++n_pf2hop;
                    auto pf_records = [&](uint32_t f) {
                        if (f >= N) return;
                        const SoAGraph::NeighborView v = graph_->getNeighbors(f);
                        for (size_t i = 0; i < v.size(); ++i) prefetch_sq4(v.data[i]);
                    };
                    const uint32_t nf = BeamPool::rawid(lp.data_[lp.cur_].id);
                    if (nf != pf2_pred) graph_->prefetchNeighborsFull(nf);
                    pf_records(nf);
                    for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                        if (!BeamPool::checked(lp.data_[p].id)) {
                            pf_records(BeamPool::rawid(lp.data_[p].id));
                            break;
                        }
                    }
                }
                continue;
            }

            // SQ2 beam: 2-bit codes (~8× less DRAM than fp16), same prefetch pattern as SQ4.
            if (use_sq2_beam) {
                SoAGraph::NeighborView sq2_csr = graph_->getNeighbors(x);
                const uint32_t* sq2_ids = sq2_csr.data;
                const size_t    sq2_cnt = sq2_csr.size();
                if (sq2_cnt == 0) continue;
                const int SQ2_PFAH = af_resolve_pfah(params.sq2_pfah, prefetch_tune_.sq2_pfah,
                                                     prefetch_tune_.active, 48);
                const int sq2_cl = (sq2_stride_ + 63) / 64;
                auto prefetch_sq2 = [&](uint32_t id) __attribute__((always_inline)) {
                    if (id < N) {
                        const uint8_t* p = sq2_codes_.data() + (size_t)id * sq2_stride_;
                        for (int cl = 0; cl < sq2_cl; ++cl)
                            __builtin_prefetch(p + 64 * cl, 0, 1);
                    }
                };
                for (int pf = 0; pf < SQ2_PFAH && (size_t)pf < sq2_cnt; ++pf)
                    prefetch_sq2(sq2_ids[pf]);
                uint32_t sq2_batch[32]; int sq2_bcnt = 0;
                float sq2_d32[32];
                auto flush_sq2 = [&]() __attribute__((always_inline)) {
                    sq2Dist32x(sq2_batch, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, q_sq8_sum, sq2_d32);
                    lp.insert8(sq2_batch,      sq2_d32);
                    lp.insert8(sq2_batch +  8, sq2_d32 +  8);
                    lp.insert8(sq2_batch + 16, sq2_d32 + 16);
                    lp.insert8(sq2_batch + 24, sq2_d32 + 24);
                    sq2_bcnt = 0;
                };
                for (size_t ni = 0; ni < sq2_cnt; ++ni) {
                    if ((size_t)(ni + SQ2_PFAH) < sq2_cnt)
                        prefetch_sq2(sq2_ids[ni + SQ2_PFAH]);
                    uint32_t u = sq2_ids[ni];
                    if (u >= N) [[unlikely]] continue;
                    if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                    if (is_visited(u)) continue;
                    mark_visited(u);
                    sq2_batch[sq2_bcnt++] = u;
                    if (sq2_bcnt == 32) flush_sq2();
                }
                {
                    int k = 0;
                    if (sq2_bcnt - k >= 16) {
                        float sq2_d16[16];
                        sq2Dist16x(sq2_batch + k, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, q_sq8_sum, sq2_d16);
                        lp.insert8(sq2_batch + k,     sq2_d16);
                        lp.insert8(sq2_batch + k + 8, sq2_d16 + 8);
                        k += 16;
                    }
                    if (sq2_bcnt - k >= 8) {
                        float sq2_d8[8];
                        sq2Dist8x(sq2_batch + k, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, q_sq8_sum, sq2_d8);
                        lp.insert8(sq2_batch + k, sq2_d8);
                        k += 8;
                    }
                    for (; k < sq2_bcnt; ++k) lp.insert(sq2_batch[k], sq2_dist1(sq2_batch[k]));
                }
                continue;
            }

            const uint8_t* blocks = graph_->rpqBlocks(x);
            const uint32_t nblk   = graph_->rpqNumBlocks(x);
            if (!blocks || nblk == 0) continue;
            graph_->prefetchRoutingPQ(x);
            const size_t blk_bytes = graph_->rpqBlockBytes();
            const uint32_t* nbr_ids;
            size_t n_nbrs;
            SoAGraph::NeighborView csr_nbrs{nullptr, 0};
            const SoAGraph::PackedGraphNode* pn = use_packed ? graph_->getPackedNode(x) : nullptr;
            const uint32_t csr_deg = graph_->neighborCount(x);
            if (pn && csr_deg <= SoAGraph::PACKED_NODE_MAX_NBRS && pn->n_nbrs == csr_deg) {
                nbr_ids = pn->nbrs;
                n_nbrs  = pn->n_nbrs;
            } else {
                csr_nbrs = graph_->getNeighbors(x);
                nbr_ids  = csr_nbrs.data;
                n_nbrs   = csr_nbrs.size();
            }
            // Fused block scoring: score one block at a time into a 16-float stack buffer,
            // immediately insert neighbors. Eliminates the two-phase write-then-read through
            // ctx.block_ip and enables inter-block prefetch to hide DRAM latency.
            // Inserting neighbors that are accepted into the pool prefetches their RoutingPQ
            // block data so they're hot when they get expanded (Glass-style lookahead).
            alignas(64) float bip0b[16], bip1b[16], bip2b[16], bip3b[16];
            if (use_direct_lut) {
                for (uint32_t pb = 1; pb < nblk; ++pb)
                    __builtin_prefetch(blocks + (size_t)pb * blk_bytes, 0, 0);
                uint32_t b = 0;
#if defined(__AVX2__)
                // W2-rpqblock: on hnsw_seed + RPQ (M<=128), use 4-block / 2-block / 1-block int16 FastScan
                // (dispatches to gpq4_batch_i16_avx512_*block on AVX-512BW) to reject entire lanes
                // exceeding pool worst distance before float conversion/insertion.
                if (hnsw_seed_active && ctx.batch_lut.M <= 128 && nblk >= 1) {
                    const float lut_scale = ctx.batch_lut.scale;
                    const float lut_toff  = ctx.batch_lut.total_offset;
                    const double inv_lut_scale = 1.0 / static_cast<double>(lut_scale);
                    auto get_worst_q16 = [&]() -> int16_t {
                        if (lp.size_ < lp.capacity_) return 32767;
                        double w = (double)lp.data_[lp.capacity_ - 1].dist;
                        double q = std::ceil((w - (double)lut_toff) * inv_lut_scale) + 1.0;
                        if (q >= 32767.0) return 32767;
                        if (q < 0.0) return -1;
                        return static_cast<int16_t>(q);
                    };
                    alignas(32) int16_t accbuf[16];
                    auto emit_i16_blocks = [&](uint32_t b_start, int nb, const __m256i* accs) __attribute__((always_inline)) {
                        int16_t wq = get_worst_q16();
                        if (wq < 32767) {
                            for (int bi = 0; bi < nb; ++bi) {
                                if (bi > 0) wq = get_worst_q16();
                                const __m256i vwq = _mm256_set1_epi16(wq);
                                const uint32_t base = (b_start + bi) * 16u;
                                const uint32_t cnt  = (uint32_t)std::min<size_t>(16, n_nbrs - base);
#if defined(__AVX512BW__) && defined(__AVX512VL__)
                                uint32_t m = static_cast<uint32_t>(_mm256_cmpgt_epi16_mask(vwq, accs[bi]));
                                if (cnt < 16) m &= (1u << cnt) - 1u;
                                if (!m) continue;
                                _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf), accs[bi]);
                                while (m) {
                                    uint32_t pos = static_cast<uint32_t>(__builtin_ctz(m));
                                    m &= m - 1;
#else
                                uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi16(vwq, accs[bi])));
                                if (cnt < 16) m &= (1u << (2 * cnt)) - 1u;
                                m &= 0x55555555u;
                                if (!m) continue;
                                _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf), accs[bi]);
                                while (m) {
                                    int bit = __builtin_ctz(m);
                                    m &= m - 1;
                                    uint32_t pos = static_cast<uint32_t>(bit >> 1);
#endif
                                    uint32_t u = nbr_ids[base + pos];
                                    if (u >= N) [[unlikely]] continue;
                                    if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                                    if (is_visited(u)) continue;
                                    mark_visited(u);
                                    float f = static_cast<float>(static_cast<uint16_t>(accbuf[pos])) * lut_scale + lut_toff;
                                    if (lp.insert(u, f))
                                        graph_->prefetchRoutingPQ(u);
                                }
                            }
                        } else {
                            for (int bi = 0; bi < nb; ++bi) {
                                _mm256_store_si256(reinterpret_cast<__m256i*>(accbuf), accs[bi]);
                                const uint32_t base = (b_start + bi) * 16u;
                                const uint32_t cnt  = (uint32_t)std::min<size_t>(16, n_nbrs - base);
                                for (uint32_t pos = 0; pos < cnt; ++pos) {
                                    uint32_t u = nbr_ids[base + pos];
                                    if (u >= N) [[unlikely]] continue;
                                    if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                                    if (is_visited(u)) continue;
                                    mark_visited(u);
                                    float f = static_cast<float>(static_cast<uint16_t>(accbuf[pos])) * lut_scale + lut_toff;
                                    if (lp.insert(u, f))
                                        graph_->prefetchRoutingPQ(u);
                                }
                            }
                        }
                    };
                    for (; b + 3 < nblk; b += 4) {
                        __m256i accs[4];
                        gpq4_batch_i16_4block(blocks + (size_t)b       * blk_bytes,
                                              blocks + (size_t)(b + 1) * blk_bytes,
                                              blocks + (size_t)(b + 2) * blk_bytes,
                                              blocks + (size_t)(b + 3) * blk_bytes,
                                              ctx.batch_lut, accs[0], accs[1], accs[2], accs[3]);
                        emit_i16_blocks(b, 4, accs);
                    }
                    if (b + 1 < nblk) {
                        __m256i accs[2];
                        gpq4_batch_i16_2block(blocks + (size_t)b * blk_bytes,
                                              blocks + (size_t)(b + 1) * blk_bytes,
                                              ctx.batch_lut, accs[0], accs[1]);
                        emit_i16_blocks(b, 2, accs);
                        b += 2;
                    }
                    if (b < nblk) {
                        __m256i acc0;
                        gpq4_batch_i16_1block(blocks + (size_t)b * blk_bytes, ctx.batch_lut, acc0);
                        emit_i16_blocks(b, 1, &acc0);
                        ++b;
                    }
                } else
#endif
                for (; b + 3 < nblk; b += 4) {
                    gpq4_batch_ip_4block(blocks + (size_t)b * blk_bytes,
                                         blocks + (size_t)(b+1) * blk_bytes,
                                         blocks + (size_t)(b+2) * blk_bytes,
                                         blocks + (size_t)(b+3) * blk_bytes,
                                         ctx.batch_lut, bip0b, bip1b, bip2b, bip3b);
                    float* bips[4] = {bip0b, bip1b, bip2b, bip3b};
                    for (int bi = 0; bi < 4; ++bi) {
                        const uint32_t base = (b + bi) * 16u;
                        const uint32_t cnt  = (uint32_t)std::min<size_t>(16, n_nbrs - base);
                        for (uint32_t pos = 0; pos < cnt; ++pos) {
                            uint32_t u = nbr_ids[base + pos];
                            if (u >= N) [[unlikely]] continue;
                            if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                            if (is_visited(u)) continue;
                            mark_visited(u);
                            if (lp.insert(u, bips[bi][pos]))
                                graph_->prefetchRoutingPQ(u);
                        }
                    }
                }
                if (b + 1 < nblk) {
                    gpq4_batch_ip_2block(blocks + (size_t)b * blk_bytes,
                                         blocks + (size_t)(b+1) * blk_bytes,
                                         ctx.batch_lut, bip0b, bip1b);
                    float* bips[2] = {bip0b, bip1b};
                    for (int bi = 0; bi < 2; ++bi) {
                        const uint32_t base = (b + bi) * 16u;
                        const uint32_t cnt  = (uint32_t)std::min<size_t>(16, n_nbrs - base);
                        for (uint32_t pos = 0; pos < cnt; ++pos) {
                            uint32_t u = nbr_ids[base + pos];
                            if (u >= N) [[unlikely]] continue;
                            if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                            if (is_visited(u)) continue;
                            mark_visited(u);
                            if (lp.insert(u, bips[bi][pos]))
                                graph_->prefetchRoutingPQ(u);
                        }
                    }
                    b += 2;
                }
                if (b < nblk) {
                    gpq4_batch_ip(blocks + (size_t)b * blk_bytes, ctx.batch_lut, bip0b);
                    const uint32_t base = b * 16u;
                    const uint32_t cnt  = (uint32_t)std::min<size_t>(16, n_nbrs - base);
                    for (uint32_t pos = 0; pos < cnt; ++pos) {
                        uint32_t u = nbr_ids[base + pos];
                        if (u >= N) [[unlikely]] continue;
                        if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                        if (is_visited(u)) continue;
                        mark_visited(u);
                        if (lp.insert(u, bip0b[pos]))
                            graph_->prefetchRoutingPQ(u);
                    }
                }
            } else {
                // IP mode: L2² = q_ns_batch + ||x||² - 2·IP.
                const bool fused = graph_->rpqFusedNorm();
                if (!fused) {
                    for (size_t ni = 0; ni < n_nbrs; ++ni) {
                        uint32_t u = nbr_ids[ni];
                        if (u < N) __builtin_prefetch(&routing_pq_norm_sq_[u], 0, 1);
                    }
                }
                for (uint32_t pb = 1; pb < nblk; ++pb)
                    __builtin_prefetch(blocks + (size_t)pb * blk_bytes, 0, 0);
                uint32_t b = 0;
                for (; b + 3 < nblk; b += 4) {
                    gpq4_batch_ip_4block(blocks + (size_t)b * blk_bytes,
                                         blocks + (size_t)(b+1) * blk_bytes,
                                         blocks + (size_t)(b+2) * blk_bytes,
                                         blocks + (size_t)(b+3) * blk_bytes,
                                         ctx.batch_lut, bip0b, bip1b, bip2b, bip3b);
                    float* bips[4] = {bip0b, bip1b, bip2b, bip3b};
                    for (int bi = 0; bi < 4; ++bi) {
                        const uint32_t base = (b + bi) * 16u;
                        const uint32_t cnt  = (uint32_t)std::min<size_t>(16, n_nbrs - base);
                        for (uint32_t pos = 0; pos < cnt; ++pos) {
                            uint32_t u = nbr_ids[base + pos];
                            if (u >= N || graph_->isTombstone(u)) continue;
                            if (is_visited(u)) continue;
                            mark_visited(u);
                            float d_u = is_inner_product_ ? -bips[bi][pos]
                                : (q_ns_batch + (fused ? graph_->rpqBlockNorm(blocks + (size_t)(b + bi) * blk_bytes, (int)pos)
                                                       : routing_pq_norm_sq_[u]) - 2.0f * bips[bi][pos]);
                            if (lp.insert(u, d_u))
                                graph_->prefetchRoutingPQ(u);
                        }
                    }
                }
                if (b + 1 < nblk) {
                    gpq4_batch_ip_2block(blocks + (size_t)b * blk_bytes,
                                         blocks + (size_t)(b+1) * blk_bytes,
                                         ctx.batch_lut, bip0b, bip1b);
                    float* bips[2] = {bip0b, bip1b};
                    for (int bi = 0; bi < 2; ++bi) {
                        const uint32_t base = (b + bi) * 16u;
                        const uint32_t cnt  = (uint32_t)std::min<size_t>(16, n_nbrs - base);
                        for (uint32_t pos = 0; pos < cnt; ++pos) {
                            uint32_t u = nbr_ids[base + pos];
                            if (u >= N || graph_->isTombstone(u)) continue;
                            if (is_visited(u)) continue;
                            mark_visited(u);
                            float d_u = is_inner_product_ ? -bips[bi][pos]
                                : (q_ns_batch + (fused ? graph_->rpqBlockNorm(blocks + (size_t)(b + bi) * blk_bytes, (int)pos)
                                                       : routing_pq_norm_sq_[u]) - 2.0f * bips[bi][pos]);
                            if (lp.insert(u, d_u))
                                graph_->prefetchRoutingPQ(u);
                        }
                    }
                    b += 2;
                }
                if (b < nblk) {
                    gpq4_batch_ip(blocks + (size_t)b * blk_bytes, ctx.batch_lut, bip0b);
                    const uint32_t base = b * 16u;
                    const uint32_t cnt  = (uint32_t)std::min<size_t>(16, n_nbrs - base);
                    for (uint32_t pos = 0; pos < cnt; ++pos) {
                        uint32_t u = nbr_ids[base + pos];
                        if (u >= N || graph_->isTombstone(u)) continue;
                        if (is_visited(u)) continue;
                        mark_visited(u);
                        float d_u = is_inner_product_ ? -bip0b[pos]
                            : (q_ns_batch + (fused ? graph_->rpqBlockNorm(blocks + (size_t)b * blk_bytes, (int)pos)
                                                   : routing_pq_norm_sq_[u]) - 2.0f * bip0b[pos]);
                        if (lp.insert(u, d_u))
                            graph_->prefetchRoutingPQ(u);
                    }
                }
            }
            if (pf2hop_active && lp.cur_ < lp.size_) {
                ++n_pf2hop;
                const uint32_t nf = BeamPool::rawid(lp.data_[lp.cur_].id);
                if (nf != pf2_pred) {
                    if (use_packed) graph_->prefetchPackedNode(nf);
                    else            graph_->prefetchNeighborsFull(nf);
                }
                graph_->prefetchRoutingPQ(nf);
                for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                    if (!BeamPool::checked(lp.data_[p].id)) {
                        graph_->prefetchRoutingPQ(BeamPool::rawid(lp.data_[p].id));
                        break;
                    }
                }
            }
        }
        // Flush unexpanded pool candidates into results before reranking.
        // After early termination (quality gate or ef_ expansion cap), nodes that were
        // inserted into the pool but never expanded are still valid nearest-neighbor
        // candidates. lp.data_[i].dist already holds the correct distance: fp16 L2² in
        // the fp16 beam path (seeds and beam neighbors both inserted with exact fp16 L2²),
        // or RPQ estimate in the non-fp16 path.
        for (int i = lp.cur_; i < lp.size_; ++i) {
            if (!BeamPool::checked(lp.data_[i].id)) {
                uint32_t uid = BeamPool::rawid(lp.data_[i].id);
                // Implicit rerank: the unexpanded pool tail was never visited, so its distance is
                // still approximate — score it exact here (≤ ef nodes, the small pass that replaces
                // the full-pool gather) so EVERY admitted result carries an exact distance. This is
                // the "explicit picked up unexpanded candidates too" coverage (they are NOT dropped).
                if (implicit_active) results.push_back({exact_fp16(uid), uid});
                else                 results.push_back({lp.data_[i].dist, uid});
            }
        }
        AF_ADD(dabs);
        AF_CNT(hops, n_visits);
        AF_CNT(npops, results.size());
        goto post_dabs;
    }

    // Non-batch beam loop (priority queue, used when RoutingPQ is not available).
    // Enclosed in a block so that goto post_dabs (from the batch path above) legally
    // skips over the block-local variable declarations without a C++ initialization error.
    {
    const int words = (D + 63) / 64;
    // gamma_term gate: stop if the frontier distance exceeds (1+gamma_term)*d_k;
    //   a factor of 2 soft gate is applied first for early coarse rejection.
    // gamma_enq gate: skip neighbours whose estimated distance exceeds (1+gamma_enq)*d_k.
    // Neighbours are grouped by centroid_id before scoring to batch ADC state switches.
    //
    // CRINN-style convergence detection (arXiv:2508.02091): count consecutive iterations
    // without d_k improvement. When the result frontier stagnates, terminate early.
    // Adaptive gamma_term: after k_beam/2 stagnation steps, tighten gamma_term by 0.5×
    // to prune the beam frontier more aggressively.
    float gamma_term_l = gamma_term;
    int no_improvement_count = 0;
    const int no_improvement_limit = k_beam * 2;
    // Exact fp16 neighbor scoring in the non-batch beam loop (small d_eff<128).
    // use_batch=false here, so neighbors would otherwise be scored with RoutingPQ
    // (B4 4-bit ADC), SymphonyQG signDist (1-bit), or coarse/adc (tier2) — all
    // approximate.  When raw_flat_ fp16 vectors are present, scoring with true
    // fp16 L2² eliminates the approximation noise that forces ~16× larger ef vs
    // hnswlib on low-dim angular sets.  For angular, raw_flat_ is normalized so
    // L2² order == cosine order (same premise as the exact rerank path below).
    const bool use_fp16_nonbatch = use_fp16_beam && !raw_flat_.empty();
    while (!cand_q.empty()) {
        if (n_visits >= visit_budget) break;

        auto [dist_x, x] = cand_q.top(); cand_q.pop();

        if (graph_->isTombstone(x)) continue;

        if (dk_tracker.size() >= static_cast<size_t>(k_beam) &&
            dist_x > (1.f + gamma_term_l) * d_k * 2.0f) break;

        if (!cand_q.empty()) {
            uint32_t nxt = cand_q.top().second;
            if (use_batch) { graph_->prefetchRoutingPQ(nxt); graph_->prefetchNeighbors(nxt); }
            else                { graph_->prefetchRecord(nxt);    graph_->prefetchNeighbors(nxt); }
        }
        graph_->prefetchNeighbors(x);

        auto rec_x = graph_->getRecordConstView(x);

        if (dk_tracker.size() >= static_cast<size_t>(k_beam) &&
            exceeds_rel_bound(dist_x, 1.f + gamma_term_l, d_k)) {
            if (use_coarse || is_inner_product_) {
                break;
            } else if (!is_angular_) {
                float nx2  = fp16_to_float(rec_x.norm_fp16());
                float t2ip = tier2_adc_pq_m(ctx.t2_lut.data(), rec_x.tier2(), M_PQ);
                float d_t2 = q_norm_sq_initial + nx2 * nx2 - 2.0f * t2ip;
                if (d_t2 > (1.f + gamma_term_l) * d_k) break;
            } else {
                break;
            }
        }

        float d_approx;
        if (use_fp16_nonbatch) {
            // Record x with exact fp16 too, so results / dk_tracker / d_k are all
            // on the fp16 scale (the neighbor gate below compares fp16 d_u vs d_k).
            d_approx = exact_fp16(x);
        } else if (use_coarse) {
            d_approx = dist_x;
        } else {
            maybe_rebuild_adc(rec_x.centroid_id());
            d_approx = adc_dist(x, rec_x);
        }

        ++n_visits;

        results.push_back({d_approx, x});
        const float d_k_prev = d_k;
        dk_tracker.push(d_approx);
        if (static_cast<int>(dk_tracker.size()) > k_beam) {
            dk_tracker.pop();
            d_k = dk_tracker.top();
        } else if (static_cast<int>(dk_tracker.size()) == k_beam) {
            d_k = dk_tracker.top();
        }
        // CRINN convergence check: only when frontier is full and gamma_term is non-negative.
        if (gamma_term_l >= 0.0f && dk_tracker.size() >= static_cast<size_t>(k_beam)) {
            if (d_k < d_k_prev) {
                no_improvement_count = 0;
            } else {
                ++no_improvement_count;
                if (no_improvement_count == k_beam / 2 && gamma_term_l > 0.0f)
                    gamma_term_l *= 0.5f;
                if (no_improvement_count >= no_improvement_limit) break;
            }
        }

        auto neighbors = graph_->getNeighbors(x);
        const size_t n_nbrs = neighbors.size();

        // B4: RoutingPQ 4-bit batch scoring in non-batch loop.
        // When hasRoutingPQ=true, rpq_blocks_ + ctx.batch_lut are already built
        // (need_routing_lut=true). 4-bit codes give better distance estimates than 2-bit signDist.
        const uint8_t* rpq_x = (!use_fp16_nonbatch && need_routing_lut && graph_->hasRoutingPQ()) ?
                                 graph_->rpqBlocks(x) : nullptr;
        const uint32_t rpq_nblk = rpq_x ? graph_->rpqNumBlocks(x) : 0u;
        if (use_fp16_nonbatch) {
            // Exact fp16 L2² scoring: same q_ptr / Draw / l2_sq_f32_fp16 flow as the
            // batch fp16 block and the exact rerank path.  Prefetch each neighbor's
            // fp16 vector (Draw*2 bytes → ceil to 64B cache lines) PFAH nodes ahead.
            constexpr int PFAH = 8;
            const int n_cl_f = (Draw * 2 + 63) / 64;
            for (size_t ni = 0; ni < n_nbrs; ++ni) {
                if (ni + PFAH < n_nbrs) {
                    uint32_t pid = neighbors[ni + PFAH];
                    if (pid < N && (size_t)pid * Draw + Draw <= raw_flat_.size()) {
                        const uint16_t* pp = raw_flat_.data() + (size_t)pid * Draw;
                        for (int cl = 0; cl < n_cl_f; ++cl)
                            __builtin_prefetch(pp + 32 * cl, 0, 1);
                    }
                }
                uint32_t u = neighbors[ni];
                if (u >= N || graph_->isTombstone(u)) continue;
                if (is_visited(u)) continue;
                mark_visited(u);
                if ((size_t)u * Draw + Draw > raw_flat_.size()) [[unlikely]] continue;
                float d_u = eval_fp16_1x(q_ptr, raw_flat_.data() + (size_t)u * Draw, Draw);
                if (static_cast<int>(dk_tracker.size()) >= k_beam &&
                    exceeds_rel_bound(d_u, 1.f + gamma_enq, d_k))
                    continue;
                cand_q.push({d_u, u});
                graph_->prefetchOffset(u);
            }
        } else if (rpq_x && rpq_nblk > 0) {
            const size_t rpq_blk_bytes = graph_->rpqBlockBytes();
            const bool rpq_fused = graph_->rpqFusedNorm();
            alignas(64) float bip0c[16], bip1c[16], bip2c[16], bip3c[16];
            for (uint32_t pb = 1; pb < rpq_nblk; ++pb)
                __builtin_prefetch(rpq_x + (size_t)pb * rpq_blk_bytes, 0, 0);
            {
                uint32_t b = 0;
                for (; b + 3 < rpq_nblk; b += 4) {
                    gpq4_batch_ip_4block(rpq_x + (size_t)b * rpq_blk_bytes,
                                         rpq_x + (size_t)(b+1) * rpq_blk_bytes,
                                         rpq_x + (size_t)(b+2) * rpq_blk_bytes,
                                         rpq_x + (size_t)(b+3) * rpq_blk_bytes,
                                         ctx.batch_lut, bip0c, bip1c, bip2c, bip3c);
                    float* bips[4] = {bip0c, bip1c, bip2c, bip3c};
                    for (int bi = 0; bi < 4; ++bi) {
                        const uint32_t base = (b + bi) * 16u;
                        const uint32_t cnt = (uint32_t)std::min<size_t>(16, n_nbrs - base);
                        for (uint32_t pos = 0; pos < cnt; ++pos) {
                            uint32_t u = neighbors[base + pos];
                            if (u >= N || graph_->isTombstone(u)) continue;
                            if (is_visited(u)) continue;
                            mark_visited(u);
                            float d_u = is_inner_product_ ? -bips[bi][pos]
                                : use_dist_lut ? bips[bi][pos]
                                : (q_ns_batch + (rpq_fused
                                    ? graph_->rpqBlockNorm(rpq_x + (size_t)(b + bi) * rpq_blk_bytes, (int)pos)
                                    : routing_pq_norm_sq_[u]) - 2.0f * bips[bi][pos]);
                            if (static_cast<int>(dk_tracker.size()) >= k_beam &&
                                exceeds_rel_bound(d_u, 1.f + gamma_enq, d_k))
                                continue;
                            cand_q.push({d_u, u});
                            graph_->prefetchOffset(u);
                        }
                    }
                }
                if (b + 1 < rpq_nblk) {
                    gpq4_batch_ip_2block(rpq_x + (size_t)b * rpq_blk_bytes,
                                         rpq_x + (size_t)(b+1) * rpq_blk_bytes,
                                         ctx.batch_lut, bip0c, bip1c);
                    float* bips[2] = {bip0c, bip1c};
                    for (int bi = 0; bi < 2; ++bi) {
                        const uint32_t base = (b + bi) * 16u;
                        const uint32_t cnt = (uint32_t)std::min<size_t>(16, n_nbrs - base);
                        for (uint32_t pos = 0; pos < cnt; ++pos) {
                            uint32_t u = neighbors[base + pos];
                            if (u >= N || graph_->isTombstone(u)) continue;
                            if (is_visited(u)) continue;
                            mark_visited(u);
                            float d_u = is_inner_product_ ? -bips[bi][pos]
                                : use_dist_lut ? bips[bi][pos]
                                : (q_ns_batch + (rpq_fused
                                    ? graph_->rpqBlockNorm(rpq_x + (size_t)(b + bi) * rpq_blk_bytes, (int)pos)
                                    : routing_pq_norm_sq_[u]) - 2.0f * bips[bi][pos]);
                            if (static_cast<int>(dk_tracker.size()) >= k_beam &&
                                exceeds_rel_bound(d_u, 1.f + gamma_enq, d_k))
                                continue;
                            cand_q.push({d_u, u});
                            graph_->prefetchOffset(u);
                        }
                    }
                    b += 2;
                }
                if (b < rpq_nblk) {
                    gpq4_batch_ip(rpq_x + (size_t)b * rpq_blk_bytes, ctx.batch_lut, bip0c);
                    const uint32_t base = b * 16u;
                    const uint32_t cnt = (uint32_t)std::min<size_t>(16, n_nbrs - base);
                    for (uint32_t pos = 0; pos < cnt; ++pos) {
                        uint32_t u = neighbors[base + pos];
                        if (u >= N || graph_->isTombstone(u)) continue;
                        if (is_visited(u)) continue;
                        mark_visited(u);
                        float d_u = is_inner_product_ ? -bip0c[pos]
                            : use_dist_lut ? bip0c[pos]
                            : (q_ns_batch + (rpq_fused
                                ? graph_->rpqBlockNorm(rpq_x + (size_t)b * rpq_blk_bytes, (int)pos)
                                : routing_pq_norm_sq_[u]) - 2.0f * bip0c[pos]);
                        if (static_cast<int>(dk_tracker.size()) >= k_beam &&
                            exceeds_rel_bound(d_u, 1.f + gamma_enq, d_k))
                            continue;
                        cand_q.push({d_u, u});
                        graph_->prefetchOffset(u);
                    }
                }
            }
        } else {
        // SymphonyQG: score neighbors sequentially via co-located sign+mag codes.
        // Eliminates random DRAM access into per-node data (records or routing tables).
        const uint64_t* nbr_codes_x =
            ctx.q_sign_mag.empty() ? nullptr : graph_->getNeighborCodes(x);
        if (nbr_codes_x != nullptr) {
            const size_t wstride = static_cast<size_t>(words) * 2;
            constexpr int PFAH = 8;
            for (size_t ni = 0; ni < n_nbrs; ++ni) {
                if (ni + PFAH < n_nbrs)
                    __builtin_prefetch(nbr_codes_x + (ni + PFAH) * wstride, 0, 1);
                uint32_t u = neighbors[ni];
                if (u >= N || graph_->isTombstone(u)) continue;
                if (is_visited(u)) continue;
                mark_visited(u);
                float d_u = signDist(ctx.q_sign_mag.data(),
                                     nbr_codes_x + ni * wstride, words, D);
                if (static_cast<int>(dk_tracker.size()) >= k_beam &&
                    exceeds_rel_bound(d_u, 1.f + gamma_enq, d_k))
                    continue;
                cand_q.push({d_u, u});
                graph_->prefetchOffset(u);
            }
        } else {
        constexpr int PFDIST = 8;
        for (size_t pf = 0; pf < std::min((size_t)PFDIST, n_nbrs); ++pf)
            graph_->prefetchRecord(neighbors[pf]);

        auto& nbr_buf_tl = ctx.nbr_buf;
        nbr_buf_tl.clear();
        if (nbr_buf_tl.capacity() < n_nbrs) nbr_buf_tl.reserve(n_nbrs);
        for (size_t ni = 0; ni < n_nbrs; ++ni) {
            if (ni + PFDIST < n_nbrs)
                graph_->prefetchRecord(neighbors[ni + PFDIST]);
            uint32_t u = neighbors[ni];
            if (u >= N || graph_->isTombstone(u)) continue;
            if (is_visited(u)) continue;
            mark_visited(u);
            uint32_t cid_u = use_coarse ? 0u
                                         : graph_->getRecordConstView(u).centroid_id();
            nbr_buf_tl.push_back({cid_u, u});
        }
        if (!use_coarse)
            std::sort(nbr_buf_tl.begin(), nbr_buf_tl.end(),
                      [](const NbrCand& a, const NbrCand& b){ return a.cid < b.cid; });

        for (const auto& nc : nbr_buf_tl) {
            uint32_t u = nc.id;
            float d_u;
            if (use_coarse) {
                d_u = coarse_dist(u);
            } else {
                auto rec_u = graph_->getRecordConstView(u);
                maybe_rebuild_adc(nc.cid);
                d_u = adc_dist(u, rec_u);
            }
            if (static_cast<int>(dk_tracker.size()) >= k_beam &&
                exceeds_rel_bound(d_u, 1.f + gamma_enq, d_k))
                continue;
            cand_q.push({d_u, u});
            graph_->prefetchOffset(u);
        }
        } // end SymphonyQG else
        } // end rpq4 else

        // Overflow backlinks (online-inserted nodes): no RPQ/record overlay entry exists,
        // so score with exact fp16 distance from raw_flat_ (always live, grown on insert)
        // and enqueue. Gated on hasAnyOverflow() → zero cost on a static index.
        if (graph_->hasAnyOverflow() && !raw_flat_.empty()) {
            auto ov = graph_->getOverflow(x);
            for (size_t oi = 0; oi < ov.size(); ++oi) {
                uint32_t u = ov[oi];
                if (u >= N || graph_->isTombstone(u)) continue;
                if (is_visited(u)) continue;
                mark_visited(u);
                if ((size_t)u * Draw + Draw > raw_flat_.size()) continue;
                const uint16_t* vu = raw_flat_.data() + (size_t)u * Draw;
                float d_u = is_angular_ ? (1.0f - ip_f32_fp16(q_src, vu, Draw))
                                        : eval_fp16_1x(q_src, vu, Draw);
                if (static_cast<int>(dk_tracker.size()) >= k_beam &&
                    exceeds_rel_bound(d_u, 1.f + gamma_enq, d_k))
                    continue;
                cand_q.push({d_u, u});
                graph_->prefetchOffset(u);
            }
        }
    }
    } // end non-batch beam loop block

    AF_ADD(dabs);

post_dabs:
    ctx.stats.exact_trav = g_exact_n - exact_n0;   // exact fp16 vectors scored before the final rerank
    ctx.stats.visits     = n_visits;
    ctx.stats.pf2hop_hops = n_pf2hop;
    ctx.stats.sq4u_evals  = n_sq4u;
    ctx.stats.sq4u_beam_evals = n_sq4u_beam;
    ctx.stats.sq4u_beam_tomb_evals = n_sq4u_tomb;

    if (rerank_factor < 0) {
        const size_t out_n = std::min(static_cast<size_t>(k_out), results.size());
        std::partial_sort(results.begin(), results.begin() + out_n, results.end());
        auto& approx_results = ctx.final_results;
        approx_results.clear();
        approx_results.reserve(out_n);
        for (size_t i = 0; i < out_n; ++i) {
            uint32_t id = results[i].second;
            if (graph_->isTombstone(id)) continue;
            approx_results.push_back({id, results[i].first, results[i].first});
        }
        if (!id_to_external_.empty())
            for (auto& r : approx_results)
                if (r.id < id_to_external_.size()) r.id = id_to_external_[r.id];
        AF_ADD(refine);
        AF_ADD(expand);
        AF_ADD(rerank);
#ifdef AF_PROFILE
        ++g_profiler.n;
#endif
        if (flat_ids && flat_dists) {
            const int got = static_cast<int>(approx_results.size());
            for (int i = 0; i < got && i < k_out; ++i) {
                flat_ids[i]   = approx_results[i].id;
                flat_dists[i] = approx_results[i].distance;
            }
            for (int i = got; i < k_out; ++i) {
                flat_ids[i]   = UINT32_MAX;
                flat_dists[i] = std::numeric_limits<float>::max();
            }
        }
        return;
    }

    // --- Phase 9: Exact rerank ---
    // Select a refine pool of refine_n candidates, then score each with
    // l2_sq_f32_fp16 (exact fp16 L2²) and partial_sort to find the true top-k.
    // refine_mult auto: 100× for angular (sparser ground truth), 15× for L2.
    const int refine_mult_env = params.refine_mult;
    const size_t refine_mult = (refine_mult_env > 0)
        ? static_cast<size_t>(refine_mult_env)
        : (is_angular_ ? (size_t)100 : (size_t)15);
    const size_t refine_floor = use_batch ? (size_t)64
                                          : (size_t)0;
    size_t refine_n;
    if (use_batch && refine_mult_env == 0) {
        // Exact rerank all beam results: RoutingPQ (K=16) is too coarse to reliably
        // rank candidates, so trimming to k*rf before fp16 reranking loses true neighbors.
        // fp16 L2 over ~lp_ef candidates is cheap (~10-50μs/query).
        refine_n = results.size();
    } else {
        refine_n = std::max<size_t>(
            std::max<size_t>(static_cast<size_t>(k_beam) * refine_mult, refine_floor),
            static_cast<size_t>(k_out) * static_cast<size_t>(rerank_factor > 0 ? rerank_factor : 1));
    }
    const int rerank_n_env = params.rerank_n;
    if (use_batch && rerank_n_env > 0) refine_n = static_cast<size_t>(rerank_n_env);
    else if (pdsq8_active)
        refine_n = std::max<size_t>(20, static_cast<size_t>(k_out) * 2);
    else if (use_rpq_beam)   // QCB: rerank the top result_expansion x k pool entries (default 10)
        refine_n = static_cast<size_t>(params.result_expansion > 0 ? params.result_expansion : 10) *
                   static_cast<size_t>(k_out);
    ctx.stats.pool = results.size();
    if (results.size() > refine_n) {
        std::nth_element(results.begin(), results.begin() + refine_n, results.end());
        results.resize(refine_n);
    }

    AF_ADD(refine);

    {
        // Angular expansion: traverse neighbours of top-EXPAND_N approximate results
        // to recover true near-neighbours that the beam loop may have missed.
        // Angular metrics cluster vectors by direction; neighbours of top results
        // are disproportionately likely to be true answers not yet scored.
        // Sort results by stored distance so we expand the truly-best candidates.
        // At ef < 100 (below minimum benchmarked ef), results.size() ≈ ef, so
        // expand_from = min(EXPAND_N, ef) is already small. But using ef/2+1 as
        // the default reduces partial_sort work and makes expansion proportional
        // to the beam effort at new low-ef operating points.
        // Threshold: lp_ef < 100 keeps all existing benchmarks (min ef=100) intact.
        const size_t default_expand = (lp_ef < 100)
            ? static_cast<size_t>(lp_ef / 2 + 1)
            : 200;
        // QCB and hnsw_seed skip the post-beam angular expansion (extra coarse traversal) unless explicitly requested.
        const size_t EXPAND_N = (is_angular_ && !((use_rpq_beam || hnsw_seed_active) && params.angular_expand_n == 0))
            ? (params.angular_expand_n > 0
               ? static_cast<size_t>(params.angular_expand_n)
               : default_expand)
            : 0;
        if (EXPAND_N > 0 && results.size() > 1) {
            const size_t sort_n = std::min(EXPAND_N, results.size());
            std::partial_sort(results.begin(), results.begin() + sort_n, results.end());
        }
        const size_t expand_from = std::min(EXPAND_N, results.size());
        // fp16 early-exit gate for angular expansion.
        // Threshold: (1+feef) × current k-th best from the beam pool.
        // If the beam pool has ≥ k_out candidates, lp.data_[k_out-1].dist is a reliable
        // upper bound on the k-th true nearest-neighbor distance.
        const float feef = params.fp16_early_exit_factor;
        const bool use_feef = (feef >= 0.0f) && !is_inner_product_ && use_fp16_beam && !raw_flat_.empty()
                              && (int)lp.size_ >= k_out;
        const float feef_thresh = use_feef
            ? (1.0f + feef) * lp.data_[k_out - 1].dist
            : std::numeric_limits<float>::max();
        auto expand_neighbor = [&](uint32_t u) {
            if (u >= static_cast<uint32_t>(N) || graph_->isTombstone(u)) return;
            if (is_visited(u)) return;
            mark_visited(u);
            float d_u;
            // Use fp16 distance when use_fp16_beam is active so that
            // expansion candidates have distances on the same scale as beam results.
            // Implicit rerank (SQ4/SQ8): the pool is exact-distanced, so expansion candidates
            // must also be scored exact fp16 here (not coarse) to keep the final top-k on one
            // scale and let the post-expansion rerank be a no-op.
            if ((use_fp16_beam || implicit_active) && !raw_flat_.empty()) {
                const uint16_t* vec = raw_flat_.data() + static_cast<size_t>(u) * Draw;
                d_u = use_feef
                    ? l2_sq_f32_fp16_thresh(q_ptr, vec, Draw, feef_thresh)
                    : eval_fp16_1x(q_ptr, vec, Draw);
                // Skip pruned candidates (FLT_MAX from l2_sq_f32_fp16_thresh).
                if (d_u == std::numeric_limits<float>::max()) return;
            } else if (use_coarse) {
                d_u = coarse_dist(u);
            } else {
                auto rec_u = graph_->getRecordConstView(u);
                maybe_rebuild_adc(rec_u.centroid_id());
                d_u = adc_dist(u, rec_u);
            }
            results.push_back({d_u, u});
        };
        const bool expand_overflow = graph_->hasAnyOverflow();
        for (size_t ei = 0; ei < expand_from; ++ei) {
            uint32_t node = results[ei].second;
            for (uint32_t u : graph_->getNeighbors(node)) expand_neighbor(u);
            // Also expand online-inserted backlinks so re-inserted nodes are recovered.
            if (expand_overflow) {
                auto ov = graph_->getOverflow(node);
                for (size_t oi = 0; oi < ov.size(); ++oi) expand_neighbor(ov[oi]);
            }
        }
    }

    AF_ADD(expand);

    {
        const int sq8_rr = params.rerank_sq8;
        // Skip under implicit rerank: results[] already hold EXACT fp16 distances; rescoring
        // them with approximate SQ8 here would corrupt the pool that the no-op final rerank
        // then trusts as exact (code-review finding). rerank_sq8 is a pre-implicit knob.
        if (sq8_rr > 0 && use_batch && need_sq8_q && !implicit_active && results.size() > (size_t)sq8_rr) {
            constexpr int SQ8_RR_PF = 6;
            const int nr = static_cast<int>(results.size());
            for (int ri = 0; ri < nr; ++ri) {
                if (ri + SQ8_RR_PF < nr) {
                    uint32_t nxt = static_cast<uint32_t>(results[ri + SQ8_RR_PF].second);
                    if (nxt < N)
                        __builtin_prefetch(sq8_codes_.data() + (size_t)nxt * sq8_dim_align_, 0, 1);
                }
                results[ri].first = sq8Dist(
                    static_cast<uint32_t>(results[ri].second),
                    ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8);
            }
            std::nth_element(results.begin(), results.begin() + sq8_rr, results.end());
            results.resize(sq8_rr);
        }
    }

#ifdef AF_PROFILE
    if (use_batch && !results.empty()) {
        std::vector<std::pair<float,int>> ex; ex.reserve(results.size());
        for (size_t i = 0; i < results.size(); ++i) {
            uint32_t id = results[i].second;
            if ((size_t)id * Draw + Draw > raw_flat_.size() || graph_->isTombstone(id)) continue;
            const uint16_t* v = raw_flat_.data() + (size_t)id * Draw;
            ex.push_back({ eval_fp16_1x(q_ptr, v, Draw), (int)i });
        }
        size_t kk = std::min((size_t)k_out, ex.size());
        std::partial_sort(ex.begin(), ex.begin() + kk, ex.end(),
            [](const auto&a, const auto&b){ return a.first < b.first; });
        int stab = 0; for (size_t i = 0; i < kk; ++i) stab = std::max(stab, ex[i].second);
        g_profiler.stab_sum += stab; g_profiler.stab_n += 1; g_profiler.stab_samples.push_back(stab);
    }
#endif
    auto& final_results = ctx.final_results;
    final_results.clear();
    if (use_batch && !graph_->hasTombstones() &&
        (((use_fp16_beam && !pdsq8_active) && rerank_factor <= 1) || implicit_active)) {
        const size_t out_n_fast = std::min(static_cast<size_t>(k_out), results.size());
        std::partial_sort(results.begin(), results.begin() + out_n_fast, results.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
        final_results.reserve(out_n_fast);
        for (size_t ri = 0; ri < out_n_fast; ++ri) {
            const auto& [exact_d, id] = results[ri];
            if (static_cast<size_t>(id) * Draw + Draw > raw_flat_.size()) [[unlikely]] continue;
            final_results.push_back({id, exact_d, exact_d});
        }
        bool all_valid = (final_results.size() == out_n_fast);
        for (size_t i = 0; all_valid && i < final_results.size(); ++i)
            for (size_t j = i + 1; j < final_results.size(); ++j)
                if (final_results[i].id == final_results[j].id) { all_valid = false; break; }
        if (all_valid) [[likely]] {
            if (!is_inner_product_)
                for (auto& r : final_results) r.distance = std::sqrt(std::max(0.f, r.distance));
            if (!id_to_external_.empty())
                for (auto& r : final_results)
                    if (r.id < id_to_external_.size()) r.id = id_to_external_[r.id];
            AF_ADD(rerank);
#ifdef AF_PROFILE
            ++g_profiler.n;
#endif
            ctx.stats.exact_rerank = g_exact_n - exact_n0 - ctx.stats.exact_trav;
            if (flat_ids && flat_dists) {
                const int got = static_cast<int>(final_results.size());
                for (int i = 0; i < got && i < k_out; ++i) {
                    flat_ids[i]   = final_results[i].id;
                    flat_dists[i] = final_results[i].distance;
                }
                for (int i = got; i < k_out; ++i) {
                    flat_ids[i]   = UINT32_MAX;
                    flat_dists[i] = std::numeric_limits<float>::max();
                }
            }
            return;
        }
        final_results.clear();
    }
    final_results.reserve(results.size());
    {
        const int nr = static_cast<int>(results.size());
        if (((use_fp16_beam && !pdsq8_active) && rerank_factor <= 1) || implicit_active) {
            // Distances in results[] are already exact fp16 L2²:
            //  - fp16 batch beam: seeds + neighbors inserted with exact fp16 during the beam.
            //  - implicit rerank (SQ4/SQ8): visited nodes + unexpanded tail + expansion candidates
            //    were all scored exact fp16 above ⇒ the end gather rerank is REMOVED (this branch).
            // Non-batch path (d_eff < 128): results[] holds RoutingPQ coarse distances
            // which may be negative (inner-product based); recompute fp16 L2² here.
            for (int ri = 0; ri < nr; ++ri) {
                auto& [approx_d, id] = results[ri];
                if (static_cast<size_t>(id) * Draw + Draw > raw_flat_.size()) continue;
                if (graph_->isTombstone(static_cast<uint32_t>(id))) continue;
                float exact_d;
                if (use_batch) {
                    exact_d = approx_d;  // already fp16 L2² (or -IP) from beam loop / implicit visit
                } else {
                    exact_d = eval_fp16_1x(q_ptr,
                                           raw_flat_.data() + static_cast<size_t>(id) * Draw,
                                           Draw);
                }
                final_results.push_back({id, exact_d, approx_d});
            }
        } else {
            AF_CNT(gather, (double)nr);   // B3 Phase 2: gather-rerank candidate count (implicit skips this branch)
            static const int env_prog_rerank = []() -> int {
                const char* s = getenv("AF_PROG_RERANK");
                return s ? atoi(s) : 0;
            }();
            const float feef_rr = params.fp16_early_exit_factor;
            const bool use_feef_rerank = (feef_rr >= 0.0f) && !is_inner_product_ && !raw_flat_.empty() &&
                                         !use_fp16_beam && (use_sq4_beam || use_sq8_beam || use_sq2_beam);
            const bool use_prog_rerank = (env_prog_rerank != 0) && !is_angular_ && !is_inner_product_ &&
                                         !raw_flat_.empty() && Draw >= 256 && nr > k_out + 4 &&
                                         !use_fp16_beam && !implicit_active;
            if ((use_feef_rerank || use_prog_rerank) && nr > 1) {
                // Sort by approx distance ascending so the closest candidates establish a tight top-k threshold early.
                std::sort(results.begin(), results.end());
            }
            const bool rr_has_tomb = graph_->hasTombstones();
            std::priority_queue<float> feef_heap;
            float feef_kth = std::numeric_limits<float>::max();
            if (use_prog_rerank) {
                ensureRawVarSorted();
                const uint16_t* rr_base = raw_flat_.data();
                const float* rr_q = q_ptr;
                if (!raw_vflat_.empty() && raw_vflat_.size() == raw_flat_.size() &&
                    static_cast<int>(raw_vperm_.size()) == Draw) {
                    ctx.q_vperm.resize(static_cast<size_t>(Draw));
                    for (int d = 0; d < Draw; ++d) ctx.q_vperm[d] = q_ptr[raw_vperm_[d]];
                    rr_base = raw_vflat_.data();
                    rr_q    = ctx.q_vperm.data();
                }
                auto pf_prog = [&](uint32_t pid) __attribute__((always_inline)) {
                    if (static_cast<size_t>(pid) * Draw + Draw <= raw_flat_.size()) {
                        const uint16_t* p = rr_base + static_cast<size_t>(pid) * Draw;
                        __builtin_prefetch(p,      0, 1);
                        __builtin_prefetch(p + 32, 0, 1);
                    }
                };
                for (int pf = 0; pf < std::min(nr, 8); ++pf)
                    pf_prog(static_cast<uint32_t>(results[pf].second));
                for (int ri = 0; ri < nr; ++ri) {
                    if (ri + 8 < nr) pf_prog(static_cast<uint32_t>(results[ri + 8].second));
                    if (use_feef_rerank && (int)feef_heap.size() >= k_out &&
                        results[ri].first > (1.0f + feef_rr) * feef_kth)
                        break;
                    auto& [approx_d, id] = results[ri];
                    if (static_cast<size_t>(id) * Draw + Draw > raw_flat_.size()) continue;
                    if (rr_has_tomb && graph_->isTombstone(static_cast<uint32_t>(id))) continue;
                    const uint16_t* vec = rr_base + static_cast<size_t>(id) * Draw;
                    float d_fp16;
                    if ((int)feef_heap.size() < k_out) {
                        d_fp16 = l2_sq_f32_fp16(rr_q, vec, Draw);
                        final_results.push_back({id, d_fp16, approx_d});
                        feef_heap.push(d_fp16);
                        if ((int)feef_heap.size() == k_out) feef_kth = feef_heap.top();
                    } else {
                        d_fp16 = l2_sq_f32_fp16_prog(rr_q, vec, Draw, feef_kth);
                        if (d_fp16 < feef_kth) {
                            final_results.push_back({id, d_fp16, approx_d});
                            feef_heap.pop();
                            feef_heap.push(d_fp16);
                            feef_kth = feef_heap.top();
                        }
                    }
                }
            } else if (!use_feef_rerank && !q_u8_ok && !is_angular_ && !is_inner_product_ &&
                       Draw >= 512 && nr > k_out && k_out <= 32) {
                rerankRawExactPool(
                    q_ptr, Draw, k_out, results,
                    ctx.q_u8.data(), q_u8_ok, q_u8_nsq, q_u8_sum128, q_u8_dpad_eff,
                    final_results);
            } else {
            // 8-way batch rerank: amortise query loads across 8 DB vectors per iteration.
            constexpr int RERANK_PF = 8;
            const size_t rr_bytes = q_u8_ok ? static_cast<size_t>(q_u8_dpad_eff) : static_cast<size_t>(Draw) * 2;
            auto pf_raw_rr = [&](uint32_t pid) __attribute__((always_inline)) {
                if (q_u8_ok) {
                    if (static_cast<size_t>(pid) < N) {
                        const uint8_t* p = reinterpret_cast<const uint8_t*>(
                            raw_s8_.data() + static_cast<size_t>(pid) * raw_u8_dpad_);
                        const int ncl = std::min(16, static_cast<int>((rr_bytes + 63) / 64));
                        for (int cl = 0; cl < ncl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                    }
                    return;
                }
                if (static_cast<size_t>(pid) * Draw + Draw <= raw_flat_.size()) {
                    const uint8_t* p = reinterpret_cast<const uint8_t*>(raw_flat_.data() + static_cast<size_t>(pid) * Draw);
                    const int ncl = std::min(16, static_cast<int>((((uintptr_t)p & 63) + rr_bytes + 63) / 64));
                    for (int cl = 0; cl < ncl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                }
            };
            {
                const int init_pf = std::min(nr, 16);
                for (int pf = 0; pf < init_pf; ++pf)
                    pf_raw_rr(static_cast<uint32_t>(results[pf].second));
            }
            int ri = 0;
            for (; ri + 8 <= nr; ri += 8) {
                // feef early-exit: if the approx distance of the next batch start already
                // exceeds (1+feef_rr)*threshold, all remaining candidates are likely worse.
                if (use_feef_rerank && results[ri].first > (1.0f + feef_rr) * feef_kth &&
                    (int)feef_heap.size() >= k_out)
                    goto feef_rerank_done;
                // Prefetch 8 vectors ahead (covers the next batch + lookahead).
                for (int pf = 0; pf < 8; ++pf) {
                    int pi = ri + 8 + pf + RERANK_PF;
                    if (pi < nr) pf_raw_rr(static_cast<uint32_t>(results[pi].second));
                }
                // Collect 8 valid vectors; fall back to scalar for out-of-bounds/tombstone.
                bool valid[8];
                uint32_t ids_b[8];
                for (int b = 0; b < 8; ++b) {
                    uint32_t id_b = static_cast<uint32_t>(results[ri + b].second);
                    valid[b] = (static_cast<size_t>(id_b) * Draw + Draw <= raw_flat_.size()) &&
                               (!rr_has_tomb || !graph_->isTombstone(id_b));
                    ids_b[b] = id_b;
                }
                if (valid[0] && valid[1] && valid[2] && valid[3] &&
                    valid[4] && valid[5] && valid[6] && valid[7]) {
                    float batch_out[8];
                    eval_raw_8x(ids_b, batch_out);
                    for (int b = 0; b < 8; ++b) {
                        auto& [approx_d_b, id_b] = results[ri + b];
                        final_results.push_back({id_b, batch_out[b], approx_d_b});
                        if (use_feef_rerank) {
                            if ((int)feef_heap.size() < k_out) {
                                feef_heap.push(batch_out[b]);
                                if ((int)feef_heap.size() == k_out) feef_kth = feef_heap.top();
                            } else if (batch_out[b] < feef_kth) {
                                feef_heap.pop(); feef_heap.push(batch_out[b]);
                                feef_kth = feef_heap.top();
                            }
                        }
                    }
                } else {
                    for (int b = 0; b < 8; ++b) {
                        auto& [approx_d_b, id_b] = results[ri + b];
                        if (!valid[b]) continue;
                        float d_fp16 = eval_raw_1x(ids_b[b]);
                        final_results.push_back({id_b, d_fp16, approx_d_b});
                        if (use_feef_rerank) {
                            if ((int)feef_heap.size() < k_out) {
                                feef_heap.push(d_fp16);
                                if ((int)feef_heap.size() == k_out) feef_kth = feef_heap.top();
                            } else if (d_fp16 < feef_kth) {
                                feef_heap.pop(); feef_heap.push(d_fp16);
                                feef_kth = feef_heap.top();
                            }
                        }
                    }
                }
            }
            for (; ri + 4 <= nr; ri += 4) {
                if (use_feef_rerank && (int)feef_heap.size() >= k_out &&
                    results[ri].first > (1.0f + feef_rr) * feef_kth)
                    goto feef_rerank_done;
                // Prefetch 8 vectors ahead (covers the next batch + lookahead).
                for (int pf = 0; pf < 4; ++pf) {
                    int pi = ri + 4 + pf + RERANK_PF;
                    if (pi < nr) pf_raw_rr(static_cast<uint32_t>(results[pi].second));
                }
                // Collect 4 valid vectors; fall back to scalar for out-of-bounds/tombstone.
                bool valid[4];
                uint32_t ids_b[4];
                for (int b = 0; b < 4; ++b) {
                    uint32_t id_b = static_cast<uint32_t>(results[ri + b].second);
                    valid[b] = (static_cast<size_t>(id_b) * Draw + Draw <= raw_flat_.size()) &&
                               !graph_->isTombstone(id_b);
                    ids_b[b] = id_b;
                }
                if (valid[0] && valid[1] && valid[2] && valid[3]) {
                    float batch_out[4];
                    eval_raw_4x(ids_b, batch_out);
                    for (int b = 0; b < 4; ++b) {
                        auto& [approx_d_b, id_b] = results[ri + b];
                        final_results.push_back({id_b, batch_out[b], approx_d_b});
                        if (use_feef_rerank) {
                            if ((int)feef_heap.size() < k_out) {
                                feef_heap.push(batch_out[b]);
                                if ((int)feef_heap.size() == k_out) feef_kth = feef_heap.top();
                            } else if (batch_out[b] < feef_kth) {
                                feef_heap.pop(); feef_heap.push(batch_out[b]);
                                feef_kth = feef_heap.top();
                            }
                        }
                    }
                } else {
                    for (int b = 0; b < 4; ++b) {
                        auto& [approx_d_b, id_b] = results[ri + b];
                        if (!valid[b]) continue;
                        float d_fp16 = eval_raw_1x(ids_b[b]);
                        final_results.push_back({id_b, d_fp16, approx_d_b});
                        if (use_feef_rerank) {
                            if ((int)feef_heap.size() < k_out) {
                                feef_heap.push(d_fp16);
                                if ((int)feef_heap.size() == k_out) feef_kth = feef_heap.top();
                            } else if (d_fp16 < feef_kth) {
                                feef_heap.pop(); feef_heap.push(d_fp16);
                                feef_kth = feef_heap.top();
                            }
                        }
                    }
                }
            }
            // Scalar tail for remainder (< 4 items).
            for (; ri < nr; ++ri) {
                if (use_feef_rerank && (int)feef_heap.size() >= k_out &&
                    results[ri].first > (1.0f + feef_rr) * feef_kth)
                    goto feef_rerank_done;
                auto& [approx_d, id] = results[ri];
                if (static_cast<size_t>(id) * Draw + Draw > raw_flat_.size()) continue;
                if (graph_->isTombstone(static_cast<uint32_t>(id))) continue;
                float d_fp16 = eval_raw_1x(static_cast<uint32_t>(id));
                final_results.push_back({id, d_fp16, approx_d});
                if (use_feef_rerank) {
                    if ((int)feef_heap.size() < k_out) {
                        feef_heap.push(d_fp16);
                        if ((int)feef_heap.size() == k_out) feef_kth = feef_heap.top();
                    } else if (d_fp16 < feef_kth) {
                        feef_heap.pop(); feef_heap.push(d_fp16);
                        feef_kth = feef_heap.top();
                    }
                }
            }
            feef_rerank_done:;
            }
        }
    }
    size_t out_n = std::min(static_cast<size_t>(k_out), final_results.size());
    auto dist_cmp = [](const SearchResult& a, const SearchResult& b) {
        return a.distance < b.distance;
    };
    std::partial_sort(final_results.begin(), final_results.begin() + out_n,
        final_results.end(), dist_cmp);
    // T-m13-dup: ensure unique IDs in top-k output with zero overhead on the duplicate-free fast path.
    bool need_dedup = (out_n > 64);
    for (size_t i = 0; !need_dedup && i < out_n; ++i) {
        for (size_t j = i + 1; j < out_n; ++j) {
            if (final_results[i].id == final_results[j].id) {
                need_dedup = true;
                break;
            }
        }
    }
    if (need_dedup) [[unlikely]] {
        std::sort(final_results.begin(), final_results.end(),
            [](const SearchResult& a, const SearchResult& b) {
                return a.id < b.id || (a.id == b.id && a.distance < b.distance);
            });
        size_t w = 0;
        for (size_t i = 0; i < final_results.size(); ++i) {
            if (w == 0 || final_results[i].id != final_results[w - 1].id)
                final_results[w++] = final_results[i];
        }
        final_results.resize(w);
        out_n = std::min(static_cast<size_t>(k_out), final_results.size());
        std::partial_sort(final_results.begin(), final_results.begin() + out_n,
            final_results.end(), dist_cmp);
    }
    final_results.resize(out_n);
    if (!is_inner_product_)
        for (auto& r : final_results) r.distance = std::sqrt(std::max(0.f, r.distance));
    // --- Phase 10: ID remapping ---
    // If reorderForLocality() was called, translate permuted internal IDs back
    // to the original user-visible external IDs stored in id_to_external_.
    if (!id_to_external_.empty())
        for (auto& r : final_results)
            if (r.id < id_to_external_.size()) r.id = id_to_external_[r.id];

    AF_ADD(rerank);
#ifdef AF_PROFILE
    ++g_profiler.n;
#endif
    ctx.stats.exact_rerank = g_exact_n - exact_n0 - ctx.stats.exact_trav;
    if (flat_ids && flat_dists) {
        const int got = static_cast<int>(final_results.size());
        for (int i = 0; i < got && i < k_out; ++i) {
            flat_ids[i]   = final_results[i].id;
            flat_dists[i] = final_results[i].distance;
        }
        for (int i = got; i < k_out; ++i) {
            flat_ids[i]   = UINT32_MAX;
            flat_dists[i] = std::numeric_limits<float>::max();
        }
    }
}

void ArcFlareIndex::rerankRawExactPool(
    const float* q_ptr, int Draw, int k_out,
    std::vector<std::pair<float, uint32_t>>& results,
    const uint8_t* q_u8, bool q_u8_ok, int32_t q_u8_nsq,
    int32_t q_u8_sum128, int u8_dpad_eff,
    std::vector<SearchResult>& final_results) const
{
    const size_t N = graph_->size();
    const bool has_tomb = graph_->hasTombstones();
    const int nr = static_cast<int>(results.size());
    final_results.reserve(static_cast<size_t>(nr));

    static const int env_fp16_ee = []() -> int {
        const char* s = std::getenv("AF_RERANK_FP16_EE");
        return s ? std::atoi(s) : 1;
    }();

    auto eval_raw_1x = [&](uint32_t id) __attribute__((always_inline)) -> float {
        if (q_u8_ok) {
            const int8_t* p = raw_s8_.data() + static_cast<size_t>(id) * raw_u8_dpad_;
            return (u8_dpad_eff >= 256)
                ? l2_sq_u8_s8<true>(q_u8, q_u8_nsq, q_u8_sum128, p, raw_u8_nsq_[id], u8_dpad_eff)
                : l2_sq_u8_s8<false>(q_u8, q_u8_nsq, q_u8_sum128, p, raw_u8_nsq_[id], u8_dpad_eff);
        }
        const uint16_t* vp = raw_flat_.data() + static_cast<size_t>(id) * Draw;
        if (is_inner_product_) [[unlikely]] return -ip_f32_fp16(q_ptr, vp, Draw);
        if (is_angular_) return std::max(0.0f, 2.0f - 2.0f * ip_f32_fp16(q_ptr, vp, Draw));
        return l2_sq_f32_fp16(q_ptr, vp, Draw);
    };
    auto eval_raw_4x = [&](const uint32_t ids[4], float out[4]) __attribute__((always_inline)) {
        if (q_u8_ok) {
            const int32_t nsq4[4] = {raw_u8_nsq_[ids[0]], raw_u8_nsq_[ids[1]],
                                     raw_u8_nsq_[ids[2]], raw_u8_nsq_[ids[3]]};
            const int8_t* p0 = raw_s8_.data() + static_cast<size_t>(ids[0]) * raw_u8_dpad_;
            const int8_t* p1 = raw_s8_.data() + static_cast<size_t>(ids[1]) * raw_u8_dpad_;
            const int8_t* p2 = raw_s8_.data() + static_cast<size_t>(ids[2]) * raw_u8_dpad_;
            const int8_t* p3 = raw_s8_.data() + static_cast<size_t>(ids[3]) * raw_u8_dpad_;
            if (u8_dpad_eff >= 256)
                l2_sq_u8_s8_4x<true>(q_u8, q_u8_nsq, q_u8_sum128, p0, p1, p2, p3, nsq4, u8_dpad_eff, out);
            else
                l2_sq_u8_s8_4x<false>(q_u8, q_u8_nsq, q_u8_sum128, p0, p1, p2, p3, nsq4, u8_dpad_eff, out);
            return;
        }
        const uint16_t* v0 = raw_flat_.data() + static_cast<size_t>(ids[0]) * Draw;
        const uint16_t* v1 = raw_flat_.data() + static_cast<size_t>(ids[1]) * Draw;
        const uint16_t* v2 = raw_flat_.data() + static_cast<size_t>(ids[2]) * Draw;
        const uint16_t* v3 = raw_flat_.data() + static_cast<size_t>(ids[3]) * Draw;
        if (is_inner_product_) [[unlikely]] {
            ip_f32_fp16_4x(q_ptr, v0, v1, v2, v3, Draw, out);
            for (int i = 0; i < 4; ++i) out[i] = -out[i];
        } else if (is_angular_) {
            ip_f32_fp16_4x(q_ptr, v0, v1, v2, v3, Draw, out);
            for (int i = 0; i < 4; ++i) out[i] = std::max(0.0f, 2.0f - 2.0f * out[i]);
        } else {
            l2_sq_f32_fp16_4x(q_ptr, v0, v1, v2, v3, Draw, out);
        }
    };
    auto eval_raw_8x = [&](const uint32_t ids[8], float out[8]) __attribute__((always_inline)) {
        if (q_u8_ok) {
            const int8_t* ptrs[8] = {
                raw_s8_.data() + static_cast<size_t>(ids[0]) * raw_u8_dpad_,
                raw_s8_.data() + static_cast<size_t>(ids[1]) * raw_u8_dpad_,
                raw_s8_.data() + static_cast<size_t>(ids[2]) * raw_u8_dpad_,
                raw_s8_.data() + static_cast<size_t>(ids[3]) * raw_u8_dpad_,
                raw_s8_.data() + static_cast<size_t>(ids[4]) * raw_u8_dpad_,
                raw_s8_.data() + static_cast<size_t>(ids[5]) * raw_u8_dpad_,
                raw_s8_.data() + static_cast<size_t>(ids[6]) * raw_u8_dpad_,
                raw_s8_.data() + static_cast<size_t>(ids[7]) * raw_u8_dpad_
            };
            const int32_t nsq8[8] = {
                raw_u8_nsq_[ids[0]], raw_u8_nsq_[ids[1]], raw_u8_nsq_[ids[2]], raw_u8_nsq_[ids[3]],
                raw_u8_nsq_[ids[4]], raw_u8_nsq_[ids[5]], raw_u8_nsq_[ids[6]], raw_u8_nsq_[ids[7]]
            };
            if (u8_dpad_eff >= 256)
                l2_sq_u8_s8_8x<true>(q_u8, q_u8_nsq, q_u8_sum128, ptrs, nsq8, u8_dpad_eff, out);
            else
                l2_sq_u8_s8_8x<false>(q_u8, q_u8_nsq, q_u8_sum128, ptrs, nsq8, u8_dpad_eff, out);
            return;
        }
        const uint16_t* v0 = raw_flat_.data() + static_cast<size_t>(ids[0]) * Draw;
        const uint16_t* v1 = raw_flat_.data() + static_cast<size_t>(ids[1]) * Draw;
        const uint16_t* v2 = raw_flat_.data() + static_cast<size_t>(ids[2]) * Draw;
        const uint16_t* v3 = raw_flat_.data() + static_cast<size_t>(ids[3]) * Draw;
        const uint16_t* v4 = raw_flat_.data() + static_cast<size_t>(ids[4]) * Draw;
        const uint16_t* v5 = raw_flat_.data() + static_cast<size_t>(ids[5]) * Draw;
        const uint16_t* v6 = raw_flat_.data() + static_cast<size_t>(ids[6]) * Draw;
        const uint16_t* v7 = raw_flat_.data() + static_cast<size_t>(ids[7]) * Draw;
        if (is_inner_product_) [[unlikely]] {
            ip_f32_fp16_8x(q_ptr, v0, v1, v2, v3, v4, v5, v6, v7, Draw, out);
            for (int i = 0; i < 8; ++i) out[i] = -out[i];
        } else if (is_angular_) {
            ip_f32_fp16_8x(q_ptr, v0, v1, v2, v3, v4, v5, v6, v7, Draw, out);
            for (int i = 0; i < 8; ++i) out[i] = std::max(0.0f, 2.0f - 2.0f * out[i]);
        } else {
            l2_sq_f32_fp16_8x(q_ptr, v0, v1, v2, v3, v4, v5, v6, v7, Draw, out);
        }
    };

    const bool use_fp16_ee = (env_fp16_ee != 0) && !q_u8_ok && !is_angular_ &&
                             !is_inner_product_ && Draw >= 512 &&
                             nr > k_out && k_out > 0 && k_out <= 32;

    if (use_fp16_ee) {
        std::nth_element(results.begin(), results.begin() + k_out, results.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
        float top_d[32];
        uint32_t top_id[32];
        int top_n = 0;
        int max_idx = 0;
        float tau = std::numeric_limits<float>::max();
        auto update_topk = [&](uint32_t id, float d) __attribute__((always_inline)) {
            if (top_n < k_out) {
                for (int t = 0; t < top_n; ++t) {
                    if (top_id[t] == id) return;
                }
                top_id[top_n] = id;
                top_d[top_n] = d;
                ++top_n;
                if (top_n == k_out) {
                    int mi = 0;
                    float mx = top_d[0];
                    for (int t = 1; t < k_out; ++t) {
                        if (top_d[t] > mx) { mx = top_d[t]; mi = t; }
                    }
                    max_idx = mi;
                    tau = mx;
                }
            } else if (d < tau) {
                for (int t = 0; t < k_out; ++t) {
                    if (top_id[t] == id) return;
                }
                top_id[max_idx] = id;
                top_d[max_idx] = d;
                int mi = 0;
                float mx = top_d[0];
                for (int t = 1; t < k_out; ++t) {
                    if (top_d[t] > mx) { mx = top_d[t]; mi = t; }
                }
                max_idx = mi;
                tau = mx;
            }
        };
        auto pf_full_k = [&](uint32_t pid) __attribute__((always_inline)) {
            if (q_u8_ok) {
                if (static_cast<size_t>(pid) < N) {
                    const uint8_t* p = reinterpret_cast<const uint8_t*>(
                        raw_s8_.data() + static_cast<size_t>(pid) * raw_u8_dpad_);
                    const int ncl = std::min(16, (u8_dpad_eff + 63) / 64);
                    for (int cl = 0; cl < ncl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                }
            } else if (static_cast<size_t>(pid) * Draw + Draw <= raw_flat_.size()) {
                const uint8_t* p = reinterpret_cast<const uint8_t*>(raw_flat_.data() + static_cast<size_t>(pid) * Draw);
                const int ncl = std::min(16, static_cast<int>((((uintptr_t)p & 63) + static_cast<size_t>(Draw) * 2 + 63) / 64));
                for (int cl = 0; cl < ncl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
            }
        };
        for (int i = 0; i < k_out; ++i)
            pf_full_k(static_cast<uint32_t>(results[i].second));
        int ri = 0;
        while (ri < nr && (ri < k_out || top_n < k_out)) {
            if (ri + 8 <= nr && (ri + 8 <= k_out || top_n + 8 <= k_out)) {
                bool valid[8];
                uint32_t ids_b[8];
                for (int b = 0; b < 8; ++b) {
                    const uint32_t id_b = static_cast<uint32_t>(results[ri + b].second);
                    valid[b] = (static_cast<size_t>(id_b) * Draw + Draw <= raw_flat_.size()) &&
                               (!has_tomb || !graph_->isTombstone(id_b));
                    ids_b[b] = id_b;
                }
                if (valid[0] && valid[1] && valid[2] && valid[3] &&
                    valid[4] && valid[5] && valid[6] && valid[7]) {
                    float batch_out[8];
                    eval_raw_8x(ids_b, batch_out);
                    for (int b = 0; b < 8; ++b) {
                        final_results.push_back({ids_b[b], batch_out[b], results[ri + b].first});
                        update_topk(ids_b[b], batch_out[b]);
                    }
                    ri += 8;
                    continue;
                }
            }
            const auto& [approx_d, id] = results[ri];
            if (static_cast<size_t>(id) * Draw + Draw <= raw_flat_.size() &&
                (!has_tomb || !graph_->isTombstone(id))) {
                const float d_ex = eval_raw_1x(id);
                final_results.push_back({id, d_ex, approx_d});
                update_topk(id, d_ex);
            }
            ++ri;
        }
        if (use_fp16_ee && top_n == k_out) {
            const int pf_cls = std::min(8, (Draw * 2 + 63) / 64);
            auto pf_fp16_pre = [&](uint32_t pid) __attribute__((always_inline)) {
                if (static_cast<size_t>(pid) * Draw + Draw <= raw_flat_.size()) {
                    const uint8_t* p = reinterpret_cast<const uint8_t*>(raw_flat_.data() + static_cast<size_t>(pid) * Draw);
                    for (int cl = 0; cl < pf_cls; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                }
            };
            for (int pf = 0; pf < 6 && ri + pf < nr; ++pf)
                pf_fp16_pre(static_cast<uint32_t>(results[ri + pf].second));
            for (; ri < nr; ++ri) {
                if (ri + 6 < nr) pf_fp16_pre(static_cast<uint32_t>(results[ri + 6].second));
                const uint32_t id = static_cast<uint32_t>(results[ri].second);
                if (static_cast<size_t>(id) * Draw + Draw > raw_flat_.size()) continue;
                if (has_tomb && graph_->isTombstone(id)) continue;
                const uint16_t* vp = raw_flat_.data() + static_cast<size_t>(id) * Draw;
                const float d_ee = l2_sq_f32_fp16_early_exit(q_ptr, vp, Draw, tau);
                if (d_ee < std::numeric_limits<float>::max()) {
                    final_results.push_back({id, d_ee, results[ri].first});
                    update_topk(id, d_ee);
                }
            }
            return;
        }
    }

    constexpr int RERANK_PF = 8;
    const size_t rr_bytes = q_u8_ok ? static_cast<size_t>(u8_dpad_eff) : static_cast<size_t>(Draw) * 2;
    auto pf_raw_rr = [&](uint32_t pid) __attribute__((always_inline)) {
        if (q_u8_ok) {
            if (static_cast<size_t>(pid) < N) {
                const uint8_t* p = reinterpret_cast<const uint8_t*>(
                    raw_s8_.data() + static_cast<size_t>(pid) * raw_u8_dpad_);
                const int ncl = std::min(16, static_cast<int>((rr_bytes + 63) / 64));
                for (int cl = 0; cl < ncl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
            }
            return;
        }
        if (static_cast<size_t>(pid) * Draw + Draw <= raw_flat_.size()) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(raw_flat_.data() + static_cast<size_t>(pid) * Draw);
            const int ncl = std::min(16, static_cast<int>((((uintptr_t)p & 63) + rr_bytes + 63) / 64));
            for (int cl = 0; cl < ncl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
        }
    };
    for (int pf = 0; pf < std::min(nr, 16); ++pf)
        pf_raw_rr(static_cast<uint32_t>(results[pf].second));
    int ri = 0;
    for (; ri + 8 <= nr; ri += 8) {
        for (int pf = 0; pf < 8; ++pf) {
            const int pi = ri + 8 + pf + RERANK_PF;
            if (pi < nr) pf_raw_rr(static_cast<uint32_t>(results[pi].second));
        }
        bool valid[8];
        uint32_t ids_b[8];
        for (int b = 0; b < 8; ++b) {
            const uint32_t id_b = static_cast<uint32_t>(results[ri + b].second);
            valid[b] = (static_cast<size_t>(id_b) * Draw + Draw <= raw_flat_.size()) &&
                       (!has_tomb || !graph_->isTombstone(id_b));
            ids_b[b] = id_b;
        }
        if (valid[0] && valid[1] && valid[2] && valid[3] &&
            valid[4] && valid[5] && valid[6] && valid[7]) {
            float batch_out[8];
            eval_raw_8x(ids_b, batch_out);
            for (int b = 0; b < 8; ++b)
                final_results.push_back({ids_b[b], batch_out[b], results[ri + b].first});
        } else {
            for (int b = 0; b < 8; ++b) {
                if (!valid[b]) continue;
                final_results.push_back({ids_b[b], eval_raw_1x(ids_b[b]), results[ri + b].first});
            }
        }
    }
    for (; ri + 4 <= nr; ri += 4) {
        for (int pf = 0; pf < 4; ++pf) {
            const int pi = ri + 4 + pf + RERANK_PF;
            if (pi < nr) pf_raw_rr(static_cast<uint32_t>(results[pi].second));
        }
        bool valid[4];
        uint32_t ids_b[4];
        for (int b = 0; b < 4; ++b) {
            const uint32_t id_b = static_cast<uint32_t>(results[ri + b].second);
            valid[b] = (static_cast<size_t>(id_b) * Draw + Draw <= raw_flat_.size()) &&
                       (!has_tomb || !graph_->isTombstone(id_b));
            ids_b[b] = id_b;
        }
        if (valid[0] && valid[1] && valid[2] && valid[3]) {
            float batch_out[4];
            eval_raw_4x(ids_b, batch_out);
            for (int b = 0; b < 4; ++b)
                final_results.push_back({ids_b[b], batch_out[b], results[ri + b].first});
        } else {
            for (int b = 0; b < 4; ++b) {
                if (!valid[b]) continue;
                final_results.push_back({ids_b[b], eval_raw_1x(ids_b[b]), results[ri + b].first});
            }
        }
    }
    for (; ri < nr; ++ri) {
        const auto& [approx_d, id] = results[ri];
        if (static_cast<size_t>(id) * Draw + Draw > raw_flat_.size()) continue;
        if (has_tomb && graph_->isTombstone(id)) continue;
        final_results.push_back({id, eval_raw_1x(id), approx_d});
    }
}

void ArcFlareIndex::finalizeInterleavedSlot(
    const float* q_ptr, int Draw,
    const SearchParameters& params,
    SearchContext& ctx,
    bool use_fp16_beam,
    bool q_u8_ok, int32_t q_u8_nsq, int32_t q_u8_sum128,
    uint32_t* flat_ids, float* flat_dists,
    int q_u8_dpad_eff) const
{
    const int u8_dpad_eff = (q_u8_dpad_eff >= 0 && q_u8_dpad_eff <= raw_u8_dpad_)
        ? q_u8_dpad_eff : raw_u8_dpad_;
    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? k_out * rerank_factor : k_out;
    const int refine_mult_env = params.refine_mult;
    const int rerank_n_env = params.rerank_n;

    auto& results = ctx.results;
    for (int i = ctx.lp.cur_; i < ctx.lp.size_; ++i) {
        if (!BeamPool::checked(ctx.lp.data_[i].id)) {
            results.push_back({ctx.lp.data_[i].dist, BeamPool::rawid(ctx.lp.data_[i].id)});
        }
    }

    size_t refine_n;
    if (rerank_n_env > 0) {
        refine_n = static_cast<size_t>(rerank_n_env);
    } else if (use_fp16_beam) {
        refine_n = std::max<size_t>(20, static_cast<size_t>(k_out) * 2);
    } else if (refine_mult_env == 0) {
        refine_n = results.size();
    } else {
        refine_n = std::max<size_t>(
            std::max<size_t>(static_cast<size_t>(k_beam) * static_cast<size_t>(refine_mult_env), size_t(64)),
            static_cast<size_t>(k_out) * static_cast<size_t>(rerank_factor > 0 ? rerank_factor : 1));
    }

    if (results.size() > refine_n) {
        std::nth_element(results.begin(), results.begin() + refine_n, results.end());
        results.resize(refine_n);
    }

    auto& final_results = ctx.final_results;
    final_results.clear();
    if (!raw_flat_.empty()) {
        rerankRawExactPool(
            q_ptr, Draw, k_out, results,
            ctx.q_u8.data(), q_u8_ok, q_u8_nsq, q_u8_sum128, u8_dpad_eff,
            final_results);
    } else {
        for (const auto& [d, id] : results)
            final_results.push_back({id, d, d});
    }

    size_t out_n = std::min(static_cast<size_t>(k_out), final_results.size());
    auto dist_cmp = [](const SearchResult& a, const SearchResult& b) {
        return a.distance < b.distance;
    };
    std::partial_sort(final_results.begin(), final_results.begin() + out_n,
        final_results.end(), dist_cmp);
    bool need_dedup = (out_n > 64);
    for (size_t i = 0; !need_dedup && i < out_n; ++i) {
        for (size_t j = i + 1; j < out_n; ++j) {
            if (final_results[i].id == final_results[j].id) { need_dedup = true; break; }
        }
    }
    if (need_dedup) [[unlikely]] {
        std::sort(final_results.begin(), final_results.end(),
            [](const SearchResult& a, const SearchResult& b) {
                return a.id < b.id || (a.id == b.id && a.distance < b.distance);
            });
        size_t w = 0;
        for (size_t i = 0; i < final_results.size(); ++i) {
            if (w == 0 || final_results[i].id != final_results[w - 1].id)
                final_results[w++] = final_results[i];
        }
        final_results.resize(w);
        out_n = std::min(static_cast<size_t>(k_out), final_results.size());
        std::partial_sort(final_results.begin(), final_results.begin() + out_n,
            final_results.end(), dist_cmp);
    }
    final_results.resize(out_n);
    for (auto& r : final_results) r.distance = std::sqrt(std::max(0.f, r.distance));
    if (!id_to_external_.empty())
        for (auto& r : final_results)
            if (r.id < id_to_external_.size()) r.id = id_to_external_[r.id];

    if (flat_ids && flat_dists) {
        const int got = static_cast<int>(final_results.size());
        for (int i = 0; i < got && i < k_out; ++i) {
            flat_ids[i]   = final_results[i].id;
            flat_dists[i] = final_results[i].distance;
        }
        for (int i = got; i < k_out; ++i) {
            flat_ids[i]   = UINT32_MAX;
            flat_dists[i] = std::numeric_limits<float>::max();
        }
    }
}

template <int G, int STRIDE, bool COLOC, bool IP_MODE>
void ArcFlareIndex::runBatchSq4uInterleaved(
    const float* queries, int nq, int dim,
    const SearchParameters& params, int nt,
    uint32_t* out_ids, float* out_dists,
    bool can_preproj_sq4u) const
{
    const size_t N = graph_->size();
    const int Draw = prop_.dimension;
    const int D = (d_eff_ > 0) ? d_eff_ : Draw;
    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? k_out * rerank_factor : k_out;
    const int lp_ef = std::max(k_out, (params.ef > 0) ? params.ef : std::max(k_beam * 16, 128));
    const int NO_IMPROVE_LIMIT = (params.crinn_no_improve_limit > 0)
        ? params.crinn_no_improve_limit
        : std::max(1, lp_ef * 2 / 3);
    const float term_eps = params.term_eps;
    const float term_coeff = 1.0f + term_eps;
    const bool use_packed = graph_->hasPackedNodes();
    const bool raw_u8_ready = !is_angular_ && !raw_flat_.empty() && has_raw_u8_ &&
                              raw_u8_dpad_ >= Draw && raw_u8_nsq_.size() >= N &&
                              raw_s8_.size() >= N * static_cast<size_t>(raw_u8_dpad_);
    const bool sq4u_proj_active = has_sq4u_proj_ && sq4u_dim_ > 0 &&
                                  sq4u_proj_mat_.size() == static_cast<size_t>(sq4u_dim_) * Draw;
    const int udim = sq4u_proj_active ? sq4u_dim_ : D;
    const uint8_t* const sq4u_base = sq4u_rec_.data();
    const uint8_t* const coloc_base = sq4u_nbr_blocks_.data();
    constexpr int rec_cl = (STRIDE + 63) / 64;
    const int eff_pfah = (params.sq4_pfah > 0 || prefetch_tune_.active)
        ? af_resolve_pfah(params.sq4_pfah, prefetch_tune_.sq4_pfah, prefetch_tune_.active, 32)
        : std::max(4, 32 / rec_cl);
    const size_t vis_words = (N + 63) / 64;
    const size_t qpad_dim = std::max<size_t>(
        static_cast<size_t>(D),
        rpq_raw_space_ ? static_cast<size_t>(routingPQM()) * routingPQDSub() : 0u);
    const int sq4u_cl = std::min(4, (STRIDE + 63) / 64);

    static const int env_coloc_sbv = []() -> int {
        const char* s = std::getenv("AF_COLOC_SBV");
        return s ? std::atoi(s) : 1;
    }();
    const bool use_coloc_sbv = COLOC && (env_coloc_sbv != 0);

    constexpr int kTile = 32;
    const int n_tiles = (nq + kTile - 1) / kTile;
    const bool ht_eligible = VisitedHashTable::enabled() && (vis_words >= 32768ULL) && (lp_ef <= 48);
    const size_t ht_cap = (lp_ef <= 24) ? 2048 : 4096;

    struct Slot {
        int qi = 0;
        const float* q_ptr = nullptr;
        uint32_t cur_x = 0;
        int no_improve_cnt = 0;
        float d_k_prev = std::numeric_limits<float>::max();
        int32_t q_sq4u_qq2 = 0;
        float q_ip_bias = 0.f;
        float q_ip_scale = 0.f;
        bool q_u8_ok = false;
        int32_t q_u8_nsq = 0;
        int32_t q_u8_sum128 = 0;
        int q_u8_dpad_eff = 0;
        int unvis_cnt = 0;
        size_t coloc_cnt = 0;
        const uint32_t* coloc_ids = nullptr;
        const uint8_t* coloc_blk = nullptr;
        bool use_ht = false;
        bool active = false;
        uint32_t unvis_ids[256];
        const uint8_t* unvis_ptrs[256];
    };

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        std::array<SearchContext, G> ctxs;
        std::array<Slot, G> sl;
        std::vector<float> preproj_tile;
        if (can_preproj_sq4u)
            preproj_tile.resize(static_cast<size_t>(kTile) * sq4u_dim_);
        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> qu8_tile;
        std::array<uint8_t, kTile> qu8_ok_tile{};
        std::array<int32_t, kTile> qu8_nsq_tile{};
        std::array<int32_t, kTile> qu8_sum128_tile{};
        std::array<int, kTile>     qu8_dpad_tile{};
        const bool prequant_u8 = can_preproj_sq4u && raw_u8_ready &&
                                 (sq4u_proj_cpad_ > 0) && (raw_u8_dpad_ == sq4u_proj_cpad_);
        if (prequant_u8)
            qu8_tile.resize(static_cast<size_t>(kTile) * raw_u8_dpad_);

        auto alive_id = [&](uint32_t id) __attribute__((always_inline)) { return id < N; };

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int ti = 0; ti < n_tiles; ++ti) {
            const int q0 = ti * kTile;
            const int b  = std::min(kTile, nq - q0);
            if (can_preproj_sq4u) {
                sq4uProjectQueryBatch(
                    queries + static_cast<size_t>(q0) * dim, b, dim, preproj_tile.data(),
                    prequant_u8 ? qu8_tile.data() : nullptr,
                    prequant_u8 ? qu8_ok_tile.data() : nullptr,
                    prequant_u8 ? qu8_nsq_tile.data() : nullptr,
                    prequant_u8 ? qu8_sum128_tile.data() : nullptr,
                    prequant_u8 ? qu8_dpad_tile.data() : nullptr);
            }

            int next_bi = 0;
            int active_cnt = 0;

            auto finish_slot = [&](int s) __attribute__((always_inline)) {
                const int qi = sl[s].qi;
                finalizeInterleavedSlot(
                    sl[s].q_ptr, Draw, params, ctxs[s], false,
                    sl[s].q_u8_ok, sl[s].q_u8_nsq, sl[s].q_u8_sum128,
                    out_ids + static_cast<size_t>(qi) * k_out,
                    out_dists + static_cast<size_t>(qi) * k_out,
                    sl[s].q_u8_dpad_eff);
            };

            auto advance_slot = [&](int s) __attribute__((always_inline)) -> bool {
                BeamPool& lp = ctxs[s].lp;
                if (!lp.has_next()) return false;
                const float dx = lp.data_[lp.cur_].dist;
                if (term_eps >= 0.0f && lp.size_ >= k_out) {
                    const float d_k_cur = lp.data_[k_out - 1].dist;
                    if (d_k_cur > 0.0f && dx > term_coeff * d_k_cur) return false;
                }
                const uint32_t x = lp.pop();
                ctxs[s].results.push_back({dx, x});
                if (lp.size_ >= k_out) {
                    const float d_k_cur = lp.data_[k_out - 1].dist;
                    if (d_k_cur < sl[s].d_k_prev - 1e-8f) {
                        sl[s].d_k_prev = d_k_cur;
                        sl[s].no_improve_cnt = 0;
                    } else if (++sl[s].no_improve_cnt >= NO_IMPROVE_LIMIT) {
                        return false;
                    }
                }
                sl[s].cur_x = x;
                if (use_packed) graph_->prefetchPackedNode(x);
                else            graph_->prefetchNeighborsFull(x);
                if constexpr (COLOC) {
                    const uint8_t* xblk = coloc_base + graph_->edgeOffset(x) * static_cast<size_t>(STRIDE);
                    __builtin_prefetch(xblk, 0, 1);
                }
                return true;
            };

            auto init_slot = [&](int s) -> bool {
                while (next_bi < b) {
                    const int bi = next_bi++;
                    const int qi = q0 + bi;
                    SearchContext& ctx = ctxs[s];
                    Slot& st = sl[s];
                    const float* query = queries + static_cast<size_t>(qi) * dim;
                    const float* q_src = query;
                    if (is_angular_) {
                        ctx.q_normalized.assign(query, query + std::min(dim, D));
                        float norm2 = 0.f;
                        for (float v : ctx.q_normalized) norm2 += v * v;
                        if (norm2 > 1e-12f) {
                            const float inv = 1.f / std::sqrt(norm2);
                            for (float& v : ctx.q_normalized) v *= inv;
                        }
                        q_src = ctx.q_normalized.data();
                    }
                    ctx.q_padded.assign(qpad_dim, 0.f);
                    std::copy(q_src, q_src + std::min(dim, D), ctx.q_padded.begin());
                    const float* q_ptr = ctx.q_padded.data();

                    st.qi = qi;
                    st.q_ptr = q_ptr;
                    st.no_improve_cnt = 0;
                    st.d_k_prev = std::numeric_limits<float>::max();
                    st.q_sq4u_qq2 = 0;
                    st.q_ip_bias = 0.f;
                    st.q_ip_scale = 0.f;
                    st.q_u8_ok = false;
                    st.q_u8_nsq = 0;
                    st.q_u8_sum128 = 0;
                    st.q_u8_dpad_eff = raw_u8_dpad_;
                    st.unvis_cnt = 0;
                    st.coloc_cnt = 0;
                    st.use_ht = ht_eligible;

                    if (raw_u8_ready) {
                        ctx.q_u8.resize(static_cast<size_t>(raw_u8_dpad_));
                        if (prequant_u8 && qu8_ok_tile[bi] != 0) {
                            std::memcpy(ctx.q_u8.data(),
                                        qu8_tile.data() + static_cast<size_t>(bi) * raw_u8_dpad_,
                                        static_cast<size_t>(raw_u8_dpad_));
                            st.q_u8_ok = true;
                            st.q_u8_nsq = qu8_nsq_tile[bi];
                            st.q_u8_sum128 = qu8_sum128_tile[bi];
                            st.q_u8_dpad_eff = qu8_dpad_tile[bi];
                        } else {
                            const uint32_t* perm_ptr = (raw_u8_perm_.size() == static_cast<size_t>(Draw))
                                ? raw_u8_perm_.data() : nullptr;
                            st.q_u8_ok = try_quantize_query_u8_exact_perm(
                                q_ptr, Draw, raw_u8_dpad_, perm_ptr, ctx.q_u8.data(),
                                &st.q_u8_nsq, &st.q_u8_sum128, &st.q_u8_dpad_eff);
                        }
                    }

                    const float* q_u = nullptr;
                    if (sq4u_proj_active) {
                        if (can_preproj_sq4u) {
                            q_u = preproj_tile.data() + static_cast<size_t>(bi) * sq4u_dim_;
                        } else {
                            ctx.q_sq4u_proj.resize(static_cast<size_t>(udim));
                            sq4uProjectQuery(q_ptr, ctx.q_sq4u_proj.data(),
                                             st.q_u8_ok ? ctx.q_u8.data() : nullptr,
                                             st.q_u8_ok ? st.q_u8_dpad_eff : -1);
                            q_u = ctx.q_sq4u_proj.data();
                        }
                    } else {
                        ctx.q_rot.resize(static_cast<size_t>(D));
                        srht_->apply(q_ptr, ctx.q_rot.data());
                        q_u = ctx.q_rot.data();
                    }

                    ctx.q_sq4u.resize(static_cast<size_t>(2) * STRIDE + static_cast<size_t>(udim));
                    if constexpr (IP_MODE) {
                        sq4u::prepare_query_ip(q_u, udim, sq4u_lo_.data(), sq4u_step_, STRIDE,
                                               ctx.q_sq4u.data() + static_cast<size_t>(2) * STRIDE,
                                               ctx.q_sq4u.data(), &st.q_ip_bias, &st.q_ip_scale);
                    } else {
                        sq4u::prepare_query(q_u, udim, sq4u_lo_.data(), sq4u_step_, STRIDE,
                                            ctx.q_sq4u.data() + static_cast<size_t>(2) * STRIDE,
                                            ctx.q_sq4u.data(), &st.q_sq4u_qq2);
                    }

                    if (st.use_ht) {
                        ctx.vis_ht.reset(ht_cap);
                    } else {
                        if (ctx.vis.size() != vis_words) {
                            ctx.vis.assign(vis_words, 0ULL);
                        } else {
                            for (uint32_t id : ctx.vis_list) ctx.vis[id >> 6] = 0ULL;
                        }
                        ctx.vis_list.clear();
                        if (ctx.vis_list.capacity() < 16384) ctx.vis_list.reserve(16384);
                    }

                    ctx.results.clear();
                    if (ctx.results.capacity() < static_cast<size_t>(k_beam * 30))
                        ctx.results.reserve(static_cast<size_t>(k_beam * 30));
                    ctx.lp.reset(lp_ef, params.pool_extra);

                    static const int env_upper_dense_b = []() -> int {
                        const char* s = std::getenv("AF_UPPER_DENSE");
                        return s ? std::atoi(s) : -1;
                    }();
                    HnswUpper::DescendResult r;
                    const size_t up_sq4u_bytes = hnsw_upper_.hasDense()
                        ? hnsw_upper_.dense().uid_to_gid.size() * static_cast<size_t>(STRIDE)
                        : 0;
                    if ((env_upper_dense_b == 1 || (env_upper_dense_b < 0 && up_sq4u_bytes > 0 && up_sq4u_bytes <= (1ULL << 20))) &&
                        upper_sq4u_codes_.size() >= up_sq4u_bytes) {
                        const uint8_t* up_base = upper_sq4u_codes_.data();
                        auto pf_sq4u = [&](uint32_t uid) {
                            const uint8_t* p = up_base + static_cast<size_t>(uid) * static_cast<size_t>(STRIDE);
                            for (int cl = 0; cl < sq4u_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                        };
                        auto sq4u_d1 = [&](uint32_t uid) -> float {
                            return IP_MODE
                                ? sq4uDist1IpBase(up_base, uid, ctx.q_sq4u.data(), st.q_ip_bias, st.q_ip_scale)
                                : sq4uDist1Base(up_base, uid, ctx.q_sq4u.data(), st.q_sq4u_qq2);
                        };
                        auto sq4u_dN = [&](const uint32_t* uids, int cnt, float* out) {
                            if constexpr (IP_MODE)
                                sq4uDistNIpBase(up_base, uids, cnt, ctx.q_sq4u.data(), st.q_ip_bias, st.q_ip_scale, out);
                            else
                                sq4uDistNBase(up_base, uids, cnt, ctx.q_sq4u.data(), st.q_sq4u_qq2, out);
                        };
                        r = hnsw_upper_.descendDenseBatch(sq4u_d1, sq4u_dN, pf_sq4u);
                    } else {
                        auto pf_sq4u = [&](uint32_t id) {
                            if (id < N) {
                                const uint8_t* p = sq4uAt(id);
                                for (int cl = 0; cl < sq4u_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                            }
                        };
                        auto sq4u_d1 = [&](uint32_t id) -> float {
                            return IP_MODE
                                ? sq4uDist1Ip(id, ctx.q_sq4u.data(), st.q_ip_bias, st.q_ip_scale)
                                : sq4uDist1(id, ctx.q_sq4u.data(), st.q_sq4u_qq2);
                        };
                        auto sq4u_dN = [&](const uint32_t* ids, int cnt, float* out) {
                            if constexpr (IP_MODE)
                                sq4uDistNIp(ids, cnt, ctx.q_sq4u.data(), st.q_ip_bias, st.q_ip_scale, out);
                            else
                                sq4uDistN(ids, cnt, ctx.q_sq4u.data(), st.q_sq4u_qq2, out);
                        };
                        r = hnsw_upper_.descendBatch(sq4u_d1, sq4u_dN, pf_sq4u, alive_id);
                    }
                    if (r.id == HnswUpper::kNone) {
                        auto raw_d1 = [&](uint32_t id) -> float {
                            return IP_MODE
                                ? sq4uDist1Ip(id, ctx.q_sq4u.data(), st.q_ip_bias, st.q_ip_scale)
                                : sq4uDist1(id, ctx.q_sq4u.data(), st.q_sq4u_qq2);
                        };
                        float bd = std::numeric_limits<float>::infinity();
                        for (uint32_t ep : entry_points_) {
                            if (ep >= N) continue;
                            const float d = raw_d1(ep);
                            if (d < bd) { bd = d; r.id = ep; r.dist = d; }
                        }
                        if (r.id == HnswUpper::kNone && N > 0) { r.id = 0; r.dist = raw_d1(0); }
                    }
                    if (r.id != HnswUpper::kNone) {
                        if (st.use_ht) {
                            ctx.vis_ht.check_and_mark(r.id);
                        } else {
                            ctx.vis_list.push_back(r.id);
                            ctx.vis[r.id >> 6] |= 1ULL << (r.id & 63);
                        }
                        ctx.lp.insert(r.id, r.dist);
                    }
                    if (advance_slot(s)) {
                        st.active = true;
                        return true;
                    }
                    finish_slot(s);
                }
                sl[s].active = false;
                return false;
            };

            for (int s = 0; s < G; ++s) {
                if (init_slot(s)) ++active_cnt;
            }

            while (active_cnt > 0) {
                // Stage A: load neighbor list of each active slot, mark visited, issue prefetches
                for (int s = 0; s < G; ++s) {
                    if (!sl[s].active) continue;
                    Slot& st = sl[s];
                    SearchContext& ctx = ctxs[s];
                    const SoAGraph::NeighborView u_csr = graph_->getNeighbors(st.cur_x);
                    const uint32_t* u_ids = u_csr.data;
                    const size_t u_cnt = u_csr.size();
                    st.unvis_cnt = 0;
                    st.coloc_cnt = 0;
                    if (u_cnt == 0) continue;
                    if (st.use_ht && !ctx.vis_ht.can_fit(u_cnt)) [[unlikely]] {
                        ctx.vis_ht.spill_to_bitset(vis_words, ctx.vis, ctx.vis_list);
                        st.use_ht = false;
                    }

                    static const int env_sq4u_vfp = []() -> int {
                        const char* s = std::getenv("AF_SQ4U_VFP");
                        return s ? std::atoi(s) : -1;
                    }();
                    const bool use_sq4u_vfp = (env_sq4u_vfp >= 0)
                        ? (env_sq4u_vfp != 0)
                        : (N * static_cast<size_t>(STRIDE) <= (32ULL << 20));
                    const uint8_t* u_blk = nullptr;
                    if constexpr (COLOC) {
                        u_blk = coloc_base + graph_->edgeOffset(st.cur_x) * static_cast<size_t>(STRIDE);
                        const size_t blk_bytes = u_cnt * static_cast<size_t>(STRIDE);
                        for (size_t off = 0; off < blk_bytes; off += 64)
                            __builtin_prefetch(u_blk + off, 0, 1);
                        if (use_coloc_sbv) {
                            st.coloc_ids = u_ids;
                            st.coloc_blk = u_blk;
                            st.coloc_cnt = u_cnt;
                            continue;
                        }
                    } else if (!use_sq4u_vfp) {
                        for (int pf = 0; pf < eff_pfah && static_cast<size_t>(pf) < u_cnt; ++pf) {
                            const uint32_t pid = u_ids[pf];
                            if (pid < N) {
                                const uint8_t* vp = sq4u_base + static_cast<size_t>(pid) * static_cast<size_t>(STRIDE);
                                for (int c = 0; c < rec_cl; ++c) __builtin_prefetch(vp + 64 * c, 0, 1);
                            }
                        }
                    }

                    auto stageA_loop = [&](auto use_ht_c) __attribute__((always_inline)) {
                        constexpr bool kUseHt = decltype(use_ht_c)::value;
                        for (size_t ni = 0; ni < u_cnt; ++ni) {
                            if constexpr (!COLOC) {
                                if (!use_sq4u_vfp && ni + static_cast<size_t>(eff_pfah) < u_cnt) {
                                    const uint32_t pid = u_ids[ni + static_cast<size_t>(eff_pfah)];
                                    if (pid < N) {
                                        const uint8_t* vp = sq4u_base + static_cast<size_t>(pid) * static_cast<size_t>(STRIDE);
                                        for (int c = 0; c < rec_cl; ++c) __builtin_prefetch(vp + 64 * c, 0, 1);
                                    }
                                }
                            }
                            const uint32_t u = u_ids[ni];
                            if (u >= N) [[unlikely]] continue;
                            if constexpr (kUseHt) {
                                if (ctx.vis_ht.check_and_mark(u)) continue;
                            } else {
                                const uint64_t bit = 1ULL << (u & 63);
                                uint64_t& word = ctx.vis[u >> 6];
                                if (word & bit) continue;
                                word |= bit;
                                ctx.vis_list.push_back(u);
                            }

                            const uint8_t* vp = COLOC
                                ? (u_blk + ni * static_cast<size_t>(STRIDE))
                                : (sq4u_base + static_cast<size_t>(u) * static_cast<size_t>(STRIDE));
                            if constexpr (!COLOC) {
                                for (int c = 0; c < rec_cl; ++c) __builtin_prefetch(vp + 64 * c, 0, 1);
                            }
                            st.unvis_ids[st.unvis_cnt]  = u;
                            st.unvis_ptrs[st.unvis_cnt] = vp;
                            if (++st.unvis_cnt == 256) {
                                sq4u_score_unvis_lp<STRIDE, IP_MODE>(
                                    ctx.q_sq4u.data(), st.q_sq4u_qq2, sq4u_step_,
                                    st.q_ip_bias, st.q_ip_scale,
                                    st.unvis_ids, st.unvis_ptrs, 256, ctx.lp);
                                st.unvis_cnt = 0;
                            }
                        }
                    };
                    if (st.use_ht) stageA_loop(std::true_type{});
                    else           stageA_loop(std::false_type{});
                }

                // Stage B: score all prefetched unvisited neighbors and update each slot's BeamPool
                for (int s = 0; s < G; ++s) {
                    if (!sl[s].active) continue;
                    Slot& st = sl[s];
                    SearchContext& ctx = ctxs[s];
                    if constexpr (COLOC) {
                        if (use_coloc_sbv && st.coloc_cnt > 0) {
                            if (st.use_ht) {
                                sq4u_score_coloc_sbv_lp<STRIDE, IP_MODE, true, false>(
                                    ctx.q_sq4u.data(), st.q_sq4u_qq2, sq4u_step_,
                                    st.q_ip_bias, st.q_ip_scale,
                                    st.coloc_ids, st.coloc_blk, st.coloc_cnt, N,
                                    ctx.lp, ctx.vis_ht, ctx.vis, ctx.vis_list);
                            } else {
                                sq4u_score_coloc_sbv_lp<STRIDE, IP_MODE, false, false>(
                                    ctx.q_sq4u.data(), st.q_sq4u_qq2, sq4u_step_,
                                    st.q_ip_bias, st.q_ip_scale,
                                    st.coloc_ids, st.coloc_blk, st.coloc_cnt, N,
                                    ctx.lp, ctx.vis_ht, ctx.vis, ctx.vis_list);
                            }
                            st.coloc_cnt = 0;
                            continue;
                        }
                    }
                    if (st.unvis_cnt == 0) continue;
                    sq4u_score_unvis_lp<STRIDE, IP_MODE>(
                        ctx.q_sq4u.data(), st.q_sq4u_qq2, sq4u_step_,
                        st.q_ip_bias, st.q_ip_scale,
                        st.unvis_ids, st.unvis_ptrs, st.unvis_cnt, ctx.lp);
                    st.unvis_cnt = 0;
                }

                // Stage C: advance each slot, finish & refill completed slots immediately
                for (int s = 0; s < G; ++s) {
                    if (!sl[s].active) continue;
                    if (!advance_slot(s)) {
                        finish_slot(s);
                        if (!init_slot(s)) --active_cnt;
                    }
                }
            }
        }
    }
}

template <int G>
void ArcFlareIndex::runBatchPdsq8Interleaved(
    const float* queries, int nq, int dim,
    const SearchParameters& params, int nt,
    uint32_t* out_ids, float* out_dists) const
{
    const size_t N = graph_->size();
    const int Draw = prop_.dimension;
    const int D = (d_eff_ > 0) ? d_eff_ : Draw;
    const int pd_dmain = raw_pdsq8_dmain_;
    const int pd_cl = pd_dmain / 64;
    const uint8_t* const pd_base = raw_pdsq8_codes_.data();
    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? k_out * rerank_factor : k_out;
    const int lp_ef = std::max(k_out, (params.ef > 0) ? params.ef : std::max(k_beam * 16, 128));
    const int NO_IMPROVE_LIMIT = (params.crinn_no_improve_limit > 0)
        ? params.crinn_no_improve_limit
        : std::max(1, lp_ef * 2 / 3);
    const bool use_packed = graph_->hasPackedNodes();
    const size_t vis_words = (N + 63) / 64;
    const size_t qpad_dim = std::max<size_t>(
        static_cast<size_t>(D),
        rpq_raw_space_ ? static_cast<size_t>(routingPQM()) * routingPQDSub() : 0u);

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    constexpr int kPdQMax = 127;
#else
    constexpr int kPdQMax = 63;
#endif

    constexpr int kTile = 32;
    const int n_tiles = (nq + kTile - 1) / kTile;
    const bool ht_eligible = VisitedHashTable::enabled() && (vis_words >= 32768ULL) && (lp_ef <= 48);
    const size_t ht_cap = (lp_ef <= 24) ? 2048 : 4096;

    struct Slot {
        int qi = 0;
        const float* q_ptr = nullptr;
        uint32_t cur_x = 0;
        int no_improve_cnt = 0;
        float d_k_prev = std::numeric_limits<float>::max();
        float pdsq8_bias = 0.0f;
        float pdsq8_scale = 0.0f;
        alignas(64) int8_t q_pd_i8[256] = {};
        int unvis_cnt = 0;
        bool use_ht = false;
        bool active = false;
        uint32_t unvis_ids[256];
        const uint8_t* unvis_ptrs[256];
    };

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        std::array<SearchContext, G> ctxs;
        std::array<Slot, G> sl;
        auto alive_id = [&](uint32_t id) __attribute__((always_inline)) { return id < N; };

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int ti = 0; ti < n_tiles; ++ti) {
            const int q0 = ti * kTile;
            const int b  = std::min(kTile, nq - q0);
            int next_bi = 0;
            int active_cnt = 0;

            auto finish_slot = [&](int s) __attribute__((always_inline)) {
                const int qi = sl[s].qi;
                finalizeInterleavedSlot(
                    sl[s].q_ptr, Draw, params, ctxs[s], true,
                    false, 0, 0,
                    out_ids + static_cast<size_t>(qi) * k_out,
                    out_dists + static_cast<size_t>(qi) * k_out);
            };

            auto advance_slot = [&](int s) __attribute__((always_inline)) -> bool {
                BeamPool& lp = ctxs[s].lp;
                if (!lp.has_next()) return false;
                const float dx = lp.data_[lp.cur_].dist;
                const uint32_t x = lp.pop();
                ctxs[s].results.push_back({dx, x});
                if (lp.size_ >= k_out) {
                    const float d_k_cur = lp.data_[k_out - 1].dist;
                    if (d_k_cur < sl[s].d_k_prev - 1e-8f) {
                        sl[s].d_k_prev = d_k_cur;
                        sl[s].no_improve_cnt = 0;
                    } else if (++sl[s].no_improve_cnt >= NO_IMPROVE_LIMIT) {
                        return false;
                    }
                }
                sl[s].cur_x = x;
                if (use_packed) graph_->prefetchPackedNode(x);
                else            graph_->prefetchNeighborsFull(x);
                return true;
            };

            auto init_slot = [&](int s) -> bool {
                while (next_bi < b) {
                    const int bi = next_bi++;
                    const int qi = q0 + bi;
                    SearchContext& ctx = ctxs[s];
                    Slot& st = sl[s];
                    const float* query = queries + static_cast<size_t>(qi) * dim;
                    ctx.q_normalized.assign(query, query + std::min(dim, D));
                    float norm2 = 0.f;
                    for (float v : ctx.q_normalized) norm2 += v * v;
                    if (norm2 > 1e-12f) {
                        const float inv = 1.f / std::sqrt(norm2);
                        for (float& v : ctx.q_normalized) v *= inv;
                    }
                    ctx.q_padded.assign(qpad_dim, 0.f);
                    std::copy(ctx.q_normalized.begin(),
                              ctx.q_normalized.begin() + std::min<size_t>(ctx.q_normalized.size(), qpad_dim),
                              ctx.q_padded.begin());
                    const float* q_ptr = ctx.q_padded.data();

                    const bool pd_tail_ok = (pd_dmain >= Draw) || (Draw == pd_dmain + 1 && q_ptr[Draw - 1] == 0.0f);
                    if (!pd_tail_ok) {
                        searchImplFlat(query, dim, params, ctx, false,
                                       out_ids + static_cast<size_t>(qi) * k_out,
                                       out_dists + static_cast<size_t>(qi) * k_out, nullptr);
                        continue;
                    }

                    const int d_act = std::min(Draw, pd_dmain);
                    std::memset(st.q_pd_i8, 0, static_cast<size_t>(pd_dmain));
                    if (!prepare_pdsq8_query(q_ptr, d_act, raw_pdsq8_lo_.data(), raw_pdsq8_step_.data(),
                                             kPdQMax, st.q_pd_i8, st.pdsq8_bias, st.pdsq8_scale)) {
                        searchImplFlat(query, dim, params, ctx, false,
                                       out_ids + static_cast<size_t>(qi) * k_out,
                                       out_dists + static_cast<size_t>(qi) * k_out, nullptr);
                        continue;
                    }
                    st.qi = qi;
                    st.q_ptr = q_ptr;
                    st.no_improve_cnt = 0;
                    st.d_k_prev = std::numeric_limits<float>::max();
                    st.unvis_cnt = 0;
                    st.use_ht = ht_eligible;

                    if (st.use_ht) {
                        ctx.vis_ht.reset(ht_cap);
                    } else {
                        if (ctx.vis.size() != vis_words) {
                            ctx.vis.assign(vis_words, 0ULL);
                        } else {
                            for (uint32_t id : ctx.vis_list) ctx.vis[id >> 6] = 0ULL;
                        }
                        ctx.vis_list.clear();
                        if (ctx.vis_list.capacity() < 16384) ctx.vis_list.reserve(16384);
                    }

                    ctx.results.clear();
                    if (ctx.results.capacity() < static_cast<size_t>(k_beam * 30))
                        ctx.results.reserve(static_cast<size_t>(k_beam * 30));
                    ctx.lp.reset(lp_ef, params.pool_extra);

                    static const int env_upper_dense_b = []() -> int {
                        const char* s = std::getenv("AF_UPPER_DENSE");
                        return s ? std::atoi(s) : -1;
                    }();
                    auto pd_d1_raw = [&](uint32_t id) -> float {
                        if (id < N)
                            return st.pdsq8_bias - st.pdsq8_scale * static_cast<float>(
                                pdsq8_dot_1x(pd_base + static_cast<size_t>(id) * static_cast<size_t>(pd_dmain),
                                             st.q_pd_i8, pd_dmain));
                        return std::numeric_limits<float>::infinity();
                    };
                    const int pd_seed_cl = std::min(4, pd_cl);
                    HnswUpper::DescendResult r;
                    const size_t up_pd_bytes = hnsw_upper_.hasDense()
                        ? hnsw_upper_.dense().uid_to_gid.size() * static_cast<size_t>(pd_dmain)
                        : 0;
                    if ((env_upper_dense_b == 1 || (env_upper_dense_b < 0 && up_pd_bytes > 0 && up_pd_bytes <= (1ULL << 20))) &&
                        upper_pdsq8_codes_.size() >= up_pd_bytes) {
                        const uint8_t* up_base = upper_pdsq8_codes_.data();
                        auto pd_d1 = [&](uint32_t uid) -> float {
                            return st.pdsq8_bias - st.pdsq8_scale * static_cast<float>(
                                pdsq8_dot_1x(up_base + static_cast<size_t>(uid) * static_cast<size_t>(pd_dmain),
                                             st.q_pd_i8, pd_dmain));
                        };
                        auto pf_pd = [&](uint32_t uid) {
                            const uint8_t* p = up_base + static_cast<size_t>(uid) * static_cast<size_t>(pd_dmain);
                            for (int cl = 0; cl < pd_seed_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                        };
                        auto pd_dN = [&](const uint32_t* uids, int cnt, float* out) {
                            int k = 0;
                            for (; k + 4 <= cnt; k += 4) {
                                pdsq8_eval_4x_ptrs(up_base + static_cast<size_t>(uids[k])     * static_cast<size_t>(pd_dmain),
                                                   up_base + static_cast<size_t>(uids[k + 1]) * static_cast<size_t>(pd_dmain),
                                                   up_base + static_cast<size_t>(uids[k + 2]) * static_cast<size_t>(pd_dmain),
                                                   up_base + static_cast<size_t>(uids[k + 3]) * static_cast<size_t>(pd_dmain),
                                                   st.q_pd_i8, pd_dmain, st.pdsq8_bias, st.pdsq8_scale, out + k);
                            }
                            for (; k < cnt; ++k) out[k] = pd_d1(uids[k]);
                        };
                        r = hnsw_upper_.descendDenseBatch(pd_d1, pd_dN, pf_pd);
                    } else {
                        auto pf_pd = [&](uint32_t id) {
                            if (id < N) {
                                const uint8_t* p = pd_base + static_cast<size_t>(id) * static_cast<size_t>(pd_dmain);
                                for (int cl = 0; cl < pd_seed_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                            }
                        };
                        auto pd_dN = [&](const uint32_t* ids, int cnt, float* out) {
                            int k = 0;
                            for (; k + 4 <= cnt; k += 4) {
                                pdsq8_eval_4x_ptrs(pd_base + static_cast<size_t>(ids[k])     * static_cast<size_t>(pd_dmain),
                                                   pd_base + static_cast<size_t>(ids[k + 1]) * static_cast<size_t>(pd_dmain),
                                                   pd_base + static_cast<size_t>(ids[k + 2]) * static_cast<size_t>(pd_dmain),
                                                   pd_base + static_cast<size_t>(ids[k + 3]) * static_cast<size_t>(pd_dmain),
                                                   st.q_pd_i8, pd_dmain, st.pdsq8_bias, st.pdsq8_scale, out + k);
                            }
                            for (; k < cnt; ++k) out[k] = pd_d1_raw(ids[k]);
                        };
                        r = hnsw_upper_.descendBatch(pd_d1_raw, pd_dN, pf_pd, alive_id);
                    }
                    if (r.id == HnswUpper::kNone) {
                        float bd = std::numeric_limits<float>::infinity();
                        for (uint32_t ep : entry_points_) {
                            if (ep >= N) continue;
                            const float d = pd_d1_raw(ep);
                            if (d < bd) { bd = d; r.id = ep; r.dist = d; }
                        }
                        if (r.id == HnswUpper::kNone && N > 0) { r.id = 0; r.dist = pd_d1_raw(0); }
                    }
                    if (r.id != HnswUpper::kNone) {
                        if (st.use_ht) {
                            ctx.vis_ht.check_and_mark(r.id);
                        } else {
                            ctx.vis_list.push_back(r.id);
                            ctx.vis[r.id >> 6] |= 1ULL << (r.id & 63);
                        }
                        ctx.lp.insert(r.id, r.dist);
                    }
                    if (advance_slot(s)) {
                        st.active = true;
                        return true;
                    }
                    finish_slot(s);
                }
                sl[s].active = false;
                return false;
            };

            for (int s = 0; s < G; ++s) {
                if (init_slot(s)) ++active_cnt;
            }

            while (active_cnt > 0) {
                for (int s = 0; s < G; ++s) {
                    if (!sl[s].active) continue;
                    Slot& st = sl[s];
                    SearchContext& ctx = ctxs[s];
                    const SoAGraph::NeighborView nbrs = graph_->getNeighbors(st.cur_x);
                    const uint32_t* ids = nbrs.data;
                    const size_t cnt = nbrs.size();
                    st.unvis_cnt = 0;
                    if (cnt == 0) continue;
                    if (st.use_ht && !ctx.vis_ht.can_fit(cnt)) [[unlikely]] {
                        ctx.vis_ht.spill_to_bitset(vis_words, ctx.vis, ctx.vis_list);
                        st.use_ht = false;
                    }
                    auto pd_stageA = [&](auto use_ht_c) __attribute__((always_inline)) {
                        constexpr bool kUseHt = decltype(use_ht_c)::value;
                        for (size_t ni = 0; ni < cnt; ++ni) {
                            const uint32_t u = ids[ni];
                            if (u >= N) [[unlikely]] continue;
                            if constexpr (kUseHt) {
                                if (ctx.vis_ht.check_and_mark(u)) continue;
                            } else {
                                const uint64_t bit = 1ULL << (u & 63);
                                uint64_t& word = ctx.vis[u >> 6];
                                if (word & bit) continue;
                                word |= bit;
                                ctx.vis_list.push_back(u);
                            }
                            const uint8_t* vp = pd_base + static_cast<size_t>(u) * static_cast<size_t>(pd_dmain);
                            for (int cl = 0; cl < pd_cl; ++cl) __builtin_prefetch(vp + 64 * cl, 0, 1);
                            st.unvis_ids[st.unvis_cnt]  = u;
                            st.unvis_ptrs[st.unvis_cnt] = vp;
                            if (++st.unvis_cnt == 256) {
                                pdsq8_score_unvis_lp(pd_dmain, st.q_pd_i8, st.pdsq8_bias, st.pdsq8_scale,
                                                     st.unvis_ids, st.unvis_ptrs, 256, ctx.lp);
                                st.unvis_cnt = 0;
                            }
                        }
                    };
                    if (st.use_ht) pd_stageA(std::true_type{});
                    else           pd_stageA(std::false_type{});
                }

                for (int s = 0; s < G; ++s) {
                    if (!sl[s].active || sl[s].unvis_cnt == 0) continue;
                    Slot& st = sl[s];
                    pdsq8_score_unvis_lp(pd_dmain, st.q_pd_i8, st.pdsq8_bias, st.pdsq8_scale,
                                         st.unvis_ids, st.unvis_ptrs, st.unvis_cnt, ctxs[s].lp);
                    st.unvis_cnt = 0;
                }

                for (int s = 0; s < G; ++s) {
                    if (!sl[s].active) continue;
                    if (!advance_slot(s)) {
                        finish_slot(s);
                        if (!init_slot(s)) --active_cnt;
                    }
                }
            }
        }
    }
}

bool ArcFlareIndex::runPdsq8DirectOne(
    const float* query, int dim,
    const SearchParameters& params,
    SearchContext& ctx,
    uint32_t* flat_ids, float* flat_dists) const
{
    const size_t N = graph_->size();
    const int Draw = prop_.dimension;
    const int D = (d_eff_ > 0) ? d_eff_ : Draw;
    const int pd_dmain = raw_pdsq8_dmain_;
    const int pd_cl = pd_dmain / 64;
    const int pd_seed_cl = std::min(4, pd_cl);
    const int d_act = std::min(Draw, pd_dmain);
    const uint8_t* const pd_base = raw_pdsq8_codes_.data();
    const float* const pd_lo = raw_pdsq8_lo_.data();
    const float* const pd_step = raw_pdsq8_step_.data();
    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? k_out * rerank_factor : k_out;
    const int lp_ef = std::max(k_out, (params.ef > 0) ? params.ef : std::max(k_beam * 16, 128));
    const int NO_IMPROVE_LIMIT = (params.crinn_no_improve_limit > 0)
        ? params.crinn_no_improve_limit
        : std::max(1, lp_ef * 2 / 3);
    const bool use_packed = graph_->hasPackedNodes();
    const size_t vis_words = (N + 63) / 64;
    const size_t qpad_dim = std::max<size_t>(
        static_cast<size_t>(D),
        rpq_raw_space_ ? static_cast<size_t>(routingPQM()) * routingPQDSub() : 0u);
    const size_t copy_dim = static_cast<size_t>(std::min(dim, D));

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    constexpr int kPdQMax = 127;
#else
    constexpr int kPdQMax = 63;
#endif

    static const int env_upper_dense_b = []() -> int {
        const char* s = std::getenv("AF_UPPER_DENSE");
        return s ? std::atoi(s) : -1;
    }();
    const size_t up_pd_bytes = hnsw_upper_.hasDense()
        ? hnsw_upper_.dense().uid_to_gid.size() * static_cast<size_t>(pd_dmain)
        : 0;
    const bool use_up_dense =
        (env_upper_dense_b == 1 || (env_upper_dense_b < 0 && up_pd_bytes > 0 && up_pd_bytes <= (1ULL << 20))) &&
        upper_pdsq8_codes_.size() >= up_pd_bytes;
    const uint8_t* const up_base = use_up_dense ? upper_pdsq8_codes_.data() : nullptr;

    static const int env_pdsq8_pf2 = []() -> int {
        const char* s = std::getenv("AF_PDSQ8_PF2");
        return s ? std::atoi(s) : 0;
    }();

    if (ctx.q_padded.size() < qpad_dim) ctx.q_padded.assign(qpad_dim, 0.f);
    float* qp = ctx.q_padded.data();
    float norm2 = 0.f;
    for (size_t d = 0; d < copy_dim; ++d) {
        const float v = query[d];
        qp[d] = v;
        norm2 += v * v;
    }
    if (copy_dim < static_cast<size_t>(Draw)) {
        std::fill(qp + copy_dim, qp + Draw, 0.f);
    }
    if (norm2 > 1e-12f) {
        const float inv = 1.f / std::sqrt(norm2);
        for (size_t d = 0; d < copy_dim; ++d) qp[d] *= inv;
    }
    const float* q_ptr = qp;

    const bool pd_tail_ok = (pd_dmain >= Draw) || (Draw == pd_dmain + 1 && q_ptr[Draw - 1] == 0.0f);
    alignas(64) int8_t q_pd_i8[256];
    if (pd_dmain > d_act) std::memset(q_pd_i8 + d_act, 0, static_cast<size_t>(pd_dmain - d_act));
    float pdsq8_bias = 0.0f, pdsq8_scale = 0.0f;
    if (!pd_tail_ok ||
        !prepare_pdsq8_query(q_ptr, d_act, pd_lo, pd_step, kPdQMax, q_pd_i8, pdsq8_bias, pdsq8_scale)) {
        return false;
    }

    const bool ht_eligible = VisitedHashTable::enabled() && (vis_words >= 32768ULL) && (lp_ef <= 48);
    const size_t ht_cap = (lp_ef <= 24) ? 2048 : 4096;
    bool use_ht = ht_eligible;
    if (use_ht) {
        ctx.vis_ht.reset(ht_cap);
    } else {
        if (ctx.vis.size() != vis_words) {
            ctx.vis.assign(vis_words, 0ULL);
        } else {
            for (uint32_t id : ctx.vis_list) ctx.vis[id >> 6] = 0ULL;
        }
        ctx.vis_list.clear();
        if (ctx.vis_list.capacity() < 16384) ctx.vis_list.reserve(16384);
    }

    ctx.results.clear();
    if (ctx.results.capacity() < static_cast<size_t>(k_beam * 30))
        ctx.results.reserve(static_cast<size_t>(k_beam * 30));
    ctx.lp.reset(lp_ef, params.pool_extra);

    auto alive_id = [&](uint32_t id) __attribute__((always_inline)) { return id < N; };
    auto pd_d1_raw = [&](uint32_t id) __attribute__((always_inline)) -> float {
        if (id < N)
            return pdsq8_bias - pdsq8_scale * static_cast<float>(
                pdsq8_dot_1x(pd_base + static_cast<size_t>(id) * static_cast<size_t>(pd_dmain),
                             q_pd_i8, pd_dmain));
        return std::numeric_limits<float>::infinity();
    };

    HnswUpper::DescendResult r;
    if (use_up_dense) {
        auto pd_d1 = [&](uint32_t uid) __attribute__((always_inline)) -> float {
            return pdsq8_bias - pdsq8_scale * static_cast<float>(
                pdsq8_dot_1x(up_base + static_cast<size_t>(uid) * static_cast<size_t>(pd_dmain),
                             q_pd_i8, pd_dmain));
        };
        auto pf_pd = [&](uint32_t uid) __attribute__((always_inline)) {
            const uint8_t* p = up_base + static_cast<size_t>(uid) * static_cast<size_t>(pd_dmain);
            for (int cl = 0; cl < pd_seed_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
        };
        auto pd_dN = [&](const uint32_t* uids, int cnt, float* out) __attribute__((always_inline)) {
            int k = 0;
            for (; k + 8 <= cnt; k += 8) {
                pdsq8_eval_8x_ptrs(up_base + static_cast<size_t>(uids[k])     * static_cast<size_t>(pd_dmain),
                                   up_base + static_cast<size_t>(uids[k + 1]) * static_cast<size_t>(pd_dmain),
                                   up_base + static_cast<size_t>(uids[k + 2]) * static_cast<size_t>(pd_dmain),
                                   up_base + static_cast<size_t>(uids[k + 3]) * static_cast<size_t>(pd_dmain),
                                   up_base + static_cast<size_t>(uids[k + 4]) * static_cast<size_t>(pd_dmain),
                                   up_base + static_cast<size_t>(uids[k + 5]) * static_cast<size_t>(pd_dmain),
                                   up_base + static_cast<size_t>(uids[k + 6]) * static_cast<size_t>(pd_dmain),
                                   up_base + static_cast<size_t>(uids[k + 7]) * static_cast<size_t>(pd_dmain),
                                   q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + k);
            }
            if (k + 4 <= cnt) {
                pdsq8_eval_4x_ptrs(up_base + static_cast<size_t>(uids[k])     * static_cast<size_t>(pd_dmain),
                                   up_base + static_cast<size_t>(uids[k + 1]) * static_cast<size_t>(pd_dmain),
                                   up_base + static_cast<size_t>(uids[k + 2]) * static_cast<size_t>(pd_dmain),
                                   up_base + static_cast<size_t>(uids[k + 3]) * static_cast<size_t>(pd_dmain),
                                   q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + k);
                k += 4;
            }
            for (; k < cnt; ++k) out[k] = pd_d1(uids[k]);
        };
        r = hnsw_upper_.descendDenseBatch(pd_d1, pd_dN, pf_pd);
    } else {
        auto pf_pd = [&](uint32_t id) __attribute__((always_inline)) {
            if (id < N) {
                const uint8_t* p = pd_base + static_cast<size_t>(id) * static_cast<size_t>(pd_dmain);
                for (int cl = 0; cl < pd_seed_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
            }
        };
        auto pd_dN = [&](const uint32_t* ids, int cnt, float* out) __attribute__((always_inline)) {
            int k = 0;
            for (; k + 8 <= cnt; k += 8) {
                pdsq8_eval_8x_ptrs(pd_base + static_cast<size_t>(ids[k])     * static_cast<size_t>(pd_dmain),
                                   pd_base + static_cast<size_t>(ids[k + 1]) * static_cast<size_t>(pd_dmain),
                                   pd_base + static_cast<size_t>(ids[k + 2]) * static_cast<size_t>(pd_dmain),
                                   pd_base + static_cast<size_t>(ids[k + 3]) * static_cast<size_t>(pd_dmain),
                                   pd_base + static_cast<size_t>(ids[k + 4]) * static_cast<size_t>(pd_dmain),
                                   pd_base + static_cast<size_t>(ids[k + 5]) * static_cast<size_t>(pd_dmain),
                                   pd_base + static_cast<size_t>(ids[k + 6]) * static_cast<size_t>(pd_dmain),
                                   pd_base + static_cast<size_t>(ids[k + 7]) * static_cast<size_t>(pd_dmain),
                                   q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + k);
            }
            if (k + 4 <= cnt) {
                pdsq8_eval_4x_ptrs(pd_base + static_cast<size_t>(ids[k])     * static_cast<size_t>(pd_dmain),
                                   pd_base + static_cast<size_t>(ids[k + 1]) * static_cast<size_t>(pd_dmain),
                                   pd_base + static_cast<size_t>(ids[k + 2]) * static_cast<size_t>(pd_dmain),
                                   pd_base + static_cast<size_t>(ids[k + 3]) * static_cast<size_t>(pd_dmain),
                                   q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + k);
                k += 4;
            }
            for (; k < cnt; ++k) out[k] = pd_d1_raw(ids[k]);
        };
        r = hnsw_upper_.descendBatch(pd_d1_raw, pd_dN, pf_pd, alive_id);
    }
    if (r.id == HnswUpper::kNone) {
        float bd = std::numeric_limits<float>::infinity();
        for (uint32_t ep : entry_points_) {
            if (ep >= N) continue;
            const float d = pd_d1_raw(ep);
            if (d < bd) { bd = d; r.id = ep; r.dist = d; }
        }
        if (r.id == HnswUpper::kNone && N > 0) { r.id = 0; r.dist = pd_d1_raw(0); }
    }
    if (r.id != HnswUpper::kNone) {
        if (use_ht) {
            ctx.vis_ht.check_and_mark(r.id);
        } else {
            ctx.vis_list.push_back(r.id);
            ctx.vis[r.id >> 6] |= 1ULL << (r.id & 63);
        }
        ctx.lp.insert(r.id, r.dist);
    }

    float d_k_prev = std::numeric_limits<float>::max();
    int no_improve_cnt = 0;
    const bool use_pd_coloc = (pd_dmain == 64 && !pdsq8_nbr_blocks_.empty() &&
                               pdsq8_nbr_blocks_.size() == graph_->edgeCount() * 64ULL);
    const uint8_t* const pd_coloc_base = use_pd_coloc ? pdsq8_nbr_blocks_.data() : nullptr;
    uint32_t unvis_ids[128];
    const uint8_t* unvis_ptrs[128];
    while (ctx.lp.has_next()) {
        const float dx = ctx.lp.data_[ctx.lp.cur_].dist;
        const uint32_t x = ctx.lp.pop();
        uint32_t pf2_pred = UINT32_MAX;
        if (ctx.lp.cur_ < ctx.lp.size_) {
            const uint32_t nxt = BeamPool::rawid(ctx.lp.data_[ctx.lp.cur_].id);
            pf2_pred = nxt;
            if (use_packed) graph_->prefetchPackedNode(nxt);
            else            graph_->prefetchNeighborsFull(nxt);
            if (use_pd_coloc && nxt < N) {
                const size_t nxt_cnt = graph_->getNeighbors(nxt).size();
                const uint8_t* nblk = pd_coloc_base + graph_->edgeOffset(nxt) * 64ULL;
                const size_t nbytes = std::min<size_t>(nxt_cnt * 64ULL, 1024);
                for (size_t off = 0; off < nbytes; off += 64)
                    __builtin_prefetch(nblk + off, 0, 1);
            }
        }
        ctx.results.push_back({dx, x});
        if (ctx.lp.size_ >= k_out) {
            const float d_k_cur = ctx.lp.data_[k_out - 1].dist;
            if (d_k_cur < d_k_prev - 1e-8f) {
                d_k_prev = d_k_cur;
                no_improve_cnt = 0;
            } else if (++no_improve_cnt >= NO_IMPROVE_LIMIT) {
                break;
            }
        }

        const SoAGraph::NeighborView pd_nbrs = graph_->getNeighbors(x);
        const uint32_t* pd_ids = pd_nbrs.data;
        const size_t    pd_cnt = pd_nbrs.size();
        if (pd_cnt == 0) continue;
        if (use_ht && !ctx.vis_ht.can_fit(pd_cnt)) [[unlikely]] {
            ctx.vis_ht.spill_to_bitset(vis_words, ctx.vis, ctx.vis_list);
            use_ht = false;
        }

        if (use_pd_coloc) {
            const uint8_t* u_blk = pd_coloc_base + graph_->edgeOffset(x) * 64ULL;
            if (use_ht) {
                pdsq8_score_coloc_sbv_lp<true>(q_pd_i8, pdsq8_bias, pdsq8_scale,
                    pd_ids, u_blk, pd_cnt, N, ctx.lp, ctx.vis_ht, ctx.vis, ctx.vis_list);
            } else {
                pdsq8_score_coloc_sbv_lp<false>(q_pd_i8, pdsq8_bias, pdsq8_scale,
                    pd_ids, u_blk, pd_cnt, N, ctx.lp, ctx.vis_ht, ctx.vis, ctx.vis_list);
            }
        } else {
            for (size_t chunk_start = 0; chunk_start < pd_cnt; chunk_start += 128) {
                const size_t chunk_end = std::min(pd_cnt, chunk_start + 128);
                int unvis_cnt = 0;
                if (use_ht) {
                    for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
                        const uint32_t u = pd_ids[ni];
                        if (u >= N) [[unlikely]] continue;
                        if (ctx.vis_ht.check_and_mark(u)) continue;
                        const uint8_t* vp = pd_base + static_cast<size_t>(u) * static_cast<size_t>(pd_dmain);
                        for (int cl = 0; cl < pd_cl; ++cl) __builtin_prefetch(vp + 64 * cl, 0, 1);
                        unvis_ids[unvis_cnt]  = u;
                        unvis_ptrs[unvis_cnt] = vp;
                        ++unvis_cnt;
                    }
                } else {
                    for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
                        const uint32_t u = pd_ids[ni];
                        if (u >= N) [[unlikely]] continue;
                        const uint64_t bit = 1ULL << (u & 63);
                        uint64_t& word = ctx.vis[u >> 6];
                        if (word & bit) continue;
                        word |= bit;
                        ctx.vis_list.push_back(u);
                        const uint8_t* vp = pd_base + static_cast<size_t>(u) * static_cast<size_t>(pd_dmain);
                        for (int cl = 0; cl < pd_cl; ++cl) __builtin_prefetch(vp + 64 * cl, 0, 1);
                        unvis_ids[unvis_cnt]  = u;
                        unvis_ptrs[unvis_cnt] = vp;
                        ++unvis_cnt;
                    }
                }
                pdsq8_score_unvis_lp(pd_dmain, q_pd_i8, pdsq8_bias, pdsq8_scale,
                                     unvis_ids, unvis_ptrs, unvis_cnt, ctx.lp);
            }
        }

        if (ctx.lp.cur_ < ctx.lp.size_) {
            const uint32_t new_front = BeamPool::rawid(ctx.lp.data_[ctx.lp.cur_].id);
            if (new_front != pf2_pred) {
                if (use_packed) graph_->prefetchPackedNode(new_front);
                else            graph_->prefetchNeighborsFull(new_front);
                if (use_pd_coloc && new_front < N) {
                    const size_t nf_cnt = graph_->getNeighbors(new_front).size();
                    const uint8_t* nblk = pd_coloc_base + graph_->edgeOffset(new_front) * 64ULL;
                    const size_t nbytes = std::min<size_t>(nf_cnt * 64ULL, 1024);
                    for (size_t off = 0; off < nbytes; off += 64)
                        __builtin_prefetch(nblk + off, 0, 1);
                }
            }
            if (env_pdsq8_pf2 != 0 && !use_pd_coloc) {
                const SoAGraph::NeighborView nf_v = graph_->getNeighbors(new_front);
                const size_t n_pf = std::min<size_t>(nf_v.size(), 8);
                for (size_t i = 0; i < n_pf; ++i) {
                    const uint32_t nu = nf_v.data[i];
                    if (nu < N) __builtin_prefetch(pd_base + static_cast<size_t>(nu) * static_cast<size_t>(pd_dmain), 0, 1);
                }
                for (int p = ctx.lp.cur_ + 1; p < ctx.lp.size_; ++p) {
                    if (!BeamPool::checked(ctx.lp.data_[p].id)) {
                        const uint32_t second_id = BeamPool::rawid(ctx.lp.data_[p].id);
                        if (use_packed) graph_->prefetchPackedNode(second_id);
                        else            graph_->prefetchNeighborsFull(second_id);
                        break;
                    }
                }
            }
        }
    }

    ctx.stats.hnsw_seed_id    = r.id;
    ctx.stats.hnsw_seed_dist  = r.dist;
    ctx.stats.hnsw_seed_evals = r.evals;
    ctx.stats.visits          = ctx.results.size();
    ctx.stats.pool            = ctx.results.size();

    finalizeInterleavedSlot(
        q_ptr, Draw, params, ctx, true, false, 0, 0,
        flat_ids, flat_dists);
    return true;
}

void ArcFlareIndex::runBatchPdsq8Direct(
    const float* queries, int nq, int dim,
    const SearchParameters& params, int nt,
    uint32_t* out_ids, float* out_dists) const
{
    const size_t N = graph_->size();
    const int Draw = prop_.dimension;
    const int D = (d_eff_ > 0) ? d_eff_ : Draw;
    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? k_out * rerank_factor : k_out;
    const int lp_ef = std::max(k_out, (params.ef > 0) ? params.ef : std::max(k_beam * 16, 128));
    const size_t vis_words = (N + 63) / 64;
    const size_t qpad_dim = std::max<size_t>(
        static_cast<size_t>(D),
        rpq_raw_space_ ? static_cast<size_t>(routingPQM()) * routingPQDSub() : 0u);
    const bool ht_eligible = VisitedHashTable::enabled() && (vis_words >= 32768ULL) && (lp_ef <= 48);

    constexpr int kTile = 64;
    const int n_tiles = (nq + kTile - 1) / kTile;

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        SearchContext ctx;
        ctx.q_padded.assign(qpad_dim, 0.f);
        ctx.results.reserve(static_cast<size_t>(k_beam * 30));
        if (!ht_eligible) {
            ctx.vis.assign(vis_words, 0ULL);
            ctx.vis_list.reserve(16384);
        }

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int ti = 0; ti < n_tiles; ++ti) {
            const int q0 = ti * kTile;
            const int q1 = std::min(nq, q0 + kTile);
            for (int qi = q0; qi < q1; ++qi) {
                const float* query = queries + static_cast<size_t>(qi) * dim;
                uint32_t* ids_dst = out_ids + static_cast<size_t>(qi) * k_out;
                float* dists_dst  = out_dists + static_cast<size_t>(qi) * k_out;
                if (!runPdsq8DirectOne(query, dim, params, ctx, ids_dst, dists_dst)) {
                    searchImplFlat(query, dim, params, ctx, false, ids_dst, dists_dst, nullptr);
                }
            }
        }
    }
}

void ArcFlareIndex::ensureRawVarSorted() const {
    std::call_once(*raw_vperm_once_, [this]() {
        const char* env_vp = getenv("AF_RAW_VPERM");
        if (env_vp && std::strcmp(env_vp, "0") == 0) return;
        const int D = prop_.dimension;
        if (is_angular_ || is_inner_product_ || D < 256 || raw_flat_.empty() || !graph_) return;
        if (raw_flat_.size() * sizeof(uint16_t) > (512ULL << 20)) return;
        const size_t N = graph_->size();
        if (raw_flat_.size() < N * static_cast<size_t>(D)) return;

        std::vector<uint32_t> samp;
        samp.reserve(std::min<size_t>(N, 4096));
        const size_t step = std::max<size_t>(1, N / 4096);
        for (size_t i = 0; i < N && samp.size() < 4096; i += step) {
            if (!graph_->isTombstone(static_cast<uint32_t>(i))) samp.push_back(static_cast<uint32_t>(i));
        }
        if (samp.size() < 16) return;

        std::vector<double> mean(D, 0.0), m2(D, 0.0);
        for (uint32_t id : samp) {
            const uint16_t* row = raw_flat_.data() + static_cast<size_t>(id) * D;
            for (int d = 0; d < D; ++d) {
                const double x = static_cast<double>(fp16_to_float(row[d]));
                mean[d] += x;
                m2[d]   += x * x;
            }
        }
        const double inv_n = 1.0 / static_cast<double>(samp.size());
        std::vector<std::pair<double, uint32_t>> var_ord(D);
        for (int d = 0; d < D; ++d) {
            const double mu = mean[d] * inv_n;
            var_ord[d] = {m2[d] * inv_n - mu * mu, static_cast<uint32_t>(d)};
        }
        std::stable_sort(var_ord.begin(), var_ord.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
        raw_vperm_.resize(static_cast<size_t>(D));
        for (int d = 0; d < D; ++d) raw_vperm_[d] = var_ord[d].second;

        raw_vflat_.resize(raw_flat_.size());
#ifdef _OPENMP
        #pragma omp parallel for schedule(static, 4096)
#endif
        for (size_t i = 0; i < N; ++i) {
            const uint16_t* src = raw_flat_.data() + i * static_cast<size_t>(D);
            uint16_t*       dst = raw_vflat_.data() + i * static_cast<size_t>(D);
            for (int d = 0; d < D; ++d) dst[d] = src[raw_vperm_[d]];
        }
    });
}

void ArcFlareIndex::ensureRawU8() const {
    std::call_once(*raw_u8_once_, [this]() {
        const char* env_u8 = getenv("AF_RAW_U8");
        if (env_u8 && std::strcmp(env_u8, "0") == 0) return;
        const int D = prop_.dimension;
        if (is_angular_ || is_inner_product_ || D <= 0 || D > 4096 || raw_flat_.empty() || !graph_) return;
        const size_t N = graph_->size();
        if (N == 0 || raw_flat_.size() < N * static_cast<size_t>(D)) return;
        for (int d = 0; d < D; ++d) {
            const float v = fp16_to_float(raw_flat_[static_cast<size_t>(d)]);
            if (!(v >= 0.f && v <= 255.f) || v != std::floor(v)) return;
        }
        std::vector<uint32_t> perm;
        if (D >= 256) {
            std::vector<uint32_t> nz_cnt(static_cast<size_t>(D), 0);
            const size_t n_samp = std::min<size_t>(N, 4096);
            const size_t step = std::max<size_t>(1, N / n_samp);
            size_t samp_rows = 0;
            uint64_t nz_tot = 0;
            for (size_t i = 0; i < N && samp_rows < n_samp; i += step) {
                const uint16_t* src = raw_flat_.data() + i * static_cast<size_t>(D);
                for (int d = 0; d < D; ++d) {
                    const float v = fp16_to_float(src[d]);
                    if (!(v >= 0.f && v <= 255.f) || v != std::floor(v)) return;
                    if (v != 0.f) {
                        ++nz_cnt[static_cast<size_t>(d)];
                        ++nz_tot;
                    }
                }
                ++samp_rows;
            }
            const double total_entries = static_cast<double>(samp_rows) * static_cast<double>(D);
            const double zero_frac = (total_entries > 0.0) ? (1.0 - static_cast<double>(nz_tot) / total_entries) : 0.0;
            if (zero_frac >= 0.25) {
                perm.resize(static_cast<size_t>(D));
                for (int d = 0; d < D; ++d) perm[static_cast<size_t>(d)] = static_cast<uint32_t>(d);
                std::stable_sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) {
                    return nz_cnt[a] > nz_cnt[b];
                });
            }
        }
        const int d_pad = (D + 63) & ~63;
        std::vector<int8_t, AlignedAlloc<int8_t, 64>> s8(N * static_cast<size_t>(d_pad), int8_t(0));
        std::vector<int32_t> nsq(N, 0);
        std::atomic<bool> all_int{true};
        const bool use_perm = !perm.empty();
#ifdef _OPENMP
        #pragma omp parallel for schedule(static, 256)
#endif
        for (int64_t ii = 0; ii < static_cast<int64_t>(N); ++ii) {
            if (!all_int.load(std::memory_order_relaxed)) continue;
            const size_t i = static_cast<size_t>(ii);
            const uint16_t* src = raw_flat_.data() + i * static_cast<size_t>(D);
            int8_t* dst = s8.data() + i * static_cast<size_t>(d_pad);
            int32_t acc = 0;
            for (int d = 0; d < D; ++d) {
                const float v = fp16_to_float(src[use_perm ? perm[static_cast<size_t>(d)] : static_cast<size_t>(d)]);
                if (!(v >= 0.f && v <= 255.f) || v != std::floor(v)) {
                    all_int.store(false, std::memory_order_relaxed);
                    break;
                }
                const int iv = static_cast<int>(v);
                dst[d] = static_cast<int8_t>(iv - 128);
                acc += iv * iv;
            }
            nsq[i] = acc;
        }
        if (!all_int.load(std::memory_order_acquire)) return;
        raw_u8_dpad_ = d_pad;
        raw_s8_ = std::move(s8);
        raw_u8_nsq_ = std::move(nsq);
        raw_u8_perm_ = std::move(perm);
        has_raw_u8_ = true;
    });
}

void ArcFlareIndex::ensureRawPerDimU8() const {
    std::call_once(*raw_pdsq8_once_, [this]() {
        const int Draw = prop_.dimension;
        if (!is_angular_ || is_inner_product_ || raw_flat_.empty() || !graph_ || Draw < 16) return;
        const size_t N = graph_->size();
        if (N == 0 || raw_flat_.size() < N * static_cast<size_t>(Draw)) return;
        const int d_active = (Draw > 64 && (Draw % 64) == 1) ? (Draw - 1) : Draw;
        const int d_main   = ((d_active + 63) / 64) * 64;
        if (d_main <= 0 || d_main > 256) return;

        std::vector<float> lo(static_cast<size_t>(d_main), std::numeric_limits<float>::max());
        std::vector<float> hi(static_cast<size_t>(d_main), std::numeric_limits<float>::lowest());
        const bool has_t = graph_->hasTombstones();
        size_t n_live = 0;
        for (size_t i = 0; i < N; ++i) {
            if (has_t && graph_->isTombstone(static_cast<uint32_t>(i))) continue;
            const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(Draw);
            for (int j = 0; j < d_active; ++j) {
                const float v = fp16_to_float(h[j]);
                if (v < lo[j]) lo[j] = v;
                if (v > hi[j]) hi[j] = v;
            }
            ++n_live;
        }
        if (n_live == 0) return;

        std::vector<float> step(static_cast<size_t>(d_main), 0.0f);
        std::vector<float> inv_step(static_cast<size_t>(d_active), 0.0f);
        for (int j = 0; j < d_active; ++j) {
            const float s = std::max((hi[j] - lo[j]) / 255.0f, 1e-12f);
            step[j]     = s;
            inv_step[j] = 1.0f / s;
        }
        for (int j = d_active; j < d_main; ++j) {
            lo[j]   = 0.0f;
            step[j] = 0.0f;
        }

        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> codes(N * static_cast<size_t>(d_main), uint8_t(0));
#ifdef _OPENMP
        #pragma omp parallel for schedule(static, 4096)
#endif
        for (int64_t ii = 0; ii < static_cast<int64_t>(N); ++ii) {
            const size_t i = static_cast<size_t>(ii);
            if (has_t && graph_->isTombstone(static_cast<uint32_t>(i))) continue;
            const uint16_t* h   = raw_flat_.data() + i * static_cast<size_t>(Draw);
            uint8_t*        dst = codes.data() + i * static_cast<size_t>(d_main);
            for (int j = 0; j < d_active; ++j) {
                const int q = static_cast<int>(std::lround((fp16_to_float(h[j]) - lo[j]) * inv_step[j]));
                dst[j] = static_cast<uint8_t>(std::clamp(q, 0, 255));
            }
        }

        raw_pdsq8_lo_    = std::move(lo);
        raw_pdsq8_step_  = std::move(step);
        raw_pdsq8_codes_ = std::move(codes);
        raw_pdsq8_dmain_ = d_main;
    });
}

// ---------------------------------------------------------------------------
// setRawFlat
//
// Replaces raw_flat_ from a float32 source without requiring a full index rebuild.
// Enables fp16 beam / feef / FINGER gate on SQ4-only loaded indices.
// ---------------------------------------------------------------------------
void ArcFlareIndex::setRawFlat(const float* data, int n, int d) {
    if (d != prop_.dimension)
        throw std::runtime_error("setRawFlat: dimension mismatch");
    const bool norm_unit = (prop_.metric == ArcFlare::MetricType::Angular ||
                            prop_.metric == ArcFlare::MetricType::Cosine);
    raw_flat_.resize(static_cast<size_t>(n) * d);
    for (int i = 0; i < n; ++i) {
        const float* src = data + static_cast<size_t>(i) * d;
        uint16_t* dst = raw_flat_.data() + static_cast<size_t>(i) * d;
        if (norm_unit) {
            float ns = 0.f;
            for (int j = 0; j < d; ++j) ns += src[j] * src[j];
            if (ns < 1e-12f) {
                for (int j = 0; j < d; ++j) dst[j] = 0u;
            } else {
                const float inv = 1.f / std::sqrt(ns);
                for (int j = 0; j < d; ++j) dst[j] = float_to_fp16(src[j] * inv);
            }
        } else {
            for (int j = 0; j < d; ++j)
                dst[j] = float_to_fp16(src[j]);
        }
    }
    resetRawVarSorted();
    resetRawU8();
}

// fixHoleTombstones
//
// Scans raw_flat_ for nodes whose stored fp16 vector has zero L2 norm.
// Zero-norm nodes indicate uninitialized slots (index build artifacts) that
// would otherwise produce NaN distances and corrupt search results.
// Each zero-norm node is tombstoned via removeNode() and counted.
// ---------------------------------------------------------------------------
int ArcFlareIndex::fixHoleTombstones() {
    const int D = prop_.dimension;  // raw_flat_ stride is always original dim
    const size_t N = graph_->size();
    int n_fixed = 0;
    for (size_t i = 0; i < N; ++i) {
        if (graph_->isTombstone(static_cast<uint32_t>(i))) continue;
        const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(D);
        float norm2 = 0.f;
        for (int d = 0; d < D; ++d) {
            float f = fp16_to_float(h[d]);
            norm2 += f * f;
        }
        if (norm2 < 1e-12f) {
            graph_->removeNode(static_cast<uint32_t>(i));
            ++n_fixed;
        }
    }
    fprintf(stderr, "[fixHoleTombstones] tombstoned %d zero-norm (hole) nodes\n", n_fixed);
    return n_fixed;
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
// Angular mode: sets rebuild_max_seeds_ = K_clusters so that during rebuild
// the seeding step probes all clusters (maximising recall for the search()
// calls used to build the new adjacency lists).  Reset to 0 after rebuild.
//
// Parallelism: OMP parallel for with schedule(dynamic, 512) — node cost varies
// significantly based on cluster membership, so dynamic scheduling prevents
// thread stalls on imbalanced partitions.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// computeEdgeLensFromRaw
//
// Post-hoc edge_lens computation from raw_flat_ without graph rebuild.
// Computes d(x_i, x_j)² for each edge (i→j) using fp16 raw vectors.
// Called from loadMultiTier when edge_lens.bin sidecar is absent.
// Uses scalar fp16→float conversion to avoid a dependency on a dedicated
// fp16×fp16 SIMD kernel.
// ---------------------------------------------------------------------------
void ArcFlareIndex::computeEdgeLensFromRaw() {
    if (raw_flat_.empty() || !graph_ || graph_->size() == 0) return;
    const uint32_t N = static_cast<uint32_t>(graph_->size());
    // raw_flat_ stride is ALWAYS the original dimension, never d_eff_ (which is
    // the next-pow2 SRHT dimension). Using d_eff_ here read up to
    // N*(d_eff_-dim)*2 bytes past the end of raw_flat_ on non-pow2 datasets
    // (glove-100: 128 vs 100) — a heap OOB that SIGSEGVed rebuildGraphBruteForce
    // whenever the pages past the buffer were unmapped, and silently produced
    // garbage edge_lens otherwise (rows misaligned for every i > 0).
    const size_t D   = static_cast<size_t>(prop_.dimension);
    std::vector<std::vector<float>> adj_dists(N);
#pragma omp parallel for schedule(dynamic, 256)
    for (uint32_t i = 0; i < N; ++i) {
        SoAGraph::NeighborView nbrs = graph_->getNeighbors(i);
        adj_dists[i].resize(nbrs.size());
        const uint16_t* xi = raw_flat_.data() + static_cast<size_t>(i) * D;
        for (size_t k = 0; k < nbrs.size(); ++k) {
            uint32_t j = nbrs.data[k];
            if (j >= N) { adj_dists[i][k] = 0.f; continue; }
            const uint16_t* xj = raw_flat_.data() + static_cast<size_t>(j) * D;
            float d = 0.f;
            for (size_t k2 = 0; k2 < D; ++k2) {
                float a = fp16_to_float(xi[k2]);
                float b = fp16_to_float(xj[k2]);
                float diff = a - b;
                d += diff * diff;
            }
            adj_dists[i][k] = d;
        }
    }
    graph_->buildEdgeLens(adj_dists);
}

// Experimental graph-graft entry point. Replaces the CSR adjacency wholesale
// and rebuilds every edge-derived overlay in the same order as the tail of
// rebuildGraphBruteForce().
void ArcFlareIndex::replaceGraphEdges(const std::vector<std::vector<uint32_t>>& adj) {
    if (!graph_) throw std::runtime_error("replaceGraphEdges: no graph loaded");
    if (adj.size() != graph_->size())
        throw std::runtime_error("replaceGraphEdges: adj.size() != graph size");
    hnsw_upper_.clear();   // B1: graft_hnsw re-attaches the matching hierarchy after this call

    if (prop_.max_edges <= 0) {
        size_t max_deg = 0;
        for (const auto& nbrs : adj) {
            if (nbrs.size() > max_deg) max_deg = nbrs.size();
        }
        prop_.max_edges = static_cast<int>(max_deg);
    }

    graph_->resetEdges(adj);   // clears edge_lens_, invalidates rpq/packed overlays
    graph_->finalizeCSR();

    // FINGER per-edge distances (persisted to edge_lens.bin by saveMultiTier).
    if (!raw_flat_.empty())
        computeEdgeLensFromRaw();

    // RoutingPQ packed neighbor blocks (persisted to mt_routing_pq_store.bin).
    if (has_routing_pq_ && !routing_pq_codes_.empty())
        graph_->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(),
                               routing_pq_norm_sq_.data());

    // SymphonyQG co-located neighbor codes (rebuilt on load(); refresh in-memory).
    try {
        graph_->buildNeighborCodes();
    } catch (const std::bad_alloc&) {
        fprintf(stderr, "[replaceGraphEdges] buildNeighborCodes skipped (OOM)\n");
    }

    // Runtime cluster caches are lazily rebuilt; drop stale state.
    invalidateClusterTables();
}

void ArcFlareIndex::rebuildGraphSelf(int   k_search,
                                   float gamma,
                                   int   n_threads,
                                   float new_alpha,
                                   int   new_max_edges)
{
    hnsw_upper_.clear();   // B1 hierarchy was built for the old graph
    if (new_alpha    > 0.0f) prop_.alpha     = new_alpha;
    if (new_max_edges > 0)   prop_.max_edges = new_max_edges;

    graph_->consolidateOverflow();   // fold online backlinks into CSR before re-pruning
    const size_t N    = graph_->size();
    const int    D    = prop_.dimension;
    const int    words = (D + 63) / 64;

    AlphaRNGPruner pruner(prop_.alpha, prop_.kappa);
    const float   tau  = bq_.tau();

    int rebuild_n_probe = 0;
    {
        const int K_clusters = static_cast<int>(kmeans_ ? kmeans_->num_clusters() : 0);
        if (K_clusters > 0) {
            rebuild_n_probe    = K_clusters;
            rebuild_max_seeds_ = K_clusters;
        }
    }

    SearchParameters rebuild_params =
        buildLegacyParams(k_search + 1, gamma, gamma, /*rerank_factor=*/0, /*max_visits=*/0);
    rebuild_params.n_probe = rebuild_n_probe;
    // Cap per-cluster scoring to N_CLUSTER_SEEDS during rebuild to avoid O(N^2)
    // when n_probe = K_clusters (256 clusters × full membership ~3906 → ~1M per node).
    // Use prop_.n_cluster_seeds if set; fall back to 32 for indices built before this
    // field was added (loaded as 0 via min(stored_size, sizeof(prop)) partial read).
    rebuild_params.cap_cluster_members = (prop_.n_cluster_seeds > 0) ? prop_.n_cluster_seeds : 32;

    // Warm-up: trigger cluster_members_ / cluster_neighbors_ build with the FULL
    // n_probe so cluster_neighbors_ is sized for all K clusters.
    // If we use the default low n_probe (e.g. 3 for L2), call_once will cap
    // cluster_neighbors_ to 4 entries per cluster and subsequent rebuild_params
    // searches will only probe ~5 clusters instead of K.
    if (!raw_flat_.empty()) {
        // Force cluster_members_once_ to fire with rebuild_params (full n_probe).
        invalidateClusterTables();
        std::vector<float> dummy(D);
        const uint16_t* h = raw_flat_.data();
        for (int d = 0; d < D; ++d) dummy[d] = fp16_to_float(h[d]);
        SearchContext wctx;
        search(dummy, rebuild_params, wctx);
    }

    // FINGER: per-edge exact distances (fp32) for buildEdgeLens().
    // Only populated when AF_FINGER_GATE_FACTOR >= 0 and raw_flat_ is available.
    const bool build_edge_lens = (searchConfig().finger_gate_factor >= 0.f) && !raw_flat_.empty();
    std::vector<std::vector<uint32_t>> adj(N);
    std::vector<std::vector<float>> adj_dists(build_edge_lens ? N : 0);

#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads)
#endif
    {
    SearchContext ctx;
#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 512)
#endif
    for (size_t i = 0; i < N; ++i) {
        if (graph_->isTombstone(static_cast<uint32_t>(i))) continue;
        std::vector<float> q(D);
        const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(D);
        for (int d = 0; d < D; ++d) q[d] = fp16_to_float(h[d]);
        auto results = search(q, rebuild_params, ctx);

        std::vector<std::pair<uint32_t, float>> candidates;
        candidates.reserve(results.size());
        for (auto& r : results) {
            if (r.id == static_cast<uint32_t>(i)) continue;
            candidates.push_back({r.id, r.distance});
        }

        std::sort(candidates.begin(), candidates.end(),
            [](const auto& a, const auto& b) { return a.second < b.second; });
        if (static_cast<int>(candidates.size()) > prop_.max_edges)
            candidates.resize(static_cast<size_t>(prop_.max_edges));

        // Build dist_map for FINGER edge length capture (exact fp32 L2² from beam search).
        std::unordered_map<uint32_t, float> dist_map;
        if (build_edge_lens) {
            dist_map.reserve(candidates.size());
            for (auto& c : candidates) dist_map[c.first] = c.second;
        }

        const uint32_t cid_i = graph_->getRecordConstView(static_cast<uint32_t>(i)).centroid_id();

        std::vector<std::pair<uint32_t, float>> in_cluster_cands;
        std::vector<uint32_t> cross_cluster_ids;
        in_cluster_cands.reserve(candidates.size());
        for (auto& c : candidates) {
            const uint32_t cid_c = graph_->getRecordConstView(c.first).centroid_id();
            const float bq_d = signDist(graph_->getNodeSign(static_cast<uint32_t>(i)),
                                        graph_->getNodeSign(c.first), words, D);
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

        // Populate per-edge distances for FINGER.
        if (build_edge_lens) {
            adj_dists[i].reserve(adj[i].size());
            for (uint32_t nbr : adj[i]) {
                auto it = dist_map.find(nbr);
                adj_dists[i].push_back(it != dist_map.end() ? it->second : 0.f);
            }
        }
    }
    }

    rebuild_max_seeds_ = 0;

    graph_->resetEdges(adj);
    if (build_edge_lens) {
        graph_->buildEdgeLens(adj_dists);
        fprintf(stderr, "[rebuildGraphSelf] FINGER edge lens built (N=%zu)\n", N);
    }

    // Rebuild RoutingPQ packed neighbor codes after graph structure changed.
    if (has_routing_pq_)
        graph_->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(),
                               routing_pq_norm_sq_.data());

    int n_ep = std::min(prop_.n_entry_points, static_cast<int>(N));
    entry_points_    = selectEntryPoints(*graph_, n_ep);
    coarse_entry_points_ = entry_points_;

    invalidateClusterTables();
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
void ArcFlareIndex::rebuildGraphBruteForce(int   k_neighbors,
                                           int   n_threads,
                                           float new_alpha,
                                           int   new_max_edges,
                                           int   k_cross,
                                           int   n_check) {
    if (!has_multi_tier_) {
        throw std::runtime_error("rebuildGraphBruteForce requires has_multi_tier_ (call buildMultiTier first)");
    }
    hnsw_upper_.clear();   // B1 hierarchy was built for the old graph
    if (new_alpha    > 0.0f) prop_.alpha     = new_alpha;
    if (new_max_edges > 0)   prop_.max_edges = new_max_edges;

    graph_->consolidateOverflow();   // fold online backlinks into CSR before re-pruning
    const size_t N    = graph_->size();
    const int    D    = prop_.dimension;
    const int    words = (D + 63) / 64;
    const int    max_adj = prop_.max_edges;
    AlphaRNGPruner pruner(prop_.alpha, prop_.kappa);
    const float   tau  = bq_.tau();

    // Build cluster membership: cluster_id → list of node IDs
    const int K = static_cast<int>(kmeans_ ? kmeans_->num_clusters() : 0);
    if (K <= 0) return;

    std::vector<std::vector<uint32_t>> members(K);
    for (uint32_t id = 0; id < static_cast<uint32_t>(N); ++id) {
        if (graph_->isTombstone(id)) continue;
        uint32_t cid = graph_->getRecordConstView(id).centroid_id();
        if (static_cast<int>(cid) < K)
            members[cid].push_back(id);
    }

    // Build tier-2 LUT for each node relative to all others in its cluster.
    // We use the raw_flat_ (fp16) vectors for exact L2/cosine distance when
    // the cluster is small, and fall back to tier-2 ADC for large clusters.
    // This operates on rotated-space residuals via buildMultiTier's tier2_codebook.
    //
    // Per-cluster brute-force: for each (i,j) pair in a cluster,
    // compute pairwise tier-2 ADC distance and collect the top-k_neighbors
    // nearest nodes for each i.

    std::vector<std::vector<uint32_t>> adj(N);

#ifdef _OPENMP
    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1)
#endif
    for (int c = 0; c < K; ++c) {
        const auto& mbrs = members[c];
        const size_t M = mbrs.size();
        if (M == 0) continue;

        // Cache fp32 vectors for this cluster (avoids repeated fp16→fp32 per pair).
        // Memory: cluster_size × D × 4 bytes ≈ 3900 × 128 × 4 = 2 MB/thread — acceptable.
        std::vector<std::vector<float>> vecs(M, std::vector<float>(D));
        for (size_t ii = 0; ii < M; ++ii) {
            uint32_t qi = mbrs[ii];
            if (graph_->isTombstone(qi)) continue;
            const uint16_t* fp = raw_flat_.data() + static_cast<size_t>(qi) * D;
            for (int d = 0; d < D; ++d) vecs[ii][d] = fp16_to_float(fp[d]);
        }

        // For each node, score all other cluster members with exact fp32 L2.
        for (size_t ii = 0; ii < M; ++ii) {
            uint32_t qi = mbrs[ii];
            if (graph_->isTombstone(qi)) continue;

            const int topk = std::min(static_cast<int>(M) - 1, k_neighbors);
            std::vector<std::pair<float, uint32_t>> scores;
            scores.reserve(M - 1);
            for (size_t jj = 0; jj < M; ++jj) {
                if (jj == ii) continue;
                uint32_t qj = mbrs[jj];
                if (graph_->isTombstone(qj)) continue;
                float d = l2_sq(vecs[ii].data(), vecs[jj].data(), D);
                scores.push_back({d, qj});
            }
            if (scores.empty()) continue;

            const int take = std::min(topk, static_cast<int>(scores.size()));
            if (take < static_cast<int>(scores.size())) {
                std::nth_element(scores.begin(), scores.begin() + take, scores.end());
                scores.resize(static_cast<size_t>(take));
            }
            std::sort(scores.begin(), scores.end());

            std::vector<std::pair<uint32_t, float>> cands;
            cands.reserve(scores.size());
            for (auto& [d, id] : scores) cands.push_back({id, d});

            // Prune with exact fp32 L2 distances
            auto dist_fn = [&](uint32_t v, uint32_t u) -> float {
                const uint16_t* vf = raw_flat_.data() + static_cast<size_t>(v) * D;
                const uint16_t* uf = raw_flat_.data() + static_cast<size_t>(u) * D;
                float dist = 0.f;
                for (int d = 0; d < D; ++d) {
                    float diff = fp16_to_float(vf[d]) - fp16_to_float(uf[d]);
                    dist += diff * diff;
                }
                return dist;
            };
            auto pruned = pruner.prune(cands, tau, dist_fn);
            if (static_cast<int>(pruned.size()) > max_adj)
                pruned.resize(static_cast<size_t>(max_adj));
            adj[qi] = std::move(pruned);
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
            for (uint32_t x : adj[v]) if (x == u) { have = true; break; }
            if (!have && static_cast<int>(adj[v].size()) < max_adj * 2)
                adj[v].push_back(u);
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
            uint32_t own_cid = graph_->getRecordConstView(X).centroid_id();
            if (static_cast<int>(own_cid) >= K) continue;
            const auto& mbrs = members[own_cid];
            const uint16_t* xf = raw_flat_.data() + static_cast<size_t>(X) * D;
            // Collect distances to all same-cluster members.
            std::vector<std::pair<float, uint32_t>> nbr_dists;
            nbr_dists.reserve(mbrs.size());
            for (uint32_t Y : mbrs) {
                if (Y == X || graph_->isTombstone(Y)) continue;
                const uint16_t* yf = raw_flat_.data() + static_cast<size_t>(Y) * D;
                float d = 0.f;
                for (int di = 0; di < D; ++di) {
                    float diff = fp16_to_float(xf[di]) - fp16_to_float(yf[di]);
                    d += diff * diff;
                }
                nbr_dists.emplace_back(d, Y);
            }
            if (nbr_dists.empty()) continue;
            const int n_back = std::min(K_back, static_cast<int>(nbr_dists.size()));
            std::partial_sort(nbr_dists.begin(), nbr_dists.begin() + n_back, nbr_dists.end());
            for (int k = 0; k < n_back; ++k) {
                uint32_t Y = nbr_dists[k].second;
                bool have = false;
                for (uint32_t x : adj[Y]) if (x == X) { have = true; break; }
                if (!have && static_cast<int>(adj[Y].size()) < max_adj * 2)
                    adj[Y].push_back(X);
            }
            ++n_fixed;
        }
        if (n_fixed > 0)
            fprintf(stderr, "[rebuildGraphBruteForce] fixed %d zero-in-degree nodes (K_back=%d)\n",
                    n_fixed, K_back);
    }

    // Add cross-cluster navigability edges + finalize graph.
    // Cross-cluster edges are added AFTER the proximity prune so they are not
    // discarded. Without them the graph consists of K disconnected islands and
    // beam search cannot cross cluster boundaries regardless of max_visits.
    {
        // adj2 is an alias view reusing adj data (no copy).
        // We refer to adj directly in the cross-cluster section below.
        auto& adj2 = adj;  // In-place: no separate adj2 allocation

        // Add cross-cluster navigability edges AFTER proximity prune so they survive.
        // Without them the graph consists of K disconnected islands: beam search cannot
        // cross cluster boundaries and rebuildGraphSelf sees recall < 0.35 regardless
        // of n_probe. Strategy: sort each cluster's members by distance to centroid,
        // then for each node attach the centroid-nearest member of its K_cross nearest
        // clusters (by centroid-to-centroid L2). This gives each node high-quality
        // long-range edges that span cluster boundaries.
        {
            const int K_cross = (k_cross > 0) ? k_cross : std::max(4, max_adj / 4);

            // Snapshot adj sizes after intra-cluster prune; anything appended after
            // this boundary is a cross-cluster edge that needs a reverse backlink.
            std::vector<int> pre_cross_size(N, 0);
            for (uint32_t id = 0; id < static_cast<uint32_t>(N); ++id)
                pre_cross_size[id] = static_cast<int>(adj2[id].size());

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
                        float v = fp16_to_float(h[d]) - cc[d]; dist += v * v;
                    }
                    dv.push_back({dist, mid});
                }
                std::sort(dv.begin(), dv.end());
                for (size_t j = 0; j < mbrs.size(); ++j)
                    mbrs[j] = (j < dv.size()) ? dv[j].second : mbrs[j];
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
                    for (int dd = 0; dd < D; ++dd) { float v = cc[dd] - cc2[dd]; d += v*v; }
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
                uint32_t own_cid = graph_->getRecordConstView(id).centroid_id();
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
                        if (d < best_d) { best_d = d; best_id = nid; }
                    }
                    if (best_id == UINT32_MAX) continue;

                    bool dup = false;
                    for (uint32_t x : adj2[id]) if (x == best_id) { dup = true; break; }
                    if (!dup) { adj2[id].push_back(best_id); ++added; }
                }
            }

            // Cross-cluster backlinks disabled: experiments (kn=192/96, nc=128/512)
            // show they degrade recall (0.9729→0.9718/0.9723) by injecting non-optimal
            // edges into adj. The zero-in-degree fix above handles unreachable nodes.
        }

        graph_->resetEdges(adj2);
    }

    // Rebuild FINGER edge_lens after topology change — resetEdges() cleared them.
    // Without this, in-memory search after rebuildGraphBruteForce() runs without
    // the FINGER gate (no edge_lens → FINGER disabled → ef budget wasted on long
    // cross-cluster edges → recall ~0.35 instead of ~0.70 at low n_probe).
    if (!raw_flat_.empty())
        computeEdgeLensFromRaw();

    // Rebuild RoutingPQ packed neighbor codes after graph structure changed.
    if (has_routing_pq_)
        graph_->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(),
                               routing_pq_norm_sq_.data());

    int n_ep = std::min(prop_.n_entry_points, static_cast<int>(N));
    entry_points_    = selectEntryPoints(*graph_, n_ep);
    coarse_entry_points_ = entry_points_;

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
        for (int i = 0; i < D*D; ++i) rot_out[i] = 0.f;
        for (int i = 0; i < D; ++i)   rot_out[i*D+i] = 1.f;
        return;
    }
    // Center: subtract per-dim mean
    std::vector<double> mean(D, 0.0);
    for (int i = 0; i < N; ++i)
        for (int d = 0; d < D; ++d)
            mean[d] += data[i*D+d];
    for (int d = 0; d < D; ++d) mean[d] /= N;

    // Covariance C (D×D symmetric, double precision for stability)
    std::vector<double> C(D*D, 0.0);
    for (int i = 0; i < N; ++i) {
        for (int a = 0; a < D; ++a) {
            double xa = data[i*D+a] - mean[a];
            for (int b = a; b < D; ++b) {
                C[a*D+b] += xa * (data[i*D+b] - mean[b]);
            }
        }
    }
    double inv_n = 1.0 / N;
    for (int a = 0; a < D; ++a)
        for (int b = a; b < D; ++b) {
            C[a*D+b] *= inv_n;
            C[b*D+a]  = C[a*D+b];
        }

    // Jacobi eigendecomposition: R accumulates the rotation (eigenvectors in columns)
    std::vector<double> R(D*D, 0.0);
    for (int i = 0; i < D; ++i) R[i*D+i] = 1.0;

    for (int iter = 0; iter < 200 * D * D; ++iter) {
        // Find largest off-diagonal element
        double max_off = 0.0; int p = 0, q_idx = 1;
        for (int i = 0; i < D; ++i)
            for (int j = i+1; j < D; ++j)
                if (std::abs(C[i*D+j]) > max_off) {
                    max_off = std::abs(C[i*D+j]); p = i; q_idx = j;
                }
        if (max_off < 1e-12) break;

        double theta = 0.5 * std::atan2(2.0*C[p*D+q_idx], C[p*D+p] - C[q_idx*D+q_idx]);
        double cs = std::cos(theta), sn = std::sin(theta);

        // Update C: Givens rotation on rows/cols p and q_idx
        double Cpp = cs*cs*C[p*D+p] + 2*cs*sn*C[p*D+q_idx] + sn*sn*C[q_idx*D+q_idx];
        double Cqq = sn*sn*C[p*D+p] - 2*cs*sn*C[p*D+q_idx] + cs*cs*C[q_idx*D+q_idx];
        C[p*D+p] = Cpp; C[q_idx*D+q_idx] = Cqq; C[p*D+q_idx] = C[q_idx*D+p] = 0.0;
        for (int i = 0; i < D; ++i) {
            if (i == p || i == q_idx) continue;
            double aip = C[i*D+p], aiq = C[i*D+q_idx];
            C[i*D+p] = C[p*D+i] = cs*aip + sn*aiq;
            C[i*D+q_idx] = C[q_idx*D+i] = -sn*aip + cs*aiq;
        }
        // Accumulate rotation: R = R * G
        for (int i = 0; i < D; ++i) {
            double rip = R[i*D+p], riq = R[i*D+q_idx];
            R[i*D+p]     = cs*rip + sn*riq;
            R[i*D+q_idx] = -sn*rip + cs*riq;
        }
    }

    // Sort columns of R by descending eigenvalue (diagonal of C)
    std::vector<int> idx(D);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(),
                     [&](int a, int b){ return C[a*D+a] > C[b*D+b]; });

    // Write R^T into rot_out (row j = j-th eigenvector = column idx[j] of R)
    for (int j = 0; j < D; ++j)
        for (int i = 0; i < D; ++i)
            rot_out[j*D+i] = (float)R[i*D+idx[j]];
}

// ---------------------------------------------------------------------------
// buildMultiTier
//
// Offline construction of all multi-tier ADC structures from raw_flat_ vectors.
// Flow: SRHT rotation → KMeans coarse quantizer → tier-2 PQ (K=256) training →
//       RoutingPQ (K=16) training → SQ8 encoding → VectorRecord fill →
//       graph_->buildRoutingPQ() packed neighbor-code store.
//
// After this call, has_multi_tier_ == true and search() will use the ADC path.
// ---------------------------------------------------------------------------
void ArcFlareIndex::buildMultiTier() {
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());

    // Fold online-inserted backlinks into the CSR before building overlays (RoutingPQ,
    // packed nodes, neighbor codes) — all of which are derived from getNeighbors().
    graph_->consolidateOverflow();
    const size_t N = graph_->size();
    const int    D = prop_.dimension;

    is_angular_ = (prop_.metric == MetricType::Angular ||
                   prop_.metric == MetricType::Cosine);
    is_inner_product_ = (prop_.metric == MetricType::InnerProduct);
    if (m_pq_ <= 0) m_pq_ = 16;
    d_eff_ = D;
    // Round up to the next power-of-2 so SRHT apply() output spans the full rotation.
    // SRHT internally pads input to next-pow2, so d_eff_ must match that size;
    // truncating to a smaller multiple of 64 would discard the last (pow2−D) dimensions
    // after rotation, losing information spread across the full d_eff_ by the transform.
    // GIST-960: next pow2 = 1024 → d_eff_=1024 (benchmarked ceiling=0.9731).
    while (d_eff_ & (d_eff_ - 1)) ++d_eff_;
    // Ensure D_sub >= 8 for meaningful PQ quantization.
    // GloVe-25 (d_eff=32) with m_pq=16 gives D_sub=2 which is too coarse;
    // cap to m_pq=4 (D_sub=8) in that case.
    if (m_pq_ > 0 && d_eff_ / m_pq_ < 8) {
        m_pq_ = std::max(1, d_eff_ / 8);
    }
    if (routing_pq_m_ <= 0) {
        // Target D_sub=16 per routing subspace (routing_pq_m = d_eff/8, capped at 64).
        // Empirically on GIST-960 K=256: routing_pq_m=64 (D_sub=16) @ ceiling=0.9731.
        // Larger D_sub (e.g. D_sub=64 via routing_pq_m=16) gives recall=0.9704 — worse,
        // because routing K=16 (4-bit) codebook is too coarse for large D_sub.
        routing_pq_m_ = std::max(1, std::min(d_eff_ / 8, 64));
    }
    // RoutingPQ is always built: it provides coarse_dist for seeding precision.
    // For small d_eff (< 128), BeamPool (use_batch) is disabled at search time
    // because it explores far fewer nodes than cand_q at equal ef.  We still
    // need RoutingPQ here for accurate coarse-dist seeding (especially angular).
    const bool build_routing_pq = true;

    const int D_sub_t2  = d_eff_ / m_pq_;
    const int D_sub_rpq = d_eff_ / routing_pq_m_;
    rpq_raw_space_    = false;
    rpq_residual_     = false;
    rpq_raw_centroids_.clear();
    clearRpqRawCentroidCaches();
    routing_pq_d_sub_ = D_sub_rpq;

    fprintf(stderr, "[buildMultiTier] N=%zu D=%d d_eff=%d m_pq=%d D_sub_t2=%d routing_pq_m=%d D_sub_rpq=%d\n",
            N, D, d_eff_, m_pq_, D_sub_t2, routing_pq_m_, D_sub_rpq);

    // Step 1: SRHT rotation of all stored vectors (using d_eff_ which is power-of-2)
    srht_ = std::make_unique<SRHT>(d_eff_, 42ULL);
    std::vector<float> all_rotated((size_t)N * d_eff_);
    {
        // Zero-pad input to d_eff_ when D < d_eff_ (non-power-of-2 original D).
        std::vector<float> tmp(d_eff_, 0.f);
        for (size_t i = 0; i < N; ++i) {
            if (graph_->isTombstone((uint32_t)i)) {
                std::fill(all_rotated.data() + i*d_eff_, all_rotated.data() + (i+1)*d_eff_, 0.f);
                continue;
            }
            const uint16_t* h = raw_flat_.data() + i * D;
            for (int d = 0; d < D; ++d) tmp[d] = fp16_to_float(h[d]);
            if (d_eff_ > D) std::fill(tmp.data() + D, tmp.data() + d_eff_, 0.f);
            srht_->apply(tmp.data(), all_rotated.data() + i * d_eff_);
        }
    }
    fprintf(stderr, "[buildMultiTier] SRHT rotation done\n");

    // Step 2: Train KMeans coarse quantizer
    const int K_clusters = (prop_.k_clusters > 0)
        ? prop_.k_clusters
        : std::max(256, std::min((int)(N / 1000), 4000000));
    fprintf(stderr, "[buildMultiTier] Training KMeans K=%d on %zu vectors...\n", K_clusters, N);
    kmeans_ = std::make_unique<KMeansCentering>(K_clusters, d_eff_, 0);
    kmeans_->train(all_rotated.data(), N, 262144, 25, /*spherical=*/is_angular_);
    kmeans_->buildCoarseQuantizer();
    fprintf(stderr, "[buildMultiTier] KMeans done\n");

    // Step 3: Identity PCA (d_eff_ == D, no projection)
    {
        pca_ = std::make_unique<PCAProjector>(D, d_eff_, 0);
        std::vector<float> comp((size_t)d_eff_ * D, 0.f);
        for (int i = 0; i < std::min(D, d_eff_); ++i) comp[(size_t)i * D + i] = 1.f;
        std::vector<float> mean(D, 0.f);
        std::vector<float> eig(d_eff_, 1.f);
        pca_->set_state(std::move(comp), std::move(mean), std::move(eig));
    }

    // Step 4: Allocate VectorRecord store (tier1_n=d_eff_/8 sign bytes, tier2_n=m_pq_ PQ bytes)
    // Use d_eff_ (power-of-2) so sign bits cover all SRHT-rotated dimensions evenly.
    const int tier1_n = d_eff_ / 8;
    const int tier2_n = m_pq_;
    graph_->reserveVrecords(N, tier1_n, tier2_n);

    // Step 5: Train tier-2 PQ codebook (K=256)
    fprintf(stderr, "[buildMultiTier] Training tier-2 PQ (M=%d K=256 D_sub=%d)...\n",
            m_pq_, D_sub_t2);
    tier2_codebook_.resize((size_t)m_pq_ * 256 * D_sub_t2);
    {
        std::vector<float> sub_s((size_t)N * D_sub_t2);
        for (int s = 0; s < m_pq_; ++s) {
            for (size_t i = 0; i < N; ++i) {
                const float* xr = all_rotated.data() + i * d_eff_;
                std::copy(xr + s * D_sub_t2, xr + (s + 1) * D_sub_t2,
                          sub_s.data() + i * D_sub_t2);
            }
            KMeansCentering km(256, D_sub_t2, (uint64_t)s);
            km.train(sub_s.data(), N, 262144, 25);
            const float* c = km.centroids_data().data();
            std::copy(c, c + (size_t)256 * D_sub_t2,
                      tier2_codebook_.data() + (size_t)s * 256 * D_sub_t2);
        }
    }
    tier2_codebook_T_.resize(tier2_codebook_.size());
    build_tier2_codebook_T(tier2_codebook_.data(), m_pq_, 256, D_sub_t2,
                           tier2_codebook_T_.data());
    fprintf(stderr, "[buildMultiTier] Tier-2 PQ done\n");

    // BAPQ: variance-based dimension permutation for RoutingPQ subspace assignment.
    // High-variance dims get dedicated subspaces → lower quantization error.
    // Applied only when AF_BAPQ is on and RoutingPQ will be built.
    if (bapq_build && build_routing_pq) {
        std::vector<double> mean(d_eff_, 0.0), var(d_eff_, 0.0);
        for (size_t i = 0; i < N; ++i) {
            const float* xr = all_rotated.data() + i * d_eff_;
            for (int d = 0; d < d_eff_; ++d) mean[d] += xr[d];
        }
        for (int d = 0; d < d_eff_; ++d) mean[d] /= (double)N;
        for (size_t i = 0; i < N; ++i) {
            const float* xr = all_rotated.data() + i * d_eff_;
            for (int d = 0; d < d_eff_; ++d) {
                double v = xr[d] - mean[d]; var[d] += v * v;
            }
        }
        bapq_perm_.resize(d_eff_);
        std::iota(bapq_perm_.begin(), bapq_perm_.end(), 0);
        std::stable_sort(bapq_perm_.begin(), bapq_perm_.end(),
                         [&](int a, int b){ return var[a] > var[b]; });
        fprintf(stderr, "[buildMultiTier] BAPQ: variance-sorted %d dims for RoutingPQ\n", d_eff_);
    }

    // Step 6: Train RoutingPQ codebook (K=16) — only for d_eff >= 128
    if (build_routing_pq) {
    fprintf(stderr, "[buildMultiTier] Training RoutingPQ (M=%d K=16 D_sub=%d)...\n",
            routing_pq_m_, D_sub_rpq);
    routing_pq_codebook_.resize((size_t)routing_pq_m_ * ROUTING_PQ_K * D_sub_rpq);
    {
        std::vector<float> sub_s((size_t)N * D_sub_rpq);
        if (saq_build) {
            saq_rots_.resize((size_t)routing_pq_m_ * D_sub_rpq * D_sub_rpq);
        }
        std::vector<float> tmp(saq_build ? D_sub_rpq : 0);
        // AF_RPQ_ANISO_POWER > 0 uses per-sample weight = ||x_sub||^(2*power).
        const float aniso_power = env_float("AF_RPQ_ANISO_POWER", 0.0f);
        std::vector<float> wsub(aniso_power > 0.0f ? N : 0, 0.f);
        for (int s = 0; s < routing_pq_m_; ++s) {
            for (size_t i = 0; i < N; ++i) {
                const float* xr = all_rotated.data() + i * d_eff_;
                if (bapq_perm_.empty()) {
                    std::copy(xr + s * D_sub_rpq, xr + (s + 1) * D_sub_rpq,
                              sub_s.data() + i * D_sub_rpq);
                } else {
                    float* dst = sub_s.data() + i * D_sub_rpq;
                    for (int k = 0; k < D_sub_rpq; ++k)
                        dst[k] = xr[bapq_perm_[s * D_sub_rpq + k]];
                }
            }
            // SAQ: compute per-subspace PCA rotation (R^T) and rotate sub_s in-place
            if (saq_build) {
                float* R_T = saq_rots_.data() + (size_t)s * D_sub_rpq * D_sub_rpq;
                pca_subspace(sub_s.data(), (int)N, D_sub_rpq, R_T);
                for (size_t i = 0; i < N; ++i) {
                    float* v = sub_s.data() + i * D_sub_rpq;
                    for (int j = 0; j < D_sub_rpq; ++j) {
                        float acc = 0.f;
                        for (int k = 0; k < D_sub_rpq; ++k)
                            acc += R_T[j * D_sub_rpq + k] * v[k];
                        tmp[j] = acc;
                    }
                    std::copy(tmp.begin(), tmp.end(), v);
                }
            }
            KMeansCentering km(ROUTING_PQ_K, D_sub_rpq, (uint64_t)(s + 1000));
            const float* sd = sub_s.data();
            if (aniso_power > 0.0f) {
                for (size_t i = 0; i < N; ++i) {
                    float nrm2 = 0.f;
                    const float* v = sd + i * D_sub_rpq;
                    for (int d = 0; d < D_sub_rpq; ++d) nrm2 += v[d] * v[d];
                    wsub[i] = (aniso_power == 1.0f) ? nrm2
                                                     : std::pow(nrm2, aniso_power);
                }
                km.train_weighted(sd, N, wsub.data(), 262144, 25);
            } else {
                km.train(sd, N, 262144, 25);
            }
            const float* c = km.centroids_data().data();
            std::copy(c, c + (size_t)ROUTING_PQ_K * D_sub_rpq,
                      routing_pq_codebook_.data() + (size_t)s * ROUTING_PQ_K * D_sub_rpq);
        }
        if (saq_build)
            fprintf(stderr, "[buildMultiTier] SAQ: per-subspace PCA rotation done (M=%d D_sub=%d)\n",
                    routing_pq_m_, D_sub_rpq);
        if (aniso_power > 0.0f)
            fprintf(stderr, "[buildMultiTier] RoutingPQ anisotropic (power=%.2f) done\n", aniso_power);
    }
    routing_pq_codebook_T_.resize(routing_pq_codebook_.size());
    build_tier2_codebook_T(routing_pq_codebook_.data(), routing_pq_m_, ROUTING_PQ_K, D_sub_rpq,
                           routing_pq_codebook_T_.data());
    fprintf(stderr, "[buildMultiTier] RoutingPQ done\n");
    rebuildCentroidRPQSpace();
    } else {
        routing_pq_codebook_.clear();
        routing_pq_codebook_T_.clear();
        centroid_rpq_ip_.clear();
        fprintf(stderr, "[buildMultiTier] RoutingPQ skipped (d_eff=%d < 128)\n", d_eff_);
    }

    // Step 7: Allocate SQ8, RoutingPQ, and global sign code arrays
    const int sq8_dim = (d_eff_ + 63) & ~63;
    sq8_dim_align_ = sq8_dim;
    sq8_codes_.assign((size_t)N * sq8_dim, int8_t(0));
    sq8_max_.assign(N, 0.f);
    sq8_norm_.assign(N, 0.f);
    if (sq4_routing_build) {
        const int raw4 = (d_eff_ + 1) / 2;
        sq4Alloc((size_t)N, (raw4 + 15) & ~15);
    }
    if (sq2_routing_build) {
        const int raw2 = (d_eff_ + 3) / 4;
        sq2_stride_ = (raw2 + 15) & ~15;
        sq2_codes_.assign((size_t)N * sq2_stride_, uint8_t(0));
        sq2_meta_.assign(N, {0.f, 0.f, 0.f, 0.f});
    }
    if (build_routing_pq) {
        routing_pq_codes_.assign((size_t)N * routing_pq_m_, uint8_t(0));
        routing_pq_norm_sq_.assign(N, 0.f);
    } else {
        routing_pq_codes_.clear();
        routing_pq_norm_sq_.clear();
    }
    // Step 8: Encode all live nodes
    fprintf(stderr, "[buildMultiTier] Encoding %zu vectors...\n", N);

    // Lambda to find nearest K=256 centroid in a subspace (for tier-2 PQ encoding)
    auto encode_k256 = [&](const float* sv, int s) -> uint8_t {
        const float* cb = tier2_codebook_.data() + (size_t)s * 256 * D_sub_t2;
        float best_d = std::numeric_limits<float>::max();
        int   best_c = 0;
        for (int c = 0; c < 256; ++c) {
            const float* cp = cb + c * D_sub_t2;
            float d = 0.f;
            for (int dd = 0; dd < D_sub_t2; ++dd) {
                float df = sv[dd] - cp[dd];
                d += df * df;
            }
            if (d < best_d) { best_d = d; best_c = c; }
        }
        return (uint8_t)best_c;
    };

    // B3 Phase 1: per-vector RaBitQ x_over_x0, written inside the encode loop (distinct index
    // per iteration ⇒ safe under omp parallel). Tombstones keep 0 (never queried). Saved to
    // mt_rabitq_x0.bin (meta_version 5); absence ⇒ constant √(π/2) fallback at load.
    rabitq_x0_.assign(N, 0.f);
    has_rabitq_x0_ = true;

#ifdef _OPENMP
    #pragma omp parallel
    {
    std::vector<float> res(d_eff_);
    std::vector<float> rpq_sub(bapq_perm_.empty() ? 0 : D_sub_rpq);
    std::vector<float> saq_sub(saq_rots_.empty() ? 0 : D_sub_rpq);
    #pragma omp for schedule(dynamic, 1024)
#else
    {
    std::vector<float> res(d_eff_);
    std::vector<float> rpq_sub(bapq_perm_.empty() ? 0 : D_sub_rpq);
    std::vector<float> saq_sub(saq_rots_.empty() ? 0 : D_sub_rpq);
#endif
    for (size_t i = 0; i < N; ++i) {
        if (graph_->isTombstone((uint32_t)i)) continue;

        const float* xrot = all_rotated.data() + i * d_eff_;

        // Centroid assignment and residual
        uint32_t cid = kmeans_->nearest_public(xrot);
        kmeans_->get_residual(xrot, cid, res.data());

        float res_nsq = 0.f;
        for (int d = 0; d < d_eff_; ++d) res_nsq += res[d] * res[d];

        // Fill VectorRecord
        auto rec = graph_->getRecordMutView((uint32_t)i);

        // tier1: one sign bit per residual dimension (d_eff_ bits)
        std::fill(rec.tier1(), rec.tier1() + tier1_n, uint8_t(0));
        for (int b = 0; b < d_eff_; ++b)
            if (res[b] > 0.f) rec.tier1()[b >> 3] |= (uint8_t)(1u << (b & 7));

        // tier2: K=256 PQ code per subspace (8-bit)
        for (int s = 0; s < m_pq_; ++s)
            rec.tier2()[s] = encode_k256(res.data() + s * D_sub_t2, s);

        rec.set_norm_fp16(float_to_fp16(std::sqrt(res_nsq)));
        rec.set_centroid_id(cid);

        // B3 Phase 1: x_over_x0 = √d_eff·‖res‖₂²/‖res‖₁ from the SAME residual the tier-1 sign
        // code encodes (closed form; 0 for centroid-coincident points). See AsymDist.hpp.
        // Round-trip through fp16 immediately so the in-memory value equals the post-save/load
        // value (the sidecar stores fp16) — the estimator/gate is then bit-identical whether the
        // index is freshly built or reloaded.
        rabitq_x0_[i] = fp16_to_float(float_to_fp16(rabitq_x_over_x0(res.data(), d_eff_)));

        // RoutingPQ codes (K=16) on SRHT-rotated vector (only when build_routing_pq)
        if (build_routing_pq) {
            float rpq_nsq = 0.f;
            for (int s = 0; s < routing_pq_m_; ++s) {
                const float* cb = routing_pq_codebook_.data() + (size_t)s * ROUTING_PQ_K * D_sub_rpq;
                float recon_nsq = 0.f;
                // Determine subspace input: BAPQ permutation (if enabled) then SAQ rotation
                const float* sv;
                if (bapq_perm_.empty()) {
                    sv = xrot + s * D_sub_rpq;
                } else {
                    for (int k = 0; k < D_sub_rpq; ++k)
                        rpq_sub[k] = xrot[bapq_perm_[s * D_sub_rpq + k]];
                    sv = rpq_sub.data();
                }
                if (!saq_rots_.empty()) {
                    const float* R_T = saq_rots_.data() + (size_t)s * D_sub_rpq * D_sub_rpq;
                    for (int j = 0; j < D_sub_rpq; ++j) {
                        float acc = 0.f;
                        for (int k = 0; k < D_sub_rpq; ++k)
                            acc += R_T[j * D_sub_rpq + k] * sv[k];
                        saq_sub[j] = acc;
                    }
                    sv = saq_sub.data();
                }
                routing_pq_codes_[i * routing_pq_m_ + s] = gpq4_encode_sub(sv, cb, D_sub_rpq, recon_nsq);
                rpq_nsq += recon_nsq;
            }
            routing_pq_norm_sq_[i] = rpq_nsq;
        }

        // SQ8 encoding: encodes full SRHT-rotated vector; nsq used for global_sign norm.
        float nsq = 0.f;
        for (int d = 0; d < d_eff_; ++d) nsq += xrot[d] * xrot[d];
        sq8_norm_[i] = nsq;
        sq8_max_[i]  = sq8_encode_sym(xrot, sq8_codes_.data() + i * sq8_dim, d_eff_);

        if (sq4_routing_build) {
            auto [mn, rng, sum_sq] = sq4_encode_asym(xrot, sq4CodesAt((uint32_t)i), d_eff_);
            SQ4Meta& sm = sq4MetaAt((uint32_t)i);
            sm.min = mn; sm.max = rng; sm.norm = sum_sq; sm.inv15 = rng / 15.f;
        }
        if (sq2_routing_build) {
            auto [mn2, rng2, sum_sq2] = sq2_encode_asym(xrot, sq2_codes_.data() + i * sq2_stride_, d_eff_);
            sq2_meta_[i] = {mn2, rng2, sum_sq2, rng2 / 3.f};
        }

    }
    }
    fprintf(stderr, "[buildMultiTier] Encoding done\n");

    // Step 9: Build contiguous routing PQ neighbor-code store in graph
    if (build_routing_pq) {
        graph_->buildRoutingPQ(routing_pq_m_, routing_pq_codes_.data(), routing_pq_norm_sq_.data());
        // Preserve per-node RoutingPQ availability even when graph has 0 edges prior to HNSW graft / ScanTier.
        has_routing_pq_ = !routing_pq_codes_.empty() && !routing_pq_codebook_.empty();
    } else {
        has_routing_pq_ = false;
    }
    has_global_pq_  = false;
    has_sq8_        = !sq8_codes_.empty();
    has_sq4_        = sq4_routing_build && !sq4_rec_.empty();
    has_sq2_        = sq2_routing_build && !sq2_codes_.empty();
    clearSQ4U();   // sq4u codebook/codes were derived from the previous xrot encoding: stale (rebuild with buildSQ4U())
    // Step 10: Reset lazy cluster structures
    invalidateClusterTables();
    coarse_entry_points_ = entry_points_;

    has_multi_tier_ = true;
    fprintf(stderr, "[buildMultiTier] Done. has_routing_pq=%d has_sq8=%d\n",
            (int)has_routing_pq_, (int)has_sq8_);
}

// ---------------------------------------------------------------------------
// rebuildRoutingPQ
//
// Re-trains the RoutingPQ codebook and re-encodes all nodes with a new
// routing_pq_m without touching KMeans, tier-2 PQ, SQ8, or graph edges.
// Useful for experimenting with D_sub granularity (e.g. 64 vs 16) after
// a full buildMultiTier, without paying the full KMeans re-training cost.
// ---------------------------------------------------------------------------
void ArcFlareIndex::rebuildRoutingPQ(int new_routing_pq_m, float avq_threshold,
                                     bool raw_space, bool residual) {
    if (!has_multi_tier_)
        throw std::runtime_error("rebuildRoutingPQ requires buildMultiTier first");
    if (residual) {
        if (!is_angular_ && !is_inner_product_)
            throw std::invalid_argument("rebuildRoutingPQ: residual mode only supported for angular/inner_product metrics");
        raw_space = true;
    }

    // Fold online-inserted backlinks into the CSR before rebuilding RPQ blocks
    // (buildRoutingPQ reads offsets_/edge_ids_ directly) so the packed neighbor
    // codes match the live graph topology.
    graph_->consolidateOverflow();
    const size_t N = graph_->size();
    const int D = (int)(raw_flat_.size() / N);

    if (new_routing_pq_m > 0) routing_pq_m_ = new_routing_pq_m;
    else if (raw_space)       routing_pq_m_ = std::max(1, (D + 1) / 2);
    if (routing_pq_m_ <= 0)   routing_pq_m_ = std::max(1, std::min(d_eff_ / 8, 64));

    rpq_raw_space_ = raw_space;
    rpq_residual_  = residual;
    rpq_raw_centroids_.clear();
    clearRpqRawCentroidCaches();
    const int D_sub_rpq = raw_space
        ? std::max(1, (D + routing_pq_m_ - 1) / routing_pq_m_)
        : (d_eff_ / routing_pq_m_);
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
                const uint32_t cid = graph_->getRecordConstView(static_cast<uint32_t>(i)).centroid_id();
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
                const uint32_t cid = graph_->getRecordConstView(static_cast<uint32_t>(i)).centroid_id();
                const float* cc = (cid < K_res) ? (rpq_raw_centroids_.data() + static_cast<size_t>(cid) * rpq_dim) : nullptr;
                const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(D);
                for (int s = 0; s < routing_pq_m_; ++s) {
                    float* dst = sub_data[s].data() + i * static_cast<size_t>(D_sub_rpq);
                    float* odst = orig_sub_data.empty() ? nullptr : (orig_sub_data[s].data() + i * static_cast<size_t>(D_sub_rpq));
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
                    for (int k = 0; k < D_sub_rpq && (d0 + k) < D; ++k)
                        dst[k] = fp16_to_float(h[d0 + k]);
                }
            }
        }
    } else {
        // Re-apply SRHT rotation using the same srht_ as buildMultiTier.
        std::vector<float> all_rotated((size_t)N * d_eff_);
        {
            std::vector<float> tmp(d_eff_, 0.f);
            for (size_t i = 0; i < N; ++i) {
                if (!alive[i]) {
                    std::fill(all_rotated.data() + i*d_eff_,
                              all_rotated.data() + (i+1)*d_eff_, 0.f);
                    continue;
                }
                const uint16_t* h = raw_flat_.data() + i * D;
                for (int d = 0; d < D; ++d) tmp[d] = fp16_to_float(h[d]);
                if (d_eff_ > D) std::fill(tmp.data() + D, tmp.data() + d_eff_, 0.f);
                srht_->apply(tmp.data(), all_rotated.data() + i * d_eff_);
            }
        }

        if (bapq_perm_.empty() && bapq_build) {
            std::vector<double> mean(d_eff_, 0.0), var(d_eff_, 0.0);
            size_t nlive = 0;
            for (size_t i = 0; i < N; ++i) {
                if (!alive[i]) continue;
                const float* xr = all_rotated.data() + i * d_eff_;
                for (int d = 0; d < d_eff_; ++d) mean[d] += xr[d];
                ++nlive;
            }
            if (nlive > 0) { for (int d = 0; d < d_eff_; ++d) mean[d] /= (double)nlive; }
            for (size_t i = 0; i < N; ++i) {
                if (!alive[i]) continue;
                const float* xr = all_rotated.data() + i * d_eff_;
                for (int d = 0; d < d_eff_; ++d) { double v = xr[d] - mean[d]; var[d] += v * v; }
            }
            bapq_perm_.resize(d_eff_);
            std::iota(bapq_perm_.begin(), bapq_perm_.end(), 0);
            std::stable_sort(bapq_perm_.begin(), bapq_perm_.end(),
                             [&](int a, int b){ return var[a] > var[b]; });
        }

        for (size_t i = 0; i < N; ++i) {
            if (!alive[i]) continue;
            const float* xr = all_rotated.data() + i * d_eff_;
            for (int s = 0; s < routing_pq_m_; ++s) {
                float* dst = sub_data[s].data() + i * (size_t)D_sub_rpq;
                if (bapq_perm_.empty())
                    std::copy(xr + s * D_sub_rpq, xr + (s + 1) * D_sub_rpq, dst);
                else
                    for (int k = 0; k < D_sub_rpq; ++k) dst[k] = xr[bapq_perm_[s * D_sub_rpq + k]];
            }
        }

        if (saq_build) {
            saq_rots_.assign((size_t)routing_pq_m_ * D_sub_rpq * D_sub_rpq, 0.f);
            std::vector<float> tmp(D_sub_rpq);
            for (int s = 0; s < routing_pq_m_; ++s) {
                float* R_T = saq_rots_.data() + (size_t)s * D_sub_rpq * D_sub_rpq;
                pca_subspace(sub_data[s].data(), (int)N, D_sub_rpq, R_T);
                for (size_t i = 0; i < N; ++i) {
                    if (!alive[i]) continue;
                    float* v = sub_data[s].data() + i * (size_t)D_sub_rpq;
                    for (int j = 0; j < D_sub_rpq; ++j) {
                        float acc = 0.f;
                        for (int k = 0; k < D_sub_rpq; ++k) acc += R_T[j * D_sub_rpq + k] * v[k];
                        tmp[j] = acc;
                    }
                    std::copy(tmp.begin(), tmp.end(), v);
                }
            }
        } else {
            saq_rots_.clear();
        }
    }

    // Train + encode. avq_threshold=NaN → historical per-subspace min-L2 (bit-identical to
    // plain k-means on this data). Otherwise → ScaNN score-aware AVQ (T = avq_threshold).
    if (std::isnan(avq_threshold)) {
        rpq_train_minL2(sub_data, N, routing_pq_m_, D_sub_rpq, ROUTING_PQ_K, routing_pq_codebook_);
        rpq_encode_minL2(sub_data, N, routing_pq_m_, D_sub_rpq, ROUTING_PQ_K,
                         routing_pq_codebook_, alive, routing_pq_codes_, routing_pq_norm_sq_);
    } else {
        avq_train_and_assign(sub_data, N, routing_pq_m_, D_sub_rpq, ROUTING_PQ_K, avq_threshold,
                             alive, routing_pq_codebook_, routing_pq_codes_, routing_pq_norm_sq_,
                             /*seed=*/12345ull, /*train_rounds=*/10, /*final_rounds=*/3,
                             /*max_train=*/262144,
                             orig_sub_data.empty() ? nullptr : &orig_sub_data);
        fprintf(stderr, "[rebuildRoutingPQ] AVQ done (T=%.3f eta=%.3f, d_used=%d)\n",
                avq_threshold, avq_eta(routing_pq_m_ * D_sub_rpq, avq_threshold),
                routing_pq_m_ * D_sub_rpq);
    }

    routing_pq_codebook_T_.resize(routing_pq_codebook_.size());
    build_tier2_codebook_T(routing_pq_codebook_.data(), routing_pq_m_, ROUTING_PQ_K, D_sub_rpq,
                           routing_pq_codebook_T_.data());

    // Rebuild the contiguous neighbor-code store in the graph.
    graph_->buildRoutingPQ(routing_pq_m_, routing_pq_codes_.data(), routing_pq_norm_sq_.data());
    has_routing_pq_ = !routing_pq_codes_.empty() && !routing_pq_codebook_.empty();

    // cluster_local_blocks_ depends on routing_pq_codes_: invalidate so it is
    // rebuilt on the next search call with the updated codes.
    invalidateClusterTables();

    fprintf(stderr, "[rebuildRoutingPQ] Done. routing_pq_m=%d has_routing_pq=%d\n",
            routing_pq_m_, (int)has_routing_pq_);
}

void ArcFlareIndex::retrainKMeans(int new_k_clusters) {
    if (!has_multi_tier_ || !srht_ || raw_flat_.empty() || !graph_)
        throw std::runtime_error("retrainKMeans requires loaded multi-tier index with raw_flat_");
    if (new_k_clusters < 1)
        throw std::invalid_argument("retrainKMeans requires new_k_clusters >= 1");

    const size_t N = graph_->size();
    const int D = prop_.dimension;
    std::vector<float> all_rotated((size_t)N * d_eff_, 0.f);
    std::vector<float> live_rotated;
    live_rotated.reserve((size_t)N * d_eff_);
    {
        std::vector<float> tmp(d_eff_, 0.f);
        for (size_t i = 0; i < N; ++i) {
            if (graph_->isTombstone((uint32_t)i)) continue;
            const uint16_t* h = raw_flat_.data() + i * (size_t)D;
            for (int d = 0; d < D; ++d) tmp[d] = fp16_to_float(h[d]);
            if (d_eff_ > D) std::fill(tmp.data() + D, tmp.data() + d_eff_, 0.f);
            float* dst = all_rotated.data() + i * (size_t)d_eff_;
            srht_->apply(tmp.data(), dst);
            live_rotated.insert(live_rotated.end(), dst, dst + d_eff_);
        }
    }
    const size_t n_live = live_rotated.size() / (size_t)d_eff_;
    prop_.k_clusters = new_k_clusters;
    kmeans_ = std::make_unique<KMeansCentering>(static_cast<uint32_t>(new_k_clusters), d_eff_, 0);
    const float km_bal = []() -> float {
        const char* s = getenv("AF_KM_BALANCE");
        return s ? static_cast<float>(atof(s)) : 0.0f;
    }();
    const int km_iters = (km_bal > 0.0f) ? 35 : 25;
    kmeans_->train(live_rotated.data(), n_live, std::min<size_t>(n_live, 2000000),
                   km_iters, /*spherical=*/is_angular_, km_bal);
    if (n_live > 0) (void)kmeans_->nearest_fp16(all_rotated.data());
    kmeans_->buildCoarseQuantizer();

    if (graph_->hasVrecords()) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static, 4096)
#endif
        for (size_t i = 0; i < N; ++i) {
            if (graph_->isTombstone((uint32_t)i)) continue;
            const uint32_t cid = kmeans_->nearest_fp16(all_rotated.data() + i * (size_t)d_eff_);
            graph_->getRecordMutView((uint32_t)i).set_centroid_id(cid);
        }
    }
    has_soar_ = false;
    secondary_cid_.clear();
    rpq_residual_ = false;
    rpq_raw_centroids_.clear();
    clearRpqRawCentroidCaches();
    invalidateClusterTables();
    fprintf(stderr, "[retrainKMeans] K=%d spherical=%d n_live=%zu done\n",
            new_k_clusters, (int)is_angular_, n_live);
}

// ---------------------------------------------------------------------------
// rebuildCentroidRPQSpace
//
// Pre-compute centroid_rpq_ip_[K × M × 16]:
//   centroid_rpq_ip_[c * M * 16 + s * 16 + k] = IP(c_sub_s[c], cb_sub_s[k])
// where centroids and codebook vectors are in the same RoutingPQ input space
// (after BAPQ permutation and SAQ per-subspace rotation).
//
// Used at seeding time:
//   dist_adj[i] = routing_pq_ip_scratch[i] + 2 * centroid_rpq_ip_[cid_p * M * 16 + i]
// This retains only the k-dependent cross-term of ||(q - c) - cb||².
// ---------------------------------------------------------------------------
void ArcFlareIndex::rebuildCentroidRPQSpace() {
    // NOTE: centroid_rpq_ip_ is intentionally disabled.
    //
    // Residual seeding (adjusting the LUT by +2*IP(c, cb[k])) only improves recall
    // when the RoutingPQ codebook is trained on per-cluster residuals (x - centroid),
    // as in IVF-PQ. ArcFlare's RoutingPQ uses a global codebook (cb[code] ≈ x), so
    // the adjustment distorts the scoring: it approximates ||(q-c) - x||² instead of
    // ||q - x||², hurting recall. Clear and return without computation.
    centroid_rpq_ip_.clear();
}

// ---------------------------------------------------------------------------
// buildSQ4SQ2Only: reconstruct xrot from existing SQ8 codes, encode sq4/sq2.
void ArcFlareIndex::buildSQ4SQ2Only() {
    if (!has_sq8_ || sq8_codes_.empty())
        throw std::runtime_error("buildSQ4SQ2Only: SQ8 must be built first (call loadMultiTier)");

    // N must span the full node-id space (graph_->size()), not activeCount():
    // sq4_codes_/sq4_meta_ are indexed by node id, and tombstoned slots leave
    // holes in the id range. Sizing by activeCount() under-allocates when
    // tombstones exist (e.g. nytimes-256 dedup) → OOB read in sq4Dist.
    const size_t N = graph_->size();
    const int sq8_dim = sq8_dim_align_;

    if (sq4_routing_build) {
        const int raw4 = (d_eff_ + 1) / 2;
        sq4Alloc((size_t)N, (raw4 + 15) & ~15);
    }
    if (sq2_routing_build) {
        const int raw2 = (d_eff_ + 3) / 4;
        sq2_stride_ = (raw2 + 15) & ~15;
        sq2_codes_.assign((size_t)N * sq2_stride_, uint8_t(0));
        sq2_meta_.assign(N, {0.f, 0.f, 0.f, 0.f});
    }

    std::vector<float> xrot(d_eff_);
    for (size_t i = 0; i < N; ++i) {
        if (graph_->isTombstone((uint32_t)i)) continue;

        // Approximate xrot from sq8 codes: xrot[d] = code[d] * max / 127
        const int8_t* src = sq8_codes_.data() + (size_t)i * sq8_dim;
        const float inv127 = sq8_max_[i] * (1.f / 127.f);
        for (int d = 0; d < d_eff_; ++d)
            xrot[d] = (float)src[d] * inv127;

        if (sq4_routing_build) {
            auto [mn, rng, sum_sq] = sq4_encode_asym(xrot.data(), sq4CodesAt((uint32_t)i), d_eff_);
            SQ4Meta& sm = sq4MetaAt((uint32_t)i);
            sm.min = mn; sm.max = rng; sm.norm = sum_sq; sm.inv15 = rng / 15.f;
        }
        if (sq2_routing_build) {
            auto [mn2, rng2, sum_sq2] = sq2_encode_asym(xrot.data(), sq2_codes_.data() + i * sq2_stride_, d_eff_);
            sq2_meta_[i] = {mn2, rng2, sum_sq2, rng2 / 3.f};
        }
    }

    has_sq4_ = sq4_routing_build && !sq4_rec_.empty();
    has_sq2_ = sq2_routing_build && !sq2_codes_.empty();
    fprintf(stderr, "[buildSQ4SQ2Only] sq4=%s sq2=%s  N=%zu\n",
            has_sq4_ ? "OK" : "SKIP", has_sq2_ ? "OK" : "SKIP", N);
}

// ---------------------------------------------------------------------------
// buildSQ4U: meta-less global-scale SQ4 (opt-in, see Sq4u.hpp). xrot is recovered from the SQ8 store exactly as in
// buildSQ4SQ2Only (so an existing index gains the store without raw data). Training uses a deterministic stride
// sample of <=100k live rows; every live row is then encoded. Tombstoned rows stay zero (never read: beam/descent
// skip them).
static inline int trim_zero_u8_blocks64(const uint8_t* qu, int c_pad) {
    int c_eff = c_pad;
    while (c_eff >= 64) {
        const uint8_t* blk = qu + (c_eff - 64);
        bool any = false;
        for (int i = 0; i < 64; i += 8) {
            uint64_t w;
            std::memcpy(&w, blk + i, 8);
            if (w != 0ULL) { any = true; break; }
        }
        if (any) break;
        c_eff -= 64;
    }
    return c_eff;
}

void ArcFlareIndex::ensureSq4uProjI8() const {
    std::call_once(*sq4u_proj_i8_once_, [this]() {
        const int R = sq4u_dim_;
        const int C = prop_.dimension;
        if (!has_sq4u_proj_ || R <= 0 || C <= 0 ||
            sq4u_proj_mat_.size() < static_cast<size_t>(R) * C) {
            return;
        }
        if (!is_angular_ && !is_inner_product_ && !raw_flat_.empty())
            ensureRawU8();
        const bool use_perm = has_raw_u8_ && (raw_u8_perm_.size() == static_cast<size_t>(C));
        const int c_pad = (C + 63) & ~63;
        sq4u_proj_cpad_ = c_pad;
        sq4u_proj_uses_u8_perm_ = use_perm;
        sq4u_proj_i8_.assign(static_cast<size_t>(R) * c_pad, int8_t(0));
        sq4u_proj_row_scale_.assign(static_cast<size_t>(R), 0.f);
        sq4u_proj_row_sum_.assign(static_cast<size_t>(R), 0);
        const float* M = sq4u_proj_mat_.data();
        for (int r = 0; r < R; ++r) {
            const float* mr = M + static_cast<size_t>(r) * C;
            float max_abs = 0.f;
            for (int c = 0; c < C; ++c) {
                const float a = std::fabs(mr[c]);
                if (a > max_abs) max_abs = a;
            }
            if (!(max_abs > 0.f)) continue;
            sq4u_proj_row_scale_[r] = max_abs / 127.0f;
            const double inv = 127.0 / static_cast<double>(max_abs);
            int8_t* dst = sq4u_proj_i8_.data() + static_cast<size_t>(r) * c_pad;
            int32_t rsum = 0;
            for (int c = 0; c < C; ++c) {
                const float v_src = mr[use_perm ? raw_u8_perm_[static_cast<size_t>(c)] : static_cast<size_t>(c)];
                long v = std::lround(static_cast<double>(v_src) * inv);
                v = std::max(-127L, std::min(127L, v));
                const int8_t iv = static_cast<int8_t>(v);
                dst[c] = iv;
                rsum += iv;
            }
            sq4u_proj_row_sum_[r] = rsum;
        }
    });
}

void ArcFlareIndex::sq4uProjectQuery(const float* q_in, float* out,
                                     [[maybe_unused]] const uint8_t* q_u8_exact,
                                     [[maybe_unused]] int q_u8_dpad_eff) const {
    const int R = sq4u_dim_;
    const int C = prop_.dimension;
    static const int env_proj_i8 = []() -> int {
        const char* s = std::getenv("AF_SQ4U_PROJ_I8");
        return s ? std::atoi(s) : 1;
    }();
    if (env_proj_i8 != 0 && has_sq4u_proj_ && R > 0 && C > 0) {
        ensureSq4uProjI8();
        const int c_pad = sq4u_proj_cpad_;
        if (c_pad >= C && !sq4u_proj_i8_.empty()) {
            alignas(64) uint8_t stack_qu[2048];
            std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> heap_qu;
            const uint8_t* qu = nullptr;
            float q_min = 0.f, q_step = 0.f;
            bool nonconst = false;
            int c_eff = c_pad;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (q_u8_exact != nullptr && raw_u8_dpad_ >= c_pad &&
                (!sq4u_proj_uses_u8_perm_ || raw_u8_perm_.size() == static_cast<size_t>(C))) {
                qu = q_u8_exact;
                q_min = 0.f;
                q_step = 1.f;
                nonconst = true;
                if (q_u8_dpad_eff >= 0 && q_u8_dpad_eff <= c_pad) c_eff = q_u8_dpad_eff;
            } else
#endif
            {
                const float* q_src = q_in;
                float stack_qperm[4096];
                std::vector<float> heap_qperm;
                if (sq4u_proj_uses_u8_perm_ && raw_u8_perm_.size() == static_cast<size_t>(C)) {
                    float* qp = stack_qperm;
                    if (C > 4096) { heap_qperm.resize(static_cast<size_t>(C)); qp = heap_qperm.data(); }
                    for (int c = 0; c < C; ++c) qp[c] = q_in[raw_u8_perm_[static_cast<size_t>(c)]];
                    q_src = qp;
                }
                uint8_t* qu_buf = stack_qu;
                if (c_pad > 2048) {
                    heap_qu.resize(static_cast<size_t>(c_pad));
                    qu_buf = heap_qu.data();
                }
                nonconst = sq4u_quantize_u8_127(q_src, C, c_pad, qu_buf, &q_min, &q_step);
                qu = qu_buf;
                if (nonconst) c_eff = trim_zero_u8_blocks64(qu, c_pad);
            }
            const int8_t* Mi = sq4u_proj_i8_.data();
            const float* rscale = sq4u_proj_row_scale_.data();
            const int32_t* rsum = sq4u_proj_row_sum_.data();
            if (!nonconst || c_eff == 0) {
                for (int r = 0; r < R; ++r)
                    out[r] = rscale[r] * (q_min * static_cast<float>(rsum[r]));
                return;
            }
            int r = 0;
            for (; r + 8 <= R; r += 8) {
                const int8_t* s8[8] = {
                    Mi + static_cast<size_t>(r)     * c_pad,
                    Mi + static_cast<size_t>(r + 1) * c_pad,
                    Mi + static_cast<size_t>(r + 2) * c_pad,
                    Mi + static_cast<size_t>(r + 3) * c_pad,
                    Mi + static_cast<size_t>(r + 4) * c_pad,
                    Mi + static_cast<size_t>(r + 5) * c_pad,
                    Mi + static_cast<size_t>(r + 6) * c_pad,
                    Mi + static_cast<size_t>(r + 7) * c_pad
                };
                int32_t dots[8];
                sq4u_dot8_u8_i8(qu, s8, c_eff, dots);
                for (int k = 0; k < 8; ++k) {
                    const int rk = r + k;
                    out[rk] = rscale[rk] * (q_min * static_cast<float>(rsum[rk]) +
                                            q_step * static_cast<float>(dots[k]));
                }
            }
            for (; r + 4 <= R; r += 4) {
                int32_t dots[4];
                sq4u_dot4_u8_i8<true>(
                    qu, nullptr, nullptr, nullptr,
                    Mi + static_cast<size_t>(r)     * c_pad,
                    Mi + static_cast<size_t>(r + 1) * c_pad,
                    Mi + static_cast<size_t>(r + 2) * c_pad,
                    Mi + static_cast<size_t>(r + 3) * c_pad,
                    c_eff, dots);
                for (int k = 0; k < 4; ++k) {
                    const int rk = r + k;
                    out[rk] = rscale[rk] * (q_min * static_cast<float>(rsum[rk]) +
                                            q_step * static_cast<float>(dots[k]));
                }
            }
            for (; r < R; ++r) {
                const int32_t dot = sq4u_dot1_u8_i8(qu, Mi + static_cast<size_t>(r) * c_pad, c_eff);
                out[r] = rscale[r] * (q_min * static_cast<float>(rsum[r]) +
                                      q_step * static_cast<float>(dot));
            }
            return;
        }
    }
    sq4u_project_fp32_row4(sq4u_proj_mat_.data(), R, C, q_in, out);
}

void ArcFlareIndex::sq4uProjectQueryBatch(const float* q_batch, int B, int qdim, float* out_batch,
                                          [[maybe_unused]] uint8_t* out_qu8, uint8_t* out_qu8_ok,
                                          [[maybe_unused]] int32_t* out_qu8_nsq, [[maybe_unused]] int32_t* out_qu8_sum128,
                                          [[maybe_unused]] int* out_qu8_dpad_eff) const {
    if (B <= 0) return;
    const int R = sq4u_dim_;
    const int C = prop_.dimension;
    static const int env_proj_i8 = []() -> int {
        const char* s = std::getenv("AF_SQ4U_PROJ_I8");
        return s ? std::atoi(s) : 1;
    }();
    if (env_proj_i8 != 0 && has_sq4u_proj_ && R > 0 && C > 0) {
        ensureSq4uProjI8();
        const int c_pad = sq4u_proj_cpad_;
        if (c_pad >= C && !sq4u_proj_i8_.empty()) {
            const int8_t* Mi = sq4u_proj_i8_.data();
            const float* rscale = sq4u_proj_row_scale_.data();
            const int32_t* rsum = sq4u_proj_row_sum_.data();
            const bool use_perm = sq4u_proj_uses_u8_perm_ && (raw_u8_perm_.size() == static_cast<size_t>(C));
            constexpr int kMaxChunk = 16;
            alignas(64) uint8_t stack_qu[kMaxChunk * 1024];
            std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> heap_qu;
            float stack_qperm[4096];
            std::vector<float> heap_qperm;
            for (int b0 = 0; b0 < B; b0 += kMaxChunk) {
                const int nb = std::min(kMaxChunk, B - b0);
                uint8_t* qu_base = stack_qu;
                if (nb * c_pad > kMaxChunk * 1024) {
                    heap_qu.resize(static_cast<size_t>(nb) * c_pad);
                    qu_base = heap_qu.data();
                }
                float q_mins[kMaxChunk];
                float q_steps[kMaxChunk];
                uint8_t nonconst[kMaxChunk];
                int dpad_eff[kMaxChunk];
                for (int b = 0; b < nb; ++b) {
                    const float* qb = q_batch + static_cast<size_t>(b0 + b) * qdim;
                    uint8_t* qu_dst = qu_base + static_cast<size_t>(b) * c_pad;
                    bool used_exact_u8 = false;
                    dpad_eff[b] = c_pad;
                    if (out_qu8_ok) out_qu8_ok[b0 + b] = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    if (has_raw_u8_ && raw_u8_dpad_ >= c_pad &&
                        (!sq4u_proj_uses_u8_perm_ || use_perm)) {
                        int32_t nsq_u8 = 0, sum128_u8 = 0;
                        if (try_quantize_query_u8_exact_perm(
                                qb, C, c_pad, use_perm ? raw_u8_perm_.data() : nullptr,
                                qu_dst, &nsq_u8, &sum128_u8, &dpad_eff[b])) {
                            q_mins[b] = 0.f;
                            q_steps[b] = 1.f;
                            nonconst[b] = 1;
                            used_exact_u8 = true;
                            if (out_qu8) {
                                std::memcpy(out_qu8 + static_cast<size_t>(b0 + b) * c_pad,
                                            qu_dst, static_cast<size_t>(c_pad));
                                if (out_qu8_ok)       out_qu8_ok[b0 + b]       = 1;
                                if (out_qu8_nsq)      out_qu8_nsq[b0 + b]      = nsq_u8;
                                if (out_qu8_sum128)   out_qu8_sum128[b0 + b]   = sum128_u8;
                                if (out_qu8_dpad_eff) out_qu8_dpad_eff[b0 + b] = dpad_eff[b];
                            }
                        }
                    }
#endif
                    if (!used_exact_u8) {
                        const float* q_src = qb;
                        if (use_perm) {
                            float* qp = stack_qperm;
                            if (C > 4096) { heap_qperm.resize(static_cast<size_t>(C)); qp = heap_qperm.data(); }
                            for (int c = 0; c < C; ++c) qp[c] = qb[raw_u8_perm_[static_cast<size_t>(c)]];
                            q_src = qp;
                        }
                        nonconst[b] = sq4u_quantize_u8_127(
                            q_src, C, c_pad, qu_dst, &q_mins[b], &q_steps[b]) ? 1 : 0;
                        dpad_eff[b] = nonconst[b] ? trim_zero_u8_blocks64(qu_dst, c_pad) : 0;
                    }
                }
                int r = 0;
                for (; r + 4 <= R; r += 4) {
                    const int8_t* s4[4] = {
                        Mi + static_cast<size_t>(r)     * c_pad,
                        Mi + static_cast<size_t>(r + 1) * c_pad,
                        Mi + static_cast<size_t>(r + 2) * c_pad,
                        Mi + static_cast<size_t>(r + 3) * c_pad
                    };
                    int b = 0;
                    for (; b + 4 <= nb; b += 4) {
                        const uint8_t* u4[4] = {
                            qu_base + static_cast<size_t>(b)     * c_pad,
                            qu_base + static_cast<size_t>(b + 1) * c_pad,
                            qu_base + static_cast<size_t>(b + 2) * c_pad,
                            qu_base + static_cast<size_t>(b + 3) * c_pad
                        };
                        const int c_eff4 = std::max(
                            std::max(dpad_eff[b], dpad_eff[b + 1]),
                            std::max(dpad_eff[b + 2], dpad_eff[b + 3]));
                        int32_t dots4x4[4][4];
                        if (c_eff4 > 0) {
                            sq4u_dot4x4_u8_i8(u4, s4, c_eff4, dots4x4);
                        } else {
                            for (int rk = 0; rk < 4; ++rk)
                                for (int k = 0; k < 4; ++k) dots4x4[rk][k] = 0;
                        }
                        for (int k = 0; k < 4; ++k) {
                            const int bk = b + k;
                            const uint8_t nc = nonconst[bk];
                            const float qmin_bk = q_mins[bk];
                            const float qstep_bk = q_steps[bk];
                            float* dst_q = out_batch + static_cast<size_t>(b0 + bk) * R + r;
                            for (int rk = 0; rk < 4; ++rk) {
                                const int rr = r + rk;
                                const float base_v = qmin_bk * static_cast<float>(rsum[rr]);
                                dst_q[rk] = nc ? rscale[rr] * (base_v + qstep_bk * static_cast<float>(dots4x4[rk][k]))
                                               : rscale[rr] * base_v;
                            }
                        }
                    }
                    for (; b < nb; ++b) {
                        const float qmin_b = q_mins[b];
                        const float qstep_b = q_steps[b];
                        float* dst_q = out_batch + static_cast<size_t>(b0 + b) * R + r;
                        if (!nonconst[b] || dpad_eff[b] == 0) {
                            for (int rk = 0; rk < 4; ++rk)
                                dst_q[rk] = rscale[r + rk] * (qmin_b * static_cast<float>(rsum[r + rk]));
                        } else {
                            int32_t dots[4];
                            sq4u_dot4_u8_i8<true>(
                                qu_base + static_cast<size_t>(b) * c_pad, nullptr, nullptr, nullptr,
                                s4[0], s4[1], s4[2], s4[3], dpad_eff[b], dots);
                            for (int rk = 0; rk < 4; ++rk) {
                                const int rr = r + rk;
                                dst_q[rk] = rscale[rr] * (qmin_b * static_cast<float>(rsum[rr]) +
                                                          qstep_b * static_cast<float>(dots[rk]));
                            }
                        }
                    }
                }
                for (; r < R; ++r) {
                    const int8_t* mr = Mi + static_cast<size_t>(r) * c_pad;
                    const float rs = rscale[r];
                    const float rsum_f = static_cast<float>(rsum[r]);
                    int b = 0;
                    for (; b + 4 <= nb; b += 4) {
                        const int c_eff4 = std::max(
                            std::max(dpad_eff[b], dpad_eff[b + 1]),
                            std::max(dpad_eff[b + 2], dpad_eff[b + 3]));
                        int32_t dots[4] = {};
                        if (c_eff4 > 0) {
                            sq4u_dot4_u8_i8<false>(
                                qu_base + static_cast<size_t>(b)     * c_pad,
                                qu_base + static_cast<size_t>(b + 1) * c_pad,
                                qu_base + static_cast<size_t>(b + 2) * c_pad,
                                qu_base + static_cast<size_t>(b + 3) * c_pad,
                                mr, nullptr, nullptr, nullptr, c_eff4, dots);
                        }
                        for (int k = 0; k < 4; ++k) {
                            const int bk = b + k;
                            const float base_v = q_mins[bk] * rsum_f;
                            out_batch[static_cast<size_t>(b0 + bk) * R + r] = nonconst[bk]
                                ? rs * (base_v + q_steps[bk] * static_cast<float>(dots[k]))
                                : rs * base_v;
                        }
                    }
                    for (; b < nb; ++b) {
                        const float base_v = q_mins[b] * rsum_f;
                        if (!nonconst[b] || dpad_eff[b] == 0) {
                            out_batch[static_cast<size_t>(b0 + b) * R + r] = rs * base_v;
                        } else {
                            const int32_t dot = sq4u_dot1_u8_i8(
                                qu_base + static_cast<size_t>(b) * c_pad, mr, dpad_eff[b]);
                            out_batch[static_cast<size_t>(b0 + b) * R + r] =
                                rs * (base_v + q_steps[b] * static_cast<float>(dot));
                        }
                    }
                }
            }
            return;
        }
    }
    if (out_qu8_ok) std::memset(out_qu8_ok, 0, static_cast<size_t>(B));
    for (int b = 0; b < B; ++b)
        sq4uProjectQuery(q_batch + static_cast<size_t>(b) * qdim, out_batch + static_cast<size_t>(b) * R);
}

void ArcFlareIndex::buildSQ4U(int pca_dim) {
    if (!has_sq8_ || sq8_codes_.empty())
        throw std::runtime_error("buildSQ4U: SQ8 must be built first (call loadMultiTier)");
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    const size_t N = graph_->size();
    const int Draw = prop_.dimension;
    std::vector<uint32_t> live; live.reserve(N);
    for (size_t i = 0; i < N; ++i) if (!graph_->isTombstone((uint32_t)i)) live.push_back((uint32_t)i);
    if (live.empty()) throw std::runtime_error("buildSQ4U: no live nodes");

    if (pca_dim == 0) {
        const int d = d_eff_;
        auto recover = [&](size_t i, float* x) {
            const int8_t* src = sq8_codes_.data() + i * (size_t)sq8_dim_align_;
            const float inv127 = sq8_max_[i] * (1.f / 127.f);
            for (int j = 0; j < d; ++j) x[j] = (float)src[j] * inv127;
        };
        const size_t nsamp = std::min<size_t>(live.size(), 100000);
        std::vector<float> sample(nsamp * (size_t)d);
        for (size_t k = 0; k < nsamp; ++k) recover(live[k * live.size() / nsamp], &sample[k * (size_t)d]);
        const sq4u::Codebook cb = sq4u::train(sample.data(), nsamp, d);
        sample.clear(); sample.shrink_to_fit();
        if (!(cb.step > 0.f) || !std::isfinite(cb.step))
            throw std::runtime_error("buildSQ4U: degenerate training sample (step <= 0)");

        sq4u_dim_ = d;
        has_sq4u_proj_ = false;
        sq4u_proj_mat_.clear();
        sq4u_proj_i8_once_ = std::make_unique<std::once_flag>();
        sq4u_proj_i8_.clear(); sq4u_proj_row_scale_.clear(); sq4u_proj_row_sum_.clear();
        sq4u_proj_cpad_ = 0;
        sq4u_stride_ = sq4u::stride_for(d);
        sq4u_step_ = cb.step;
        sq4u_lo_ = cb.lo;
        sq4u_rec_.assign(N * (size_t)sq4u_stride_, uint8_t(0));
        std::vector<float> x((size_t)d);
        for (uint32_t i : live) {
            recover(i, x.data());
            sq4u::encode(x.data(), cb, sq4u_rec_.data() + (size_t)i * sq4u_stride_, sq4u_stride_);
        }
        has_sq4u_ = true;
        sq4u_nbr_once_ = std::make_unique<std::once_flag>();
        sq4u_nbr_blocks_.clear();
        upper_sq4u_once_ = std::make_unique<std::once_flag>();
        upper_sq4u_codes_.clear();
        fprintf(stderr, "[buildSQ4U] N=%zu live=%zu stride=%d step=%g sigma_ratio=%.3f isa=%s\n",
                N, live.size(), sq4u_stride_, (double)cb.step, (double)cb.sigma_ratio, sq4u::kernel_isa());
        return;
    }

    if (pca_dim < 16 || (pca_dim & (pca_dim - 1)) != 0 || pca_dim > Draw)
        throw std::invalid_argument("buildSQ4U: pca_dim must be a power of 2 in [16, D]");
    if (raw_flat_.size() < N * static_cast<size_t>(Draw))
        throw std::runtime_error("buildSQ4U(pca_dim): raw_flat_ is required");
    if (live.size() <= static_cast<size_t>(Draw))
        throw std::runtime_error("buildSQ4U(pca_dim): need more live nodes than dimension");

    auto recover_raw = [&](uint32_t id, float* out) {
        const uint16_t* h = raw_flat_.data() + static_cast<size_t>(id) * Draw;
        for (int c = 0; c < Draw; ++c) out[c] = fp16_to_float(h[c]);
    };

    const size_t nsamp_pca = std::min<size_t>(live.size(), 32768);
    std::vector<float> pca_sample(nsamp_pca * static_cast<size_t>(Draw));
    for (size_t k = 0; k < nsamp_pca; ++k)
        recover_raw(live[k * live.size() / nsamp_pca], pca_sample.data() + k * static_cast<size_t>(Draw));

    PCAProjector pca_fit(Draw, pca_dim, 42ULL, false);
    pca_fit.fit(pca_sample.data(), nsamp_pca);
    pca_sample.clear(); pca_sample.shrink_to_fit();

    // Compose orthogonal projection M = SRHT(pca_dim, 42) * P_topk so search only pays 1 GEMV.
    const SRHT srht_pca(pca_dim, 42ULL);
    const std::vector<float>& comp = pca_fit.components();
    sq4u_dim_ = pca_dim;
    has_sq4u_proj_ = true;
    sq4u_proj_mat_.assign(static_cast<size_t>(pca_dim) * Draw, 0.f);
    std::vector<float> col_in(static_cast<size_t>(pca_dim)), col_out(static_cast<size_t>(pca_dim));
    for (int c = 0; c < Draw; ++c) {
        for (int r = 0; r < pca_dim; ++r) col_in[r] = comp[static_cast<size_t>(r) * Draw + c];
        srht_pca.apply(col_in.data(), col_out.data());
        for (int r = 0; r < pca_dim; ++r) sq4u_proj_mat_[static_cast<size_t>(r) * Draw + c] = col_out[r];
    }
    sq4u_proj_i8_once_ = std::make_unique<std::once_flag>();
    sq4u_proj_i8_.clear(); sq4u_proj_row_scale_.clear(); sq4u_proj_row_sum_.clear();
    sq4u_proj_cpad_ = 0;

    const size_t nsamp_cb = std::min<size_t>(live.size(), 100000);
    std::vector<float> sample(nsamp_cb * static_cast<size_t>(pca_dim));
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        std::vector<float> tmp_raw(static_cast<size_t>(Draw));
#ifdef _OPENMP
        #pragma omp for schedule(static, 256)
#endif
        for (int64_t ki = 0; ki < static_cast<int64_t>(nsamp_cb); ++ki) {
            const size_t k = static_cast<size_t>(ki);
            recover_raw(live[k * live.size() / nsamp_cb], tmp_raw.data());
            sq4uProjectQuery(tmp_raw.data(), sample.data() + k * static_cast<size_t>(pca_dim));
        }
    }
    const sq4u::Codebook cb = sq4u::train(sample.data(), nsamp_cb, pca_dim);
    sample.clear(); sample.shrink_to_fit();
    if (!(cb.step > 0.f) || !std::isfinite(cb.step))
        throw std::runtime_error("buildSQ4U(pca_dim): degenerate training sample (step <= 0)");

    sq4u_stride_ = sq4u::stride_for(pca_dim);
    sq4u_step_ = cb.step;
    sq4u_lo_ = cb.lo;
    sq4u_rec_.assign(N * static_cast<size_t>(sq4u_stride_), uint8_t(0));
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        std::vector<float> tmp_raw(static_cast<size_t>(Draw));
        std::vector<float> proj(static_cast<size_t>(pca_dim));
#ifdef _OPENMP
        #pragma omp for schedule(static, 256)
#endif
        for (int64_t li = 0; li < static_cast<int64_t>(live.size()); ++li) {
            const uint32_t id = live[static_cast<size_t>(li)];
            recover_raw(id, tmp_raw.data());
            sq4uProjectQuery(tmp_raw.data(), proj.data());
            sq4u::encode(proj.data(), cb, sq4u_rec_.data() + static_cast<size_t>(id) * sq4u_stride_, sq4u_stride_);
        }
    }
    has_sq4u_ = true;
    sq4u_nbr_once_ = std::make_unique<std::once_flag>();
    sq4u_nbr_blocks_.clear();
    upper_sq4u_once_ = std::make_unique<std::once_flag>();
    upper_sq4u_codes_.clear();
    fprintf(stderr, "[buildSQ4U] N=%zu live=%zu pca_dim=%d stride=%d step=%g sigma_ratio=%.3f isa=%s\n",
            N, live.size(), pca_dim, sq4u_stride_, (double)cb.step, (double)cb.sigma_ratio, sq4u::kernel_isa());
}

void ArcFlareIndex::ensureUpperSq4uCodes() const {
    if (!hasSQ4U() || !hasHnswUpper() || !graph_ || graph_->hasTombstones()) return;
    hnsw_upper_.ensureDense();
    if (!hnsw_upper_.hasDense()) return;
    std::call_once(*upper_sq4u_once_, [this]() {
        const auto& u2g = hnsw_upper_.dense().uid_to_gid;
        const size_t n_up = u2g.size();
        const size_t stride = static_cast<size_t>(sq4u_stride_);
        if (n_up == 0 || stride == 0 || sq4u_rec_.size() < graph_->size() * stride) return;
        upper_sq4u_codes_.resize(n_up * stride);
        for (size_t u = 0; u < n_up; ++u) {
            std::memcpy(upper_sq4u_codes_.data() + u * stride, sq4uAt(u2g[u]), stride);
        }
    });
}

void ArcFlareIndex::ensureUpperPdsq8Codes() const {
    if (raw_pdsq8_codes_.empty() || raw_pdsq8_dmain_ <= 0 || !hasHnswUpper() || !graph_ || graph_->hasTombstones())
        return;
    hnsw_upper_.ensureDense();
    if (!hnsw_upper_.hasDense()) return;
    std::call_once(*upper_pdsq8_once_, [this]() {
        const auto& u2g = hnsw_upper_.dense().uid_to_gid;
        const size_t n_up = u2g.size();
        const size_t dmain = static_cast<size_t>(raw_pdsq8_dmain_);
        if (n_up == 0 || raw_pdsq8_codes_.size() < graph_->size() * dmain) return;
        upper_pdsq8_codes_.resize(n_up * dmain);
        for (size_t u = 0; u < n_up; ++u) {
            std::memcpy(upper_pdsq8_codes_.data() + u * dmain,
                        raw_pdsq8_codes_.data() + static_cast<size_t>(u2g[u]) * dmain,
                        dmain);
        }
    });
}

void ArcFlareIndex::ensurePdsq8NbrBlocks() const {
    std::call_once(*pdsq8_nbr_once_, [this]() {
        const char* env_coloc = getenv("AF_PDSQ8_COLOC");
        if (!env_coloc || std::strcmp(env_coloc, "1") != 0) return;
        const bool explicit_on = true;
        if (raw_pdsq8_codes_.empty() || raw_pdsq8_dmain_ != 64 || !graph_) return;
        if (graph_->hasAnyOverflow() || graph_->hasTombstones()) return;
        const size_t n_edges = graph_->edgeCount();
        if (n_edges == 0) return;
        const size_t total_bytes = n_edges * 64ULL;
        if (!explicit_on && raw_pdsq8_codes_.size() <= (4ULL << 20) &&
            total_bytes > (8ULL << 20)) return;
        if (!explicit_on && total_bytes > (1024ULL << 20)) return;

        const size_t n_nodes = graph_->size();
        const uint32_t* eids = graph_->edgeIdsData();
        const uint8_t* pd_base = raw_pdsq8_codes_.data();
        pdsq8_nbr_blocks_.resize(total_bytes);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static, 4096)
#endif
        for (size_t e = 0; e < n_edges; ++e) {
            const uint32_t u = eids[e];
            uint8_t* dst = pdsq8_nbr_blocks_.data() + e * 64ULL;
            if (u < n_nodes) {
                std::memcpy(dst, pd_base + static_cast<size_t>(u) * 64ULL, 64);
            } else {
                std::memset(dst, 0, 64);
            }
        }
    });
}

void ArcFlareIndex::ensureSq4uNbrBlocks() const {
    std::call_once(*sq4u_nbr_once_, [this]() {
        const char* env_coloc = getenv("AF_SQ4U_COLOC");
        if (env_coloc && std::strcmp(env_coloc, "0") == 0) return;
        const bool explicit_on = (env_coloc && std::strcmp(env_coloc, "1") == 0);
        const int max_stride = 64;
        if (!hasSQ4U() || sq4u_stride_ <= 0 || sq4u_stride_ > max_stride || !graph_) return;
        if (graph_->hasAnyOverflow() || graph_->hasTombstones()) return;
        const size_t n_edges = graph_->edgeCount();
        if (n_edges == 0) return;
        if (!explicit_on && sq4u_rec_.size() <= (8ULL << 20) &&
            n_edges * static_cast<size_t>(sq4u_stride_) > (8ULL << 20)) return;
        const size_t max_bytes = (sq4u_stride_ <= 32) ? (1024ULL << 20) : (2560ULL << 20);
        if (!explicit_on && n_edges > max_bytes / static_cast<size_t>(sq4u_stride_)) return;

        const size_t stride = static_cast<size_t>(sq4u_stride_);
        const size_t n_nodes = graph_->size();
        const uint32_t* eids = graph_->edgeIdsData();
        sq4u_nbr_blocks_.resize(n_edges * stride);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static, 4096)
#endif
        for (size_t e = 0; e < n_edges; ++e) {
            const uint32_t u = eids[e];
            uint8_t* dst = sq4u_nbr_blocks_.data() + e * stride;
            if (u < n_nodes) {
                std::memcpy(dst, sq4uAt(u), stride);
            } else {
                std::memset(dst, 0, stride);
            }
        }
    });
}

// SQ4U sidecar writer (format: see below). Separate from saveMultiTier() so an existing index can gain the store
// without rewriting any other file.
uint64_t ArcFlareIndex::sq8Fingerprint() const {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ ((uint64_t)sq8_codes_.size() * 0x100000001B3ull) ^ (uint64_t)sq8_max_.size();
    auto mix = [&h](uint64_t v) { h ^= v; h *= 0xFF51AFD7ED558CCDull; h ^= h >> 32; };
    auto run = [&](const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) { uint64_t v; std::memcpy(&v, b + i, 8); mix(v); }
        uint64_t t = 0; if (i < n) { std::memcpy(&t, b + i, n - i); mix(t ^ ((uint64_t)(n - i) << 56)); }
    };
    run(sq8_codes_.data(), sq8_codes_.size());
    run(sq8_max_.data(), sq8_max_.size() * sizeof(float));
    return h;
}

// 64-bit hash over the WHOLE sidecar except the hash field itself: the 36 header bytes before it (read raw, so no field can
// be left out), then lo[], then records. Non-cryptographic corruption detector: every step is a bijection of h, so a
// change confined to one word always changes the result. lo[] is mixed per float (any d_eff), records per 8 B word: nrec
// is N*stride with stride a multiple of 16 (sq4u::stride_for), so there is no partial tail word.
// Cost: one dependent mul+xorshift per word (~12.6 ms per 64 MB of records, measured).
static constexpr size_t kSq4uHashedHdr = 36;
static uint64_t sq4uFileHash(const uint8_t* hdr, const float* lo, size_t nlo,
                             const float* proj, size_t nproj,
                             const uint8_t* rec, size_t nrec) {
    uint64_t h = 0xC2B2AE3D27D4EB4Full ^ ((uint64_t)nlo << 32) ^ (uint64_t)nrec ^ ((uint64_t)nproj << 17);
    auto mix = [&h](uint64_t v) { h ^= v; h *= 0xFF51AFD7ED558CCDull; h ^= h >> 32; };
    for (size_t i = 0; i + 8 <= kSq4uHashedHdr; i += 8) { uint64_t v; std::memcpy(&v, hdr + i, 8); mix(v); }
    { uint32_t v; std::memcpy(&v, hdr + 32, 4); mix(v); }
    for (size_t i = 0; i < nlo; ++i) { uint32_t v; std::memcpy(&v, lo + i, 4); mix(v); }
    for (size_t i = 0; i < nproj; ++i) { uint32_t v; std::memcpy(&v, proj + i, 4); mix(v); }
    for (size_t i = 0; i + 8 <= nrec; i += 8) { uint64_t v; std::memcpy(&v, rec + i, 8); mix(v); }
    return h;
}

void ArcFlareIndex::saveSQ4U(const std::string& dir) const {
    // SQ4U (opt-in): little-endian  u32 'SQ4U' | u32 ver (4=raw SRHT, 5=+PCA proj_mat) | u64 N |
    // u32 udim | u32 stride | f32 step | u64 sq8 fingerprint | u64 file hash |
    // f32 lo[udim] | [v5: f32 proj_mat[udim*D]] | N*stride record bytes.
    if (!hasSQ4U()) {
        std::error_code ec;
        std::filesystem::remove(dir + "/mt_sq4u.bin", ec);
        if (ec) throw std::runtime_error("saveSQ4U: cannot remove stale " + dir + "/mt_sq4u.bin: " + ec.message());
        return;
    }
    if (!graph_) return;
    {
        std::ofstream f(dir + "/mt_sq4u.bin", std::ios::binary);
        const bool is_proj = has_sq4u_proj_ && sq4u_dim_ > 0 &&
                             sq4u_proj_mat_.size() == static_cast<size_t>(sq4u_dim_) * prop_.dimension;
        const uint32_t magic = 0x55345153u /* 'SQ4U' little-endian bytes S,Q,4,U */;
        const uint32_t ver = is_proj ? 5u : 4u;
        const uint64_t fp = sq8Fingerprint();
        const uint64_t n = (uint64_t)sq4u_rec_.size() / (uint64_t)sq4u_stride_;
        const uint32_t de = (uint32_t)(is_proj ? sq4u_dim_ : d_eff_), st = (uint32_t)sq4u_stride_;
        uint8_t hdr[kSq4uHashedHdr];
        std::memcpy(hdr, &magic, 4); std::memcpy(hdr + 4, &ver, 4); std::memcpy(hdr + 8, &n, 8); std::memcpy(hdr + 16, &de, 4);
        std::memcpy(hdr + 20, &st, 4); std::memcpy(hdr + 24, &sq4u_step_, 4); std::memcpy(hdr + 28, &fp, 8);
        const float* pdata = is_proj ? sq4u_proj_mat_.data() : nullptr;
        const size_t psize = is_proj ? sq4u_proj_mat_.size() : 0;
        const uint64_t ph = sq4uFileHash(hdr, sq4u_lo_.data(), sq4u_lo_.size(), pdata, psize, sq4u_rec_.data(), sq4u_rec_.size());
        f.write(reinterpret_cast<const char*>(hdr), (std::streamsize)sizeof hdr);
        f.write(reinterpret_cast<const char*>(&ph), 8);
        f.write(reinterpret_cast<const char*>(sq4u_lo_.data()), (std::streamsize)(sq4u_lo_.size() * 4));
        if (is_proj)
            f.write(reinterpret_cast<const char*>(sq4u_proj_mat_.data()), (std::streamsize)(sq4u_proj_mat_.size() * 4));
        f.write(reinterpret_cast<const char*>(sq4u_rec_.data()), (std::streamsize)sq4u_rec_.size());
        f.flush();
        if (!f) throw std::runtime_error("saveSQ4U: cannot write " + dir + "/mt_sq4u.bin");
    }
}

// ---------------------------------------------------------------------------
// saveMultiTier / loadMultiTier
//
// Persists the multi-tier index state to a directory.  Each component is
// written to a separate binary file for independent loading and versioning.
//
// File layout in dir/:
//   mt_records.bin          VectorRecord flat store (tier1 sign bits, tier2 nibbles,
//                           fp16 norm, centroid_id) for all N nodes.
//   mt_srht.bin             SRHT diagonal vector (d_eff_ float32 entries).
//   mt_kmeans.bin           K×Dim float32 cluster centroids.
//   mt_pca.bin              PCA components (Top×Dim), mean (Dim), eigenvalues (Top).
//   mt_codebook.bin         Tier-2 PQ codebook: M×256×D_sub float32.
//   mt_global_pq.bin        Global PQ codebook (K=256): M×256×D_sub float32.  (optional)
//   mt_global_codes.bin     Per-node global PQ codes (M uint8) + norm_sq.  (optional)
//   mt_routing_pq_codebook.bin  RoutingPQ codebook: M_rpq×16×D_sub float32.
//   mt_routing_pq_codes.bin    Per-node RoutingPQ codes (M_rpq uint8) + norm_sq.
//   mt_routing_pq_store.bin    SoAGraph contiguous per-node neighbour-code store.
//   sq8.bin                 SQ8 int8 codes (N×dim_align int8) + max scale + norm.
//   mt_idmap.bin            id_to_external_ mapping (N uint32, optional).
//   mt_meta.bin             5 × int32: [is_angular, d_eff, m_pq, meta_version, routing_pq_m].
//
// meta_version history (for loadMultiTier forward compat):
//   1 = tier2 + kmeans + srht only
//   2 = + global PQ files
//   3 = + routing PQ files (no routing_pq_m in meta)
//   4 = + routing_pq_m in meta[4]
// ---------------------------------------------------------------------------
void ArcFlareIndex::saveMultiTier(const std::string& dir) const {
    if (!has_multi_tier_) return;
    graph_->saveVrecords(dir + "/mt_records.bin");
    {
        std::vector<float> diag;
        srht_->serialize(diag);
        std::ofstream f(dir + "/mt_srht.bin", std::ios::binary);
        uint32_t Dsz = (uint32_t)diag.size();
        f.write(reinterpret_cast<const char*>(&Dsz), sizeof(Dsz));
        f.write(reinterpret_cast<const char*>(diag.data()), Dsz * sizeof(float));
    }
    {
        std::ofstream f(dir + "/mt_kmeans.bin", std::ios::binary);
        uint32_t K = kmeans_->num_clusters();
        uint32_t Dim = (uint32_t)kmeans_->dim();
        f.write(reinterpret_cast<const char*>(&K), sizeof(K));
        f.write(reinterpret_cast<const char*>(&Dim), sizeof(Dim));
        const auto& c = kmeans_->centroids_data();
        f.write(reinterpret_cast<const char*>(c.data()), c.size() * sizeof(float));
    }
    {
        std::ofstream f(dir + "/mt_pca.bin", std::ios::binary);
        uint32_t Dim = (uint32_t)pca_->in_dim();
        uint32_t Top = (uint32_t)pca_->out_dim();
        f.write(reinterpret_cast<const char*>(&Dim), sizeof(Dim));
        f.write(reinterpret_cast<const char*>(&Top), sizeof(Top));
        const auto& comp = pca_->components();
        const auto& mean = pca_->mean();
        const auto& eig  = pca_->eigenvalues();
        f.write(reinterpret_cast<const char*>(comp.data()), comp.size() * sizeof(float));
        f.write(reinterpret_cast<const char*>(mean.data()), mean.size() * sizeof(float));
        f.write(reinterpret_cast<const char*>(eig.data()),  eig.size()  * sizeof(float));
    }
    {
        std::ofstream f(dir + "/mt_codebook.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(tier2_codebook_.data()),
                tier2_codebook_.size() * sizeof(float));
    }
    if (has_global_pq_) {
        {
            std::ofstream f(dir + "/mt_global_pq.bin", std::ios::binary);
            f.write(reinterpret_cast<const char*>(global_pq_codebook_.data()),
                    global_pq_codebook_.size() * sizeof(float));
        }
        {
            std::ofstream f(dir + "/mt_global_codes.bin", std::ios::binary);
            uint64_t n = (uint64_t)global_pq_norm_sq_.size();
            f.write(reinterpret_cast<const char*>(&n), sizeof(n));
            f.write(reinterpret_cast<const char*>(global_codes_.data()),
                    global_codes_.size() * sizeof(uint8_t));
            f.write(reinterpret_cast<const char*>(global_pq_norm_sq_.data()),
                    global_pq_norm_sq_.size() * sizeof(float));
        }
    }
    const bool save_routing_pq = has_routing_pq_ && !routing_pq_codes_.empty() && !routing_pq_codebook_.empty();
    if (save_routing_pq) {
        {
            std::ofstream f(dir + "/mt_routing_pq_codebook.bin", std::ios::binary);
            f.write(reinterpret_cast<const char*>(routing_pq_codebook_.data()),
                    routing_pq_codebook_.size() * sizeof(float));
        }
        {
            std::ofstream f(dir + "/mt_routing_pq_codes.bin", std::ios::binary);
            uint64_t n = (uint64_t)routing_pq_norm_sq_.size();
            f.write(reinterpret_cast<const char*>(&n), sizeof(n));
            f.write(reinterpret_cast<const char*>(routing_pq_codes_.data()),
                    routing_pq_codes_.size() * sizeof(uint8_t));
            f.write(reinterpret_cast<const char*>(routing_pq_norm_sq_.data()),
                    routing_pq_norm_sq_.size() * sizeof(float));
        }
        if (graph_) graph_->saveRoutingPQ(dir + "/mt_routing_pq_store.bin");
    }
    if (has_sq8_ && !sq8_codes_.empty()) {
        std::ofstream f(dir + "/sq8.bin", std::ios::binary);
        uint64_t n  = (uint64_t)sq8_max_.size();
        uint32_t da = (uint32_t)sq8_dim_align_;
        f.write(reinterpret_cast<const char*>(&n),  sizeof(n));
        f.write(reinterpret_cast<const char*>(&da), sizeof(da));
        f.write(reinterpret_cast<const char*>(sq8_codes_.data()), sq8_codes_.size() * sizeof(int8_t));
        f.write(reinterpret_cast<const char*>(sq8_max_.data()),   sq8_max_.size()   * sizeof(float));
        f.write(reinterpret_cast<const char*>(sq8_norm_.data()),  sq8_norm_.size()  * sizeof(float));
    }
    if (has_sq4_ && !sq4_rec_.empty()) {
        // On-disk format is unchanged: [n][stride][n*stride codes][n max][n norm][n min]
        // (in memory each node's codes+meta share one record; see sq4_rec_).
        std::ofstream f(dir + "/sq4.bin", std::ios::binary);
        const size_t nn = sq4NodeCount();
        uint64_t n  = (uint64_t)nn;
        uint32_t st = (uint32_t)sq4_stride_;
        f.write(reinterpret_cast<const char*>(&n),  sizeof(n));
        f.write(reinterpret_cast<const char*>(&st), sizeof(st));
        for (uint32_t i = 0; i < nn; ++i) f.write(reinterpret_cast<const char*>(sq4CodesAt(i)), sq4_stride_);
        for (uint32_t i = 0; i < nn; ++i) f.write(reinterpret_cast<const char*>(&sq4MetaAt(i).max),  sizeof(float));
        for (uint32_t i = 0; i < nn; ++i) f.write(reinterpret_cast<const char*>(&sq4MetaAt(i).norm), sizeof(float));
        for (uint32_t i = 0; i < nn; ++i) f.write(reinterpret_cast<const char*>(&sq4MetaAt(i).min),  sizeof(float));
    }
    if (has_sq2_ && !sq2_codes_.empty()) {
        std::ofstream f(dir + "/sq2.bin", std::ios::binary);
        uint64_t n  = (uint64_t)sq2_meta_.size();
        uint32_t st = (uint32_t)sq2_stride_;
        f.write(reinterpret_cast<const char*>(&n),  sizeof(n));
        f.write(reinterpret_cast<const char*>(&st), sizeof(st));
        f.write(reinterpret_cast<const char*>(sq2_codes_.data()), sq2_codes_.size() * sizeof(uint8_t));
        // layout: range[], norm[], min[]  (min appended last for backward compat read)
        for (const auto& m : sq2_meta_) f.write(reinterpret_cast<const char*>(&m.range), sizeof(float));
        for (const auto& m : sq2_meta_) f.write(reinterpret_cast<const char*>(&m.norm),  sizeof(float));
        for (const auto& m : sq2_meta_) f.write(reinterpret_cast<const char*>(&m.min),   sizeof(float));
    }
    // B3 Phase 1: per-vector RaBitQ x_over_x0 sidecar. Layout [u64 N][N × fp16] (repo idiom).
    // Additive; absence ⇒ constant √(π/2) fallback at load (old-index bit-identical).
    if (has_rabitq_x0_ && !rabitq_x0_.empty()) {
        std::ofstream f(dir + "/mt_rabitq_x0.bin", std::ios::binary);
        uint64_t n = (uint64_t)rabitq_x0_.size();
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        std::vector<uint16_t> h(rabitq_x0_.size());
        for (size_t j = 0; j < rabitq_x0_.size(); ++j) h[j] = float_to_fp16(rabitq_x0_[j]);
        f.write(reinterpret_cast<const char*>(h.data()), h.size() * sizeof(uint16_t));
    }
    if (!bapq_perm_.empty()) {
        std::ofstream f(dir + "/bapq_perm.bin", std::ios::binary);
        uint32_t n = (uint32_t)bapq_perm_.size();
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        f.write(reinterpret_cast<const char*>(bapq_perm_.data()), n * sizeof(int));
    } else {
        std::error_code ec; std::filesystem::remove(dir + "/bapq_perm.bin", ec);
    }
    if (!saq_rots_.empty() && routing_pq_m_ > 0) {
        std::ofstream f(dir + "/saq_rots.bin", std::ios::binary);
        if (!f) throw std::runtime_error("saveMultiTier: cannot write saq_rots.bin to " + dir);
        uint32_t m    = (uint32_t)routing_pq_m_;
        uint32_t dsub = (uint32_t)routingPQDSub();
        f.write(reinterpret_cast<const char*>(&m),    sizeof(uint32_t));
        f.write(reinterpret_cast<const char*>(&dsub), sizeof(uint32_t));
        f.write(reinterpret_cast<const char*>(saq_rots_.data()), saq_rots_.size() * sizeof(float));
    } else {
        std::error_code ec; std::filesystem::remove(dir + "/saq_rots.bin", ec);
    }
    if (rpq_raw_space_) {
        std::ofstream f(dir + "/mt_rpq_meta.bin", std::ios::binary);
        if (!f) throw std::runtime_error("saveMultiTier: cannot write mt_rpq_meta.bin to " + dir);
        uint32_t hdr[4] = {0x314D5052u /*RPQM1*/, 1u, (uint32_t)routingPQDSub(), (uint32_t)routingPQM()};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    } else {
        std::error_code ec; std::filesystem::remove(dir + "/mt_rpq_meta.bin", ec);
    }
    if (rpq_residual_ && !rpq_raw_centroids_.empty() && kmeans_ && kmeans_->num_clusters() > 0) {
        const uint32_t K_res = kmeans_->num_clusters();
        const uint32_t rpq_dim = static_cast<uint32_t>(routingPQM() * routingPQDSub());
        if (rpq_dim > 0 && rpq_raw_centroids_.size() == static_cast<size_t>(K_res) * rpq_dim) {
            std::ofstream f(dir + "/mt_rpq_res.bin", std::ios::binary);
            if (!f) throw std::runtime_error("saveMultiTier: cannot write mt_rpq_res.bin to " + dir);
            uint32_t hdr[3] = {0x31525052u /*RPR1*/, K_res, rpq_dim};
            f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            f.write(reinterpret_cast<const char*>(rpq_raw_centroids_.data()),
                    static_cast<std::streamsize>(rpq_raw_centroids_.size() * sizeof(float)));
        }
    } else {
        std::error_code ec; std::filesystem::remove(dir + "/mt_rpq_res.bin", ec);
    }
    if (!id_to_external_.empty()) {
        std::ofstream f(dir + "/mt_idmap.bin", std::ios::binary);
        uint64_t n = (uint64_t)id_to_external_.size();
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        f.write(reinterpret_cast<const char*>(id_to_external_.data()), n * sizeof(uint32_t));
    }
    if (has_soar_ && !secondary_cid_.empty()) {
        std::ofstream f(dir + "/mt_soar_cids.bin", std::ios::binary);
        if (!f) throw std::runtime_error("saveMultiTier: cannot write mt_soar_cids.bin to " + dir);
        uint64_t n = static_cast<uint64_t>(secondary_cid_.size());
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        f.write(reinterpret_cast<const char*>(secondary_cid_.data()),
                static_cast<std::streamsize>(n * sizeof(uint32_t)));
    } else {
        std::error_code ec;
        std::filesystem::remove(dir + "/mt_soar_cids.bin", ec);
    }
    // B1: optional HNSW upper layers. Additive sidecar (no meta_version bump): absent => legacy seeding only.
    if (graph_ && hasHnswUpper()) {
        std::ofstream f(dir + "/mt_hnsw_upper.bin", std::ios::binary);
        hnsw_upper_.write(f, (uint64_t)graph_->size());
    }
    saveSQ4U(dir);
    // Save edge_lens (FINGER gate sidecar)
    if (graph_ && graph_->hasEdgeLens()) {
        std::string el_path = dir + "/edge_lens.bin";
        std::ofstream el_os(el_path, std::ios::binary);
        if (el_os) graph_->saveEdgeLens(el_os);
    }
    {
        std::string meta_path = dir + "/mt_meta.bin";
        FILE* f = fopen(meta_path.c_str(), "wb");
        if (f) {
            const int32_t gm = (routing_pq_m_ > 0) ? routing_pq_m_ : m_pq_;
            // meta_version 5 ⇒ mt_rabitq_x0.bin present (B3 Phase 1). It is a superset of 4:
            // lower-version sidecar loads are all `>=` gated and skip gracefully when absent.
            int32_t meta_version = has_rabitq_x0_ ? 5 : (save_routing_pq ? 4 : (has_global_pq_ ? 2 : 1));
            int32_t metric_code = is_inner_product_ ? 2 : (is_angular_ ? 1 : 0);
            int32_t meta[5] = {metric_code, d_eff_, m_pq_, meta_version, gm};
            fwrite(meta, sizeof(meta), 1, f);
            fclose(f);
        }
    }
}

void ArcFlareIndex::loadMultiTier(const std::string& dir) {
    graph_->loadVrecords(dir + "/mt_records.bin");
    {
        std::ifstream f(dir + "/mt_srht.bin", std::ios::binary);
        uint32_t Dsz; f.read(reinterpret_cast<char*>(&Dsz), sizeof(Dsz));
        std::vector<float> diag(Dsz);
        f.read(reinterpret_cast<char*>(diag.data()), Dsz * sizeof(float));
        srht_ = std::make_unique<SRHT>((int)Dsz, 0);
        srht_->deserialize(diag);
    }
    {
        std::ifstream f(dir + "/mt_kmeans.bin", std::ios::binary);
        uint32_t K, Dim;
        f.read(reinterpret_cast<char*>(&K), sizeof(K));
        f.read(reinterpret_cast<char*>(&Dim), sizeof(Dim));
        kmeans_ = std::make_unique<KMeansCentering>(K, (int)Dim, 0);
        std::vector<float> c((size_t)K * Dim);
        f.read(reinterpret_cast<char*>(c.data()), c.size() * sizeof(float));
        kmeans_->set_centroids(std::move(c));
    }
    {
        std::ifstream f(dir + "/mt_pca.bin", std::ios::binary);
        uint32_t Dim, Top;
        f.read(reinterpret_cast<char*>(&Dim), sizeof(Dim));
        f.read(reinterpret_cast<char*>(&Top), sizeof(Top));
        pca_ = std::make_unique<PCAProjector>((int)Dim, (int)Top, 0);
        std::vector<float> comp((size_t)Top*Dim), mean(Dim), eig(Top);
        f.read(reinterpret_cast<char*>(comp.data()), comp.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(mean.data()), mean.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(eig.data()),  eig.size()  * sizeof(float));
        pca_->set_state(std::move(comp), std::move(mean), std::move(eig));
    }
    int32_t meta_version = 1;
    routing_pq_m_ = 0;
    {
        std::string meta_path = dir + "/mt_meta.bin";
        FILE* f = fopen(meta_path.c_str(), "rb");
        if (f) {
            int32_t meta[5] = {0, 0, 16, 1, 0};
            size_t got = fread(meta, sizeof(int32_t), 5, f);
            if (got >= 4) {
                is_angular_       = (meta[0] == 1);
                is_inner_product_ = (meta[0] == 2);
                d_eff_       = meta[1];
                m_pq_        = meta[2];
                meta_version = meta[3];
                if (got >= 5 && meta_version >= 4 && meta[4] > 0) routing_pq_m_ = meta[4];
            }
            fclose(f);
        }
        if (m_pq_ <= 0) m_pq_ = 16;
        if (d_eff_ <= 0) d_eff_ = prop_.dimension;
    }
    {
        std::ifstream f(dir + "/mt_codebook.bin", std::ios::binary);
        const int M_cb  = m_pq_;
        const int D_sub = (m_pq_ > 0 && d_eff_ > 0) ? d_eff_ / m_pq_ : 8;
        tier2_codebook_.resize((size_t)M_cb * 256 * D_sub);
        f.read(reinterpret_cast<char*>(tier2_codebook_.data()),
               tier2_codebook_.size() * sizeof(float));
        tier2_codebook_T_.resize(tier2_codebook_.size());
        build_tier2_codebook_T(
            tier2_codebook_.data(), M_cb, 256, D_sub,
            tier2_codebook_T_.data());
    }
    has_global_pq_ = false;
    if (meta_version >= 2) {
        const int M_cb  = m_pq_;
        const int D_sub = 8;
        std::ifstream fc(dir + "/mt_global_pq.bin", std::ios::binary);
        std::ifstream fx(dir + "/mt_global_codes.bin", std::ios::binary);
        if (fc && fx) {
            global_pq_codebook_.resize((size_t)M_cb * 256 * D_sub);
            fc.read(reinterpret_cast<char*>(global_pq_codebook_.data()),
                    global_pq_codebook_.size() * sizeof(float));
            uint64_t n = 0;
            fx.read(reinterpret_cast<char*>(&n), sizeof(n));
            global_codes_.resize((size_t)n * M_cb);
            global_pq_norm_sq_.resize((size_t)n);
            fx.read(reinterpret_cast<char*>(global_codes_.data()),
                    global_codes_.size() * sizeof(uint8_t));
            fx.read(reinterpret_cast<char*>(global_pq_norm_sq_.data()),
                    global_pq_norm_sq_.size() * sizeof(float));
            global_pq_codebook_T_.resize(global_pq_codebook_.size());
            build_tier2_codebook_T(
                global_pq_codebook_.data(), M_cb, 256, D_sub,
                global_pq_codebook_T_.data());
            has_global_pq_ = (fc.good() || fc.eof()) && (fx.good() || fx.eof());
        }
    }
    rpq_raw_space_ = false;
    rpq_residual_ = false;
    rpq_raw_centroids_.clear();
    clearRpqRawCentroidCaches();
    routing_pq_d_sub_ = 0;
    {
        std::ifstream fr(dir + "/mt_rpq_meta.bin", std::ios::binary);
        if (fr) {
            uint32_t hdr[4] = {0, 0, 0, 0};
            fr.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
            if (fr && hdr[0] == 0x314D5052u && hdr[2] > 0 && hdr[3] > 0) {
                rpq_raw_space_    = (hdr[1] != 0);
                routing_pq_d_sub_ = (int)hdr[2];
                routing_pq_m_     = (int)hdr[3];
            }
        }
    }
    {
        std::ifstream fr(dir + "/mt_rpq_res.bin", std::ios::binary);
        if (fr) {
            uint32_t hdr[3] = {0, 0, 0};
            fr.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
            const uint32_t expected_dim = static_cast<uint32_t>(routingPQM() * routingPQDSub());
            if (fr && hdr[0] == 0x31525052u && hdr[1] > 0 && hdr[2] == expected_dim) {
                std::vector<float> cbuf(static_cast<size_t>(hdr[1]) * hdr[2]);
                fr.read(reinterpret_cast<char*>(cbuf.data()),
                        static_cast<std::streamsize>(cbuf.size() * sizeof(float)));
                if (fr) {
                    rpq_raw_centroids_ = std::move(cbuf);
                    rpq_residual_ = true;
                }
            }
        }
    }
    has_routing_pq_ = false;
    if (meta_version >= 3) {
        const int M_cb  = routingPQM();
        const int D_sub = routingPQDSub();
        std::ifstream fc(dir + "/mt_routing_pq_codebook.bin", std::ios::binary);
        if (fc) {
            routing_pq_codebook_.resize((size_t)M_cb * ROUTING_PQ_K * D_sub);
            fc.read(reinterpret_cast<char*>(routing_pq_codebook_.data()),
                    routing_pq_codebook_.size() * sizeof(float));
            routing_pq_codebook_T_.resize(routing_pq_codebook_.size());
            build_tier2_codebook_T(
                routing_pq_codebook_.data(), M_cb, ROUTING_PQ_K, D_sub,
                routing_pq_codebook_T_.data());
            bool codes_ok = false;
            {
                std::ifstream fx(dir + "/mt_routing_pq_codes.bin", std::ios::binary);
                if (fx) {
                    uint64_t n = 0;
                    fx.read(reinterpret_cast<char*>(&n), sizeof(n));
                    routing_pq_codes_.resize((size_t)n * M_cb);
                    routing_pq_norm_sq_.resize((size_t)n);
                    fx.read(reinterpret_cast<char*>(routing_pq_codes_.data()),
                            routing_pq_codes_.size() * sizeof(uint8_t));
                    fx.read(reinterpret_cast<char*>(routing_pq_norm_sq_.data()),
                            routing_pq_norm_sq_.size() * sizeof(float));
                    codes_ok = (fx.good() || fx.eof());
                }
            }
            bool store_ok = graph_->loadRoutingPQ(dir + "/mt_routing_pq_store.bin");
            has_routing_pq_ = (fc.good() || fc.eof()) && codes_ok && store_ok && !routing_pq_codes_.empty();
        }
    }
    {
        std::ifstream f(dir + "/sq8.bin", std::ios::binary);
        if (f) {
            uint64_t n = 0; uint32_t da = 0;
            f.read(reinterpret_cast<char*>(&n),  sizeof(n));
            f.read(reinterpret_cast<char*>(&da), sizeof(da));
            if (f && n > 0 && da > 0) {
                sq8_dim_align_ = (int)da;
                sq8_codes_.resize((size_t)n * da);
                sq8_max_.resize((size_t)n);
                sq8_norm_.resize((size_t)n);
                f.read(reinterpret_cast<char*>(sq8_codes_.data()), sq8_codes_.size() * sizeof(int8_t));
                f.read(reinterpret_cast<char*>(sq8_max_.data()),   sq8_max_.size()   * sizeof(float));
                f.read(reinterpret_cast<char*>(sq8_norm_.data()),  sq8_norm_.size()  * sizeof(float));
                has_sq8_ = (f.good() || f.eof());
            }
        }
    }
    {
        std::ifstream f(dir + "/sq4.bin", std::ios::binary);
        if (f) {
            uint64_t n = 0; uint32_t st = 0;
            f.read(reinterpret_cast<char*>(&n),  sizeof(n));
            f.read(reinterpret_cast<char*>(&st), sizeof(st));
            // Header sanity: the record cast needs a 16B-multiple stride equal to the SQ4 code size for
            // d_eff_, and n must fit in the file (codes + max/norm[/min]); otherwise leave SQ4 disabled.
            const uint32_t st_expect = (uint32_t)(((d_eff_ + 1) / 2 + 15) & ~15);
            std::error_code fec;
            const uint64_t fsz = std::filesystem::file_size(dir + "/sq4.bin", fec);
            const bool hdr_ok = f && n > 0 && st > 0 && st % 16 == 0 && st == st_expect && !fec &&
                                n <= fsz && n * (uint64_t)(st + 8) + 12 <= fsz;
            if (f && n > 0 && st > 0 && !hdr_ok)
                fprintf(stderr, "[loadMultiTier] sq4.bin header invalid (n=%llu stride=%u expected stride=%u, file %llu B) — SQ4 disabled\n",
                        (unsigned long long)n, st, st_expect, (unsigned long long)fsz);
            if (hdr_ok) {
                sq4Alloc((size_t)n, (int)st);
                for (uint32_t j = 0; j < n; ++j)
                    f.read(reinterpret_cast<char*>(sq4CodesAt(j)), st);
                std::vector<float> tmp_max(n), tmp_norm(n), tmp_min(n, 0.f);
                f.read(reinterpret_cast<char*>(tmp_max.data()),  n * sizeof(float));
                f.read(reinterpret_cast<char*>(tmp_norm.data()), n * sizeof(float));
                // sq4_min_ appended in asymmetric format; old files lack it → default 0 (symmetric).
                f.read(reinterpret_cast<char*>(tmp_min.data()),  n * sizeof(float));
                for (uint32_t j = 0; j < n; ++j)
                    sq4MetaAt(j) = {tmp_max[j], tmp_norm[j], tmp_min[j], tmp_max[j] / 15.f};
                has_sq4_ = (f.good() || f.eof());
            }
        }
    }
    {
        std::ifstream f(dir + "/sq2.bin", std::ios::binary);
        if (f) {
            uint64_t n = 0; uint32_t st = 0;
            f.read(reinterpret_cast<char*>(&n),  sizeof(n));
            f.read(reinterpret_cast<char*>(&st), sizeof(st));
            if (f && n > 0 && st > 0) {
                sq2_stride_ = (int)st;
                sq2_codes_.resize((size_t)n * st);
                f.read(reinterpret_cast<char*>(sq2_codes_.data()), sq2_codes_.size() * sizeof(uint8_t));
                std::vector<float> tmp_range(n), tmp_norm(n), tmp_min(n, 0.f);
                f.read(reinterpret_cast<char*>(tmp_range.data()), n * sizeof(float));
                f.read(reinterpret_cast<char*>(tmp_norm.data()),  n * sizeof(float));
                // asymmetric: min appended; old symmetric files lack it → default 0 (symmetric approx)
                f.read(reinterpret_cast<char*>(tmp_min.data()),   n * sizeof(float));
                sq2_meta_.resize(n);
                for (size_t j = 0; j < n; ++j)
                    sq2_meta_[j] = {tmp_min[j], tmp_range[j], tmp_norm[j], tmp_range[j] / 3.f};
                has_sq2_ = (f.good() || f.eof());
            }
        }
    }
    // B3 Phase 1: per-vector RaBitQ x_over_x0 sidecar (meta_version 5). Absent / old index ⇒
    // has_rabitq_x0_ stays false ⇒ tier-1 ADC uses the constant √(π/2) path (bit-identical).
    has_rabitq_x0_ = false;
    rabitq_x0_.clear();
    if (meta_version >= 5) {
        std::ifstream f(dir + "/mt_rabitq_x0.bin", std::ios::binary);
        if (f) {
            uint64_t n = 0;
            f.read(reinterpret_cast<char*>(&n), sizeof(n));
            if (f && n > 0) {
                std::vector<uint16_t> h((size_t)n);
                f.read(reinterpret_cast<char*>(h.data()), (size_t)n * sizeof(uint16_t));
                if (f.good() || f.eof()) {
                    rabitq_x0_.resize((size_t)n);
                    for (size_t j = 0; j < (size_t)n; ++j) rabitq_x0_[j] = fp16_to_float(h[j]);
                    has_rabitq_x0_ = true;
                }
            }
        }
    }
    // SQ sidecars are indexed by node id: they must cover every ACTIVE id.
    // Requiring size == graph_->size() is too strict — when the only holes are
    // trailing tombstones (e.g. GIST: 20 dropped ids at the top of the range),
    // a sidecar sized activeCount() aligns perfectly for all live ids. Disable
    // only when the sidecar cannot cover the highest active id (a mid-range
    // hole shifts every subsequent row: OOB or silently wrong distances,
    // e.g. nytimes-256 zero-norm holes).
    {
        const size_t gn = graph_->size();
        size_t need = gn;
        while (need > 0 && graph_->isTombstone(static_cast<uint32_t>(need - 1)))
            --need;   // need = highest active node id + 1
        // Slightly-short sidecars (legacy files written with activeCount() while a
        // few ids near the top of the range are live) stay usable: pad the missing
        // rows with "infinitely far" metadata so sq{8,4,2}Dist reads stay in-bounds
        // and the padded ids simply never win. This preserves the (empirically
        // fine) pre-guard behavior minus the OOB. Files missing >1% of ids are
        // genuinely misaligned (mid-range holes shift every row) — disable those.
        const auto coverage_ok = [&](size_t have) {
            return have >= need || (need > 0 && have >= (need - need / 100));
        };
        constexpr float SQ_PAD_FAR = 1e30f;
        if (has_sq8_ && sq8_max_.size() < need) {
            if (coverage_ok(sq8_max_.size())) {
                fprintf(stderr, "[loadMultiTier] sq8.bin n=%zu < %zu — padding %zu far rows\n",
                        sq8_max_.size(), need, need - sq8_max_.size());
                sq8_codes_.resize(gn * static_cast<size_t>(sq8_dim_align_), 0);
                sq8_max_.resize(gn, 0.f);
                sq8_norm_.resize(gn, SQ_PAD_FAR);
            } else {
                fprintf(stderr, "[loadMultiTier] sq8.bin n=%zu < required %zu (graph %zu) — disabling SQ8 beam\n",
                        sq8_max_.size(), need, gn);
                has_sq8_ = false; sq8_codes_.clear(); sq8_max_.clear(); sq8_norm_.clear();
            }
        }
        if (has_sq4_ && sq4NodeCount() < need) {
            const size_t have4 = sq4NodeCount();
            if (coverage_ok(have4)) {
                fprintf(stderr, "[loadMultiTier] sq4.bin n=%zu < %zu — padding %zu far rows\n",
                        have4, need, need - have4);
                sq4_rec_.resize(gn * sq4_rstride_, 0);
                for (size_t j = have4; j < gn; ++j)
                    sq4MetaAt((uint32_t)j) = {0.f, SQ_PAD_FAR, 0.f, 0.f};
            } else {
                fprintf(stderr, "[loadMultiTier] sq4.bin n=%zu < required %zu (graph %zu) — disabling SQ4 beam\n",
                        have4, need, gn);
                has_sq4_ = false; sq4_rec_.clear();
            }
        }
        if (has_sq2_ && sq2_meta_.size() < need) {
            if (coverage_ok(sq2_meta_.size())) {
                fprintf(stderr, "[loadMultiTier] sq2.bin n=%zu < %zu — padding %zu far rows\n",
                        sq2_meta_.size(), need, need - sq2_meta_.size());
                if (!sq2_meta_.empty())
                    sq2_codes_.resize(gn * (sq2_codes_.size() / sq2_meta_.size()), 0);
                // SQ2Meta = {min, range, norm, inv3}: norm is the far field here.
                sq2_meta_.resize(gn, {0.f, 0.f, SQ_PAD_FAR, 0.f});
            } else {
                fprintf(stderr, "[loadMultiTier] sq2.bin n=%zu < required %zu (graph %zu) — disabling SQ2 beam\n",
                        sq2_meta_.size(), need, gn);
                has_sq2_ = false; sq2_codes_.clear(); sq2_meta_.clear();
            }
        }
    }
    // BAPQ: load variance-sorted dimension permutation (optional; absent on pre-BAPQ indices)
    {
        std::ifstream f(dir + "/bapq_perm.bin", std::ios::binary);
        if (f) {
            uint32_t n = 0;
            f.read(reinterpret_cast<char*>(&n), sizeof(n));
            if (f && n > 0) {
                bapq_perm_.resize(n);
                f.read(reinterpret_cast<char*>(bapq_perm_.data()), n * sizeof(int));
                if (!f.good() && !f.eof()) bapq_perm_.clear();
            }
        }
    }
    // SAQ: load per-subspace PCA rotation matrices (optional; absent on pre-SAQ indices)
    saq_rots_.clear();
    {
        std::ifstream f(dir + "/saq_rots.bin", std::ios::binary);
        if (f) {
            uint32_t m = 0, dsub = 0;
            f.read(reinterpret_cast<char*>(&m),    sizeof(uint32_t));
            f.read(reinterpret_cast<char*>(&dsub), sizeof(uint32_t));
            if (f && m > 0 && dsub > 0) {
                // Validate against index parameters to catch mismatched saves.
                const uint32_t exp_m    = (uint32_t)routing_pq_m_;
                const uint32_t exp_dsub = routing_pq_m_ > 0
                                          ? (uint32_t)routingPQDSub() : 0u;
                if (m != exp_m || dsub != exp_dsub) {
                    fprintf(stderr, "[loadMultiTier] SAQ: saq_rots.bin mismatch "
                            "(file m=%u dsub=%u, index m=%u dsub=%u) — skipping SAQ\n",
                            m, dsub, exp_m, exp_dsub);
                } else {
                    saq_rots_.resize((size_t)m * dsub * dsub);
                    f.read(reinterpret_cast<char*>(saq_rots_.data()), saq_rots_.size() * sizeof(float));
                    if (!f.good() && !f.eof()) saq_rots_.clear();
                }
            }
        }
    }
    {
        std::ifstream f(dir + "/mt_idmap.bin", std::ios::binary);
        if (f) {
            uint64_t n = 0;
            f.read(reinterpret_cast<char*>(&n), sizeof(n));
            if (f && n > 0) {
                id_to_external_.resize((size_t)n);
                f.read(reinterpret_cast<char*>(id_to_external_.data()), n * sizeof(uint32_t));
                if (!(f.good() || f.eof())) id_to_external_.clear();
            }
        }
    }
    // Load SOAR secondary cluster IDs (mt_soar_cids.bin).
    // Format: uint64_t n + n × uint32_t (secondary CID per node).
    // Absent on non-SOAR indices; silently skipped.
    has_soar_ = false;
    secondary_cid_.clear();
    {
        std::ifstream f(dir + "/mt_soar_cids.bin", std::ios::binary);
        if (f) {
            uint64_t n = 0;
            f.read(reinterpret_cast<char*>(&n), sizeof(n));
            if (f && n > 0) {
                secondary_cid_.resize((size_t)n);
                f.read(reinterpret_cast<char*>(secondary_cid_.data()),
                       (size_t)n * sizeof(uint32_t));
                // has_soar_ stays false: secondary_cid_ is loaded for future use,
                // but SOAR secondary search is disabled by default (K=256 shows +0.0005
                // recall at 2× seeding cost — not worth the QPS penalty).
                // Enable via has_soar_=true after load() to opt-in.
                fprintf(stderr, "[loadMultiTier] SOAR data loaded: N=%llu (search disabled)\n",
                        (unsigned long long)n);
            }
        }
    }
    // Load or compute edge_lens (FINGER gate sidecar).
    // Sidecar is absent on indices built before FINGER SQ4 support was added;
    // compute from raw_flat_ on first load and persist for subsequent loads.
    {
        std::string el_path = dir + "/edge_lens.bin";
        std::ifstream el_is(el_path, std::ios::binary);
        if (!el_is || !graph_->loadEdgeLens(el_is)) {
            if (!raw_flat_.empty()) {
                fprintf(stderr, "[ArcFlare] Computing edge_lens from raw_flat_...\n");
                computeEdgeLensFromRaw();
                std::ofstream el_os(el_path, std::ios::binary);
                if (el_os) graph_->saveEdgeLens(el_os);
                fprintf(stderr, "[ArcFlare] edge_lens saved to %s\n", el_path.c_str());
            }
        }
    }
    // B1: optional HNSW upper layers; any inconsistency => ignored (legacy seeding), never fatal.
    hnsw_upper_.clear();
    upper_sq4u_once_ = std::make_unique<std::once_flag>();
    upper_sq4u_codes_.clear();
    upper_pdsq8_once_ = std::make_unique<std::once_flag>();
    upper_pdsq8_codes_.clear();
    {
        std::ifstream f(dir + "/mt_hnsw_upper.bin", std::ios::binary);
        if (f && !HnswUpper::read(f, (uint64_t)graph_->size(), hnsw_upper_)) {
            hnsw_upper_.clear();
            fprintf(stderr, "[loadMultiTier] mt_hnsw_upper.bin invalid or N mismatch — ignored (hnsw_seed falls back to legacy seeding)\n");
        }
    }
    // SQ4U: optional sidecar; any inconsistency (short, magic/version, N, d_eff, stride, trailing bytes) => store
    // disabled with a warning, never fatal. No far-row padding: a meta-less store has no "infinitely far" encoding.
    clearSQ4U();
    {
        const std::string path = dir + "/mt_sq4u.bin";
        std::ifstream f(path, std::ios::binary);
        if (f) {
            auto bad = [&](const char* why) {
                clearSQ4U();
                fprintf(stderr, "[loadMultiTier] mt_sq4u.bin invalid (%s) — sq4u disabled\n", why);
            };
            uint32_t magic = 0, ver = 0, de = 0, st = 0; uint64_t n = 0, fp = 0, ph = 0; float step = 0.f;
            uint8_t hdr[kSq4uHashedHdr];
            f.read(reinterpret_cast<char*>(hdr), (std::streamsize)sizeof hdr); f.read(reinterpret_cast<char*>(&ph), 8);
            if (f) {
                std::memcpy(&magic, hdr, 4); std::memcpy(&ver, hdr + 4, 4); std::memcpy(&n, hdr + 8, 8); std::memcpy(&de, hdr + 16, 4);
                std::memcpy(&st, hdr + 20, 4); std::memcpy(&step, hdr + 24, 4); std::memcpy(&fp, hdr + 28, 8);
            }
            if (!f) bad("short header");
            else if (magic != 0x55345153u || (ver != 4 && ver != 5)) bad("magic/version");
            else if (n != (uint64_t)graph_->size()) bad("N mismatch");
            else if (ver == 4 && ((int)de != d_eff_ || (int)st != sq4u::stride_for(d_eff_))) bad("d_eff/stride mismatch");
            else if (ver == 5 && (de < 16 || (de & (de - 1)) != 0 || (int)de > prop_.dimension || (int)st != sq4u::stride_for((int)de))) bad("pca_dim/stride mismatch");
            else if (!(step > 0.f) || !std::isfinite(step)) bad("step");
            else if (fp != sq8Fingerprint()) bad("SQ8 fingerprint mismatch: built for a different node order/content");
            else {
                std::vector<float> lo((size_t)de);
                f.read(reinterpret_cast<char*>(lo.data()), (std::streamsize)(lo.size() * 4));
                std::vector<float, AlignedAlloc<float, 64>> proj;
                if (ver == 5) {
                    proj.resize(static_cast<size_t>(de) * prop_.dimension);
                    if (f) f.read(reinterpret_cast<char*>(proj.data()), (std::streamsize)(proj.size() * 4));
                }
                std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> rec((size_t)n * st);
                if (f) f.read(reinterpret_cast<char*>(rec.data()), (std::streamsize)rec.size());
                if (!f) bad("truncated");
                else if (f.peek() != std::ifstream::traits_type::eof()) bad("trailing bytes");
                else if (!std::all_of(lo.begin(), lo.end(), [](float v) { return std::isfinite(v); })) bad("non-finite lo[]");
                else if (ver == 5 && !std::all_of(proj.begin(), proj.end(), [](float v) { return std::isfinite(v); })) bad("non-finite proj_mat[]");
                else if (ph != sq4uFileHash(hdr, lo.data(), lo.size(),
                                            ver == 5 ? proj.data() : nullptr,
                                            ver == 5 ? proj.size() : 0,
                                            rec.data(), rec.size())) bad("file hash mismatch: header/lo[]/records corrupted");
                else {
                    sq4u_lo_ = std::move(lo);
                    sq4u_proj_mat_ = std::move(proj);
                    sq4u_proj_i8_once_ = std::make_unique<std::once_flag>();
                    sq4u_proj_i8_.clear(); sq4u_proj_row_scale_.clear(); sq4u_proj_row_sum_.clear();
                    sq4u_proj_cpad_ = 0;
                    has_sq4u_proj_ = (ver == 5);
                    sq4u_dim_ = (int)de;
                    sq4u_rec_ = std::move(rec);
                    sq4u_step_ = step;
                    sq4u_stride_ = (int)st;
                    has_sq4u_ = true;
                }
            }
        }
    }
    rebuildCentroidRPQSpace();
    resetRawVarSorted();
    resetRawU8();
    has_multi_tier_ = true;
}

} // namespace ArcFlare
