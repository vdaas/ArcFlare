// src/Index.cpp
#include "arcflare/Index.hpp"
#include "arcflare/SmallN.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/AnisoPQ.hpp"
#include "arcflare/QueryNorm.hpp"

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
#include <stdexcept>
#include <streambuf>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <queue>
#include <random>
#include <shared_mutex>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace ArcFlare {

inline int safe_cap_mul(int a, int b) {
    if (a <= 0 || b <= 0) return 0;
    const int64_t p = static_cast<int64_t>(a) * static_cast<int64_t>(b);
    return static_cast<int>(std::min<int64_t>(p, std::numeric_limits<int>::max() - 17));
}

// Exact-distance accounting for SearchContext::stats (used to prove no exact fp16
// distance during quantized traversal).
namespace {
thread_local uint64_t g_exact_n = 0;   // vectors scored by exact fp16 kernels on this thread
template <class... A> inline __attribute__((always_inline)) float cnt_l2_fp16(A... a)    { ++g_exact_n;     return l2_sq_f32_fp16(a...); }
template <class... A> inline __attribute__((always_inline)) float cnt_l2_fp16_ee(A... a) { ++g_exact_n;     return l2_sq_f32_fp16_early_exit(a...); }
template <class... A> inline __attribute__((always_inline)) float cnt_ip_fp16(A... a)    { ++g_exact_n;     return ip_f32_fp16(a...); }
template <class... A> inline __attribute__((always_inline)) void  cnt_ip_fp16_4x(A... a) { g_exact_n += 4;  ip_f32_fp16_4x(a...); }
template <class... A> inline __attribute__((always_inline)) void  cnt_ip_fp16_8x(A... a) { g_exact_n += 8;  ip_f32_fp16_8x(a...); }
template <class... A> inline __attribute__((always_inline)) void  cnt_l2_fp16_4x(A... a) { g_exact_n += 4;  l2_sq_f32_fp16_4x(a...); }
template <class... A> inline __attribute__((always_inline)) void  cnt_l2_fp16_8x(A... a) { g_exact_n += 8;  l2_sq_f32_fp16_8x(a...); }
}  // namespace
#define l2_sq_f32_fp16            cnt_l2_fp16
#define l2_sq_f32_fp16_early_exit cnt_l2_fp16_ee
#define ip_f32_fp16               cnt_ip_fp16
#define ip_f32_fp16_4x            cnt_ip_fp16_4x
#define ip_f32_fp16_8x            cnt_ip_fp16_8x
#define l2_sq_f32_fp16_4x         cnt_l2_fp16_4x
#define l2_sq_f32_fp16_8x         cnt_l2_fp16_8x

namespace {

// Angular encode of a vector whose fp32 |v|^2 < 1e-12 (the caller's rare branch): a tiny non-zero vector is
// normalized (double-precision inverse norm), a true zero or non-finite vector is stored as zeros (a hole).
__attribute__((noinline, cold)) void store_tiny_angular_row(const float* v, int D, uint16_t* dst) {
    const double inv = tiny_inv_norm(v, static_cast<size_t>(D));
    for (int j = 0; j < D; ++j) dst[j] = inv > 0.0 ? float_to_fp16(static_cast<float>(v[j] * inv)) : uint16_t(0);
}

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

inline __attribute__((always_inline)) void insert8_filtered_lp(BeamPool& lp, const uint32_t* ids, const float* dists) {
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

inline __attribute__((always_inline)) void insert4_filtered_lp(BeamPool& lp, const uint32_t* ids, const float* d4) {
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

// Unified SQ4U L2 SIMD evaluator shared across beam search, coloc scan, and interleaved batch.
template <int STRIDE>
struct Sq4uEvalCtx {
    const int8_t* uq;
    int32_t qq2;
    float step;
    float h2;
#if defined(__AVX512BW__)
    __m512i m0F5;
#if !defined(__AVX512VNNI__)
    __m512i ones5;
#endif
    __m512i q_a0, q_a1, q_a2, q_a3;
#elif defined(__AVX2__)
    __m256i m0F, ones;
    __m256i q_b[8];
#endif

    __attribute__((always_inline)) inline Sq4uEvalCtx(const int8_t* uq_, int32_t qq2_, float step_)
        : uq(uq_), qq2(qq2_), step(step_), h2((step_ * 0.5f) * (step_ * 0.5f)) {
#if defined(__AVX512BW__)
        m0F5 = _mm512_set1_epi8(0x0F);
#if !defined(__AVX512VNNI__)
        ones5 = _mm512_set1_epi16(1);
#endif
        if constexpr (STRIDE == 16) {
            q_a0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq)));
            q_a1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq + 16)));
            q_a2 = _mm512_set_epi32(0,0,0,0, 0,0,0,0, 0,0,0,0, 12,8,4,0);
            q_a3 = _mm512_setzero_si512();
        } else if constexpr (STRIDE == 32) {
            q_a0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq)));
            q_a1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 32)));
            q_a2 = _mm512_set_epi32(0,0,0,0, 0,0,0,0, 0,0,0,0, 24,16,8,0);
            q_a3 = _mm512_setzero_si512();
        } else if constexpr (STRIDE == 64) {
            q_a0 = _mm512_loadu_si512(reinterpret_cast<const void*>(uq));
            q_a1 = _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 64));
            q_a2 = q_a3 = _mm512_setzero_si512();
        } else {
            q_a0 = _mm512_loadu_si512(reinterpret_cast<const void*>(uq));
            q_a1 = _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 64));
            q_a2 = _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 128));
            q_a3 = _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 192));
        }
#elif defined(__AVX2__)
        m0F  = _mm256_set1_epi8(0x0F);
        ones = _mm256_set1_epi16(1);
        if constexpr (STRIDE == 16) {
            q_b[0] = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq)));
            q_b[1] = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq + 16)));
        } else {
            constexpr int nchunks = STRIDE / 32;
            for (int c = 0; c < nchunks; ++c) {
                q_b[2 * c]     = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 64 * c));
                q_b[2 * c + 1] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 64 * c + 32));
            }
        }
#endif
    }

#if defined(__AVX512BW__) || defined(__AVX2__)
    __attribute__((always_inline)) inline __m128 i32_to_dist4(__m128i vs) const {
        const __m128i arg = _mm_add_epi32(_mm_set1_epi32(qq2), _mm_slli_epi32(vs, 2));
        return _mm_mul_ps(_mm_set1_ps(h2), _mm_cvtepi32_ps(arg));
    }

    __attribute__((always_inline)) inline __m256 i32_to_dist8(__m256i vs8) const {
        const __m256i arg = _mm256_add_epi32(_mm256_set1_epi32(qq2), _mm256_slli_epi32(vs8, 2));
        return _mm256_mul_ps(_mm256_set1_ps(h2), _mm256_cvtepi32_ps(arg));
    }
#endif

#if defined(__AVX512BW__)
    __attribute__((always_inline)) inline __m512i eval_pair5(__m512i v, __m512i qe, __m512i qo) const {
        const __m512i lo = _mm512_and_si512(v, m0F5);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
        const __m512i we = _mm512_sub_epi8(lo, qe);
        const __m512i wo = _mm512_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__)
        __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, we);
        return _mm512_dpbusd_epi32(p, hi, wo);
#else
        const __m512i a = _mm512_maddubs_epi16(lo, we);
        const __m512i b = _mm512_maddubs_epi16(hi, wo);
        return _mm512_madd_epi16(_mm512_add_epi16(a, b), ones5);
#endif
    }
#elif defined(__AVX2__)
    __attribute__((always_inline)) inline __m256i eval_pair2(__m256i v, __m256i qe, __m256i qo) const {
        const __m256i lo = _mm256_and_si256(v, m0F);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
        const __m256i we = _mm256_sub_epi8(lo, qe);
        const __m256i wo = _mm256_sub_epi8(hi, qo);
        const __m256i a  = _mm256_maddubs_epi16(lo, we);
        const __m256i b  = _mm256_maddubs_epi16(hi, wo);
        return _mm256_madd_epi16(_mm256_add_epi16(a, b), ones);
    }
#endif

#if defined(__AVX512BW__) || defined(__AVX2__)
    __attribute__((always_inline)) inline __m128 eval4(const uint8_t* const* ptrs, int k) const {
        return i32_to_dist4(eval4_ptrs_i32(ptrs, k));
    }

    __attribute__((always_inline)) inline __m128i eval4_ptrs_i32(const uint8_t* const* ptrs, int k) const {
#if defined(__AVX512BW__)
        if constexpr (STRIDE == 16) {
            __m512i v = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k])));
            v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 1])), 1);
            v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 2])), 2);
            v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 3])), 3);
            __m512i t = eval_pair5(v, q_a0, q_a1);
            t = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, _MM_PERM_CDAB));
            t = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, _MM_PERM_BADC));
            return _mm512_castsi512_si128(_mm512_permutexvar_epi32(q_a2, t));
        } else if constexpr (STRIDE == 32) {
            __m512i v01 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k])));
            v01 = _mm512_inserti64x4(v01, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 1])), 1);
            __m512i v23 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 2])));
            v23 = _mm512_inserti64x4(v23, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 3])), 1);
            __m512i t01 = eval_pair5(v01, q_a0, q_a1);
            __m512i t23 = eval_pair5(v23, q_a0, q_a1);
            t01 = _mm512_add_epi32(t01, _mm512_shuffle_epi32(t01, _MM_PERM_CDAB));
            t23 = _mm512_add_epi32(t23, _mm512_shuffle_epi32(t23, _MM_PERM_CDAB));
            t01 = _mm512_add_epi32(t01, _mm512_shuffle_epi32(t01, _MM_PERM_BADC));
            t23 = _mm512_add_epi32(t23, _mm512_shuffle_epi32(t23, _MM_PERM_BADC));
            t01 = _mm512_add_epi32(t01, _mm512_shuffle_i32x4(t01, t01, _MM_PERM_CDAB));
            t23 = _mm512_add_epi32(t23, _mm512_shuffle_i32x4(t23, t23, _MM_PERM_CDAB));
            return _mm512_castsi512_si128(_mm512_permutex2var_epi32(t01, q_a2, t23));
        } else if constexpr (STRIDE == 64) {
            return hsum4_i32_avx512_vec(
                eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptrs[k])),     q_a0, q_a1),
                eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptrs[k + 1])), q_a0, q_a1),
                eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptrs[k + 2])), q_a0, q_a1),
                eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptrs[k + 3])), q_a0, q_a1));
        } else {
            auto eval_u128 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m512i {
                return _mm512_add_epi32(
                    eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptr)),      q_a0, q_a1),
                    eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptr + 64)), q_a2, q_a3));
            };
            return hsum4_i32_avx512_vec(eval_u128(ptrs[k]), eval_u128(ptrs[k + 1]),
                                          eval_u128(ptrs[k + 2]), eval_u128(ptrs[k + 3]));
        }
#else
        if constexpr (STRIDE == 16) {
            const __m256i v01 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k]))),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 1])), 1);
            const __m256i v23 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 2]))),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 3])), 1);
            const __m256i h1 = _mm256_hadd_epi32(eval_pair2(v01, q_b[0], q_b[1]),
                                                 eval_pair2(v23, q_b[0], q_b[1]));
            const __m256i h2 = _mm256_hadd_epi32(h1, h1);
            return _mm_unpacklo_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256(h2, 1));
        } else if constexpr (STRIDE == 32) {
            const __m256i h01 = _mm256_hadd_epi32(
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k])),     q_b[0], q_b[1]),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 1])), q_b[0], q_b[1]));
            const __m256i h23 = _mm256_hadd_epi32(
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 2])), q_b[0], q_b[1]),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 3])), q_b[0], q_b[1]));
            const __m256i h = _mm256_hadd_epi32(h01, h23);
            return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
        } else if constexpr (STRIDE == 64) {
            auto eval_u64 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m256i {
                return _mm256_add_epi32(
                    eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)),      q_b[0], q_b[1]),
                    eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32)), q_b[2], q_b[3]));
            };
            return hsum4_i32_avx2_vec(eval_u64(ptrs[k]), eval_u64(ptrs[k + 1]),
                                      eval_u64(ptrs[k + 2]), eval_u64(ptrs[k + 3]));
        } else {
            auto eval_u128 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m256i {
                const __m256i p0 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)),      q_b[0], q_b[1]);
                const __m256i p1 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32)), q_b[2], q_b[3]);
                const __m256i p2 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 64)), q_b[4], q_b[5]);
                const __m256i p3 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 96)), q_b[6], q_b[7]);
                return _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3));
            };
            return hsum4_i32_avx2_vec(eval_u128(ptrs[k]), eval_u128(ptrs[k + 1]),
                                      eval_u128(ptrs[k + 2]), eval_u128(ptrs[k + 3]));
        }
#endif
    }

    __attribute__((always_inline)) inline __m128i eval4_contig_i32(const uint8_t* p) const {
#if defined(__AVX512BW__)
        if constexpr (STRIDE == 16) {
            __m512i t = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p)), q_a0, q_a1);
            t = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, _MM_PERM_CDAB));
            t = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, _MM_PERM_BADC));
            return _mm512_castsi512_si128(_mm512_permutexvar_epi32(q_a2, t));
        } else if constexpr (STRIDE == 32) {
            __m512i t01 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p)),      q_a0, q_a1);
            __m512i t23 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 64)), q_a0, q_a1);
            t01 = _mm512_add_epi32(t01, _mm512_shuffle_epi32(t01, _MM_PERM_CDAB));
            t23 = _mm512_add_epi32(t23, _mm512_shuffle_epi32(t23, _MM_PERM_CDAB));
            t01 = _mm512_add_epi32(t01, _mm512_shuffle_epi32(t01, _MM_PERM_BADC));
            t23 = _mm512_add_epi32(t23, _mm512_shuffle_epi32(t23, _MM_PERM_BADC));
            t01 = _mm512_add_epi32(t01, _mm512_shuffle_i32x4(t01, t01, _MM_PERM_CDAB));
            t23 = _mm512_add_epi32(t23, _mm512_shuffle_i32x4(t23, t23, _MM_PERM_CDAB));
            return _mm512_castsi512_si128(_mm512_permutex2var_epi32(t01, q_a2, t23));
        } else if constexpr (STRIDE == 64) {
            return hsum4_i32_avx512_vec(
                eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p)),       q_a0, q_a1),
                eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 64)),  q_a0, q_a1),
                eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 128)), q_a0, q_a1),
                eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 192)), q_a0, q_a1));
        } else {
            auto eval_u128 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m512i {
                return _mm512_add_epi32(
                    eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptr)),      q_a0, q_a1),
                    eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptr + 64)), q_a2, q_a3));
            };
            return hsum4_i32_avx512_vec(eval_u128(p), eval_u128(p + 128), eval_u128(p + 256), eval_u128(p + 384));
        }
#else
        if constexpr (STRIDE == 16) {
            const __m256i h1 = _mm256_hadd_epi32(
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)),      q_b[0], q_b[1]),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)), q_b[0], q_b[1]));
            const __m256i h2 = _mm256_hadd_epi32(h1, h1);
            return _mm_unpacklo_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256(h2, 1));
        } else if constexpr (STRIDE == 32) {
            const __m256i h01 = _mm256_hadd_epi32(
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)),      q_b[0], q_b[1]),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)), q_b[0], q_b[1]));
            const __m256i h23 = _mm256_hadd_epi32(
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64)), q_b[0], q_b[1]),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 96)), q_b[0], q_b[1]));
            const __m256i h = _mm256_hadd_epi32(h01, h23);
            return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
        } else if constexpr (STRIDE == 64) {
            auto eval_u64 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m256i {
                return _mm256_add_epi32(
                    eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)),      q_b[0], q_b[1]),
                    eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32)), q_b[2], q_b[3]));
            };
            return hsum4_i32_avx2_vec(eval_u64(p), eval_u64(p + 64), eval_u64(p + 128), eval_u64(p + 192));
        } else {
            auto eval_u128 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m256i {
                const __m256i p0 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)),      q_b[0], q_b[1]);
                const __m256i p1 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32)), q_b[2], q_b[3]);
                const __m256i p2 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 64)), q_b[4], q_b[5]);
                const __m256i p3 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 96)), q_b[6], q_b[7]);
                return _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3));
            };
            return hsum4_i32_avx2_vec(eval_u128(p), eval_u128(p + 128), eval_u128(p + 256), eval_u128(p + 384));
        }
#endif
    }
#endif
};

#if defined(__AVX2__) && defined(_OPENMP)
__attribute__((always_inline)) inline bool should_use_scan_global(int n_probe) {
    static const int env_global = []() -> int {
        const char* s = getenv("AF_SCAN_GLOBAL");
        return s ? atoi(s) : -1;
    }();
    return (env_global >= 0) ? (env_global != 0) : (n_probe > 0);
}
#endif

__attribute__((always_inline)) inline const float* prepare_query_norm_pad(
    const float* query, int qdim, int D, size_t qpad_dim, bool is_angular, SearchContext& ctx)
{
    const float* q_src = query;
    const int n_copy = std::min(qdim, D);
    if (is_angular) {
        ctx.q_normalized.assign(query, query + n_copy);
        float norm2 = 0.f;
        for (float v : ctx.q_normalized) norm2 += v * v;
        if (norm2 > kQueryNormSqMin) {
            const float inv = 1.f / std::sqrt(norm2);
            for (float& v : ctx.q_normalized) v *= inv;
        }
        q_src = ctx.q_normalized.data();
    }
    ctx.q_padded.assign(qpad_dim, 0.f);
    std::copy(q_src, q_src + n_copy, ctx.q_padded.begin());
    return ctx.q_padded.data();
}

__attribute__((always_inline)) inline void reset_visited_for_query(
    SearchContext& ctx, bool use_ht, size_t ht_cap, size_t vis_words)
{
    if (use_ht) {
        ctx.vis_ht.reset(ht_cap);
        return;
    }
    if (ctx.vis.size() != vis_words) {
        ctx.vis.assign(vis_words, 0ULL);
    } else {
        for (uint32_t id : ctx.vis_list) ctx.vis[id >> 6] = 0ULL;
    }
    ctx.vis_list.clear();
    if (ctx.vis_list.capacity() < 16384) ctx.vis_list.reserve(16384);
}

__attribute__((always_inline)) inline bool check_no_improve(
    const BeamPool& lp, int k_out, int no_improve_limit, float& d_k_prev, int& no_improve_cnt)
{
    if (k_out > 0 && lp.size_ >= k_out) {
        const float d_k_cur = lp.data_[k_out - 1].dist;
        if (d_k_cur < d_k_prev - 1e-8f) {
            d_k_prev = d_k_cur;
            no_improve_cnt = 0;
        } else if (++no_improve_cnt >= no_improve_limit) {
            return true;
        }
    }
    return false;
}

inline void transform_bapq_saq(
    const float* x_rot, int D, int M_PQ, int D_sub,
    const std::vector<int>& bapq_perm, const std::vector<float>& saq_rots,
    std::vector<float>& tmp_bapq, std::vector<float>& out_saq, const float*& q_out)
{
    q_out = x_rot;
    if (!bapq_perm.empty()) {
        tmp_bapq.resize(static_cast<size_t>(D));
        for (int d = 0; d < D; ++d) tmp_bapq[d] = x_rot[bapq_perm[d]];
        q_out = tmp_bapq.data();
    }
    if (!saq_rots.empty()) {
        out_saq.resize(static_cast<size_t>(D));
        for (int s = 0; s < M_PQ; ++s) {
            const float* R_T = saq_rots.data() + static_cast<size_t>(s) * D_sub * D_sub;
            const float* in  = q_out + s * D_sub;
            float*       out = out_saq.data() + s * D_sub;
            for (int j = 0; j < D_sub; ++j) {
                float acc = 0.f;
                for (int k = 0; k < D_sub; ++k) acc += R_T[j * D_sub + k] * in[k];
                out[j] = acc;
            }
        }
        q_out = out_saq.data();
    }
}

inline __attribute__((always_inline)) void emit_sorted_topk(
    std::vector<SearchResult>& final_results,
    int k_out, bool take_sqrt, const std::vector<uint32_t>& id_to_external,
    uint32_t* flat_ids, float* flat_dists)
{
    if (take_sqrt)
        for (auto& r : final_results) r.distance = std::sqrt(std::max(0.f, r.distance));
    if (!id_to_external.empty())
        for (auto& r : final_results)
            if (r.id < id_to_external.size()) r.id = id_to_external[r.id];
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

inline __attribute__((always_inline)) void finalize_topk_results(
    std::vector<SearchResult>& final_results,
    int k_out, bool take_sqrt, const std::vector<uint32_t>& id_to_external,
    uint32_t* flat_ids, float* flat_dists)
{
    if (k_out <= 0) {
        final_results.clear();
        return;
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
    emit_sorted_topk(final_results, k_out, take_sqrt, id_to_external, flat_ids, flat_dists);
}

template <int STRIDE>
inline __attribute__((always_inline)) void sq4u_score_unvis_lp(
    const int8_t* uq, int32_t q_sq4u_qq2, float sq4u_step,
    const uint32_t* u_ids, const uint8_t* const* u_ptrs, int u_cnt,
    BeamPool& lp)
{
    if (u_cnt <= 0) return;
    int ui = 0;
#if defined(__AVX512BW__) || defined(__AVX2__)
    const Sq4uEvalCtx<STRIDE> ec(uq, q_sq4u_qq2, sq4u_step);
    alignas(32) float d8[8];
    for (; ui + 8 <= u_cnt; ui += 8) {
        const __m128 d_lo = ec.eval4(u_ptrs, ui);
        const __m128 d_hi = ec.eval4(u_ptrs, ui + 4);
        _mm256_store_ps(d8, _mm256_set_m128(d_hi, d_lo));
        insert8_filtered_lp(lp, u_ids + ui, d8);
    }
    if (ui + 4 <= u_cnt) {
        float d4[4];
        _mm_storeu_ps(d4, ec.eval4(u_ptrs, ui));
        insert4_filtered_lp(lp, u_ids + ui, d4);
        ui += 4;
    }
#endif
    for (; ui < u_cnt; ++ui) {
        lp.insert(u_ids[ui], sq4u::dist_from_S(sq4u::S_kernel(u_ptrs[ui], uq, STRIDE), q_sq4u_qq2, sq4u_step));
    }
}

template <int STRIDE, bool USE_HT = false, bool STREAM_PF = true>
inline __attribute__((always_inline)) uint64_t sq4u_score_coloc_sbv_lp(
    const int8_t* uq, int32_t q_sq4u_qq2, float sq4u_step,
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
                const float d = sq4u::dist_from_S(sq4u::S_kernel(vp, uq, STRIDE), q_sq4u_qq2, sq4u_step);
                lp.insert(u, d);
                ++scored;
            }
        }
        ++ni;
    }
    if (ni >= u_cnt) return scored;

#if defined(__AVX512BW__) || defined(__AVX2__)
    const Sq4uEvalCtx<STRIDE> ec(uq, q_sq4u_qq2, sq4u_step);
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
        const __m128i s_lo = ec.eval4_contig_i32(p);
        const __m128i s_hi = ec.eval4_contig_i32(p + static_cast<size_t>(4) * STRIDE);
        const __m256  vd8  = ec.i32_to_dist8(_mm256_set_m128i(s_hi, s_lo));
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
        const __m128i s4  = ec.eval4_contig_i32(u_blk + ni * static_cast<size_t>(STRIDE));
        const __m128  vd4 = ec.i32_to_dist4(s4);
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
        const float d = sq4u::dist_from_S(sq4u::S_kernel(vp, uq, STRIDE), q_sq4u_qq2, sq4u_step);
        ++scored;
        if (d < lp.data_[lp.size_ - 1].dist) check_mark_insert(u_ids[ni], d);
    }
    return scored;
}

inline __attribute__((always_inline)) int32_t pdsq8_dot_1x(const uint8_t* p, const int8_t* q_pd_i8, int pd_dmain) {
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
    return hsum_i32_avx2(acc);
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
        for (; j + 16 <= d_act; j += 16) {
            const __m512 vq = _mm512_loadu_ps(q_ptr + j);
            const __m512 vl = _mm512_loadu_ps(pd_lo + j);
            const __m512 vs = _mm512_loadu_ps(pd_step + j);
            vbias = _mm512_fmadd_ps(vq, vl, vbias);
            const __m512 vw = _mm512_mul_ps(vq, vs);
            _mm512_store_ps(qt + j, vw);
            vmax = _mm512_max_ps(vmax, _mm512_abs_ps(vw));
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

template <bool USE_HT>
inline __attribute__((always_inline)) int pdsq8_collect_unvis(
    const uint32_t* __restrict pd_ids, size_t chunk_start, size_t chunk_end,
    size_t N, const uint8_t* __restrict pd_base, int pd_dmain, int pd_cl,
    VisitedHashTable& vis_ht, std::vector<uint64_t>& vis, std::vector<uint32_t>& vis_list,
    uint32_t* __restrict unvis_ids, const uint8_t** __restrict unvis_ptrs)
{
    int unvis_cnt = 0;
    for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
        const uint32_t u = pd_ids[ni];
        if (u >= N) [[unlikely]] continue;
        if constexpr (USE_HT) {
            if (vis_ht.check_and_mark(u)) continue;
        } else {
            const uint64_t bit = 1ULL << (u & 63);
            uint64_t& word = vis[u >> 6];
            if (word & bit) continue;
            word |= bit;
            vis_list.push_back(u);
        }
        const uint8_t* vp = pd_base + static_cast<size_t>(u) * static_cast<size_t>(pd_dmain);
        for (int cl = 0; cl < pd_cl; ++cl) __builtin_prefetch(vp + 64 * cl, 0, 1);
        unvis_ids[unvis_cnt]  = u;
        unvis_ptrs[unvis_cnt] = vp;
        ++unvis_cnt;
    }
    return unvis_cnt;
}

inline __attribute__((always_inline)) void pdsq8_score_unvis_lp(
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
                lp.insert8(unvis_ids + ui, d8);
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
                for (int j = 0; j < 4; ++j) lp.insert(unvis_ids[ui + j], d8[j]);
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
template <bool EVAL8>
inline __attribute__((always_inline)) HnswUpper::DescendResult pdsq8_descend_upper(
    const HnswUpper& hnsw_upper,
    const std::vector<uint32_t>& entry_points,
    const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& raw_pdsq8_codes,
    const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& upper_pdsq8_codes,
    size_t N, int pd_dmain, const int8_t* q_pd_i8, float pdsq8_bias, float pdsq8_scale)
{
    const uint8_t* const pd_base = raw_pdsq8_codes.data();
    const int pd_seed_cl = std::min(4, pd_dmain / 64);
    auto alive_id = [&](uint32_t id) __attribute__((always_inline)) { return id < N; };
    auto pd_d1_raw = [&](uint32_t id) __attribute__((always_inline)) -> float {
        if (id < N)
            return pdsq8_bias - pdsq8_scale * static_cast<float>(
                pdsq8_dot_1x(pd_base + static_cast<size_t>(id) * static_cast<size_t>(pd_dmain),
                             q_pd_i8, pd_dmain));
        return std::numeric_limits<float>::infinity();
    };
    const size_t up_pd_bytes = hnsw_upper.hasDense()
        ? hnsw_upper.dense().uid_to_gid.size() * static_cast<size_t>(pd_dmain)
        : 0;
    HnswUpper::DescendResult r;
    if (up_pd_bytes > 0 && up_pd_bytes <= (1ULL << 20) && upper_pdsq8_codes.size() >= up_pd_bytes) {
        const uint8_t* const up_base = upper_pdsq8_codes.data();
        auto pd_d1 = [&](uint32_t uid) __attribute__((always_inline)) -> float {
            return pdsq8_bias - pdsq8_scale * static_cast<float>(
                pdsq8_dot_1x(up_base + static_cast<size_t>(uid) * static_cast<size_t>(pd_dmain),
                             q_pd_i8, pd_dmain));
        };
        auto pf_pd = [&](uint32_t uid) __attribute__((always_inline)) {
            const uint8_t* ptr = up_base + static_cast<size_t>(uid) * static_cast<size_t>(pd_dmain);
            for (int cl = 0; cl < pd_seed_cl; ++cl) __builtin_prefetch(ptr + 64 * cl, 0, 1);
        };
        auto pd_dN = [&](const uint32_t* uids, int cnt, float* out) __attribute__((always_inline)) {
            int k = 0;
            if constexpr (EVAL8) {
                for (; k + 8 <= cnt; k += 8) {
                    pdsq8_eval_8x_ptrs(
                        up_base + static_cast<size_t>(uids[k])     * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 1]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 2]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 3]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 4]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 5]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 6]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 7]) * pd_dmain,
                        q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + k);
                }
                if (k + 4 <= cnt) {
                    pdsq8_eval_4x_ptrs(
                        up_base + static_cast<size_t>(uids[k])     * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 1]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 2]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 3]) * pd_dmain,
                        q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + k);
                    k += 4;
                }
            } else {
                for (; k + 4 <= cnt; k += 4) {
                    pdsq8_eval_4x_ptrs(
                        up_base + static_cast<size_t>(uids[k])     * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 1]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 2]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 3]) * pd_dmain,
                        q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + k);
                }
            }
            for (; k < cnt; ++k) out[k] = pd_d1(uids[k]);
        };
        r = hnsw_upper.descendDenseBatch(pd_d1, pd_dN, pf_pd);
    } else {
        auto pf_pd = [&](uint32_t id) __attribute__((always_inline)) {
            if (id < N) {
                const uint8_t* ptr = pd_base + static_cast<size_t>(id) * static_cast<size_t>(pd_dmain);
                for (int cl = 0; cl < pd_seed_cl; ++cl) __builtin_prefetch(ptr + 64 * cl, 0, 1);
            }
        };
        auto pd_dN = [&](const uint32_t* ids, int cnt, float* out) __attribute__((always_inline)) {
            int k = 0;
            if constexpr (EVAL8) {
                for (; k + 8 <= cnt; k += 8) {
                    pdsq8_eval_8x_ptrs(
                        pd_base + static_cast<size_t>(ids[k])     * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 1]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 2]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 3]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 4]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 5]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 6]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 7]) * pd_dmain,
                        q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + k);
                }
                if (k + 4 <= cnt) {
                    pdsq8_eval_4x_ptrs(
                        pd_base + static_cast<size_t>(ids[k])     * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 1]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 2]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 3]) * pd_dmain,
                        q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + k);
                    k += 4;
                }
            } else {
                for (; k + 4 <= cnt; k += 4) {
                    pdsq8_eval_4x_ptrs(
                        pd_base + static_cast<size_t>(ids[k])     * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 1]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 2]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 3]) * pd_dmain,
                        q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + k);
                }
            }
            for (; k < cnt; ++k) out[k] = pd_d1_raw(ids[k]);
        };
        r = hnsw_upper.descendBatch(pd_d1_raw, pd_dN, pf_pd, alive_id);
    }
    if (r.id == HnswUpper::kNone) {
        float bd = std::numeric_limits<float>::infinity();
        for (uint32_t ep : entry_points) {
            if (ep >= N) continue;
            const float d = pd_d1_raw(ep);
            if (d < bd) { bd = d; r.id = ep; r.dist = d; }
        }
        if (r.id == HnswUpper::kNone && N > 0) { r.id = 0; r.dist = pd_d1_raw(0); }
    }
    return r;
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
//   default SearchParameters. This is the primary high-recall path used after buildMultiTier().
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
        // Full multi-tier search path: delegate with default search parameters.
        SearchParameters p;
        p.k = k;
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

    graph_->yieldToWriters();
    std::shared_lock<std::shared_mutex> lock(graph_->mutex());

    auto cand_ids = searcher_.route(q_bq.data(), k, *graph_, entry_points_);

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
// searchBatch (injected SearchParameters overload)
// ---------------------------------------------------------------------------
std::vector<std::vector<SearchResult>> ArcFlareIndex::searchBatch(
    const std::vector<std::vector<float>>& queries,
    const SearchParameters& params, int n_threads) const
{
    const int nq = static_cast<int>(queries.size());
    std::vector<std::vector<SearchResult>> out(static_cast<size_t>(nq));
    if (nq == 0) return out;

#ifdef _OPENMP
    const int nt = (n_threads > 0) ? n_threads
                 : (prop_.n_search_threads > 0) ? prop_.n_search_threads
                 : omp_get_max_threads();
#else
    const int nt = (n_threads > 0) ? n_threads
                 : (prop_.n_search_threads > 0) ? prop_.n_search_threads
                 : 1;
#endif

    std::shared_lock<std::shared_mutex> batch_lock;
    if (graph_) {
        graph_->yieldToWriters();
        batch_lock = std::shared_lock<std::shared_mutex>(graph_->mutex());
    }

    const bool has_rpq_codes = has_routing_pq_ && !routing_pq_codes_.empty() && !routing_pq_codebook_.empty();
    const bool scan_mode = params.scan_reorder > 0 && has_rpq_codes && !raw_flat_.empty();
    if (scan_mode) {
#if defined(__AVX2__) && defined(_OPENMP)
        const bool use_global = should_use_scan_global(params.n_probe);
        if (use_global && nt >= 4 && nq >= 256) {
            searchScanTierBatchGlobal(queries, params, nt, out);
            return out;
        }
#endif
#ifdef _OPENMP
        if (nq / 8 >= nt) {
            #pragma omp parallel num_threads(nt)
            {
                const int tid = omp_get_thread_num();
                const int nth = omp_get_num_threads();
                const int start = static_cast<int>((static_cast<int64_t>(tid) * nq) / nth);
                const int end   = static_cast<int>((static_cast<int64_t>(tid + 1) * nq) / nth);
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
        const int kChunk = std::max(8, std::min(128, per_t));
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
    std::shared_lock<std::shared_mutex> batch_lock;
    if (graph_) {
        graph_->yieldToWriters();
        batch_lock = std::shared_lock<std::shared_mutex>(graph_->mutex());
    }
    if (!has_multi_tier_)
        throw std::runtime_error("searchBatchFlat: call buildIndex() first");
    if (dim < prop_.dimension)
        throw std::invalid_argument("searchBatchFlat: query dimension mismatch");

#ifdef _OPENMP
    const int nt = (n_threads > 0) ? n_threads
                 : (prop_.n_search_threads > 0) ? prop_.n_search_threads
                 : omp_get_max_threads();
#else
    const int nt = (n_threads > 0) ? n_threads
                 : (prop_.n_search_threads > 0) ? prop_.n_search_threads
                 : 1;
#endif
    const int k_out = params.k;

    const bool has_rpq_codes = has_routing_pq_ && !routing_pq_codes_.empty() && !routing_pq_codebook_.empty();
    const bool scan_mode = params.scan_reorder > 0 && has_rpq_codes && !raw_flat_.empty();
    if (scan_mode) {
#if defined(__AVX2__) && defined(_OPENMP)
        const bool use_global = should_use_scan_global(params.n_probe);
        if (use_global && nt >= 4 && nq >= 256) {
            searchScanTierBatchGlobalFlat(queries, nq, dim, params, nt, out_ids, out_dists);
            return;
        }
#endif
        auto flush_scan_chunk = [&](int base, int n, std::vector<SearchContext>& ctxs,
                                    std::vector<const float*>& qptrs,
                                    std::vector<std::vector<SearchResult>>& chunk_out) {
            for (int i = 0; i < n; ++i)
                qptrs[static_cast<size_t>(i)] = queries + static_cast<size_t>(base + i) * dim;
            searchScanTierBatch(qptrs, n, params, ctxs, chunk_out);
            for (int i = 0; i < n; ++i) {
                const auto& r = chunk_out[static_cast<size_t>(i)];
                uint32_t* dst_i = out_ids   + static_cast<size_t>(base + i) * k_out;
                float*    dst_d = out_dists + static_cast<size_t>(base + i) * k_out;
                const int got = std::min(k_out, static_cast<int>(r.size()));
                for (int j = 0; j < got; ++j) { dst_i[j] = r[j].id; dst_d[j] = r[j].distance; }
                for (int j = got; j < k_out; ++j) { dst_i[j] = UINT32_MAX; dst_d[j] = std::numeric_limits<float>::max(); }
            }
        };
#ifdef _OPENMP
        if (nq / 8 >= nt) {
            #pragma omp parallel num_threads(nt)
            {
                const int tid = omp_get_thread_num(), nth = omp_get_num_threads();
                const int start = static_cast<int>((static_cast<int64_t>(tid) * nq) / nth);
                const int end   = static_cast<int>((static_cast<int64_t>(tid + 1) * nq) / nth);
                const int n = end - start;
                if (n > 0) {
                    std::vector<SearchContext> ctxs(static_cast<size_t>(n));
                    std::vector<const float*> qptrs(static_cast<size_t>(n));
                    std::vector<std::vector<SearchResult>> chunk_out(static_cast<size_t>(n));
                    flush_scan_chunk(start, n, ctxs, qptrs, chunk_out);
                }
            }
            return;
        }
        const int per_t = (nq + nt - 1) / std::max(1, nt);
        const int kChunk = std::max(8, std::min(128, per_t));
        #pragma omp parallel num_threads(nt)
        {
            std::vector<SearchContext> ctxs(static_cast<size_t>(kChunk));
            std::vector<const float*> qptrs(static_cast<size_t>(kChunk));
            std::vector<std::vector<SearchResult>> chunk_out(static_cast<size_t>(kChunk));
            #pragma omp for schedule(dynamic, 1)
            for (int base = 0; base < nq; base += kChunk)
                flush_scan_chunk(base, std::min(kChunk, nq - base), ctxs, qptrs, chunk_out);
        }
#else
        const int per_t = (nq + nt - 1) / std::max(1, nt);
        const int kChunk = (nq >= nt * 8) ? per_t : std::max(8, std::min(128, per_t));
        std::vector<SearchContext> ctxs(static_cast<size_t>(kChunk));
        std::vector<const float*> qptrs(static_cast<size_t>(kChunk));
        std::vector<std::vector<SearchResult>> chunk_out(static_cast<size_t>(kChunk));
        for (int base = 0; base < nq; base += kChunk)
            flush_scan_chunk(base, std::min(kChunk, nq - base), ctxs, qptrs, chunk_out);
#endif
        return;
    }

    const bool want_sq4u = (params.beam_mode == BeamMode::SQ4U ||
                            (params.beam_mode == BeamMode::Auto && params.sq4u)) && hasSQ4U();
    if (want_sq4u && params.hnsw_seed) {
        if (sq4u_stride_ <= 32) ensureSq4uNbrBlocks();
        ensureUpperSq4uCodes();
    }
    const bool can_preproj_sq4u = want_sq4u && params.hnsw_seed &&
                                  has_sq4u_proj_ && sq4u_dim_ > 0 && !is_angular_ &&
                                  (d_eff_ >= 128 && hasRoutingPQ());
    if (can_preproj_sq4u)
        ensureSq4uProjI8();
    if (!is_angular_ && !is_inner_product_ && !raw_flat_.empty()) {
        ensureRawU8();
    }
    if (params.perdim_sq8 && is_angular_ && !is_inner_product_ && !raw_flat_.empty()) {
        ensureRawPerDimU8();
        if (params.hnsw_seed && hasHnswUpper())
            ensureUpperPdsq8Codes();
    }

    const size_t N_graph = graph_ ? graph_->size() : 0;
    const int interleave_g = (N_graph >= 500000 ? 2 : 4);
    const bool interleave_common =
        (nq >= interleave_g) &&
        graph_ && N_graph > 0 && params.hnsw_seed && hasHnswUpper() &&
        !is_inner_product_ && hasRoutingPQ() &&
        !graph_->hasTombstones() && !graph_->hasAnyOverflow() &&
        params.rerank_factor >= 0 && params.max_visits <= 0;

    if (interleave_common && want_sq4u &&
        (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 || sq4u_stride_ == 128)) {
        const bool coloc_ok = (sq4u_stride_ <= 32) &&
            !sq4u_nbr_blocks_.empty() &&
            sq4u_nbr_blocks_.size() == graph_->edgeCount() * static_cast<size_t>(sq4u_stride_);
        if (coloc_ok || sq4u_rec_.size() >= N_graph * static_cast<size_t>(sq4u_stride_)) {
            auto dispatch_g = [&](auto coloc_c) {
                auto launch = [&](auto g_c) {
                    constexpr int GG = decltype(g_c)::value;
                    if      (sq4u_stride_ == 16)  runBatchSq4uInterleaved<GG, 16,  coloc_c()>(queries, nq, dim, params, nt, out_ids, out_dists, can_preproj_sq4u);
                    else if (sq4u_stride_ == 32)  runBatchSq4uInterleaved<GG, 32,  coloc_c()>(queries, nq, dim, params, nt, out_ids, out_dists, can_preproj_sq4u);
                    else if (sq4u_stride_ == 64)  runBatchSq4uInterleaved<GG, 64,  coloc_c()>(queries, nq, dim, params, nt, out_ids, out_dists, can_preproj_sq4u);
                    else                          runBatchSq4uInterleaved<GG, 128, coloc_c()>(queries, nq, dim, params, nt, out_ids, out_dists, can_preproj_sq4u);
                };
                if (interleave_g == 2) launch(std::integral_constant<int, 2>{});
                else                   launch(std::integral_constant<int, 4>{});
            };
            if (coloc_ok) dispatch_g(std::true_type{});
            else          dispatch_g(std::false_type{});
            return;
        }
    }

    if (interleave_common && params.perdim_sq8 && !want_sq4u &&
        params.beam_mode == BeamMode::FP16 && !raw_flat_.empty() &&
        is_angular_ && params.term_eps < 0.0f &&
        !raw_pdsq8_codes_.empty() && raw_pdsq8_dmain_ > 0 &&
        (raw_pdsq8_dmain_ % 64 == 0) && raw_pdsq8_dmain_ <= 256 &&
        raw_pdsq8_codes_.size() >= N_graph * static_cast<size_t>(raw_pdsq8_dmain_)) {
        if (raw_pdsq8_codes_.size() > (32ULL << 20)) {
            if (interleave_g == 2)
                runBatchPdsq8Interleaved<2>(queries, nq, dim, params, nt, out_ids, out_dists);
            else
                runBatchPdsq8Interleaved<4>(queries, nq, dim, params, nt, out_ids, out_dists);
            return;
        }
        runBatchPdsq8Direct(queries, nq, dim, params, nt, out_ids, out_dists);
        return;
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

// insert() = snapshot phase + commit phase.
//   Snapshot (shared lock): candidate search (route() / SQ4U beam), signDist re-score, alpha-RNG prune against the graph as it is.
//   Commit (exclusive lock): node allocation, edges, backlinks, multi-tier encode, upper maintenance.
// Nodes committed by other threads between the two phases are not in the snapshot. At commit the sorted candidate list is
// merged with them (at most kMaxWindow of them; they are scored with signDist like every candidate, nodes without out-edges,
// i.e. an insertBatch that has not committed its edges yet, are skipped) and re-pruned; a longer window, a tombstoned
// neighbour, or a changed struct_epoch_ (ids renumbered) falls back to the in-lock search of the previous implementation.
// Without a concurrent writer the window is empty and the committed graph is bit-identical to the single-lock version.
uint32_t ArcFlareIndex::insert(const std::vector<float>& vec) {
    InsertPlan plan;
    insertPlan(vec, plan);
    return insertCommit(plan);
}

void ArcFlareIndex::insertPlan(const std::vector<float>& vec, InsertPlan& plan) const {
    if (static_cast<int>(vec.size()) < prop_.dimension)
        throw std::invalid_argument("ArcFlareIndex::insert: vector dimension mismatch");
    const int D = prop_.dimension;
    const int words = (D + 63) / 64;

    // Step 1: 2-plane sign encoding for graph routing.
    // Allocate ceil(D/64)*2 words so encode() can safely write all dim_ bits.
    plan.bq.assign(static_cast<size_t>(words) * 2, 0u);
    bq_.encode(vec.data(), plan.bq.data());

    // fp16 row stored in raw_flat_. Angular/Cosine metrics: normalize in fp32 and round to fp16 once,
    // matching insertBatch() and setRawFlat() (single rounding + tiny-vector preservation).
    plan.row.resize(static_cast<size_t>(D));
    if (prop_.metric == ArcFlare::MetricType::Angular ||
        prop_.metric == ArcFlare::MetricType::Cosine) {
        float norm_sq = 0.0f;
        for (int j = 0; j < D; ++j) norm_sq += vec[j] * vec[j];
        if (norm_sq < 1e-12f) [[unlikely]] {
            store_tiny_angular_row(vec.data(), D, plan.row.data());
        } else {
            const float inv_norm = 1.0f / std::sqrt(norm_sq);
            for (int j = 0; j < D; ++j)
                plan.row[static_cast<size_t>(j)] = float_to_fp16(vec[j] * inv_norm);
        }
    } else {
        for (int j = 0; j < D; ++j)
            plan.row[static_cast<size_t>(j)] = float_to_fp16(vec[j]);
    }

    plan.ok = false;
    plan.enc = NodeEncoding{};
    plan.cands.clear();
    plan.pruned.clear();
    graph_->yieldToWriters();
    std::shared_lock<std::shared_mutex> slock(graph_->mutex());
    const uint32_t S = static_cast<uint32_t>(graph_->size());
    if (S <= 1 || entry_points_.empty()) return;

    std::vector<uint32_t> cand_ids;
    if (!insert_sq4u_cand_ ||
        !sq4uInsertCandidatesRow(plan.row.data(), S, insert_sq4u_ef_ > 0 ? insert_sq4u_ef_ : prop_.max_edges, cand_ids))
        cand_ids = searcher_.route(plan.bq.data(), std::min(prop_.max_edges, static_cast<int>(S)), *graph_, entry_points_);
    plan.cands.reserve(cand_ids.size());
    for (uint32_t cid : cand_ids)
        plan.cands.push_back({cid, signDist(plan.bq.data(), graph_->getNodeSign(cid), words, D)});
    std::sort(plan.cands.begin(), plan.cands.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    auto dist_fn = [&](uint32_t v, uint32_t u) -> float {
        return signDist(graph_->getNodeSign(v), graph_->getNodeSign(u), words, D);
    };
    plan.pruned = pruner_.prune(plan.cands, bq_.tau(), dist_fn);
    plan.size = S;
    plan.epoch = struct_epoch_;
    plan.ok = true;
    if (has_multi_tier_) {
        prepareNodeEncoding(plan.row.data(), plan.enc);
        plan.enc_epoch = struct_epoch_;
    }
}

uint32_t ArcFlareIndex::insertCommit(InsertPlan& plan) {
    const int D = prop_.dimension;
    const int words = (D + 63) / 64;
    using Cand = std::pair<uint32_t, float>;
    auto by_dist = [](const Cand& a, const Cand& b) { return a.second < b.second; };
    auto dist_fn = [&](uint32_t v, uint32_t u) -> float {
        return signDist(graph_->getNodeSign(v), graph_->getNodeSign(u), words, D);
    };

    std::unique_lock<std::shared_mutex> lock = graph_->lockExclusive();
    uint32_t new_id = graph_->addNode(plan.bq.data());

    // Geometric growth: an exact-fit reserve(size+D) caps capacity at size+D,
    // forcing a full O(N) realloc+copy of raw_flat_ (~256MB at 1M×D128) on
    // EVERY subsequent insert. Let capacity grow by 1.5x instead.
    if (raw_flat_.capacity() < raw_flat_.size() + static_cast<size_t>(D))
        raw_flat_.reserve(std::max(raw_flat_.size() + static_cast<size_t>(D),
                                   raw_flat_.size() + raw_flat_.size() / 2));
    raw_flat_.insert(raw_flat_.end(), plan.row.begin(), plan.row.end());
    appendRawU8(new_id, 1);

    if (graph_->size() > 1) {
        graph_->finalizeCSR();

        // Populate entry_points_ on first use so route() has valid seeds.
        // insert() is called one-by-one; unlike insertBatch(), it never refreshed
        // entry_points_, leaving it empty and making all route() calls return nothing.
        if (entry_points_.empty())
            entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);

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
                    if (graph_->isTombstone(w) || (graph_->getNeighbors(w).size() == 0 && graph_->getOverflow(w).size() == 0))
                        continue;
                    merged.push_back({w, signDist(plan.bq.data(), graph_->getNodeSign(w), words, D)});
                }
                std::sort(merged.begin(), merged.end(), by_dist);
                pruned = pruner_.prune(merged, bq_.tau(), dist_fn);
            }
            have = true;
        }
        if (!have) {
            std::vector<uint32_t> cand_ids;
            if (!insert_sq4u_cand_ ||
                !sq4uInsertCandidatesRow(plan.row.data(), new_id, insert_sq4u_ef_ > 0 ? insert_sq4u_ef_ : prop_.max_edges, cand_ids))
                cand_ids = searcher_.route(plan.bq.data(),
                    std::min(prop_.max_edges, static_cast<int>(graph_->size()) - 1),
                    *graph_, entry_points_);
            std::vector<Cand> cands;
            cands.reserve(cand_ids.size());
            for (uint32_t cid : cand_ids) {
                if (cid == new_id) continue;
                cands.push_back({cid, signDist(plan.bq.data(), graph_->getNodeSign(cid), words, D)});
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
        if (plan.enc.valid && plan.enc_epoch == struct_epoch_) applyNodeEncoding(new_id, plan.enc);
        else encodeNewNodeMultiTier(new_id);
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

bool ArcFlareIndex::sq4uInsertCandidatesRow(const uint16_t* h, uint32_t limit, int ef, std::vector<uint32_t>& out) const {
    out.clear();
    // SQ4U ranks by L2 in the rotated space; raw inner-product indexes are not ordered by it (the query path disables
    // SQ4U for them too).
    if (ef <= 0 || limit == 0 || !has_multi_tier_ || srht_ == nullptr || !hasSQ4U() || is_inner_product_) return false;
    const size_t stride = static_cast<size_t>(sq4u_stride_);
    const int D = prop_.dimension;
    if (sq4u_rec_.size() < static_cast<size_t>(limit) * stride) return false;

    // Query in SQ4U space.
    const int dE = d_eff_;
    std::vector<float> tmp(static_cast<size_t>(dE), 0.f), xrot(static_cast<size_t>(dE));
    for (int d = 0; d < D; ++d) tmp[static_cast<size_t>(d)] = fp16_to_float(h[d]);
    srht_->apply(tmp.data(), xrot.data());
    const int udim = static_cast<int>(sq4u_lo_.size());
    std::vector<float> proj;
    const float* q_u = xrot.data();
    if (has_sq4u_proj_ && sq4u_dim_ > 0 && sq4u_proj_mat_.size() == static_cast<size_t>(sq4u_dim_) * D) {
        proj.resize(static_cast<size_t>(sq4u_dim_));
        sq4uProjectQuery(tmp.data(), proj.data());
        q_u = proj.data();
    }
    std::vector<int8_t, AlignedAlloc<int8_t, 64>> qbuf(2 * stride + static_cast<size_t>(udim));
    int32_t qq2 = 0;
    sq4u::prepare_query(q_u, udim, sq4u_lo_.data(), sq4u_step_, sq4u_stride_, qbuf.data() + 2 * stride, qbuf.data(), &qq2);
    const int8_t* qperm = qbuf.data();

    using Entry = std::pair<float, uint32_t>;
    struct Scratch {
        std::vector<Entry>    cand, res;
        std::vector<uint64_t> bits;
        std::vector<uint32_t> touched, ids;
        std::vector<float>    dist;
    };
    thread_local Scratch tls;
    {
        const size_t nw = (static_cast<size_t>(limit) + 63) / 64;
        if (tls.bits.size() < nw) tls.bits.resize(nw + nw / 4, 0);
    }
    tls.touched.clear();
    struct BitReset {
        Scratch& t;
        ~BitReset() { for (uint32_t u : t.touched) t.bits[u >> 6] = 0; t.touched.clear(); }
    } bit_reset{tls};
    auto seen = [&](uint32_t u) { return ((tls.bits[u >> 6] >> (u & 63)) & 1u) != 0; };
    auto mark = [&](uint32_t u) { tls.bits[u >> 6] |= uint64_t{1} << (u & 63); tls.touched.push_back(u); };
    auto alive = [&](uint32_t id) { return id < limit && !graph_->isTombstone(id); };
    const int pf_cl = static_cast<int>(std::min<size_t>(4, (stride + 63) / 64));
    auto prefetch_row = [&](uint32_t id) {
        const uint8_t* p = sq4uAt(id);
        for (int cl = 0; cl < pf_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
    };

    std::vector<Entry>& cand = tls.cand;
    std::vector<Entry>& res  = tls.res;
    cand.clear(); res.clear();
    auto cand_push = [&](Entry e) { cand.push_back(e); std::push_heap(cand.begin(), cand.end(), std::greater<Entry>{}); };
    auto res_push  = [&](Entry e) { res.push_back(e);  std::push_heap(res.begin(), res.end()); };

    auto seed = [&](uint32_t id, float d) {
        if (seen(id)) return;
        mark(id); cand_push({d, id}); res_push({d, id});
    };
    bool seeded = false;
    if (hasHnswUpper()) {
        auto d1 = [&](uint32_t id) { return sq4uDist1(id, qperm, qq2); };
        auto dN = [&](const uint32_t* ids, int cnt, float* o) { sq4uDistN(ids, cnt, qperm, qq2, o); };
        const auto r = hnsw_upper_.descendBatch(d1, dN, prefetch_row, alive);
        if (r.id != HnswUpper::kNone) { seed(r.id, r.dist); seeded = true; }
    }
    if (!seeded) {
        for (uint32_t ep : entry_points_)
            if (alive(ep)) seed(ep, sq4uDist1(ep, qperm, qq2));
        if (cand.empty()) return false;
    }

    const size_t efs = static_cast<size_t>(ef);
    while (!cand.empty()) {
        const Entry top = cand.front();
        std::pop_heap(cand.begin(), cand.end(), std::greater<Entry>{});
        cand.pop_back();
        if (res.size() >= efs && top.first > res.front().first) break;
        const uint32_t x = top.second;
        if (!cand.empty()) graph_->prefetchAdjacency(cand.front().second);  // next pop; prefetch only
        graph_->prefetchOverflowData(x);

        tls.ids.clear();
        const auto nb = graph_->getNeighbors(x);
        for (size_t i = 0; i < nb.size(); ++i) {
            const uint32_t u = nb[i];
            if (u >= limit || seen(u) || graph_->isTombstone(u)) continue;
            mark(u); tls.ids.push_back(u);
        }
        if (graph_->hasAnyOverflow()) {
            const auto ov = graph_->getOverflow(x);
            for (size_t i = 0; i < ov.size(); ++i) {
                const uint32_t u = ov[i];
                if (u >= limit || seen(u) || graph_->isTombstone(u)) continue;
                mark(u); tls.ids.push_back(u);
            }
        }
        const int cnt = static_cast<int>(tls.ids.size());
        if (cnt == 0) continue;
        for (int i = 0; i < cnt; ++i) prefetch_row(tls.ids[static_cast<size_t>(i)]);
        tls.dist.resize(static_cast<size_t>(cnt));
        sq4uDistN(tls.ids.data(), cnt, qperm, qq2, tls.dist.data());
        for (int i = 0; i < cnt; ++i) {
            const float d = tls.dist[static_cast<size_t>(i)];
            if (res.size() < efs || d < res.front().first) {
                cand_push({d, tls.ids[static_cast<size_t>(i)]});
                res_push({d, tls.ids[static_cast<size_t>(i)]});
                if (res.size() > efs) { std::pop_heap(res.begin(), res.end()); res.pop_back(); }
            }
        }
    }
    std::sort(res.begin(), res.end());
    out.reserve(res.size());
    for (const auto& e : res) out.push_back(e.second);
    return true;
}

// ---------------------------------------------------------------------------
// addBatchBacklinks: the reverse edges of insertBatch's phase 4. Same result as
//   for i: for nbr in adj[i]: graph_->addOverflowEdge(nbr, base_id + i)
// i.e. every overflow row receives its new ids in increasing batch order. Rows are independent, so with several threads the pairs are
// binned by owner thread (chunks of i in thread order, so each owner sees its rows' ids in increasing order) and every thread
// appends to the rows it owns. Exclusive lock held by the caller.
// ---------------------------------------------------------------------------
void ArcFlareIndex::addBatchBacklinks(uint32_t base_id, const std::vector<std::vector<uint32_t>>& adj, int n_threads) {
    const int n = static_cast<int>(adj.size());
    size_t total = 0;
    for (const auto& a : adj) total += a.size();
    int P = n_threads;
#ifdef _OPENMP
    if (P <= 0) P = omp_get_max_threads();
#endif
    if (P <= 1 || total < 4096) {
        for (int i = 0; i < n; ++i)
            for (uint32_t nbr : adj[static_cast<size_t>(i)])
                graph_->addOverflowEdge(nbr, base_id + static_cast<uint32_t>(i));
        return;
    }
    graph_->reserveOverflowRows();
    using Pair = std::pair<uint32_t, uint32_t>;   // (target row, new node id)
    auto owner = [P](uint32_t target) { return static_cast<int>((target >> 4) % static_cast<uint32_t>(P)); };
    std::vector<std::vector<std::vector<Pair>>> bins(static_cast<size_t>(P), std::vector<std::vector<Pair>>(static_cast<size_t>(P)));
#ifdef _OPENMP
    #pragma omp parallel for num_threads(P) schedule(static, 1)
#endif
    for (int t = 0; t < P; ++t) {
        auto& mine = bins[static_cast<size_t>(t)];
        for (int i = static_cast<int>(static_cast<int64_t>(n) * t / P); i < static_cast<int>(static_cast<int64_t>(n) * (t + 1) / P); ++i)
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
    SmallNRepair smalln_repair_(*this, n, n_threads);  // src/SmallN.cpp: exact graph rebuild after a small-N batch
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

    // fp16 row stored in raw_flat_ for input row `i` (appended to raw_flat_ in phase 2 and decoded again by the encoder below).
    const bool unit_rows = prop_.metric == ArcFlare::MetricType::Angular || prop_.metric == ArcFlare::MetricType::Cosine;
    auto make_row = [&](int i, uint16_t* out) {
        const float* v = flat + static_cast<size_t>(i) * D;
        if (unit_rows) {
            float ns = 0.f;
            for (int j = 0; j < D; ++j) ns += v[j] * v[j];
            if (ns < 1e-12f) {
                // Zero vector: zeros, so fixHoleTombstones() tombstones it after load().
                // A tiny non-zero vector (fp32 |v|^2 < 1e-12) is normalized like any other.
                store_tiny_angular_row(v, D, out);
            } else {
                float inv = 1.f / std::sqrt(ns);
                for (int j = 0; j < D; ++j) out[j] = float_to_fp16(v[j] * inv);
            }
        } else {
            for (int j = 0; j < D; ++j) out[j] = float_to_fp16(v[j]);
        }
    };

    // Phase 1b: multi-tier encodings (centroid id, RoutingPQ codes, SQ4U record) in parallel under a shared lock. They only read the
    // trained quantizers, so the exclusive section below just copies them in; a quantizer rebuilt in between (struct_epoch_) makes
    // phase 2 encode inline as before.
    std::vector<NodeEncoding> encs;
    uint64_t enc_epoch = 0;
    {
        std::shared_lock<std::shared_mutex> slock(graph_->mutex());
        if (has_multi_tier_ && srht_ != nullptr && kmeans_ != nullptr) {
            encs.resize(static_cast<size_t>(n));
            enc_epoch = struct_epoch_;
#ifdef _OPENMP
            #pragma omp parallel num_threads(n_threads)
#endif
            {
                std::vector<uint16_t> row(static_cast<size_t>(D));
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int i = 0; i < n; ++i) {
                    make_row(i, row.data());
                    prepareNodeEncoding(row.data(), encs[static_cast<size_t>(i)]);
                }
            }
        }
    }

    // Phase 2: allocate node IDs and fp16 store (exclusive lock, brief).
    uint32_t base_id;
    {
        std::unique_lock<std::shared_mutex> lock = graph_->lockExclusive();
        base_id = static_cast<uint32_t>(graph_->size());
        // Geometric growth (see insert()): avoid exact-fit capacity that would
        // force an O(N) realloc on the next insert call.
        if (raw_flat_.capacity() < raw_flat_.size() + static_cast<size_t>(n) * D)
            raw_flat_.reserve(std::max(raw_flat_.size() + static_cast<size_t>(n) * D,
                                       raw_flat_.size() + raw_flat_.size() / 2));
        const bool use_encs = !encs.empty() && enc_epoch == struct_epoch_;
        std::vector<uint16_t> row(static_cast<size_t>(D));
        for (int i = 0; i < n; ++i) {
            graph_->addNode(bq_bufs[i].data());
            make_row(i, row.data());
            raw_flat_.insert(raw_flat_.end(), row.begin(), row.end());
            // Same as insert(): encode the new node into the multi-tier stores. Must run
            // per node, right after its raw_flat_ row: encodeNewNodeMultiTier's Step 11
            // invariant requires raw_flat_.size() == (new_id+1)*D at call time.
            if (has_multi_tier_) {
                if (use_encs && encs[static_cast<size_t>(i)].valid) applyNodeEncoding(base_id + static_cast<uint32_t>(i), encs[static_cast<size_t>(i)]);
                else encodeNewNodeMultiTier(base_id + static_cast<uint32_t>(i));
            }
        }
        appendRawU8(base_id, static_cast<size_t>(n));
        extendExternalIdentity(id_to_external_, graph_->size());
        graph_->finalizeCSR();
        if (entry_points_.empty() && graph_->size() > 0)
            entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);
        else if (base_id > 0 && base_id % 65536 < static_cast<uint32_t>(n))
            entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);
    }

    // Upper-layer maintenance must run after the level-0 edges of the new nodes are committed: a searcher
    // that descends onto a node without out-edges would stop there (Phase 4 commits them under one lock).
    auto maintain_upper = [&]() {
        std::unique_lock<std::shared_mutex> lk = graph_->lockExclusive();
        maintainUpperInsert(base_id, static_cast<uint32_t>(n));
    };
    if (base_id == 0 && n <= 1) { maintain_upper(); return; }  // first node has no neighbors
    if (prop_.max_edges <= 0) { maintain_upper(); return; }    // vector-only ingest (for HNSW graft or ScanTier-only)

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

        graph_->yieldToWriters();
        std::shared_lock<std::shared_mutex> lock(graph_->mutex());

        // Limit k to existing nodes (0..base_id-1); batch-mates lack edges.
        int k = std::min(prop_.max_edges * 2,
                         static_cast<int>(std::max<uint32_t>(1u, base_id)));
        std::vector<uint32_t> cand_ids;
        if (!insert_sq4u_cand_ ||
            !sq4uInsertCandidates(new_id, base_id, insert_sq4u_ef_ > 0 ? insert_sq4u_ef_ : prop_.max_edges, cand_ids))
            cand_ids = searcher_.route(bq_bufs[i].data(), k, *graph_, entry_points_);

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
    // new nodes have in-degree > 0 and are reachable without rebuilding the full adjacency.
    // Overflow edges are folded into the CSR by consolidateOverflow() (buildMultiTier/rebuild/save).
    {
        std::unique_lock<std::shared_mutex> lock = graph_->lockExclusive();
        graph_->appendBatchEdges(base_id, new_adj);
        addBatchBacklinks(base_id, new_adj, n_threads);
        if (hasSQ4U()) {
            sq4u_nbr_once_ = std::make_unique<std::once_flag>();
            sq4u_nbr_blocks_.clear();
            upper_sq4u_once_ = std::make_unique<std::once_flag>();
            upper_sq4u_codes_.clear();
        }
        entry_points_ = selectEntryPoints(*graph_, prop_.n_entry_points);
        maintainUpperInsert(base_id, static_cast<uint32_t>(n));
    }
}

// ---------------------------------------------------------------------------
// remove
// ---------------------------------------------------------------------------
void ArcFlareIndex::remove(uint32_t id) {
    std::unique_lock<std::shared_mutex> lock = graph_->lockExclusive();
    const bool was_dead = id < graph_->size() && graph_->isTombstone(id);
    graph_->removeNode(id);
    if (!was_dead) maintainUpperRemove(id);
}

// ---------------------------------------------------------------------------
// System U (D7): native upper layers. Node-to-node distance = squared L2 between two rows of raw_flat_ (fp16;
// angular rows are stored normalised, so L2 ranks like cosine). `a` is decoded once and reused while it stays
// the first argument, which is how HnswUpper calls it (the node being linked / re-pruned).
// ---------------------------------------------------------------------------
namespace {
struct UpperRawDist {
    const uint16_t* raw;
    int             D;
    bool            angular;
    uint32_t        cached = HnswUpper::kNone;
    std::vector<float> q;
    UpperRawDist(const uint16_t* r, int d, bool ang) : raw(r), D(d), angular(ang), q(static_cast<size_t>(d)) {}
    float operator()(uint32_t a, uint32_t b) {
        if (a != cached) {
            const uint16_t* row = raw + static_cast<size_t>(a) * D;
            for (int j = 0; j < D; ++j) q[static_cast<size_t>(j)] = fp16_to_float(row[j]);
            cached = a;
        }
        const uint16_t* x = raw + static_cast<size_t>(b) * D;
        return angular ? 1.0f - ip_f32_fp16(q.data(), x, D) : l2_sq_f32_fp16(q.data(), x, D);
    }
};
// Angular rows that cannot be normalised (all zero: zero-norm insertBatch rows) have no direction: never promoted.
bool upperRowEligible(const uint16_t* raw, int D, bool angular, uint32_t id) {
    if (!angular) return true;
    const uint16_t* row = raw + static_cast<size_t>(id) * D;
    float n2 = 0.f;
    for (int j = 0; j < D; ++j) { const float f = fp16_to_float(row[j]); n2 += f * f; }
    return n2 >= 1e-12f;
}
}  // namespace

void ArcFlareIndex::invalidateUpperCaches() {
    hnsw_upper_.invalidateDense();
    upper_sq4u_once_ = std::make_unique<std::once_flag>();
    upper_sq4u_codes_.clear();
    upper_pdsq8_once_ = std::make_unique<std::once_flag>();
    upper_pdsq8_codes_.clear();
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

void ArcFlareIndex::maintainUpperInsert(uint32_t first_id, uint32_t count) {
    if (!hnsw_upper_.native || hnsw_upper_.empty()) return;
    const size_t D = static_cast<size_t>(prop_.dimension);
    if (raw_flat_.size() < (static_cast<size_t>(first_id) + count) * D)
        throw std::logic_error("maintainUpperInsert: raw_flat_ is shorter than the inserted node range");
    const bool ang = prop_.metric == ArcFlare::MetricType::Angular || prop_.metric == ArcFlare::MetricType::Cosine;
    UpperRawDist dist(raw_flat_.data(), prop_.dimension, ang);
    auto alive = [&](uint32_t id) { return !graph_->isTombstone(id); };
    bool changed = false;
    for (uint32_t id = first_id; id < first_id + count; ++id) {
        const int L = HnswUpper::drawLevel(hnsw_upper_.np.seed, id, hnsw_upper_.np.M);
        if (L < 1) continue;   // non-promoted: no upper work
        if (!alive(id) || !upperRowEligible(raw_flat_.data(), prop_.dimension, ang, id)) continue;
        hnsw_upper_.insertNode(id, L, dist, alive);
        changed = true;
    }
    if (!changed) return;
    // Patch the dense view and the per-uid SQ4U codes in place when they are built (the next search would otherwise rebuild them from scratch).
    const size_t n_old = hnsw_upper_.hasDense() ? hnsw_upper_.dense().uid_to_gid.size() : 0;
    const size_t stride = static_cast<size_t>(sq4u_stride_);
    const bool codes_ok = !upper_sq4u_codes_.empty() && upper_sq4u_codes_.size() == n_old * stride && hasSQ4U() &&
                          sq4u_rec_.size() >= graph_->size() * stride && !graph_->hasTombstones();
    if (!hnsw_upper_.syncDense()) { invalidateUpperCaches(); return; }
    const auto& u2g = hnsw_upper_.dense().uid_to_gid;
    if (codes_ok) {
        upper_sq4u_codes_.resize(u2g.size() * stride);
        for (size_t u = n_old; u < u2g.size(); ++u) std::memcpy(upper_sq4u_codes_.data() + u * stride, sq4uAt(u2g[u]), stride);
    } else {
        upper_sq4u_once_ = std::make_unique<std::once_flag>();
        upper_sq4u_codes_.clear();
    }
    upper_pdsq8_once_ = std::make_unique<std::once_flag>();
    upper_pdsq8_codes_.clear();
}

void ArcFlareIndex::maintainUpperRemove(uint32_t id) {
    if (!hnsw_upper_.native || !hnsw_upper_.isUpper(id)) return;
    const bool ang = prop_.metric == ArcFlare::MetricType::Angular || prop_.metric == ArcFlare::MetricType::Cosine;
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
    X(has_routing_pq_,               routing_pq_codes_,   (size_t)routingPQM(), "routing_pq_codes_")   \
    X(has_routing_pq_,               routing_pq_norm_sq_, (size_t)1,            "routing_pq_norm_sq_") \
    X(!id_to_external_.empty(),      id_to_external_,     (size_t)1,            "id_to_external_")     \
    X(has_sq4u_ && sq4u_stride_ > 0, sq4u_rec_,           (size_t)sq4u_stride_, "sq4u_rec_")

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
    NodeEncoding enc;
    prepareNodeEncoding(raw_flat_.data() + static_cast<size_t>(new_id) * prop_.dimension, enc);
    applyNodeEncoding(new_id, enc);
}

// Computes the multi-tier codes of one fp16 row from the trained (read-only here) quantizers; no per-node store is touched, so it can
// run under a shared lock, or outside the commit section of insert()/insertBatch(). Valid until the quantizers change (struct_epoch_).
void ArcFlareIndex::prepareNodeEncoding(const uint16_t* h, NodeEncoding& enc) const {
    enc = NodeEncoding{};
    if (!has_multi_tier_ || srht_ == nullptr || kmeans_ == nullptr) return;

    const int D = prop_.dimension;

    // Step 1: Decode and rotate
    std::vector<float> tmp(d_eff_, 0.f);
    for (int d = 0; d < D; ++d) tmp[d] = fp16_to_float(h[d]);

    std::vector<float> xrot(d_eff_);
    srht_->apply(tmp.data(), xrot.data());

    // Step 2: KMeans assignment
    enc.cid = kmeans_->nearest_public(xrot.data());

    // Step 4: Encode RoutingPQ codes (K=16)
    enc.has_rpq = has_routing_pq_;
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
                static_cast<size_t>(enc.cid + 1) * rpq_dim <= rpq_raw_centroids_.size()) {
                const float* cc = rpq_raw_centroids_.data() + static_cast<size_t>(enc.cid) * rpq_dim;
                for (int d = 0; d < rpq_dim; ++d) raw_rpq_buf[d] -= cc[d];
            }
            rpq_src = raw_rpq_buf.data();
        }
        enc.rpq.resize(static_cast<size_t>(rpq_m));
        for (int s = 0; s < rpq_m; ++s) {
            const float* sv = rpq_src + (size_t)s * D_sub_rpq;
            const float* cb = routing_pq_codebook_.data() +
                             (size_t)s * ROUTING_PQ_K * D_sub_rpq;
            float recon_nsq = 0.f;
            enc.rpq[s] = gpq4_encode_sub(sv, cb, D_sub_rpq, recon_nsq);
            rpq_nsq += recon_nsq;
        }
        enc.rpq_nsq = rpq_nsq;
    }

    // Step 5: Encode SQ4U codes (when built)
    enc.has_sq4u = has_sq4u_ && sq4u_stride_ > 0;
    if (enc.has_sq4u) {
        enc.sq4u.assign(static_cast<size_t>(sq4u_stride_), uint8_t(0));
        sq4u::Codebook cb; cb.step = sq4u_step_; cb.lo = sq4u_lo_;
        if (has_sq4u_proj_ && sq4u_dim_ > 0 && sq4u_proj_mat_.size() == static_cast<size_t>(sq4u_dim_) * D) {
            std::vector<float> proj(static_cast<size_t>(sq4u_dim_));
            sq4uProjectQuery(tmp.data(), proj.data());
            sq4u::encode(proj.data(), cb, enc.sq4u.data(), sq4u_stride_);
        } else {
            sq4u::encode(xrot.data(), cb, enc.sq4u.data(), sq4u_stride_);
        }
    }
    enc.valid = true;
}

// Stores a prepared encoding as node `new_id` (the last node; raw_flat_ already holds its row). Exclusive lock held.
void ArcFlareIndex::applyNodeEncoding(uint32_t new_id, const NodeEncoding& enc) {
    if (!enc.valid || new_id >= graph_->size()) return;
    const int D = prop_.dimension;
    const size_t idx = (size_t)new_id;

    // Step 3: Extend per-node code arrays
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

    // Step 4: RoutingPQ codes
    if (has_routing_pq_) {
        const int rpq_m = routingPQM();
        std::copy(enc.rpq.begin(), enc.rpq.end(), routing_pq_codes_.begin() + static_cast<std::ptrdiff_t>(idx * rpq_m));
        routing_pq_norm_sq_[idx] = enc.rpq_nsq;
    }

    // Step 5: SQ4U codes (when built)
    if (has_sq4u_ && sq4u_stride_ > 0) {
        const size_t needed = (idx + 1) * (size_t)sq4u_stride_;
        if (sq4u_rec_.size() < needed) sq4u_rec_.resize(needed, uint8_t(0));
        std::copy(enc.sq4u.begin(), enc.sq4u.end(), sq4u_rec_.begin() + static_cast<std::ptrdiff_t>(idx * (size_t)sq4u_stride_));
    }

    // Step 6: Update node CID store if allocated
    if (graph_->hasCids()) {
        graph_->setCentroidId(new_id, enc.cid);
    }

    // Step 7: keep the lazy per-node caches current. The cluster tables and the raw u8 store (insert()/insertBatch() append their row)
    // grow in place; the neighbour-block and scan-block caches depend on the whole edge set and are dropped.
    extendClusterTables(new_id, graph_->hasCids() ? enc.cid : 0u);
    scan_blocks32_once_ = std::make_unique<std::once_flag>();
    scan_flat_blocks32_.clear();
    scan_flat_off32_.clear();
    scan_flat_n32_.clear();
    sq4u_nbr_once_ = std::make_unique<std::once_flag>();
    sq4u_nbr_blocks_.clear();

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
    std::shared_lock<std::shared_mutex> lock;
    if (graph_) lock = std::shared_lock<std::shared_mutex>(graph_->mutex());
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
//   [variable] SoAGraph        — sign bits array + CSR edge lists
//   [4 bytes]  n_ep            — entry point count
//   [n_ep × 4 bytes]  entry_points_
//   [8 bytes]  n_elems         — raw_flat_ element count (uint16_t)
//   [n_elems × 2 bytes]  raw_flat_  — fp16-encoded vector store
//   [8 bytes]  kChecksumMagic  — optional integrity trailer (absent in files written before it existed)
//   [8 bytes]  checksum        — StreamHash of every byte above, including kChecksumMagic
//
// Forward compatibility: if stored prop_size > sizeof(Property), the excess
// bytes are skipped (and hashed) so older code can read files written by newer versions.
// The trailer is optional so the format version does not change: a file without it is a valid
// pre-checksum file and loads unverified; a file with it is refused on any mismatch. After the
// body only nothing or exactly one trailer is accepted, so a trailer cut short or garbage
// appended to a file is refused. A truncation exactly at the trailer boundary is
// indistinguishable from a pre-checksum file and cannot be detected. Older readers ignore the
// trailer, so new files stay loadable by old code.
//
// kPropMagicFp16 = 0xAE17AE18: chosen to be unlikely as a valid dimension value
// and to indicate the fp16 raw_flat_ format unambiguously.
// ---------------------------------------------------------------------------
static constexpr uint32_t kPropMagicFp16 = 0xAE17AE18u;
static constexpr char kChecksumMagic[8] = {'A', 'F', 'I', 'X', 'S', 'U', 'M', '1'};
static constexpr size_t kChecksumTrailerBytes = sizeof(kChecksumMagic) + sizeof(uint64_t);

static_assert(sizeof(std::streamsize) >= 8, "ArcFlare index I/O assumes 64-bit streamsize");

namespace {
// Streaming integrity hash over the file bytes (64-bit digest; not cryptographic: it detects
// corruption, not forgery). Same shape as SetIndex's Hash64 (state = ((state ^ w) * odd), then a
// xorshift; both steps are bijections, so a change in any single word always changes that lane's
// state), but over 16 interleaved 32-bit lanes with a 64-bit final fold. A single 64-bit chain is
// latency-bound (~6 cycles per word); 32-bit lanes also let the compiler use SIMD multiplies where
// available. That is what keeps the cost within a few percent of save/load time on large indexes
// (measured: docs/superpowers/specs/2026-12-09-index-checksum-save-load-cost.md). Word i of the stream
// (little-endian) feeds lane i % 16; the lanes and the total byte count are folded at the end. A
// random multi-word corruption is missed with probability ~2^-32 (single-word changes: never).
struct StreamHash {
    static constexpr size_t kLanes = 16, kBlock = kLanes * 4;
    uint32_t lane[kLanes];
    unsigned char tail[kBlock];
    size_t ntail = 0;
    uint64_t total = 0;

    StreamHash() {
        for (size_t i = 0; i < kLanes; ++i) lane[i] = 0x9E3779B9u + static_cast<uint32_t>(i) * 0x85EBCA6Bu;
    }
    void block(const unsigned char* p) {
        uint32_t w[kLanes];
        std::memcpy(w, p, kBlock);
        for (size_t i = 0; i < kLanes; ++i) {
            const uint32_t h = (lane[i] ^ w[i]) * 0x85EBCA6Bu;
            lane[i] = h ^ (h >> 15);
        }
    }
    void update(const void* v, size_t len) {
        const unsigned char* p = static_cast<const unsigned char*>(v);
        total += len;
        if (ntail) {
            const size_t take = std::min(len, kBlock - ntail);
            std::memcpy(tail + ntail, p, take);
            ntail += take; p += take; len -= take;
            if (ntail < kBlock) return;
            block(tail);
            ntail = 0;
        }
        for (; len >= kBlock; p += kBlock, len -= kBlock) block(p);
        if (len) { std::memcpy(tail, p, len); ntail = len; }
    }
    // Does not modify the running state; call once after the last update().
    uint64_t finish() const {
        StreamHash f = *this;
        if (f.ntail) {
            std::memset(f.tail + f.ntail, 0, kBlock - f.ntail);
            f.block(f.tail);
        }
        uint64_t s = 0x9E3779B97F4A7C15ull;
        auto fold = [&s](uint64_t w) { s = (s ^ w) * 0xFF51AFD7ED558CCDull; s ^= s >> 29; };
        for (size_t i = 0; i < kLanes; ++i) fold(f.lane[i]);
        fold(total);
        return s;
    }
};

// Hashing is done on 256 KiB pieces right after each piece is copied, while it is still in cache.
constexpr size_t kHashChunk = 256 * 1024;

// Pass-through streambufs that feed every byte read from / written to the file into a StreamHash, so
// SignQuantizer/SoAGraph (de)serialize can keep taking plain std::istream/ostream. No get/put area:
// position queries and seeks go straight to the file buffer, and only consumed bytes are hashed.
class HashingInBuf : public std::streambuf {
public:
    HashingInBuf(std::streambuf* src, StreamHash& h) : src_(src), h_(h) {}
protected:
    int_type underflow() override { return src_->sgetc(); }
    int_type uflow() override {
        const int_type c = src_->sbumpc();
        if (!traits_type::eq_int_type(c, traits_type::eof())) {
            const unsigned char b = static_cast<unsigned char>(c);
            h_.update(&b, 1);
        }
        return c;
    }
    std::streamsize xsgetn(char* dst, std::streamsize n) override {
        std::streamsize done = 0;
        while (done < n) {
            const std::streamsize want = std::min<std::streamsize>(n - done, static_cast<std::streamsize>(kHashChunk));
            const std::streamsize got = src_->sgetn(dst + done, want);
            if (got <= 0) break;
            h_.update(dst + done, static_cast<size_t>(got));
            done += got;
            if (got < want) break;
        }
        return done;
    }
    pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode m) override {
        return src_->pubseekoff(off, dir, m);
    }
    pos_type seekpos(pos_type pos, std::ios_base::openmode m) override { return src_->pubseekpos(pos, m); }
private:
    std::streambuf* src_;
    StreamHash& h_;
};

class HashingOutBuf : public std::streambuf {
public:
    HashingOutBuf(std::streambuf* dst, StreamHash& h) : dst_(dst), h_(h) {}
protected:
    int_type overflow(int_type c) override {
        if (traits_type::eq_int_type(c, traits_type::eof())) return traits_type::not_eof(c);
        const unsigned char b = static_cast<unsigned char>(c);
        h_.update(&b, 1);
        return dst_->sputc(traits_type::to_char_type(c));
    }
    std::streamsize xsputn(const char* src, std::streamsize n) override {
        std::streamsize done = 0;
        while (done < n) {
            const std::streamsize piece = std::min<std::streamsize>(n - done, static_cast<std::streamsize>(kHashChunk));
            h_.update(src + done, static_cast<size_t>(piece));
            const std::streamsize put = dst_->sputn(src + done, piece);
            done += put;
            if (put < piece) break;
        }
        return done;
    }
    int sync() override { return dst_->pubsync(); }
private:
    std::streambuf* dst_;
    StreamHash& h_;
};
}  // namespace

void ArcFlareIndex::save(const std::string& path) const {
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("ArcFlareIndex::save: cannot open " + path);
    StreamHash hash;
    HashingOutBuf hashing(file.rdbuf(), hash);
    std::ostream os(&hashing);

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

    // The magic is part of the hashed bytes; the digest itself is written past the hash.
    os.write(kChecksumMagic, sizeof(kChecksumMagic));
    os.flush();
    const uint64_t digest = hash.finish();
    file.write(reinterpret_cast<const char*>(&digest), sizeof(digest));
    file.flush();
    if (!os || !file) throw std::runtime_error("ArcFlareIndex::save: write error on " + path);
}

ArcFlareIndex ArcFlareIndex::load(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("ArcFlareIndex::load: cannot open " + path);
    StreamHash hash;
    HashingInBuf hashing(file.rdbuf(), hash);
    std::istream is(&hashing);

    Property prop{};
    prop.k_clusters       = 0;
    prop.n_cluster_seeds  = 32;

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
        if (stored_size > static_cast<uint32_t>(sizeof(prop))) {
            // Read (not seek) over the excess so it is covered by the checksum.
            const std::streamsize excess = static_cast<std::streamsize>(stored_size - sizeof(prop));
            is.ignore(excess);
            if (!is || is.gcount() != excess)
                throw std::runtime_error("ArcFlareIndex::load: property block truncated in " + path);
        }
    }

    if (prop.dimension <= 0 || prop.dimension > 65536)
        throw std::runtime_error("ArcFlareIndex::load: invalid dimension in file");

    SignQuantizer bq;
    bq.deserialize(is);
    if (bq.dim() != prop.dimension)
        throw std::runtime_error("ArcFlareIndex::load: SignQuantizer dimension mismatch");

    const int expected_words = (prop.dimension + 63) / 64;
    auto graph = std::make_unique<SoAGraph>(expected_words);
    graph->deserialize(is);
    if (!is || graph->words() != expected_words)
        throw std::runtime_error("ArcFlareIndex::load: SoAGraph corrupt or word count mismatch");

    uint32_t n_ep = 0;
    is.read(reinterpret_cast<char*>(&n_ep), sizeof(n_ep));
    if (!is) throw std::runtime_error("ArcFlareIndex::load: failed to read entry point count");
    if (n_ep > static_cast<uint64_t>(graph->size()))
        throw std::runtime_error("ArcFlareIndex::load: n_ep exceeds graph size (file corrupt?)");
    std::vector<uint32_t> entry_points(n_ep);
    if (n_ep > 0) {
        is.read(reinterpret_cast<char*>(entry_points.data()), n_ep * sizeof(uint32_t));
        if (!is) throw std::runtime_error("ArcFlareIndex::load: failed to read entry points");
        for (uint32_t ep : entry_points) {
            if (ep >= graph->size())
                throw std::runtime_error("ArcFlareIndex::load: entry point ID out of range");
        }
    }

    uint64_t n_elems = 0;
    is.read(reinterpret_cast<char*>(&n_elems), sizeof(n_elems));
    if (!is) throw std::runtime_error("ArcFlareIndex::load: failed to read vec count");
    const uint64_t expected_elems =
        static_cast<uint64_t>(graph->size()) * static_cast<uint64_t>(prop.dimension);
    if (n_elems != expected_elems)
        throw std::runtime_error("ArcFlareIndex::load: raw_flat_ size mismatch with graph size (file corrupt?)");
    std::vector<uint16_t> raw_flat(n_elems);
    if (n_elems > 0)
        is.read(reinterpret_cast<char*>(raw_flat.data()),
                static_cast<std::streamsize>(n_elems * sizeof(uint16_t)));

    if (!is)
        throw std::runtime_error("ArcFlareIndex::load: stream error reading " + path);

    // Optional integrity trailer (see the layout comment above). Read past the hash: the magic is
    // hashed by hand, the stored digest is not.
    char trailer[kChecksumTrailerBytes + 1];
    file.read(trailer, sizeof(trailer));
    const size_t extra = static_cast<size_t>(file.gcount());
    if (extra != 0) {
        if (extra != kChecksumTrailerBytes || std::memcmp(trailer, kChecksumMagic, sizeof(kChecksumMagic)) != 0)
            throw std::runtime_error("ArcFlareIndex::load: unexpected " + std::to_string(extra) +
                                     " trailing bytes after the index body (truncated checksum trailer or corrupt file) in " + path);
        hash.update(trailer, sizeof(kChecksumMagic));
        uint64_t stored;
        std::memcpy(&stored, trailer + sizeof(kChecksumMagic), sizeof(stored));
        if (hash.finish() != stored)
            throw std::runtime_error("ArcFlareIndex::load: checksum mismatch, index file is corrupt: " + path);
    }

    ArcFlareIndex idx(prop, std::move(bq), std::move(graph),
                      std::move(entry_points), std::move(raw_flat));
    // Tombstone zero-norm vectors: for angular metric, zero-norm training vectors
    // are stored as all-zeros in raw_flat_.  L2(normalized_q, zero_v)^2 = 1.0,
    // which is LESS than L2 to true NN (cos~0.36 → L2^2~1.27), so they flood
    // the beam pool and collapse recall.  fixHoleTombstones() marks them dead.
    idx.fixHoleTombstones();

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

    // activeCount() is an O(N) scan and the graph does not change in here: evaluate it once. The candidate draws do not depend on
    // the selection either, so each round draws all of them first and prefetches their rows (the same rng sequence as drawing one
    // per iteration): the loop is bound by cache misses on random nodes, not by signDist.
    const int cand_size = static_cast<int>(selected.size()) < n ? std::min(200, static_cast<int>(graph.activeCount())) : 0;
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
// buildGlobalLUT16FromPrepared — RoutingPQ (K=16) per-query uint8 batch LUT
//
// Builds the packed uint8 RoutingPQLUT used by gpq4_batch_ip (vpshufb kernel)
// from an already normalized/padded/SRHT-rotated query.
// The LUT encodes M×16 scores (one per subspace centroid) as uint8 values so
// that a single _mm_shuffle_epi8 / vpshufb instruction scores all 16 centroids
// for one neighbor across M subspaces in parallel.
//
// Flow:
//   1. Apply optional BAPQ+SAQ transform (unless rpq_raw_space_ is enabled).
//   2. If dist_lut:
//        gpq4_dist_table: accumulate ||q_sub - c||² per subspace per centroid.
//        Avoids per-neighbor ||x||² lookup; scoring is a single LUT gather.
//      Else:
//        gpq4_ip_table: compute q_rpq·c[m][k] inner products.
//        Per-neighbor L2 = ||q||² + ||x||² - 2·IP requires routing_pq_norm_sq_.
//   3. gpq4_build_lut_q: quantise float table → uint8 LUT with bias/scale.
//   4. Return ||q_rot||² for the IP-mode L2² formula.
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
    if (!rpq_raw_space_)
        transform_bapq_saq(q_rot, D, M_PQ, D_sub, bapq_perm_, saq_rots_, ctx.q_bapq, ctx.q_saq, q_rpq);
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
//   - SoAGraph (sign bits, CSR edges) via graph_->applyPermutation
//   - raw_flat_ and every per-node store in AF_INDEX_PER_NODE_STORES
//     (routing_pq_codes_, routing_pq_norm_sq_, sq4u_rec_, id_to_external_, ...)
//   - entry_points_
//   - SoAGraph RoutingPQ contiguous store (rebuilt from reordered codes)
// ---------------------------------------------------------------------------
void ArcFlareIndex::reorderForLocality(ReorderMode mode) {
    std::unique_lock<std::shared_mutex> lock;
    if (graph_) lock = std::unique_lock<std::shared_mutex>(graph_->mutex());
    ++struct_epoch_;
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
    invalidateUpperCaches();   // dense uid order / per-uid codes depend on the old ids
    invalidateClusterTables();

    if (has_routing_pq_)
        graph_->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(), routing_pq_norm_sq_.data());

    if (!had_external) {
        id_to_external_.assign(N, 0);
        for (uint32_t old_i = 0; old_i < (uint32_t)N; ++old_i) id_to_external_[o2n[old_i]] = old_i;
    }
}

#undef AF_INDEX_PER_NODE_STORES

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
    int   rerank_factor = params.rerank_factor;
    int   max_visits    = params.max_visits;
    const uint64_t exact_n0 = g_exact_n;
    ctx.stats = {};
    ctx.final_results.clear();

    std::shared_lock<std::shared_mutex> lock;
    if (acquire_graph_lock && graph_) {
        graph_->yieldToWriters();
        lock = std::shared_lock<std::shared_mutex>(graph_->mutex());
    }

    if (!has_multi_tier_)
        throw std::runtime_error("search: call buildIndex() first");
    if (qdim < prop_.dimension)
        throw std::invalid_argument("search: query dimension mismatch");
    if (k <= 0)
        return;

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

    // Per-query state reset for context reuse across queries and indexes.
    ctx.lp.size_ = ctx.lp.cur_ = 0;
    ctx.probe_dists.clear();
    ctx.probe_clusters.clear();

    int k_beam = (rerank_factor > 1) ? safe_cap_mul(k, rerank_factor) : k;
    const int k_out  = k;

    const int D     = (d_eff_ > 0) ? d_eff_ : prop_.dimension;
    const int Draw  = prop_.dimension;  // raw_flat_ stride: always original dim, not d_eff_
    const int D_orig = qdim;

    const bool has_rpq = hasRoutingPQ();
    const bool use_coarse_e = has_rpq;
    // Pre-lock hints for early coarse routing / skipping redundant SRHT before lock;
    // authoritative values (including hasSQ4U()) are evaluated under graph_->mutex().
    const bool sq4u_requested = (params.beam_mode == BeamMode::SQ4U ||
                                 (params.beam_mode == BeamMode::Auto && params.sq4u));
    const bool want_sq4u_hint = sq4u_requested && hasSQ4U();
    const bool can_fp16      = !raw_flat_.empty();
    bool use_fp16_beam       = can_fp16 && !want_sq4u_hint &&
                               (params.beam_mode == BeamMode::FP16 ||
                                params.beam_mode == BeamMode::Auto);
    bool hnsw_seed_active    = params.hnsw_seed && hasHnswUpper() && !is_inner_product_ && has_rpq &&
                               (want_sq4u_hint || (use_fp16_beam && params.beam_mode == BeamMode::FP16));
    bool pf2hop_active       = params.pf2hop && hnsw_seed_active;
    uint64_t n_pf2hop = 0;
    uint64_t n_sq4u = 0, n_sq4u_beam = 0, n_sq4u_tomb = 0;
    const bool skip_fp16_rpq = hnsw_seed_active && use_fp16_beam;
    const bool may_skip_qrot_sq4u = want_sq4u_hint && hnsw_seed_active &&
                                    has_sq4u_proj_ && (d_eff_ >= 128 && has_rpq);

    // --- Phase 1: Query setup ---
    const size_t qpad_dim = std::max<size_t>(
        static_cast<size_t>(D),
        rpq_raw_space_ ? static_cast<size_t>(routingPQM()) * routingPQDSub() : 0u);
    const float* q_ptr = prepare_query_norm_pad(query, D_orig, D, qpad_dim, is_angular_, ctx);
    bool q_u8_ok = false;
    int32_t q_u8_nsq = 0;
    int32_t q_u8_sum128 = 0;
    int q_u8_dpad_eff = 0;

    auto eval_fp16_1x = [&](const float* qp, const uint16_t* vp, int d) __attribute__((always_inline)) -> float {
        if (is_inner_product_) [[unlikely]] return -ip_f32_fp16(qp, vp, d);
        if (is_angular_) return std::max(0.0f, 2.0f - 2.0f * ip_f32_fp16(qp, vp, d));
        return l2_sq_f32_fp16(qp, vp, d);
    };
    auto eval_fp16_4x = [&](const float* qp, const uint16_t* v0, const uint16_t* v1,
                             const uint16_t* v2, const uint16_t* v3, int d, float* out) __attribute__((always_inline)) {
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
                             int d, float* out) __attribute__((always_inline)) {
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
    auto eval_raw_1x = [&](uint32_t id) __attribute__((always_inline)) -> float {
        if (q_u8_ok) {
            const int8_t* p = raw_s8_.data() + static_cast<size_t>(id) * raw_u8_dpad_;
            return (q_u8_dpad_eff >= 256)
                ? l2_sq_u8_s8<true>(ctx.q_u8.data(), q_u8_nsq, q_u8_sum128, p, raw_u8_nsq_[id], q_u8_dpad_eff)
                : l2_sq_u8_s8<false>(ctx.q_u8.data(), q_u8_nsq, q_u8_sum128, p, raw_u8_nsq_[id], q_u8_dpad_eff);
        }
        return eval_fp16_1x(q_ptr, raw_flat_.data() + static_cast<size_t>(id) * Draw, Draw);
    };
    auto eval_raw_4x = [&](const uint32_t ids[4], float out[4]) __attribute__((always_inline)) {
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
    // Apply SRHT: diag × WHT × (1/√D) rotation into PQ space (skipped when hnsw_seed + fp16 or PCA-projected SQ4U).
    bool did_qrot = false;
    if (!skip_fp16_rpq && !may_skip_qrot_sq4u) {
        ctx.q_rot.resize(static_cast<size_t>(D));
        srht_->apply(q_ptr, ctx.q_rot.data());
        did_qrot = true;
    }

    // --- Phase 2: Coarse cluster routing ---
    const int n_cluster_probe = hnsw_seed_active ? 0 : [&]() -> int {
        if (params.n_cluster_probe > 4) return params.n_cluster_probe;
        if (!kmeans_) return params.n_cluster_probe;
        const uint32_t K = kmeans_->num_clusters();
        if (K < 64) return params.n_cluster_probe;
        const int S = static_cast<int>(std::lround(std::sqrt(static_cast<double>(K))));
        return std::min(S, 32);   // clamp to nearest_2level's MAXP=32
    }();
    uint32_t active_cid = (hnsw_seed_active || !kmeans_) ? 0u
                        : is_inner_product_ ? kmeans_->nearest_ip_fp16(ctx.q_rot.data())
                        : use_coarse_e ? kmeans_->nearest_2level(ctx.q_rot.data(), n_cluster_probe)
                                       : kmeans_->nearest_public(ctx.q_rot.data());
    const uint32_t initial_cid = active_cid;

    const size_t N = graph_->size();

    if (!raw_flat_.empty() &&
        params.perdim_sq8 && params.hnsw_seed && hasHnswUpper() && is_angular_ &&
        !is_inner_product_ && !graph_->hasTombstones() && !graph_->hasAnyOverflow() &&
        params.beam_mode == BeamMode::FP16 && params.term_eps < 0.0f &&
        params.scan_reorder <= 0 && params.rerank_factor >= 0 && params.max_visits <= 0) {
        ensureRawPerDimU8();
        ensureUpperPdsq8Codes();
        if (raw_pdsq8_dmain_ > 0 && (raw_pdsq8_dmain_ % 64 == 0) && raw_pdsq8_dmain_ <= 256 &&
            raw_pdsq8_codes_.size() >= N * static_cast<size_t>(raw_pdsq8_dmain_) &&
            runPdsq8DirectOne(query, qdim, params, ctx, flat_ids, flat_dists)) {
            return;
        }
    }

    if (!is_angular_ && !is_inner_product_ && !raw_flat_.empty()) {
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

    // sq4u_active is read under the shared lock: buildSQ4U()/clear take the unique lock.
    const bool want_sq4u = sq4u_requested && hasSQ4U();
    hnsw_seed_active = params.hnsw_seed && hasHnswUpper() && !is_inner_product_ && has_rpq &&
                       (want_sq4u || (can_fp16 && params.beam_mode == BeamMode::FP16));
    const bool sq4u_active = want_sq4u && hnsw_seed_active;
    use_fp16_beam    = can_fp16 && !sq4u_active;
    pf2hop_active    = params.pf2hop && hnsw_seed_active;
    if (params.hnsw_seed && !hnsw_seed_active) {
        static std::atomic<bool> hnsw_warned{false};
        if (!hnsw_warned.exchange(true))
            std::fprintf(stderr, "[arcflare] hnsw_seed requested but not applicable (%s); using legacy seeding\n",
                         !hasHnswUpper() ? "index has no mt_hnsw_upper.bin section"
                                         : "needs beam_mode=fp16/sq4u + RoutingPQ");
    }
    const bool sq4u_proj_active = sq4u_active && has_sq4u_proj_ && sq4u_dim_ > 0 &&
                                  sq4u_proj_mat_.size() == static_cast<size_t>(sq4u_dim_) * Draw;
    if (!did_qrot && !sq4u_proj_active && !(hnsw_seed_active && use_fp16_beam)) {
        ctx.q_rot.resize(static_cast<size_t>(D));
        srht_->apply(q_ptr, ctx.q_rot.data());
        did_qrot = true;
    }
    if ((params.sq4u || params.beam_mode == BeamMode::SQ4U) && !sq4u_active) {
        static std::atomic<bool> sq4u_warned{false};
        if (!sq4u_warned.exchange(true))
            std::fprintf(stderr, "[arcflare] sq4u requested but not applicable (%s)\n",
                         !hnsw_seed_active ? "needs an active hnsw_seed + RoutingPQ"
                                           : "index has no SQ4U store (buildSQ4U / mt_sq4u.bin)");
    }

    if (!hnsw_seed_active) ensureClusterTables();
    if (sq4u_active) {
        ensureSq4uNbrBlocks();
        ensureUpperSq4uCodes();
    }

    // Per-dim zero-metadata SQ8 beam for angular FP16 indices (e.g. lastfm-64-dot).
    bool pdsq8_active = false;
    int pd_dmain = 0;
    float pdsq8_bias = 0.0f;
    float pdsq8_scale = 0.0f;
    alignas(64) int8_t q_pd_i8[256] = {};
    if (params.perdim_sq8 && use_fp16_beam && hnsw_seed_active && is_angular_ &&
        !is_inner_product_ && !raw_flat_.empty() && !graph_->hasTombstones() &&
        !graph_->hasAnyOverflow() && params.term_eps < 0.0f) {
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

    auto eval_pdsq8_1x = [&](const uint8_t* p) __attribute__((always_inline)) -> float {
        return pdsq8_bias - pdsq8_scale * static_cast<float>(pdsq8_dot_1x(p, q_pd_i8, pd_dmain));
    };
    BeamPool& lp = ctx.lp;
    ctx.results.clear();
    const size_t reserve_res = static_cast<size_t>(std::max(0, safe_cap_mul(k_beam, 30)));
    if (ctx.results.capacity() < reserve_res)
        ctx.results.reserve(reserve_res);
    auto& results = ctx.results;

    size_t n_visits = 0;

    const int ef_env = params.ef;
    int lp_ef = (ef_env > 0) ? ef_env
              : (max_visits > 0 ? std::max(safe_cap_mul(k_beam, 4), max_visits)
                                : std::max(safe_cap_mul(k_beam, 16), 128));
    if (lp_ef < k_out) lp_ef = k_out;

    // --- Phase 4: Visited set initialisation ---
    const size_t vis_words = (static_cast<size_t>(N) + 63) / 64;
    bool use_vis_ht = VisitedHashTable::enabled() && has_rpq && hnsw_seed_active &&
                      !ctx.sq4u_trace && !graph_->hasAnyOverflow() &&
                      (pdsq8_active || sq4u_active) &&
                      (vis_words >= 32768ULL) && (lp_ef <= 48);
    reset_visited_for_query(ctx, use_vis_ht, (lp_ef <= 24) ? 2048 : 4096, vis_words);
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
    if (is_angular_ && !hnsw_seed_active && lp_ef < (int)prop_.max_edges)
        lp_ef = (int)prop_.max_edges;
    lp.reset(lp_ef);

    // --- Phase 5: Build routing LUT (when cluster seeding uses RoutingPQ) ---
    float q_ns_batch = 0.f;
    const bool use_dist_lut   = has_rpq && !is_inner_product_;
    const bool use_direct_lut = use_dist_lut;
    const bool need_routing_lut = has_rpq;
    if (need_routing_lut && !skip_fp16_rpq && !sq4u_active) {
        ctx.batch_ip.resize((size_t)routingPQM() * ROUTING_PQ_K);
        q_ns_batch = buildGlobalLUT16FromPrepared(
            ctx.q_padded.data(), ctx.q_rot.data(), ctx.batch_lut, ctx, ctx.batch_ip.data(), use_dist_lut, false);
    }

    // SQ4U query: half-step integer query in [even|odd]-per-chunk order, plus sum qq^2.
    int32_t q_sq4u_qq2 = 0;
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
        sq4u::prepare_query(q_u, udim, sq4u_lo_.data(), sq4u_step_, sq4u_stride_,
                            ctx.q_sq4u.data() + static_cast<size_t>(2) * sq4u_stride_,
                            ctx.q_sq4u.data(), &q_sq4u_qq2);
    }
    auto coarse_dist = [&](uint32_t id) -> float {
        if (use_direct_lut) return routingPQDistL2(id, ctx.batch_ip.data());
        return routingPQDist(id, ctx.batch_ip.data(), q_ns_batch);
    };
    const bool use_coarse = has_rpq;

    const int coarse_seeds_env = params.seeds;
    const int coarse_seeds_default = (params.n_cluster_seeds > 0) ? params.n_cluster_seeds
                                                                   : prop_.n_cluster_seeds;
    const int N_CLUSTER_SEEDS =
        use_coarse ? (coarse_seeds_env > 0 ? coarse_seeds_env : coarse_seeds_default)
                   : coarse_seeds_default;
    const bool batch_angular = is_angular_ && use_coarse;
    const int angular_default = batch_angular ? n_cluster_probe : 20;
    const int n_probe = (params.n_probe > 0) ? params.n_probe
                                             : (is_angular_ ? angular_default : 3);

    // --- Phase 7: Seeding ---
    const bool graph_entry = (params.n_probe < 0) && has_rpq;
    assert(!hnsw_seed_active || use_fp16_beam || sq4u_active);
    if (hnsw_seed_active) {
        auto alive = [&](uint32_t id) { return id < N && !graph_->isTombstone(id); };
        auto fp16_d1 = [&](uint32_t id) -> float {
            if ((size_t)id * Draw + Draw <= raw_flat_.size())
                return eval_raw_1x(id);
            return std::numeric_limits<float>::infinity();
        };
        auto seed_d1 = [&](uint32_t id) -> float {
            if (pdsq8_active) {
                return (id < N)
                    ? eval_pdsq8_1x(raw_pdsq8_codes_.data() + static_cast<size_t>(id) * static_cast<size_t>(pd_dmain))
                    : std::numeric_limits<float>::infinity();
            }
            if (use_fp16_beam) return fp16_d1(id);
            ++n_sq4u;
            return sq4uDist1(id, ctx.q_sq4u.data(), q_sq4u_qq2);
        };
        HnswUpper::DescendResult r;
        if (pdsq8_active) {
            r = pdsq8_descend_upper<false>(
                hnsw_upper_, entry_points_, raw_pdsq8_codes_, upper_pdsq8_codes_,
                N, pd_dmain, q_pd_i8, pdsq8_bias, pdsq8_scale);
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
            if (!graph_->hasTombstones() && hnsw_upper_.hasDense() &&
                upper_sq4u_codes_.size() >= hnsw_upper_.dense().uid_to_gid.size() * static_cast<size_t>(sq4u_stride_)) {
                const uint8_t* up_base = upper_sq4u_codes_.data();
                auto pf_sq4u = [&](uint32_t uid) {
                    const uint8_t* p = up_base + static_cast<size_t>(uid) * static_cast<size_t>(sq4u_stride_);
                    for (int cl = 0; cl < sq4u_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                };
                auto sq4u_d1 = [&](uint32_t uid) {
                    return sq4uDist1Base(up_base, uid, ctx.q_sq4u.data(), q_sq4u_qq2);
                };
                auto sq4u_dN = [&](const uint32_t* uids, int cnt, float* out) {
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
                    return sq4uDist1(id, ctx.q_sq4u.data(), q_sq4u_qq2);
                };
                auto sq4u_dN = [&](const uint32_t* ids, int cnt, float* out) {
                    sq4uDistN(ids, cnt, ctx.q_sq4u.data(), q_sq4u_qq2, out);
                };
                r = hnsw_upper_.descendBatch(sq4u_d1, sq4u_dN, pf_sq4u, alive);
            }
        }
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
            lp.insert(s.id, s.score);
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
            // Only populate probe_dists when adaptive_probe_ratio is active.
            float* pd_out = nullptr;
            if (params.adaptive_probe_ratio > 0.0f) {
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
            use_fp16_beam &&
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

            const int cap_mbrs = params.cap_cluster_members;
            const size_t take = is_angular_
                ? members.size()
                : (cap_mbrs > 0
                       ? std::min(members.size(), static_cast<size_t>(cap_mbrs))
                       : members.size());
            const bool l2_batch_topk = take > static_cast<size_t>(N_CLUSTER_SEEDS);
            if (use_coarse && !use_dist_lut && need_routing_lut) {
                for (size_t mi = 0; mi < take; ++mi)
                    if (members[mi] < N) __builtin_prefetch(&routing_pq_norm_sq_[members[mi]], 0, 1);
            }
            const bool stage_topk = !prefer_single_global && l2_batch_topk;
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
                    } else if (sq4u_active) {
                        d_approx = sq4uDist1(ep, ctx.q_sq4u.data(), q_sq4u_qq2);
                    } else if (use_fp16_beam && static_cast<size_t>(ep) * Draw + Draw <= raw_flat_.size()) {
                        d_approx = eval_raw_1x(ep);
                    } else {
                        d_approx = 0.0f;
                    }
                    (stage_topk ? clus_buf : scored).push_back({d_approx, ep});
                }
            }
            if (stage_topk) {
                const int topk_limit = N_CLUSTER_SEEDS;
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

        // Seed pre-filter: cull seeds to top (lp_ef × presort_seed_mult)
        if (use_fp16_beam && params.presort_seed_mult > 0 && !scored.empty()) {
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

        if (scored.empty()) {
            for (uint32_t ep : entry_points_) {
                if (ep < N && !graph_->isTombstone(ep)) {
                    scored.push_back({std::numeric_limits<float>::infinity(), ep});
                }
            }
        }

        if (!use_fp16_beam) {
            std::sort(scored.begin(), scored.end(),
                      [](const SeedScore& a, const SeedScore& b){ return a.score < b.score; });
        }

        if (use_fp16_beam) {
            if (!raw_flat_.empty()) {
                const size_t ns = scored.size();
                constexpr int SEED_PFAH = 16;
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
                for (int pf = 0; pf < SEED_PFAH; ++pf) pf_seed(pf);
                size_t ni = 0;
                float bd[8];
                for (; ni + 8 <= ns; ni += 8) {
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
                        for (int k = 0; k < 8; ++k) scored[ni + k].score = bd[k];
                    } else {
                        for (int k = 0; k < 8; ++k) {
                            auto& s = scored[ni + k];
                            if (s.id < static_cast<uint32_t>(N) &&
                                static_cast<size_t>(s.id) * Draw + Draw <= raw_flat_.size()) {
                                s.score = eval_fp16_1x(q_ptr, raw_flat_.data() + static_cast<size_t>(s.id) * Draw, Draw);
                            }
                        }
                    }
                }
                for (; ni + 4 <= ns; ni += 4) {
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
                    } else {
                        for (int k = 0; k < 4; ++k) {
                            auto& s = scored[ni + k];
                            if (s.id < static_cast<uint32_t>(N) &&
                                static_cast<size_t>(s.id) * Draw + Draw <= raw_flat_.size()) {
                                s.score = eval_fp16_1x(q_ptr, raw_flat_.data() + static_cast<size_t>(s.id) * Draw, Draw);
                            }
                        }
                    }
                }
                for (; ni < ns; ++ni) {
                    auto& s = scored[ni];
                    if (s.id < static_cast<uint32_t>(N) &&
                        static_cast<size_t>(s.id) * Draw + Draw <= raw_flat_.size()) {
                        s.score = eval_fp16_1x(q_ptr, raw_flat_.data() + static_cast<size_t>(s.id) * Draw, Draw);
                    }
                }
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

        for (const auto& s : scored) {
            if (is_visited(s.id)) continue;
            float d = s.score;
            if (!lp.insert(s.id, d)) break;
            mark_visited(s.id);
            graph_->prefetchOffset(s.id);
        }
    }

seeds_done:
    auto exact_fp16 = [&](uint32_t id) -> float {
        if ((size_t)id * Draw + Draw > raw_flat_.size()) return std::numeric_limits<float>::max();
        return eval_raw_1x(id);
    };

    // --- Phase 8: Beam loop ---
    {
        const bool has_tomb = graph_->hasTombstones();
        const bool sq4u_coloc_active =
            sq4u_active && !has_tomb && !graph_->hasAnyOverflow() &&
            !sq4u_nbr_blocks_.empty() &&
            sq4u_nbr_blocks_.size() == graph_->edgeCount() * static_cast<size_t>(sq4u_stride_);
        const float term_eps = params.term_eps;
        const float term_coeff = 1.0f + term_eps;
        float       d_k_prev       = std::numeric_limits<float>::max();
        int         no_improve_cnt = 0;
        const int   NO_IMPROVE_LIMIT = std::max(1, lp.ef_ * 2 / 3);
#if defined(__AVX512BW__) || defined(__AVX2__)
        const bool sq4u_fast_eligible =
            sq4u_active && !ctx.sq4u_trace &&
            !graph_->hasAnyOverflow() &&
            (sq4u_coloc_active || sq4u_rec_.size() >= static_cast<size_t>(N) * static_cast<size_t>(sq4u_stride_)) &&
            (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 || sq4u_stride_ == 128);
#else
        const bool sq4u_fast_eligible = false;
#endif
        const bool fp16_fast_eligible =
            use_fp16_beam && !pdsq8_active && term_eps < 0.0f && !has_tomb && !graph_->hasAnyOverflow() &&
            !raw_flat_.empty() && !q_u8_ok &&
            static_cast<size_t>(N) * static_cast<size_t>(Draw) <= raw_flat_.size();
        if (sq4u_fast_eligible) {
#if defined(__AVX512BW__) || defined(__AVX2__)
            auto run_sq4u_fast = [&]<int STRIDE, bool COLOC, bool HAS_TOMB>(
                std::integral_constant<int, STRIDE>, std::bool_constant<COLOC>,
                std::bool_constant<HAS_TOMB>) {
                const int8_t* uq = ctx.q_sq4u.data();
                const uint8_t* sq4u_base = sq4u_rec_.data();
                constexpr int rec_cl = (STRIDE + 63) / 64;
                auto prefetch_u_fast = [&](uint32_t id) __attribute__((always_inline)) {
                    if (id < N) {
                        const uint8_t* p = sq4u_base + static_cast<size_t>(id) * static_cast<size_t>(STRIDE);
                        for (int c = 0; c < rec_cl; ++c) __builtin_prefetch(p + 64 * c, 0, 1);
                    }
                };
#if defined(__AVX512BW__) || defined(__AVX2__)
                const Sq4uEvalCtx<STRIDE> ec(uq, q_sq4u_qq2, sq4u_step_);
#endif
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
                        graph_->prefetchNeighborsFull(nxt);
                        for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                            if (!BeamPool::checked(lp.data_[p].id)) {
                                graph_->prefetchNeighborsFull(BeamPool::rawid(lp.data_[p].id));
                                break;
                            }
                        }
                    }
                    results.push_back({dx, x});
                    ++n_visits;
                    if (check_no_improve(lp, k_out, NO_IMPROVE_LIMIT, d_k_prev, no_improve_cnt)) break;

                    const SoAGraph::NeighborView u_csr = graph_->getNeighbors(x);
                    const uint32_t* u_ids = u_csr.data;
                    const size_t    u_cnt = u_csr.size();
                    if (u_cnt == 0) continue;
                    ensure_vis_room(u_cnt);

                    const uint8_t* u_blk = nullptr;
                    if constexpr (COLOC) {
                        u_blk = sq4u_nbr_blocks_.data() + graph_->edgeOffset(x) * static_cast<size_t>(STRIDE);
                        if (!pf2hop_active) {
                            const size_t blk_bytes = std::min<size_t>(u_cnt * static_cast<size_t>(STRIDE), 1024);
                            for (size_t off = 0; off < blk_bytes; off += 64)
                                __builtin_prefetch(u_blk + off, 0, 1);
                        }
                        const uint64_t ns = use_vis_ht
                            ? sq4u_score_coloc_sbv_lp<STRIDE, true>(
                                uq, q_sq4u_qq2, sq4u_step_,
                                u_ids, u_blk, u_cnt, N, lp, ctx.vis_ht, ctx.vis, ctx.vis_list)
                            : sq4u_score_coloc_sbv_lp<STRIDE, false>(
                                uq, q_sq4u_qq2, sq4u_step_,
                                u_ids, u_blk, u_cnt, N, lp, ctx.vis_ht, ctx.vis, ctx.vis_list);
                        n_sq4u += ns;
                        n_sq4u_beam += ns;
                    } else {
                        auto flush_sq4u_tail = [&](const uint32_t* ids, const uint8_t* const* ptrs, int cnt) __attribute__((always_inline)) {
                            int k = 0;
                            int m4_skip = -1;
                            if (cnt >= 4) {
                                const __m128 d4 = ec.eval4(ptrs, 0);
                                if (lp.size_ == lp.capacity_) {
                                    const __m128 vw4 = _mm_set1_ps(lp.data_[lp.size_ - 1].dist);
                                    m4_skip = _mm_movemask_ps(_mm_cmp_ps(d4, vw4, _CMP_LT_OQ));
                                }
                                _mm_store_ps(u_d8, d4);
                                k = 4;
                            }
                            for (; k < cnt; ++k) {
                                u_d8[k] = sq4u::dist_from_S(sq4u::S_kernel(ptrs[k], uq, STRIDE),
                                                            q_sq4u_qq2, sq4u_step_);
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
                                        if (graph_->isTombstone(u)) [[unlikely]] continue;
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
                                    const __m128 d_lo = ec.eval4(unvis_ptrs + ui, 0);
                                    const __m128 d_hi = ec.eval4(unvis_ptrs + ui, 4);
                                    const __m256 vd   = _mm256_set_m128(d_hi, d_lo);
                                    _mm256_store_ps(u_d8, vd);
                                    insert8_filtered_lp(lp, unvis_ids + ui, u_d8);
                                    n_sq4u += 8; n_sq4u_beam += 8;
                                }
                                if (ui < unvis_cnt)
                                    flush_sq4u_tail(unvis_ids + ui, unvis_ptrs + ui, unvis_cnt - ui);
                            }
                        };
                        if (use_vis_ht) run_vfp_chunks(std::true_type{});
                        else            run_vfp_chunks(std::false_type{});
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
            auto dispatch_sq4u = [&](auto coloc_c, auto tomb_c) __attribute__((always_inline)) {
                if      (sq4u_stride_ == 16)  run_sq4u_fast(std::integral_constant<int, 16>{},  coloc_c, tomb_c);
                else if (sq4u_stride_ == 32)  run_sq4u_fast(std::integral_constant<int, 32>{},  coloc_c, tomb_c);
                else if (sq4u_stride_ == 64)  run_sq4u_fast(std::integral_constant<int, 64>{},  coloc_c, tomb_c);
                else                          run_sq4u_fast(std::integral_constant<int, 128>{}, coloc_c, tomb_c);
            };
            if (sq4u_coloc_active) {
                dispatch_sq4u(std::true_type{}, std::false_type{});
            } else {
                if (has_tomb) dispatch_sq4u(std::false_type{}, std::true_type{});
                else          dispatch_sq4u(std::false_type{}, std::false_type{});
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
                    graph_->prefetchNeighborsFull(nxt);
                    for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                        if (!BeamPool::checked(lp.data_[p].id)) {
                            graph_->prefetchNeighborsFull(BeamPool::rawid(lp.data_[p].id));
                            break;
                        }
                    }
                }
                results.push_back({dx, x});
                ++n_visits;
                if (check_no_improve(lp, k_out, NO_IMPROVE_LIMIT, d_k_prev, no_improve_cnt)) break;

                const SoAGraph::NeighborView pd_nbrs = graph_->getNeighbors(x);
                const uint32_t* pd_ids = pd_nbrs.data;
                const size_t    pd_cnt = pd_nbrs.size();
                if (pd_cnt == 0) continue;
                ensure_vis_room(pd_cnt);

                for (size_t chunk_start = 0; chunk_start < pd_cnt; chunk_start += 128) {
                    const size_t chunk_end = std::min(pd_cnt, chunk_start + 128);
                    const int unvis_cnt = use_vis_ht
                        ? pdsq8_collect_unvis<true>(pd_ids, chunk_start, chunk_end, N, pd_base, pd_dmain, pd_cl,
                                                    ctx.vis_ht, ctx.vis, ctx.vis_list, unvis_ids, unvis_ptrs)
                        : pdsq8_collect_unvis<false>(pd_ids, chunk_start, chunk_end, N, pd_base, pd_dmain, pd_cl,
                                                     ctx.vis_ht, ctx.vis, ctx.vis_list, unvis_ids, unvis_ptrs);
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
            const int n_cl      = (d_ip_eff * 2 + 63) / 64;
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
                    graph_->prefetchNeighborsFull(nxt);
                    for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                        if (!BeamPool::checked(lp.data_[p].id)) {
                            graph_->prefetchNeighborsFull(BeamPool::rawid(lp.data_[p].id));
                            break;
                        }
                    }
                }
                results.push_back({dx, x});
                ++n_visits;
                if (check_no_improve(lp, k_out, NO_IMPROVE_LIMIT, d_k_prev, no_improve_cnt)) break;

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
                        insert8_filtered_lp(lp, unvis_ids + ui, d8);
                    }
                    if (ui + 4 <= unvis_cnt) {
                        float d4[4];
                        eval_fp16_4x(q_ptr,
                                     unvis_ptrs[ui],     unvis_ptrs[ui + 1],
                                     unvis_ptrs[ui + 2], unvis_ptrs[ui + 3],
                                     d_ip_eff, d4);
                        insert4_filtered_lp(lp, unvis_ids + ui, d4);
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
        } else
        while (lp.has_next()) {
            float dx = lp.data_[lp.cur_].dist;
            if (term_eps >= 0.0f && lp.size_ >= k_out &&
                pool_eps_stop(dx, term_coeff, lp.data_[k_out - 1].dist, is_inner_product_))
                break;
            uint32_t x = lp.pop();
            uint32_t pf2_pred = UINT32_MAX;
            if (lp.cur_ < lp.size_) {
                uint32_t nxt = BeamPool::rawid(lp.data_[lp.cur_].id);
                pf2_pred = nxt;
                if (!use_fp16_beam && !sq4u_active && use_coarse) {
                    graph_->prefetchRoutingPQ(nxt);
                    for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                        if (!BeamPool::checked(lp.data_[p].id)) {
                            graph_->prefetchRoutingPQ(BeamPool::rawid(lp.data_[p].id));
                            break;
                        }
                    }
                }
                graph_->prefetchNeighborsFull(nxt);
                for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                    if (!BeamPool::checked(lp.data_[p].id)) {
                        graph_->prefetchNeighborsFull(BeamPool::rawid(lp.data_[p].id));
                        break;
                    }
                }
            }
            results.push_back({dx, x});
            ++n_visits;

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
            if (check_no_improve(lp, k_out, NO_IMPROVE_LIMIT, d_k_prev, no_improve_cnt))
                break;

            if (use_fp16_beam) {
                SoAGraph::NeighborView fp_nbrs = graph_->getNeighbors(x);
                const uint32_t* fp_ids = fp_nbrs.data;
                const size_t    fp_cnt = fp_nbrs.size();
                if (fp_cnt == 0) continue;

                const int n_cl = q_u8_ok ? ((q_u8_dpad_eff + 63) / 64) : ((Draw * 2 + 63) / 64);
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
                            __builtin_prefetch(p + 32 * cl, 0, 1);
                    }
                };
                float d8[8];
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
                if (lp.cur_ < lp.size_) {
                    uint32_t new_front = BeamPool::rawid(lp.data_[lp.cur_].id);
                    if (new_front != pf2_pred) {
                        graph_->prefetchNeighborsFull(new_front);
                    }
                    for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                        if (!BeamPool::checked(lp.data_[p].id)) {
                            graph_->prefetchNeighborsFull(BeamPool::rawid(lp.data_[p].id));
                            break;
                        }
                    }
                }
                continue;
            }

            if (sq4u_active) {
                SoAGraph::NeighborView u_csr = graph_->getNeighbors(x);
                const uint32_t* u_ids = u_csr.data;
                const size_t    u_cnt = u_csr.size();
                if (u_cnt == 0) continue;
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
                    const int coloc_vis_pf = (N > 4194304 ? 8 : 0);

                    auto flush_coloc = [&]() __attribute__((always_inline)) {
#if defined(__AVX2__)
                        const float h = sq4u_step_ * 0.5f;
                        const __m128 vh2    = _mm_set1_ps(h * h);
                        const __m128i vqq2  = _mm_set1_epi32(q_sq4u_qq2);
                        for (int k = 0; k < 32; k += 4) {
                            alignas(16) int32_t s4[4];
                            sq4u::S4x_kernel(u_ptrs[k], u_ptrs[k + 1], u_ptrs[k + 2], u_ptrs[k + 3],
                                             uq, sq4u_stride_, s4);
                            const __m128i vs = _mm_load_si128(reinterpret_cast<const __m128i*>(s4));
                            const __m128i arg = _mm_add_epi32(vqq2, _mm_slli_epi32(vs, 2));
                            _mm_storeu_ps(u_d32 + k, _mm_mul_ps(vh2, _mm_cvtepi32_ps(arg)));
                        }
#else
                        for (int k = 0; k < 32; k += 4) {
                            int32_t s4[4];
                            sq4u::S4x_kernel(u_ptrs[k], u_ptrs[k + 1], u_ptrs[k + 2], u_ptrs[k + 3],
                                             uq, sq4u_stride_, s4);
                            for (int j = 0; j < 4; ++j)
                                u_d32[k + j] = sq4u::dist_from_S(s4[j], q_sq4u_qq2, sq4u_step_);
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
                            for (; k + 4 <= u_bcnt; k += 4) {
                                alignas(16) int32_t s4[4];
                                sq4u::S4x_kernel(u_ptrs[k], u_ptrs[k + 1], u_ptrs[k + 2], u_ptrs[k + 3],
                                                 uq, sq4u_stride_, s4);
                                const __m128i vs = _mm_load_si128(reinterpret_cast<const __m128i*>(s4));
                                const __m128i arg = _mm_add_epi32(vqq2, _mm_slli_epi32(vs, 2));
                                _mm_storeu_ps(u_d32 + k, _mm_mul_ps(vh2, _mm_cvtepi32_ps(arg)));
                            }
#else
                            for (; k + 4 <= u_bcnt; k += 4) {
                                int32_t s4[4];
                                sq4u::S4x_kernel(u_ptrs[k], u_ptrs[k + 1], u_ptrs[k + 2], u_ptrs[k + 3],
                                                 uq, sq4u_stride_, s4);
                                for (int j = 0; j < 4; ++j)
                                    u_d32[k + j] = sq4u::dist_from_S(s4[j], q_sq4u_qq2, sq4u_step_);
                            }
#endif
                        }
                        for (; k < u_bcnt; ++k)
                            u_d32[k] = sq4u::dist_from_S(sq4u::S_kernel(u_ptrs[k], uq, sq4u_stride_),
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
                auto count_tomb = [&](int n) {
                    if (has_tomb) for (int k = 0; k < n; ++k) n_sq4u_tomb += graph_->isTombstone(u_batch[k]) ? 1u : 0u;
                };
                auto insert8_dispatch = [&](const uint32_t* ids, const float* dists) __attribute__((always_inline)) {
                    if (ctx.sq4u_trace) lp.insert8(ids, dists);
                    else insert8_filtered_lp(lp, ids, dists);
                };
                auto flush_u = [&]() __attribute__((always_inline)) {
                    count_tomb(32);
                    sq4uDistN(u_batch, 32, uq, q_sq4u_qq2, u_d32);
                    if (ctx.sq4u_trace) for (int k = 0; k < 32; ++k) ctx.sq4u_trace->emplace_back(u_batch[k], u_d32[k]);
                    insert8_dispatch(u_batch,      u_d32);
                    insert8_dispatch(u_batch + 8,  u_d32 + 8);
                    insert8_dispatch(u_batch + 16, u_d32 + 16);
                    insert8_dispatch(u_batch + 24, u_d32 + 24);
                    n_sq4u += 32; n_sq4u_beam += 32;
                    u_bcnt = 0;
                };
                auto tail_u = [&]() __attribute__((always_inline)) {
                    count_tomb(u_bcnt);
                    sq4uDistN(u_batch, u_bcnt, uq, q_sq4u_qq2, u_d32);
                    if (ctx.sq4u_trace) for (int k = 0; k < u_bcnt; ++k) ctx.sq4u_trace->emplace_back(u_batch[k], u_d32[k]);
                    int k = 0;
                    for (; k + 8 <= u_bcnt; k += 8) lp.insert8(u_batch + k, u_d32 + k);
                    for (; k < u_bcnt; ++k) lp.insert(u_batch[k], u_d32[k]);
                    n_sq4u += (uint64_t)u_bcnt; n_sq4u_beam += (uint64_t)u_bcnt;
                    u_bcnt = 0;
                };
                const int rec_cl = std::max(1, (sq4u_stride_ + 63) / 64);
                const int eff_pfah = std::max(4, 32 / rec_cl);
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

            if (use_coarse && graph_->hasRoutingPQ()) {
                const uint8_t* blocks = graph_->rpqBlocks(x);
                const uint32_t nblk   = graph_->rpqNumBlocks(x);
                if (!blocks || nblk == 0) continue;
                graph_->prefetchRoutingPQ(x);
                const size_t blk_bytes = graph_->rpqBlockBytes();
                const SoAGraph::NeighborView csr_nbrs = graph_->getNeighbors(x);
                const uint32_t* nbr_ids = csr_nbrs.data;
                const size_t    n_nbrs  = csr_nbrs.size();
                alignas(64) float bip0b[16], bip1b[16], bip2b[16], bip3b[16];
                if (use_direct_lut) {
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
                    if (nf != pf2_pred) graph_->prefetchNeighborsFull(nf);
                    graph_->prefetchRoutingPQ(nf);
                    for (int p = lp.cur_ + 1; p < lp.size_; ++p) {
                        if (!BeamPool::checked(lp.data_[p].id)) {
                            graph_->prefetchRoutingPQ(BeamPool::rawid(lp.data_[p].id));
                            break;
                        }
                    }
                }
            }
        }
        for (int i = lp.cur_; i < lp.size_; ++i) {
            if (!BeamPool::checked(lp.data_[i].id)) {
                results.push_back({lp.data_[i].dist, BeamPool::rawid(lp.data_[i].id)});
            }
        }
    }

    ctx.stats.exact_trav = g_exact_n - exact_n0;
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
    size_t refine_n = results.size();
    const int rerank_n_env = params.rerank_n;
    if (rerank_n_env > 0) refine_n = static_cast<size_t>(rerank_n_env);
    else if (pdsq8_active)
        refine_n = std::max<size_t>(20, static_cast<size_t>(k_out) * 2);
    else if (!use_fp16_beam && !sq4u_active && !pdsq8_active)
        refine_n = 10u * static_cast<size_t>(k_out);
    ctx.stats.pool = results.size();
    if (results.size() > refine_n) {
        std::nth_element(results.begin(), results.begin() + refine_n, results.end());
        results.resize(refine_n);
    }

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
        const size_t EXPAND_N = (is_angular_ && !hnsw_seed_active) ? default_expand : 0;
        if (EXPAND_N > 0 && results.size() > 1) {
            const size_t sort_n = std::min(EXPAND_N, results.size());
            std::partial_sort(results.begin(), results.begin() + sort_n, results.end());
        }
        const size_t expand_from = std::min(EXPAND_N, results.size());
        auto expand_neighbor = [&](uint32_t u) __attribute__((always_inline)) {
            if (u >= static_cast<uint32_t>(N) || graph_->isTombstone(u)) return;
            if (is_visited(u)) return;
            mark_visited(u);
            float d_u;
            if (use_fp16_beam && !raw_flat_.empty()) {
                d_u = eval_fp16_1x(q_ptr, raw_flat_.data() + static_cast<size_t>(u) * Draw, Draw);
            } else if (use_coarse) {
                d_u = coarse_dist(u);
            } else {
                d_u = 0.0f;
            }
            results.push_back({d_u, u});
        };
        const bool expand_overflow = graph_->hasAnyOverflow();
        for (size_t ei = 0; ei < expand_from; ++ei) {
            uint32_t node = results[ei].second;
            for (uint32_t u : graph_->getNeighbors(node)) expand_neighbor(u);
            if (expand_overflow) {
                auto ov = graph_->getOverflow(node);
                for (size_t oi = 0; oi < ov.size(); ++oi) expand_neighbor(ov[oi]);
            }
        }
    }

    auto& final_results = ctx.final_results;
    final_results.clear();
    if (!graph_->hasTombstones() &&
        (use_fp16_beam && !pdsq8_active) && rerank_factor <= 1) {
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
            ctx.stats.exact_rerank = g_exact_n - exact_n0 - ctx.stats.exact_trav;
            emit_sorted_topk(final_results, k_out, !is_inner_product_, id_to_external_, flat_ids, flat_dists);
            return;
        }
        final_results.clear();
    }
    final_results.reserve(results.size());
    {
        const int nr = static_cast<int>(results.size());
        if ((use_fp16_beam && !pdsq8_active) && rerank_factor <= 1) {
            for (int ri = 0; ri < nr; ++ri) {
                auto& [approx_d, id] = results[ri];
                if (static_cast<size_t>(id) * Draw + Draw > raw_flat_.size()) continue;
                if (graph_->isTombstone(static_cast<uint32_t>(id))) continue;
                final_results.push_back({id, approx_d, approx_d});
            }
        } else {
            rerankRawExactPool(
                q_ptr, Draw, k_out, results,
                ctx.q_u8.data(), q_u8_ok, q_u8_nsq, q_u8_sum128, q_u8_dpad_eff,
                final_results);
        }
    }
    ctx.stats.exact_rerank = g_exact_n - exact_n0 - ctx.stats.exact_trav;
    finalize_topk_results(final_results, k_out, !is_inner_product_, id_to_external_, flat_ids, flat_dists);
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

    const bool use_fp16_ee = !q_u8_ok && !is_angular_ &&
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
            if (static_cast<size_t>(pid) * Draw + Draw <= raw_flat_.size()) {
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
        if (top_n == k_out) {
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
    } else {
        refine_n = results.size();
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

    finalize_topk_results(final_results, k_out, true, id_to_external_, flat_ids, flat_dists);
}

template <int G, int STRIDE, bool COLOC>
void ArcFlareIndex::runBatchSq4uInterleaved(
    const float* queries, int nq, int dim,
    const SearchParameters& params, int nt,
    uint32_t* out_ids, float* out_dists,
    bool can_preproj_sq4u) const
{
#ifndef _OPENMP
    (void)nt;
#endif
    const size_t N = graph_->size();
    const int Draw = prop_.dimension;
    const int D = (d_eff_ > 0) ? d_eff_ : Draw;
    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? safe_cap_mul(k_out, rerank_factor) : k_out;
    const int lp_ef = std::max(k_out, (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam, 16), 128));
    const int NO_IMPROVE_LIMIT = std::max(1, lp_ef * 2 / 3);
    const float term_eps = params.term_eps;
    const float term_coeff = 1.0f + term_eps;
    const bool raw_u8_ready = !is_angular_ && !raw_flat_.empty() && has_raw_u8_ &&
                              raw_u8_dpad_ >= Draw && raw_u8_nsq_.size() >= N &&
                              raw_s8_.size() >= N * static_cast<size_t>(raw_u8_dpad_);
    const bool sq4u_proj_active = has_sq4u_proj_ && sq4u_dim_ > 0 &&
                                  sq4u_proj_mat_.size() == static_cast<size_t>(sq4u_dim_) * Draw;
    const int udim = sq4u_proj_active ? sq4u_dim_ : D;
    const uint8_t* const sq4u_base = sq4u_rec_.data();
    const uint8_t* const coloc_base = sq4u_nbr_blocks_.data();
    constexpr int rec_cl = (STRIDE + 63) / 64;
    const int eff_pfah = std::max(4, 32 / rec_cl);
    const size_t vis_words = (N + 63) / 64;
    const size_t qpad_dim = std::max<size_t>(
        static_cast<size_t>(D),
        rpq_raw_space_ ? static_cast<size_t>(routingPQM()) * routingPQDSub() : 0u);
    const int sq4u_cl = std::min(4, (STRIDE + 63) / 64);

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
                if (check_no_improve(lp, k_out, NO_IMPROVE_LIMIT, sl[s].d_k_prev, sl[s].no_improve_cnt)) return false;
                sl[s].cur_x = x;
                graph_->prefetchNeighborsFull(x);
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
                    const float* q_ptr = prepare_query_norm_pad(query, dim, D, qpad_dim, is_angular_, ctx);

                    st.qi = qi;
                    st.q_ptr = q_ptr;
                    st.no_improve_cnt = 0;
                    st.d_k_prev = std::numeric_limits<float>::max();
                    st.q_sq4u_qq2 = 0;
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
                    sq4u::prepare_query(q_u, udim, sq4u_lo_.data(), sq4u_step_, STRIDE,
                                        ctx.q_sq4u.data() + static_cast<size_t>(2) * STRIDE,
                                        ctx.q_sq4u.data(), &st.q_sq4u_qq2);

                    reset_visited_for_query(ctx, st.use_ht, ht_cap, vis_words);

                    ctx.results.clear();
                    if (ctx.results.capacity() < static_cast<size_t>(k_beam * 30))
                        ctx.results.reserve(static_cast<size_t>(k_beam * 30));
                    ctx.lp.reset(lp_ef);

                    HnswUpper::DescendResult r;
                    const size_t up_sq4u_bytes = hnsw_upper_.hasDense()
                        ? hnsw_upper_.dense().uid_to_gid.size() * static_cast<size_t>(STRIDE)
                        : 0;
                    if (up_sq4u_bytes > 0 && up_sq4u_bytes <= (1ULL << 20) &&
                        upper_sq4u_codes_.size() >= up_sq4u_bytes) {
                        const uint8_t* up_base = upper_sq4u_codes_.data();
                        auto pf_sq4u = [&](uint32_t uid) {
                            const uint8_t* p = up_base + static_cast<size_t>(uid) * static_cast<size_t>(STRIDE);
                            for (int cl = 0; cl < sq4u_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                        };
                        auto sq4u_d1 = [&](uint32_t uid) -> float {
                            return sq4uDist1Base(up_base, uid, ctx.q_sq4u.data(), st.q_sq4u_qq2);
                        };
                        auto sq4u_dN = [&](const uint32_t* uids, int cnt, float* out) {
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
                            return sq4uDist1(id, ctx.q_sq4u.data(), st.q_sq4u_qq2);
                        };
                        auto sq4u_dN = [&](const uint32_t* ids, int cnt, float* out) {
                            sq4uDistN(ids, cnt, ctx.q_sq4u.data(), st.q_sq4u_qq2, out);
                        };
                        r = hnsw_upper_.descendBatch(sq4u_d1, sq4u_dN, pf_sq4u, alive_id);
                    }
                    if (r.id == HnswUpper::kNone) {
                        auto raw_d1 = [&](uint32_t id) -> float {
                            return sq4uDist1(id, ctx.q_sq4u.data(), st.q_sq4u_qq2);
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

                    if constexpr (COLOC) {
                        const uint8_t* u_blk = coloc_base + graph_->edgeOffset(st.cur_x) * static_cast<size_t>(STRIDE);
                        const size_t blk_bytes = u_cnt * static_cast<size_t>(STRIDE);
                        for (size_t off = 0; off < blk_bytes; off += 64)
                            __builtin_prefetch(u_blk + off, 0, 1);
                        st.coloc_ids = u_ids;
                        st.coloc_blk = u_blk;
                        st.coloc_cnt = u_cnt;
                    } else {
                        const bool use_sq4u_vfp = (N * static_cast<size_t>(STRIDE) <= (32ULL << 20));
                        if (!use_sq4u_vfp) {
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
                                if (!use_sq4u_vfp && ni + static_cast<size_t>(eff_pfah) < u_cnt) {
                                    const uint32_t pid = u_ids[ni + static_cast<size_t>(eff_pfah)];
                                    if (pid < N) {
                                        const uint8_t* vp = sq4u_base + static_cast<size_t>(pid) * static_cast<size_t>(STRIDE);
                                        for (int c = 0; c < rec_cl; ++c) __builtin_prefetch(vp + 64 * c, 0, 1);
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
                                const uint8_t* vp = sq4u_base + static_cast<size_t>(u) * static_cast<size_t>(STRIDE);
                                for (int c = 0; c < rec_cl; ++c) __builtin_prefetch(vp + 64 * c, 0, 1);
                                st.unvis_ids[st.unvis_cnt]  = u;
                                st.unvis_ptrs[st.unvis_cnt] = vp;
                                if (++st.unvis_cnt == 256) {
                                    sq4u_score_unvis_lp<STRIDE>(
                                        ctx.q_sq4u.data(), st.q_sq4u_qq2, sq4u_step_,
                                        st.unvis_ids, st.unvis_ptrs, 256, ctx.lp);
                                    st.unvis_cnt = 0;
                                }
                            }
                        };
                        if (st.use_ht) stageA_loop(std::true_type{});
                        else           stageA_loop(std::false_type{});
                    }
                }

                // Stage B: score all prefetched unvisited neighbors and update each slot's BeamPool
                for (int s = 0; s < G; ++s) {
                    if (!sl[s].active) continue;
                    Slot& st = sl[s];
                    SearchContext& ctx = ctxs[s];
                    if constexpr (COLOC) {
                        if (st.coloc_cnt > 0) {
                            if (st.use_ht) {
                                sq4u_score_coloc_sbv_lp<STRIDE, true, false>(
                                    ctx.q_sq4u.data(), st.q_sq4u_qq2, sq4u_step_,
                                    st.coloc_ids, st.coloc_blk, st.coloc_cnt, N,
                                    ctx.lp, ctx.vis_ht, ctx.vis, ctx.vis_list);
                            } else {
                                sq4u_score_coloc_sbv_lp<STRIDE, false, false>(
                                    ctx.q_sq4u.data(), st.q_sq4u_qq2, sq4u_step_,
                                    st.coloc_ids, st.coloc_blk, st.coloc_cnt, N,
                                    ctx.lp, ctx.vis_ht, ctx.vis, ctx.vis_list);
                            }
                            st.coloc_cnt = 0;
                        }
                    } else {
                        if (st.unvis_cnt == 0) continue;
                        sq4u_score_unvis_lp<STRIDE>(
                            ctx.q_sq4u.data(), st.q_sq4u_qq2, sq4u_step_,
                            st.unvis_ids, st.unvis_ptrs, st.unvis_cnt, ctx.lp);
                        st.unvis_cnt = 0;
                    }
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
#ifndef _OPENMP
    (void)nt;
#endif
    const size_t N = graph_->size();
    const int Draw = prop_.dimension;
    const int D = (d_eff_ > 0) ? d_eff_ : Draw;
    const int pd_dmain = raw_pdsq8_dmain_;
    const int pd_cl = pd_dmain / 64;
    const uint8_t* const pd_base = raw_pdsq8_codes_.data();
    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? safe_cap_mul(k_out, rerank_factor) : k_out;
    const int lp_ef = std::max(k_out, (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam, 16), 128));
    const int NO_IMPROVE_LIMIT = std::max(1, lp_ef * 2 / 3);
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
                if (check_no_improve(lp, k_out, NO_IMPROVE_LIMIT, sl[s].d_k_prev, sl[s].no_improve_cnt)) return false;
                sl[s].cur_x = x;
                graph_->prefetchNeighborsFull(x);
                return true;
            };

            auto init_slot = [&](int s) -> bool {
                while (next_bi < b) {
                    const int bi = next_bi++;
                    const int qi = q0 + bi;
                    SearchContext& ctx = ctxs[s];
                    Slot& st = sl[s];
                    const float* query = queries + static_cast<size_t>(qi) * dim;
                    const float* q_ptr = prepare_query_norm_pad(query, dim, D, qpad_dim, true, ctx);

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

                    reset_visited_for_query(ctx, st.use_ht, ht_cap, vis_words);
                    ctx.results.clear();
                    if (ctx.results.capacity() < static_cast<size_t>(k_beam * 30))
                        ctx.results.reserve(static_cast<size_t>(k_beam * 30));
                    ctx.lp.reset(lp_ef);

                    HnswUpper::DescendResult r = pdsq8_descend_upper<false>(
                        hnsw_upper_, entry_points_, raw_pdsq8_codes_, upper_pdsq8_codes_,
                        N, pd_dmain, st.q_pd_i8, st.pdsq8_bias, st.pdsq8_scale);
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
    const int d_act = std::min(Draw, pd_dmain);
    const uint8_t* const pd_base = raw_pdsq8_codes_.data();
    const float* const pd_lo = raw_pdsq8_lo_.data();
    const float* const pd_step = raw_pdsq8_step_.data();
    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? safe_cap_mul(k_out, rerank_factor) : k_out;
    const int lp_ef = std::max(k_out, (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam, 16), 128));
    const int NO_IMPROVE_LIMIT = std::max(1, lp_ef * 2 / 3);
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
    if (norm2 > kQueryNormSqMin) {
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
    reset_visited_for_query(ctx, use_ht, ht_cap, vis_words);
    ctx.results.clear();
    if (ctx.results.capacity() < static_cast<size_t>(k_beam * 30))
        ctx.results.reserve(static_cast<size_t>(k_beam * 30));
    ctx.lp.reset(lp_ef);

    HnswUpper::DescendResult r = pdsq8_descend_upper<true>(
        hnsw_upper_, entry_points_, raw_pdsq8_codes_, upper_pdsq8_codes_,
        N, pd_dmain, q_pd_i8, pdsq8_bias, pdsq8_scale);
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
    uint32_t unvis_ids[128];
    const uint8_t* unvis_ptrs[128];
    while (ctx.lp.has_next()) {
        const float dx = ctx.lp.data_[ctx.lp.cur_].dist;
        const uint32_t x = ctx.lp.pop();
        uint32_t pf2_pred = UINT32_MAX;
        if (ctx.lp.cur_ < ctx.lp.size_) {
            const uint32_t nxt = BeamPool::rawid(ctx.lp.data_[ctx.lp.cur_].id);
            pf2_pred = nxt;
            graph_->prefetchNeighborsFull(nxt);
        }
        ctx.results.push_back({dx, x});
        if (check_no_improve(ctx.lp, k_out, NO_IMPROVE_LIMIT, d_k_prev, no_improve_cnt)) break;

        const SoAGraph::NeighborView pd_nbrs = graph_->getNeighbors(x);
        const uint32_t* pd_ids = pd_nbrs.data;
        const size_t    pd_cnt = pd_nbrs.size();
        if (pd_cnt == 0) continue;
        if (use_ht && !ctx.vis_ht.can_fit(pd_cnt)) [[unlikely]] {
            ctx.vis_ht.spill_to_bitset(vis_words, ctx.vis, ctx.vis_list);
            use_ht = false;
        }

        for (size_t chunk_start = 0; chunk_start < pd_cnt; chunk_start += 128) {
            const size_t chunk_end = std::min(pd_cnt, chunk_start + 128);
            const int unvis_cnt = use_ht
                ? pdsq8_collect_unvis<true>(pd_ids, chunk_start, chunk_end, N, pd_base, pd_dmain, pd_cl,
                                            ctx.vis_ht, ctx.vis, ctx.vis_list, unvis_ids, unvis_ptrs)
                : pdsq8_collect_unvis<false>(pd_ids, chunk_start, chunk_end, N, pd_base, pd_dmain, pd_cl,
                                             ctx.vis_ht, ctx.vis, ctx.vis_list, unvis_ids, unvis_ptrs);
            pdsq8_score_unvis_lp(pd_dmain, q_pd_i8, pdsq8_bias, pdsq8_scale,
                                 unvis_ids, unvis_ptrs, unvis_cnt, ctx.lp);
        }

        if (ctx.lp.cur_ < ctx.lp.size_) {
            const uint32_t new_front = BeamPool::rawid(ctx.lp.data_[ctx.lp.cur_].id);
            if (new_front != pf2_pred) {
                graph_->prefetchNeighborsFull(new_front);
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
#ifndef _OPENMP
    (void)nt;
#endif
    const size_t N = graph_->size();
    const int Draw = prop_.dimension;
    const int D = (d_eff_ > 0) ? d_eff_ : Draw;
    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? safe_cap_mul(k_out, rerank_factor) : k_out;
    const int lp_ef = std::max(k_out, (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam, 16), 128));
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

// One fp16 row -> shifted int8 row (u8 - 128, column order `perm` when non-null) plus its squared norm. False if a value is not an
// integer in [0, 255]. Shared by ensureRawU8() and appendRawU8() so both encode identically.
static bool encodeRawU8Row(const uint16_t* src, int D, const uint32_t* perm, int8_t* dst, int32_t& nsq) {
    int32_t acc = 0;
    for (int d = 0; d < D; ++d) {
        const float v = fp16_to_float(src[perm ? perm[static_cast<size_t>(d)] : static_cast<size_t>(d)]);
        if (!(v >= 0.f && v <= 255.f) || v != std::floor(v)) return false;
        const int iv = static_cast<int>(v);
        dst[d] = static_cast<int8_t>(iv - 128);
        acc += iv * iv;
    }
    nsq = acc;
    return true;
}

void ArcFlareIndex::appendRawU8(size_t first, size_t count) {
    const size_t D = static_cast<size_t>(prop_.dimension);
    const size_t d_pad = static_cast<size_t>(raw_u8_dpad_);
    if (has_raw_u8_ && raw_u8_nsq_.size() == first && raw_s8_.size() == first * d_pad &&
        raw_flat_.size() >= (first + count) * D) {
        // Geometric growth like raw_flat_: an exact-fit append would copy the whole store on every insert.
        if (raw_s8_.capacity() < raw_s8_.size() + count * d_pad)
            raw_s8_.reserve(std::max(raw_s8_.size() + count * d_pad, raw_s8_.size() + raw_s8_.size() / 2));
        raw_s8_.resize((first + count) * d_pad, int8_t(0));
        raw_u8_nsq_.resize(first + count);
        const uint32_t* perm = raw_u8_perm_.size() == D ? raw_u8_perm_.data() : nullptr;
        bool ok = true;
        for (size_t i = first; ok && i < first + count; ++i)
            ok = encodeRawU8Row(raw_flat_.data() + i * D, static_cast<int>(D), perm, raw_s8_.data() + i * d_pad, raw_u8_nsq_[i]);
        if (ok) return;
    }
    resetRawU8();   // not built yet, unsupported data, or a row outside [0, 255]: the lazy build decides on the next search
}

void ArcFlareIndex::ensureRawU8() const {
    std::call_once(*raw_u8_once_, [this]() {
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
            if (!encodeRawU8Row(raw_flat_.data() + i * static_cast<size_t>(D), D, use_perm ? perm.data() : nullptr,
                                s8.data() + i * static_cast<size_t>(d_pad), nsq[i]))
                all_int.store(false, std::memory_order_relaxed);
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
// Enables fp16 rerank and exact fallback scoring on indices whose raw_flat_ is updated.
// ---------------------------------------------------------------------------
void ArcFlareIndex::setRawFlat(const float* data, int n, int d) {
    if (d <= 0 || d != prop_.dimension)
        throw std::runtime_error("setRawFlat: dimension mismatch");
    if (n < 0 || (n > 0 && !data))
        throw std::runtime_error("setRawFlat: invalid count or null data");
    if (static_cast<size_t>(n) > raw_flat_.max_size() / static_cast<size_t>(d))
        throw std::runtime_error("setRawFlat: size overflow");
    std::unique_lock<std::shared_mutex> lock;
    if (graph_) lock = std::unique_lock<std::shared_mutex>(graph_->mutex());
    ++struct_epoch_;
    if (graph_ && graph_->size() > 0 && static_cast<size_t>(n) != graph_->size())
        throw std::runtime_error("setRawFlat: vector count does not match graph size");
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
                store_tiny_angular_row(src, d, dst);
            } else {
                const float inv = 1.f / std::sqrt(ns);
                for (int j = 0; j < d; ++j) dst[j] = float_to_fp16(src[j] * inv);
            }
        } else {
            for (int j = 0; j < d; ++j)
                dst[j] = float_to_fp16(src[j]);
        }
    }
    resetRawU8();
}

// fixHoleTombstones
//
// Scans raw_flat_ for nodes whose stored fp16 row is exactly zero (all +-0).
// Zero rows are uninitialized slots or all-zero Angular inputs (build/insertBatch store zeros for them) that
// would otherwise produce NaN distances and flood the beam pool. Tiny non-zero rows are legitimate vectors
// and stay live. Each zero row is tombstoned via removeNode() and counted.
// ---------------------------------------------------------------------------
int ArcFlareIndex::fixHoleTombstones() {
    const int D = prop_.dimension;  // raw_flat_ stride is always original dim
    const size_t N = graph_->size();
    if (N > 0 && raw_flat_.size() < N * static_cast<size_t>(D))
        throw std::runtime_error("fixHoleTombstones: raw_flat_ shorter than graph size * dim");
    int n_fixed = 0;
    for (size_t i = 0; i < N; ++i) {
        if (graph_->isTombstone(static_cast<uint32_t>(i))) continue;
        const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(D);
        bool zero_row = true;
        for (int d = 0; d < D && zero_row; ++d) zero_row = (h[d] & 0x7fffu) == 0;
        if (zero_row) {
            graph_->removeNode(static_cast<uint32_t>(i));
            ++n_fixed;
        }
    }
    fprintf(stderr, "[fixHoleTombstones] tombstoned %d zero-norm (hole) nodes\n", n_fixed);
    return n_fixed;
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
    if (adj.size() != graph_->size())
        throw std::runtime_error("replaceGraphEdges: adj.size() != graph size");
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
        graph_->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(),
                               routing_pq_norm_sq_.data());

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
void ArcFlareIndex::rebuildGraphSelf(int   k_search,
                                   float gamma,
                                   int   n_threads,
                                   float new_alpha,
                                   int   new_max_edges)
{
    (void)gamma;
#ifndef _OPENMP
    (void)n_threads;
#endif
    {
        std::unique_lock<std::shared_mutex> lock;
        if (graph_) lock = std::unique_lock<std::shared_mutex>(graph_->mutex());
        hnsw_upper_.clear();
        if (new_alpha    > 0.0f) prop_.alpha     = new_alpha;
        if (new_max_edges > 0)   prop_.max_edges = new_max_edges;

        graph_->consolidateOverflow();
    }
    const size_t N    = graph_->size();
    const int    D    = prop_.dimension;
    const int    words = (D + 63) / 64;

    AlphaRNGPruner pruner(prop_.alpha, prop_.kappa);
    const float   tau  = bq_.tau();

    int rebuild_n_probe = 0;
    {
        const int K_clusters = static_cast<int>(kmeans_ ? kmeans_->num_clusters() : 0);
        if (K_clusters > 0) {
            rebuild_n_probe = K_clusters;
        }
    }

    SearchParameters rebuild_params;
    rebuild_params.k             = k_search + 1;
    rebuild_params.rerank_factor = 0;
    rebuild_params.n_probe       = rebuild_n_probe;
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

        const uint32_t cid_i = graph_->hasCids() ? graph_->centroidId(static_cast<uint32_t>(i)) : 0u;

        std::vector<std::pair<uint32_t, float>> in_cluster_cands;
        std::vector<uint32_t> cross_cluster_ids;
        in_cluster_cands.reserve(candidates.size());
        for (auto& c : candidates) {
            const uint32_t cid_c = graph_->hasCids() ? graph_->centroidId(c.first) : 0u;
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
    }
    }

    {
        std::unique_lock<std::shared_mutex> lock;
        if (graph_) lock = std::unique_lock<std::shared_mutex>(graph_->mutex());
        graph_->resetEdges(adj);

        if (has_routing_pq_)
            graph_->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(),
                                   routing_pq_norm_sq_.data());

        int n_ep = std::min(prop_.n_entry_points, static_cast<int>(N));
        entry_points_    = selectEntryPoints(*graph_, n_ep);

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
void ArcFlareIndex::rebuildGraphBruteForce(int   k_neighbors,
                                           int   n_threads,
                                           float new_alpha,
                                           int   new_max_edges,
                                           int   k_cross,
                                           int   n_check) {
#ifndef _OPENMP
    (void)n_threads;
#endif
    if (!has_multi_tier_) {
        throw std::runtime_error("rebuildGraphBruteForce requires has_multi_tier_ (call buildMultiTier first)");
    }
    std::unique_lock<std::shared_mutex> lock;
    if (graph_) lock = std::unique_lock<std::shared_mutex>(graph_->mutex());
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
        uint32_t cid = graph_->hasCids() ? graph_->centroidId(id) : 0u;
        if (static_cast<int>(cid) < K)
            members[cid].push_back(id);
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
            uint32_t own_cid = graph_->hasCids() ? graph_->centroidId(X) : 0u;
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

    if (has_routing_pq_)
        graph_->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(),
                               routing_pq_norm_sq_.data());

    int n_ep = std::min(prop_.n_entry_points, static_cast<int>(N));
    entry_points_    = selectEntryPoints(*graph_, n_ep);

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
// Offline construction of multi-tier structures from raw_flat_ vectors.
// Flow: SRHT rotation → KMeans coarse quantizer → RoutingPQ (K=16) training →
//       node centroid/code assignment → graph_->buildRoutingPQ() packed store
//       → optional HnswUpper / SQ4U sidecars.
//
// After this call, has_multi_tier_ == true and search() can use multi-tier routing.
// ---------------------------------------------------------------------------
void ArcFlareIndex::buildMultiTier() {
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    ++struct_epoch_;

    graph_->consolidateOverflow();
    const size_t N = graph_->size();
    const int    D = prop_.dimension;
    if (N == 0) throw std::runtime_error("buildMultiTier: index is empty");
    if (raw_flat_.size() < N * static_cast<size_t>(D))
        throw std::runtime_error("buildMultiTier: raw_flat_ smaller than N*D");

    is_angular_ = (prop_.metric == MetricType::Angular ||
                   prop_.metric == MetricType::Cosine);
    is_inner_product_ = (prop_.metric == MetricType::InnerProduct);
    d_eff_ = D;
    while (d_eff_ & (d_eff_ - 1)) ++d_eff_;
    if (routing_pq_m_ <= 0) {
        routing_pq_m_ = std::max(1, std::min(d_eff_ / 8, 64));
    }
    if (routing_pq_m_ > d_eff_)
        throw std::invalid_argument("buildMultiTier: routing_pq_m exceeds effective dimension");

    const int D_sub_rpq = d_eff_ / routing_pq_m_;
    rpq_raw_space_    = false;
    rpq_residual_     = false;
    rpq_raw_centroids_.clear();
    clearRpqRawCentroidCaches();
    routing_pq_d_sub_ = D_sub_rpq;

    fprintf(stderr, "[buildMultiTier] N=%zu D=%d d_eff=%d routing_pq_m=%d D_sub_rpq=%d\n",
            N, D, d_eff_, routing_pq_m_, D_sub_rpq);

    srht_ = std::make_unique<SRHT>(d_eff_, 42ULL);
    std::vector<float> all_rotated((size_t)N * d_eff_);
    {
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

    const int K_clusters = (prop_.k_clusters > 0)
        ? prop_.k_clusters
        : std::max(256, std::min((int)(N / 1000), 4000000));
    fprintf(stderr, "[buildMultiTier] Training KMeans K=%d on %zu vectors...\n", K_clusters, N);
    kmeans_ = std::make_unique<KMeansCentering>(K_clusters, d_eff_, 0);
    kmeans_->train(all_rotated.data(), N, 262144, 25, /*spherical=*/is_angular_);
    kmeans_->buildCoarseQuantizer();
    fprintf(stderr, "[buildMultiTier] KMeans done\n");

    graph_->reserveCids(N, 0u);

    {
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
    }

    fprintf(stderr, "[buildMultiTier] Training RoutingPQ (M=%d K=16 D_sub=%d)...\n",
            routing_pq_m_, D_sub_rpq);
    routing_pq_codebook_.resize((size_t)routing_pq_m_ * ROUTING_PQ_K * D_sub_rpq);
    {
        std::vector<float> sub_s((size_t)N * D_sub_rpq);
        saq_rots_.resize((size_t)routing_pq_m_ * D_sub_rpq * D_sub_rpq);
        std::vector<float> tmp(D_sub_rpq);
        for (int s = 0; s < routing_pq_m_; ++s) {
            for (size_t i = 0; i < N; ++i) {
                const float* xr = all_rotated.data() + i * d_eff_;
                float* dst = sub_s.data() + i * D_sub_rpq;
                for (int k = 0; k < D_sub_rpq; ++k)
                    dst[k] = xr[bapq_perm_[s * D_sub_rpq + k]];
            }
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
        uint32_t cid = kmeans_->nearest_public(xrot);
        graph_->setCentroidId(static_cast<uint32_t>(i), cid);

        float rpq_nsq = 0.f;
        for (int s = 0; s < routing_pq_m_; ++s) {
            const float* cb = routing_pq_codebook_.data() + (size_t)s * ROUTING_PQ_K * D_sub_rpq;
            float recon_nsq = 0.f;
            for (int k = 0; k < D_sub_rpq; ++k)
                rpq_sub[k] = xrot[bapq_perm_[s * D_sub_rpq + k]];
            const float* R_T = saq_rots_.data() + (size_t)s * D_sub_rpq * D_sub_rpq;
            for (int j = 0; j < D_sub_rpq; ++j) {
                float acc = 0.f;
                for (int k = 0; k < D_sub_rpq; ++k)
                    acc += R_T[j * D_sub_rpq + k] * rpq_sub[k];
                saq_sub[j] = acc;
            }
            routing_pq_codes_[i * routing_pq_m_ + s] = gpq4_encode_sub(saq_sub.data(), cb, D_sub_rpq, recon_nsq);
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

// ---------------------------------------------------------------------------
// rebuildRoutingPQ
//
// Re-trains the RoutingPQ codebook and re-encodes all nodes with a new
// routing_pq_m without touching KMeans or graph edges.
// ---------------------------------------------------------------------------
void ArcFlareIndex::rebuildRoutingPQ(int new_routing_pq_m, float avq_threshold,
                                     bool raw_space, bool residual) {
    if (!has_multi_tier_)
        throw std::runtime_error("rebuildRoutingPQ requires buildMultiTier first");
    std::unique_lock<std::shared_mutex> lock;
    if (graph_) lock = std::unique_lock<std::shared_mutex>(graph_->mutex());
    ++struct_epoch_;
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
    if (N == 0) throw std::runtime_error("rebuildRoutingPQ: index is empty");
    const int D = (int)(raw_flat_.size() / N);

    if (new_routing_pq_m > 0) routing_pq_m_ = new_routing_pq_m;
    else if (raw_space)       routing_pq_m_ = std::max(1, (D + 1) / 2);
    if (routing_pq_m_ <= 0)   routing_pq_m_ = std::max(1, std::min(d_eff_ / 8, 64));

    rpq_raw_space_ = raw_space;
    rpq_residual_  = residual;
    rpq_raw_centroids_.clear();
    clearRpqRawCentroidCaches();
    if (!raw_space && routing_pq_m_ > d_eff_)
        throw std::invalid_argument("rebuildRoutingPQ: routing_pq_m exceeds effective dimension");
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

        if (bapq_perm_.empty()) {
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

        {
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
    build_routing_pq_codebook_T(routing_pq_codebook_.data(), routing_pq_m_, ROUTING_PQ_K, D_sub_rpq,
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
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    ++struct_epoch_;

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
    if (n_live == 0) throw std::runtime_error("retrainKMeans: no live vectors");
    prop_.k_clusters = new_k_clusters;
    kmeans_ = std::make_unique<KMeansCentering>(static_cast<uint32_t>(new_k_clusters), d_eff_, 0);
    kmeans_->train(live_rotated.data(), n_live, std::min<size_t>(n_live, 2000000),
                   25, /*spherical=*/is_angular_);
    if (n_live > 0) (void)kmeans_->nearest_fp16(all_rotated.data());
    kmeans_->buildCoarseQuantizer();

    graph_->reserveCids(N, 0u);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static, 4096)
#endif
    for (size_t i = 0; i < N; ++i) {
        if (graph_->isTombstone((uint32_t)i)) continue;
        const uint32_t cid = kmeans_->nearest_fp16(all_rotated.data() + i * (size_t)d_eff_);
        graph_->setCentroidId(static_cast<uint32_t>(i), cid);
    }
    rpq_residual_ = false;
    rpq_raw_centroids_.clear();
    clearRpqRawCentroidCaches();
    invalidateClusterTables();
    fprintf(stderr, "[retrainKMeans] K=%d spherical=%d n_live=%zu done\n",
            new_k_clusters, (int)is_angular_, n_live);
}

// ---------------------------------------------------------------------------
// buildSQ4U: meta-less global-scale SQ4 (opt-in, see Sq4u.hpp), trained over
// rotated live rows (x_rot via SRHT on raw_flat_). Training uses a deterministic stride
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
    if (has_sq4u_proj_ && R > 0 && C > 0) {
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
    if (has_sq4u_proj_ && R > 0 && C > 0) {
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
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    ++struct_epoch_;
    const size_t N = graph_->size();
    const int Draw = prop_.dimension;
    if (raw_flat_.size() < N * static_cast<size_t>(Draw))
        throw std::runtime_error("buildSQ4U: raw_flat_ is required");
    std::vector<uint32_t> live; live.reserve(N);
    for (size_t i = 0; i < N; ++i) if (!graph_->isTombstone((uint32_t)i)) live.push_back((uint32_t)i);
    if (live.empty()) throw std::runtime_error("buildSQ4U: no live nodes");

    auto recover_raw = [&](uint32_t id, float* out) {
        const uint16_t* h = raw_flat_.data() + static_cast<size_t>(id) * Draw;
        for (int c = 0; c < Draw; ++c) out[c] = fp16_to_float(h[c]);
    };

    const bool use_pca = (pca_dim != 0);
    if (use_pca) {
        if (pca_dim < 16 || (pca_dim & (pca_dim - 1)) != 0 || pca_dim > Draw)
            throw std::invalid_argument("buildSQ4U: pca_dim must be a power of 2 in [16, D]");
        if (live.size() <= static_cast<size_t>(Draw))
            throw std::runtime_error("buildSQ4U(pca_dim): need more live nodes than dimension");

        const size_t nsamp_pca = std::min<size_t>(live.size(), 32768);
        std::vector<float> pca_sample(nsamp_pca * static_cast<size_t>(Draw));
        for (size_t k = 0; k < nsamp_pca; ++k)
            recover_raw(live[k * live.size() / nsamp_pca], pca_sample.data() + k * static_cast<size_t>(Draw));

        PCAProjector pca_fit(Draw, pca_dim, 42ULL);
        pca_fit.fit(pca_sample.data(), nsamp_pca);
        pca_sample.clear(); pca_sample.shrink_to_fit();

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
    } else {
        if (!srht_)
            throw std::runtime_error("buildSQ4U: SRHT must be built first (call buildMultiTier/loadMultiTier)");
        sq4u_dim_ = d_eff_;
        has_sq4u_proj_ = false;
        sq4u_proj_mat_.clear();
    }
    sq4u_proj_i8_once_ = std::make_unique<std::once_flag>();
    sq4u_proj_i8_.clear(); sq4u_proj_row_scale_.clear(); sq4u_proj_row_sum_.clear();
    sq4u_proj_cpad_ = 0;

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
    const sq4u::Codebook cb = sq4u::train(sample.data(), nsamp, udim);
    sample.clear(); sample.shrink_to_fit();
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

void ArcFlareIndex::ensureSq4uNbrBlocks() const {
    std::call_once(*sq4u_nbr_once_, [this]() {
        const int max_stride = 64;
        if (!hasSQ4U() || sq4u_stride_ <= 0 || sq4u_stride_ > max_stride || !graph_) return;
        if (graph_->hasAnyOverflow() || graph_->hasTombstones()) return;
        const size_t n_edges = graph_->edgeCount();
        if (n_edges == 0) return;
        if (sq4u_rec_.size() <= (8ULL << 20) &&
            n_edges * static_cast<size_t>(sq4u_stride_) > (8ULL << 20)) return;
        const size_t max_bytes = (sq4u_stride_ <= 32) ? (1024ULL << 20) : (2560ULL << 20);
        if (n_edges > max_bytes / static_cast<size_t>(sq4u_stride_)) return;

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

uint64_t ArcFlareIndex::rawFingerprint() const {
    const uint64_t gn = graph_ ? static_cast<uint64_t>(graph_->size()) : 0ull;
    uint64_t h = 0x9E3779B97F4A7C15ull ^ ((uint64_t)raw_flat_.size() * 0x100000001B3ull) ^
                 (gn << 17) ^ static_cast<uint64_t>(d_eff_);
    auto mix = [&h](uint64_t v) { h ^= v; h *= 0xFF51AFD7ED558CCDull; h ^= h >> 32; };
    const uint8_t* b = reinterpret_cast<const uint8_t*>(raw_flat_.data());
    const size_t n = raw_flat_.size() * sizeof(uint16_t);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t v; std::memcpy(&v, b + i, 8); mix(v); }
    uint64_t t = 0;
    if (i < n) { std::memcpy(&t, b + i, n - i); mix(t ^ ((uint64_t)(n - i) << 56)); }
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

void ArcFlareIndex::saveHnswUpper(const std::string& dir) const {
    const std::string path = dir + "/mt_hnsw_upper.bin";
    if (!graph_ || !hasHnswUpper()) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        if (ec) throw std::runtime_error("saveHnswUpper: cannot remove stale " + path + ": " + ec.message());
        return;
    }
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("saveHnswUpper: cannot write " + path);
    hnsw_upper_.write(f, (uint64_t)graph_->size());
    f.flush();
    if (!f) throw std::runtime_error("saveHnswUpper: write error on " + path);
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
        const uint64_t fp = rawFingerprint();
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
//   mt_cids.bin             Per-node KMeans centroid IDs (uint32).
//   mt_srht.bin             SRHT diagonal vector (d_eff_ float32 entries).
//   mt_kmeans.bin           K×Dim float32 cluster centroids.
//   mt_routing_pq_codebook.bin  RoutingPQ codebook: M_rpq×16×D_sub float32.
//   mt_routing_pq_codes.bin     Per-node RoutingPQ codes (M_rpq uint8) + norm_sq.
//   mt_routing_pq_store.bin     SoAGraph contiguous per-node neighbour-code store.
//   mt_idmap.bin            id_to_external_ mapping (N uint32, optional).
//   mt_sq4u.bin             SQ4U global-scale 4-bit store (optional).
//   mt_meta.bin             5 × int32: [metric_code, d_eff, 0, meta_version, routing_pq_m].
// ---------------------------------------------------------------------------
void ArcFlareIndex::saveMultiTier(const std::string& dir) const {
    if (!has_multi_tier_) return;
    if (graph_ && graph_->hasCids()) {
        graph_->saveCids(dir + "/mt_cids.bin");
    } else {
        std::error_code ec;
        std::filesystem::remove(dir + "/mt_cids.bin", ec);
    }
    auto check_out = [&](std::ofstream& os, const char* fname) {
        os.flush();
        if (!os) throw std::runtime_error(std::string("saveMultiTier: write error on ") + dir + "/" + fname);
    };
    {
        std::vector<float> diag;
        srht_->serialize(diag);
        std::ofstream f(dir + "/mt_srht.bin", std::ios::binary);
        if (!f) throw std::runtime_error("saveMultiTier: cannot write mt_srht.bin to " + dir);
        uint32_t Dsz = (uint32_t)diag.size();
        f.write(reinterpret_cast<const char*>(&Dsz), sizeof(Dsz));
        f.write(reinterpret_cast<const char*>(diag.data()), Dsz * sizeof(float));
        check_out(f, "mt_srht.bin");
    }
    {
        std::ofstream f(dir + "/mt_kmeans.bin", std::ios::binary);
        if (!f) throw std::runtime_error("saveMultiTier: cannot write mt_kmeans.bin to " + dir);
        uint32_t K = kmeans_->num_clusters();
        uint32_t Dim = (uint32_t)kmeans_->dim();
        f.write(reinterpret_cast<const char*>(&K), sizeof(K));
        f.write(reinterpret_cast<const char*>(&Dim), sizeof(Dim));
        const auto& c = kmeans_->centroids_data();
        f.write(reinterpret_cast<const char*>(c.data()), c.size() * sizeof(float));
        check_out(f, "mt_kmeans.bin");
    }
    const bool save_routing_pq = has_routing_pq_ && !routing_pq_codes_.empty() && !routing_pq_codebook_.empty();
    if (save_routing_pq) {
        {
            std::ofstream f(dir + "/mt_routing_pq_codebook.bin", std::ios::binary);
            if (!f) throw std::runtime_error("saveMultiTier: cannot write mt_routing_pq_codebook.bin to " + dir);
            f.write(reinterpret_cast<const char*>(routing_pq_codebook_.data()),
                    routing_pq_codebook_.size() * sizeof(float));
            check_out(f, "mt_routing_pq_codebook.bin");
        }
        {
            std::ofstream f(dir + "/mt_routing_pq_codes.bin", std::ios::binary);
            if (!f) throw std::runtime_error("saveMultiTier: cannot write mt_routing_pq_codes.bin to " + dir);
            uint64_t n = (uint64_t)routing_pq_norm_sq_.size();
            f.write(reinterpret_cast<const char*>(&n), sizeof(n));
            f.write(reinterpret_cast<const char*>(routing_pq_codes_.data()),
                    routing_pq_codes_.size() * sizeof(uint8_t));
            f.write(reinterpret_cast<const char*>(routing_pq_norm_sq_.data()),
                    routing_pq_norm_sq_.size() * sizeof(float));
            check_out(f, "mt_routing_pq_codes.bin");
        }
        if (graph_) graph_->saveRoutingPQ(dir + "/mt_routing_pq_store.bin");
    }
    if (!bapq_perm_.empty()) {
        std::ofstream f(dir + "/bapq_perm.bin", std::ios::binary);
        if (!f) throw std::runtime_error("saveMultiTier: cannot write bapq_perm.bin to " + dir);
        uint32_t n = (uint32_t)bapq_perm_.size();
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        f.write(reinterpret_cast<const char*>(bapq_perm_.data()), n * sizeof(int));
        check_out(f, "bapq_perm.bin");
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
        check_out(f, "saq_rots.bin");
    } else {
        std::error_code ec; std::filesystem::remove(dir + "/saq_rots.bin", ec);
    }
    if (rpq_raw_space_) {
        std::ofstream f(dir + "/mt_rpq_meta.bin", std::ios::binary);
        if (!f) throw std::runtime_error("saveMultiTier: cannot write mt_rpq_meta.bin to " + dir);
        uint32_t hdr[4] = {0x314D5052u /*RPQM1*/, 1u, (uint32_t)routingPQDSub(), (uint32_t)routingPQM()};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        check_out(f, "mt_rpq_meta.bin");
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
            check_out(f, "mt_rpq_res.bin");
        }
    } else {
        std::error_code ec; std::filesystem::remove(dir + "/mt_rpq_res.bin", ec);
    }
    if (!id_to_external_.empty()) {
        std::ofstream f(dir + "/mt_idmap.bin", std::ios::binary);
        if (!f) throw std::runtime_error("saveMultiTier: cannot write mt_idmap.bin to " + dir);
        uint64_t n = (uint64_t)id_to_external_.size();
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        f.write(reinterpret_cast<const char*>(id_to_external_.data()), n * sizeof(uint32_t));
        check_out(f, "mt_idmap.bin");
    }
    if (graph_ && hasHnswUpper()) saveHnswUpper(dir);
    saveSQ4U(dir);
    {
        std::string meta_path = dir + "/mt_meta.bin";
        FILE* f = fopen(meta_path.c_str(), "wb");
        if (!f) throw std::runtime_error("saveMultiTier: cannot write mt_meta.bin to " + dir);
        const int32_t gm = routing_pq_m_;
        int32_t meta_version = save_routing_pq ? 4 : 1;
        int32_t metric_code = is_inner_product_ ? 2 : (is_angular_ ? 1 : 0);
        int32_t meta[5] = {metric_code, d_eff_, 0, meta_version, gm};
        const bool ok = fwrite(meta, sizeof(meta), 1, f) == 1;
        if (fclose(f) != 0 || !ok)
            throw std::runtime_error("saveMultiTier: write error on " + meta_path);
    }
}

void ArcFlareIndex::loadMultiTier(const std::string& dir) {
    ++struct_epoch_;
    if (std::filesystem::exists(dir + "/mt_cids.bin"))
        graph_->loadCids(dir + "/mt_cids.bin");
    int32_t meta_version = 1;
    routing_pq_m_ = 0;
    {
        std::string meta_path = dir + "/mt_meta.bin";
        FILE* f = fopen(meta_path.c_str(), "rb");
        if (f) {
            int32_t meta[5] = {0, 0, 0, 1, 0};
            size_t got = fread(meta, sizeof(int32_t), 5, f);
            if (got >= 4) {
                is_angular_       = (meta[0] == 1);
                is_inner_product_ = (meta[0] == 2);
                d_eff_       = meta[1];
                meta_version = meta[3];
                if (got >= 5 && meta_version >= 4 && meta[4] > 0) routing_pq_m_ = meta[4];
            }
            fclose(f);
        }
        if (d_eff_ <= 0) d_eff_ = prop_.dimension;
        if (d_eff_ < prop_.dimension || d_eff_ > (1 << 20))
            throw std::runtime_error("ArcFlareIndex::loadMultiTier: invalid d_eff");
    }
    {
        std::ifstream f(dir + "/mt_srht.bin", std::ios::binary);
        uint32_t Dsz = 0;
        if (!f.read(reinterpret_cast<char*>(&Dsz), sizeof(Dsz)) ||
            Dsz < 1 || (Dsz & (Dsz - 1)) != 0 || Dsz != static_cast<uint32_t>(dEff()))
            throw std::runtime_error("ArcFlareIndex::loadMultiTier: invalid mt_srht.bin header");
        std::vector<float> diag(Dsz);
        if (!f.read(reinterpret_cast<char*>(diag.data()), static_cast<std::streamsize>(Dsz * sizeof(float))))
            throw std::runtime_error("ArcFlareIndex::loadMultiTier: truncated mt_srht.bin");
        srht_ = std::make_unique<SRHT>((int)Dsz, 0);
        srht_->deserialize(diag);
    }
    {
        std::ifstream f(dir + "/mt_kmeans.bin", std::ios::binary);
        uint32_t K = 0, Dim = 0;
        f.read(reinterpret_cast<char*>(&K), sizeof(K));
        f.read(reinterpret_cast<char*>(&Dim), sizeof(Dim));
        if (!f || K == 0 || Dim != static_cast<uint32_t>(dEff()) || K > (1u << 24))
            throw std::runtime_error("ArcFlareIndex::loadMultiTier: invalid mt_kmeans.bin header");
        const std::streamoff pos0 = f.tellg();
        f.seekg(0, std::ios::end);
        const std::streamoff pos_end = f.tellg();
        const uint64_t need_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(Dim) * sizeof(float);
        if (pos0 < 0 || pos_end < pos0 || static_cast<uint64_t>(pos_end - pos0) < need_bytes)
            throw std::runtime_error("ArcFlareIndex::loadMultiTier: truncated mt_kmeans.bin");
        f.seekg(pos0);
        kmeans_ = std::make_unique<KMeansCentering>(K, (int)Dim, 0);
        std::vector<float> c(static_cast<size_t>(K) * Dim);
        if (!f.read(reinterpret_cast<char*>(c.data()), static_cast<std::streamsize>(c.size() * sizeof(float))))
            throw std::runtime_error("ArcFlareIndex::loadMultiTier: truncated mt_kmeans.bin");
        kmeans_->set_centroids(std::move(c));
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
            if (fr && hdr[0] == 0x314D5052u &&
                hdr[2] > 0 && hdr[2] <= 65536u &&
                hdr[3] > 0 && hdr[3] <= 4096u) {
                rpq_raw_space_    = (hdr[1] != 0);
                routing_pq_d_sub_ = static_cast<int>(hdr[2]);
                routing_pq_m_     = static_cast<int>(hdr[3]);
            }
        }
    }
    const int inferred_rpq_m = routing_pq_m_ > 0 ? routing_pq_m_
                                 : (meta_version >= 3 ? std::max(1, dEff() / 8) : 0);
    const int inferred_rpq_dsub = routing_pq_d_sub_ > 0 ? routing_pq_d_sub_
                                    : (inferred_rpq_m > 0 ? std::max(1, dEff() / inferred_rpq_m) : 8);
    {
        std::ifstream fr(dir + "/mt_rpq_res.bin", std::ios::binary);
        if (fr) {
            uint32_t hdr[3] = {0, 0, 0};
            fr.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
            const uint64_t expected_dim64 =
                (inferred_rpq_m > 0 && inferred_rpq_dsub > 0)
                    ? static_cast<uint64_t>(inferred_rpq_m) * static_cast<uint64_t>(inferred_rpq_dsub)
                    : 0ULL;
            const uint32_t expected_dim =
                (expected_dim64 > 0 && expected_dim64 <= UINT32_MAX)
                    ? static_cast<uint32_t>(expected_dim64)
                    : 0u;
            if (fr && hdr[0] == 0x31525052u &&
                kmeans_ && hdr[1] > 0 && hdr[1] == kmeans_->num_clusters() &&
                expected_dim > 0 && hdr[2] == expected_dim &&
                static_cast<size_t>(hdr[1]) <= rpq_raw_centroids_.max_size() / static_cast<size_t>(hdr[2])) {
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
    const bool rpq_dims_ok =
        inferred_rpq_m > 0 && inferred_rpq_dsub > 0 &&
        static_cast<uint64_t>(inferred_rpq_m) * static_cast<uint64_t>(inferred_rpq_dsub) <= UINT32_MAX &&
        (rpq_raw_space_ ||
         static_cast<uint64_t>(inferred_rpq_m) * static_cast<uint64_t>(inferred_rpq_dsub) <= static_cast<uint64_t>(dEff()));
    if (meta_version >= 3 && rpq_dims_ok &&
        static_cast<size_t>(inferred_rpq_m) <=
            routing_pq_codebook_.max_size() / (static_cast<size_t>(ROUTING_PQ_K) * static_cast<size_t>(inferred_rpq_dsub))) {
        const int M_cb  = inferred_rpq_m;
        const int D_sub = inferred_rpq_dsub;
        std::ifstream fc(dir + "/mt_routing_pq_codebook.bin", std::ios::binary);
        std::error_code cb_ec;
        const uintmax_t cb_bytes = std::filesystem::file_size(dir + "/mt_routing_pq_codebook.bin", cb_ec);
        const uint64_t cb_need = static_cast<uint64_t>(M_cb) * ROUTING_PQ_K * D_sub * sizeof(float);
        if (fc && !cb_ec && cb_bytes >= cb_need) {
            routing_pq_codebook_.resize(static_cast<size_t>(M_cb) * ROUTING_PQ_K * D_sub);
            fc.read(reinterpret_cast<char*>(routing_pq_codebook_.data()),
                    routing_pq_codebook_.size() * sizeof(float));
            const bool cb_ok = static_cast<bool>(fc);
            if (!cb_ok) routing_pq_codebook_.clear();
            routing_pq_codebook_T_.resize(routing_pq_codebook_.size());
            if (cb_ok) {
                build_routing_pq_codebook_T(
                    routing_pq_codebook_.data(), M_cb, ROUTING_PQ_K, D_sub,
                    routing_pq_codebook_T_.data());
            }
            bool codes_ok = false;
            {
                std::ifstream fx(dir + "/mt_routing_pq_codes.bin", std::ios::binary);
                if (fx) {
                    uint64_t n = 0;
                    fx.read(reinterpret_cast<char*>(&n), sizeof(n));
                    const bool n_ok = fx && n > 0 &&
                        (graph_->size() == 0 || n == static_cast<uint64_t>(graph_->size())) &&
                        n <= routing_pq_codes_.max_size() / static_cast<size_t>(M_cb) &&
                        n <= routing_pq_norm_sq_.max_size();
                    if (n_ok) {
                        routing_pq_codes_.resize(static_cast<size_t>(n) * M_cb);
                        routing_pq_norm_sq_.resize(static_cast<size_t>(n));
                        fx.read(reinterpret_cast<char*>(routing_pq_codes_.data()),
                                static_cast<std::streamsize>(routing_pq_codes_.size() * sizeof(uint8_t)));
                        fx.read(reinterpret_cast<char*>(routing_pq_norm_sq_.data()),
                                static_cast<std::streamsize>(routing_pq_norm_sq_.size() * sizeof(float)));
                        codes_ok = static_cast<bool>(fx);
                        for (size_t ci = 0; codes_ok && ci < routing_pq_codes_.size(); ++ci) {
                            if (routing_pq_codes_[ci] >= ROUTING_PQ_K) codes_ok = false;
                        }
                        if (!codes_ok) { routing_pq_codes_.clear(); routing_pq_norm_sq_.clear(); }
                    }
                }
            }
            const std::string store_path = dir + "/mt_routing_pq_store.bin";
            bool store_ok = graph_->loadRoutingPQ(store_path);
            if (store_ok && graph_->rpqM() != M_cb) store_ok = false;
            // The packed store is derived from the CSR + per-node codes/norms. insert()/insertBatch() grow
            // the graph and fold overflow backlinks into the CSR on save() without refreshing it, so a
            // store written after online inserts is stale and rejected above. The codes were just validated
            // against the graph size, so re-derive the store instead of silently dropping RoutingPQ.
            std::error_code store_ec;
            if (!store_ok && cb_ok && codes_ok && graph_->size() > 0 &&
                std::filesystem::exists(store_path, store_ec)) {
                graph_->buildRoutingPQ(M_cb, routing_pq_codes_.data(), routing_pq_norm_sq_.data());
                store_ok = graph_->hasRoutingPQ();
                fprintf(stderr, "[loadMultiTier] RoutingPQ store stale or invalid (%s); rebuilt from codes\n",
                        store_path.c_str());
            }
            has_routing_pq_ = cb_ok && codes_ok && store_ok && !routing_pq_codes_.empty();
            if (!has_routing_pq_) {
                routing_pq_codes_.clear();
                routing_pq_norm_sq_.clear();
                routing_pq_codebook_.clear();
                routing_pq_codebook_T_.clear();
            } else if (routing_pq_m_ == 0) {
                routing_pq_m_ = M_cb;
            }
        }
    }
    {
        std::ifstream f(dir + "/bapq_perm.bin", std::ios::binary);
        if (f) {
            uint32_t n = 0;
            f.read(reinterpret_cast<char*>(&n), sizeof(n));
            const int d_exp = dEff();
            if (f && d_exp > 0 && n == static_cast<uint32_t>(d_exp)) {
                bapq_perm_.resize(n);
                f.read(reinterpret_cast<char*>(bapq_perm_.data()), static_cast<std::streamsize>(n * sizeof(int)));
                bool perm_ok = static_cast<bool>(f);
                for (size_t i = 0; perm_ok && i < bapq_perm_.size(); ++i) {
                    if (bapq_perm_[i] < 0 || bapq_perm_[i] >= d_exp) perm_ok = false;
                }
                if (!perm_ok) bapq_perm_.clear();
            }
        }
    }
    saq_rots_.clear();
    {
        std::ifstream f(dir + "/saq_rots.bin", std::ios::binary);
        if (f) {
            uint32_t m = 0, dsub = 0;
            f.read(reinterpret_cast<char*>(&m),    sizeof(uint32_t));
            f.read(reinterpret_cast<char*>(&dsub), sizeof(uint32_t));
            if (f && m > 0 && dsub > 0) {
                const uint32_t exp_m    = (uint32_t)routing_pq_m_;
                const uint32_t exp_dsub = routing_pq_m_ > 0
                                          ? (uint32_t)routingPQDSub() : 0u;
                if (m != exp_m || dsub != exp_dsub ||
                    static_cast<uint64_t>(m) * static_cast<uint64_t>(dsub) > static_cast<uint64_t>(dEff()) ||
                    static_cast<size_t>(m) > saq_rots_.max_size() / (static_cast<size_t>(dsub) * static_cast<size_t>(dsub))) {
                    fprintf(stderr, "[loadMultiTier] SAQ: saq_rots.bin mismatch "
                            "(file m=%u dsub=%u, index m=%u dsub=%u) — skipping SAQ\n",
                            m, dsub, exp_m, exp_dsub);
                } else {
                    saq_rots_.resize((size_t)m * dsub * dsub);
                    f.read(reinterpret_cast<char*>(saq_rots_.data()), saq_rots_.size() * sizeof(float));
                    if (!f) saq_rots_.clear();
                }
            }
        }
    }
    {
        std::ifstream f(dir + "/mt_idmap.bin", std::ios::binary);
        if (f) {
            uint64_t n = 0;
            f.read(reinterpret_cast<char*>(&n), sizeof(n));
            if (f && n > 0 &&
                (graph_->size() == 0 || n == static_cast<uint64_t>(graph_->size())) &&
                n <= id_to_external_.max_size()) {
                id_to_external_.resize(static_cast<size_t>(n));
                f.read(reinterpret_cast<char*>(id_to_external_.data()), static_cast<std::streamsize>(n * sizeof(uint32_t)));
                if (!f) id_to_external_.clear();
            }
        }
    }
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
            else if (fp != rawFingerprint()) bad("raw fingerprint mismatch: built for a different node order/content");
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
    resetRawU8();
    has_multi_tier_ = true;
}

} // namespace ArcFlare
