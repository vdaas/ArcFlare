#include "arcflare/Compiler.hpp"
#include "arcflare/PCAProjector.hpp"
#include "arcflare/QueryNorm.hpp"
#include "arcflare/Uint7.hpp"
#include "IndexInternal.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#ifdef __linux__
#include <unistd.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ArcFlare {

namespace {

// Quantize float[0..C-1] -> uint8[0..127] (padded with zeros to C_pad) for zero-saturation maddubs/dpbusd.
inline bool sq4u_quantize_u8_127(const float* q_in, int C, int C_pad, uint8_t* qu, float* out_min, float* out_step) {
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
        const __m512i v127 = _mm512_set1_epi32(127);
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
        const __m256i v127 = _mm256_set1_epi32(127);
        for (; c + 8 <= C; c += 8) {
            const __m256 scaled = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(q_in + c), vqmin), vqinv);
            __m256i qi = _mm256_cvtps_epi32(scaled);
            qi = _mm256_min_epi32(v127, _mm256_max_epi32(vzero, qi));
            const __m128i p16 = _mm_packus_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1));
            const __m128i p8 = _mm_packus_epi16(p16, p16);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(qu + c), p8);
        }
    }
#endif
    for (; c < C; ++c) {
        long qv = std::lrint(static_cast<double>(q_in[c] - q_min) * static_cast<double>(q_inv_f));
        qv = std::max(0L, std::min(127L, qv));
        qu[c] = static_cast<uint8_t>(qv);
    }
    if (C_pad > C) std::memset(qu + C, 0, static_cast<size_t>(C_pad - C));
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
        const __m128i p = _mm_madd_epi16(_mm_maddubs_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u + c)),
                                                           _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + c))),
                                         _mm_set1_epi16(1));
        __m128i s1 = _mm_add_epi32(p, _mm_shuffle_epi32(p, _MM_SHUFFLE(1, 0, 3, 2)));
        s1 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, _MM_SHUFFLE(2, 3, 0, 1)));
        dot += _mm_cvtsi128_si32(s1);
        c += 16;
    }
#endif
    for (; c < stride16; ++c) dot += static_cast<int32_t>(u[c]) * static_cast<int32_t>(s[c]);
    return dot;
}

inline void sq4u_dot4_u8_i8(const uint8_t* u0, const int8_t* s0, const int8_t* s1, const int8_t* s2, const int8_t* s3,
                            int stride16, int32_t out[4]) {
    int c = 0;
#if defined(__AVX512BW__)
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
#if !defined(__AVX512VNNI__)
    const __m512i ones5 = _mm512_set1_epi16(1);
#endif
    for (; c + 64 <= stride16; c += 64) {
        const __m512i vu0 = _mm512_loadu_si512(reinterpret_cast<const void*>(u0 + c));
        if (_mm512_test_epi8_mask(vu0, vu0) == 0) continue;
        const __m512i vs0 = _mm512_loadu_si512(reinterpret_cast<const void*>(s0 + c));
        const __m512i vs1 = _mm512_loadu_si512(reinterpret_cast<const void*>(s1 + c));
        const __m512i vs2 = _mm512_loadu_si512(reinterpret_cast<const void*>(s2 + c));
        const __m512i vs3 = _mm512_loadu_si512(reinterpret_cast<const void*>(s3 + c));
#if defined(__AVX512VNNI__)
        a0 = _mm512_dpbusd_epi32(a0, vu0, vs0);
        a1 = _mm512_dpbusd_epi32(a1, vu0, vs1);
        a2 = _mm512_dpbusd_epi32(a2, vu0, vs2);
        a3 = _mm512_dpbusd_epi32(a3, vu0, vs3);
#else
        a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(_mm512_maddubs_epi16(vu0, vs0), ones5));
        a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(_mm512_maddubs_epi16(vu0, vs1), ones5));
        a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(_mm512_maddubs_epi16(vu0, vs2), ones5));
        a3 = _mm512_add_epi32(a3, _mm512_madd_epi16(_mm512_maddubs_epi16(vu0, vs3), ones5));
#endif
    }
    hsum4_i32_avx512(a0, a1, a2, a3, out);
#elif defined(__AVX2__)
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    const __m256i ones2 = _mm256_set1_epi16(1);
    for (; c + 32 <= stride16; c += 32) {
        const __m256i vu0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u0 + c));
        if (_mm256_testz_si256(vu0, vu0)) continue;
        const __m256i vs0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + c));
        const __m256i vs1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + c));
        const __m256i vs2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + c));
        const __m256i vs3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + c));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(vu0, vs0), ones2));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(vu0, vs1), ones2));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(vu0, vs2), ones2));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(vu0, vs3), ones2));
    }
    hsum4_i32_avx2(a0, a1, a2, a3, out);
#else
    out[0] = out[1] = out[2] = out[3] = 0;
#endif
    if (c < stride16) {
        const int rem = stride16 - c;
        out[0] += sq4u_dot1_u8_i8(u0 + c, s0 + c, rem);
        out[1] += sq4u_dot1_u8_i8(u0 + c, s1 + c, rem);
        out[2] += sq4u_dot1_u8_i8(u0 + c, s2 + c, rem);
        out[3] += sq4u_dot1_u8_i8(u0 + c, s3 + c, rem);
    }
}

inline void sq4u_dot4x4_u8_i8(const uint8_t* const u[4], const int8_t* const s[4], int stride16, int32_t out[4][4]) {
#if defined(__AVX512BW__)
    __m512i a[4][4];
    for (int ri = 0; ri < 4; ++ri)
        for (int bi = 0; bi < 4; ++bi) a[ri][bi] = _mm512_setzero_si512();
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
    for (int ri = 0; ri < 4; ++ri) hsum4_i32_avx512(a[ri][0], a[ri][1], a[ri][2], a[ri][3], out[ri]);
    if (c < stride16) {
        const int rem = stride16 - c;
        for (int ri = 0; ri < 4; ++ri)
            for (int bi = 0; bi < 4; ++bi) out[ri][bi] += sq4u_dot1_u8_i8(u[bi] + c, s[ri] + c, rem);
    }
#elif defined(__AVX2__)
    // AVX2 2x4 blocked GEMM: load u[0..3] once per 32B chunk across 2 rows of s at a time (8 accs).
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r0 = 0; r0 < 4; r0 += 2) {
        __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256();
        __m256i a02 = _mm256_setzero_si256(), a03 = _mm256_setzero_si256();
        __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256();
        __m256i a12 = _mm256_setzero_si256(), a13 = _mm256_setzero_si256();
        const int8_t* sr0 = s[r0];
        const int8_t* sr1 = s[r0 + 1];
        int c = 0;
        for (; c + 32 <= stride16; c += 32) {
            const __m256i vu0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u[0] + c));
            const __m256i vu1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u[1] + c));
            const __m256i vu2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u[2] + c));
            const __m256i vu3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u[3] + c));
            const __m256i vany = _mm256_or_si256(_mm256_or_si256(vu0, vu1), _mm256_or_si256(vu2, vu3));
            if (_mm256_testz_si256(vany, vany)) continue;
            const __m256i vs0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sr0 + c));
            const __m256i vs1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sr1 + c));
            a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(_mm256_maddubs_epi16(vu0, vs0), ones));
            a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(_mm256_maddubs_epi16(vu1, vs0), ones));
            a02 = _mm256_add_epi32(a02, _mm256_madd_epi16(_mm256_maddubs_epi16(vu2, vs0), ones));
            a03 = _mm256_add_epi32(a03, _mm256_madd_epi16(_mm256_maddubs_epi16(vu3, vs0), ones));
            a10 = _mm256_add_epi32(a10, _mm256_madd_epi16(_mm256_maddubs_epi16(vu0, vs1), ones));
            a11 = _mm256_add_epi32(a11, _mm256_madd_epi16(_mm256_maddubs_epi16(vu1, vs1), ones));
            a12 = _mm256_add_epi32(a12, _mm256_madd_epi16(_mm256_maddubs_epi16(vu2, vs1), ones));
            a13 = _mm256_add_epi32(a13, _mm256_madd_epi16(_mm256_maddubs_epi16(vu3, vs1), ones));
        }
        hsum4_i32_avx2(a00, a01, a02, a03, out[r0]);
        hsum4_i32_avx2(a10, a11, a12, a13, out[r0 + 1]);
        if (c < stride16) {
            const int rem = stride16 - c;
            for (int bi = 0; bi < 4; ++bi) {
                out[r0][bi] += sq4u_dot1_u8_i8(u[bi] + c, sr0 + c, rem);
                out[r0 + 1][bi] += sq4u_dot1_u8_i8(u[bi] + c, sr1 + c, rem);
            }
        }
    }
#else
    for (int ri = 0; ri < 4; ++ri)
        for (int bi = 0; bi < 4; ++bi) out[ri][bi] = sq4u_dot1_u8_i8(u[bi], s[ri], stride16);
#endif
}

inline void sq4u_dot8_u8_i8(const uint8_t* u, const int8_t* const s[8], int stride16, int32_t out[8]) {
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
        for (int ri = 0; ri < 8; ++ri) out[ri] += sq4u_dot1_u8_i8(u + c, s[ri] + c, rem);
    }
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i a[8];
    for (int ri = 0; ri < 8; ++ri) a[ri] = _mm256_setzero_si256();
    int c = 0;
    for (; c + 32 <= stride16; c += 32) {
        const __m256i vu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u + c));
        if (_mm256_testz_si256(vu, vu)) continue;
        for (int ri = 0; ri < 8; ++ri) {
            const __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[ri] + c));
            a[ri] = _mm256_add_epi32(a[ri], _mm256_madd_epi16(_mm256_maddubs_epi16(vu, vs), ones));
        }
    }
    hsum4_i32_avx2(a[0], a[1], a[2], a[3], out);
    hsum4_i32_avx2(a[4], a[5], a[6], a[7], out + 4);
    if (c < stride16) {
        const int rem = stride16 - c;
        for (int ri = 0; ri < 8; ++ri) out[ri] += sq4u_dot1_u8_i8(u + c, s[ri] + c, rem);
    }
#else
    sq4u_dot4_u8_i8(u, s[0], s[1], s[2], s[3], stride16, out);
    sq4u_dot4_u8_i8(u, s[4], s[5], s[6], s[7], stride16, out + 4);
#endif
}

inline void sq4u_project_fp32_row4(const float* M, int R, int C, const float* q_in, float* out) {
    int r = 0;
#if defined(__AVX512F__)
    for (; r + 4 <= R; r += 4) {
        const float* m0 = M + static_cast<size_t>(r) * C;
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
            out[r] += m0[c] * qv;
            out[r + 1] += m1[c] * qv;
            out[r + 2] += m2[c] * qv;
            out[r + 3] += m3[c] * qv;
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; r + 4 <= R; r += 4) {
        const float* m0 = M + static_cast<size_t>(r) * C;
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
            out[r] += m0[c] * qv;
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

inline size_t query_avail_ram_bytes() noexcept {
#ifdef __linux__
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[128];
        size_t avail_kb = 0;
        while (std::fgets(line, sizeof(line), f)) {
            if (std::sscanf(line, "MemAvailable: %zu kB", &avail_kb) == 1) {
                std::fclose(f);
                return avail_kb * 1024ULL;
            }
        }
        std::fclose(f);
    }
#endif
#if defined(_SC_PAGESIZE) || defined(_SC_PAGE_SIZE)
#if defined(_SC_PAGESIZE)
    const long psz = sysconf(_SC_PAGESIZE);
#else
    const long psz = sysconf(_SC_PAGE_SIZE);
#endif
    if (psz > 0) {
#if defined(_SC_AVPHYS_PAGES)
        const long avail_pages = sysconf(_SC_AVPHYS_PAGES);
        if (avail_pages > 0) return static_cast<size_t>(avail_pages) * static_cast<size_t>(psz);
#endif
#if defined(_SC_PHYS_PAGES)
        const long pages = sysconf(_SC_PHYS_PAGES);
        if (pages > 0) return static_cast<size_t>(pages) * static_cast<size_t>(psz);
#endif
    }
#endif
    return 0;
}

} // namespace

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
                std::stable_sort(perm.begin(), perm.end(),
                                 [&](uint32_t a, uint32_t b) { return nz_cnt[a] > nz_cnt[b]; });
            }
        }
        const int d_pad = (D + 63) & ~63;
        std::vector<int8_t, AlignedAlloc<int8_t, 64>> s8(N * static_cast<size_t>(d_pad), int8_t(0));
        std::vector<int32_t, AlignedAlloc<int32_t, 64>> nsq(N, 0);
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
        const int d_main = ((d_active + 63) / 64) * 64;
        if (d_main <= 0) return;

        const bool has_t = graph_->hasTombstones();
        size_t n_live = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 4096) reduction(+ : n_live)
#endif
        for (int64_t ii = 0; ii < static_cast<int64_t>(N); ++ii) {
            if (!has_t || !graph_->isTombstone(static_cast<uint32_t>(ii))) ++n_live;
        }
        if (n_live == 0) return;

        std::vector<float> lo(static_cast<size_t>(d_main), std::numeric_limits<float>::max());
        std::vector<float> hi(static_cast<size_t>(d_main), std::numeric_limits<float>::lowest());

        // Exact per-dimension min/max (0.3%/99.7% clipping regressed post-ReLU sparse datasets like inaturalist-2048).
        {
#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                std::vector<float> l_lo(static_cast<size_t>(d_active), std::numeric_limits<float>::max());
                std::vector<float> l_hi(static_cast<size_t>(d_active), std::numeric_limits<float>::lowest());
#ifdef _OPENMP
#pragma omp for schedule(static, 4096) nowait
#endif
                for (int64_t ii = 0; ii < static_cast<int64_t>(N); ++ii) {
                    const size_t i = static_cast<size_t>(ii);
                    if (has_t && graph_->isTombstone(static_cast<uint32_t>(i))) continue;
                    const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(Draw);
                    int j = 0;
#if defined(__AVX512F__)
                    for (; j + 16 <= d_active; j += 16) {
                        const __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(h + j)));
                        _mm512_storeu_ps(l_lo.data() + j, _mm512_min_ps(_mm512_loadu_ps(l_lo.data() + j), v));
                        _mm512_storeu_ps(l_hi.data() + j, _mm512_max_ps(_mm512_loadu_ps(l_hi.data() + j), v));
                    }
#elif defined(__AVX2__) && defined(__F16C__)
                    for (; j + 8 <= d_active; j += 8) {
                        const __m256 v = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h + j)));
                        _mm256_storeu_ps(l_lo.data() + j, _mm256_min_ps(_mm256_loadu_ps(l_lo.data() + j), v));
                        _mm256_storeu_ps(l_hi.data() + j, _mm256_max_ps(_mm256_loadu_ps(l_hi.data() + j), v));
                    }
#endif
                    for (; j < d_active; ++j) {
                        const float v = fp16_to_float(h[j]);
                        if (v < l_lo[j]) l_lo[j] = v;
                        if (v > l_hi[j]) l_hi[j] = v;
                    }
                }
#ifdef _OPENMP
#pragma omp critical
#endif
                {
                    for (int j = 0; j < d_active; ++j) {
                        if (l_lo[j] < lo[j]) lo[j] = l_lo[j];
                        if (l_hi[j] > hi[j]) hi[j] = l_hi[j];
                    }
                }
            }
        }

        std::vector<float> step(static_cast<size_t>(d_main), 0.0f);
        std::vector<float> inv_step(static_cast<size_t>(d_main), 0.0f);
        for (int j = 0; j < d_active; ++j) {
            const float s = std::max((hi[j] - lo[j]) / 255.0f, 1e-12f);
            step[j] = s;
            inv_step[j] = 1.0f / s;
        }
        for (int j = d_active; j < d_main; ++j) {
            lo[j] = 0.0f;
            step[j] = 0.0f;
        }

        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> codes(N * static_cast<size_t>(d_main), uint8_t(0));
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 4096)
#endif
        for (int64_t ii = 0; ii < static_cast<int64_t>(N); ++ii) {
            const size_t i = static_cast<size_t>(ii);
            if (has_t && graph_->isTombstone(static_cast<uint32_t>(i))) continue;
            const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(Draw);
            uint8_t* dst = codes.data() + i * static_cast<size_t>(d_main);
            int j = 0;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
            const __m512 vfzero = _mm512_setzero_ps();
            const __m512 vf255 = _mm512_set1_ps(255.0f);
            for (; j + 16 <= d_active; j += 16) {
                const __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(h + j)));
                __m512 scaled = _mm512_mul_ps(_mm512_sub_ps(v, _mm512_loadu_ps(lo.data() + j)),
                                              _mm512_loadu_ps(inv_step.data() + j));
                // Clamp in float before int32 conversion so clipped outliers cannot wrap to INT32_MIN.
                scaled = _mm512_min_ps(vf255, _mm512_max_ps(vfzero, scaled));
                const __m512i qi = _mm512_cvtps_epi32(scaled);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + j), _mm512_cvtusepi32_epi8(qi));
            }
#elif defined(__AVX2__) && defined(__F16C__)
            const __m256 vfzero = _mm256_setzero_ps();
            const __m256 vf255  = _mm256_set1_ps(255.0f);
            for (; j + 8 <= d_active; j += 8) {
                const __m256 v = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h + j)));
                __m256 scaled = _mm256_mul_ps(_mm256_sub_ps(v, _mm256_loadu_ps(lo.data() + j)),
                                              _mm256_loadu_ps(inv_step.data() + j));
                scaled = _mm256_min_ps(vf255, _mm256_max_ps(vfzero, scaled));
                const __m256i qi = _mm256_cvtps_epi32(scaled);
                const __m128i p16 = _mm_packus_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1));
                const __m128i p8  = _mm_packus_epi16(p16, p16);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + j), p8);
            }
#endif
            for (; j < d_active; ++j) {
                const float scaled = std::clamp((fp16_to_float(h[j]) - lo[j]) * inv_step[j], 0.0f, 255.0f);
                dst[j] = static_cast<uint8_t>(std::lround(scaled));
            }
        }

        raw_pdsq8_lo_ = std::move(lo);
        raw_pdsq8_step_ = std::move(step);
        raw_pdsq8_codes_ = std::move(codes);
        raw_pdsq8_dmain_ = d_main;
    });
}

static inline int trim_zero_u8_blocks64(const uint8_t* qu, int c_pad) {
    int c_eff = c_pad;
    while (c_eff >= 64) {
        const uint8_t* blk = qu + (c_eff - 64);
#if defined(__AVX512F__)
        const __m512i v = _mm512_loadu_si512(blk);
        if (_mm512_test_epi64_mask(v, v) != 0) break;
#elif defined(__AVX2__)
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 32));
        if (!_mm256_testz_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v0, v1))) break;
#else
        bool any = false;
        for (int i = 0; i < 64; i += 8) {
            uint64_t w;
            std::memcpy(&w, blk + i, 8);
            if (w != 0ULL) {
                any = true;
                break;
            }
        }
        if (any) break;
#endif
        c_eff -= 64;
    }
    return c_eff;
}

void ArcFlareIndex::ensureSq4uProjI8() const {
    std::call_once(*sq4u_proj_i8_once_, [this]() {
        const int R = sq4u_dim_;
        const int C = prop_.dimension;
        if (!has_sq4u_proj_ || R <= 0 || C <= 0 || sq4u_proj_mat_.size() < static_cast<size_t>(R) * C) {
            return;
        }
        if (!is_angular_ && !is_inner_product_ && !raw_flat_.empty()) ensureRawU8();
        const bool use_perm = has_raw_u8_ && (raw_u8_perm_.size() == static_cast<size_t>(C));
        const int c_pad = (C + 63) & ~63;
        sq4u_proj_cpad_ = c_pad;
        sq4u_proj_uses_u8_perm_ = use_perm;
        sq4u_proj_i8_.assign(static_cast<size_t>(R) * c_pad, int8_t(0));
        sq4u_proj_row_scale_.assign(static_cast<size_t>(R), 0.f);
        sq4u_proj_row_bias_.assign(static_cast<size_t>(R), 0.f);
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
            sq4u_proj_row_bias_[r] = sq4u_proj_row_scale_[r] * static_cast<float>(rsum);
        }
#if defined(__AVX512BW__)
        {
            const int n_tiles = R / 16;
            const int n_blks = c_pad / 64;
            if (n_tiles > 0 && n_blks > 0) {
                sq4u_proj_i8_tiled_.resize(static_cast<size_t>(n_tiles) * n_blks * 16 * 64);
                for (int t = 0; t < n_tiles; ++t) {
                    for (int cb = 0; cb < n_blks; ++cb) {
                        int8_t* dst_blk =
                            sq4u_proj_i8_tiled_.data() + (static_cast<size_t>(t) * n_blks + cb) * (16 * 64);
                        for (int ri = 0; ri < 16; ++ri) {
                            std::memcpy(dst_blk + static_cast<size_t>(ri) * 64,
                                        sq4u_proj_i8_.data() + static_cast<size_t>(t * 16 + ri) * c_pad + cb * 64, 64);
                        }
                    }
                }
            }
        }
#elif defined(__AVX2__)
        {
            const int n_tiles = R / 8;
            const int n_blks  = c_pad / 32;
            if (n_tiles > 0 && n_blks > 0) {
                sq4u_proj_i8_tiled_.resize(static_cast<size_t>(n_tiles) * n_blks * 8 * 32);
                for (int t = 0; t < n_tiles; ++t) {
                    for (int cb = 0; cb < n_blks; ++cb) {
                        int8_t* dst_blk = sq4u_proj_i8_tiled_.data() +
                            (static_cast<size_t>(t) * n_blks + cb) * (8 * 32);
                        for (int ri = 0; ri < 8; ++ri) {
                            std::memcpy(
                                dst_blk + static_cast<size_t>(ri) * 32,
                                sq4u_proj_i8_.data() + static_cast<size_t>(t * 8 + ri) * c_pad + cb * 32,
                                32);
                        }
                    }
                }
            }
        }
#endif
    });
}

#if !(defined(__AVX512VNNI__) && defined(__AVX512BW__))
[[maybe_unused]] static inline bool quantize_exact_u8_to_127(const uint8_t* __restrict__ src_u8, int c_eff, int c_pad,
                                                             uint8_t* __restrict__ dst_u8, float* out_min,
                                                             float* out_step) noexcept {
    uint8_t min_v = 255, max_v = 0;
    int c = 0;
#if defined(__AVX512BW__)
    {
        __m512i vmin = _mm512_set1_epi8(static_cast<char>(255));
        __m512i vmax = _mm512_setzero_si512();
        for (; c + 64 <= c_eff; c += 64) {
            const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src_u8 + c));
            vmin = _mm512_min_epu8(vmin, v);
            vmax = _mm512_max_epu8(vmax, v);
        }
        alignas(64) uint8_t bmin[64], bmax[64];
        _mm512_store_si512(bmin, vmin);
        _mm512_store_si512(bmax, vmax);
        for (int i = 0; i < 64; ++i) {
            if (bmin[i] < min_v) min_v = bmin[i];
            if (bmax[i] > max_v) max_v = bmax[i];
        }
    }
#elif defined(__AVX2__)
    {
        __m256i vmin = _mm256_set1_epi8(static_cast<char>(255));
        __m256i vmax = _mm256_setzero_si256();
        for (; c + 32 <= c_eff; c += 32) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_u8 + c));
            vmin = _mm256_min_epu8(vmin, v);
            vmax = _mm256_max_epu8(vmax, v);
        }
        alignas(32) uint8_t bmin[32], bmax[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(bmin), vmin);
        _mm256_store_si256(reinterpret_cast<__m256i*>(bmax), vmax);
        for (int i = 0; i < 32; ++i) {
            if (bmin[i] < min_v) min_v = bmin[i];
            if (bmax[i] > max_v) max_v = bmax[i];
        }
    }
#endif
    for (; c < c_eff; ++c) {
        const uint8_t v = src_u8[c];
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    if (max_v <= 127 && c_eff > 0) {
        if (dst_u8 != src_u8) std::memcpy(dst_u8, src_u8, static_cast<size_t>(c_eff));
        if (c_pad > c_eff) std::memset(dst_u8 + c_eff, 0, static_cast<size_t>(c_pad - c_eff));
        *out_min = 0.0f;
        *out_step = 1.0f;
        return true;
    }
    if (c_eff < c_pad) min_v = 0;
    const float fmin = static_cast<float>(min_v);
    const float span = static_cast<float>(max_v) - fmin;
    if (!(span > 0.0f)) {
        *out_min = fmin;
        *out_step = 0.0f;
        return false;
    }
    const float step = span / 127.0f;
    const float inv_step = 127.0f / span;
    *out_min = fmin;
    *out_step = step;
    int i = 0;
#if defined(__AVX512BW__)
    {
        const __m512 vfmin = _mm512_set1_ps(fmin);
        const __m512 vinv = _mm512_set1_ps(inv_step);
        const __m512i vzero = _mm512_setzero_si512();
        const __m512i v127 = _mm512_set1_epi32(127);
        for (; i + 16 <= c_eff; i += 16) {
            const __m512 vf =
                _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_u8 + i))));
            const __m512i q = _mm512_min_epi32(
                v127, _mm512_max_epi32(vzero, _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_sub_ps(vf, vfmin), vinv))));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_u8 + i), _mm512_cvtepi32_epi8(q));
        }
    }
#elif defined(__AVX2__)
    {
        const __m256 vfmin = _mm256_set1_ps(fmin);
        const __m256 vinv = _mm256_set1_ps(inv_step);
        const __m256i vzero = _mm256_setzero_si256();
        const __m256i v127 = _mm256_set1_epi32(127);
        for (; i + 8 <= c_eff; i += 8) {
            const __m256 vf =
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src_u8 + i))));
            const __m256i q = _mm256_min_epi32(
                v127, _mm256_max_epi32(vzero, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(vf, vfmin), vinv))));
            const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_u8 + i), _mm_packus_epi16(p16, p16));
        }
    }
#endif
    for (; i < c_eff; ++i) {
        long q = std::lround((static_cast<float>(src_u8[i]) - fmin) * inv_step);
        if (q < 0) q = 0;
        if (q > 127) q = 127;
        dst_u8[i] = static_cast<uint8_t>(q);
    }
    if (c_pad > c_eff) std::memset(dst_u8 + c_eff, 0, static_cast<size_t>(c_pad - c_eff));
    return true;
}
#endif

#if !(defined(__AVX512VNNI__) && defined(__AVX512BW__)) && !defined(__AVXVNNI__) && defined(__AVX2__)
inline void downshift_u8_by1_pad(const uint8_t* src, uint8_t* dst, int eff, int c_pad) noexcept {
    const __m256i m7f = _mm256_set1_epi8(0x7F);
    int ci = 0;
    for (; ci + 32 <= eff; ci += 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + ci));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ci), _mm256_and_si256(_mm256_srli_epi16(v, 1), m7f));
    }
    for (; ci < eff; ++ci) dst[ci] = src[ci] >> 1;
    if (c_pad > eff) std::memset(dst + eff, 0, static_cast<size_t>(c_pad - eff));
}
#endif

inline bool sq4u_has_extreme_outlier(const float* q, int C) noexcept {
    if (C <= 0) return false;
    float q_max = 0.f;
    float q_l1 = 0.f;
    int c = 0;
#if defined(__AVX512F__)
    __m512 vmax = _mm512_setzero_ps();
    __m512 vsum = _mm512_setzero_ps();
    for (; c + 16 <= C; c += 16) {
        const __m512 a = _mm512_abs_ps(_mm512_loadu_ps(q + c));
        vmax = _mm512_max_ps(vmax, a);
        vsum = _mm512_add_ps(vsum, a);
    }
    q_max = _mm512_reduce_max_ps(vmax);
    q_l1 = _mm512_reduce_add_ps(vsum);
#elif defined(__AVX2__)
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 vmax = _mm256_setzero_ps();
    __m256 vsum = _mm256_setzero_ps();
    for (; c + 8 <= C; c += 8) {
        const __m256 a = _mm256_and_ps(_mm256_loadu_ps(q + c), vabs);
        vmax = _mm256_max_ps(vmax, a);
        vsum = _mm256_add_ps(vsum, a);
    }
    q_max = hmax_ps_avx2(vmax);
    q_l1 = hsum_ps_avx2(vsum);
#endif
    for (; c < C; ++c) {
        const float a = std::fabs(q[c]);
        if (a > q_max) q_max = a;
        q_l1 += a;
    }
    return q_l1 > 0.f && (q_max * static_cast<float>(C) > 32.0f * q_l1);
}

void ArcFlareIndex::sq4uProjectQuery(const float* q_in, float* out, [[maybe_unused]] const uint8_t* q_u8_exact,
                                     [[maybe_unused]] int q_u8_dpad_eff) const {
    const int R = sq4u_dim_;
    const int C = prop_.dimension;
    if (has_sq4u_proj_ && R > 0 && C > 0) {
        ensureSq4uProjI8();
        const int c_pad = sq4u_proj_cpad_;
        if (c_pad >= C && !sq4u_proj_i8_.empty()) {
            StackOrHeapBuf<uint8_t, 2048, 64> buf_qu(static_cast<size_t>(c_pad));
            const uint8_t* qu = nullptr;
            float q_min = 0.f, q_step = 0.f;
            bool nonconst = false;
            int c_eff = c_pad;
            if (q_u8_exact != nullptr && raw_u8_dpad_ >= c_pad &&
                (!sq4u_proj_uses_u8_perm_ || raw_u8_perm_.size() == static_cast<size_t>(C))) {
                const int eff = (q_u8_dpad_eff >= 0 && q_u8_dpad_eff <= c_pad) ? q_u8_dpad_eff : c_pad;
#if (defined(__AVX512VNNI__) && defined(__AVX512BW__)) || defined(__AVXVNNI__)
                qu = q_u8_exact;
                q_min = 0.f;
                q_step = 1.f;
                nonconst = true;
                c_eff = eff;
#elif defined(__AVX2__)
                downshift_u8_by1_pad(q_u8_exact, buf_qu.data(), eff, c_pad);
                qu = buf_qu.data();
                q_min = 0.f;
                q_step = 2.f;
                nonconst = (eff > 0);
                c_eff = nonconst ? eff : 0;
#else
                nonconst = quantize_exact_u8_to_127(q_u8_exact, eff, c_pad, buf_qu.data(), &q_min, &q_step);
                qu = buf_qu.data();
                c_eff = nonconst ? eff : 0;
#endif
            } else {
                const float* q_src = q_in;
                StackOrHeapBuf<float, 4096, 64> buf_qperm(
                    (sq4u_proj_uses_u8_perm_ && raw_u8_perm_.size() == static_cast<size_t>(C)) ? static_cast<size_t>(C)
                                                                                               : 0);
                if (buf_qperm.size() > 0) {
                    float* qp = buf_qperm.data();
                    for (int c = 0; c < C; ++c) qp[c] = q_in[raw_u8_perm_[static_cast<size_t>(c)]];
                    q_src = qp;
                }
                if (sq4u_has_extreme_outlier(q_src, C)) {
                    sq4u_project_fp32_row4(sq4u_proj_mat_.data(), R, C, q_in, out);
                    return;
                }
                nonconst = sq4u_quantize_u8_127(q_src, C, c_pad, buf_qu.data(), &q_min, &q_step);
                qu = buf_qu.data();
                if (nonconst) c_eff = trim_zero_u8_blocks64(qu, c_pad);
            }
            const int8_t* Mi = sq4u_proj_i8_.data();
            const float* rscale = sq4u_proj_row_scale_.data();
            const float* rbias = sq4u_proj_row_bias_.data();
            if (!nonconst || c_eff == 0) {
                for (int r = 0; r < R; ++r) out[r] = q_min * rbias[r];
                return;
            }
            int r = 0;
#if defined(__AVX512BW__)
            if (!sq4u_proj_i8_tiled_.empty() && R >= 16) {
                const int n_full = c_eff / 64;
                const int tail_rem = c_eff - n_full * 64;
                const int tail_off = n_full * 64;
                uint16_t nz_stack[64];
                std::vector<uint16_t> nz_heap;
                uint16_t* nz_cb = nz_stack;
                if (n_full > 64) {
                    nz_heap.resize(static_cast<size_t>(n_full));
                    nz_cb = nz_heap.data();
                }
                int n_nz = 0;
                for (int cb = 0; cb < n_full; ++cb) {
                    const __m512i vu = _mm512_loadu_si512(reinterpret_cast<const void*>(qu + cb * 64));
                    if (_mm512_test_epi8_mask(vu, vu) != 0) nz_cb[n_nz++] = static_cast<uint16_t>(cb);
                }
                if (n_nz == 0 && tail_rem == 0) {
                    for (int ri = 0; ri < R; ++ri) out[ri] = q_min * rbias[ri];
                    return;
                }
                const int n_tiles = R / 16;
                const int n_blks = c_pad / 64;
                const __m512 vqmin16 = _mm512_set1_ps(q_min);
                const __m512 vqstep16 = _mm512_set1_ps(q_step);
#if !defined(__AVX512VNNI__)
                const __m512i ones5 = _mm512_set1_epi16(1);
#endif
                for (int t = 0; t < n_tiles; ++t, r += 16) {
                    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512(), a2 = _mm512_setzero_si512(),
                            a3 = _mm512_setzero_si512(), a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512(),
                            a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512(), a8 = _mm512_setzero_si512(),
                            a9 = _mm512_setzero_si512(), a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512(),
                            a12 = _mm512_setzero_si512(), a13 = _mm512_setzero_si512(), a14 = _mm512_setzero_si512(),
                            a15 = _mm512_setzero_si512();
                    const int8_t* tile_base = sq4u_proj_i8_tiled_.data() + static_cast<size_t>(t) * n_blks * (16 * 64);
                    for (int bi = 0; bi < n_nz; ++bi) {
                        const int cb = nz_cb[bi];
                        const __m512i vu = _mm512_loadu_si512(reinterpret_cast<const void*>(qu + cb * 64));
                        const int8_t* wp = tile_base + static_cast<size_t>(cb) * (16 * 64);
                        auto acc16 = [&](__m512i& acc, int ri) __attribute__((always_inline)) {
                            const __m512i ws = _mm512_load_si512(reinterpret_cast<const void*>(wp + ri * 64));
#if defined(__AVX512VNNI__)
                            acc = _mm512_dpbusd_epi32(acc, vu, ws);
#else
                            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(vu, ws), ones5));
#endif
                        };
                        acc16(a0, 0);
                        acc16(a1, 1);
                        acc16(a2, 2);
                        acc16(a3, 3);
                        acc16(a4, 4);
                        acc16(a5, 5);
                        acc16(a6, 6);
                        acc16(a7, 7);
                        acc16(a8, 8);
                        acc16(a9, 9);
                        acc16(a10, 10);
                        acc16(a11, 11);
                        acc16(a12, 12);
                        acc16(a13, 13);
                        acc16(a14, 14);
                        acc16(a15, 15);
                    }
                    __m512i d16 = _mm512_castsi128_si512(hsum4_i32_avx512_vec(a0, a1, a2, a3));
                    d16 = _mm512_inserti32x4(d16, hsum4_i32_avx512_vec(a4, a5, a6, a7), 1);
                    d16 = _mm512_inserti32x4(d16, hsum4_i32_avx512_vec(a8, a9, a10, a11), 2);
                    d16 = _mm512_inserti32x4(d16, hsum4_i32_avx512_vec(a12, a13, a14, a15), 3);
                    if (tail_rem > 0) [[unlikely]] {
                        alignas(64) int32_t td[16];
                        for (int ri = 0; ri < 16; ++ri) {
                            td[ri] = sq4u_dot1_u8_i8(qu + tail_off, Mi + static_cast<size_t>(r + ri) * c_pad + tail_off,
                                                     tail_rem);
                        }
                        d16 = _mm512_add_epi32(d16, _mm512_load_si512(td));
                    }
                    const __m512 vdots = _mm512_cvtepi32_ps(d16);
                    const __m512 vbase = _mm512_mul_ps(vqmin16, _mm512_loadu_ps(rbias + r));
                    const __m512 vrs = _mm512_mul_ps(vqstep16, _mm512_loadu_ps(rscale + r));
                    _mm512_storeu_ps(out + r, _mm512_fmadd_ps(vrs, vdots, vbase));
                }
            }
#elif defined(__AVX2__)
            if (!sq4u_proj_i8_tiled_.empty() && R >= 8) {
                const int n_full = c_eff / 32;
                const int tail_rem = c_eff - n_full * 32;
                const int tail_off = n_full * 32;
                uint16_t nz_stack[128];
                std::vector<uint16_t> nz_heap;
                uint16_t* nz_cb = nz_stack;
                if (n_full > 128) {
                    nz_heap.resize(static_cast<size_t>(n_full));
                    nz_cb = nz_heap.data();
                }
                int n_nz = 0;
                for (int cb = 0; cb < n_full; ++cb) {
                    const __m256i vu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qu + cb * 32));
                    if (!_mm256_testz_si256(vu, vu)) nz_cb[n_nz++] = static_cast<uint16_t>(cb);
                }
                if (n_nz == 0 && tail_rem == 0) {
                    for (int ri = 0; ri < R; ++ri) out[ri] = q_min * rbias[ri];
                    return;
                }
                const int n_tiles = R / 8;
                const int n_blks = c_pad / 32;
                const __m256 vqmin8 = _mm256_set1_ps(q_min);
                const __m256 vqstep8 = _mm256_set1_ps(q_step);
                const __m256i ones = _mm256_set1_epi16(1);
                for (int t = 0; t < n_tiles; ++t, r += 8) {
                    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(),
                            a3 = _mm256_setzero_si256(), a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256(),
                            a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
                    const int8_t* tile_base = sq4u_proj_i8_tiled_.data() + static_cast<size_t>(t) * n_blks * (8 * 32);
                    for (int bi = 0; bi < n_nz; ++bi) {
                        const int cb = nz_cb[bi];
                        const __m256i vu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qu + cb * 32));
                        const int8_t* wp = tile_base + static_cast<size_t>(cb) * (8 * 32);
                        auto acc8 = [&](__m256i& acc, int ri) __attribute__((always_inline)) {
                            const __m256i ws = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + ri * 32));
                            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(vu, ws), ones));
                        };
                        acc8(a0, 0);
                        acc8(a1, 1);
                        acc8(a2, 2);
                        acc8(a3, 3);
                        acc8(a4, 4);
                        acc8(a5, 5);
                        acc8(a6, 6);
                        acc8(a7, 7);
                    }
                    alignas(32) int32_t dots[8];
                    hsum4_i32_avx2(a0, a1, a2, a3, dots);
                    hsum4_i32_avx2(a4, a5, a6, a7, dots + 4);
                    if (tail_rem > 0) [[unlikely]] {
                        for (int ri = 0; ri < 8; ++ri) {
                            dots[ri] += sq4u_dot1_u8_i8(qu + tail_off,
                                                        Mi + static_cast<size_t>(r + ri) * c_pad + tail_off, tail_rem);
                        }
                    }
                    const __m256 vdots = _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dots)));
                    const __m256 vbase = _mm256_mul_ps(vqmin8, _mm256_loadu_ps(rbias + r));
                    const __m256 vrs = _mm256_mul_ps(vqstep8, _mm256_loadu_ps(rscale + r));
                    _mm256_storeu_ps(out + r, af_fmadd256(vrs, vdots, vbase));
                }
            }
#endif
#if defined(__AVX2__)
            const __m256 vqmin8 = _mm256_set1_ps(q_min);
            const __m256 vqstep8 = _mm256_set1_ps(q_step);
#endif
            for (; r + 8 <= R; r += 8) {
                const int8_t* s8[8] = {
                    Mi + static_cast<size_t>(r) * c_pad,     Mi + static_cast<size_t>(r + 1) * c_pad,
                    Mi + static_cast<size_t>(r + 2) * c_pad, Mi + static_cast<size_t>(r + 3) * c_pad,
                    Mi + static_cast<size_t>(r + 4) * c_pad, Mi + static_cast<size_t>(r + 5) * c_pad,
                    Mi + static_cast<size_t>(r + 6) * c_pad, Mi + static_cast<size_t>(r + 7) * c_pad};
                int32_t dots[8];
                sq4u_dot8_u8_i8(qu, s8, c_eff, dots);
#if defined(__AVX2__)
                const __m256 vdots = _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dots)));
                const __m256 vbase = _mm256_mul_ps(vqmin8, _mm256_loadu_ps(rbias + r));
                const __m256 vrs = _mm256_mul_ps(vqstep8, _mm256_loadu_ps(rscale + r));
                _mm256_storeu_ps(out + r, af_fmadd256(vrs, vdots, vbase));
#else
                for (int k = 0; k < 8; ++k) {
                    const int rk = r + k;
                    out[rk] = q_min * rbias[rk] + (rscale[rk] * q_step) * static_cast<float>(dots[k]);
                }
#endif
            }
            return;
        }
    }
    sq4u_project_fp32_row4(sq4u_proj_mat_.data(), R, C, q_in, out);
}

void ArcFlareIndex::sq4uProjectQueryBatch(const float* q_batch, int B, int qdim, float* out_batch,
                                          [[maybe_unused]] uint8_t* out_qu8, uint8_t* out_qu8_ok,
                                          [[maybe_unused]] int32_t* out_qu8_nsq,
                                          [[maybe_unused]] int32_t* out_qu8_sum128,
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
            const float* rbias = sq4u_proj_row_bias_.data();
            const bool use_perm = sq4u_proj_uses_u8_perm_ && (raw_u8_perm_.size() == static_cast<size_t>(C));
            constexpr int kMaxChunk = 16;
            alignas(64) uint8_t stack_qu[kMaxChunk * 1024];
            std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> heap_qu;
            float stack_qperm[4096];
            std::vector<float> heap_qperm;
            for (int b0 = 0; b0 < B; b0 += kMaxChunk) {
                const int nb = std::min(kMaxChunk, B - b0);
                uint8_t* qu_base = stack_qu;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (out_qu8) {
                    qu_base = out_qu8 + static_cast<size_t>(b0) * c_pad;
                } else if (nb * c_pad > kMaxChunk * 1024) {
                    heap_qu.resize(static_cast<size_t>(nb) * c_pad);
                    qu_base = heap_qu.data();
                }
#else
                if (nb * c_pad > kMaxChunk * 1024) {
                    heap_qu.resize(static_cast<size_t>(nb) * c_pad);
                    qu_base = heap_qu.data();
                }
#endif
                float q_mins[kMaxChunk];
                float q_steps[kMaxChunk];
                uint8_t nonconst[kMaxChunk];
                uint8_t outlier_fp32[kMaxChunk] = {};
                int dpad_eff[kMaxChunk];
                for (int b = 0; b < nb; ++b) {
                    const float* qb = q_batch + static_cast<size_t>(b0 + b) * qdim;
                    uint8_t* qu_dst = qu_base + static_cast<size_t>(b) * c_pad;
                    bool used_exact_u8 = false;
                    dpad_eff[b] = c_pad;
                    if (out_qu8_ok) out_qu8_ok[b0 + b] = 0;
                    if (has_raw_u8_ && raw_u8_dpad_ >= c_pad && (!sq4u_proj_uses_u8_perm_ || use_perm)) {
                        int32_t nsq_u8 = 0, sum128_u8 = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                        if (try_quantize_query_u8_exact_perm(qb, C, c_pad, use_perm ? raw_u8_perm_.data() : nullptr,
                                                             qu_dst, &nsq_u8, &sum128_u8, &dpad_eff[b])) {
                            q_mins[b] = 0.f;
                            q_steps[b] = 1.f;
                            nonconst[b] = 1;
                            used_exact_u8 = true;
                            if (out_qu8) {
                                if (out_qu8_ok) out_qu8_ok[b0 + b] = 1;
                                if (out_qu8_nsq) out_qu8_nsq[b0 + b] = nsq_u8;
                                if (out_qu8_sum128) out_qu8_sum128[b0 + b] = sum128_u8;
                                if (out_qu8_dpad_eff) out_qu8_dpad_eff[b0 + b] = dpad_eff[b];
                            }
                        }
#else
                        alignas(64) uint8_t stack_exact[2048];
                        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> heap_exact;
                        uint8_t* exact_dst = out_qu8 ? (out_qu8 + static_cast<size_t>(b0 + b) * c_pad) : stack_exact;
                        if (!out_qu8 && c_pad > 2048) {
                            heap_exact.resize(static_cast<size_t>(c_pad));
                            exact_dst = heap_exact.data();
                        }
                        if (try_quantize_query_u8_exact_perm(qb, C, c_pad, use_perm ? raw_u8_perm_.data() : nullptr,
                                                             exact_dst, &nsq_u8, &sum128_u8, &dpad_eff[b])) {
                            if (out_qu8) {
                                if (out_qu8_ok) out_qu8_ok[b0 + b] = 1;
                                if (out_qu8_nsq) out_qu8_nsq[b0 + b] = nsq_u8;
                                if (out_qu8_sum128) out_qu8_sum128[b0 + b] = sum128_u8;
                                if (out_qu8_dpad_eff) out_qu8_dpad_eff[b0 + b] = dpad_eff[b];
                            }
#if defined(__AVX2__)
                            downshift_u8_by1_pad(exact_dst, qu_dst, dpad_eff[b], c_pad);
                            q_mins[b] = 0.f;
                            q_steps[b] = 2.f;
                            nonconst[b] = (dpad_eff[b] > 0) ? 1 : 0;
#else
                            nonconst[b] =
                                quantize_exact_u8_to_127(exact_dst, dpad_eff[b], c_pad, qu_dst, &q_mins[b], &q_steps[b])
                                    ? 1
                                    : 0;
#endif
                            if (!nonconst[b]) dpad_eff[b] = 0;
                            used_exact_u8 = true;
                        }
#endif
                    }
                    if (!used_exact_u8) {
                        const float* q_src = qb;
                        if (use_perm) {
                            float* qp = stack_qperm;
                            if (C > 4096) {
                                heap_qperm.resize(static_cast<size_t>(C));
                                qp = heap_qperm.data();
                            }
                            for (int c = 0; c < C; ++c) qp[c] = qb[raw_u8_perm_[static_cast<size_t>(c)]];
                            q_src = qp;
                        }
                        if (sq4u_has_extreme_outlier(q_src, C)) {
                            outlier_fp32[b] = 1;
                            nonconst[b] = 0;
                            q_mins[b] = 0.f;
                            q_steps[b] = 0.f;
                            dpad_eff[b] = 0;
                            std::memset(qu_dst, 0, static_cast<size_t>(c_pad));
                            continue;
                        }
                        nonconst[b] = sq4u_quantize_u8_127(q_src, C, c_pad, qu_dst, &q_mins[b], &q_steps[b]) ? 1 : 0;
                        dpad_eff[b] = nonconst[b] ? trim_zero_u8_blocks64(qu_dst, c_pad) : 0;
                        if (is_angular_ && nonconst[b]) {
                            float norm_sq = 0.0f;
                            int j = 0;
#if defined(__AVX512F__)
                            __m512 vn = _mm512_setzero_ps();
                            for (; j + 16 <= C; j += 16) {
                                const __m512 v = _mm512_loadu_ps(qb + j);
                                vn = _mm512_fmadd_ps(v, v, vn);
                            }
                            norm_sq = _mm512_reduce_add_ps(vn);
#elif defined(__AVX2__)
                            __m256 vn = _mm256_setzero_ps();
                            for (; j + 8 <= C; j += 8) {
                                const __m256 v = _mm256_loadu_ps(qb + j);
#if defined(__FMA__)
                                vn = _mm256_fmadd_ps(v, v, vn);
#else
                                vn = _mm256_add_ps(_mm256_mul_ps(v, v), vn);
#endif
                            }
                            const __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(vn), _mm256_extractf128_ps(vn, 1));
                            const __m128 s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
                            norm_sq = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
#endif
                            for (; j < C; ++j) norm_sq += qb[j] * qb[j];
                            if (norm_sq > kQueryNormSqMin) {
                                const float inv = 1.0f / std::sqrt(norm_sq);
                                q_mins[b] *= inv;
                                q_steps[b] *= inv;
                            }
                        }
                    }
                }
                int r = 0;
                for (; r + 4 <= R; r += 4) {
                    const int8_t* s4[4] = {Mi + static_cast<size_t>(r) * c_pad, Mi + static_cast<size_t>(r + 1) * c_pad,
                                           Mi + static_cast<size_t>(r + 2) * c_pad,
                                           Mi + static_cast<size_t>(r + 3) * c_pad};
                    int b = 0;
                    for (; b + 4 <= nb; b += 4) {
                        const uint8_t* u4[4] = {
                            qu_base + static_cast<size_t>(b) * c_pad, qu_base + static_cast<size_t>(b + 1) * c_pad,
                            qu_base + static_cast<size_t>(b + 2) * c_pad, qu_base + static_cast<size_t>(b + 3) * c_pad};
                        const int c_eff4 = std::max(std::max(dpad_eff[b], dpad_eff[b + 1]),
                                                    std::max(dpad_eff[b + 2], dpad_eff[b + 3]));
                        int32_t dots4x4[4][4];
                        if (c_eff4 > 0) {
                            sq4u_dot4x4_u8_i8(u4, s4, c_eff4, dots4x4);
                        } else {
                            for (int rk = 0; rk < 4; ++rk)
                                for (int k = 0; k < 4; ++k) dots4x4[rk][k] = 0;
                        }
#if defined(__AVX2__)
                        __m128 c0 = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dots4x4[0])));
                        __m128 c1 = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dots4x4[1])));
                        __m128 c2 = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dots4x4[2])));
                        __m128 c3 = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dots4x4[3])));
                        _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
                        const __m128 cols[4] = {c0, c1, c2, c3};
                        const __m128 vrbias = _mm_loadu_ps(rbias + r);
                        const __m128 vrscale = _mm_loadu_ps(rscale + r);
                        for (int k = 0; k < 4; ++k) {
                            const int bk = b + k;
                            const __m128 vbase = _mm_mul_ps(_mm_set1_ps(q_mins[bk]), vrbias);
                            float* dst_q = out_batch + static_cast<size_t>(b0 + bk) * R + r;
                            if (nonconst[bk]) {
                                const __m128 vqs = _mm_mul_ps(vrscale, _mm_set1_ps(q_steps[bk]));
                                _mm_storeu_ps(dst_q, af_fmadd128(vqs, cols[k], vbase));
                            } else {
                                _mm_storeu_ps(dst_q, vbase);
                            }
                        }
#else
                        for (int k = 0; k < 4; ++k) {
                            const int bk = b + k;
                            const uint8_t nc = nonconst[bk];
                            const float qmin_bk = q_mins[bk];
                            const float qstep_bk = q_steps[bk];
                            float* dst_q = out_batch + static_cast<size_t>(b0 + bk) * R + r;
                            if (nc) {
                                for (int rk = 0; rk < 4; ++rk) {
                                    const int rr = r + rk;
                                    dst_q[rk] = qmin_bk * rbias[rr] +
                                                (rscale[rr] * qstep_bk) * static_cast<float>(dots4x4[rk][k]);
                                }
                            } else {
                                for (int rk = 0; rk < 4; ++rk) dst_q[rk] = qmin_bk * rbias[r + rk];
                            }
                        }
#endif
                    }
                    for (; b < nb; ++b) {
                        const float qmin_b = q_mins[b];
                        const float qstep_b = q_steps[b];
                        float* dst_q = out_batch + static_cast<size_t>(b0 + b) * R + r;
                        if (!nonconst[b] || dpad_eff[b] == 0) {
                            for (int rk = 0; rk < 4; ++rk) dst_q[rk] = qmin_b * rbias[r + rk];
                        } else {
                            int32_t dots[4];
                            sq4u_dot4_u8_i8(qu_base + static_cast<size_t>(b) * c_pad, s4[0], s4[1], s4[2], s4[3],
                                            dpad_eff[b], dots);
#if defined(__AVX2__)
                            const __m128 vdots =
                                _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dots)));
                            const __m128 vbase = _mm_mul_ps(_mm_set1_ps(qmin_b), _mm_loadu_ps(rbias + r));
                            const __m128 vrs = _mm_mul_ps(_mm_set1_ps(qstep_b), _mm_loadu_ps(rscale + r));
                            _mm_storeu_ps(dst_q, af_fmadd128(vrs, vdots, vbase));
#else
                            for (int rk = 0; rk < 4; ++rk) {
                                const int rr = r + rk;
                                dst_q[rk] = qmin_b * rbias[rr] + (rscale[rr] * qstep_b) * static_cast<float>(dots[rk]);
                            }
#endif
                        }
                    }
                }
                for (int b = 0; b < nb; ++b) {
                    if (!outlier_fp32[b]) continue;
                    const float* qb = q_batch + static_cast<size_t>(b0 + b) * qdim;
                    float* dst_q = out_batch + static_cast<size_t>(b0 + b) * R;
                    if (is_angular_) {
                        StackOrHeapBuf<float, 4096, 64> q_norm_tmp(static_cast<size_t>(C));
                        normalize_and_pad_query(qb, std::min(qdim, C), C, static_cast<size_t>(C), true,
                                                q_norm_tmp.data());
                        sq4u_project_fp32_row4(sq4u_proj_mat_.data(), R, C, q_norm_tmp.data(), dst_q);
                    } else {
                        sq4u_project_fp32_row4(sq4u_proj_mat_.data(), R, C, qb, dst_q);
                    }
                }
            }
            return;
        }
    }
    if (out_qu8_ok) std::memset(out_qu8_ok, 0, static_cast<size_t>(B));
    std::vector<float> q_norm_tmp;
    if (is_angular_) q_norm_tmp.resize(static_cast<size_t>(C));
    for (int b = 0; b < B; ++b) {
        const float* qb = q_batch + static_cast<size_t>(b) * qdim;
        if (is_angular_) {
            normalize_and_pad_query(qb, std::min(qdim, C), C, static_cast<size_t>(C), true, q_norm_tmp.data());
            qb = q_norm_tmp.data();
        }
        sq4uProjectQuery(qb, out_batch + static_cast<size_t>(b) * R);
    }
}

void ArcFlareIndex::ensureUpperSq4uCodes() const {
    if (!hasSQ4U() || !hasHnswUpper() || !graph_ || upper_has_tombstones_) return;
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
    if (raw_pdsq8_codes_.empty() || raw_pdsq8_dmain_ <= 0 || !hasHnswUpper() || !graph_ || upper_has_tombstones_)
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
                        raw_pdsq8_codes_.data() + static_cast<size_t>(u2g[u]) * dmain, dmain);
        }
    });
}

void ArcFlareIndex::ensureSq4uNbrBlocks() const {
    std::call_once(*sq4u_nbr_once_, [this]() {
        const char* env_cap = std::getenv("ARCFLARE_COLOC_RAM_CAP_GB");
        const bool explicit_cap = (coloc_ram_cap_bytes_ > 0) || (env_cap != nullptr);
        if (!hasSQ4U() || sq4u_stride_ <= 0 || sq4u_stride_ > (explicit_cap ? 128 : 64) || !graph_) return;
        if (graph_->hasAnyOverflow() || graph_->hasTombstones()) return;
        const size_t n_edges = graph_->edgeCount();
        if (n_edges == 0) return;

        auto coloc_ram_cap = [&](size_t hard_cap) -> size_t {
            size_t cap = hard_cap;
            bool env_override = false;
            if (env_cap) {
                char* end = nullptr;
                const double gb = std::strtod(env_cap, &end);
                if (end != env_cap && std::isfinite(gb) && gb >= 0.0) {
                    if (gb == 0.0) return 0;
                    const double clamped_gb = std::min(gb, 1024.0);
                    cap = static_cast<size_t>(clamped_gb * static_cast<double>(1ULL << 30));
                    env_override = true;
                }
            }
            const size_t avail = query_avail_ram_bytes();
            if (avail > 0) {
                const size_t safe_cap = env_override ? (avail / 2) : (avail / 4);
                cap = std::min(cap, safe_cap);
            }
            return cap;
        };

        const size_t n_nodes = graph_->size();
        const uint32_t* eids = graph_->edgeIdsData();
        const size_t stride = static_cast<size_t>(sq4u_stride_);

        // Default co-located SQ4U neighbor blocks only for stride <= 64. For stride == 128,
        // 2 cache lines per neighbor stream visited edges from multi-GB DRAM, causing >2x 32T
        // batch BW regression and 5-13% 1T regression vs compact sq4u_rec_ + kMultiPop; opt in
        // explicitly via coloc_ram_cap_bytes or ARCFLARE_COLOC_RAM_CAP_GB.
        const bool tiny_l3_skip = (sq4u_rec_.size() <= (8ULL << 20) && n_edges * stride > (8ULL << 20));
        const size_t default_cap = (sq4u_stride_ == 128) ? (6ULL << 30) : (12ULL << 30);
        const size_t max_bytes =
            (coloc_ram_cap_bytes_ > 0) ? coloc_ram_cap(coloc_ram_cap_bytes_) : coloc_ram_cap(default_cap);
        if (!tiny_l3_skip && n_edges <= max_bytes / stride) {
            sq4u_nbr_blocks_.resize(n_edges * stride);
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 4096)
#endif
            for (size_t e = 0; e < n_edges; ++e) {
                if (e + 4 < n_edges) {
                    const uint32_t u_pf = eids[e + 4];
                    if (u_pf < n_nodes) __builtin_prefetch(sq4uAt(u_pf), 0, 1);
                }
                const uint32_t u = eids[e];
                uint8_t* dst = sq4u_nbr_blocks_.data() + e * stride;
                if (u < n_nodes) {
                    std::memcpy(dst, sq4uAt(u), stride);
                } else {
                    std::memset(dst, 0, stride);
                }
            }
        }
    });
}

void ArcFlareIndex::buildUint7() {
    if (!graph_) {
        has_uint7_ = false;
        return;
    }
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    const int D = prop_.dimension;
    const size_t N = graph_->size();
    if (D <= 0 || N == 0 || raw_flat_.size() < N * static_cast<size_t>(D)) {
        has_uint7_ = false;
        uint7_stride_ = 0;
        freeVecMem(uint7_codes_);
        freeVecMem(uint7_min_);
        freeVecMem(uint7_scale_);
        freeVecMem(uint7_inv_scale_);
        return;
    }

    const int stride = u7::stride_for(D);
    std::vector<float> lo(static_cast<size_t>(D), std::numeric_limits<float>::max());
    std::vector<float> hi(static_cast<size_t>(D), std::numeric_limits<float>::lowest());
    const bool has_t = graph_->hasTombstones();
    size_t n_live = 0;

#ifdef _OPENMP
#pragma omp parallel reduction(+ : n_live)
#endif
    {
        std::vector<float> l_lo(static_cast<size_t>(D), std::numeric_limits<float>::max());
        std::vector<float> l_hi(static_cast<size_t>(D), std::numeric_limits<float>::lowest());
#ifdef _OPENMP
#pragma omp for schedule(static, 4096) nowait
#endif
        for (int64_t ii = 0; ii < static_cast<int64_t>(N); ++ii) {
            const size_t i = static_cast<size_t>(ii);
            if (has_t && graph_->isTombstone(static_cast<uint32_t>(i))) continue;
            const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(D);
            int j = 0;
#if defined(__AVX512F__)
            for (; j + 16 <= D; j += 16) {
                const __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(h + j)));
                _mm512_storeu_ps(l_lo.data() + j, _mm512_min_ps(_mm512_loadu_ps(l_lo.data() + j), v));
                _mm512_storeu_ps(l_hi.data() + j, _mm512_max_ps(_mm512_loadu_ps(l_hi.data() + j), v));
            }
#elif defined(__AVX2__) && defined(__F16C__)
            for (; j + 8 <= D; j += 8) {
                const __m256 v = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h + j)));
                _mm256_storeu_ps(l_lo.data() + j, _mm256_min_ps(_mm256_loadu_ps(l_lo.data() + j), v));
                _mm256_storeu_ps(l_hi.data() + j, _mm256_max_ps(_mm256_loadu_ps(l_hi.data() + j), v));
            }
#endif
            for (; j < D; ++j) {
                const float v = fp16_to_float(h[j]);
                if (v < l_lo[j]) l_lo[j] = v;
                if (v > l_hi[j]) l_hi[j] = v;
            }
            ++n_live;
        }
#ifdef _OPENMP
#pragma omp critical
#endif
        {
            for (int j = 0; j < D; ++j) {
                if (l_lo[j] < lo[j]) lo[j] = l_lo[j];
                if (l_hi[j] > hi[j]) hi[j] = l_hi[j];
            }
        }
    }

    if (n_live == 0) {
        has_uint7_ = false;
        return;
    }

    std::vector<float> scale(static_cast<size_t>(D), 0.0f);
    std::vector<float> inv_scale(static_cast<size_t>(D), 0.0f);
    for (int j = 0; j < D; ++j) {
        const float span = hi[j] - lo[j];
        if (span > 0.0f) {
            scale[j] = span / 127.0f;
            inv_scale[j] = 127.0f / span;
        }
    }

    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> codes(N * static_cast<size_t>(stride), uint8_t(0));
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<float> fbuf(static_cast<size_t>(D));
#ifdef _OPENMP
#pragma omp for schedule(static, 4096)
#endif
        for (int64_t ii = 0; ii < static_cast<int64_t>(N); ++ii) {
            const size_t i = static_cast<size_t>(ii);
            if (has_t && graph_->isTombstone(static_cast<uint32_t>(i))) continue;
            const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(D);
            for (int j = 0; j < D; ++j) {
                fbuf[static_cast<size_t>(j)] = fp16_to_float(h[j]);
            }
            u7::quantize_u7_per_dim(fbuf.data(), D, stride, lo.data(), inv_scale.data(),
                                    codes.data() + i * static_cast<size_t>(stride));
        }
    }

    uint7_min_ = std::move(lo);
    uint7_scale_ = std::move(scale);
    uint7_inv_scale_ = std::move(inv_scale);
    uint7_codes_ = std::move(codes);
    uint7_stride_ = stride;
    has_uint7_ = true;
}

float ArcFlareIndex::evalUint7(const uint8_t* q_u7, uint32_t id) const noexcept {
    const uint8_t* p = uint7_codes_.data() + static_cast<size_t>(id) * static_cast<size_t>(uint7_stride_);
    uint32_t d = 0;
    switch (uint7_stride_) {
    case 64:
        d = u7::l2_sq_u7_u7_t<64, u7::ResidualMode::Aligned64>(q_u7, p, 64);
        break;
    case 128:
        d = u7::l2_sq_u7_u7_t<128, u7::ResidualMode::Aligned64>(q_u7, p, 128);
        break;
    case 192:
        d = u7::l2_sq_u7_u7_t<192, u7::ResidualMode::Aligned64>(q_u7, p, 192);
        break;
    case 256:
        d = u7::l2_sq_u7_u7_t<256, u7::ResidualMode::Aligned64>(q_u7, p, 256);
        break;
    case 384:
        d = u7::l2_sq_u7_u7_t<384, u7::ResidualMode::Aligned64>(q_u7, p, 384);
        break;
    case 512:
        d = u7::l2_sq_u7_u7_t<512, u7::ResidualMode::Aligned64>(q_u7, p, 512);
        break;
    case 768:
        d = u7::l2_sq_u7_u7_t<768, u7::ResidualMode::Aligned64>(q_u7, p, 768);
        break;
    case 832:
        d = u7::l2_sq_u7_u7_t<832, u7::ResidualMode::Aligned64>(q_u7, p, 832);
        break;
    case 960:
        d = u7::l2_sq_u7_u7_t<960, u7::ResidualMode::Aligned64>(q_u7, p, 960);
        break;
    case 1024:
        d = u7::l2_sq_u7_u7_t<1024, u7::ResidualMode::Aligned64>(q_u7, p, 1024);
        break;
    case 2048:
        d = u7::l2_sq_u7_u7_t<2048, u7::ResidualMode::Aligned64>(q_u7, p, 2048);
        break;
    default:
        d = u7::l2_sq_u7_u7_t<0, u7::ResidualMode::Aligned64>(q_u7, p, uint7_stride_);
        break;
    }
    return static_cast<float>(d);
}

void ArcFlareIndex::searchUint7(const float* query, int dim, const SearchParameters& params, SearchContext& ctx,
                                uint32_t* out_ids, float* out_dists) const {
    if (!graph_ || !hasUint7()) {
        searchFlat(query, dim, params, ctx, out_ids, out_dists);
        return;
    }
    detail::Uint7IndexView view;
    view.graph = graph_.get();
    view.hnsw_upper = hasHnswUpper() ? &hnsw_upper_ : nullptr;
    view.medoid_router = medoid_router_.empty() ? nullptr : &medoid_router_;
    view.uint7_codes = uint7_codes_.data();
    view.uint7_min = uint7_min_.data();
    view.uint7_inv_scale = uint7_inv_scale_.data();
    view.raw_flat = raw_flat_.empty() ? nullptr : raw_flat_.data();
    view.raw_flat_size = raw_flat_.size();
    view.entry_points = entry_points_.data();
    view.n_entry_points = entry_points_.size();
    view.id_to_external = id_to_external_.empty() ? nullptr : id_to_external_.data();
    view.n_id_to_external = id_to_external_.size();
    view.prop_dim = prop_.dimension;
    view.uint7_stride = uint7_stride_;
    view.is_angular = is_angular_;
    view.is_inner_product = is_inner_product_;
    view.n_threads_default = resolveSearchThreads(0);
    view.fallback_ctx = this;
    view.fallback_exact = [](const void* c, const float* q_ptr, uint32_t id) noexcept -> float {
        return static_cast<const ArcFlareIndex*>(c)->evalExactStoreDist(q_ptr, id);
    };
    detail::searchUint7(view, query, dim, params, ctx, out_ids, out_dists);
}

void ArcFlareIndex::searchBatchUint7(const float* queries, int nq, int dim, const SearchParameters& params,
                                     int n_threads, uint32_t* out_ids, float* out_dists) const {
    if (nq <= 0) return;
    if (!graph_ || !hasUint7()) {
        searchBatchFlat(queries, nq, dim, params, n_threads, out_ids, out_dists);
        return;
    }
    detail::Uint7IndexView view;
    view.graph = graph_.get();
    view.hnsw_upper = hasHnswUpper() ? &hnsw_upper_ : nullptr;
    view.medoid_router = medoid_router_.empty() ? nullptr : &medoid_router_;
    view.uint7_codes = uint7_codes_.data();
    view.uint7_min = uint7_min_.data();
    view.uint7_inv_scale = uint7_inv_scale_.data();
    view.raw_flat = raw_flat_.empty() ? nullptr : raw_flat_.data();
    view.raw_flat_size = raw_flat_.size();
    view.entry_points = entry_points_.data();
    view.n_entry_points = entry_points_.size();
    view.id_to_external = id_to_external_.empty() ? nullptr : id_to_external_.data();
    view.n_id_to_external = id_to_external_.size();
    view.prop_dim = prop_.dimension;
    view.uint7_stride = uint7_stride_;
    view.is_angular = is_angular_;
    view.is_inner_product = is_inner_product_;
    view.n_threads_default = resolveSearchThreads(n_threads);
    view.fallback_ctx = this;
    view.fallback_exact = [](const void* c, const float* q_ptr, uint32_t id) noexcept -> float {
        return static_cast<const ArcFlareIndex*>(c)->evalExactStoreDist(q_ptr, id);
    };
    detail::searchBatchUint7(view, queries, nq, dim, params, n_threads, out_ids, out_dists);
}

void ArcFlareIndex::buildMedoidRouter(int k_clusters) {
    if (k_clusters <= 0 || !graph_ || graph_->size() == 0) {
        medoid_router_.clear();
        return;
    }
    ensureRawFp16();
    const size_t N = graph_->size();
    const int D = prop_.dimension;
    if (raw_flat_.size() < N * static_cast<size_t>(D)) {
        medoid_router_.clear();
        return;
    }
    std::vector<char> alive;
    if (graph_->hasTombstones()) {
        alive.assign(N, 1);
        for (size_t i = 0; i < N; ++i) {
            if (graph_->isTombstone(static_cast<uint32_t>(i))) alive[i] = 0;
        }
    }
    QuantizedMedoidRouter::BuildParams bp;
    bp.k_clusters = static_cast<uint32_t>(k_clusters);
    bp.n_iter = 3;
    bp.metric = is_inner_product_
                    ? QuantizedMedoidRouter::Metric::InnerProduct
                    : (is_angular_ ? QuantizedMedoidRouter::Metric::Angular : QuantizedMedoidRouter::Metric::L2);
    medoid_router_.buildFromFp16(raw_flat_.data(), N, D, bp, alive.empty() ? nullptr : &alive);
}

void ArcFlareIndex::buildOodQueryRouter(const float* learn_data, size_t n_learn, const int32_t* learn_nbrs, int k_nbrs,
                                        int k_clusters, int seeds_per_cluster) {
    if (!learn_data || !learn_nbrs || n_learn == 0 || k_nbrs <= 0 || k_clusters <= 0 || !graph_ ||
        graph_->size() == 0) {
        return;
    }
    const size_t N = graph_->size();
    const int D = prop_.dimension;
    std::vector<char> alive;
    if (graph_->hasTombstones()) {
        alive.assign(N, 1);
        for (size_t i = 0; i < N; ++i) {
            if (graph_->isTombstone(static_cast<uint32_t>(i))) alive[i] = 0;
        }
    }
    const bool norm_unit = is_angular_ || is_inner_product_;
    medoid_router_.buildFromOodQueries(learn_data, n_learn, learn_nbrs, k_nbrs, D, N, k_clusters, norm_unit,
                                       seeds_per_cluster, alive.empty() ? nullptr : &alive);
}

} // namespace ArcFlare
