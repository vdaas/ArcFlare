// Standalone correctness test for the RoutingPQ vpshufb batch kernel.
// Verifies: (1) AVX2 kernel == scalar reference, (2) both approximate the true
// float inner products computed from the quantized LUT (not the codebook — the
// LUT IS the ground truth here, since quantization error is what we measure).
#include "arcflare/RoutingPQ.hpp"
#include <cstdio>
#include <random>
#include <vector>
#include <cmath>

using namespace ArcFlare;

// Pack 16 neighbors' codes via the library packer.
static void pack_block(const uint8_t* codes, int M, std::vector<uint8_t>& block) {
    const int planes = (M + 1) / 2;
    block.assign((size_t)planes * 16, 0);
    gpq4_pack_block(codes, M, 16, block.data());
}

int main() {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> uf(-2.f, 2.f);
    std::uniform_int_distribution<int> uc(0, 15);

    int fails = 0;
    for (int M : {16, 32, 64, 128 /* QG-fine D_sub=1 */, 18 /* odd */}) {
        for (int trial = 0; trial < 200; ++trial) {
            // Random float IP table [M*16].
            std::vector<float> ip((size_t)M * 16);
            for (auto& x : ip) x = uf(rng);

            RoutingPQLUT lut;
            gpq4_build_lut(ip.data(), M, lut);

            // Random 16 neighbors' codes.
            std::vector<uint8_t> codes((size_t)16 * M);
            for (auto& c : codes) c = (uint8_t)uc(rng);
            std::vector<uint8_t> block;
            pack_block(codes.data(), M, block);

            float ip_scalar[16], ip_avx[16];
            gpq4_batch_ip_scalar(block.data(), lut, ip_scalar);
#if defined(__AVX2__)
            gpq4_batch_ip_avx2(block.data(), lut, ip_avx);
#else
            gpq4_batch_ip_scalar(block.data(), lut, ip_avx);
#endif
            // True (dequantized) IP from the LUT: sum of per-subspace LUT entries.
            for (int n = 0; n < 16; ++n) {
                float truth = 0.f;
                for (int s = 0; s < M; ++s)
                    truth += ip[(size_t)s * 16 + codes[n * M + s]];

                // scalar vs avx must match exactly (same integer accumulation).
                if (std::fabs(ip_scalar[n] - ip_avx[n]) > 1e-3f) {
                    if (fails < 10)
                        printf("MISMATCH M=%d trial=%d n=%d scalar=%.4f avx=%.4f\n",
                               M, trial, n, ip_scalar[n], ip_avx[n]);
                    ++fails;
                }
                // quantized approx vs truth: bounded by per-subspace step (scale) × M.
                float tol = lut.scale * M * 0.6f + 1e-3f;
                if (std::fabs(ip_scalar[n] - truth) > tol) {
                    if (fails < 20)
                        printf("QUANT-ERR M=%d trial=%d n=%d approx=%.4f truth=%.4f tol=%.4f\n",
                               M, trial, n, ip_scalar[n], truth, tol);
                    ++fails;
                }
            }
        }
    }
    // gpq4_batch_ip_4block: 4-block dispatch must match scalar × 4
    for (int M : {16, 32, 50, 64, 128, 18}) {
        for (int trial = 0; trial < 100; ++trial) {
            std::vector<float> ip((size_t)M * 16);
            for (auto& x : ip) x = uf(rng);
            RoutingPQLUT lut;
            gpq4_build_lut(ip.data(), M, lut);

            std::vector<uint8_t> codes((size_t)64 * M);
            for (auto& c : codes) c = (uint8_t)uc(rng);
            std::vector<uint8_t> blk[4];
            for (int b = 0; b < 4; ++b)
                pack_block(codes.data() + (size_t)b * 16 * M, M, blk[b]);

            float out4[4][16], out_sc[4][16];
            gpq4_batch_ip_4block(
                blk[0].data(), blk[1].data(), blk[2].data(), blk[3].data(),
                lut, out4[0], out4[1], out4[2], out4[3]);
            for (int b = 0; b < 4; ++b)
                gpq4_batch_ip_scalar(blk[b].data(), lut, out_sc[b]);

            for (int b = 0; b < 4; ++b) {
                for (int n = 0; n < 16; ++n) {
                    if (std::fabs(out4[b][n] - out_sc[b][n]) > 1e-3f) {
                        if (fails < 10)
                            printf("4BLOCK MISMATCH M=%d trial=%d b=%d n=%d got=%.4f scalar=%.4f\n",
                                   M, trial, b, n, out4[b][n], out_sc[b][n]);
                        ++fails;
                    }
                }
            }
        }
    }
#if defined(__AVX2__)
    // K1 int16 kernel: the raw uint16 accumulator returned by gpq4_batch_i16_* must
    // reconstruct the same float score the float kernel produces (f = acc*scale + toff).
    // Verified by recovering acc = round((f - toff)/scale) from the float kernel and
    // comparing to the int16 lanes. Also checks the [0, M*255] range invariant.
    // M=128 exercises the signed int16 accumulator boundary (128*255=32640 < 32767).
    for (int M : {16, 32, 50, 64, 128, 18}) {
        for (int trial = 0; trial < 100; ++trial) {
            std::vector<float> ip((size_t)M * 16);
            for (auto& x : ip) x = uf(rng);
            RoutingPQLUT lut;
            gpq4_build_lut(ip.data(), M, lut);

            std::vector<uint8_t> codes((size_t)64 * M);
            for (auto& c : codes) c = (uint8_t)uc(rng);
            std::vector<uint8_t> blk[4];
            for (int b = 0; b < 4; ++b)
                pack_block(codes.data() + (size_t)b * 16 * M, M, blk[b]);

            float out4[4][16];
            gpq4_batch_ip_4block(blk[0].data(), blk[1].data(), blk[2].data(), blk[3].data(),
                                 lut, out4[0], out4[1], out4[2], out4[3]);
            __m256i acc[4];
            gpq4_batch_i16_4block(blk[0].data(), blk[1].data(), blk[2].data(), blk[3].data(),
                                  lut, acc[0], acc[1], acc[2], acc[3]);
            // Also check the 2-block and 1-block dispatchers agree with the 4-block one.
            __m256i acc2a, acc2b;
            gpq4_batch_i16_2block(blk[0].data(), blk[1].data(), lut, acc2a, acc2b);
            __m256i acc1;
            gpq4_batch_i16(blk[2].data(), lut, acc1);

            alignas(32) int16_t a16[4][16], a2a[16], a2b[16], a1[16];
            for (int b = 0; b < 4; ++b)
                _mm256_store_si256(reinterpret_cast<__m256i*>(a16[b]), acc[b]);
            _mm256_store_si256(reinterpret_cast<__m256i*>(a2a), acc2a);
            _mm256_store_si256(reinterpret_cast<__m256i*>(a2b), acc2b);
            _mm256_store_si256(reinterpret_cast<__m256i*>(a1),  acc1);

            for (int b = 0; b < 4; ++b) {
                for (int n = 0; n < 16; ++n) {
                    int acc_ref = (int)std::lround((out4[b][n] - lut.total_offset) / lut.scale);
                    int acc_got = (int)(uint16_t)a16[b][n];
                    if (acc_got != acc_ref || acc_got < 0 || acc_got > M * 255) {
                        if (fails < 10)
                            printf("I16 MISMATCH M=%d trial=%d b=%d n=%d got=%d ref=%d\n",
                                   M, trial, b, n, acc_got, acc_ref);
                        ++fails;
                    }
                }
            }
            for (int n = 0; n < 16; ++n) {
                if ((uint16_t)a2a[n] != (uint16_t)a16[0][n] ||
                    (uint16_t)a2b[n] != (uint16_t)a16[1][n] ||
                    (uint16_t)a1[n]  != (uint16_t)a16[2][n]) {
                    if (fails < 10) printf("I16 DISPATCH MISMATCH M=%d trial=%d n=%d\n", M, trial, n);
                    ++fails;
                }
            }
#if defined(__AVX512VBMI__)
            // 3b prototype: the experimental vpermi2b kernel must reconstruct the same
            // int16 accumulator as the float kernel (acc = round((f - toff)/scale)).
            __m256i vb0, vb1;
            gpq4_batch_i16_avx512vbmi_2block(blk[0].data(), blk[1].data(), lut, vb0, vb1);
            alignas(32) int16_t vba[16], vbb[16];
            _mm256_store_si256(reinterpret_cast<__m256i*>(vba), vb0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(vbb), vb1);
            for (int n = 0; n < 16; ++n) {
                int r0 = (int)std::lround((out4[0][n] - lut.total_offset) / lut.scale);
                int r1 = (int)std::lround((out4[1][n] - lut.total_offset) / lut.scale);
                if ((int)(uint16_t)vba[n] != r0 || (int)(uint16_t)vbb[n] != r1) {
                    if (fails < 10) printf("VBMI MISMATCH M=%d trial=%d n=%d\n", M, trial, n);
                    ++fails;
                }
            }
#endif
        }
    }

    // K1 early-termination scan kernel (gpq4_scan_block_i16_et_avx2): the survivor
    // bitmask must equal { valid lane n : full acc[n] <= eps_q }, for ANY eps_q — the
    // early-exit path only fires when every valid lane rejects (⟹ expected mask 0), and
    // a surviving lane can never reject a partial (partial <= full <= eps_q), so the
    // returned mask is always the exact final mask. Covers: all-reject (eps_q below all
    // → early exit → 0), all-survive (eps_q above all → == valid_mask), tail cnt<16, and
    // multi-chunk partial-reject/final-survive mixes (M=64/128 span several 8-plane chunks).
    {
        auto valid_of = [](int cnt) -> uint32_t {
            return (cnt >= 16) ? 0x55555555u : ((1u << (2 * cnt)) - 1u) & 0x55555555u;
        };
        // 16 = single ET chunk; 18 = odd planes (9) → multi-chunk + trailing-single-plane
        // path of the AVX-512 kernel; 64/128 = multi-chunk + int16 boundary.
        for (int M : {16, 18, 64, 128}) {
            for (int trial = 0; trial < 100; ++trial) {
                std::vector<float> ip((size_t)M * 16);
                for (auto& x : ip) x = uf(rng);
                RoutingPQLUT lut;
                gpq4_build_lut(ip.data(), M, lut);
                std::vector<uint8_t> codes((size_t)16 * M);
                for (auto& c : codes) c = (uint8_t)uc(rng);
                std::vector<uint8_t> blk;
                pack_block(codes.data(), M, blk);

                __m256i accf;
                gpq4_batch_i16(blk.data(), lut, accf);   // full reference accumulator
                alignas(32) int16_t acc[16];
                _mm256_store_si256(reinterpret_cast<__m256i*>(acc), accf);
                int mn = 32767, mx = -1;
                for (int n = 0; n < 16; ++n) { int a = (int)(uint16_t)acc[n]; mn = std::min(mn, a); mx = std::max(mx, a); }
                const int med = (int)(uint16_t)acc[trial % 16];
                const int epsqs[] = { -1, mn - 1, mn, med, (mn + mx) / 2, mx, mx + 1, 32767 };
                const int cnts[]  = { 16, 7, 1 };
                for (int eqi : epsqs) {
                    int eq = eqi; if (eq > 32767) eq = 32767; if (eq < -1) eq = -1;
                    const __m256i veps = _mm256_set1_epi16((short)eq);
                    for (int cnt : cnts) {
                        const uint32_t valid = valid_of(cnt);
                        uint32_t expect = 0;
                        for (int n = 0; n < cnt; ++n)
                            if ((int)(uint16_t)acc[n] <= eq) expect |= (1u << (2 * n));
                        __m256i acc_out;
                        uint32_t got = gpq4_scan_block_i16_et_avx2(blk.data(), lut, veps, valid, acc_out);
                        if (got != expect) {
                            if (fails < 10)
                                printf("ET MISMATCH M=%d trial=%d eps_q=%d cnt=%d got=%08x exp=%08x\n",
                                       M, trial, eq, cnt, got, expect);
                            ++fails;
                        }
                        if (got != 0) {   // no early exit ⟹ acc_out is the full code sum
                            alignas(32) int16_t ao[16];
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ao), acc_out);
                            for (int n = 0; n < cnt; ++n)
                                if ((uint16_t)ao[n] != (uint16_t)acc[n]) {
                                    if (fails < 10) printf("ET ACC MISMATCH M=%d n=%d\n", M, n);
                                    ++fails;
                                }
                        }
#if defined(__AVX512BW__)
                        // AVX-512BW ET kernel must return the bit-identical mask + acc.
                        __m256i acc_out512;
                        uint32_t got512 = gpq4_scan_block_i16_et_avx512(blk.data(), lut, veps, valid, acc_out512);
                        if (got512 != expect) {
                            if (fails < 10)
                                printf("ET512 MISMATCH M=%d trial=%d eps_q=%d cnt=%d got=%08x exp=%08x\n",
                                       M, trial, eq, cnt, got512, expect);
                            ++fails;
                        }
                        if (got512 != 0) {
                            alignas(32) int16_t ao5[16];
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ao5), acc_out512);
                            for (int n = 0; n < cnt; ++n)
                                if ((uint16_t)ao5[n] != (uint16_t)acc[n]) {
                                    if (fails < 10) printf("ET512 ACC MISMATCH M=%d n=%d\n", M, n);
                                    ++fails;
                                }
                        }
#endif
                    }
                }
            }
        }
    }

    // B1 (Round-5B): b-bit fast-scan filter kernel (gpq4_scan_block_q4_et_* /
    // gpq4_scan_q4_4block). The filter accumulates acc_qb = sum_s (u8[s][c]>>shift) in
    // uint8 (no widening) and returns { valid lane n : acc_qb[n] <= thr }. Verifies:
    //   (1) survivor mask == scalar { acc_qb[n] <= thr } for every thr / cnt / M / shift,
    //   (2) SUPERSET invariant thr=eps_q16>>shift ⟹ {acc8<=eps_q16} ⊆ {acc_qb<=thr}
    //       (the crux of bit-identity: the filter never drops an 8-bit survivor),
    //   (3) 4-block masks == 1-block masks (MLP kernel), (4) ET returns the exact final
    //       mask (early-exit only fires when every valid lane rejects),
    //   (5) AVX-512BW kernel == AVX2 kernel bit-identical (SDE-verified on Ice Lake).
    // shift 4/3/2 = 4/5/6-bit LUT (fallback variants); M spans single/multi-chunk + odd.
    {
        auto valid_of = [](int cnt) -> uint32_t {
            return (cnt >= 16) ? 0x55555555u : ((1u << (2 * cnt)) - 1u) & 0x55555555u;
        };
        for (int shift : {4, 3, 2}) {
            for (int M : {16, 18, 32, 64, 128}) {
                for (int trial = 0; trial < 60; ++trial) {
                    std::vector<float> ip((size_t)M * 16);
                    for (auto& x : ip) x = uf(rng);
                    RoutingPQLUT lut;
                    gpq4_build_lut(ip.data(), M, lut);
                    gpq4_derive_q4(lut, shift);

                    std::vector<uint8_t> codes((size_t)64 * M);
                    for (auto& c : codes) c = (uint8_t)uc(rng);
                    std::vector<uint8_t> blk[4];
                    for (int b = 0; b < 4; ++b)
                        pack_block(codes.data() + (size_t)b * 16 * M, M, blk[b]);

                    // Scalar reference: acc_qb (b-bit sum) and acc8 (8-bit sum) per lane.
                    int accqb[4][16], acc8[4][16];
                    for (int b = 0; b < 4; ++b)
                        for (int n = 0; n < 16; ++n) {
                            int s4 = 0, s8 = 0;
                            for (int s = 0; s < M; ++s) {
                                uint8_t code = codes[(size_t)b * 16 * M + n * M + s] & 0x0f;
                                int plane = s / 2, half = (s & 1) * 16;
                                int u8 = lut.planes[(size_t)plane * 32 + half + code];
                                s8 += u8; s4 += (u8 >> shift);
                            }
                            accqb[b][n] = s4; acc8[b][n] = s8;
                        }
                    int mn = 1 << 30, mx = -1;
                    for (int n = 0; n < 16; ++n) { mn = std::min(mn, accqb[0][n]); mx = std::max(mx, accqb[0][n]); }

                    // (1) mask == { acc_qb <= thr } across a threshold sweep.
                    const int thrs[] = { -1, mn - 1, mn, (mn + mx) / 2, mx, mx + 1, 32767 };
                    const int cnts[] = { 16, 7, 1 };
                    for (int thr_i : thrs) {
                        int16_t thr = (int16_t)std::max(-32768, std::min(32767, thr_i));
                        for (int cnt : cnts) {
                            uint32_t valid = valid_of(cnt);
                            uint32_t expect = 0;
                            for (int n = 0; n < cnt; ++n)
                                if (accqb[0][n] <= (int)thr) expect |= (1u << (2 * n));
                            uint32_t got = gpq4_scan_block_q4_et_avx2(blk[0].data(), lut, thr, valid);
                            if (got != expect) {
                                if (fails < 10) printf("Q4 MASK MISMATCH shift=%d M=%d thr=%d cnt=%d got=%08x exp=%08x\n",
                                                       shift, M, (int)thr, cnt, got, expect);
                                ++fails;
                            }
#if defined(__AVX512BW__)
                            uint32_t g512 = gpq4_scan_block_q4_et_avx512(blk[0].data(), lut, thr, valid);
                            if (g512 != expect) {
                                if (fails < 10) printf("Q4-512 MASK MISMATCH shift=%d M=%d thr=%d cnt=%d got=%08x exp=%08x\n",
                                                       shift, M, (int)thr, cnt, g512, expect);
                                ++fails;
                            }
#endif
                        }
                    }

                    // (2) superset invariant: thr = eps_q16 >> shift, over all 4 blocks.
                    for (int bb = 0; bb < 4; ++bb) {
                        int a8mn = 1 << 30, a8mx = -1;
                        for (int n = 0; n < 16; ++n) { a8mn = std::min(a8mn, acc8[bb][n]); a8mx = std::max(a8mx, acc8[bb][n]); }
                        const int epsq[] = { -1, a8mn - 1, a8mn, (a8mn + a8mx) / 2, a8mx, a8mx + 1 };
                        for (int e : epsq) {
                            int eps_q16 = std::max(-1, std::min(32767, e));
                            int16_t thr = (int16_t)(eps_q16 >> shift);   // arithmetic (floor) shift
                            for (int n = 0; n < 16; ++n)
                                if (acc8[bb][n] <= eps_q16 && !(accqb[bb][n] <= (int)thr)) {
                                    if (fails < 10) printf("Q4 SUPERSET VIOLATION shift=%d M=%d b=%d n=%d acc8=%d eps=%d accqb=%d thr=%d\n",
                                                           shift, M, bb, n, acc8[bb][n], eps_q16, accqb[bb][n], (int)thr);
                                    ++fails;
                                }
                        }
                    }

                    // (3) 4-block masks == per-block scalar masks.
                    {
                        int16_t thr = (int16_t)((mn + mx) / 2);
                        uint32_t v = 0x55555555u, s0, s1, s2, s3;
                        gpq4_scan_q4_4block(blk[0].data(), blk[1].data(), blk[2].data(), blk[3].data(),
                                            lut, thr, v, v, v, v, s0, s1, s2, s3);
                        uint32_t r[4] = { s0, s1, s2, s3 };
                        for (int b = 0; b < 4; ++b) {
                            uint32_t exp = 0;
                            for (int n = 0; n < 16; ++n)
                                if (accqb[b][n] <= (int)thr) exp |= (1u << (2 * n));
                            if (r[b] != exp) {
                                if (fails < 10) printf("Q4 4BLK MISMATCH shift=%d M=%d b=%d got=%08x exp=%08x\n",
                                                       shift, M, b, r[b], exp);
                                ++fails;
                            }
                        }
                    }
                }
            }
        }
    }

    // Wave 3: 32-vector FastScan block layout (gpq4_pack_block32, gpq4_batch32_i16_avx2,
    // gpq4_scan_block32_q4_et_avx2) bit-exact vs scalar across odd/even M and partial blocks.
    {
        auto valid32_of = [](int cnt) -> uint32_t {
            return (cnt >= 32) ? 0xFFFFFFFFu : ((1u << cnt) - 1u);
        };
        for (int shift : {3, 4}) {
            for (int M : {1, 2, 7, 13, 32, 33, 50, 64, 128}) {
                for (int trial = 0; trial < 40; ++trial) {
                    std::vector<float> ip((size_t)M * 16);
                    for (auto& x : ip) x = uf(rng);
                    RoutingPQLUT lut;
                    gpq4_build_lut(ip.data(), M, lut);
                    gpq4_derive_q4(lut, shift);

                    const int planes = (M + 1) / 2;
                    for (int n_real : {1, 15, 16, 17, 31, 32}) {
                        std::vector<uint8_t> codes((size_t)32 * M, 0);
                        for (int i = 0; i < n_real * M; ++i) codes[i] = (uint8_t)uc(rng);
                        std::vector<uint8_t> blk32((size_t)planes * 32, 0);
                        gpq4_pack_block32(codes.data(), M, n_real, blk32.data());

                        uint16_t sc[32];
                        gpq4_batch32_i16_scalar(blk32.data(), lut, sc);
                        __m256i a0, a1;
                        gpq4_batch32_i16_avx2(blk32.data(), lut, a0, a1);
                        alignas(32) uint16_t got32[32];
                        _mm256_store_si256(reinterpret_cast<__m256i*>(got32),      a0);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(got32 + 16), a1);
                        for (int n = 0; n < n_real; ++n) {
                            int ref8 = 0;
                            for (int s = 0; s < M; ++s) {
                                int pl = s >> 1, half = (s & 1) * 16;
                                ref8 += lut.planes[(size_t)pl * 32 + half + codes[(size_t)n * M + s]];
                            }
                            if ((int)got32[n] != (int)sc[n] || (int)sc[n] != ref8) {
                                if (fails < 10) printf("BLK32 I16 MISMATCH M=%d n_real=%d n=%d got=%u sc=%u ref=%d\n",
                                                       M, n_real, n, got32[n], sc[n], ref8);
                                ++fails;
                            }
                        }

                        if (n_real == 32 || n_real == 17 || n_real == 1) {
                            int qb[32];
                            int mn8 = 1 << 30, mx8 = -1;
                            for (int n = 0; n < n_real; ++n) {
                                mn8 = std::min(mn8, (int)sc[n]);
                                mx8 = std::max(mx8, (int)sc[n]);
                                int s4 = 0;
                                for (int s = 0; s < M; ++s) {
                                    int pl = s >> 1, half = (s & 1) * 16;
                                    s4 += (lut.planes[(size_t)pl * 32 + half + codes[(size_t)n * M + s]] >> shift);
                                }
                                qb[n] = s4;
                            }
                            const uint32_t valid32 = valid32_of(n_real);
                            const int epsqs[] = {-1, mn8 - 1, mn8, (mn8 + mx8) / 2, mx8, 32767};
                            for (int eqi : epsqs) {
                                int eq = std::max(-1, std::min(32767, eqi));
                                int16_t thr = static_cast<int16_t>(eq >> shift);
                                uint32_t exp32 = 0;
                                for (int n = 0; n < n_real; ++n)
                                    if (qb[n] <= (int)thr) exp32 |= (1u << n);
                                uint32_t gotm = gpq4_scan_block32_q4_et_avx2(blk32.data(), lut, thr, valid32);
                                if (gotm != exp32) {
                                    if (fails < 10) printf("BLK32 Q4 MISMATCH sh=%d M=%d n_real=%d thr=%d got=%08x exp=%08x\n",
                                                           shift, M, n_real, (int)thr, gotm, exp32);
                                    ++fails;
                                }
                                for (int n = 0; n < n_real; ++n) {
                                    if ((int)sc[n] <= eq && ((gotm >> n) & 1u) == 0u) {
                                        if (fails < 10) printf("BLK32 SUPERSET VIOLATION sh=%d M=%d n=%d sc=%u eq=%d qb=%d thr=%d\n",
                                                               shift, M, n, sc[n], eq, qb[n], (int)thr);
                                        ++fails;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Wave 3 Step 3.4A: 1-pass 32-vec & 64-vec (2-block) direct vpaddusb kernels (QChunk=4 max_q=63, QChunk=8 max_q=31).
    {
        auto valid32_of = [](int cnt) -> uint32_t {
            return (cnt >= 32) ? 0xFFFFFFFFu : ((1u << cnt) - 1u);
        };
        for (int max_q : {255, 127, 63, 31, 15}) {
            auto run_dispatch = [&](int mq, auto fn) {
                if      (mq == 15)  fn(std::integral_constant<int, 16>{});
                else if (mq == 31)  fn(std::integral_constant<int, 8>{});
                else if (mq == 63)  fn(std::integral_constant<int, 4>{});
                else if (mq == 127) fn(std::integral_constant<int, 2>{});
                else                fn(std::integral_constant<int, 1>{});
            };
            for (int M : {1, 2, 13, 33, 50, 64, 128}) {
                for (int trial = 0; trial < 20; ++trial) {
                    std::vector<float> ip0((size_t)M * 16), ip1((size_t)M * 16);
                    for (auto& x : ip0) x = uf(rng);
                    for (auto& x : ip1) x = uf(rng);
                    RoutingPQLUT lut, lut1;
                    gpq4_build_lut_q(ip0.data(), M, max_q, lut);
                    gpq4_build_lut_q(ip1.data(), M, max_q, lut1);

                    const int planes = (M + 1) / 2;
                    for (int n0 : {1, 17, 32}) {
                        const int n1 = (n0 == 32) ? 31 : 32;
                        std::vector<uint8_t> c0((size_t)32 * M, 0), c1((size_t)32 * M, 0);
                        for (int i = 0; i < n0 * M; ++i) c0[i] = (uint8_t)uc(rng);
                        for (int i = 0; i < n1 * M; ++i) c1[i] = (uint8_t)uc(rng);
                        std::vector<uint8_t> b0((size_t)planes * 32, 0), b1((size_t)planes * 32, 0);
                        gpq4_pack_block32(c0.data(), M, n0, b0.data());
                        gpq4_pack_block32(c1.data(), M, n1, b1.data());

                        uint16_t sc0[32], sc1[32], sc0_q1[32];
                        uint32_t exp0 = gpq4_scan_block32_q_scalar(b0.data(), lut, 32767, valid32_of(n0), sc0);
                        uint32_t exp1 = gpq4_scan_block32_q_scalar(b1.data(), lut, 32767, valid32_of(n1), sc1);
                        (void)exp0; (void)exp1;

                        int mn = 1 << 30, mx = -1;
                        for (int n = 0; n < n0; ++n) { mn = std::min(mn, (int)sc0[n]); mx = std::max(mx, (int)sc0[n]); }
                        for (int eq : {-1, mn - 1, mn, (mn + mx) / 2, mx, 32767}) {
                            int16_t eq16 = static_cast<int16_t>(std::max(-1, std::min(32767, eq)));
                            uint32_t r0 = gpq4_scan_block32_q_scalar(b0.data(), lut, eq16, valid32_of(n0), sc0);
                            uint32_t r1 = gpq4_scan_block32_q_scalar(b1.data(), lut, eq16, valid32_of(n1), sc1);
                            const __m256i veps = _mm256_set1_epi16(eq16);
                            __m256i g0_lo, g0_hi, g1_lo, g1_hi, d0_lo, d0_hi;
                            uint32_t m1b = 0, m2_0 = 0, m2_1 = 0;
                            run_dispatch(max_q, [&](auto qtag) {
                                constexpr int QC = decltype(qtag)::value;
                                m1b = gpq4_scan_block32_q<QC>(b0.data(), lut, veps, valid32_of(n0), d0_lo, d0_hi);
                                gpq4_scan_2block32_q<QC>(b0.data(), b1.data(), lut, eq16, valid32_of(n0), valid32_of(n1), m2_0, m2_1, g0_lo, g0_hi, g1_lo, g1_hi);
                            });

                            if (m1b != r0 || m2_0 != r0 || m2_1 != r1) {
                                if (fails < 10) printf("1PASS Q%d MASK MISMATCH M=%d eq=%d m1=%08x r0=%08x m2=(%08x,%08x) exp1=%08x\n",
                                                       max_q, M, (int)eq16, m1b, r0, m2_0, m2_1, r1);
                                ++fails;
                            }
                            alignas(32) uint16_t ga0[32], ga1[32];
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ga0),      g0_lo);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ga0 + 16), g0_hi);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ga1),      g1_lo);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ga1 + 16), g1_hi);
                            if (m1b) {
                                alignas(32) uint16_t da0[32];
                                _mm256_store_si256(reinterpret_cast<__m256i*>(da0),      d0_lo);
                                _mm256_store_si256(reinterpret_cast<__m256i*>(da0 + 16), d0_hi);
                                for (int n = 0; n < n0; ++n)
                                    if (da0[n] != sc0[n]) { if (fails < 10) printf("1PASS1 ACC MISMATCH M=%d n=%d got=%u exp=%u\n", M, n, da0[n], sc0[n]); ++fails; }
                            }
                            if (m2_0) for (int n = 0; n < n0; ++n)
                                if (ga0[n] != sc0[n]) { if (fails < 10) printf("1PASS ACC0 MISMATCH M=%d n=%d got=%u exp=%u\n", M, n, ga0[n], sc0[n]); ++fails; }
                            if (m2_1) for (int n = 0; n < n1; ++n)
                                if (ga1[n] != sc1[n]) { if (fails < 10) printf("1PASS ACC1 MISMATCH M=%d n=%d got=%u exp=%u\n", M, n, ga1[n], sc1[n]); ++fails; }

                            // 2-query shared-block equivalence against two independent scalar calls.
                            const int16_t eq1_16 = (eq16 >= 10) ? static_cast<int16_t>(eq16 / 2) : eq16;
                            uint32_t rq1 = gpq4_scan_block32_q_scalar(b0.data(), lut1, eq1_16, valid32_of(n0), sc0_q1);
                            uint32_t s2q0 = 0, s2q1 = 0;
                            run_dispatch(max_q, [&](auto qtag) {
                                constexpr int QC = decltype(qtag)::value;
                                gpq4_scan_block32_2q<QC>(b0.data(), lut, lut1, eq16, eq1_16, valid32_of(n0), s2q0, s2q1, g0_lo, g0_hi, g1_lo, g1_hi);
                            });
                            if (s2q0 != r0 || s2q1 != rq1) {
                                if (fails < 10) printf("2Q Q%d MASK MISMATCH M=%d s0=%08x/%08x s1=%08x/%08x\n", max_q, M, s2q0, r0, s2q1, rq1);
                                ++fails;
                            }
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ga0),      g0_lo);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ga0 + 16), g0_hi);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ga1),      g1_lo);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ga1 + 16), g1_hi);
                            if (s2q0) for (int n = 0; n < n0; ++n)
                                if (ga0[n] != sc0[n]) {
                                    if (fails < 10) printf("2Q ACC0 MISMATCH M=%d n=%d\n", M, n);
                                    ++fails;
                                }
                            if (s2q1) for (int n = 0; n < n0; ++n)
                                if (ga1[n] != sc0_q1[n]) {
                                    if (fails < 10) printf("2Q ACC1 MISMATCH M=%d n=%d\n", M, n);
                                    ++fails;
                                }

                            // 4-query shared-block equivalence against 4 independent scalar calls.
                            std::vector<float> ip2((size_t)M * 16), ip3((size_t)M * 16);
                            for (auto& x : ip2) x = uf(rng);
                            for (auto& x : ip3) x = uf(rng);
                            RoutingPQLUT lut2, lut3;
                            gpq4_build_lut_q(ip2.data(), M, max_q, lut2);
                            gpq4_build_lut_q(ip3.data(), M, max_q, lut3);
                            const int16_t eq2_16 = (eq16 >= 3) ? static_cast<int16_t>((eq16 * 3) / 4) : eq16;
                            const int16_t eq3_16 = -1;
                            uint16_t sc0_q2[32], sc0_q3[32];
                            uint32_t rq2 = gpq4_scan_block32_q_scalar(b0.data(), lut2, eq2_16, valid32_of(n0), sc0_q2);
                            uint32_t rq3 = gpq4_scan_block32_q_scalar(b0.data(), lut3, eq3_16, valid32_of(n0), sc0_q3);
                            uint32_t s4q0 = 0, s4q1 = 0, s4q2 = 0, s4q3 = 0;
                            __m256i g2_lo, g2_hi, g3_lo, g3_hi;
                            run_dispatch(max_q, [&](auto qtag) {
                                constexpr int QC = decltype(qtag)::value;
                                gpq4_scan_block32_4q<QC>(b0.data(), lut, lut1, lut2, lut3, eq16, eq1_16, eq2_16, eq3_16,
                                                         valid32_of(n0), s4q0, s4q1, s4q2, s4q3,
                                                         g0_lo, g0_hi, g1_lo, g1_hi, g2_lo, g2_hi, g3_lo, g3_hi);
                            });
                            if (s4q0 != r0 || s4q1 != rq1 || s4q2 != rq2 || s4q3 != rq3) {
                                if (fails < 10) printf("4Q Q%d MASK MISMATCH M=%d\n", max_q, M);
                                ++fails;
                            }
                            alignas(32) uint16_t ga2[32], ga3[32];
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ga0),      g0_lo);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ga0 + 16), g0_hi);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ga1),      g1_lo);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ga1 + 16), g1_hi);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ga2),      g2_lo);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ga2 + 16), g2_hi);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ga3),      g3_lo);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(ga3 + 16), g3_hi);
                            if (s4q0) for (int n = 0; n < n0; ++n)
                                if (ga0[n] != sc0[n]) {
                                    if (fails < 10) printf("4Q ACC0 MISMATCH M=%d n=%d got=%u exp=%u\n", M, n, ga0[n], sc0[n]);
                                    ++fails;
                                }
                            if (s4q1) for (int n = 0; n < n0; ++n)
                                if (ga1[n] != sc0_q1[n]) {
                                    if (fails < 10) printf("4Q ACC1 MISMATCH M=%d n=%d got=%u exp=%u\n", M, n, ga1[n], sc0_q1[n]);
                                    ++fails;
                                }
                            if (s4q2) for (int n = 0; n < n0; ++n)
                                if (ga2[n] != sc0_q2[n]) {
                                    if (fails < 10) printf("4Q ACC2 MISMATCH M=%d n=%d got=%u exp=%u\n", M, n, ga2[n], sc0_q2[n]);
                                    ++fails;
                                }
                            if (s4q3) for (int n = 0; n < n0; ++n)
                                if (ga3[n] != sc0_q3[n]) {
                                    if (fails < 10) printf("4Q ACC3 MISMATCH M=%d n=%d got=%u exp=%u\n", M, n, ga3[n], sc0_q3[n]);
                                    ++fails;
                                }
                        }
                    }
                }
            }
        }
    }

    // 4Q early-exit handoff stress test: cover 0/1/2/3/4 alive patterns across QChunk={16,8,4,2,1}
    {
        std::mt19937 rng4q(987654u);
        const int max_qs[5] = {15, 31, 63, 127, 255};
        for (int max_q : max_qs) {
            const int M = 64;
            std::vector<uint8_t> codes(32 * M), b32(((M + 1) / 2) * 32);
            for (auto& c : codes) c = static_cast<uint8_t>(rng4q() & 15u);
            gpq4_pack_block32(codes.data(), M, 32, b32.data());
            std::uniform_real_distribution<float> uf(0.f, 1.f);
            std::vector<float> ip0((size_t)M * 16), ip1((size_t)M * 16), ip2((size_t)M * 16), ip3((size_t)M * 16);
            for (int i = 0; i < M * 16; ++i) {
                ip0[i] = uf(rng4q); ip1[i] = uf(rng4q); ip2[i] = uf(rng4q); ip3[i] = uf(rng4q);
            }
            RoutingPQLUT l0, l1, l2, l3;
            gpq4_build_lut_q(ip0.data(), M, max_q, l0);
            gpq4_build_lut_q(ip1.data(), M, max_q, l1);
            gpq4_build_lut_q(ip2.data(), M, max_q, l2);
            gpq4_build_lut_q(ip3.data(), M, max_q, l3);
            uint16_t sref0[32], sref1[32], sref2[32], sref3[32];
            gpq4_batch32_i16_scalar(b32.data(), l0, sref0);
            gpq4_batch32_i16_scalar(b32.data(), l1, sref1);
            gpq4_batch32_i16_scalar(b32.data(), l2, sref2);
            gpq4_batch32_i16_scalar(b32.data(), l3, sref3);
            auto min_of = [](const uint16_t* a) {
                uint16_t m = a[0];
                for (int i = 1; i < 32; ++i) if (a[i] < m) m = a[i];
                return m;
            };
            const uint16_t mins[4] = {min_of(sref0), min_of(sref1), min_of(sref2), min_of(sref3)};
            auto run_dispatch = [](int mq, auto&& fn) {
                if      (mq <= 15)  fn(std::integral_constant<int, 16>{});
                else if (mq <= 31)  fn(std::integral_constant<int, 8>{});
                else if (mq <= 63)  fn(std::integral_constant<int, 4>{});
                else if (mq <= 127) fn(std::integral_constant<int, 2>{});
                else                fn(std::integral_constant<int, 1>{});
            };
            for (int pat = 0; pat < 16; ++pat) {
                const int16_t es[4] = {
                    (pat & 1) ? static_cast<int16_t>(mins[0]) : static_cast<int16_t>(mins[0] / 3),
                    (pat & 2) ? static_cast<int16_t>(mins[1]) : static_cast<int16_t>(mins[1] / 3),
                    (pat & 4) ? static_cast<int16_t>(mins[2]) : static_cast<int16_t>(mins[2] / 3),
                    (pat & 8) ? static_cast<int16_t>(mins[3]) : static_cast<int16_t>(mins[3] / 3),
                };
                uint16_t sc0[32], sc1[32], sc2[32], sc3[32];
                const uint32_t r0 = gpq4_scan_block32_q_scalar(b32.data(), l0, es[0], 0xFFFFFFFFu, sc0);
                const uint32_t r1 = gpq4_scan_block32_q_scalar(b32.data(), l1, es[1], 0xFFFFFFFFu, sc1);
                const uint32_t r2 = gpq4_scan_block32_q_scalar(b32.data(), l2, es[2], 0xFFFFFFFFu, sc2);
                const uint32_t r3 = gpq4_scan_block32_q_scalar(b32.data(), l3, es[3], 0xFFFFFFFFu, sc3);
                uint32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
                __m256i a0l, a0h, a1l, a1h, a2l, a2h, a3l, a3h;
                run_dispatch(max_q, [&](auto qtag) {
                    constexpr int QC = decltype(qtag)::value;
                    gpq4_scan_block32_4q<QC>(b32.data(), l0, l1, l2, l3,
                                             es[0], es[1], es[2], es[3], 0xFFFFFFFFu,
                                             q0, q1, q2, q3,
                                             a0l, a0h, a1l, a1h, a2l, a2h, a3l, a3h);
                });
                if (q0 != r0 || q1 != r1 || q2 != r2 || q3 != r3) {
                    if (fails < 10) printf("4Q EE Q%d pat=%d MASK MISMATCH (%08x,%08x,%08x,%08x) vs (%08x,%08x,%08x,%08x)\n",
                                           max_q, pat, q0, q1, q2, q3, r0, r1, r2, r3);
                    ++fails;
                }
                alignas(32) uint16_t ga[4][32];
                _mm256_store_si256(reinterpret_cast<__m256i*>(ga[0]),      a0l);
                _mm256_store_si256(reinterpret_cast<__m256i*>(ga[0] + 16), a0h);
                _mm256_store_si256(reinterpret_cast<__m256i*>(ga[1]),      a1l);
                _mm256_store_si256(reinterpret_cast<__m256i*>(ga[1] + 16), a1h);
                _mm256_store_si256(reinterpret_cast<__m256i*>(ga[2]),      a2l);
                _mm256_store_si256(reinterpret_cast<__m256i*>(ga[2] + 16), a2h);
                _mm256_store_si256(reinterpret_cast<__m256i*>(ga[3]),      a3l);
                _mm256_store_si256(reinterpret_cast<__m256i*>(ga[3] + 16), a3h);
                if (q0) for (int n = 0; n < 32; ++n) if (ga[0][n] != sc0[n]) { ++fails; break; }
                if (q1) for (int n = 0; n < 32; ++n) if (ga[1][n] != sc1[n]) { ++fails; break; }
                if (q2) for (int n = 0; n < 32; ++n) if (ga[2][n] != sc2[n]) { ++fails; break; }
                if (q3) for (int n = 0; n < 32; ++n) if (ga[3][n] != sc3[n]) { ++fails; break; }
            }
        }
    }
    // gpq4_scan_block32_8q: 8-query shared-block kernel must match scalar x 8 across M and max_q
    {
        std::mt19937 rng8q(246810u);
        const int max_qs[5] = {15, 31, 63, 127, 255};
        for (int M : {32, 50, 64}) {
            std::vector<uint8_t> codes((size_t)32 * M), b32((size_t)((M + 1) / 2) * 32);
            for (auto& c : codes) c = static_cast<uint8_t>(rng8q() & 15u);
            gpq4_pack_block32(codes.data(), M, 32, b32.data());
            std::uniform_real_distribution<float> uf(0.f, 1.f);
            for (int max_q : max_qs) {
                RoutingPQLUT luts_v[8];
                const RoutingPQLUT* luts_p[8];
                uint16_t sref[8][32];
                int16_t es[8];
                for (int q = 0; q < 8; ++q) {
                    std::vector<float> ip((size_t)M * 16);
                    for (int i = 0; i < M * 16; ++i) ip[i] = uf(rng8q);
                    gpq4_build_lut_q(ip.data(), M, max_q, luts_v[q]);
                    luts_p[q] = &luts_v[q];
                    gpq4_batch32_i16_scalar(b32.data(), luts_v[q], sref[q]);
                    uint16_t mn = sref[q][0], mx = sref[q][0];
                    for (int i = 1; i < 32; ++i) {
                        if (sref[q][i] < mn) mn = sref[q][i];
                        if (sref[q][i] > mx) mx = sref[q][i];
                    }
                    es[q] = static_cast<int16_t>((q & 1) ? mx : (mn + (mx - mn) / 2));
                }
                const uint32_t valid_m = (M == 50) ? 0x0FFFFFFFu : 0xFFFFFFFFu;
                uint32_t ref_s[8], got_s[8] = {};
                uint16_t sc[8][32];
                for (int q = 0; q < 8; ++q)
                    ref_s[q] = gpq4_scan_block32_q_scalar(b32.data(), luts_v[q], es[q], valid_m, sc[q]);
                __m256i alo[8], ahi[8];
                auto run_dispatch8 = [](int mq, auto&& fn) {
                    if      (mq <= 15)  fn(std::integral_constant<int, 16>{});
                    else if (mq <= 31)  fn(std::integral_constant<int, 8>{});
                    else if (mq <= 63)  fn(std::integral_constant<int, 4>{});
                    else if (mq <= 127) fn(std::integral_constant<int, 2>{});
                    else                fn(std::integral_constant<int, 1>{});
                };
                run_dispatch8(max_q, [&](auto qtag) {
                    constexpr int QC = decltype(qtag)::value;
                    gpq4_scan_block32_8q<QC>(b32.data(), luts_p, es, valid_m, got_s, alo, ahi);
                });
                for (int q = 0; q < 8; ++q) {
                    if (got_s[q] != ref_s[q]) {
                        if (fails < 10) printf("8Q EE M=%d Q%d q=%d MASK MISMATCH %08x vs %08x\n",
                                               M, max_q, q, got_s[q], ref_s[q]);
                        ++fails;
                    }
                    alignas(32) uint16_t ga[32];
                    _mm256_store_si256(reinterpret_cast<__m256i*>(ga),      alo[q]);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(ga + 16), ahi[q]);
                    for (int n = 0; n < 32; ++n) {
                        if (((valid_m >> n) & 1u) && ga[n] != sc[q][n]) {
                            if (fails < 10) printf("8Q ACC M=%d Q%d q=%d n=%d got=%u ref=%u\n",
                                                   M, max_q, q, n, (unsigned)ga[n], (unsigned)sc[q][n]);
                            ++fails;
                            break;
                        }
                    }
                }
            }
        }
    }
#endif
#if defined(__AVX512BW__)
    printf("  [AVX512BW 4-block path active]\n");
#elif defined(__AVX2__)
    printf("  [AVX2 4-block path active]\n");
#else
    printf("  [scalar 4-block path active]\n");
#endif
    if (fails == 0) { printf("ALL ROUTING_PQ KERNEL TESTS PASSED\n"); return 0; }
    printf("ROUTING_PQ KERNEL TESTS FAILED: %d\n", fails);
    return 1;
}
