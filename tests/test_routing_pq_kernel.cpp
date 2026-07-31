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
    for (int M : {16, 32, 64, 128, 18}) {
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
    for (int M : {16, 32, 64, 128, 18}) {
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
