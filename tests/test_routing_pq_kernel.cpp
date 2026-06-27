// Standalone correctness test for the RoutingPQ vpshufb batch kernel.
// Verifies: (1) AVX2 kernel == scalar reference, (2) both approximate the true
// float inner products computed from the quantized LUT (not the codebook — the
// LUT IS the ground truth here, since quantization error is what we measure).
#include "arcflare/RoutingPQ.h"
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
