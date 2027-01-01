#include "arcflare/RaBitQ.hpp"

#include <cassert>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using namespace ArcFlare::rabitq;

static void test_wht64_and_rabitq_fs() {
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.f, 1.f);

    // 1. wht64_block_avx2 / avx512 exact parity with scalar
    {
        std::vector<float> base(64), s(64), a(64);
        for (int i = 0; i < 64; ++i) base[i] = nd(rng);
        s = base;
        wht64_block_scalar(s.data());
#if defined(__AVX2__)
        a = base;
        wht64_block_avx2(a.data());
        for (int i = 0; i < 64; ++i) assert(std::fabs(a[i] - s[i]) <= 1e-4f);
#endif
#if defined(__AVX512F__)
        a = base;
        wht64_block_avx512(a.data());
        for (int i = 0; i < 64; ++i) assert(std::fabs(a[i] - s[i]) <= 1e-4f);
#endif
        (void)a;
    }

    // 2. Adaptive dim/bits selector
    {
        const FsConfig c64 = select_fs_config(64);
        assert(c64.d_fs == 64 && c64.bits == 4 && !c64.use_pca);
        const FsConfig c128 = select_fs_config(128);
        assert(c128.d_fs == 128 && c128.bits == 4 && !c128.use_pca);
        const FsConfig c200 = select_fs_config(200);
        assert(c200.d_fs == 256 && c200.bits == 2 && !c200.use_pca);
        const FsConfig c384 = select_fs_config(384, 1000, 0);
        assert(c384.d_fs == 256 && c384.bits == 2 && c384.use_pca);
        assert(c384.bytesPerNbr(false) == 72u);
        // Tight RAM cap triggers 1-bit fallback (40 B/nbr)
        const FsConfig c384_tight = select_fs_config(384, 1000, 1000u * 1500u);
        assert(c384_tight.d_fs == 256 && c384_tight.bits == 1 && c384_tight.use_pca);
        assert(c384_tight.bytesPerNbr(false) == 40u);
        (void)c64;
        (void)c128;
        (void)c200;
        (void)c384;
        (void)c384_tight;
    }

    // 3. fastscan_32_fs parity across scalar / AVX2 / AVX-512 for bits={1,2,4} & FP16/FP32 headers
    for (int bits : {1, 2, 4}) {
        const int d_fs = (bits == 4) ? 128 : 256;
        const FsConfig cfg = select_fs_config(d_fs, 1, 0, bits, d_fs);
        const size_t ncb = cfg.node_code_bytes;
        std::vector<float> cent(static_cast<size_t>(d_fs), 0.f);
        std::vector<uint8_t, ArcFlare::AlignedAlloc<uint8_t, 64>> ncodes(32 * ncb, 0);
        std::vector<float> f_add(32), f_res(32);
        std::vector<uint32_t> nids(32);
        for (int i = 0; i < 32; ++i) {
            std::vector<float> v(static_cast<size_t>(d_fs));
            for (int d = 0; d < d_fs; ++d) v[static_cast<size_t>(d)] = nd(rng);
            encode_fs_vector(v.data(), cent.data(), d_fs, bits, 0.25f, ncodes.data() + static_cast<size_t>(i) * ncb,
                             f_add[static_cast<size_t>(i)], f_res[static_cast<size_t>(i)]);
            nids[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
        }
        std::vector<float> q(static_cast<size_t>(d_fs));
        for (int d = 0; d < d_fs; ++d) q[static_cast<size_t>(d)] = nd(rng);
        QueryPrepFS qp;
        prepare_query_fs(q.data(), cent.data(), d_fs, bits, qp);

        for (bool fp32_hdr : {false, true}) {
            FastScanColocArena arena;
            arena.initLayout(cfg, fp32_hdr, {27}); // partial block: 5 invalid lanes
            arena.packBlock32(0, nids.data(), 27, ncodes.data(), ncb, f_add.data(), f_res.data(), 32);
            const uint8_t* blk = arena.blockPtr(0);
            const float worst = 1e9f;

            alignas(64) float est_s[32], est_simd[32];
            const uint32_t m_s = fastscan_32_fs_scalar(blk, fp32_hdr, cfg.n_groups, qp, worst, est_s);
            const uint32_t m_d = fastscan_32_fs(blk, fp32_hdr, cfg.n_groups, qp, worst, est_simd);
            assert(m_s == m_d);
            assert(std::popcount(m_s) == 27);
            for (int l = 0; l < 32; ++l) {
                const uint32_t id = arena.nbrIds(0)[l];
                if (id == UINT32_MAX) {
                    assert(!((m_s >> l) & 1u));
                    assert(std::isinf(est_s[l]) && est_s[l] > 0.f);
                    assert(std::isinf(est_simd[l]) && est_simd[l] > 0.f);
                } else {
                    assert(std::fabs(est_s[l] - est_simd[l]) <= 1e-3f * (1.f + std::fabs(est_s[l])));
                }
            }
#if defined(__AVX2__)
            alignas(64) float est_a2[32];
            const uint32_t m_a2 = fastscan_32_fs_avx2(blk, fp32_hdr, cfg.n_groups, qp, worst, est_a2);
            assert(m_a2 == m_s);
            for (int l = 0; l < 32; ++l) {
                if (arena.nbrIds(0)[l] != UINT32_MAX) {
                    assert(std::fabs(est_s[l] - est_a2[l]) <= 1e-3f * (1.f + std::fabs(est_s[l])));
                }
            }
            (void)m_a2;
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
            alignas(64) float est_a5[32];
            const uint32_t m_a5 = fastscan_32_fs_avx512(blk, fp32_hdr, cfg.n_groups, qp, worst, est_a5);
            assert(m_a5 == m_s);
            for (int l = 0; l < 32; ++l) {
                if (arena.nbrIds(0)[l] != UINT32_MAX) {
                    assert(std::fabs(est_s[l] - est_a5[l]) <= 1e-3f * (1.f + std::fabs(est_s[l])));
                }
            }
            (void)m_a5;
#endif
            (void)m_s;
            (void)m_d;
        }
    }

    // 4. FusedProjFS FP32 vs INT8 parity + exact full-D residual-norm compensation in f_add
    {
        const int D = 300, d_fs = 256, N = 400;
        std::vector<float> data(static_cast<size_t>(N) * static_cast<size_t>(D));
        for (float& x : data) x = nd(rng);
        FusedProjFS proj;
        proj.init_pca_orth(data.data(), static_cast<size_t>(N), D, d_fs);
        assert(proj.initialized && proj.used_pca);

        std::vector<float> pf(d_fs), pi_s(d_fs), pi_d(d_fs);
        float nsq_f = 0.f, nsq_is = 0.f, nsq_id = 0.f;
        proj.project_f32(data.data(), D, pf.data(), nsq_f);
        proj.project_i8_scalar(data.data(), D, pi_s.data(), nsq_is);
        proj.project_i8(data.data(), D, pi_d.data(), nsq_id);
        assert(std::fabs(nsq_f - nsq_is) <= 1e-3f * (1.f + nsq_f));
        assert(std::fabs(nsq_f - nsq_id) <= 1e-3f * (1.f + nsq_f));
        double dot = 0.0, nf = 0.0, ni = 0.0;
        for (int r = 0; r < d_fs; ++r) {
            assert(std::fabs(pi_s[r] - pi_d[r]) <= 1e-4f * (1.f + std::fabs(pi_s[r])));
            dot += static_cast<double>(pf[r]) * pi_d[r];
            nf += static_cast<double>(pf[r]) * pf[r];
            ni += static_cast<double>(pi_d[r]) * pi_d[r];
        }
        const double cos_sim = dot / std::sqrt(nf * ni);
        assert(cos_sim > 0.999);
        (void)cos_sim;

        // Verify residual-norm compensation in f_add equals full-D ||x - mean||^2
        const float res_sq = std::max(0.0f, nsq_f - static_cast<float>(nf));
        assert(res_sq > 0.0f);
        std::vector<uint8_t> code(fs_n_groups(d_fs, 2) / 2);
        std::vector<float> zcent(d_fs, 0.f);
        float fa = 0.f, fr = 0.f;
        encode_fs_vector(pf.data(), zcent.data(), d_fs, 2, res_sq, code.data(), fa, fr);
        assert(std::fabs(fa - nsq_f) <= 1e-2f * (1.f + nsq_f));
    }

    // 5. FastScanColocArena M0 > 32 (48, 64, 96) zero silent truncation
    for (int deg : {48, 64, 96}) {
        const FsConfig cfg = select_fs_config(128, 3, 0, 4, 128);
        const int N = 100;
        std::vector<std::vector<float>> vecs(static_cast<size_t>(N), std::vector<float>(128));
        for (auto& row : vecs)
            for (float& x : row) x = nd(rng);
        std::vector<uint32_t> nbrs(static_cast<size_t>(deg));
        for (int i = 0; i < deg; ++i) nbrs[static_cast<size_t>(i)] = static_cast<uint32_t>(i + 1);
        RaBitQFSStore st;
        st.build(
            static_cast<size_t>(N), 128,
            [&](uint32_t id, float* dst) { std::memcpy(dst, vecs[id].data(), 128 * sizeof(float)); },
            [&](uint32_t id) { return (id == 0) ? static_cast<size_t>(deg) : size_t{0}; },
            [&](uint32_t id, const uint32_t*& d, size_t& l) {
                if (id == 0) {
                    d = nbrs.data();
                    l = nbrs.size();
                } else {
                    d = nullptr;
                    l = 0;
                }
            },
            [&](uint32_t id) { return id < 8; });
        assert(st.ready());
        assert(!st.arena.use_fp32_header);
        assert(st.arena.blk_offsets[1] - st.arena.blk_offsets[0] == static_cast<size_t>((deg + 31) / 32));
        std::vector<bool> seen(static_cast<size_t>(N), false);
        int found = 0;
        for (size_t b = st.arena.blk_offsets[0]; b < st.arena.blk_offsets[1]; ++b) {
            const uint32_t* ids = st.arena.nbrIds(b);
            for (int l = 0; l < 32; ++l) {
                if (ids[l] != UINT32_MAX) {
                    assert(!seen[ids[l]]);
                    seen[ids[l]] = true;
                    ++found;
                }
            }
        }
        assert(found == deg);
        (void)cfg;
        (void)found;
    }

    // 6. FP16 vs FP32 header overflow switch (>= 32768.0f)
    {
        const int N = 40, D = 64;
        auto run_scale = [&](float scale) -> RaBitQFSStore {
            std::vector<std::vector<float>> vecs(static_cast<size_t>(N), std::vector<float>(static_cast<size_t>(D)));
            for (auto& row : vecs)
                for (float& x : row) x = nd(rng) * scale;
            std::vector<uint32_t> nbrs = {1, 2, 3, 4};
            RaBitQFSStore st;
            st.build(
                static_cast<size_t>(N), D,
                [&](uint32_t id, float* dst) { std::memcpy(dst, vecs[id].data(), static_cast<size_t>(D) * 4u); },
                [&](uint32_t id) { return (id == 0) ? nbrs.size() : size_t{0}; },
                [&](uint32_t id, const uint32_t*& d, size_t& l) {
                    d = (id == 0) ? nbrs.data() : nullptr;
                    l = (id == 0) ? nbrs.size() : 0u;
                },
                [&](uint32_t) { return false; });
            return st;
        };
        const auto st_small = run_scale(1.0f);
        assert(!st_small.arena.use_fp32_header);
        assert(st_small.arena.hdr_bytes == 256u);

        const auto st_large = run_scale(40.0f); // E[||x_c||^2] ~= 64 * 1600 = 102400 >= 32768
        assert(st_large.arena.use_fp32_header);
        assert(st_large.arena.hdr_bytes == 384u);
        assert(st_large.max_abs_meta >= kFsFp16OverflowThresh);
        // Ensure zero infinities on valid lanes
        alignas(64) float est32[32];
        QueryPrepFS qp;
        std::vector<float> q(static_cast<size_t>(D), 0.f);
        prepare_query_fs(q.data(), st_large.centroid.data(), st_large.cfg.d_fs, st_large.cfg.bits, qp);
        const uint32_t m = st_large.arena.scoreBlock32(0, qp, std::numeric_limits<float>::infinity(), est32);
        assert(std::popcount(m) == 4);
        for (int l = 0; l < 32; ++l) {
            if (st_large.arena.nbrIds(0)[l] != UINT32_MAX) assert(std::isfinite(est32[l]));
        }
        (void)m;
    }

    // 7. prepare_query_fs SIMD parity vs naive reference (bits={1,2,4}, aligned & unaligned d_fs, zero vector)
    {
        auto ref_prepare_query_fs = [](const float* q_rot, const float* centroid, int d_fs, int bits, QueryPrepFS& qp,
                                       float q_norm_sq_override) {
            qp.d_fs = d_fs;
            qp.bits = bits;
            qp.n_groups = fs_n_groups(d_fs, bits);
            qp.q_centered.resize(static_cast<size_t>(d_fs));
            double nsq = 0.0;
            for (int d = 0; d < d_fs; ++d) {
                const float v = q_rot[d] - (centroid ? centroid[d] : 0.0f);
                qp.q_centered[static_cast<size_t>(d)] = v;
                nsq += static_cast<double>(v) * v;
            }
            qp.q_norm_sq = (q_norm_sq_override >= 0.0f) ? q_norm_sq_override : static_cast<float>(nsq);
            const int n_groups = qp.n_groups;
            std::vector<float> tbl(static_cast<size_t>(n_groups) * 16u, 0.0f);
            std::vector<float> gmin(static_cast<size_t>(n_groups), 0.0f);
            float max_span = 0.0f;
            double bias_sum = 0.0;
            for (int g = 0; g < n_groups; ++g) {
                float* tg = tbl.data() + static_cast<size_t>(g) * 16u;
                float lo = std::numeric_limits<float>::max();
                float hi = std::numeric_limits<float>::lowest();
                if (bits == 4) {
                    const float qv = (g < d_fs) ? qp.q_centered[static_cast<size_t>(g)] : 0.0f;
                    for (int c = 0; c < 16; ++c) {
                        const float val = qv * static_cast<float>(2 * c - 15);
                        tg[c] = val;
                        lo = std::min(lo, val);
                        hi = std::max(hi, val);
                    }
                } else if (bits == 2) {
                    const int base = g * 2;
                    const float q0 = (base < d_fs) ? qp.q_centered[static_cast<size_t>(base)] : 0.0f;
                    const float q1 = (base + 1 < d_fs) ? qp.q_centered[static_cast<size_t>(base + 1)] : 0.0f;
                    for (int nib = 0; nib < 16; ++nib) {
                        const float o0 = static_cast<float>(2 * (nib & 3) - 3);
                        const float o1 = static_cast<float>(2 * ((nib >> 2) & 3) - 3);
                        const float val = q0 * o0 + q1 * o1;
                        tg[nib] = val;
                        lo = std::min(lo, val);
                        hi = std::max(hi, val);
                    }
                } else {
                    const int base = g * 4;
                    float q4[4] = {};
                    for (int k = 0; k < 4; ++k) {
                        if (base + k < d_fs) q4[k] = qp.q_centered[static_cast<size_t>(base + k)];
                    }
                    for (int nib = 0; nib < 16; ++nib) {
                        float val = 0.0f;
                        for (int k = 0; k < 4; ++k) val += q4[k] * (((nib >> k) & 1) ? 1.0f : -1.0f);
                        tg[nib] = val;
                        lo = std::min(lo, val);
                        hi = std::max(hi, val);
                    }
                }
                gmin[static_cast<size_t>(g)] = lo;
                bias_sum += static_cast<double>(lo);
                max_span = std::max(max_span, hi - lo);
            }
            qp.lut.assign(static_cast<size_t>(n_groups) * 16u, uint8_t{0});
            if (max_span <= 1e-12f) {
                qp.q_scale = 0.0f;
                qp.lut_bias = static_cast<float>(bias_sum);
                qp.q_scale_m2 = 0.0f;
                qp.lut_bias_m2 = -2.0f * qp.lut_bias;
                return;
            }
            qp.q_scale = max_span / 255.0f;
            qp.lut_bias = static_cast<float>(bias_sum);
            qp.q_scale_m2 = -2.0f * qp.q_scale;
            qp.lut_bias_m2 = -2.0f * qp.lut_bias;
            const float inv_s = 255.0f / max_span;
            for (int g = 0; g < n_groups; ++g) {
                const float* tg = tbl.data() + static_cast<size_t>(g) * 16u;
                const float lo = gmin[static_cast<size_t>(g)];
                uint8_t* gl = qp.lut.data() + static_cast<size_t>(g) * 16u;
                for (int nib = 0; nib < 16; ++nib) {
                    const int qi = static_cast<int>(std::lround((tg[nib] - lo) * inv_s));
                    gl[nib] = static_cast<uint8_t>(std::clamp(qi, 0, 255));
                }
            }
        };
        auto check_qp = [](const QueryPrepFS& a, const QueryPrepFS& b) {
            assert(a.d_fs == b.d_fs && a.bits == b.bits && a.n_groups == b.n_groups);
            assert(std::fabs(a.q_norm_sq - b.q_norm_sq) <= 1e-4f * (1.0f + std::fabs(b.q_norm_sq)));
            assert(std::fabs(a.q_scale - b.q_scale) <= 1e-5f * (1.0f + std::fabs(b.q_scale)));
            assert(std::fabs(a.lut_bias - b.lut_bias) <= 1e-4f * (1.0f + std::fabs(b.lut_bias)));
            assert(std::fabs(a.q_scale_m2 - b.q_scale_m2) <= 1e-5f * (1.0f + std::fabs(b.q_scale_m2)));
            assert(std::fabs(a.lut_bias_m2 - b.lut_bias_m2) <= 1e-4f * (1.0f + std::fabs(b.lut_bias_m2)));
            assert(a.q_centered.size() == b.q_centered.size());
            for (size_t i = 0; i < a.q_centered.size(); ++i) {
                assert(std::fabs(a.q_centered[i] - b.q_centered[i]) <= 1e-6f);
            }
            assert(a.lut.size() == b.lut.size());
            for (size_t i = 0; i < a.lut.size(); ++i) {
                const int diff = std::abs(static_cast<int>(a.lut[i]) - static_cast<int>(b.lut[i]));
                assert(diff <= 1);
                (void)diff;
            }
            (void)a;
            (void)b;
        };
        for (int bits : {1, 2, 4}) {
            for (int d_fs : {1, 3, 7, 8, 15, 16, 17, 64, 128, 256, 384}) {
                std::vector<float> q(static_cast<size_t>(d_fs)), cent(static_cast<size_t>(d_fs));
                for (int d = 0; d < d_fs; ++d) {
                    q[static_cast<size_t>(d)] = nd(rng);
                    cent[static_cast<size_t>(d)] = nd(rng) * 0.5f;
                }
                for (int mode = 0; mode < 3; ++mode) {
                    const float* cp = (mode == 0) ? nullptr : cent.data();
                    const float ovr = (mode == 2) ? 12.34f : -1.0f;
                    QueryPrepFS qp_ref, qp_s, qp_d;
                    ref_prepare_query_fs(q.data(), cp, d_fs, bits, qp_ref, ovr);
                    prepare_query_fs_scalar(q.data(), cp, d_fs, bits, qp_s, ovr);
                    prepare_query_fs(q.data(), cp, d_fs, bits, qp_d, ovr);
                    check_qp(qp_s, qp_ref);
                    check_qp(qp_d, qp_ref);
#if defined(__AVX2__)
                    QueryPrepFS qp_a2;
                    prepare_query_fs_avx2(q.data(), cp, d_fs, bits, qp_a2, ovr);
                    check_qp(qp_a2, qp_s);
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
                    QueryPrepFS qp_a5;
                    prepare_query_fs_avx512(q.data(), cp, d_fs, bits, qp_a5, ovr);
                    check_qp(qp_a5, qp_s);
#endif
                }
                // Zero-vector edge case (max_span == 0)
                std::vector<float> z(static_cast<size_t>(d_fs), 0.0f);
                QueryPrepFS qz_ref, qz_d;
                ref_prepare_query_fs(z.data(), nullptr, d_fs, bits, qz_ref, -1.0f);
                prepare_query_fs(z.data(), nullptr, d_fs, bits, qz_d, -1.0f);
                check_qp(qz_d, qz_ref);
                for (uint8_t b : qz_d.lut) assert(b == 0);
            }
        }
    }

    // 8. rerank_fs_fp16_early_exit parity vs full exact eval_fp16_metric across L2/Angular/IP & stack/heap sizes
    {
        const int N = 1200;
        for (int D : {128, 256, 384, 768}) {
            std::vector<float> q(static_cast<size_t>(D));
            double qnsq = 0.0;
            for (int d = 0; d < D; ++d) {
                q[static_cast<size_t>(d)] = nd(rng);
                qnsq += static_cast<double>(q[static_cast<size_t>(d)]) * q[static_cast<size_t>(d)];
            }
            const float qinv = 1.0f / static_cast<float>(std::sqrt(qnsq));
            for (int d = 0; d < D; ++d) q[static_cast<size_t>(d)] *= qinv;

            std::vector<uint16_t> raw_fp16(static_cast<size_t>(N) * static_cast<size_t>(D));
            for (int i = 0; i < N; ++i) {
                std::vector<float> row(static_cast<size_t>(D));
                double nsq = 0.0;
                for (int d = 0; d < D; ++d) {
                    row[static_cast<size_t>(d)] = nd(rng);
                    nsq += static_cast<double>(row[static_cast<size_t>(d)]) * row[static_cast<size_t>(d)];
                }
                const float inv = 1.0f / static_cast<float>(std::sqrt(nsq));
                for (int d = 0; d < D; ++d) {
                    raw_fp16[static_cast<size_t>(i) * static_cast<size_t>(D) + static_cast<size_t>(d)] =
                        ArcFlare::float_to_fp16(row[static_cast<size_t>(d)] * inv);
                }
            }
            // Plant a few close unit-normalized neighbors so early exits trigger reliably for both L2 and Angular.
            for (int p = 0; p < 12; ++p) {
                const int id = 50 + p * 7;
                std::vector<float> row(static_cast<size_t>(D));
                double nsq = 0.0;
                for (int d = 0; d < D; ++d) {
                    const float v = q[static_cast<size_t>(d)] + 0.01f * static_cast<float>(p + 1) * nd(rng);
                    row[static_cast<size_t>(d)] = v;
                    nsq += static_cast<double>(v) * v;
                }
                const float inv = 1.0f / static_cast<float>(std::sqrt(nsq));
                for (int d = 0; d < D; ++d) {
                    raw_fp16[static_cast<size_t>(id) * static_cast<size_t>(D) + static_cast<size_t>(d)] =
                        ArcFlare::float_to_fp16(row[static_cast<size_t>(d)] * inv);
                }
            }

            ArcFlare::BeamPool lp;
            lp.reset(N, N);
            for (int i = 0; i < N; ++i) lp.insert(static_cast<uint32_t>(i), static_cast<float>(i) * 0.001f);

            for (int metric = 0; metric < 3; ++metric) {
                const bool is_ang = (metric == 1);
                const bool is_ip = (metric == 2);
                for (int k : {10, 17}) {
                    for (int n_rr : {7, 12, 64, 1100}) {
                        if (n_rr == 1100 && D > 384) continue;
                        if (n_rr == 1100 && k == 17) continue;
                        std::vector<ArcFlare::SearchResult> got, ref;
                        uint64_t ee = 0;
                        rerank_fs_fp16_early_exit(q.data(), raw_fp16.data(), static_cast<size_t>(D), is_ang, is_ip, lp,
                                                  k, n_rr, got, ee);
                        const int actual_rr = std::min(n_rr, lp.size_);
                        ref.reserve(static_cast<size_t>(actual_rr));
                        for (int r = 0; r < actual_rr; ++r) {
                            const uint32_t rid = ArcFlare::BeamPool::rawid(lp.ids_[r]);
                            const float ed = ArcFlare::eval_fp16_metric(
                                q.data(), raw_fp16.data() + static_cast<size_t>(rid) * static_cast<size_t>(D), D,
                                is_ang, is_ip);
                            ref.push_back(ArcFlare::SearchResult{rid, ed, lp.dists_[r]});
                        }
                        std::sort(ref.begin(), ref.end(),
                                  [](const ArcFlare::SearchResult& a, const ArcFlare::SearchResult& b) {
                                      return a.distance < b.distance;
                                  });
                        const int exp_k = std::min(k, actual_rr);
                        assert(static_cast<int>(got.size()) == exp_k);
                        for (int i = 0; i < exp_k; ++i) {
                            assert(got[static_cast<size_t>(i)].id == ref[static_cast<size_t>(i)].id);
                            assert(std::fabs(got[static_cast<size_t>(i)].distance -
                                             ref[static_cast<size_t>(i)].distance) <= 1e-4f);
                        }
                        if (is_ip) assert(ee == 0u);
                        (void)ee;
                        (void)exp_k;
                    }
                }
            }
        }
        // Verify early exits actually trigger for L2 & Angular at D=384 when close vectors are present.
        {
            const int D = 384;
            std::vector<float> q(static_cast<size_t>(D));
            double qnsq = 0.0;
            for (int d = 0; d < D; ++d) {
                q[static_cast<size_t>(d)] = nd(rng);
                qnsq += static_cast<double>(q[static_cast<size_t>(d)]) * q[static_cast<size_t>(d)];
            }
            const float qinv = 1.0f / static_cast<float>(std::sqrt(qnsq));
            for (int d = 0; d < D; ++d) q[static_cast<size_t>(d)] *= qinv;
            std::vector<uint16_t> raw_fp16(static_cast<size_t>(128) * static_cast<size_t>(D));
            for (int i = 0; i < 128; ++i) {
                double nsq = 0.0;
                std::vector<float> row(static_cast<size_t>(D));
                for (int d = 0; d < D; ++d) {
                    row[static_cast<size_t>(d)] = (i < 16) ? q[static_cast<size_t>(d)] : nd(rng);
                    nsq += static_cast<double>(row[static_cast<size_t>(d)]) * row[static_cast<size_t>(d)];
                }
                const float inv = 1.0f / static_cast<float>(std::sqrt(nsq));
                for (int d = 0; d < D; ++d) {
                    raw_fp16[static_cast<size_t>(i) * static_cast<size_t>(D) + static_cast<size_t>(d)] =
                        ArcFlare::float_to_fp16(row[static_cast<size_t>(d)] * inv);
                }
            }
            ArcFlare::BeamPool lp;
            lp.reset(128, 128);
            for (int i = 0; i < 128; ++i) lp.insert(static_cast<uint32_t>(i), static_cast<float>(i) * 0.01f);
            std::vector<ArcFlare::SearchResult> out;
            uint64_t ee_l2 = 0, ee_ang = 0, ee_ip = 0;
            rerank_fs_fp16_early_exit(q.data(), raw_fp16.data(), static_cast<size_t>(D), false, false, lp, 10, 128, out,
                                      ee_l2);
            rerank_fs_fp16_early_exit(q.data(), raw_fp16.data(), static_cast<size_t>(D), true, false, lp, 10, 128, out,
                                      ee_ang);
            rerank_fs_fp16_early_exit(q.data(), raw_fp16.data(), static_cast<size_t>(D), false, true, lp, 10, 128, out,
                                      ee_ip);
            assert(ee_l2 > 0u);
            assert(ee_ang > 0u);
            assert(ee_ip == 0u);
            (void)ee_l2;
            (void)ee_ang;
            (void)ee_ip;
        }
    }

    printf("[test_phase3_kernel] wht64_avx2 + RaBitQFS (1/2/4b, FP16/FP32, M0>32, VNNI, res_norm, prep_simd, rr_ee) "
           "ok (isa=%s)\n",
           kernel_isa());
}

static void test_rabitq_fs_proj_outlier_and_ef_lt_k() {
    std::mt19937 rng(98765);
    std::normal_distribution<float> nd(0.0f, 0.1f);

    // 1. Sparse outlier query parity (1..32 outliers) and >32-outlier fallback to FP32.
    {
        const int D = 512, d_fs = 256, N = 600;
        std::vector<float> data(static_cast<size_t>(N) * static_cast<size_t>(D));
        for (float& x : data) x = nd(rng);
        FusedProjFS proj;
        proj.init_pca_orth(data.data(), static_cast<size_t>(N), D, d_fs);
        assert(proj.initialized);

        // 3 huge outliers: amax * D >> 32 * sum_abs
        std::vector<float> q_out(static_cast<size_t>(D));
        for (float& x : q_out) x = nd(rng);
        q_out[7] = 100.0f;
        q_out[123] = -150.0f;
        q_out[409] = 120.0f;

        std::vector<float> pf(d_fs), pi_s(d_fs), pi_d(d_fs);
        float nsq_f = 0.0f, nsq_s = 0.0f, nsq_d = 0.0f;
        proj.project_f32(q_out.data(), D, pf.data(), nsq_f);
        proj.project_i8_scalar(q_out.data(), D, pi_s.data(), nsq_s);
        proj.project_i8(q_out.data(), D, pi_d.data(), nsq_d);

        assert(std::fabs(nsq_f - nsq_s) <= 1e-3f * (1.0f + nsq_f));
        assert(std::fabs(nsq_f - nsq_d) <= 1e-3f * (1.0f + nsq_f));
        double dot = 0.0, nf = 0.0, ni = 0.0;
        for (int r = 0; r < d_fs; ++r) {
            assert(std::fabs(pi_s[r] - pi_d[r]) <= 1e-3f * (1.0f + std::fabs(pi_s[r])));
            dot += static_cast<double>(pf[r]) * pi_d[r];
            nf += static_cast<double>(pf[r]) * pf[r];
            ni += static_cast<double>(pi_d[r]) * pi_d[r];
        }
        const double cos_sim = dot / std::sqrt(nf * ni);
        assert(cos_sim > 0.999);
        (void)cos_sim;

        // >32 outliers: must satisfy amax * D > 32 * sum_abs and fall back cleanly to exact project_f32.
        const int D2 = 2048, d_fs2 = 256, N2 = 32;
        std::vector<float> data2(static_cast<size_t>(N2) * static_cast<size_t>(D2));
        for (float& x : data2) x = nd(rng);
        FusedProjFS proj2;
        proj2.init_pca_orth(data2.data(), static_cast<size_t>(N2), D2, d_fs2);
        std::vector<float> q_many(static_cast<size_t>(D2), 0.001f);
        for (int i = 0; i < 40; ++i) q_many[static_cast<size_t>(i * 47)] = 50.0f;
        std::vector<float> pf2(d_fs2), pi_d2(d_fs2);
        float nsq_f2 = 0.0f, nsq_d2 = 0.0f;
        proj2.project_f32(q_many.data(), D2, pf2.data(), nsq_f2);
        proj2.project_i8(q_many.data(), D2, pi_d2.data(), nsq_d2);
        for (int r = 0; r < d_fs2; ++r) {
            assert(std::fabs(pf2[r] - pi_d2[r]) <= 1e-4f * (1.0f + std::fabs(pf2[r])));
        }
    }

    // 2. search_rabitq_fs_single & search_rabitq_fs_batch4 with ef = 8 < k = 100.
    {
        const int N = 200, D = 128, deg = 16;
        std::vector<std::vector<float>> vecs(static_cast<size_t>(N), std::vector<float>(static_cast<size_t>(D)));
        for (auto& row : vecs)
            for (float& x : row) x = nd(rng);
        std::vector<std::vector<uint32_t>> adj(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) {
            adj[static_cast<size_t>(i)].reserve(static_cast<size_t>(deg));
            for (int j = 1; j <= deg; ++j) adj[static_cast<size_t>(i)].push_back(static_cast<uint32_t>((i + j) % N));
        }

        RaBitQFSStore st;
        st.build(
            static_cast<size_t>(N), D,
            [&](uint32_t id, float* dst) { std::memcpy(dst, vecs[id].data(), static_cast<size_t>(D) * sizeof(float)); },
            [&](uint32_t id) { return adj[id].size(); },
            [&](uint32_t id, const uint32_t*& ptr, size_t& len) {
                ptr = adj[id].data();
                len = adj[id].size();
            },
            [&](uint32_t id) { return id < 8; }, 0, 0, 0, true);
        assert(st.ready());

        FsSearchOptions opt;
        opt.k = 100;
        opt.ef = 8;
        opt.rerank_n = 0;

        // Single query
        {
            std::vector<uint8_t> vis(static_cast<size_t>(N), 0);
            ArcFlare::BeamPool lp;
            FsSearchStats stats;
            int got = 0;
            search_rabitq_fs_single(
                st, vecs[0].data(), D, opt, lp,
                [&](uint32_t id) {
                    if (vis[id]) return true;
                    vis[id] = 1;
                    return false;
                },
                [&](const QueryPrepFS& qp, ArcFlare::BeamPool& pool) {
                    vis[0] = 1;
                    pool.insert(0, st.upper_fs_codes.hasNode(0) ? st.upper_fs_codes.scoreNode(0, qp) : 0.0f);
                },
                [&](const ArcFlare::BeamPool& pool, int /*rr_n*/, bool /*skip*/, FsSearchStats& /*s*/) {
                    got = pool.size_;
                },
                stats);
            assert(stats.visits <= 8u);
            assert(got > 0);
            (void)got;
        }

        // Batch4
        {
            const float* q4[4] = {vecs[0].data(), vecs[1].data(), vecs[2].data(), vecs[3].data()};
            ArcFlare::BeamPool lps[4];
            ArcFlare::BeamPool* lp4[4] = {&lps[0], &lps[1], &lps[2], &lps[3]};
            std::vector<uint8_t> vis4[4];
            for (int g = 0; g < 4; ++g) vis4[g].assign(static_cast<size_t>(N), 0);
            FsSearchStats st4[4];
            int got4[4] = {};
            search_rabitq_fs_batch4(
                st, q4, D, opt, lp4,
                [&](int g, uint32_t id) {
                    if (vis4[g][id]) return true;
                    vis4[g][id] = 1;
                    return false;
                },
                [&](int g, const QueryPrepFS& qp, ArcFlare::BeamPool& pool) {
                    const uint32_t sid = static_cast<uint32_t>(g);
                    vis4[g][sid] = 1;
                    pool.insert(sid, st.upper_fs_codes.hasNode(sid) ? st.upper_fs_codes.scoreNode(sid, qp) : 0.0f);
                },
                [&](int g, const ArcFlare::BeamPool& pool, int /*rr_n*/, bool /*skip*/, FsSearchStats& /*s*/) {
                    got4[g] = pool.size_;
                },
                st4);
            for (int g = 0; g < 4; ++g) {
                assert(st4[g].visits <= 8u);
                assert(got4[g] > 0);
                (void)got4[g];
            }
        }
    }

    printf("[test_phase3_kernel] FusedProjFS outlier split + RaBitQFS ef<k ok (isa=%s)\n", kernel_isa());
}

int main() {
    test_wht64_and_rabitq_fs();
    test_rabitq_fs_proj_outlier_and_ef_lt_k();
    return 0;
}
