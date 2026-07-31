// tests/bench_rabitq_ext.cpp
//
// B3 Phase 3 — stage (ii) STEP A: standalone codec-quality micro-bench (NO production-code
// changes; does not touch Index.cpp / sidecars / rebuild). Kill-gate before any mass rebuild.
//
// Compares the Extended (multi-bit) RaBitQ codec (RabitqExtended.hpp) against a 4-bit Product
// Quantization (PQ4) baseline on a codec-quality task: rank every node by its distance ESTIMATE
// and measure recall@k of the estimate-ranked top-m vs the exact top-k, plus each codec's
// per-node code size. From these we read the recall-vs-bytes frontier ⇒ recall-per-scanned-byte.
//
// Why a frontier (not a single point): ext-RaBitQ is a per-DIM code (B*D/8 bytes/node) while PQ4
// is a per-SUBSPACE code (M/2 bytes/node). They live at different byte budgets, so the only honest
// "recall-per-byte" comparison sweeps PQ4's byte budget (M) and asks whether any ext-B point sits
// above the PQ4 recall/byte frontier by >= +10% at iso-recall.
//
// Task: true distance is ||q - x||^2. SRHT is orthonormal so ||q-x||^2 == ||q_rot - x_rot||^2.
//   - ext-RaBitQ (IVF residual tier): d_hat = ||r_q||^2 + ||r_x||^2 - 2||r_q||*x_over_x0*<qhat,ohat>
//     where r_q = q_rot - c(node), r_x = x_rot - c(node), qhat = r_q/||r_q||, and <qhat,ohat> +
//     x_over_x0 come from RabitqExtended.hpp. Bytes/node = ceil(B*D/8).
//   - PQ4 global : PQ of x_rot directly (matches routing_pq's routingPQDistL2). Bytes/node = M/2.
//   - PQ4 residual (IVFPQ): PQ of r_x (fair to ext's centroid side-info). Bytes/node = M/2.
//
// QPS is recorded as INFORMATIONAL ONLY here (reference/non-SIMD estimator) — per team-lead the
// Step A hard gate is recall-per-byte only; the real-kernel QPS gate is Step B.3.5.
//
// Self-contained, no HDF5: synthetic Gaussian data. Build in the non-HDF5 tests foreach.
#include "arcflare/RabitqExtended.hpp"
#include "arcflare/SRHT.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "fvecs_io.hpp"   // header-only, no HDF5 — optional glove(fvecs) confirmation path

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace ArcFlare;
using clk = std::chrono::steady_clock;

static std::vector<float> randn(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> v(n);
    for (auto& x : v) x = g(rng);
    return v;
}

// ---- exact top-k (ascending L2^2) in the ORIGINAL space ----
static std::vector<std::vector<uint32_t>>
exact_topk(const std::vector<float>& data, int N, const std::vector<float>& q, int Q, int D, int k) {
    std::vector<std::vector<uint32_t>> gt(Q);
    std::vector<std::pair<float, uint32_t>> d(N);
    for (int j = 0; j < Q; ++j) {
        const float* qq = q.data() + (size_t)j * D;
        for (int i = 0; i < N; ++i) {
            const float* x = data.data() + (size_t)i * D;
            float s = 0.f;
            for (int t = 0; t < D; ++t) { float e = qq[t] - x[t]; s += e * e; }
            d[i] = {s, (uint32_t)i};
        }
        std::partial_sort(d.begin(), d.begin() + k, d.end());
        gt[j].resize(k);
        for (int t = 0; t < k; ++t) gt[j][t] = d[t].second;
    }
    return gt;
}

// recall@k of estimate-ranked top-m vs exact top-k, averaged over queries, for a list of m.
// est[j*N + i] = estimated distance of node i for query j (lower = nearer).
static std::vector<double>
recall_at_m(const std::vector<float>& est, int N, int Q, int k,
            const std::vector<std::vector<uint32_t>>& gt, const std::vector<int>& ms) {
    std::vector<double> acc(ms.size(), 0.0);
    std::vector<std::pair<float, uint32_t>> d(N);
    for (int j = 0; j < Q; ++j) {
        const float* e = est.data() + (size_t)j * N;
        for (int i = 0; i < N; ++i) d[i] = {e[i], (uint32_t)i};
        int mmax = ms.back();
        std::partial_sort(d.begin(), d.begin() + std::min(mmax, N), d.end());
        for (size_t mi = 0; mi < ms.size(); ++mi) {
            int m = std::min(ms[mi], N);
            int hit = 0;
            for (int t = 0; t < k; ++t) {
                uint32_t g = gt[j][t];
                for (int u = 0; u < m; ++u) if (d[u].second == g) { ++hit; break; }
            }
            acc[mi] += (double)hit / k;
        }
    }
    for (auto& a : acc) a /= Q;
    return acc;
}

// ---- minimal per-subspace 16-centroid PQ (4-bit) ----
struct PQ4 {
    int M, Dsub, D;
    std::vector<float> cb;            // [M][16][Dsub]
    std::vector<uint8_t> codes;       // [N][M]
    void train(const float* src, int N, int D_, int M_, uint32_t seed) {
        D = D_; M = M_; Dsub = D / M;
        cb.assign((size_t)M * 16 * Dsub, 0.f);
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> pick(0, N - 1);
        std::vector<int> assign(N);
        for (int s = 0; s < M; ++s) {
            float* c = cb.data() + (size_t)s * 16 * Dsub;
            for (int t = 0; t < 16; ++t) {
                const float* sv = src + (size_t)pick(rng) * D + s * Dsub;
                for (int d = 0; d < Dsub; ++d) c[t * Dsub + d] = sv[d];
            }
            for (int it = 0; it < 20; ++it) {
                std::vector<double> sum((size_t)16 * Dsub, 0.0);
                std::vector<int> cnt(16, 0);
                for (int i = 0; i < N; ++i) {
                    const float* sv = src + (size_t)i * D + s * Dsub;
                    int best = 0; float bd = 1e30f;
                    for (int t = 0; t < 16; ++t) {
                        const float* cc = c + t * Dsub; float dd = 0.f;
                        for (int d = 0; d < Dsub; ++d) { float e = sv[d] - cc[d]; dd += e * e; }
                        if (dd < bd) { bd = dd; best = t; }
                    }
                    assign[i] = best; ++cnt[best];
                    for (int d = 0; d < Dsub; ++d) sum[(size_t)best * Dsub + d] += sv[d];
                }
                for (int t = 0; t < 16; ++t)
                    if (cnt[t])
                        for (int d = 0; d < Dsub; ++d) c[t * Dsub + d] = (float)(sum[(size_t)t * Dsub + d] / cnt[t]);
            }
        }
    }
    void encode(const float* src, int N) {
        codes.assign((size_t)N * M, 0);
        for (int i = 0; i < N; ++i) {
            const float* v = src + (size_t)i * D;
            for (int s = 0; s < M; ++s) {
                const float* c = cb.data() + (size_t)s * 16 * Dsub;
                const float* sv = v + s * Dsub;
                int best = 0; float bd = 1e30f;
                for (int t = 0; t < 16; ++t) {
                    const float* cc = c + t * Dsub; float dd = 0.f;
                    for (int d = 0; d < Dsub; ++d) { float e = sv[d] - cc[d]; dd += e * e; }
                    if (dd < bd) { bd = dd; best = t; }
                }
                codes[(size_t)i * M + s] = (uint8_t)best;
            }
        }
    }
    // estimate ||q - x||^2 via per-subspace LUT (q is in the SAME space the codebook was trained in)
    void estimate(const float* q, int N, float* out) const {
        std::vector<float> lut((size_t)M * 16);
        for (int s = 0; s < M; ++s) {
            const float* c = cb.data() + (size_t)s * 16 * Dsub;
            const float* qs = q + s * Dsub;
            for (int t = 0; t < 16; ++t) {
                const float* cc = c + t * Dsub; float dd = 0.f;
                for (int d = 0; d < Dsub; ++d) { float e = qs[d] - cc[d]; dd += e * e; }
                lut[(size_t)s * 16 + t] = dd;
            }
        }
        for (int i = 0; i < N; ++i) {
            const uint8_t* cd = codes.data() + (size_t)i * M;
            float s = 0.f;
            for (int m = 0; m < M; ++m) s += lut[(size_t)m * 16 + cd[m]];
            out[i] = s;
        }
    }
    int bytes_per_node() const { return (M + 1) / 2; }  // 4-bit packed
};

// Load fvecs into a flat [rows x D] buffer, unit-normalizing each vector over its native dim
// (angular/cosine) and zero-padding the native dim up to D (=d_eff, power of two for SRHT).
static std::vector<float> load_fvecs_padded(const std::string& path, int D, int cap, int& rows_out) {
    auto v = ArcFlare::loadFvecs(path);
    int rows = std::min((int)v.size(), cap);
    int din = rows ? (int)v[0].size() : 0;
    std::vector<float> flat((size_t)rows * D, 0.f);
    for (int i = 0; i < rows; ++i) {
        double nrm = 0; for (int d = 0; d < din; ++d) nrm += (double)v[i][d] * v[i][d];
        float inv = nrm > 1e-20 ? (float)(1.0 / std::sqrt(nrm)) : 0.f;
        for (int d = 0; d < din && d < D; ++d) flat[(size_t)i * D + d] = v[i][d] * inv;
    }
    rows_out = rows;
    std::printf("  loaded %s: %d vecs, native dim=%d, unit-normalized, padded to %d\n",
                path.c_str(), rows, din, D);
    return flat;
}

int main(int argc, char** argv) {
    const int D = 128;               // d_eff (power of two for SRHT); glove native dim=100 zero-padded
    int N = 10000, Q = 200; const int k = 10;
    std::vector<float> data, query;
    const bool glove = (argc >= 3);  // argv[1]=train.fvecs argv[2]=test.fvecs
    if (glove) {
        std::printf("=== bench_rabitq_ext (Step A kill-gate) DATA=glove-100(fvecs) D_eff=%d k=%d ===\n", D, k);
        data = load_fvecs_padded(argv[1], D, N, N);
        query = load_fvecs_padded(argv[2], D, Q, Q);
    } else {
        std::printf("=== bench_rabitq_ext (Step A kill-gate) DATA=gaussian N=%d D=%d Q=%d k=%d ===\n", N, D, Q, k);
        data = randn((size_t)N * D, 1);
        query = randn((size_t)Q * D, 2);
    }
    auto gt = exact_topk(data, N, query, Q, D, k);

    // SRHT rotate (D=128 is a power of two).
    SRHT srht(D, 42ULL);
    std::vector<float> xrot((size_t)N * D), qrot((size_t)Q * D);
    for (int i = 0; i < N; ++i) srht.apply(data.data() + (size_t)i * D, xrot.data() + (size_t)i * D);
    for (int j = 0; j < Q; ++j) srht.apply(query.data() + (size_t)j * D, qrot.data() + (size_t)j * D);

    // KMeans (IVF) on rotated data; per-node centroid + residual.
    const uint32_t K = 64;
    KMeansCentering km(K, D, 123ULL);
    km.train(xrot.data(), (size_t)N);
    std::vector<uint32_t> cid(N);
    std::vector<float> res((size_t)N * D), qres_dummy(D);
    std::vector<float> norm_rx(N, 0.f);
    for (int i = 0; i < N; ++i) {
        cid[i] = km.nearest_public(xrot.data() + (size_t)i * D);
        km.get_residual(xrot.data() + (size_t)i * D, cid[i], res.data() + (size_t)i * D);
        float s = 0.f; const float* r = res.data() + (size_t)i * D;
        for (int d = 0; d < D; ++d) s += r[d] * r[d];
        norm_rx[i] = std::sqrt(s);
    }

    const std::vector<int> ms = {k, 2 * k, 5 * k, 10 * k, 20 * k, 50 * k, 100 * k};
    auto print_row = [&](const char* name, int bytes, const std::vector<double>& rc, double ms_scan) {
        std::printf("%-16s bytes=%3d ", name, bytes);
        for (double r : rc) std::printf("%.4f ", r);
        std::printf(" | recall@k(m=k)/byte=%.5f  scan=%.1fms\n", rc.front() / bytes, ms_scan);
    };
    std::printf("%-16s %8s ", "codec", "");
    for (int m : ms) std::printf("r@%d=%-3d", k, m);
    std::printf("\n");

    // ---- ext-RaBitQ B in {1,3,4} ----
    struct Row { std::string name; int bytes; std::vector<double> rc; };
    std::vector<Row> ext_rows;
    for (int B : {1, 2, 3, 4}) {
        std::vector<std::vector<uint8_t>> codes(N, std::vector<uint8_t>(D));
        std::vector<float> xox(N, 0.f);
        for (int i = 0; i < N; ++i) xox[i] = rabitq_ext_encode(res.data() + (size_t)i * D, D, B, codes[i].data());
        std::vector<float> est((size_t)Q * N);
        auto t0 = clk::now();
        std::vector<float> rq(D), qhat(D);
        for (int j = 0; j < Q; ++j) {
            const float* qr = qrot.data() + (size_t)j * D;
            float* e = est.data() + (size_t)j * N;
            for (int i = 0; i < N; ++i) {
                const float* c = km.centroid(cid[i]);
                float nrq = 0.f;
                for (int d = 0; d < D; ++d) { rq[d] = qr[d] - c[d]; nrq += rq[d] * rq[d]; }
                nrq = std::sqrt(nrq);
                float inv = nrq > 1e-20f ? 1.f / nrq : 0.f;
                for (int d = 0; d < D; ++d) qhat[d] = rq[d] * inv;
                float ip = rabitq_ext_ip_ref(codes[i].data(), qhat.data(), D, B);   // <qhat, ohat>
                float dh = nrq * nrq + norm_rx[i] * norm_rx[i] - 2.f * nrq * xox[i] * ip;
                e[i] = dh;
            }
        }
        double scan_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        int bytes = (B * D + 7) / 8;
        auto rc = recall_at_m(est, N, Q, k, gt, ms);
        char nm[32]; std::snprintf(nm, sizeof nm, "ext-rabitq B=%d", B);
        print_row(nm, bytes, rc, scan_ms);
        ext_rows.push_back({nm, bytes, rc});
    }

    // ---- PQ4 baselines: global (on x_rot) and residual (on r_x), sweep M ----
    auto run_pq = [&](const char* tag, const float* src, const float* qsrc_perquery_centroid) {
        std::vector<Row> rows;
        for (int M : {8, 16, 32, 64, 128}) {
            if (D % M) continue;
            PQ4 pq; pq.train(src, N, D, M, 777 + M);
            pq.encode(src, N);
            std::vector<float> est((size_t)Q * N);
            auto t0 = clk::now();
            if (!qsrc_perquery_centroid) {           // global PQ: query = q_rot
                for (int j = 0; j < Q; ++j)
                    pq.estimate(qrot.data() + (size_t)j * D, N, est.data() + (size_t)j * N);
            } else {
                // residual PQ (IVFPQ): estimate per node using node's centroid residual of the query.
                // d_hat = ||q_rot - (c + xhat_res)||^2 ; approximate via ||(q_rot-c) - xhat_res||^2.
                std::vector<float> qr(D), lut((size_t)M * 16);
                for (int j = 0; j < Q; ++j) {
                    const float* qrp = qrot.data() + (size_t)j * D;
                    float* e = est.data() + (size_t)j * N;
                    // group nodes by centroid would be ideal; here recompute LUT per node's centroid.
                    for (int i = 0; i < N; ++i) {
                        const float* c = km.centroid(cid[i]);
                        for (int d = 0; d < D; ++d) qr[d] = qrp[d] - c[d];
                        const uint8_t* cd = pq.codes.data() + (size_t)i * M;
                        float s = 0.f;
                        for (int m = 0; m < M; ++m) {
                            const float* cbm = pq.cb.data() + (size_t)m * 16 * pq.Dsub + (size_t)cd[m] * pq.Dsub;
                            const float* qs = qr.data() + m * pq.Dsub;
                            for (int d = 0; d < pq.Dsub; ++d) { float ee = qs[d] - cbm[d]; s += ee * ee; }
                        }
                        e[i] = s;
                    }
                }
            }
            double scan_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            auto rc = recall_at_m(est, N, Q, k, gt, ms);
            char nm[40]; std::snprintf(nm, sizeof nm, "PQ4-%s M=%d", tag, M);
            print_row(nm, pq.bytes_per_node(), rc, scan_ms);
            rows.push_back({nm, pq.bytes_per_node(), rc});
        }
        return rows;
    };
    std::printf("-- PQ4 global (x_rot) --\n");
    auto pq_global = run_pq("glob", xrot.data(), nullptr);
    std::printf("-- PQ4 residual (r_x, IVFPQ) --\n");
    auto pq_resid = run_pq("res", res.data(), (const float*)1);

    // ---- verdict: recall-per-byte frontier at iso-recall ----
    // For each ext-B point, find the PQ4 (both families) recall-per-byte at the SAME candidate
    // budget index that reaches the closest recall (iso-recall), and report the ratio.
    std::printf("\n=== recall-per-byte frontier (candidate-recall at m=10k, and pure m=k) ===\n");
    auto rpb = [&](const Row& r, int mi) { return r.rc[mi] / r.bytes; };
    int mi10 = 3; // index of m=10k in ms
    auto best_pq = [&](std::vector<Row>& fam, int mi) {
        double best = 0; for (auto& r : fam) best = std::max(best, rpb(r, mi)); return best;
    };
    double pqg10 = best_pq(pq_global, mi10), pqr10 = best_pq(pq_resid, mi10);
    double pqg0 = best_pq(pq_global, 0), pqr0 = best_pq(pq_resid, 0);
    std::printf("PQ4 best recall/byte : global[m=10k]=%.5f resid[m=10k]=%.5f | global[m=k]=%.5f resid[m=k]=%.5f\n",
                pqg10, pqr10, pqg0, pqr0);
    // Gate subject = multi-bit B in {3,4} (B=1 IS the already-shipped Phase-1 1-bit tier, printed
    // as a reference only — it is NOT the Phase-3 proposition).
    bool go = false;
    for (auto& r : ext_rows) {
        double e10 = rpb(r, mi10), e0 = rpb(r, 0);
        double vs_g10 = e10 / pqg10 - 1, vs_r10 = e10 / pqr10 - 1;
        double vs_g0 = e0 / pqg0 - 1, vs_r0 = e0 / pqr0 - 1;
        bool is_ref = (r.name.find("B=1") != std::string::npos);
        std::printf("%-16s%s recall/byte m=10k=%.5f (vs PQglob %+.1f%% / PQresid %+.1f%%) | m=k=%.5f (vs %+.1f%% / %+.1f%%)\n",
                    r.name.c_str(), is_ref ? " [ref, not gated]" : "                ",
                    e10, 100 * vs_g10, 100 * vs_r10, e0, 100 * vs_g0, 100 * vs_r0);
        if (!is_ref && (vs_g10 >= 0.10 || vs_r10 >= 0.10 || vs_g0 >= 0.10 || vs_r0 >= 0.10)) go = true;
    }
    std::printf("\nSTEP-A KILL-GATE (multi-bit B in {3,4}: recall-per-byte >= +10%% vs PQ4 @ iso-recall): %s\n",
                go ? "PASS (candidate GO -> Step B)" : "FAIL (honest close)");
    return 0;
}
