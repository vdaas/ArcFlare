// tests/bench_sq4u_gates.cpp
//
// T-sq4u early kill gates (CONTEXT.md D6/B2 stage 2). Not a CTest case.
//   g0 <idx_dir> <hdf5> [nq=1000] [nsample=50000]
//      recall@64 (candidates kept by ranking) of the exact top-10 inside a deterministic stride sample of the
//      index, for (a) current SQ4 ADC, (b) sq4u data-rounding only (query kept float), (c) sq4u data+query
//      (half-step) rounding = the shipped kernel. Index is loaded read-only; buildSQ4U() runs in memory only.
//      FAIL when recall(current) - recall(variant) > 0.01 (per variant; (c) is the one that ships).
//   g1 [N=1048576] [evals=2000000] [reps=5]
//      kernel micro, PFAH=32-style record prefetch, DRAM-resident random records: per-eval ns of the current
//      sq4Dist32x AVX2 path (80 B records, 2 lines) vs sq4u (64 B records, 1 line); L1-resident compute-only
//      times alongside. FAIL when median speedup < 1.25x.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>
#include <sched.h>
#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/BeamSearcher.hpp"
#define private public
#include "arcflare/Index.hpp"
#undef private
#include "hdf5_io.hpp"

using namespace ArcFlare;

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

// ------------------------------------------------------------------------------------------------ G0
static int g0(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: g0 <idx_dir> <hdf5> [nq] [nsample]\n"); return 2; }
    const std::string dir = argv[2];
    const int nq_req = argc > 4 ? std::atoi(argv[4]) : 1000;
    const size_t ns_req = argc > 5 ? (size_t)std::atoll(argv[5]) : 50000;
    auto idx = ArcFlareIndex::load(dir + "/aqindex");
    idx.loadMultiTier(dir);
    if (!idx.hasSQ4() || !idx.hasSQ8()) { std::fprintf(stderr, "index lacks SQ4/SQ8\n"); return 2; }
    idx.buildSQ4U();   // in memory only: nothing is saved
    const int D = idx.d_eff_, Draw = idx.prop_.dimension;
    const size_t N = idx.graph_->size();
    {   // cost of the sidecar fingerprint (paid at every sidecar load and save): hash of the whole SQ8 store
        std::vector<double> ms; uint64_t h = 0;
        for (int r = 0; r < 5; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            h ^= idx.sq8Fingerprint();
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::printf("g0: sq8Fingerprint over %zu bytes: median %.1f ms (n=5, xor=%llx)\n",
                    idx.sq8_codes_.size() + idx.sq8_max_.size() * sizeof(float), median(ms), (unsigned long long)h);
    }
    H5FloatDataset test = h5_read_float(argv[3], "test");
    const int nq = std::min(nq_req, test.n_rows);

    std::vector<uint32_t> ids;
    {
        std::vector<uint32_t> live; for (size_t i = 0; i < N; ++i) if (!idx.graph_->isTombstone((uint32_t)i)) live.push_back((uint32_t)i);
        const size_t ns = std::min(ns_req, live.size());
        for (size_t k = 0; k < ns; ++k) ids.push_back(live[k * live.size() / ns]);
    }
    const size_t ns = ids.size();
    std::printf("g0: idx=%s N=%zu d_eff=%d sample=%zu nq=%d step=%g lo[0..2]=%g,%g,%g isa=%s\n", dir.c_str(), N, D, ns, nq,
                (double)idx.sq4u_step_, (double)idx.sq4u_lo_[0], (double)idx.sq4u_lo_[1], (double)idx.sq4u_lo_[2], sq4u::kernel_isa());

    const int stride = idx.sq4u_stride_;
    std::vector<float> qpad((size_t)D), qrot((size_t)D), qprime((size_t)D);
    std::vector<int8_t> q8((size_t)idx.sq8_dim_align_), qq((size_t)D), qperm((size_t)2 * stride);
    std::vector<float> exact(ns), dcur(ns), dvi(ns), dvii(ns), xh((size_t)D);
    const int K = 10, DEPTH = 64;
    // The gate itself is depth 64 (fixed before measuring). Shallower depths are supplementary: recall@64 saturates
    // on sift, so they show whether a ranking difference is hidden by the saturation.
    const int depths[4] = {10, 16, 32, 64};
    double hit[3][4] = {};
    auto top = [&](const std::vector<float>& d, int n) {
        std::vector<uint32_t> o((size_t)ns); std::iota(o.begin(), o.end(), 0u);
        std::partial_sort(o.begin(), o.begin() + n, o.end(), [&](uint32_t a, uint32_t b) { return d[a] < d[b]; });
        o.resize((size_t)n); return o;
    };
    sq4u::Codebook cb; cb.step = idx.sq4u_step_; cb.lo = idx.sq4u_lo_;
    for (int qi = 0; qi < nq; ++qi) {
        const float* q = test.row(qi);
        std::fill(qpad.begin(), qpad.end(), 0.f); std::copy(q, q + std::min(Draw, D), qpad.begin());
        idx.srht_->apply(qpad.data(), qrot.data());
        std::fill(q8.begin(), q8.end(), int8_t(0));
        const float qmax = sq8_encode_sym(qrot.data(), q8.data(), D);
        float qn = 0.f; int32_t qsum = 0;
        for (int d = 0; d < D; ++d) { qn += qrot[d] * qrot[d]; qsum += (int32_t)q8[d]; }
        int32_t qq2 = 0;
        sq4u::prepare_query(qrot.data(), D, idx.sq4u_lo_.data(), idx.sq4u_step_, stride, qq.data(), qperm.data(), &qq2);
        for (int d = 0; d < D; ++d) qprime[d] = qrot[d] - idx.sq4u_lo_[d];
        for (size_t k = 0; k < ns; ++k) {
            const uint32_t id = ids[k];
            const uint16_t* r = idx.raw_flat_.data() + (size_t)id * Draw;
            float e = 0.f; for (int d = 0; d < Draw; ++d) { const float t = q[d] - fp16_to_float(r[d]); e += t * t; }
            exact[k] = e;
            dcur[k] = idx.sq4Dist(id, q8.data(), qmax, qn, qsum);
            sq4u::decode(idx.sq4uAt(id), cb, D, xh.data());
            float di = 0.f; for (int d = 0; d < D; ++d) { const float t = qprime[d] - (xh[d] - idx.sq4u_lo_[d]); di += t * t; }
            dvi[k] = di;
            dvii[k] = idx.sq4uDist1(id, qperm.data(), qq2);
        }
        const auto gt = top(exact, K);
        const std::vector<float>* dv[3] = {&dcur, &dvi, &dvii};
        for (int v = 0; v < 3; ++v) {
            const auto c = top(*dv[v], DEPTH);   // ranking prefix: top(.., n) is a prefix of top(.., DEPTH)
            for (int di = 0; di < 4; ++di) {
                int h = 0;
                for (uint32_t g : gt) h += (std::find(c.begin(), c.begin() + depths[di], g) != c.begin() + depths[di]);
                hit[v][di] += h;
            }
        }
    }
    const double den = (double)K * nq;
    const double rc = hit[0][3] / den, ri = hit[1][3] / den, rii = hit[2][3] / den;
    for (int di = 0; di < 4; ++di)
        std::printf("  [supplementary] recall@%-2d  current %.5f  (i) %.5f  (ii) %.5f\n", depths[di], hit[0][di] / den, hit[1][di] / den, hit[2][di] / den);
    std::printf("g0 recall@%d of exact top-%d (sample=%zu, nq=%d):\n", DEPTH, K, ns, nq);
    std::printf("  current SQ4                       %.5f\n", rc);
    std::printf("  sq4u (i)  data rounding only      %.5f  delta(cur-var)=%+.5f  %s\n", ri, rc - ri, (rc - ri > 0.01) ? "FAIL" : "PASS");
    std::printf("  sq4u (ii) data+query half-step    %.5f  delta(cur-var)=%+.5f  %s\n", rii, rc - rii, (rc - rii > 0.01) ? "FAIL" : "PASS");
    return (rc - rii > 0.01) ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------ G1
// The current kernel, reproduced from ArcFlareIndex::sq4Dist32x (AVX2 branch; Index.hpp) on a free-standing record array.
static inline void sq4_32x(const uint8_t* base, size_t rstride, int code_stride, int d, const uint32_t* ids, const int8_t* q,
                           float max_q, float qns, int32_t qsum, float* out) {
    const uint8_t* xcs[32];
    for (int k = 0; k < 32; ++k) xcs[k] = base + (size_t)ids[k] * rstride;
    int32_t dots[32] = {};
    dot_q_sq4_asym_32x(q, qsum, xcs, d, dots);
    const float scale = max_q / 127.f;
    for (int b = 0; b < 4; ++b) {
        float g_inv[8], g_nrm[8], g_min[8];
        for (int k = 0; k < 8; ++k) {
            const ArcFlareIndex::SQ4Meta& m = *reinterpret_cast<const ArcFlareIndex::SQ4Meta*>(xcs[b * 8 + k] + code_stride);
            g_inv[k] = m.inv15; g_nrm[k] = m.norm; g_min[k] = m.min;
        }
        __m256 vinv15 = _mm256_loadu_ps(g_inv), vnorm = _mm256_loadu_ps(g_nrm), vmin = _mm256_loadu_ps(g_min);
        __m256 vdots = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(dots + b * 8)));
        __m256 xc    = _mm256_fmadd_ps(vinv15, vdots, _mm256_mul_ps(vmin, _mm256_set1_ps((float)qsum)));
        __m256 baseV = _mm256_add_ps(_mm256_set1_ps(qns), vnorm);
        _mm256_storeu_ps(out + b * 8, _mm256_fnmadd_ps(_mm256_set1_ps(2.f * scale), xc, baseV));
    }
}

template <class T> struct Aligned64 {
    T* p = nullptr; size_t n = 0;
    explicit Aligned64(size_t cnt) : n(cnt) { p = static_cast<T*>(std::aligned_alloc(64, ((cnt * sizeof(T) + 63) / 64) * 64)); }
    ~Aligned64() { std::free(p); }
};

static int g1(int argc, char** argv) {
    const size_t N = argc > 2 ? (size_t)std::atoll(argv[2]) : (1u << 20);
    const size_t E = argc > 3 ? (size_t)std::atoll(argv[3]) : 2000000;
    const int reps = argc > 4 ? std::atoi(argv[4]) : 5;
    const int d = 128, code_stride = 64, rstride = 80, u_stride = sq4u::stride_for(d), PFAH = 32;
    std::mt19937_64 rng(12345);
    Aligned64<uint8_t> cur(N * rstride), uu(N * (size_t)u_stride);
    for (size_t i = 0; i < N * (size_t)rstride; ++i) cur.p[i] = (uint8_t)rng();
    for (size_t i = 0; i < N * (size_t)u_stride; ++i) uu.p[i] = (uint8_t)rng();
    for (size_t i = 0; i < N; ++i) {   // sane meta (floats; random bytes could be NaN/denormal and skew timing)
        auto* m = reinterpret_cast<ArcFlareIndex::SQ4Meta*>(cur.p + i * rstride + code_stride);
        m->max = 1.f; m->norm = 10.f + (float)(rng() % 100); m->min = -0.5f; m->inv15 = 1.f / 15.f;
    }
    std::vector<int8_t> q(128), qq(128), qperm((size_t)2 * u_stride);
    for (auto& v : q) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto& v : qq) v = (int8_t)((int)(rng() % 225) - 112);
    sq4u::permute_query(qq.data(), d, u_stride, qperm.data());
    int32_t qsum = 0, qq2 = 0; for (int i = 0; i < d; ++i) { qsum += q[i]; qq2 += (int32_t)qq[i] * qq[i]; }
    const float step = 0.05f;

    auto make_ids = [&](size_t range) { std::vector<uint32_t> v((E / 32) * 32); for (auto& x : v) x = (uint32_t)(rng() % range); return v; };
    const auto ids_dram = make_ids(N), ids_l1 = make_ids(256);
    float sink = 0.f;
    // Core pairing is recorded, not assumed: every timed run notes the CPU it started and ended on.
    std::vector<int> cpus_cur, cpus_u;
    auto run_cur = [&](const std::vector<uint32_t>& ids, bool pf) {
        float out[32]; const size_t n = ids.size();
        cpus_cur.push_back(sched_getcpu());
        auto t0 = std::chrono::steady_clock::now();
        if (pf) for (int k = 0; k < PFAH; ++k) { const uint8_t* p = cur.p + (size_t)ids[k] * rstride;
            const int cl = (int)((((uintptr_t)p & 63) + rstride + 63) / 64); for (int c = 0; c < cl; ++c) __builtin_prefetch(p + 64 * c, 0, 1); }
        for (size_t b = 0; b < n; b += 32) {
            if (pf) for (int k = 0; k < 32; ++k) { const size_t j = b + k + PFAH; if (j < n) {
                const uint8_t* p = cur.p + (size_t)ids[j] * rstride;
                const int cl = (int)((((uintptr_t)p & 63) + rstride + 63) / 64); for (int c = 0; c < cl; ++c) __builtin_prefetch(p + 64 * c, 0, 1); } }
            sq4_32x(cur.p, rstride, code_stride, d, &ids[b], q.data(), 1.f, 100.f, qsum, out);
            sink += out[0] + out[31];
        }
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / (double)n;
        cpus_cur.push_back(sched_getcpu());
        return ns;
    };
    auto run_u = [&](const std::vector<uint32_t>& ids, bool pf) {
        float out[32]; const size_t n = ids.size();
        cpus_u.push_back(sched_getcpu());
        auto t0 = std::chrono::steady_clock::now();
        if (pf) for (int k = 0; k < PFAH; ++k) __builtin_prefetch(uu.p + (size_t)ids[k] * u_stride, 0, 1);
        for (size_t b = 0; b < n; b += 32) {
            if (pf) for (int k = 0; k < 32; ++k) { const size_t j = b + k + PFAH; if (j < n) __builtin_prefetch(uu.p + (size_t)ids[j] * u_stride, 0, 1); }
            for (int k = 0; k < 32; ++k)
                out[k] = sq4u::dist_from_S(sq4u::S_kernel(uu.p + (size_t)ids[b + k] * u_stride, qperm.data(), u_stride), qq2, step);
            sink += out[0] + out[31];
        }
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / (double)n;
        cpus_u.push_back(sched_getcpu());
        return ns;
    };
    // warm-up
    (void)run_cur(ids_dram, true); (void)run_u(ids_dram, true);
    std::vector<double> cd, ud, cl1, ul1;
    for (int r = 0; r < reps; ++r) {
        if (r & 1) { ud.push_back(run_u(ids_dram, true)); cd.push_back(run_cur(ids_dram, true)); }
        else       { cd.push_back(run_cur(ids_dram, true)); ud.push_back(run_u(ids_dram, true)); }
        cl1.push_back(run_cur(ids_l1, false)); ul1.push_back(run_u(ids_l1, false));
    }
    auto show = [&](const char* n, const std::vector<double>& v) {
        std::printf("  %-34s median %7.2f ns/eval  runs:", n, median(v)); for (double x : v) std::printf(" %.2f", x); std::printf("\n"); };
    std::printf("g1: N=%zu evals=%zu reps=%d PFAH=%d isa=%s sink=%g\n", N, ids_dram.size(), reps, PFAH, sq4u::kernel_isa(), (double)sink);
    show("current SQ4 (80B, DRAM, pf)", cd);
    show("sq4u       (64B, DRAM, pf)", ud);
    show("current SQ4 (L1, compute only)", cl1);
    show("sq4u       (L1, compute only)", ul1);
    std::vector<int> all(cpus_cur); all.insert(all.end(), cpus_u.begin(), cpus_u.end());
    const bool one_core = std::all_of(all.begin(), all.end(), [&](int c) { return c == all.front(); });
    std::printf("  cpu (start/end of every timed run, warm-ups included): %zu samples, distinct cpus = %d, first = %d  => %s\n",
                all.size(), (int)std::set<int>(all.begin(), all.end()).size(), all.front(),
                one_core ? "all runs of both variants on ONE core" : "*** CORE CHANGED: discard this run ***");
    const double sp = median(cd) / median(ud);
    std::printf("g1 speedup (DRAM+prefetch, median ratio) = %.3fx  compute-only ratio = %.3fx  %s (threshold 1.25x)\n", sp,
                median(cl1) / median(ul1), sp < 1.25 ? "FAIL" : "PASS");
    return sp < 1.25 ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && !std::strcmp(argv[1], "g0")) return g0(argc, argv);
    if (argc >= 2 && !std::strcmp(argv[1], "g1")) return g1(argc, argv);
    std::fprintf(stderr, "usage: %s g0 <idx_dir> <hdf5> [nq] [nsample] | g1 [N] [evals] [reps]\n", argv[0]);
    return 2;
}
