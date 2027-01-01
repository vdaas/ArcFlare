// Self-contained tests for ArcFlare::SetIndex (docs/design-decisions.md#setindex-jaccard-ann). The oracle here is
// independent of the library: std::set_intersection on std::vector, and brute-force exact Jaccard.
#include "arcflare/SetIndex.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <atomic>
#include <functional>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

using namespace ArcFlare;
using Set = std::vector<uint32_t>;

static int g_fail = 0;
#define CHECK(cond, ...)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            ++g_fail;                                                                                                  \
            std::fprintf(stderr, "  CHECK failed %s:%d: %s -- ", __FILE__, __LINE__, #cond);                           \
            std::fprintf(stderr, __VA_ARGS__);                                                                         \
            std::fprintf(stderr, "\n");                                                                                \
            return;                                                                                                    \
        }                                                                                                              \
    } while (0)

static uint32_t oracleInter(const Set& a, const Set& b) {
    Set out;
    std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
    return (uint32_t)out.size();
}
static double oracleDist(const Set& a, const Set& b) {
    if (a.empty() || b.empty()) return 1.0;
    const double i = oracleInter(a, b);
    return 1.0 - i / ((double)a.size() + (double)b.size() - i);
}
static Set randSet(std::mt19937_64& rng, uint32_t len, uint64_t universe) {
    Set s;
    len = (uint32_t)std::min<uint64_t>(len, universe);
    // rejection sampling into a sorted unique vector
    while (s.size() < len) {
        const uint32_t x = (uint32_t)(rng() % universe);
        auto it = std::lower_bound(s.begin(), s.end(), x);
        if (it == s.end() || *it != x) s.insert(it, x);
    }
    return s;
}

// --- 1. kernel vs oracle ---------------------------------------------------------------
static void checkPair(const Set& a, const Set& b, const char* what) {
    const uint32_t want = oracleInter(a, b);
    const uint32_t g1 = setIntersect(a.data(), (uint32_t)a.size(), b.data(), (uint32_t)b.size());
    const uint32_t g2 = setIntersect(b.data(), (uint32_t)b.size(), a.data(), (uint32_t)a.size());
    const uint32_t g3 = setIntersectScalar(a.data(), (uint32_t)a.size(), b.data(), (uint32_t)b.size());
    if (g1 != want || g2 != want || g3 != want) {
        ++g_fail;
        std::fprintf(stderr, "  %s: la=%zu lb=%zu want=%u dispatch=%u swapped=%u scalar=%u\n", what, a.size(), b.size(),
                     want, g1, g2, g3);
    }
}

static void test_kernel_random() {
    std::mt19937_64 rng(1);
    const uint32_t lens[] = {0, 1, 2, 7, 8, 9, 15, 16, 17, 56, 118, 500};
    const uint64_t univ[] = {16, 64, 4096, 0xFFFFFFFFull};
    const int before = g_fail;
    for (uint32_t la : lens)
        for (uint32_t lb : lens)
            for (uint64_t u : univ)
                for (int rep = 0; rep < 8; ++rep) checkPair(randSet(rng, la, u), randSet(rng, lb, u), "random");
    CHECK(g_fail == before, "kernel mismatch vs std::set_intersection");
}

static void test_kernel_edges() {
    const int before = g_fail;
    const Set empty, one{5}, full{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    checkPair(empty, empty, "both empty");
    checkPair(empty, full, "one empty");
    checkPair(full, full, "identical");
    Set disjA, disjB;
    for (uint32_t i = 0; i < 100; ++i) {
        disjA.push_back(2 * i);
        disjB.push_back(2 * i + 1);
    }
    checkPair(disjA, disjB, "disjoint interleaved");
    Set sub(full.begin() + 3, full.begin() + 11);
    checkPair(sub, full, "subset");
    checkPair(one, full, "single hit");
    // UINT32_MAX / high-bit values: block advance must compare unsigned.
    Set hi1{1, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFEu, 0xFFFFFFFFu};
    Set hi2{0x7FFFFFFFu, 0x80000000u, 0x80000001u, 0xFFFFFFFFu};
    checkPair(hi1, hi2, "high-bit values");
    Set big1, big2; // straddle the sign boundary across several 8-blocks
    for (uint32_t i = 0; i < 64; ++i) {
        big1.push_back(0x7FFFFFF0u + i);
        big2.push_back(0x7FFFFFF8u + 2 * i);
    }
    checkPair(big1, big2, "sign straddle");
    // hit only at first / last element, and 8-multiple boundary +-1
    for (uint32_t n : {7u, 8u, 9u, 15u, 16u, 17u, 63u, 64u, 65u}) {
        Set a, b;
        for (uint32_t i = 0; i < n; ++i) {
            a.push_back(10 * i + 1);
            b.push_back(10 * i + 2);
        }
        b[0] = a[0];
        checkPair(a, b, "first only");
        b[0] = 2;
        b[n - 1] = a[n - 1];
        checkPair(a, b, "last only");
    }
    CHECK(g_fail == before, "edge-case kernel mismatch");
}

static void test_kernel_unequal_lengths() {
    std::mt19937_64 rng(2);
    const int before = g_fail;
    for (uint32_t small : {1u, 3u, 8u, 20u}) {
        // ratios straddling any plausible galloping threshold, up to 1:5000
        for (uint32_t ratio : {1u, 2u, 8u, 16u, 31u, 32u, 33u, 64u, 100u, 1000u, 5000u}) {
            const uint32_t big = small * ratio;
            Set b = randSet(rng, big, (uint64_t)big * 3 + 10);
            Set a = randSet(rng, small, (uint64_t)big * 3 + 10);
            for (size_t i = 0; i < a.size() && i < b.size(); i += 2) a[i] = b[(i * 7) % b.size()];
            std::sort(a.begin(), a.end());
            a.erase(std::unique(a.begin(), a.end()), a.end());
            checkPair(a, b, "unequal");
        }
    }
    CHECK(g_fail == before, "unequal-length kernel mismatch");
}

static void test_jaccard_dist() {
    const Set empty, a{1, 2, 3, 4}, b{3, 4, 5, 6}, c{10, 11};
    auto d = [](const Set& x, const Set& y) {
        return setJaccardDist(x.data(), (uint32_t)x.size(), y.data(), (uint32_t)y.size());
    };
    CHECK(d(empty, empty) == 1.0f, "empty/empty must be 1 (distance.py: J=0)");
    CHECK(d(empty, a) == 1.0f && d(a, empty) == 1.0f, "empty/non-empty must be 1");
    CHECK(d(a, a) == 0.0f, "identical must be 0");
    CHECK(d(a, c) == 1.0f, "disjoint must be 1");
    CHECK(std::fabs(d(a, b) - (1.0 - 2.0 / 6.0)) < 1e-6, "J(a,b)=2/6");
}

static void test_kernel_path() {
#if defined(__AVX512F__)
    CHECK(std::string(setKernelName()) == "avx512", "built with __AVX512F__ but kernel=%s", setKernelName());
#elif defined(__AVX2__)
    CHECK(std::string(setKernelName()) == "avx2", "built with __AVX2__ but kernel=%s (silent scalar fallback)",
          setKernelName());
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
    CHECK(std::string(setKernelName()) == "neon", "built with NEON but kernel=%s", setKernelName());
#else
    CHECK(std::string(setKernelName()) == "scalar", "kernel=%s", setKernelName());
#endif
}

// --- 2. MinHash ------------------------------------------------------------------------
static void test_minhash_isa_equal_and_deterministic() {
    std::mt19937_64 rng(3);
    for (uint32_t bits : {256u, 512u}) {
        const uint32_t w = bits / 64;
        for (int rep = 0; rep < 200; ++rep) {
            Set s = randSet(rng, (uint32_t)(rng() % 300), 100000);
            std::vector<uint64_t> a(w), b(w), c(w);
            minhashSigScalar(s.data(), (uint32_t)s.size(), bits, 7, a.data());
            minhashSig(s.data(), (uint32_t)s.size(), bits, 7, b.data());
            minhashSig(s.data(), (uint32_t)s.size(), bits, 7, c.data());
            CHECK(a == b, "dispatch signature != scalar (bits=%u len=%zu)", bits, s.size());
            CHECK(b == c, "signature not deterministic");
        }
    }
    uint64_t sig[4];
    minhashSig(nullptr, 0, 256, 7, sig);
    CHECK(sig[0] == ~0ull && sig[3] == ~0ull, "empty set => all-ones");
}

static void test_minhash_error_bound() {
    std::mt19937_64 rng(4);
    for (uint32_t bits : {256u, 512u}) {
        const uint32_t w = bits / 64;
        for (double J : {0.05, 0.2, 0.5, 0.8}) {
            const uint32_t uni = 200, inter = (uint32_t)std::lround(J * uni), rest = uni - inter;
            const uint32_t onlyA = rest / 2;
            const int pairs = 2000;
            double sum = 0, sum2 = 0;
            for (int p = 0; p < pairs; ++p) {
                Set pool = randSet(rng, uni, 1u << 20);
                std::shuffle(pool.begin(), pool.end(), rng);
                Set A(pool.begin(), pool.begin() + inter + onlyA);
                Set B(pool.begin(), pool.begin() + inter);
                B.insert(B.end(), pool.begin() + inter + onlyA, pool.end());
                std::sort(A.begin(), A.end());
                std::sort(B.begin(), B.end());
                std::vector<uint64_t> sa(w), sb(w);
                minhashSig(A.data(), (uint32_t)A.size(), bits, 11, sa.data());
                minhashSig(B.data(), (uint32_t)B.size(), bits, 11, sb.data());
                const double ham = sigHamming(sa.data(), sb.data(), w);
                const double jh = 1.0 - 2.0 * ham / bits;
                const double e = jh - J;
                sum += e;
                sum2 += e * e;
            }
            const double mean = sum / pairs, sd = std::sqrt(sum2 / pairs - mean * mean);
            const double sd_theory = std::sqrt((1.0 - J * J) / bits);
            CHECK(std::fabs(mean) < 0.01, "bits=%u J=%.2f bias=%.4f", bits, J, mean);
            CHECK(sd <= 1.15 * sd_theory, "bits=%u J=%.2f sd=%.4f theory=%.4f", bits, J, sd, sd_theory);
        }
    }
}

// --- 3. index --------------------------------------------------------------------------
struct Csr {
    std::vector<uint64_t> off{0};
    std::vector<uint32_t> items;
    uint32_t n = 0;
};
static void addRow(Csr& c, const Set& s) {
    c.items.insert(c.items.end(), s.begin(), s.end());
    c.off.push_back(c.items.size());
    ++c.n;
}

// Clustered synthetic data: log-normal-ish lengths (mean ~56), vocab 4096.
static void genData(std::mt19937_64& rng, uint32_t n, std::vector<Set>& rows) {
    const uint32_t nc = 40, vocab = 4096;
    std::vector<Set> centers;
    for (uint32_t c = 0; c < nc; ++c) centers.push_back(randSet(rng, 60, vocab));
    std::lognormal_distribution<double> ln(3.6, 0.5);
    rows.clear();
    for (uint32_t i = 0; i < n; ++i) {
        const Set& ctr = centers[rng() % nc];
        const uint32_t len = std::max<uint32_t>(3, (uint32_t)ln(rng));
        Set s;
        for (uint32_t x : ctr)
            if (rng() % 100 < 45) s.push_back(x);
        Set noise = randSet(rng, len, vocab);
        s.insert(s.end(), noise.begin(), noise.end());
        std::sort(s.begin(), s.end());
        s.erase(std::unique(s.begin(), s.end()), s.end());
        rows.push_back(std::move(s));
    }
}

// ann-benchmarks knn recall: count d <= kth_gt + 1e-3 (ADDITIVE; metrics.py knn_threshold).
static double annbRecall(const std::vector<Set>& rows, const Set& q, const uint32_t* ids, uint32_t got, uint32_t k) {
    std::vector<double> d(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) d[i] = oracleDist(q, rows[i]);
    std::vector<double> sd = d;
    std::sort(sd.begin(), sd.end());
    const double thr = sd[k - 1] + 1e-3;
    uint32_t hit = 0;
    for (uint32_t i = 0; i < got && i < k; ++i) hit += d[ids[i]] <= thr;
    return (double)hit / k;
}

static Csr toCsr(const std::vector<Set>& rows) {
    Csr c;
    for (auto& r : rows) addRow(c, r);
    return c;
}

static void test_ingest_sort_unique() {
    // unsorted rows + duplicate ids must be normalized; results must equal oracle on the cleaned sets.
    std::vector<Set> raw = {{9, 3, 3, 1, 9}, {1, 3, 9}, {4, 4, 4}, {}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}};
    std::vector<Set> clean;
    for (auto r : raw) {
        std::sort(r.begin(), r.end());
        r.erase(std::unique(r.begin(), r.end()), r.end());
        clean.push_back(r);
    }
    Csr c = toCsr(raw);
    SetIndexParams p;
    p.R = 4;
    p.nn_k = 4;
    p.sig_bits = 0;
    SetIndex idx(p);
    idx.build(c.off.data(), c.items.data(), c.n, 1);
    CHECK(idx.size() == 5, "size");
    Set q{3, 9, 1, 1, 3}; // unsorted + dup query
    uint32_t ids[5];
    float ds[5];
    SetSearchParams sp;
    sp.ef = 16;
    const uint32_t got = idx.search(q.data(), (uint32_t)q.size(), 5, sp, ids, ds);
    CHECK(got == 5, "k=n should return all rows, got %u", got);
    Set qc{1, 3, 9};
    for (uint32_t i = 0; i < got; ++i)
        CHECK(std::fabs(ds[i] - oracleDist(qc, clean[ids[i]])) < 1e-6, "dist of id %u", ids[i]);
    for (uint32_t i = 1; i < got; ++i) CHECK(ds[i - 1] <= ds[i], "ascending");
    CHECK(ds[0] == 0.0f, "rows 0 and 1 are identical to the query after cleaning");
}

static void test_edge_queries() {
    std::mt19937_64 rng(5);
    std::vector<Set> rows;
    genData(rng, 300, rows);
    Csr c = toCsr(rows);
    SetIndexParams p;
    p.R = 16;
    p.nn_k = 24;
    p.sig_bits = 256;
    SetIndex idx(p);
    idx.build(c.off.data(), c.items.data(), c.n, 1);
    uint32_t ids[400];
    float ds[400];
    SetSearchParams sp;
    sp.ef = 32;
    CHECK(idx.search(nullptr, 0, 10, sp, ids, ds) == 10, "empty query returns k results (all dist 1)");
    for (int i = 0; i < 10; ++i) CHECK(ds[i] == 1.0f, "empty query dist");
    Set one{rows[0][0]};
    CHECK(idx.search(one.data(), 1, 10, sp, ids, ds) == 10, "len-1 query");
    CHECK(idx.search(rows[0].data(), (uint32_t)rows[0].size(), 400, sp, ids, ds) == 300, "k>n returns n");
    CHECK(idx.search(rows[0].data(), (uint32_t)rows[0].size(), 0, sp, ids, ds) == 0, "k=0");
}

static void recallCase(uint32_t sig_bits, double min_recall) {
    std::mt19937_64 rng(6);
    std::vector<Set> rows;
    genData(rng, 5000, rows);
    Csr c = toCsr(rows);
    SetIndexParams p;
    p.R = 32;
    p.nn_k = 48;
    p.sig_bits = sig_bits;
    SetIndex idx(p);
    idx.build(c.off.data(), c.items.data(), c.n, 2);
    SetSearchParams sp;
    sp.ef = 128;
    const uint32_t k = 10, nq = 100;
    double sum = 0;
    for (uint32_t qi = 0; qi < nq; ++qi) {
        const Set& q = rows[(qi * 49) % rows.size()];
        uint32_t ids[10];
        float ds[10];
        const uint32_t got = idx.search(q.data(), (uint32_t)q.size(), k, sp, ids, ds);
        for (uint32_t i = 0; i < got; ++i) // reported distances are always exact (final rerank)
            if (std::fabs(ds[i] - oracleDist(q, rows[ids[i]])) > 1e-6) {
                ++g_fail;
                std::fprintf(stderr, "  inexact reported distance\n");
                return;
            }
        sum += annbRecall(rows, q, ids, got, k);
    }
    const double r = sum / nq;
    std::fprintf(stderr, "  sig_bits=%u recall_annb@10=%.4f\n", sig_bits, r);
    if (r < min_recall) {
        ++g_fail;
        std::fprintf(stderr, "  recall %.4f < %.2f (sig_bits=%u)\n", r, min_recall, sig_bits);
    }
}
static void test_recall_exact_beam() {
    recallCase(0, 0.95);
}
// Floors, not targets: 1-bit MinHash noise (sigma ~ sqrt((1-J^2)/bits) ~ 0.06 at 256 bits) is
// comparable to the J spread among true neighbours here. Measured by this test (ef=128, rerank
// all): 256-bit 0.621, 512-bit 0.868. On a similar draw, a signature-only brute-force ranking
// had top-128 recall of 0.71 (256-bit) / 0.90 (512-bit). Floors only catch breakage.
static void test_recall_sig256() {
    recallCase(256, 0.50);
}
static void test_recall_sig512() {
    recallCase(512, 0.70);
}

static void test_save_load_roundtrip() {
    std::mt19937_64 rng(7);
    std::vector<Set> rows;
    genData(rng, 500, rows);
    Csr c = toCsr(rows);
    SetIndexParams p;
    p.R = 16;
    p.nn_k = 24;
    p.sig_bits = 256;
    SetIndex a(p);
    a.build(c.off.data(), c.items.data(), c.n, 1);
    char tmpl[] = "/tmp/setindex_test_XXXXXX";
    CHECK(mkdtemp(tmpl) != nullptr, "mkdtemp");
    a.save(tmpl);
    SetIndex b(p);
    b.load(tmpl);
    CHECK(b.size() == a.size(), "size after load");
    SetSearchParams sp;
    sp.ef = 48;
    for (int qi = 0; qi < 20; ++qi) {
        const Set& q = rows[qi * 13];
        uint32_t i1[10], i2[10];
        float d1[10], d2[10];
        const uint32_t g1 = a.search(q.data(), (uint32_t)q.size(), 10, sp, i1, d1);
        const uint32_t g2 = b.search(q.data(), (uint32_t)q.size(), 10, sp, i2, d2);
        CHECK(g1 == g2, "count");
        for (uint32_t i = 0; i < g1; ++i) CHECK(i1[i] == i2[i] && d1[i] == d2[i], "result %u differs after load", i);
    }
    SetIndex bad(p);
    bool threw = false;
    try {
        bad.load("/nonexistent/setindex_dir");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw, "load of a missing dir must throw");
}

static void test_concurrent_search() {
    std::mt19937_64 rng(8);
    std::vector<Set> rows;
    genData(rng, 1000, rows);
    Csr c = toCsr(rows);
    SetIndexParams p;
    p.R = 16;
    p.nn_k = 24;
    p.sig_bits = 256;
    SetIndex idx(p);
    idx.build(c.off.data(), c.items.data(), c.n, 2);
    SetSearchParams sp;
    sp.ef = 48;
    const int nq = 64;
    std::vector<std::vector<uint32_t>> ref(nq);
    for (int i = 0; i < nq; ++i) {
        uint32_t ids[10];
        float ds[10];
        const Set& q = rows[i * 11];
        const uint32_t g = idx.search(q.data(), (uint32_t)q.size(), 10, sp, ids, ds);
        ref[i].assign(ids, ids + g);
    }
    std::vector<int> bad(4, 0);
    std::vector<std::thread> th;
    for (int t = 0; t < 4; ++t)
        th.emplace_back([&, t] {
            for (int rep = 0; rep < 5; ++rep)
                for (int i = 0; i < nq; ++i) {
                    uint32_t ids[10];
                    float ds[10];
                    const Set& q = rows[i * 11];
                    const uint32_t g = idx.search(q.data(), (uint32_t)q.size(), 10, sp, ids, ds);
                    if (std::vector<uint32_t>(ids, ids + g) != ref[i]) ++bad[t];
                }
        });
    for (auto& t : th) t.join();
    CHECK(bad[0] + bad[1] + bad[2] + bad[3] == 0, "concurrent results differ from single-thread");
}

// --- 4. hardening: corrupt files, bad CSR input, rerank < k, tiny n -------------------------
// setindex.bin layout (src/SetIndex.cpp Hdr, 64 bytes): magic[8] R@8 nn_k@12 sig_bits@16 alpha@20
// checksum@24 seed@32 nnz@40 n@48 medoid@52 n_landmark@56 n_lm_stored@60; then off[(n+1)*8],
// items[nnz*4], adj[n*R*4], landmarks[n_lm_stored*4].
using Bytes = std::vector<char>;
static Bytes readFile(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return Bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
template <class T> static T rd(const Bytes& b, size_t at) {
    T v;
    std::memcpy(&v, b.data() + at, sizeof v);
    return v;
}
template <class T> static void wr(Bytes& b, size_t at, T v) {
    std::memcpy(b.data() + at, &v, sizeof v);
}

// true iff load() either threw a std::exception, or loaded and a following search was clean.
// Runs in a forked child so a crash/hang is a test failure instead of killing the test binary.
static bool loadIsSafe(const Bytes& bytes, bool must_throw) {
    char tmpl[] = "/tmp/setindex_corrupt_XXXXXX";
    if (!mkdtemp(tmpl)) return false;
    {
        std::ofstream f(std::string(tmpl) + "/setindex.bin", std::ios::binary | std::ios::trunc);
        f.write(bytes.data(), (std::streamsize)bytes.size());
    }
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid == 0) {
        alarm(20);
        try {
            SetIndex s;
            s.load(tmpl);
            if (must_throw) _exit(3); // accepted a corrupt file
            Set q{1, 2, 3};
            uint32_t ids[5];
            float ds[5];
            s.search(q.data(), 3, 5, SetSearchParams{}, ids, ds);
            _exit(0);
        } catch (const std::exception&) {
            _exit(0);
        }
    }
    int st = 0;
    waitpid(pid, &st, 0);
    std::filesystem::remove_all(tmpl);
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

static Bytes goodIndexFile(uint32_t sig_bits) {
    std::mt19937_64 rng(11);
    std::vector<Set> rows;
    genData(rng, 200, rows);
    Csr c = toCsr(rows);
    SetIndexParams p;
    p.R = 16;
    p.nn_k = 24;
    p.sig_bits = sig_bits;
    SetIndex idx(p);
    idx.build(c.off.data(), c.items.data(), c.n, 1);
    char tmpl[] = "/tmp/setindex_good_XXXXXX";
    if (!mkdtemp(tmpl)) throw std::runtime_error("mkdtemp");
    idx.save(tmpl);
    Bytes b = readFile(std::string(tmpl) + "/setindex.bin");
    std::filesystem::remove_all(tmpl);
    return b;
}

static void test_load_corrupt() {
    const Bytes good = goodIndexFile(0);
    CHECK(loadIsSafe(good, false), "pristine file must load and search cleanly");
    const uint32_t R = rd<uint32_t>(good, 8), n = rd<uint32_t>(good, 48), nlm = rd<uint32_t>(good, 60);
    const uint64_t nnz = rd<uint64_t>(good, 40);
    const size_t offp = 64, itp = offp + (size_t)(n + 1) * 8, adjp = itp + nnz * 4, lmp = adjp + (size_t)n * R * 4;
    CHECK(lmp + (size_t)nlm * 4 == good.size(), "test layout assumption");
    int bad = 0;
    auto expectReject = [&](const char* what, Bytes b) {
        if (!loadIsSafe(b, true)) {
            ++bad;
            std::fprintf(stderr, "  corrupt file accepted or crashed: %s\n", what);
        }
    };
    for (size_t len : {(size_t)0, (size_t)10, (size_t)63, (size_t)64, offp + 8, itp + 4, adjp + 4, good.size() / 2,
                       good.size() - 1}) {
        Bytes b(good.begin(), good.begin() + (long)std::min(len, good.size()));
        expectReject(("truncated to " + std::to_string(len)).c_str(), b);
    }
    {
        Bytes b = good;
        b.push_back(0);
        expectReject("trailing byte", b);
    }
    {
        Bytes b = good;
        b[0] = 'X';
        expectReject("magic", b);
    }
    for (uint32_t v : {0u, 513u, 5000000u}) {
        Bytes b = good;
        wr<uint32_t>(b, 8, v);
        expectReject("R", b);
    }
    for (uint32_t v : {7u, 65u, 2048u}) {
        Bytes b = good;
        wr<uint32_t>(b, 16, v);
        expectReject("sig_bits", b);
    }
    for (uint32_t v : {0x7FFFFFFFu, n + 1, 0u}) {
        Bytes b = good;
        wr<uint32_t>(b, 48, v);
        expectReject("n", b);
    }
    for (uint64_t v : {(uint64_t)1 << 40, nnz + 1, nnz - 1}) {
        Bytes b = good;
        wr<uint64_t>(b, 40, v);
        expectReject("nnz", b);
    }
    for (uint32_t v : {n, 0x00FFFFFFu}) {
        Bytes b = good;
        wr<uint32_t>(b, 52, v);
        expectReject("medoid", b);
    }
    {
        Bytes b = good;
        wr<uint32_t>(b, 60, 1u << 30);
        expectReject("n_lm_stored", b);
    }
    CHECK(nlm > 0, "need a landmark to corrupt");
    for (uint32_t v : {n, 0x00FFFFFFu}) {
        Bytes b = good;
        wr<uint32_t>(b, lmp, v);
        expectReject("landmark", b);
    }
    for (uint32_t v : {n, 5000000u}) {
        Bytes b = good;
        wr<uint32_t>(b, adjp, v);
        expectReject("adj element", b);
    }
    {
        Bytes b = good;
        wr<uint64_t>(b, offp, 1);
        expectReject("off[0] != 0", b);
    }
    {
        Bytes b = good;
        wr<uint64_t>(b, offp + 8, rd<uint64_t>(b, offp + 16) + 5);
        expectReject("off non-monotone", b);
    }
    {
        Bytes b = good;
        wr<uint64_t>(b, offp + (size_t)n * 8, nnz - 1);
        expectReject("off[n] != nnz", b);
    }
    {
        Bytes b = good;
        wr<uint32_t>(b, itp + 4, rd<uint32_t>(b, itp));
        expectReject("row not strictly ascending", b);
    }
    {
        Bytes b = goodIndexFile(256);
        wr<uint32_t>(b, 16, 7);
        expectReject("sig_bits=7 on a sig index", b);
    }
    CHECK(bad == 0, "%d corrupt-file cases were not rejected cleanly", bad);
}

static void test_load_failure_keeps_state() {
    std::mt19937_64 rng(12);
    std::vector<Set> rows;
    genData(rng, 200, rows);
    Csr c = toCsr(rows);
    SetIndexParams p;
    p.R = 16;
    p.nn_k = 24;
    SetIndex idx(p);
    idx.build(c.off.data(), c.items.data(), c.n, 1);
    uint32_t i1[5], i2[5];
    float d1[5], d2[5];
    SetSearchParams sp;
    sp.ef = 32;
    const uint32_t g1 = idx.search(rows[7].data(), (uint32_t)rows[7].size(), 5, sp, i1, d1);
    char tmpl[] = "/tmp/setindex_keep_XXXXXX";
    CHECK(mkdtemp(tmpl) != nullptr, "mkdtemp");
    {
        std::ofstream f(std::string(tmpl) + "/setindex.bin", std::ios::binary);
        f << "garbage";
    }
    bool threw = false;
    try {
        idx.load(tmpl);
    } catch (const std::exception&) {
        threw = true;
    }
    std::filesystem::remove_all(tmpl);
    CHECK(threw, "garbage must be rejected");
    CHECK(idx.size() == 200, "failed load must leave the index untouched, size=%u", idx.size());
    const uint32_t g2 = idx.search(rows[7].data(), (uint32_t)rows[7].size(), 5, sp, i2, d2);
    CHECK(g1 == g2 && std::equal(i1, i1 + g1, i2), "results changed after a failed load");
}

static void test_build_rejects_bad_csr() {
    SetIndexParams p;
    p.R = 4;
    p.nn_k = 4;
    auto expectInvalid = [&](const char* what, const std::vector<uint64_t>& off, const std::vector<uint32_t>& it,
                             uint32_t n, const uint64_t* offp, const uint32_t* itp) {
        SetIndex idx(p);
        try {
            idx.build(offp, itp, n, 1);
        } catch (const std::invalid_argument&) {
            return true;
        } catch (...) {
        }
        (void)off;
        (void)it;
        std::fprintf(stderr, "  build accepted / wrong exception: %s\n", what);
        return false;
    };
    const std::vector<uint32_t> it{1, 2, 3, 4, 5, 6};
    const std::vector<uint64_t> o0{1, 3, 6}, o1{0, 5, 3, 6}, o2{0, 3, 2};
    bool ok = true;
    ok &= expectInvalid("offsets[0] != 0", o0, it, 2, o0.data(), it.data());
    ok &= expectInvalid("non-monotone offsets", o1, it, 3, o1.data(), it.data());
    ok &= expectInvalid("last row shrinks", o2, it, 2, o2.data(), it.data());
    ok &= expectInvalid("null offsets", o0, it, 2, nullptr, it.data());
    ok &= expectInvalid("null items with nnz > 0", o0, it, 2, std::vector<uint64_t>{0, 3, 6}.data(), nullptr);
    CHECK(ok, "bad CSR must throw std::invalid_argument");
    // a rejected build must not clobber an existing index
    std::mt19937_64 rng(13);
    std::vector<Set> rows;
    genData(rng, 100, rows);
    Csr c = toCsr(rows);
    SetIndex idx(p);
    idx.build(c.off.data(), c.items.data(), c.n, 1);
    try {
        idx.build(o1.data(), it.data(), 3, 1);
    } catch (const std::invalid_argument&) {
    }
    CHECK(idx.size() == 100, "failed build must leave the previous index, size=%u", idx.size());
}

// A row longer than UINT32_MAX would truncate in ingest()'s uint32 lens / SetData::len(). A real >4G
// row is infeasible, but build() validates offsets before touching items, so offsets alone (items
// never dereferenced) reach the check. The message must name the row length, not the null items.
static void test_build_rejects_oversize_row() {
    SetIndexParams p;
    p.R = 4;
    p.nn_k = 4;
    const std::vector<uint64_t> off{0, (uint64_t)UINT32_MAX + 1};
    const uint32_t dummy = 0;
    for (const uint32_t* itp : {&dummy, (const uint32_t*)nullptr}) {
        SetIndex idx(p);
        std::string msg;
        try {
            idx.build(off.data(), itp, 1, 1);
        } catch (const std::invalid_argument& e) {
            msg = e.what();
        } catch (...) {
            msg = "<other>";
        }
        CHECK(msg.find("row too long") != std::string::npos, "oversize row: got '%s'", msg.c_str());
        CHECK(idx.size() == 0, "rejected build must leave the index empty");
    }
}

// Landmarks are stored last in setindex.bin (header n_lm_stored @60). They depend only on the data,
// the seed and the medoid, never on the (thread-order dependent) graph, so they must be identical
// for any thread count, including when the farthest-first argmax has many exact ties.
static std::vector<uint32_t> savedLandmarks(const Csr& c, uint32_t n_landmark, int nt) {
    SetIndexParams p;
    p.R = 8;
    p.nn_k = 8;
    p.n_landmark = n_landmark;
    SetIndex idx(p);
    idx.build(c.off.data(), c.items.data(), c.n, nt);
    char tmpl[] = "/tmp/setindex_lm_XXXXXX";
    if (!mkdtemp(tmpl)) throw std::runtime_error("mkdtemp");
    idx.save(tmpl);
    const Bytes b = readFile(std::string(tmpl) + "/setindex.bin");
    std::filesystem::remove_all(tmpl);
    const uint32_t k = rd<uint32_t>(b, 60);
    std::vector<uint32_t> lm(k);
    if (k) std::memcpy(lm.data(), b.data() + b.size() - (size_t)k * 4, (size_t)k * 4);
    return lm;
}

static void test_landmarks_thread_invariant() {
    std::mt19937_64 rng(21);
    std::vector<Set> rows;
    genData(rng, 3000, rows);
    std::vector<Set> ties; // disjoint singletons + duplicates: almost every distance is exactly 1 or 0
    for (uint32_t i = 0; i < 3000; ++i) ties.push_back(Set{i % 700});
    for (const auto* data : {&rows, &ties}) {
        const Csr c = toCsr(*data);
        const auto a = savedLandmarks(c, 64, 1);
        const auto b = savedLandmarks(c, 64, 8);
        CHECK(a.size() > 1, "expected several landmarks, got %zu", a.size());
        CHECK(a == b, "landmarks differ between nt=1 and nt=8");
    }
}

static void test_tiny_n() {
    SetIndexParams p;
    p.R = 4;
    p.nn_k = 4;
    uint32_t ids[4];
    float ds[4];
    Set q{1, 2};
    { // n == 0
        SetIndex idx(p);
        const uint64_t off[1] = {0};
        idx.build(off, nullptr, 0, 1);
        CHECK(idx.size() == 0, "n==0 size");
        CHECK(idx.search(q.data(), 2, 3, SetSearchParams{}, ids, ds) == 0, "n==0 search returns 0");
        char tmpl[] = "/tmp/setindex_n0_XXXXXX";
        CHECK(mkdtemp(tmpl) != nullptr, "mkdtemp");
        idx.save(tmpl);
        SetIndex b(p);
        b.load(tmpl);
        std::filesystem::remove_all(tmpl);
        CHECK(b.size() == 0 && b.search(q.data(), 2, 3, SetSearchParams{}, ids, ds) == 0, "n==0 save/load");
    }
    { // n == 1, with and without signatures
        for (uint32_t sig : {0u, 256u}) {
            SetIndexParams p1 = p;
            p1.sig_bits = sig;
            SetIndex idx(p1);
            const uint64_t off[2] = {0, 3};
            const uint32_t it[3] = {9, 4, 4};
            idx.build(off, it, 1, 1);
            CHECK(idx.size() == 1, "n==1 size");
            Set qq{4, 9};
            CHECK(idx.search(qq.data(), 2, 3, SetSearchParams{}, ids, ds) == 1, "n==1 returns 1 (k>n)");
            CHECK(ids[0] == 0 && ds[0] == 0.0f, "n==1 exact hit, sig=%u", sig);
        }
    }
}

static void test_rerank_below_k() {
    std::mt19937_64 rng(14);
    std::vector<Set> rows;
    genData(rng, 2000, rows);
    Csr c = toCsr(rows);
    SetIndexParams p;
    p.R = 32;
    p.nn_k = 48;
    p.sig_bits = 512;
    SetIndex idx(p);
    idx.build(c.off.data(), c.items.data(), c.n, 2);
    int diff = 0;
    for (int qi = 0; qi < 30; ++qi) {
        const Set& q = rows[qi * 37];
        SetSearchParams a, b;
        a.ef = b.ef = 64;
        a.rerank = 3;
        b.rerank = 10;
        uint32_t ia[10], ib[10];
        float da[10], db[10];
        const uint32_t ga = idx.search(q.data(), (uint32_t)q.size(), 10, a, ia, da);
        const uint32_t gb = idx.search(q.data(), (uint32_t)q.size(), 10, b, ib, db);
        CHECK(ga == 10 && gb == 10, "k results expected");
        for (uint32_t i = 1; i < ga; ++i) CHECK(da[i - 1] <= da[i], "ascending");
        for (uint32_t i = 0; i < ga; ++i)
            CHECK(std::fabs(da[i] - oracleDist(q, rows[ia[i]])) < 1e-6, "exact distances");
        diff += !std::equal(ia, ia + ga, ib);
    }
    CHECK(diff == 0, "rerank < k must behave like rerank == k, %d/30 queries differ", diff);
}

// --- 5. hardening round 2: offsets bounds, atomic concurrent save, unbuilt save, landmark count ---
// n=8 all-empty sets: nnz == 0 so items.data() is null; a patched interior offset used to make
// load() run is_sorted over (null + off[i], null + off[i+1]) before any bound check (SIGSEGV).
static Bytes emptyRowsFile() {
    SetIndexParams p;
    p.R = 4;
    p.nn_k = 4;
    SetIndex idx(p);
    const uint64_t off[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    idx.build(off, nullptr, 8, 1);
    char tmpl[] = "/tmp/setindex_emptyrows_XXXXXX";
    if (!mkdtemp(tmpl)) throw std::runtime_error("mkdtemp");
    idx.save(tmpl);
    Bytes b = readFile(std::string(tmpl) + "/setindex.bin");
    std::filesystem::remove_all(tmpl);
    return b;
}

static void test_load_corrupt_offsets() {
    const Bytes empty = emptyRowsFile();
    CHECK(loadIsSafe(empty, false), "pristine all-empty-rows file must load and search cleanly");
    const size_t offp = 64;
    int bad = 0;
    auto expectReject = [&](const char* what, Bytes b) {
        if (!loadIsSafe(b, true)) {
            ++bad;
            std::fprintf(stderr, "  corrupt file accepted or crashed: %s\n", what);
        }
    };
    {
        Bytes b = empty;
        wr<uint64_t>(b, offp + 8, 2);
        expectReject("nnz=0, off[1]=2", b);
    }
    {
        Bytes b = empty;
        wr<uint64_t>(b, offp + 4 * 8, (uint64_t)1 << 40);
        expectReject("nnz=0, off[4]=2^40", b);
    }
    const Bytes good = goodIndexFile(0);
    const uint32_t n = rd<uint32_t>(good, 48);
    const uint64_t nnz = rd<uint64_t>(good, 40);
    for (uint32_t i : {1u, n / 2, n - 1}) { // an interior offset beyond nnz, not just beyond the buffer
        Bytes b = good;
        wr<uint64_t>(b, offp + (size_t)i * 8, (uint64_t)1 << 40);
        expectReject("middle off[i] >> nnz", b);
        Bytes c = good;
        wr<uint64_t>(c, offp + (size_t)i * 8, nnz + 1);
        expectReject("middle off[i] = nnz+1", c);
    }
    // header n_landmark < n_lm_stored would make every search seed O(n) landmarks
    const uint32_t nlm = rd<uint32_t>(good, 60);
    CHECK(nlm > 1, "need landmarks");
    {
        Bytes b = good;
        wr<uint32_t>(b, 56, nlm - 1);
        expectReject("n_lm_stored > n_landmark", b);
    }
    CHECK(bad == 0, "%d corrupt-offset cases were not rejected cleanly", bad);
}

static void test_save_unbuilt_roundtrips() {
    SetIndex a; // never built
    char tmpl[] = "/tmp/setindex_unbuilt_XXXXXX";
    CHECK(mkdtemp(tmpl) != nullptr, "mkdtemp");
    bool saved = true, loaded = true;
    uint32_t sz = 99;
    try {
        a.save(tmpl);
    } catch (const std::exception&) {
        saved = false;
    }
    if (saved) {
        SetIndex b;
        try {
            b.load(tmpl);
            sz = b.size();
        } catch (const std::exception&) {
            loaded = false;
        }
    }
    std::filesystem::remove_all(tmpl);
    CHECK(saved, "save() of a never-built index must not throw");
    CHECK(loaded && sz == 0, "unbuilt save must round-trip to an empty index (loaded=%d size=%u)", (int)loaded, sz);
}

// Several savers (distinct SetIndex objects, different sizes) share one directory while a reader
// loops on load(): the reader must never see a partial/mixed file and no save() may throw.
static void test_concurrent_save_atomic() {
    constexpr int kSavers = 3, kIters = 30;
    const uint32_t sizes[kSavers] = {60, 130, 200};
    std::vector<SetIndex> idx;
    idx.reserve(kSavers);
    for (int s = 0; s < kSavers; ++s) {
        std::mt19937_64 rng(100 + s);
        std::vector<Set> rows;
        genData(rng, sizes[s], rows);
        Csr c = toCsr(rows);
        SetIndexParams p;
        p.R = 16;
        p.nn_k = 24;
        idx.emplace_back(p);
        idx.back().build(c.off.data(), c.items.data(), c.n, 1);
    }
    char tmpl[] = "/tmp/setindex_concsave_XXXXXX";
    CHECK(mkdtemp(tmpl) != nullptr, "mkdtemp");
    const std::string dir = tmpl;
    idx[0].save(dir);
    std::atomic<int> save_err{0}, bad_load{0}, loads{0}, running{kSavers};
    std::string first_err;
    std::mutex mu;
    std::vector<std::thread> th;
    for (int s = 0; s < kSavers; ++s)
        th.emplace_back([&, s] {
            for (int i = 0; i < kIters; ++i) {
                try {
                    idx[s].save(dir);
                } catch (const std::exception& e) {
                    if (!save_err.fetch_add(1)) {
                        std::lock_guard<std::mutex> g(mu);
                        first_err = e.what();
                    }
                }
            }
            --running;
        });
    std::string first_bad;
    th.emplace_back([&] {
        while (running.load() > 0) {
            SetIndex r;
            try {
                r.load(dir);
            } catch (const std::exception& e) {
                if (!bad_load.fetch_add(1)) {
                    std::lock_guard<std::mutex> g(mu);
                    first_bad = e.what();
                }
            }
            ++loads;
        }
    });
    for (auto& t : th) t.join();
    size_t leftovers = 0;
    for (const auto& e : std::filesystem::directory_iterator(dir)) leftovers += e.path().filename() != "setindex.bin";
    std::filesystem::remove_all(tmpl);
    CHECK(save_err == 0, "%d save() calls threw (first: %s)", save_err.load(), first_err.c_str());
    CHECK(bad_load == 0, "%d/%d loads saw a bad file (first: %s)", bad_load.load(), loads.load(), first_bad.c_str());
    CHECK(leftovers == 0, "%zu stray files left in the save dir", leftovers);
}

// --- 6. integrity: whole-file checksum, semantic header validation, shared ctor validation -----
// Any single-bit flip anywhere in the 64-byte header (magic, params, pads, seed, counts) must be
// rejected, for an exact index and a MinHash-routing one.
static void test_header_bitflip_sweep() {
    for (uint32_t sig : {0u, 256u}) {
        const Bytes good = goodIndexFile(sig);
        CHECK(loadIsSafe(good, false), "pristine file must load, sig=%u", sig);
        int bad = 0;
        for (size_t byte = 0; byte < 64; ++byte)
            for (int bit = 0; bit < 8; ++bit) {
                Bytes b = good;
                b[byte] ^= (char)(1 << bit);
                if (!loadIsSafe(b, true)) {
                    if (++bad <= 8)
                        std::fprintf(stderr, "  header flip accepted: sig=%u byte=%zu bit=%d\n", sig, byte, bit);
                }
            }
        CHECK(bad == 0, "%d/512 header bit flips were accepted, sig=%u", bad, sig);
    }
}

// Payload corruption that keeps the file structurally valid (ids in range, rows ascending) cannot be
// found by structure checks; only an integrity checksum catches it.
static void test_payload_corruption_detected() {
    const Bytes good = goodIndexFile(0);
    const uint32_t R = rd<uint32_t>(good, 8), n = rd<uint32_t>(good, 48);
    const uint64_t nnz = rd<uint64_t>(good, 40);
    const size_t adjp = 64 + (size_t)(n + 1) * 8 + nnz * 4;
    int bad = 0;
    auto expectReject = [&](const char* what, const Bytes& b) {
        if (!loadIsSafe(b, true)) {
            ++bad;
            std::fprintf(stderr, "  payload corruption accepted or crashed: %s\n", what);
        }
    };
    { // re-point one adjacency edge at another valid node
        Bytes b = good;
        bool done = false;
        for (size_t i = 0; i < (size_t)n * R && !done; ++i) {
            const uint32_t v = rd<uint32_t>(b, adjp + i * 4);
            if (v != 0xFFFFFFFFu) {
                wr<uint32_t>(b, adjp + i * 4, (v + 1) % n);
                done = true;
            }
        }
        CHECK(done, "need an adjacency edge");
        expectReject("adjacency edge re-pointed", b);
    }
    { // swap two adjacent adjacency entries of one node (order is search-visible)
        Bytes b = good;
        bool done = false;
        for (uint32_t u = 0; u < n && !done; ++u) {
            const uint32_t x = rd<uint32_t>(b, adjp + (size_t)u * R * 4),
                           y = rd<uint32_t>(b, adjp + ((size_t)u * R + 1) * 4);
            if (x != y && x != 0xFFFFFFFFu && y != 0xFFFFFFFFu) {
                wr<uint32_t>(b, adjp + (size_t)u * R * 4, y);
                wr<uint32_t>(b, adjp + ((size_t)u * R + 1) * 4, x);
                done = true;
            }
        }
        CHECK(done, "need two edges on one node");
        expectReject("adjacency entries swapped", b);
    }
    { // medoid moved to another valid node
        Bytes b = good;
        wr<uint32_t>(b, 52, (rd<uint32_t>(b, 52) + 1) % n);
        expectReject("medoid moved", b);
    }
    std::mt19937_64 rng(77);
    for (int t = 0; t < 1500; ++t) {
        Bytes b = good;
        b[64 + rng() % (b.size() - 64)] ^= (char)(1 << (rng() % 8));
        expectReject("random payload bit flip", b);
    }
    CHECK(bad == 0, "%d payload-corrupted files were not rejected", bad);
}

static void test_ctor_validates_params() {
    auto rejects = [](const char* what, SetIndexParams p) {
        try {
            SetIndex x(p);
        } catch (const std::invalid_argument&) {
            return true;
        } catch (...) {
        }
        std::fprintf(stderr, "  ctor accepted / wrong exception: %s\n", what);
        return false;
    };
    const float nanf_ = std::nanf(""), inf = INFINITY;
    bool ok = true;
    auto with = [](auto f) {
        SetIndexParams p;
        f(p);
        return p;
    };
    ok &= rejects("R=0", with([](auto& p) { p.R = 0; }));
    ok &= rejects("R=513", with([](auto& p) { p.R = 513; }));
    ok &= rejects("nn_k=0", with([](auto& p) { p.nn_k = 0; }));
    ok &= rejects("sig_bits=7", with([](auto& p) { p.sig_bits = 7; }));
    ok &= rejects("sig_bits=65", with([](auto& p) { p.sig_bits = 65; }));
    ok &= rejects("sig_bits=1088", with([](auto& p) { p.sig_bits = 1088; }));
    ok &= rejects("alpha=0", with([](auto& p) { p.alpha = 0.f; }));
    ok &= rejects("alpha<0", with([](auto& p) { p.alpha = -1.f; }));
    ok &= rejects("alpha=NaN", with([&](auto& p) { p.alpha = nanf_; }));
    ok &= rejects("alpha=inf", with([&](auto& p) { p.alpha = inf; }));
    ok &= rejects("nnd_delta<0", with([](auto& p) { p.nnd_delta = -0.5f; }));
    ok &= rejects("nnd_delta=NaN", with([&](auto& p) { p.nnd_delta = nanf_; }));
    CHECK(ok, "SetIndex ctor must reject invalid params with std::invalid_argument");
    // boundary values that load() accepts must also be constructible
    for (const auto& p : {with([](auto& p) {
                              p.R = 1;
                              p.nn_k = 1;
                          }),
                          with([](auto& p) { p.R = 512; }), with([](auto& p) { p.sig_bits = 1024; }),
                          with([](auto& p) { p.n_landmark = 0; }), with([](auto& p) {
                              p.alpha = 1e-3f;
                              p.nnd_delta = 0.f;
                              p.nnd_iters = 0;
                          })})
        SetIndex x(p); // must not throw
}

// What the ctor accepts, save() must write and load() must accept: an unbuilt index round-trips.
static void test_unbuilt_roundtrip_boundary() {
    const std::vector<SetIndexParams> cases = [] {
        std::vector<SetIndexParams> v;
        auto add = [&](auto f) {
            SetIndexParams p;
            f(p);
            v.push_back(p);
        };
        add([](auto& p) {
            p.R = 1;
            p.nn_k = 1;
        });
        add([](auto& p) {
            p.R = 512;
            p.nn_k = 512;
        });
        add([](auto& p) { p.sig_bits = 64; });
        add([](auto& p) { p.sig_bits = 1024; });
        add([](auto& p) { p.n_landmark = 0; });
        add([](auto& p) { p.n_landmark = 0xFFFFFFFFu; });
        add([](auto& p) { p.alpha = 1e-3f; });
        add([](auto& p) { p.alpha = 3e38f; });
        add([](auto& p) { p.seed = ~0ull; });
        return v;
    }();
    int i = 0;
    for (const auto& p : cases) {
        char tmpl[] = "/tmp/setindex_bound_XXXXXX";
        CHECK(mkdtemp(tmpl) != nullptr, "mkdtemp");
        bool ok = true;
        uint32_t sz = 99;
        std::string why;
        try {
            SetIndex a(p);
            a.save(tmpl);
            SetIndex b(p);
            b.load(tmpl);
            sz = b.size();
        } catch (const std::exception& e) {
            ok = false;
            why = e.what();
        }
        std::filesystem::remove_all(tmpl);
        CHECK(ok && sz == 0, "unbuilt boundary case %d must round-trip (%s)", i, why.c_str());
        ++i;
    }
}

// --- 7. semantic validation behind a VALID checksum ----------------------------------------------
// Sections 4 and 6 write corrupt bytes without fixing the checksum, so load() rejects them at the
// checksum and never reaches the semantic checks. These tests patch a field and then recompute the
// SETIDX02 checksum (reimplemented here from the documented algorithm: src/SetIndex.cpp Hash64 over
// the header with checksum@24 zeroed, then off, items, adj, landmarks, each section hashed with its
// byte length mixed in), so each case reaches exactly one semantic check. Every case also names the
// rejection reason it expects: a case that merely threw "checksum mismatch" or tripped a different
// check would otherwise keep passing after the check it targets is deleted.
static uint64_t refChecksum(const Bytes& b) {
    const uint32_t R = rd<uint32_t>(b, 8), n = rd<uint32_t>(b, 48), nlm = rd<uint32_t>(b, 60);
    const uint64_t nnz = rd<uint64_t>(b, 40);
    const size_t offw = (size_t)(n + 1) * 8, itw = (size_t)nnz * 4, adjw = (size_t)n * R * 4, lmw = (size_t)nlm * 4;
    if (64 + offw + itw + adjw + lmw != b.size())
        throw std::runtime_error("refChecksum: file size does not match its own header");
    uint64_t h = 0x9E3779B97F4A7C15ull;
    auto mix = [&](uint64_t w) {
        h = (h ^ w) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 29;
    };
    auto update = [&](const char* p, size_t len) {
        size_t i = 0;
        for (; i + 8 <= len; i += 8) {
            uint64_t w;
            std::memcpy(&w, p + i, 8);
            mix(w);
        }
        if (i < len) {
            uint64_t w = 0;
            std::memcpy(&w, p + i, len - i);
            mix(w);
        }
        mix(len);
    };
    char hdr[64];
    std::memcpy(hdr, b.data(), 64);
    std::memset(hdr + 24, 0, 8);
    update(hdr, 64);
    size_t at = 64;
    for (size_t len : {offw, itw, adjw, lmw}) {
        update(b.data() + at, len);
        at += len;
    }
    return h;
}
static Bytes refresh(Bytes b) {
    wr<uint64_t>(b, 24, refChecksum(b));
    return b;
}

// true iff load() accepts `bytes` (unlike loadIsSafe(false), which also passes when load() throws).
static bool loadsOk(const Bytes& bytes) {
    char tmpl[] = "/tmp/setindex_ok_XXXXXX";
    if (!mkdtemp(tmpl)) return false;
    {
        std::ofstream f(std::string(tmpl) + "/setindex.bin", std::ios::binary | std::ios::trunc);
        f.write(bytes.data(), (std::streamsize)bytes.size());
    }
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid == 0) {
        alarm(20);
        try {
            SetIndex s;
            s.load(tmpl);
            _exit(0);
        } catch (const std::exception&) {
            _exit(1);
        }
    }
    int st = 0;
    waitpid(pid, &st, 0);
    std::filesystem::remove_all(tmpl);
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

struct Layout {
    uint32_t R, n, nlm;
    uint64_t nnz;
    size_t offp, itp, adjp, lmp;
};
static Layout layoutOf(const Bytes& b) {
    Layout l;
    l.R = rd<uint32_t>(b, 8);
    l.n = rd<uint32_t>(b, 48);
    l.nlm = rd<uint32_t>(b, 60);
    l.nnz = rd<uint64_t>(b, 40);
    l.offp = 64;
    l.itp = l.offp + (size_t)(l.n + 1) * 8;
    l.adjp = l.itp + l.nnz * 4;
    l.lmp = l.adjp + (size_t)l.n * l.R * 4;
    return l;
}

// Guard against the helper drifting from the library: it must reproduce the stored checksum of
// untouched files, and a field change that is semantically valid must load once refreshed (so a
// "rejected" verdict in the cases below is never just a wrong checksum).
static void test_checksum_helper_matches_library() {
    std::vector<Bytes> files{goodIndexFile(0), goodIndexFile(256), emptyRowsFile()};
    { // never-built index
        SetIndex a;
        char tmpl[] = "/tmp/setindex_hlp_XXXXXX";
        CHECK(mkdtemp(tmpl) != nullptr, "mkdtemp");
        a.save(tmpl);
        files.push_back(readFile(std::string(tmpl) + "/setindex.bin"));
        std::filesystem::remove_all(tmpl);
    }
    int i = 0;
    for (const Bytes& f : files) {
        CHECK(refChecksum(f) == rd<uint64_t>(f, 24), "helper checksum differs from the library's stored value, file %d",
              i);
        CHECK(refresh(f) == f, "refresh() must be the identity on an untouched file, file %d", i);
        ++i;
    }
    const Bytes good = files[0];
    const Layout l = layoutOf(good);
    CHECK(loadsOk(good), "pristine file must load");
    {
        Bytes b = good;
        wr<uint64_t>(b, 32, 12345);
        b = refresh(b);
        CHECK(loadsOk(b), "valid seed change + refresh must load");
        CHECK(b != good, "patch applied");
    }
    {
        Bytes b = good;
        wr<uint32_t>(b, 56, l.nlm + 100);
        b = refresh(b);
        CHECK(loadsOk(b), "larger n_landmark + refresh must load");
    }
    {
        Bytes b = good;
        wr<float>(b, 20, 2.5f);
        b = refresh(b);
        CHECK(loadsOk(b), "valid alpha + refresh must load");
    }
    {
        Bytes b = good;
        wr<uint64_t>(b, 24, rd<uint64_t>(b, 24) ^ 1);
        CHECK(!loadsOk(b), "an unrefreshed patch must still be rejected");
    }
}

// A fresh load of `bytes` into an index that already holds data must throw with a message that
// contains `why`, and leave that index exactly as it was.
static void test_load_semantic_checks_behind_valid_checksum() {
    // victim index, deliberately unlike every corrupted file
    std::mt19937_64 rng(31);
    std::vector<Set> vrows;
    genData(rng, 150, vrows);
    Csr vc = toCsr(vrows);
    SetIndexParams vp;
    vp.R = 12;
    vp.nn_k = 20;
    SetIndex victim(vp);
    victim.build(vc.off.data(), vc.items.data(), vc.n, 1);
    auto snap = [&](SetIndex& x) {
        std::vector<uint32_t> out{x.size()};
        for (int qi = 0; qi < 6; ++qi) {
            const Set& q = vrows[qi * 17];
            uint32_t ids[8];
            float ds[8];
            const uint32_t g = x.search(q.data(), (uint32_t)q.size(), 8, SetSearchParams{}, ids, ds);
            out.push_back(g);
            for (uint32_t i = 0; i < g; ++i) {
                out.push_back(ids[i]);
                uint32_t d;
                std::memcpy(&d, &ds[i], 4);
                out.push_back(d);
            }
        }
        return out;
    };
    const std::vector<uint32_t> ref = snap(victim);
    CHECK(ref[0] == 150 && ref.size() > 20, "victim snapshot");

    int bad = 0, cases = 0;
    auto expectRejected = [&](const char* name, const Bytes& bytes, const char* why) {
        ++cases;
        char tmpl[] = "/tmp/setindex_sem_XXXXXX";
        if (!mkdtemp(tmpl)) {
            ++bad;
            return;
        }
        {
            std::ofstream f(std::string(tmpl) + "/setindex.bin", std::ios::binary | std::ios::trunc);
            f.write(bytes.data(), (std::streamsize)bytes.size());
        }
        std::fflush(nullptr);
        const pid_t pid = fork(); // a crash or hang is a failed case, not a dead test binary
        if (pid == 0) {
            alarm(20);
            std::string msg;
            try {
                victim.load(tmpl);
            } catch (const std::exception& e) {
                msg = e.what();
            }
            if (msg.empty()) {
                std::fprintf(stderr, "  [%s] corrupt file ACCEPTED\n", name);
                _exit(3);
            }
            if (msg.find(why) == std::string::npos) {
                std::fprintf(stderr, "  [%s] rejected for another reason: \"%s\" (expected \"%s\")\n", name,
                             msg.c_str(), why);
                _exit(4);
            }
            if (snap(victim) != ref) {
                std::fprintf(stderr, "  [%s] failed load changed the existing index\n", name);
                _exit(5);
            }
            _exit(0);
        }
        int st = 0;
        waitpid(pid, &st, 0);
        std::filesystem::remove_all(tmpl);
        if (!(WIFEXITED(st) && WEXITSTATUS(st) == 0)) {
            ++bad;
            if (!WIFEXITED(st)) std::fprintf(stderr, "  [%s] load crashed/hung (status %d)\n", name, st);
        }
    };

    const Bytes good = goodIndexFile(0);
    CHECK(refresh(good) == good, "helper sanity");
    const Layout l = layoutOf(good);
    CHECK(l.nlm >= 2 && l.n == 200 && l.nnz > 400, "layout assumption");
    auto patched = [&](auto f) {
        Bytes b = good;
        f(b);
        return refresh(b);
    };
    constexpr uint32_t kNoneU = 0xFFFFFFFFu;

    // -- params behind validateParams (alpha@20 sig_bits@16 nn_k@12 R@8)
    for (float a : {std::nanf(""), INFINITY, -INFINITY, 0.0f, -1.0f, -0.0f})
        expectRejected("alpha", patched([&](Bytes& b) { wr<float>(b, 20, a); }), "alpha");
    for (uint32_t v : {7u, 65u, 2048u, 1088u})
        expectRejected("sig_bits", patched([&](Bytes& b) { wr<uint32_t>(b, 16, v); }), "sig_bits");
    expectRejected("nn_k=0", patched([&](Bytes& b) { wr<uint32_t>(b, 12, 0); }), "nn_k");
    for (uint32_t Rn : {0u, 513u, 4096u}) { // re-lay the file out so only R is wrong, not the size
        Bytes b(good.begin(), good.begin() + (long)l.adjp);
        b.insert(b.end(), (size_t)l.n * Rn * 4, (char)0xFF);
        b.insert(b.end(), good.begin() + (long)l.lmp, good.end());
        wr<uint32_t>(b, 8, Rn);
        expectRejected("R", refresh(b), "bad R");
    }
    // -- landmarks
    expectRejected("n_lm_stored > n_landmark", patched([&](Bytes& b) { wr<uint32_t>(b, 56, l.nlm - 1); }),
                   "landmark count");
    expectRejected("n_landmark = 0", patched([&](Bytes& b) { wr<uint32_t>(b, 56, 0); }), "landmark count");
    for (uint32_t v : {l.n, l.n + 1, 0x00FFFFFFu, kNoneU})
        expectRejected("landmark >= n", patched([&](Bytes& b) { wr<uint32_t>(b, l.lmp, v); }), "landmark out of range");
    expectRejected("last landmark >= n",
                   patched([&](Bytes& b) { wr<uint32_t>(b, l.lmp + (size_t)(l.nlm - 1) * 4, l.n); }),
                   "landmark out of range");
    { // n_lm_stored > n while still <= n_landmark: one extra (otherwise valid) landmark on an n=8 index
        const Bytes e = emptyRowsFile();
        const Layout le = layoutOf(e);
        CHECK(le.nlm == le.n && le.n == 8, "empty-rows layout");
        Bytes b = e;
        b.insert(b.end(), 4, 0);
        wr<uint32_t>(b, 60, le.nlm + 1);
        expectRejected("n_lm_stored > n", refresh(b), "landmark count");
    }
    // -- medoid
    for (uint32_t v : {l.n, l.n + 1, 0x00FFFFFFu, kNoneU})
        expectRejected("medoid >= n", patched([&](Bytes& b) { wr<uint32_t>(b, 52, v); }), "medoid");
    { // n == 0: the only legal medoid is 0
        SetIndex z;
        char tmpl[] = "/tmp/setindex_n0m_XXXXXX";
        CHECK(mkdtemp(tmpl) != nullptr, "mkdtemp");
        const uint64_t off0[1] = {0};
        z.build(off0, nullptr, 0, 1);
        z.save(tmpl);
        Bytes b = readFile(std::string(tmpl) + "/setindex.bin");
        std::filesystem::remove_all(tmpl);
        wr<uint32_t>(b, 52, 1);
        expectRejected("medoid=1 on n=0", refresh(b), "medoid");
    }
    // -- offsets
    expectRejected("off[0] != 0", patched([&](Bytes& b) { wr<uint64_t>(b, l.offp, 1); }), "inconsistent offsets");
    expectRejected("off[n] != nnz (short)",
                   patched([&](Bytes& b) { wr<uint64_t>(b, l.offp + (size_t)l.n * 8, l.nnz - 1); }),
                   "inconsistent offsets");
    expectRejected("off[n] != nnz (long)",
                   patched([&](Bytes& b) { wr<uint64_t>(b, l.offp + (size_t)l.n * 8, l.nnz + 1); }),
                   "inconsistent offsets");
    for (uint32_t i : {2u, l.n / 2, l.n - 2}) { // off[i+1] = off[i] - 1 (interior, so off[n] == nnz still holds)
        Bytes g = good;
        const uint64_t hi = rd<uint64_t>(g, l.offp + (size_t)i * 8);
        CHECK(hi >= 1, "off[%u] >= 1", i);
        wr<uint64_t>(g, l.offp + (size_t)(i + 1) * 8, hi - 1);
        expectRejected("off non-monotone", refresh(g), "not monotone");
    }
    for (uint32_t i : {1u, l.n / 2, l.n - 1})
        expectRejected("off[i] > nnz", patched([&](Bytes& b) { wr<uint64_t>(b, l.offp + (size_t)i * 8, l.nnz + 1); }),
                       "beyond nnz");
    expectRejected("off[i] = 2^40",
                   patched([&](Bytes& b) { wr<uint64_t>(b, l.offp + (size_t)(l.n / 2) * 8, (uint64_t)1 << 40); }),
                   "beyond nnz");
    { // nnz = 0 (null items): off[1] = 2 and off[4] = 2^40
        const Bytes e = emptyRowsFile();
        expectRejected(
            "nnz=0 off[1]=2",
            [&] {
                Bytes b = e;
                wr<uint64_t>(b, 64 + 8, 2);
                return refresh(b);
            }(),
            "beyond nnz");
        expectRejected(
            "nnz=0 off[4]=2^40",
            [&] {
                Bytes b = e;
                wr<uint64_t>(b, 64 + 4 * 8, (uint64_t)1 << 40);
                return refresh(b);
            }(),
            "beyond nnz");
    }
    // -- rows strictly ascending
    uint32_t row = 0;
    for (; row < l.n; ++row)
        if (rd<uint64_t>(good, l.offp + (size_t)(row + 1) * 8) - rd<uint64_t>(good, l.offp + (size_t)row * 8) >= 3)
            break;
    CHECK(row < l.n, "need a row with >= 3 items");
    const size_t r0 = l.itp + rd<uint64_t>(good, l.offp + (size_t)row * 8) * 4;
    expectRejected("row duplicate (first pair)",
                   patched([&](Bytes& b) { wr<uint32_t>(b, r0 + 4, rd<uint32_t>(b, r0)); }), "strictly ascending");
    expectRejected("row duplicate (second pair)",
                   patched([&](Bytes& b) { wr<uint32_t>(b, r0 + 8, rd<uint32_t>(b, r0 + 4)); }), "strictly ascending");
    expectRejected("row descending", patched([&](Bytes& b) {
                       const uint32_t a = rd<uint32_t>(b, r0), c = rd<uint32_t>(b, r0 + 4);
                       wr<uint32_t>(b, r0, c);
                       wr<uint32_t>(b, r0 + 4, a);
                   }),
                   "strictly ascending");
    expectRejected("row descending (reversed)", patched([&](Bytes& b) {
                       const uint32_t a = rd<uint32_t>(b, r0), c = rd<uint32_t>(b, r0 + 8);
                       wr<uint32_t>(b, r0, c);
                       wr<uint32_t>(b, r0 + 8, a);
                   }),
                   "strictly ascending");
    // -- adjacency ids
    size_t ai = 0;
    for (; ai < (size_t)l.n * l.R; ++ai)
        if (rd<uint32_t>(good, l.adjp + ai * 4) != kNoneU) break;
    CHECK(ai < (size_t)l.n * l.R, "need an adjacency edge");
    for (uint32_t v : {l.n, l.n + 1, 0x7FFFFFFFu, kNoneU - 1})
        expectRejected("adj >= n", patched([&](Bytes& b) { wr<uint32_t>(b, l.adjp + ai * 4, v); }), "adjacency");
    expectRejected("adj >= n (last slot)",
                   patched([&](Bytes& b) { wr<uint32_t>(b, l.adjp + ((size_t)l.n * l.R - 1) * 4, l.n); }), "adjacency");

    CHECK(cases >= 45, "expected many cases, ran %d", cases);
    CHECK(bad == 0, "%d/%d semantic-corruption cases were not rejected as intended", bad, cases);
}

static void test_intersect_disjoint_and_4x4() {
    std::mt19937_64 rng(991);
    // Disjoint-range O(1) reject cases
    const Set lo{1, 5, 10, 15, 20, 25, 30, 35, 40};
    const Set hi{41, 50, 60, 70, 80, 90, 100, 110, 120};
    CHECK(setIntersect(lo.data(), (uint32_t)lo.size(), hi.data(), (uint32_t)hi.size()) == 0, "disjoint lo<hi");
    CHECK(setIntersect(hi.data(), (uint32_t)hi.size(), lo.data(), (uint32_t)lo.size()) == 0, "disjoint hi>lo");
    // Lengths 0..64 spanning small-set AVX-512, 8x8, 16x16 and tails
    for (uint32_t la : {0u, 1u, 3u, 7u, 8u, 9u, 15u, 16u, 17u, 24u, 32u, 48u, 64u}) {
        for (uint32_t lb : {0u, 1u, 4u, 8u, 12u, 16u, 20u, 32u, 48u, 64u}) {
            for (int rep = 0; rep < 5; ++rep) {
                Set a = randSet(rng, la, 96);
                Set b = randSet(rng, lb, 96);
                const uint32_t exp = setIntersectScalar(a.data(), (uint32_t)a.size(), b.data(), (uint32_t)b.size());
                const uint32_t got = setIntersect(a.data(), (uint32_t)a.size(), b.data(), (uint32_t)b.size());
                CHECK(got == exp, "small/mid intersect mismatch la=%zu lb=%zu exp=%u got=%u", a.size(), b.size(), exp,
                      got);
            }
        }
    }
}

static void test_pruning_and_qbits() {
    std::mt19937_64 rng(12345);
    std::vector<Set> rows;
    genData(rng, 600, rows);
    // Mix in very short & long sets and query with items > max_item_r to stress length/Bloom/qbits guards.
    for (uint32_t i = 0; i < 20; ++i) rows[i * 11] = Set{i % 5 + 1};
    Csr c = toCsr(rows);
    SetIndexParams p;
    p.R = 32;
    p.nn_k = 48;
    p.sig_bits = 0;
    SetIndex idx(p);
    idx.build(c.off.data(), c.items.data(), c.n, 2);
    SetSearchParams sp;
    sp.ef = 24;
    for (uint32_t qi = 0; qi < 30; ++qi) {
        Set q = rows[qi * 13];
        if (qi % 3 == 0) q.push_back(999999u); // beyond max_item_r
        if (qi % 5 == 0) q.clear();
        uint32_t ids[10];
        float ds[10];
        const uint32_t got = idx.search(q.data(), (uint32_t)q.size(), 10, sp, ids, ds);
        CHECK(got == 10, "got < 10");
        for (uint32_t i = 0; i < got; ++i) {
            CHECK(ids[i] < rows.size(), "id out of range");
            if (i > 0) CHECK(ds[i - 1] <= ds[i], "distances not sorted");
            CHECK(std::fabs(ds[i] - oracleDist(q, rows[ids[i]])) < 1e-6f, "exact dist mismatch with qbits/pruning");
        }
    }
}

static void test_search_batch() {
    std::mt19937_64 rng(777);
    std::vector<Set> rows;
    genData(rng, 400, rows);
    Csr c = toCsr(rows);
    SetIndexParams p;
    p.R = 24;
    p.nn_k = 32;
    p.sig_bits = 0;
    SetIndex idx(p);
    idx.build(c.off.data(), c.items.data(), c.n, 2);
    const uint32_t nq = 40, k = 10;
    Csr qcsr;
    for (uint32_t i = 0; i < nq; ++i) addRow(qcsr, rows[(i * 7) % rows.size()]);
    SetSearchParams sp;
    sp.ef = 48;
    std::vector<uint32_t> batch_ids((size_t)nq * k), seq_ids(k);
    std::vector<float> batch_ds((size_t)nq * k), seq_ds(k);
    idx.searchBatch(qcsr.off.data(), qcsr.items.data(), nq, k, sp, 4, batch_ids.data(), batch_ds.data());
    for (uint32_t qi = 0; qi < nq; ++qi) {
        const uint32_t got = idx.search(qcsr.items.data() + qcsr.off[qi], (uint32_t)(qcsr.off[qi + 1] - qcsr.off[qi]),
                                        k, sp, seq_ids.data(), seq_ds.data());
        CHECK(got == k, "got < k");
        for (uint32_t j = 0; j < got; ++j) {
            CHECK(batch_ids[(size_t)qi * k + j] == seq_ids[j], "searchBatch id mismatch qi=%u j=%u", qi, j);
            CHECK(batch_ds[(size_t)qi * k + j] == seq_ds[j], "searchBatch dist mismatch qi=%u j=%u", qi, j);
        }
    }
}

static void test_adaptive_exact_and_h512_parity() {
    std::mt19937_64 rng(9001);
    std::vector<Set> rows(1200);
    // Mix dense popular items (0..620) to trigger head512=512 + tail, and rare clusters (1000..1100) to trigger
    // adaptive inv-index shortcut.
    for (uint32_t i = 0; i < 1200; ++i) {
        Set s;
        if (i < 120) {
            for (uint32_t j = 0; j < 4u; ++j) s.push_back(1000u + ((i + j * 7u) % 60u));
        } else {
            const uint32_t sz = 4u + (uint32_t)(rng() % 18u);
            for (uint32_t j = 0; j < sz; ++j) s.push_back((uint32_t)(rng() % 620u));
        }
        std::sort(s.begin(), s.end());
        s.erase(std::unique(s.begin(), s.end()), s.end());
        rows[i] = std::move(s);
    }
    Csr c = toCsr(rows);
    SetIndexParams p;
    p.R = 64;
    p.nn_k = 64;
    p.alpha = 1.05f;
    p.sig_bits = 0;
    SetIndex idx(p);
    idx.build(c.off.data(), c.items.data(), c.n, 2);

    const uint32_t k = 10;
    SetSearchParams sp;
    sp.ef = 160;
    for (uint32_t qi = 0; qi < 40; ++qi) {
        // First 20 queries hit rare-item inverted list shortcut; next 20 traverse head512 + tail beam.
        const uint32_t row_id = (qi < 20) ? (qi * 5u) : (200u + (qi - 20u) * 37u);
        const Set& q = rows[row_id];
        uint32_t ids[10];
        float ds[10];
        const uint32_t got = idx.search(q.data(), (uint32_t)q.size(), k, sp, ids, ds);
        CHECK(got == k, "got < k");
        std::vector<float> all_d(rows.size());
        for (size_t r = 0; r < rows.size(); ++r) all_d[r] = oracleDist(q, rows[r]);
        std::vector<float> sorted_d = all_d;
        std::sort(sorted_d.begin(), sorted_d.end());
        for (uint32_t j = 0; j < k; ++j) {
            CHECK(ids[j] < rows.size(), "id out of range");
            CHECK(std::fabs(ds[j] - all_d[ids[j]]) < 1e-6f, "oracle distance mismatch qi=%u j=%u", qi, j);
            if (j > 0) CHECK(ds[j - 1] <= ds[j], "unsorted dist qi=%u", qi);
            // Queries dominated by rare items hit the exact inv-index shortcut (exact top-k match).
            if (qi < 20) CHECK(ds[j] <= sorted_d[j] + 1e-6f, "shortcut non-exact top-%u qi=%u", j, qi);
        }
    }
}

int main() {
    struct T {
        const char* name;
        std::function<void()> fn;
    };
    const T tests[] = {
        {"kernel_path", test_kernel_path},
        {"kernel_random", test_kernel_random},
        {"kernel_edges", test_kernel_edges},
        {"kernel_unequal_lengths", test_kernel_unequal_lengths},
        {"jaccard_dist", test_jaccard_dist},
        {"minhash_isa_equal_and_deterministic", test_minhash_isa_equal_and_deterministic},
        {"minhash_error_bound", test_minhash_error_bound},
        {"ingest_sort_unique", test_ingest_sort_unique},
        {"edge_queries", test_edge_queries},
        {"recall_exact_beam", test_recall_exact_beam},
        {"recall_sig256", test_recall_sig256},
        {"recall_sig512", test_recall_sig512},
        {"save_load_roundtrip", test_save_load_roundtrip},
        {"concurrent_search", test_concurrent_search},
        {"load_corrupt", test_load_corrupt},
        {"load_failure_keeps_state", test_load_failure_keeps_state},
        {"build_rejects_bad_csr", test_build_rejects_bad_csr},
        {"build_rejects_oversize_row", test_build_rejects_oversize_row},
        {"landmarks_thread_invariant", test_landmarks_thread_invariant},
        {"tiny_n", test_tiny_n},
        {"rerank_below_k", test_rerank_below_k},
        {"load_corrupt_offsets", test_load_corrupt_offsets},
        {"save_unbuilt_roundtrips", test_save_unbuilt_roundtrips},
        {"concurrent_save_atomic", test_concurrent_save_atomic},
        {"header_bitflip_sweep", test_header_bitflip_sweep},
        {"payload_corruption_detected", test_payload_corruption_detected},
        {"ctor_validates_params", test_ctor_validates_params},
        {"unbuilt_roundtrip_boundary", test_unbuilt_roundtrip_boundary},
        {"checksum_helper_matches_library", test_checksum_helper_matches_library},
        {"load_semantic_checks_behind_valid_checksum", test_load_semantic_checks_behind_valid_checksum},
        {"intersect_disjoint_and_4x4", test_intersect_disjoint_and_4x4},
        {"pruning_and_qbits", test_pruning_and_qbits},
        {"search_batch", test_search_batch},
        {"adaptive_exact_and_h512_parity", test_adaptive_exact_and_h512_parity},
    };
    int failed_tests = 0;
    for (const auto& t : tests) {
        const int before = g_fail;
        try {
            t.fn();
        } catch (const std::exception& e) {
            ++g_fail;
            std::fprintf(stderr, "  exception: %s\n", e.what());
        }
        const bool ok = g_fail == before;
        failed_tests += !ok;
        std::printf("[%s] %s\n", ok ? " OK " : "FAIL", t.name);
    }
    std::printf("%d/%zu tests failed\n", failed_tests, sizeof(tests) / sizeof(tests[0]));
    return failed_tests ? 1 : 0;
}
