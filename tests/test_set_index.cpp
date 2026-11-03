// Self-contained tests for ArcFlare::SetIndex (CONTEXT.md D4). The oracle here is independent of
// the library: std::set_intersection on std::vector, and brute-force exact Jaccard.
#include "arcflare/SetIndex.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

using namespace ArcFlare;
using Set = std::vector<uint32_t>;

static int g_fail = 0;
#define CHECK(cond, ...)                                                             \
    do {                                                                             \
        if (!(cond)) {                                                               \
            ++g_fail;                                                                \
            std::fprintf(stderr, "  CHECK failed %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                                       \
            std::fprintf(stderr, "\n");                                              \
            return;                                                                  \
        }                                                                            \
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
        std::fprintf(stderr, "  %s: la=%zu lb=%zu want=%u dispatch=%u swapped=%u scalar=%u\n", what,
                     a.size(), b.size(), want, g1, g2, g3);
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
                for (int rep = 0; rep < 8; ++rep)
                    checkPair(randSet(rng, la, u), randSet(rng, lb, u), "random");
    CHECK(g_fail == before, "kernel mismatch vs std::set_intersection");
}

static void test_kernel_edges() {
    const int before = g_fail;
    const Set empty, one{5}, full{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    checkPair(empty, empty, "both empty");
    checkPair(empty, full, "one empty");
    checkPair(full, full, "identical");
    Set disjA, disjB;
    for (uint32_t i = 0; i < 100; ++i) { disjA.push_back(2 * i); disjB.push_back(2 * i + 1); }
    checkPair(disjA, disjB, "disjoint interleaved");
    Set sub(full.begin() + 3, full.begin() + 11);
    checkPair(sub, full, "subset");
    checkPair(one, full, "single hit");
    // UINT32_MAX / high-bit values: block advance must compare unsigned.
    Set hi1{1, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFEu, 0xFFFFFFFFu};
    Set hi2{0x7FFFFFFFu, 0x80000000u, 0x80000001u, 0xFFFFFFFFu};
    checkPair(hi1, hi2, "high-bit values");
    Set big1, big2;  // straddle the sign boundary across several 8-blocks
    for (uint32_t i = 0; i < 64; ++i) { big1.push_back(0x7FFFFFF0u + i); big2.push_back(0x7FFFFFF8u + 2 * i); }
    checkPair(big1, big2, "sign straddle");
    // hit only at first / last element, and 8-multiple boundary +-1
    for (uint32_t n : {7u, 8u, 9u, 15u, 16u, 17u, 63u, 64u, 65u}) {
        Set a, b;
        for (uint32_t i = 0; i < n; ++i) { a.push_back(10 * i + 1); b.push_back(10 * i + 2); }
        b[0] = a[0];
        checkPair(a, b, "first only");
        b[0] = 2; b[n - 1] = a[n - 1];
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
#if defined(__AVX2__)
    CHECK(std::string(setKernelName()) == "avx2", "built with __AVX2__ but kernel=%s (silent scalar fallback)",
          setKernelName());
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
                sum += e; sum2 += e * e;
            }
            const double mean = sum / pairs, sd = std::sqrt(sum2 / pairs - mean * mean);
            const double sd_theory = std::sqrt((1.0 - J * J) / bits);
            CHECK(std::fabs(mean) < 0.01, "bits=%u J=%.2f bias=%.4f", bits, J, mean);
            CHECK(sd <= 1.15 * sd_theory, "bits=%u J=%.2f sd=%.4f theory=%.4f", bits, J, sd, sd_theory);
        }
    }
}

// --- 3. index --------------------------------------------------------------------------
struct Csr { std::vector<uint64_t> off{0}; std::vector<uint32_t> items; uint32_t n = 0; };
static void addRow(Csr& c, const Set& s) { c.items.insert(c.items.end(), s.begin(), s.end()); c.off.push_back(c.items.size()); ++c.n; }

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
        for (uint32_t x : ctr) if (rng() % 100 < 45) s.push_back(x);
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

static Csr toCsr(const std::vector<Set>& rows) { Csr c; for (auto& r : rows) addRow(c, r); return c; }

static void test_ingest_sort_unique() {
    // unsorted rows + duplicate ids must be normalized; results must equal oracle on the cleaned sets.
    std::vector<Set> raw = {{9, 3, 3, 1, 9}, {1, 3, 9}, {4, 4, 4}, {}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}};
    std::vector<Set> clean;
    for (auto r : raw) { std::sort(r.begin(), r.end()); r.erase(std::unique(r.begin(), r.end()), r.end()); clean.push_back(r); }
    Csr c = toCsr(raw);
    SetIndexParams p; p.R = 4; p.nn_k = 4; p.sig_bits = 0;
    SetIndex idx(p);
    idx.build(c.off.data(), c.items.data(), c.n, 1);
    CHECK(idx.size() == 5, "size");
    Set q{3, 9, 1, 1, 3};  // unsorted + dup query
    uint32_t ids[5]; float ds[5];
    SetSearchParams sp; sp.ef = 16;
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
    std::vector<Set> rows; genData(rng, 300, rows);
    Csr c = toCsr(rows);
    SetIndexParams p; p.R = 16; p.nn_k = 24; p.sig_bits = 256;
    SetIndex idx(p);
    idx.build(c.off.data(), c.items.data(), c.n, 1);
    uint32_t ids[400]; float ds[400];
    SetSearchParams sp; sp.ef = 32;
    CHECK(idx.search(nullptr, 0, 10, sp, ids, ds) == 10, "empty query returns k results (all dist 1)");
    for (int i = 0; i < 10; ++i) CHECK(ds[i] == 1.0f, "empty query dist");
    Set one{rows[0][0]};
    CHECK(idx.search(one.data(), 1, 10, sp, ids, ds) == 10, "len-1 query");
    CHECK(idx.search(rows[0].data(), (uint32_t)rows[0].size(), 400, sp, ids, ds) == 300, "k>n returns n");
    CHECK(idx.search(rows[0].data(), (uint32_t)rows[0].size(), 0, sp, ids, ds) == 0, "k=0");
}

static void recallCase(uint32_t sig_bits, double min_recall) {
    std::mt19937_64 rng(6);
    std::vector<Set> rows; genData(rng, 5000, rows);
    Csr c = toCsr(rows);
    SetIndexParams p; p.R = 32; p.nn_k = 48; p.sig_bits = sig_bits;
    SetIndex idx(p);
    idx.build(c.off.data(), c.items.data(), c.n, 2);
    SetSearchParams sp; sp.ef = 128;
    const uint32_t k = 10, nq = 100;
    double sum = 0;
    for (uint32_t qi = 0; qi < nq; ++qi) {
        const Set& q = rows[(qi * 49) % rows.size()];
        uint32_t ids[10]; float ds[10];
        const uint32_t got = idx.search(q.data(), (uint32_t)q.size(), k, sp, ids, ds);
        for (uint32_t i = 0; i < got; ++i)  // reported distances are always exact (final rerank)
            if (std::fabs(ds[i] - oracleDist(q, rows[ids[i]])) > 1e-6) { ++g_fail; std::fprintf(stderr, "  inexact reported distance\n"); return; }
        sum += annbRecall(rows, q, ids, got, k);
    }
    const double r = sum / nq;
    std::fprintf(stderr, "  sig_bits=%u recall_annb@10=%.4f\n", sig_bits, r);
    if (r < min_recall) { ++g_fail; std::fprintf(stderr, "  recall %.4f < %.2f (sig_bits=%u)\n", r, min_recall, sig_bits); }
}
static void test_recall_exact_beam() { recallCase(0, 0.95); }
// Floors, not targets: 1-bit MinHash noise (sigma ~ sqrt((1-J^2)/bits) ~ 0.06 at 256 bits) is
// comparable to the J spread among true neighbours here. Measured by this test (ef=128, rerank
// all): 256-bit 0.621, 512-bit 0.868. On a similar draw, a signature-only brute-force ranking
// had top-128 recall of 0.71 (256-bit) / 0.90 (512-bit). Floors only catch breakage.
static void test_recall_sig256() { recallCase(256, 0.50); }
static void test_recall_sig512() { recallCase(512, 0.70); }

static void test_save_load_roundtrip() {
    std::mt19937_64 rng(7);
    std::vector<Set> rows; genData(rng, 500, rows);
    Csr c = toCsr(rows);
    SetIndexParams p; p.R = 16; p.nn_k = 24; p.sig_bits = 256;
    SetIndex a(p);
    a.build(c.off.data(), c.items.data(), c.n, 1);
    char tmpl[] = "/tmp/setindex_test_XXXXXX";
    CHECK(mkdtemp(tmpl) != nullptr, "mkdtemp");
    a.save(tmpl);
    SetIndex b(p);
    b.load(tmpl);
    CHECK(b.size() == a.size(), "size after load");
    SetSearchParams sp; sp.ef = 48;
    for (int qi = 0; qi < 20; ++qi) {
        const Set& q = rows[qi * 13];
        uint32_t i1[10], i2[10]; float d1[10], d2[10];
        const uint32_t g1 = a.search(q.data(), (uint32_t)q.size(), 10, sp, i1, d1);
        const uint32_t g2 = b.search(q.data(), (uint32_t)q.size(), 10, sp, i2, d2);
        CHECK(g1 == g2, "count");
        for (uint32_t i = 0; i < g1; ++i) CHECK(i1[i] == i2[i] && d1[i] == d2[i], "result %u differs after load", i);
    }
    SetIndex bad(p);
    bool threw = false;
    try { bad.load("/nonexistent/setindex_dir"); } catch (const std::exception&) { threw = true; }
    CHECK(threw, "load of a missing dir must throw");
}

static void test_concurrent_search() {
    std::mt19937_64 rng(8);
    std::vector<Set> rows; genData(rng, 1000, rows);
    Csr c = toCsr(rows);
    SetIndexParams p; p.R = 16; p.nn_k = 24; p.sig_bits = 256;
    SetIndex idx(p);
    idx.build(c.off.data(), c.items.data(), c.n, 2);
    SetSearchParams sp; sp.ef = 48;
    const int nq = 64;
    std::vector<std::vector<uint32_t>> ref(nq);
    for (int i = 0; i < nq; ++i) {
        uint32_t ids[10]; float ds[10];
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
                    uint32_t ids[10]; float ds[10];
                    const Set& q = rows[i * 11];
                    const uint32_t g = idx.search(q.data(), (uint32_t)q.size(), 10, sp, ids, ds);
                    if (std::vector<uint32_t>(ids, ids + g) != ref[i]) ++bad[t];
                }
        });
    for (auto& t : th) t.join();
    CHECK(bad[0] + bad[1] + bad[2] + bad[3] == 0, "concurrent results differ from single-thread");
}

int main() {
    struct T { const char* name; std::function<void()> fn; };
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
