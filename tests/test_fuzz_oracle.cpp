// tests/test_fuzz_oracle.cpp
//
// Seeded differential ("oracle") fuzz test. Every case is a pure function of one seed:
// it picks a degenerate data distribution (exact duplicates, tight clusters, lattice ties, long-tail norms,
// low rank, tiny n, odd dimensions) x metric (L2 / Angular / InnerProduct) x beam mode, builds a multi-tier
// index, then applies a random op sequence insert / insertBatch / remove / rebuild (tombstone compaction) /
// save+load. After the build and after every op the index is compared with an exact brute force over a shadow
// model of the live vectors.
//
// Invariants per check (hard failures unless listed in knownBug()):
//   no throw/crash, k results (or all live nodes), unique live ids, removed ids never returned, ascending
//   distances, reported distance == oracle distance of that id, stored fp16 vectors == shadow model (id order
//   survives insert/remove/rebuild/save/load), recall (distance-threshold rule, so exact ties/duplicates do
//   not count as misses) >= floor, self-retrieval (a stored vector queried by itself) >= floor.
// Also recorded: share of live nodes that BFS from the entry points cannot reach (graph reachability).
//
// Floors below are regression guards measured on this code (see kFloor). Cells whose measured behaviour is below
// the healthy target (recall kTargetRecall, self-retrieval 1.0, unreached 0) are listed as WEAK in the summary but
// do not fail the run: they are the open degeneracy findings. The BFS reachability number is a diagnostic only:
// search also seeds from cluster members, so unreached nodes are often still found (that is what recall measures).
//
// Known real defects live in kRepros as minimal forked reproducers (XFAIL, non-fatal; AF_FUZZ_STRICT=1 makes them
// fatal; a defect that stops reproducing prints FIXED) and as knownBug() entries for the fuzz-found variants.
//
// Env: AF_FUZZ_SEED=<n>     run exactly that seed in-process, verbose (reproducer / debugger friendly)
//      AF_FUZZ_COUNT=<n>    number of consecutive seeds (default 96 = four passes over all 24 kind x metric cells)
//      AF_FUZZ_BASE=<n>     first seed of the range (default 1)
//      AF_FUZZ_STRICT=1     treat known-bug (XFAIL) violations as failures
//      AF_FUZZ_NOFLOOR=1    ignore kFloor (use with a wide AF_FUZZ_COUNT to re-measure the per-cell minima)
// In range mode each seed runs in a forked child so a crash is attributed to its seed and the run continues.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/BeamSearcher.hpp"
#include "arcflare/SearchContext.hpp"
#define private public
#include "arcflare/Index.hpp"
#undef private
#include "test_common.hpp"

using ArcFlare::ArcFlareIndex;
using ArcFlare::BeamMode;
using ArcFlare::MetricType;
using ArcFlare::SearchContext;
using ArcFlare::SearchParameters;
using ArcFlare::SearchResult;
namespace fs = std::filesystem;

namespace {

// Diagnostics channel. Range-mode children silence stdout/stderr (the library is chatty) and keep this one.
FILE* g_log = stderr;

// Child-process setup: keep diagnostics on a private dup of stderr and mute the library's progress output.
void silenceLibrary() {
    g_log = fdopen(dup(STDERR_FILENO), "w");
    if (!g_log || !std::freopen("/dev/null", "w", stdout) || !std::freopen("/dev/null", "w", stderr)) _exit(2);
}

enum Kind { kDup, kTight, kTightBit, kGrid, kLongTail, kLowRank, kMixture, kSmallN, kNumKinds };
const char* kKindName[kNumKinds] = {"dup", "tight", "tightbit", "grid", "longtail", "lowrank", "mixture", "smalln"};
const char* kMetricName[3] = {"L2", "Angular", "IP"};
const char* kBeamName[3] = {"Auto", "FP16", "SQ4U"};
constexpr MetricType kMetrics[3] = {MetricType::L2, MetricType::Angular, MetricType::InnerProduct};
constexpr BeamMode kBeams[3] = {BeamMode::Auto, BeamMode::FP16, BeamMode::SQ4U};

constexpr double kTargetRecall = 0.90; // a healthy index should reach this; below it a cell is WEAK
constexpr int kK = 10;

// Regression floors, one per (kind, metric), measured on this code (Release, clang, -march=native) with
// AF_FUZZ_NOFLOOR=1 over four disjoint seed sets (AF_FUZZ_BASE=2000/20000/50000/100000, 1680 seeds each = 6720 cases,
// 280 per cell, ~10 checks per case), then widened after three further sets (3600 cases) hit unseen tails:
//   recall : min per-check mean recall (wide params) minus 0.04, rounded down to 0.05
//   self   : 0.70 for every healthy cell. Measured minimum is 0.792 (tight+IP, D=2); 0.875 before the extra sets. One
//            miss of 24 self queries is 0.042, and tiny-D tie-heavy data has a fat tail.
//   unreached ceiling: max share of live nodes not reachable by BFS from the entry points plus 0.03, rounded up to 0.05
//            (never below 0.05)
// Measured minima (recall / self / unreached) of the healthy cells: >= 0.947 / >= 0.792 / <= 0.001. The weak cells use
// wider margins because their distribution is bimodal or heavy-tailed:
//   (dup+Angular and tightbit+Angular used to be weak: recall 0.05 / self 0.00 because insert() and insertBatch()
//   stored
//     different fp16 bits for the same vector. Fixed; measured on the four sets above after the fix: recall >= 0.963,
//     self 1.000, so they now use the common floors.)
//   smalln (3 metrics): before the small-N repair (src/SmallN.cpp) 0.339..0.461 / 0.208..0.333 / 0.91..1.00 (n <= 12
//   start, then
//     batch growth). With it, 570 seeds (190 per metric, seeds 7 + 8*(metric + 3*j), j = 0..189) measured min
//     recall 1.000 / self 1.000; the floors are the acceptance targets 0.95 / 0.90. The unreached ceiling stays 1.00:
//     unreachable nodes remain after a single insert() that follows remove() (route() skips tombstoned entry points), a
//     separate defect that does not touch recall here.
// Those are real weaknesses (WEAK in the summary, see the report); structural invariants stay fully enforced for them.
struct Floor {
    double recall, self, unreached;
};
// clang-format off
constexpr Floor kFloor[kNumKinds][3] = {
    /* dup      */ {{0.90, 0.70, 0.05}, {0.90, 0.70, 0.05}, {0.90, 0.70, 0.05}},
    /* tight    */ {{0.90, 0.70, 0.05}, {0.90, 0.70, 0.05}, {0.90, 0.70, 0.05}},
    /* tightbit */ {{0.95, 0.70, 0.05}, {0.90, 0.70, 0.05}, {0.95, 0.70, 0.05}},
    /* grid     */ {{0.90, 0.70, 0.05}, {0.95, 0.70, 0.05}, {0.90, 0.70, 0.05}},
    /* longtail */ {{0.90, 0.70, 0.05}, {0.95, 0.70, 0.05}, {0.90, 0.70, 0.05}},
    /* lowrank  */ {{0.90, 0.70, 0.05}, {0.95, 0.70, 0.05}, {0.90, 0.70, 0.05}},
    /* mixture  */ {{0.90, 0.70, 0.05}, {0.95, 0.70, 0.05}, {0.95, 0.70, 0.05}},
    /* smalln   */ {{0.95, 0.90, 1.00}, {0.95, 0.90, 1.00}, {0.95, 0.90, 1.00}},
};
// clang-format on

// ---------------------------------------------------------------------------------------------------------
// Seed -> case
// ---------------------------------------------------------------------------------------------------------
struct Case {
    uint64_t seed;
    Kind kind;
    int metric; // index into kMetrics
    int beam;   // index into kBeams
    int dim, n0;
    int sev;    // per-kind severity knob (pool size / noise level), see Gen
    bool zeros; // ~3% exact zero vectors mixed into the data
};

uint64_t splitmix(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

Case makeCase(uint64_t seed) {
    uint64_t s = seed * 0x2545F4914F6CDD1Dull + 12345;
    static const int dims[] = {1, 2, 3, 5, 7, 16, 17, 31, 33, 48, 63, 64, 65, 100, 127, 128, 129};
    Case c{};
    c.seed = seed;
    // Consecutive seeds sweep kind x metric so even a small count covers every cell.
    c.kind = static_cast<Kind>(seed % kNumKinds);
    c.metric = static_cast<int>((seed / kNumKinds) % 3);
    c.beam = (splitmix(s) % 4 == 0) ? 1 + static_cast<int>(splitmix(s) % 2) : 0; // mostly Auto
    c.dim = dims[splitmix(s) % (sizeof(dims) / sizeof(dims[0]))];
    static const int ns[] = {150, 300, 500, 1200};
    c.n0 = c.kind == kSmallN ? 1 + static_cast<int>(splitmix(s) % 12) : ns[splitmix(s) % 4];
    c.sev = static_cast<int>(splitmix(s) % 60);
    c.zeros = splitmix(s) % 8 == 0;
    return c;
}

// Stateful vector source for one case (initial data, inserts and fresh queries all come from it).
class Gen {
public:
    Gen(Kind kind, int dim, int n0, int sev, bool zeros, uint64_t seed)
        : kind_(kind), D_(dim), sev_(sev), zeros_(zeros), rng_(seed) {
        std::normal_distribution<float> g(0.f, 1.f);
        auto gv = [&](int n) {
            std::vector<std::vector<float>> v(n, std::vector<float>(D_));
            for (auto& x : v)
                for (auto& e : x) e = g(rng_);
            return v;
        };
        switch (kind_) {
        case kDup: { // from a single repeated vector up to a quarter of n distinct ones
            const int sizes[] = {1, 2, 3, std::max(2, n0 / 16), std::max(2, n0 / 4)};
            pool_ = gv(sizes[sev_ % 5]);
            break;
        }
        case kTight:
        case kTightBit:
            pool_ = gv(3 + static_cast<int>(rng_() % 4));
            break;
        case kLowRank:
            pool_ = gv(1 + static_cast<int>(rng_() % std::min(3, D_)));
            break; // basis rows
        case kMixture:
        case kSmallN:
            pool_ = gv(8);
            break;
        default:
            break;
        }
    }
    std::vector<float> next() {
        if (zeros_ && rng_() % 33 == 0) return std::vector<float>(D_, 0.f);
        std::normal_distribution<float> g(0.f, 1.f);
        std::vector<float> x(D_);
        switch (kind_) {
        case kDup:
            x = pool_[rng_() % pool_.size()];
            break; // bit-exact duplicates
        case kTight:
        case kTightBit: { // tightbit: sigma 1e-5 is below fp16 resolution, so members are bit-equal copies
            const auto& c = pool_[rng_() % pool_.size()];
            const float sigma = kind_ == kTightBit ? 1e-5f : kSigma[sev_ % 3];
            for (int j = 0; j < D_; ++j) x[j] = c[j] + sigma * g(rng_);
            break;
        }
        case kGrid: // lattice {1,2,3}^D: integer distances, massive ties, many repeats at small D
            for (auto& e : x) e = 1.f + static_cast<float>(rng_() % 3);
            break;
        case kLongTail: {
            const float scale = std::exp(std::clamp(kTail[sev_ % 3] * g(rng_), -6.f, 6.f));
            for (auto& e : x) e = scale * g(rng_);
            break;
        }
        case kLowRank:
            for (const auto& b : pool_) {
                const float z = g(rng_);
                for (int j = 0; j < D_; ++j) x[j] += z * b[j];
            }
            for (auto& e : x) e += kNoise[sev_ % 3] * g(rng_);
            break;
        default: {
            const auto& c = pool_[rng_() % pool_.size()];
            for (int j = 0; j < D_; ++j) x[j] = c[j] + 0.5f * g(rng_);
            break;
        }
        }
        return x;
    }
    std::mt19937_64& rng() { return rng_; }

private:
    // Severity ladders: tight-cluster sigma, long-tail log-norm sigma, low-rank residual noise.
    static constexpr float kSigma[3] = {1e-1f, 1e-2f, 1e-3f};
    static constexpr float kTail[3] = {1.0f, 1.5f, 2.5f};
    static constexpr float kNoise[3] = {0.f, 1e-3f, 1e-2f};
    Kind kind_;
    int D_, sev_;
    bool zeros_;
    std::mt19937_64 rng_;
    std::vector<std::vector<float>> pool_;
};

// ---------------------------------------------------------------------------------------------------------
// Oracle
// ---------------------------------------------------------------------------------------------------------
struct Node {
    std::vector<float> x; // as inserted
    bool alive = true;
};

struct Metrics {
    int kind = 0, metric = 0, checks = 0;
    int hard_fail = 0, xfail = 0;
    double recall_min = 1.0, recall_def_min = 1.0, self_min = 1.0, unreached_max = 0.0;
};

// Failure reporting with the reproduction recipe on every line.
struct Reporter {
    Case c{};
    bool verbose = false;
    int hard = 0, xfail = 0;
    std::string op = "build";
    std::map<std::string, int> counts;
    // Known real defects, kept executable but non-fatal (AF_FUZZ_STRICT=1 makes them fatal). Return a one-line
    // description or nullptr. Everything else observed is listed as WEAK (quality) in the summary.
    bool short_after_remove = false; // sticky for the rest of the case: the damage persists until a rebuild/reload
    const char* knownBug(const Case& cs, const char* check) {
        // Found by fuzzing (seed 9000024): exact-duplicate-dense data after remove(): search returns 2 results for k=10
        // while 460 nodes are live. Scoped to the observed cell so any other short result still fails hard.
        if (!std::strcmp(check, "result-count") && (cs.kind == kDup || cs.kind == kTightBit) &&
            (short_after_remove || op.rfind("remove", 0) == 0) && (short_after_remove = true))
            return "after remove() on exact-duplicate-dense data search can return far fewer than k results although "
                   ">= k nodes are live";
        if (!std::strcmp(check, "sq4u-build-degenerate"))
            return "buildSQ4U() throws on an all-identical sample (step <= 0) instead of degrading";
        return nullptr;
    }
    void fail(const char* check, const std::string& detail) {
        const char* note = knownBug(c, check);
        static const bool strict = std::getenv("AF_FUZZ_STRICT") != nullptr;
        const bool is_x = note && !strict;
        const bool print = ++counts[check] <= 2; // keep logs readable; every violation is still counted
        if (print)
            std::fprintf(g_log,
                         "%s seed=%llu kind=%s metric=%s beam=%s dim=%d n0=%d sev=%d zeros=%d op=[%s] %s: %s%s%s\n",
                         is_x ? "XFAIL" : "FAIL", (unsigned long long)c.seed, kKindName[c.kind], kMetricName[c.metric],
                         kBeamName[c.beam], c.dim, c.n0, c.sev, (int)c.zeros, op.c_str(), check, detail.c_str(),
                         note ? " | known: " : "", note ? note : "");
        (is_x ? xfail : hard)++;
    }
};

struct Oracle {
    int D;
    MetricType metric;
    std::vector<float> dec; // decoded stored vectors, [node * D]

    void load(const ArcFlareIndex& idx, size_t nodes) {
        dec.assign(nodes * D, 0.f);
        const uint16_t* r = idx.rawFlat();
        for (size_t i = 0; i < nodes * D && r; ++i) dec[i] = ArcFlare::fp16_to_float(r[i]);
    }
    // Distance in the library's units (L2: Euclidean; Angular: chordal sqrt(2-2cos); IP: -dot), computed in double
    // from the stored fp16 vectors. `tol` bounds the legitimate fp32 error of the library's reported value.
    void dist(const std::vector<float>& q, uint32_t id, double& d, double& tol) const {
        const float* s = dec.data() + (size_t)id * D;
        double dot = 0, qq = 0, ss = 0, d2 = 0;
        for (int j = 0; j < D; ++j) {
            const double t = (double)q[j] - s[j];
            d2 += t * t;
            dot += (double)q[j] * s[j];
            qq += (double)q[j] * q[j];
            ss += (double)s[j] * s[j];
        }
        if (metric == MetricType::L2) {
            d = std::sqrt(d2);
            tol = 1e-4 * d + 1e-6;
        } else if (metric == MetricType::InnerProduct) {
            d = -dot;
            tol = 1e-4 * std::sqrt(qq * ss) + 1e-5;
        } else {
            // Library reports the chordal distance of the normalized pair: sqrt(max(0, 2 - 2*dot(q/|q|, s))).
            d = std::sqrt(std::max(0.0, 2.0 - 2.0 * (qq > 0 ? dot / std::sqrt(qq) : 0.0)));
            tol = 2e-3 + 1e-4 * d; // sqrt amplifies fp32 rounding of 2-2cos near zero
        }
    }
    // "d is as good as dref", with a tie band: copies of one vector can be stored with different fp16 rounding
    // (insertion paths round differently), which moves distances by ~1e-3 relative; no search can be asked to resolve
    // that, and ann-benchmarks counts "k-th distance + 1e-3" as a hit for the same reason. L2 / IP: relative 1e-3 band
    // (10x the reporting tolerance `ltol`); Angular: absolute 4e-3 on the chordal distance. Exact ties always compare
    // equal.
    bool withinOf(double d, double dref, double ltol) const {
        if (metric == MetricType::Angular) return d <= dref + 4e-3;
        return d <= dref + 10.0 * ltol;
    }
};

std::string describe(const std::vector<SearchResult>& r) {
    std::ostringstream o;
    for (size_t i = 0; i < std::min<size_t>(r.size(), 6); ++i) o << (i ? "," : "") << r[i].id << ":" << r[i].distance;
    return o.str();
}

double unreachedFrac(const ArcFlareIndex& idx) {
    const auto& g = *idx.graph_;
    const uint32_t N = static_cast<uint32_t>(g.size());
    std::vector<char> seen(N, 0);
    std::vector<uint32_t> st;
    for (uint32_t ep : idx.entry_points_)
        if (ep < N && !seen[ep]) {
            seen[ep] = 1;
            st.push_back(ep);
        }
    while (!st.empty()) {
        const uint32_t v = st.back();
        st.pop_back();
        auto visit = [&](uint32_t x) {
            if (x < N && !seen[x]) {
                seen[x] = 1;
                st.push_back(x);
            }
        };
        for (uint32_t x : g.getNeighbors(v)) visit(x);
        for (uint32_t x : g.getOverflow(v)) visit(x);
    }
    uint32_t alive = 0, miss = 0;
    for (uint32_t i = 0; i < N; ++i)
        if (!g.isTombstone(i)) {
            ++alive;
            miss += !seen[i];
        }
    return alive ? static_cast<double>(miss) / alive : 0.0;
}

// ---------------------------------------------------------------------------------------------------------
// One full check of the index against the shadow model
// ---------------------------------------------------------------------------------------------------------
struct Runner {
    Case c;
    Reporter rep;
    Metrics m;
    std::vector<Node> nodes;
    Gen gen;
    std::mt19937_64 oprng;

    explicit Runner(const Case& cs)
        : c(cs), gen(cs.kind, cs.dim, cs.n0, cs.sev, cs.zeros, cs.seed * 7919 + 1), oprng(cs.seed * 104729 + 3) {
        rep.c = cs;
        m.kind = cs.kind;
        m.metric = cs.metric;
    }

    size_t liveCount() const {
        size_t n = 0;
        for (const auto& x : nodes) n += x.alive;
        return n;
    }

    std::vector<float> expectedStored(const std::vector<float>& x) const {
        std::vector<float> e = x;
        if (kMetrics[c.metric] == MetricType::Angular) {
            double n2 = 0;
            for (float v : x) n2 += (double)v * v;
            if (n2 > 0)
                for (auto& v : e) v = static_cast<float>(v / std::sqrt(n2));
        }
        return e;
    }

    // Returns recall over the query set; structural invariants reported through rep.
    double checkQueries(const ArcFlareIndex& idx, const Oracle& orc, const std::vector<std::vector<float>>& qs,
                        const SearchParameters& sp, const char* tag, std::vector<char>* top1_hit) {
        SearchContext ctx;
        double rsum = 0;
        int rn = 0;
        const size_t live = liveCount();
        const size_t want = std::min<size_t>(sp.k, live);
        for (size_t qi = 0; qi < qs.size(); ++qi) {
            const auto& q = qs[qi];
            std::vector<SearchResult> res;
            try {
                res = idx.search(q, sp, ctx);
            } catch (const std::exception& e) {
                rep.fail("throw", std::string(tag) + " q" + std::to_string(qi) + ": " + e.what());
                if (top1_hit) top1_hit->push_back(0);
                continue;
            }
            std::unordered_set<uint32_t> seen;
            bool ok = true;
            if (res.size() != want) {
                rep.fail("result-count", std::string(tag) + " q" + std::to_string(qi) + " got " +
                                             std::to_string(res.size()) + " want " + std::to_string(want));
            }
            for (size_t i = 0; i < res.size(); ++i) {
                const auto& r = res[i];
                if (!seen.insert(r.id).second) {
                    rep.fail("duplicate-id", std::string(tag) + " " + describe(res));
                    ok = false;
                }
                if (r.id >= nodes.size()) {
                    rep.fail("id-out-of-range", std::string(tag) + " id=" + std::to_string(r.id));
                    ok = false;
                    continue;
                }
                if (!nodes[r.id].alive) {
                    rep.fail("removed-id-returned", std::string(tag) + " id=" + std::to_string(r.id));
                    ok = false;
                    continue;
                }
                if (i > 0 && res[i - 1].distance > r.distance + 1e-6f * (1.f + std::fabs(r.distance))) {
                    rep.fail("not-sorted", std::string(tag) + " " + describe(res));
                    ok = false;
                }
                double d, ltol;
                orc.dist(q, r.id, d, ltol);
                if (!(std::fabs(d - r.distance) <= ltol)) {
                    rep.fail("distance-mismatch", std::string(tag) + " id=" + std::to_string(r.id) +
                                                      " lib=" + std::to_string(r.distance) +
                                                      " oracle=" + std::to_string(d) + " q[0]=" + std::to_string(q[0]) +
                                                      " stored[0]=" + std::to_string(orc.dec[(size_t)r.id * c.dim]));
                    ok = false;
                }
            }
            // Recall by distance threshold against the exact top-want over live nodes.
            std::vector<std::pair<double, uint32_t>> dl;
            dl.reserve(live);
            for (uint32_t i = 0; i < nodes.size(); ++i) {
                if (!nodes[i].alive) continue;
                double d, ltol;
                orc.dist(q, i, d, ltol);
                dl.push_back({d, i});
            }
            std::sort(dl.begin(), dl.end());
            double hits = 0;
            if (want > 0) {
                // Both sides are oracle values on identical stored bits, so ties/duplicates compare exactly.
                const double dk = dl[want - 1].first;
                for (const auto& r : res) {
                    if (r.id >= nodes.size() || !nodes[r.id].alive) continue;
                    double d, ltol;
                    orc.dist(q, r.id, d, ltol);
                    if (orc.withinOf(d, dk, ltol)) ++hits;
                }
                if (rep.verbose && hits / want < 0.5) { // diagnosis aid for reproducing a WEAK/floor case
                    std::string o;
                    for (const auto& r : res) {
                        double d, lt;
                        orc.dist(q, r.id, d, lt);
                        o += " " + std::to_string(r.id) + "(lib " + std::to_string(r.distance) + " oracle " +
                             std::to_string(d) + ")";
                    }
                    std::fprintf(g_log,
                                 "    miss %s q%zu: best oracle %.6g (id %u, stored[0]=%.9g), kth %.6g, got:%s (first "
                                 "stored[0]=%.9g)\n",
                                 tag, qi, dl[0].first, dl[0].second, orc.dec[(size_t)dl[0].second * c.dim], dk,
                                 o.c_str(), res.empty() ? 0.0 : orc.dec[(size_t)res[0].id * c.dim]);
                }
                rsum += hits / want;
                ++rn;
                if (top1_hit) {
                    bool h = false;
                    if (!res.empty() && res[0].id < nodes.size() && nodes[res[0].id].alive) {
                        double d, ltol;
                        orc.dist(q, res[0].id, d, ltol);
                        h = orc.withinOf(d, dl[0].first, ltol);
                        if (rep.verbose && !h)
                            std::fprintf(g_log,
                                         "    top1 miss %s q%zu: got id %u (lib %.9g, oracle %.9g), best oracle %.9g "
                                         "(id %u), tol %.3g\n",
                                         tag, qi, res[0].id, res[0].distance, d, dl[0].first, dl[0].second, ltol);
                    }
                    top1_hit->push_back(h);
                }
            } else if (top1_hit) {
                top1_hit->push_back(1);
            }
            (void)ok;
        }
        return rn ? rsum / rn : 1.0;
    }

    void check(const ArcFlareIndex& idx) {
        const bool verbose = rep.verbose;
        ++m.checks;
        if (idx.nodeCount() != nodes.size()) {
            rep.fail("node-count", "lib " + std::to_string(idx.nodeCount()) + " model " + std::to_string(nodes.size()));
            return;
        }
        if (idx.size() != liveCount()) {
            rep.fail("live-count", "lib " + std::to_string(idx.size()) + " model " + std::to_string(liveCount()));
            return;
        }
        Oracle orc{c.dim, kMetrics[c.metric], {}};
        orc.load(idx, nodes.size());
        // Stored vectors == model (verifies id order through insert/insertBatch/remove/rebuild/save/load).
        for (uint32_t i = 0; i < nodes.size(); ++i) {
            if (!nodes[i].alive) continue;
            const auto e = expectedStored(nodes[i].x);
            for (int j = 0; j < c.dim; ++j) {
                const float a = orc.dec[(size_t)i * c.dim + j];
                if (!(std::fabs(a - e[j]) <= 2e-3f * std::fabs(e[j]) + 2e-3f)) {
                    rep.fail("stored-vector-mismatch", "node " + std::to_string(i) + " dim " + std::to_string(j) +
                                                           " stored=" + std::to_string(a) +
                                                           " expected=" + std::to_string(e[j]));
                    return;
                }
            }
        }
        // Query set: self queries, fresh queries from the distribution, two far outliers.
        std::vector<uint32_t> alive_ids;
        for (uint32_t i = 0; i < nodes.size(); ++i)
            if (nodes[i].alive) alive_ids.push_back(i);
        std::vector<std::vector<float>> selfq, freshq;
        for (int i = 0; i < 24 && !alive_ids.empty(); ++i)
            selfq.push_back(nodes[alive_ids[oprng() % alive_ids.size()]].x);
        for (int i = 0; i < 12; ++i) freshq.push_back(gen.next());
        std::vector<float> far(c.dim);
        std::normal_distribution<float> g(0.f, 100.f);
        for (int i = 0; i < 2; ++i) {
            for (auto& e : far) e = g(oprng);
            freshq.push_back(far);
        }

        SearchParameters wide;
        wide.k = kK;
        wide.ef = 64;
        wide.n_cluster_probe = 8;
        wide.beam_mode = kBeams[c.beam];
        SearchParameters dflt;
        dflt.k = kK;
        dflt.beam_mode = kBeams[c.beam];

        std::vector<char> self_hit;
        std::vector<std::vector<float>> allq = selfq;
        allq.insert(allq.end(), freshq.begin(), freshq.end());
        // Self-retrieval and recall on the wide config; default config only for invariants + its own recall.
        const double r_self = checkQueries(idx, orc, selfq, wide, "wide/self", &self_hit);
        const double r_fresh = checkQueries(idx, orc, freshq, wide, "wide/fresh", nullptr);
        const double r_wide = (r_self * selfq.size() + r_fresh * freshq.size()) / std::max<size_t>(1, allq.size());
        const double r_def = checkQueries(idx, orc, allq, dflt, "default", nullptr);
        double self_rate = 1.0;
        if (!self_hit.empty()) {
            size_t ok = 0;
            for (char h : self_hit) ok += h;
            self_rate = static_cast<double>(ok) / self_hit.size();
        }
        const double unreached = unreachedFrac(idx);
        m.recall_min = std::min(m.recall_min, r_wide);
        m.recall_def_min = std::min(m.recall_def_min, r_def);
        m.self_min = std::min(m.self_min, self_rate);
        m.unreached_max = std::max(m.unreached_max, unreached);
        if (verbose)
            std::fprintf(g_log, "  [%s] live=%zu/%zu recall(wide)=%.3f recall(default)=%.3f self=%.3f unreached=%.3f\n",
                         rep.op.c_str(), liveCount(), nodes.size(), r_wide, r_def, self_rate, unreached);
        static const bool no_floor = std::getenv("AF_FUZZ_NOFLOOR") != nullptr; // calibration: measure, do not judge
        const Floor f = no_floor ? Floor{0.0, 0.0, 1.0} : kFloor[c.kind][c.metric];
        char buf[160];
        if (r_wide < f.recall) {
            std::snprintf(buf, sizeof buf, "recall(wide) %.3f < floor %.3f", r_wide, f.recall);
            rep.fail("recall-floor", buf);
        }
        if (self_rate < f.self) {
            std::snprintf(buf, sizeof buf, "self-retrieval %.3f < floor %.3f", self_rate, f.self);
            rep.fail("self-floor", buf);
        }
        if (unreached > f.unreached) {
            std::snprintf(buf, sizeof buf, "unreached %.3f > ceiling %.3f", unreached, f.unreached);
            rep.fail("unreached-ceiling", buf);
        }
    }

    ArcFlareIndex build() {
        std::vector<std::vector<float>> v;
        for (int i = 0; i < c.n0; ++i) v.push_back(gen.next());
        for (auto& x : v) nodes.push_back({x, true});
        ArcFlareIndex::Property prop;
        prop.dimension = c.dim;
        prop.n_entry_points = 8;
        prop.max_edges = 32;
        prop.k_clusters = std::max(1, std::min(32, c.n0 / 4));
        prop.metric = kMetrics[c.metric];
        auto idx = qcbtest::buildMTWithProp(v, c.dim, prop, /*multi_tier=*/true, /*n_threads=*/1);
        if (kBeams[c.beam] == BeamMode::SQ4U) {
            try {
                idx.buildSQ4U();
            } catch (const std::exception& e) {
                rep.fail("sq4u-build-degenerate", e.what()); // continue without the store (search falls back)
            }
        }
        return idx;
    }

    // load() runs fixHoleTombstones(), which tombstones stored rows that are exactly zero (all fp16 +-0): that is the
    // documented behaviour for all-zero vectors. Mirror it in the model so the remaining checks stay meaningful.
    // Any other tombstoned row (e.g. a tiny non-zero vector) stays a hard failure via check().
    void syncDroppedZeroVectors(const ArcFlareIndex& idx) {
        if (idx.nodeCount() != nodes.size()) return; // left to check()
        for (uint32_t i = 0; i < nodes.size(); ++i) {
            if (!nodes[i].alive || !idx.graph_->isTombstone(i)) continue;
            bool zero_row = true;
            for (int j = 0; j < c.dim && zero_row; ++j)
                zero_row = (idx.rawFlat()[(size_t)i * c.dim + j] & 0x7fffu) == 0;
            if (zero_row) nodes[i].alive = false;
        }
    }

    void run() {
        std::unique_ptr<ArcFlareIndex> idx;
        try {
            idx = std::make_unique<ArcFlareIndex>(build());
        } catch (const std::exception& e) {
            rep.fail("build-throw", e.what());
            return;
        }
        check(*idx);
        const int n_ops = 6 + static_cast<int>(oprng() % 5);
        const std::string dir =
            (fs::temp_directory_path() / ("af_fuzz_" + std::to_string(getpid()) + "_" + std::to_string(c.seed)))
                .string();
        for (int step = 0; step < n_ops; ++step) {
            const int op = static_cast<int>(oprng() % 10);
            try {
                if (op < 2) { // single inserts
                    const int cnt = 1 + static_cast<int>(oprng() % 3);
                    rep.op = "insert x" + std::to_string(cnt);
                    for (int i = 0; i < cnt; ++i) {
                        auto x = gen.next();
                        const uint32_t id = idx->insert(x);
                        if (id != nodes.size())
                            rep.fail("insert-id",
                                     "got " + std::to_string(id) + " want " + std::to_string(nodes.size()));
                        nodes.push_back({x, true});
                    }
                } else if (op < 4) { // batch insert
                    const int m = 1 + static_cast<int>(oprng() % 60);
                    rep.op = "insertBatch x" + std::to_string(m);
                    std::vector<std::vector<float>> v;
                    for (int i = 0; i < m; ++i) v.push_back(gen.next());
                    auto flat = qcbtest::flatFromVecs(v);
                    idx->insertBatch(flat.data(), m, 1);
                    for (auto& x : v) nodes.push_back({x, true});
                } else if (op < 7) { // remove up to live/8 (keep at least one live node)
                    std::vector<uint32_t> alive_ids;
                    for (uint32_t i = 0; i < nodes.size(); ++i)
                        if (nodes[i].alive) alive_ids.push_back(i);
                    const size_t cnt =
                        std::min<size_t>(alive_ids.size() - 1, 1 + oprng() % std::max<size_t>(1, alive_ids.size() / 8));
                    rep.op = "remove x" + std::to_string(cnt);
                    for (size_t i = 0; i < cnt && alive_ids.size() > 1; ++i) {
                        const size_t p = oprng() % alive_ids.size();
                        idx->remove(alive_ids[p]);
                        nodes[alive_ids[p]].alive = false;
                        alive_ids.erase(alive_ids.begin() + (ptrdiff_t)p);
                    }
                } else if (op < 8) { // tombstone compaction
                    rep.op = "rebuild";
                    idx->rebuild();
                    std::vector<Node> kept;
                    for (auto& n : nodes)
                        if (n.alive) kept.push_back(std::move(n));
                    nodes = std::move(kept);
                } else { // save + load round trip
                    rep.op = "save/load";
                    fs::remove_all(dir);
                    fs::create_directories(dir);
                    idx->save(dir + "/aqindex");
                    idx->saveMultiTier(dir);
                    auto loaded = std::make_unique<ArcFlareIndex>(ArcFlareIndex::load(dir + "/aqindex"));
                    loaded->loadMultiTier(dir);
                    idx = std::move(loaded);
                    fs::remove_all(dir);
                    syncDroppedZeroVectors(*idx);
                }
            } catch (const std::exception& e) {
                rep.fail("op-throw", e.what());
                break;
            }
            check(*idx);
            if (rep.hard) break; // state is no longer trustworthy after a hard failure
        }
        fs::remove_all(dir);
    }
};

// ---------------------------------------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------------------------------------
Metrics runCase(uint64_t seed, bool verbose) {
    const Case c = makeCase(seed);
    Runner r(c);
    r.rep.verbose = verbose;
    if (verbose)
        std::fprintf(g_log, "seed=%llu kind=%s metric=%s beam=%s dim=%d n0=%d sev=%d zeros=%d\n",
                     (unsigned long long)seed, kKindName[c.kind], kMetricName[c.metric], kBeamName[c.beam], c.dim, c.n0,
                     c.sev, (int)c.zeros);
    r.run();
    r.m.hard_fail = r.rep.hard;
    r.m.xfail = r.rep.xfail;
    return r.m;
}

// ---------------------------------------------------------------------------------------------------------
// Minimal reproducers for the known defects. Each runs in its own forked child and returns 0 when the behaviour is
// healthy, 1 when the defect reproduces (a child killed by a signal also counts as reproduced). A reproduced defect is
// an XFAIL (non-fatal) unless AF_FUZZ_STRICT is set; a defect that no longer reproduces prints FIXED so the entry
// (and the matching workaround in makeCase/run) can be removed.
// ---------------------------------------------------------------------------------------------------------
std::string tmpDir(const char* tag) {
    const std::string dir =
        (fs::temp_directory_path() / ("af_fuzz_" + std::string(tag) + "_" + std::to_string(getpid()))).string();
    fs::remove_all(dir);
    fs::create_directories(dir);
    return dir;
}

ArcFlareIndex smallIndex(int D, int n, int zero_at = -1, int tiny_at = -1) {
    auto v = qcbtest::gaussianVecs(n, D, 99);
    if (zero_at >= 0) v[zero_at] = std::vector<float>(D, 0.f);
    if (tiny_at >= 0)
        for (auto& x : v[tiny_at]) x *= 1e-7f;
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 4;
    prop.max_edges = 16;
    prop.k_clusters = 4;
    prop.metric = MetricType::L2;
    return qcbtest::buildMTWithProp(v, D, prop, true, 1);
}

// 21 vectors incl. one genuine tiny vector (norm ~4e-7), save + load: all 21 must stay live and the tiny vector must
// still be found by itself. (All-zero rows are tombstoned by load() on purpose; that is covered in test_index.cpp.)
int reproTinyVectorLoad() {
    auto idx = smallIndex(16, 21, /*zero_at=*/-1, /*tiny_at=*/11);
    const std::string dir = tmpDir("tiny");
    idx.save(dir + "/aqindex");
    idx.saveMultiTier(dir);
    auto loaded = ArcFlareIndex::load(dir + "/aqindex");
    loaded.loadMultiTier(dir);
    fs::remove_all(dir);
    std::fprintf(g_log, "  repro tiny-vector-load: size() %zu before save, %zu after load\n", idx.size(),
                 loaded.size());
    return idx.size() == loaded.size() ? 0 : 1;
}

// D=1 index: saveMultiTier + loadMultiTier must round-trip.
int reproDim1SaveLoad() {
    auto idx = smallIndex(1, 40);
    const std::string dir = tmpDir("d1sl");
    int rc = 0;
    try {
        idx.save(dir + "/aqindex");
        idx.saveMultiTier(dir);
        auto loaded = ArcFlareIndex::load(dir + "/aqindex");
        loaded.loadMultiTier(dir);
    } catch (const std::exception& e) {
        std::fprintf(g_log, "  repro dim1-save-load: %s\n", e.what());
        rc = 1;
    }
    fs::remove_all(dir);
    return rc;
}

// D=1 index: buildSQ4U() must not crash (it either builds or throws).
int reproDim1BuildSQ4U() {
    auto idx = smallIndex(1, 40);
    try {
        idx.buildSQ4U();
    } catch (const std::exception&) {
    }
    return 0;
}

// Angular, query = stored vector scaled by 1e-7: the exact match must come back first with distance ~0.
int reproAngularTinyQuery() {
    const int D = 16;
    auto v = qcbtest::gaussianVecs(60, D, 7);
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 4;
    prop.max_edges = 16;
    prop.k_clusters = 4;
    prop.metric = MetricType::Angular;
    auto idx = qcbtest::buildMTWithProp(v, D, prop, true, 1);
    std::vector<float> q = v[5];
    for (auto& x : q) x *= 1e-7f;
    SearchParameters sp;
    sp.k = 3;
    SearchContext ctx;
    const auto r = idx.search(q, sp, ctx);
    std::fprintf(g_log, "  repro angular-tiny-query: top1 id=%u distance=%f (want id 5, ~0)\n",
                 r.empty() ? 0u : r[0].id, r.empty() ? -1.f : r[0].distance);
    return (!r.empty() && r[0].id == 5 && r[0].distance < 0.05f) ? 0 : 1;
}

constexpr const char* kAngularRoundKnown = "insert() rounds to fp16 before normalizing (double rounding) while "
                                           "insertBatch()/setRawFlat() normalize in fp32 and round once: "
                                           "the same Angular vector gets different stored bits per insertion path, so "
                                           "exact duplicates stop tying (chordal distance differs by ~1e-2)";
constexpr const char* kShortAfterRemoveKnown =
    "after remove() a search can return fewer than k results (even none) while >= k nodes are live: seeds/edges that "
    "point at "
    "tombstones are dropped and entry_points_ is not refreshed, nothing falls back. Seed 9000024 is triggered by "
    "save/load after "
    "insert() dropping the RoutingPQ (SoAGraph::loadRoutingPQ rejects the stale store), which leaves seeding to the "
    "nearest cluster. "
    "Exact live-scan fallback is not shipped (failed no-regression A/B; see docs/design-decisions.md#negative-results)";

// Angular: the same vector inserted with insert() and with insertBatch() must be stored with identical fp16 bits.
int reproAngularDupRoundtrip() {
    const int D = 7;
    int differ = 0;
    for (uint32_t seed = 1; seed <= 8; ++seed) {
        auto fill = qcbtest::gaussianVecs(40, D, 99);
        ArcFlareIndex::Property prop;
        prop.dimension = D;
        prop.n_entry_points = 4;
        prop.max_edges = 16;
        prop.k_clusters = 4;
        prop.metric = MetricType::Angular;
        auto idx = qcbtest::buildMTWithProp(fill, D, prop, true, 1);
        const std::vector<float> v = qcbtest::gaussianVecs(1, D, 1000 + seed)[0];
        const uint32_t a = idx.insert(v);
        const auto flat = qcbtest::flatFromVecs({v});
        idx.insertBatch(flat.data(), 1, 1);
        differ +=
            std::memcmp(idx.rawFlat() + (size_t)a * D, idx.rawFlat() + (size_t)(a + 1) * D, D * sizeof(uint16_t)) != 0;
    }
    std::fprintf(
        g_log,
        "  repro angular-dup-roundtrip: %d of 8 vectors stored with different bits by insert() vs insertBatch()\n",
        differ);
    return differ ? 1 : 0;
}

// Random 500 x 16 index with 480 nodes removed: every query must still get min(k, live) = 10 results.
int reproRemoveShortResult() {
    const int D = 16, n = 500, live = 20;
    auto v = qcbtest::gaussianVecs(n, D, 321);
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 32;
    prop.k_clusters = 32;
    prop.metric = MetricType::L2;
    auto idx = qcbtest::buildMTWithProp(v, D, prop, true, 1);
    std::vector<uint32_t> ids(n);
    for (int i = 0; i < n; ++i) ids[i] = (uint32_t)i;
    std::mt19937 rng(17);
    std::shuffle(ids.begin(), ids.end(), rng);
    for (int i = live; i < n; ++i) idx.remove(ids[i]);
    SearchParameters sp;
    sp.k = 10;
    SearchContext ctx;
    int shorts = 0;
    for (int t = 0; t < 40; ++t) shorts += idx.search(v[(t * 13) % n], sp, ctx).size() != 10u;
    std::fprintf(g_log,
                 "  repro remove-short-result: %d of 40 queries returned fewer than 10 results with %d live nodes\n",
                 shorts, live);
    return shorts ? 1 : 0;
}

struct Repro {
    const char* name;
    int (*fn)();
    const char* known;
};
const Repro kRepros[] = {
    {"tiny-vector-load", reproTinyVectorLoad,
     "load() -> fixHoleTombstones() tombstoned genuine tiny vectors, silently"},
    {"dim1-save-load", reproDim1SaveLoad,
     "saveMultiTier()/loadMultiTier() fail for dimension 1 (\"invalid mt_srht.bin header\")"},
    {"dim1-build-sq4u", reproDim1BuildSQ4U, "buildSQ4U() segfaults for dimension 1"},
    {"angular-tiny-query", reproAngularTinyQuery,
     "prepare_query_norm_pad() skipped normalization when |q|^2 <= 1e-12, so Angular distances of tiny queries were "
     "wrong"},
    {"angular-dup-roundtrip", reproAngularDupRoundtrip, kAngularRoundKnown},
    {"remove-short-result", reproRemoveShortResult, kShortAfterRemoveKnown},
};

// Returns the number of hard failures (only non-zero under AF_FUZZ_STRICT or on a harness error).
int runRepros() {
    const bool strict = std::getenv("AF_FUZZ_STRICT") != nullptr;
    int hard = 0;
    for (const Repro& r : kRepros) {
        std::fflush(stdout);
        std::fflush(stderr);
        const pid_t p = fork(); // own process: a crash is the expected symptom for some, and OpenMP state stays out of
                                // the seed children
        if (p < 0) {
            std::perror("fork");
            return 1;
        }
        if (p == 0) {
            silenceLibrary();
            const int rc = r.fn();
            std::fflush(g_log);
            _exit(rc);
        }
        int st = 0;
        waitpid(p, &st, 0);
        const bool crashed = WIFSIGNALED(st);
        const int code = crashed ? 1 : WEXITSTATUS(st);
        if (code == 0) {
            std::printf("repro %-16s FIXED (no longer reproduces; drop its knownBug workaround)\n", r.name);
        } else if (code == 1) {
            std::printf("%s repro %-16s%s | known: %s\n", strict ? "FAIL" : "XFAIL", r.name,
                        crashed ? " (killed by signal)" : "", r.known);
            hard += strict;
        } else {
            std::printf("FAIL repro %-16s harness error (exit %d)\n", r.name, code);
            ++hard;
        }
    }
    return hard;
}

uint64_t envU64(const char* name, uint64_t dflt, bool* present = nullptr) {
    const char* v = std::getenv(name);
    if (present) *present = v != nullptr;
    return v ? std::strtoull(v, nullptr, 10) : dflt;
}

} // namespace

int main() {
    bool single = false;
    const uint64_t one = envU64("AF_FUZZ_SEED", 0, &single);
    if (single) {
        const Metrics m = runCase(one, true);
        std::printf("seed %llu: checks=%d hard_fail=%d xfail=%d\n", (unsigned long long)one, m.checks, m.hard_fail,
                    m.xfail);
        return m.hard_fail ? 1 : 0;
    }
    const uint64_t count = envU64("AF_FUZZ_COUNT", 4 * kNumKinds * 3);
    const uint64_t base = envU64("AF_FUZZ_BASE", 1);

    struct Cell {
        int n = 0;
        double rmin = 1, rdef = 1, smin = 1, umax = 0;
    };
    Cell cells[kNumKinds][3];
    int failed = 0, crashed = 0, xfailed = 0;
    failed += runRepros();
    for (uint64_t s = base; s < base + count; ++s) {
        int fd[2];
        if (pipe(fd) != 0) {
            std::perror("pipe");
            return 2;
        }
        std::fflush(stdout);
        std::fflush(stderr);
        const pid_t p = fork();
        if (p < 0) {
            std::perror("fork");
            return 2;
        }
        if (p == 0) {
            close(fd[0]);
            silenceLibrary();
            const Metrics m = runCase(s, false);
            std::fflush(g_log);
            const ssize_t w = write(fd[1], &m, sizeof m);
            _exit(w == static_cast<ssize_t>(sizeof m) && m.hard_fail == 0 ? 0 : 1);
        }
        close(fd[1]);
        Metrics m{};
        const ssize_t got = read(fd[0], &m, sizeof m);
        close(fd[0]);
        int st = 0;
        waitpid(p, &st, 0);
        if (WIFSIGNALED(st) || got != static_cast<ssize_t>(sizeof m)) {
            const Case c = makeCase(s);
            std::fprintf(g_log,
                         "CRASH seed=%llu kind=%s metric=%s beam=%s dim=%d n0=%d sev=%d zeros=%d signal=%d (rerun: "
                         "AF_FUZZ_SEED=%llu)\n",
                         (unsigned long long)s, kKindName[c.kind], kMetricName[c.metric], kBeamName[c.beam], c.dim,
                         c.n0, c.sev, (int)c.zeros, WIFSIGNALED(st) ? WTERMSIG(st) : 0, (unsigned long long)s);
            ++crashed;
            continue;
        }
        if (m.hard_fail) {
            ++failed;
            std::fprintf(g_log, "  (rerun: AF_FUZZ_SEED=%llu)\n", (unsigned long long)s);
        }
        if (m.xfail) ++xfailed;
        Cell& c = cells[m.kind][m.metric];
        ++c.n;
        c.rmin = std::min(c.rmin, m.recall_min);
        c.rdef = std::min(c.rdef, m.recall_def_min);
        c.smin = std::min(c.smin, m.self_min);
        c.umax = std::max(c.umax, m.unreached_max);
    }

    std::printf("seeds %llu..%llu  (min over all checks per cell)\n", (unsigned long long)base,
                (unsigned long long)(base + count - 1));
    std::printf("%-9s %-8s %3s  %8s %8s %8s %9s  %s\n", "kind", "metric", "n", "recallW", "recallD", "self",
                "unreached", "status");
    int weak = 0;
    for (int k = 0; k < kNumKinds; ++k)
        for (int mt = 0; mt < 3; ++mt) {
            const Cell& c = cells[k][mt];
            if (!c.n) continue;
            const bool w = c.rmin < kTargetRecall || c.smin < 1.0 || c.umax > 0.0;
            weak += w;
            std::printf("%-9s %-8s %3d  %8.3f %8.3f %8.3f %9.3f  %s\n", kKindName[k], kMetricName[mt], c.n, c.rmin,
                        c.rdef, c.smin, c.umax, w ? "WEAK" : "ok");
        }
    std::printf("cases=%llu failed=%d crashed=%d xfail-cases=%d weak-cells=%d\n", (unsigned long long)count, failed,
                crashed, xfailed, weak);
    if (failed || crashed) {
        std::printf("FUZZ FAILED\n");
        return 1;
    }
    std::printf("all passed\n");
    return 0;
}
