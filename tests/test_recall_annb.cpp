// Unit test for compute_recall_annb: ann-benchmarks distance-threshold recall
// (ann_benchmarks/plotting/metrics.py knn_threshold: d <= gt_dist[k-1] + 1e-3).
#include "hdf5_io.hpp"
#include <cstdio>
#include <vector>

static int g_fail = 0;
#define CHECK_NEAR(actual, expected, what)                                                                             \
    do {                                                                                                               \
        const double a_ = (actual), e_ = (expected);                                                                   \
        if (std::fabs(a_ - e_) > 1e-12) {                                                                              \
            std::fprintf(stderr, "FAIL %s: got %.9f expected %.9f\n", what, a_, e_);                                   \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

static H5FloatDataset make_f(std::vector<float> v, int rows, int cols) {
    H5FloatDataset d;
    d.data = std::move(v);
    d.n_rows = rows;
    d.n_cols = cols;
    return d;
}
static H5IntDataset make_i(std::vector<int32_t> v, int rows, int cols) {
    H5IntDataset d;
    d.data = std::move(v);
    d.n_rows = rows;
    d.n_cols = cols;
    return d;
}

int main() {
    // D=1 euclidean: train points on a line, one query at 0.
    { // ties at threshold: ids 1 and 2 are both at distance 2.
        auto train = make_f({1.f, 2.f, 2.f, 5.f}, 4, 1);
        auto test = make_f({0.f}, 1, 1);
        auto gtd = make_f({1.f, 2.f}, 1, 2);
        auto gti = make_i({0, 1}, 1, 2);
        std::vector<std::vector<int>> res = {{0, 2}}; // id 2 is a duplicate-distance neighbor of id 1
        CHECK_NEAR(compute_recall_annb(train, test, gtd, res, 2, false), 1.0, "tie at threshold counts");
        CHECK_NEAR(compute_recall_k(gti, res, 2), 0.5, "ID recall < distance recall on duplicate distances");
    }
    { // +1e-3 epsilon: 2.0005 is inside gt_k + 1e-3, 2.002 is outside.
        auto train = make_f({1.f, 2.f, 2.0005f, 2.002f}, 4, 1);
        auto test = make_f({0.f}, 1, 1);
        auto gtd = make_f({1.f, 2.f}, 1, 2);
        std::vector<std::vector<int>> in = {{0, 2}};
        std::vector<std::vector<int>> out = {{0, 3}};
        CHECK_NEAR(compute_recall_annb(train, test, gtd, in, 2, false), 1.0, "inside epsilon");
        CHECK_NEAR(compute_recall_annb(train, test, gtd, out, 2, false), 0.5, "outside epsilon");
    }
    { // angular (1 - cos) vs euclidean on the same data: id1=(2,0) is parallel to the query.
        auto train = make_f({1.f, 0.f, 2.f, 0.f, 0.f, 1.f, -1.f, 0.f}, 4, 2);
        auto test = make_f({1.f, 0.f}, 1, 2);
        auto gtd = make_f({0.f, 0.f}, 1, 2);
        std::vector<std::vector<int>> res = {{0, 1}};
        CHECK_NEAR(compute_recall_annb(train, test, gtd, res, 2, true), 1.0, "angular ignores norm");
        CHECK_NEAR(compute_recall_annb(train, test, gtd, res, 2, false), 0.5, "euclidean uses norm");
        std::vector<std::vector<int>> bad = {{0, 3}}; // opposite direction: cosine distance 2
        CHECK_NEAR(compute_recall_annb(train, test, gtd, bad, 2, true), 0.5, "angular opposite vector misses");
    }
    { // fewer than k results: denominator stays k; extra results beyond k are ignored.
        auto train = make_f({1.f, 2.f, 3.f, 5.f}, 4, 1);
        auto test = make_f({0.f}, 1, 1);
        auto gtd = make_f({1.f, 2.f}, 1, 2);
        std::vector<std::vector<int>> one = {{0}};
        std::vector<std::vector<int>> none = {{}};
        std::vector<std::vector<int>> extra = {{3, 3, 0, 1}}; // only first k=2 considered
        CHECK_NEAR(compute_recall_annb(train, test, gtd, one, 2, false), 0.5, "one of k results");
        CHECK_NEAR(compute_recall_annb(train, test, gtd, none, 2, false), 0.0, "no results");
        CHECK_NEAR(compute_recall_annb(train, test, gtd, extra, 2, false), 0.0, "results beyond k ignored");
    }
    { // mean over queries; k smaller than gt_k uses gt column k-1 as the threshold.
        auto train = make_f({1.f, 2.f, 3.f, 5.f}, 4, 1);
        auto test = make_f({0.f, 0.f}, 2, 1);
        auto gtd = make_f({1.f, 2.f, 3.f, 1.f, 2.f, 3.f}, 2, 3);
        std::vector<std::vector<int>> res = {{0}, {3}}; // q0 hit, q1 miss at k=1 (threshold 1.001)
        CHECK_NEAR(compute_recall_annb(train, test, gtd, res, 1, false), 0.5, "mean over queries, k<gt_k");
    }
    if (g_fail == 0) std::printf("test_recall_annb: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
