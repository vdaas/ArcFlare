// tests/test_index.cpp
//
// Integration tests for ArcFlareIndex (standalone).
//
#include "arcflare/Index.hpp"
#include "arcflare/SignDistance.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Minimal test harness
// ---------------------------------------------------------------------------
static int g_failures = 0;
#define EXPECT_TRUE(c)                                                                                                 \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #c "\n";                                              \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)
#define EXPECT_GE(a, b)                                                                                                \
    do {                                                                                                               \
        if (!((a) >= (b))) {                                                                                           \
            std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #a " >= " #b " got " << (a) << " vs " << (b) << "\n"; \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)
#define EXPECT_EQ(a, b)                                                                                                \
    do {                                                                                                               \
        if ((a) != (b)) {                                                                                              \
            std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #a " == " #b " got " << (a) << " vs " << (b) << "\n"; \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

// ---------------------------------------------------------------------------
// Helper: brute-force L2 nearest neighbors
// ---------------------------------------------------------------------------
static std::vector<uint32_t> bruteForceKNN(const std::vector<float>& query,
                                           const std::vector<std::vector<float>>& dataset, int k) {
    const int D = static_cast<int>(query.size());
    std::vector<std::pair<float, uint32_t>> dists;
    dists.reserve(dataset.size());
    for (size_t i = 0; i < dataset.size(); ++i) {
        float sq = 0.0f;
        for (int j = 0; j < D; ++j) {
            float d = query[j] - dataset[i][j];
            sq += d * d;
        }
        dists.push_back({std::sqrt(sq), static_cast<uint32_t>(i)});
    }
    std::partial_sort(dists.begin(), dists.begin() + k, dists.end());
    std::vector<uint32_t> ids;
    ids.reserve(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) ids.push_back(dists[i].second);
    return ids;
}

// ---------------------------------------------------------------------------
// Helper: generate random Gaussian vectors
// ---------------------------------------------------------------------------
static std::vector<std::vector<float>> randomGaussianVectors(int N, int D, uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::vector<float>> vecs(N, std::vector<float>(D));
    for (auto& v : vecs) {
        for (auto& x : v) x = dist(rng);
    }
    return vecs;
}

// ---------------------------------------------------------------------------
// Helper: build ArcFlareIndex by inserting vectors one-by-one
// ---------------------------------------------------------------------------
static ArcFlare::ArcFlareIndex buildIndex(const std::vector<std::vector<float>>& vecs, int D,
                                          const ArcFlare::ArcFlareIndex::Property& prop) {
    ArcFlare::SignQuantizer bq;
    bq.init(D);
    bq.setRandomRotation(42);
    // Calibrate tau from sample
    std::vector<const float*> ptrs;
    ptrs.reserve(vecs.size());
    for (const auto& v : vecs) ptrs.push_back(v.data());
    bq.calibrateTau(ptrs, 500, prop.metric);

    auto graph = std::make_unique<ArcFlare::SoAGraph>(D / 64);
    std::vector<uint32_t> eps;

    ArcFlare::ArcFlareIndex idx(prop, std::move(bq), std::move(graph), std::move(eps), {});
    for (const auto& v : vecs) {
        idx.insert(v);
    }
    return idx;
}

// ---------------------------------------------------------------------------
// Helper: build a full multi-tier ArcFlareIndex (insertBatch + buildMultiTier).
// After buildMultiTier the VectorRecord store (vrec_flat_) is sized to N; this is
// the state where insert() previously wrote out-of-bounds (task #4).
// ---------------------------------------------------------------------------
static ArcFlare::ArcFlareIndex buildMultiTierIndex(const std::vector<std::vector<float>>& vecs, int D,
                                                   const ArcFlare::ArcFlareIndex::Property& prop) {
    ArcFlare::SignQuantizer bq;
    bq.init(D);
    bq.setRandomRotation(42);
    std::vector<const float*> ptrs;
    ptrs.reserve(vecs.size());
    for (const auto& v : vecs) ptrs.push_back(v.data());
    bq.calibrateTau(ptrs, static_cast<int>(std::min<size_t>(vecs.size(), 2000)), prop.metric);

    auto graph = std::make_unique<ArcFlare::SoAGraph>(D / 64);
    ArcFlare::ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});

    std::vector<float> flat;
    flat.reserve(vecs.size() * static_cast<size_t>(D));
    for (const auto& v : vecs) flat.insert(flat.end(), v.begin(), v.end());
    idx.insertBatch(flat.data(), static_cast<int>(vecs.size()), 4);
    idx.buildMultiTier();
    return idx;
}

// ---------------------------------------------------------------------------
// Test 1: insert + search — recall@10 >= 0.80
// ---------------------------------------------------------------------------
void testInsertAndSearch() {
    std::cout << "testInsertAndSearch ... " << std::flush;

    const int D = 128;
    const int N = 300;
    const int Nq = 20;
    auto dataset = randomGaussianVectors(N, D, 42);
    auto queries = randomGaussianVectors(Nq, D, 99);

    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 32;
    prop.k_prime_factor = 50.0f;
    prop.gamma_enq = 1000.0f;
    prop.gamma_term = 1000.0f;
    prop.metric = ArcFlare::MetricType::L2;

    auto aq = buildIndex(dataset, D, prop);
    EXPECT_GE(aq.size(), static_cast<size_t>(N));

    const int k = 5;
    int total_recalled = 0;
    int total_expected = 0;

    for (const auto& q : queries) {
        auto gt_ids = bruteForceKNN(q, dataset, k);
        std::sort(gt_ids.begin(), gt_ids.end());

        auto results = aq.search(q, k);
        EXPECT_TRUE(!results.empty());

        int recalled = 0;
        for (const auto& r : results) {
            if (std::binary_search(gt_ids.begin(), gt_ids.end(), r.id)) ++recalled;
        }
        total_recalled += recalled;
        total_expected += k;
    }

    float recall = static_cast<float>(total_recalled) / static_cast<float>(total_expected);
    std::cout << "recall@" << k << " = " << recall << " (min 0.80) ";
    EXPECT_GE(recall, 0.80f);

    // Test save/load round-trip
    std::string save_path = "/tmp/arcflare_test_index.bin";
    aq.save(save_path);
    auto aq2 = ArcFlare::ArcFlareIndex::load(save_path);
    EXPECT_GE(aq2.size(), static_cast<size_t>(N));

    for (int qi = 0; qi < 3 && qi < static_cast<int>(queries.size()); ++qi) {
        const auto& q = queries[static_cast<size_t>(qi)];
        auto r1 = aq.search(q, k);
        auto r2 = aq2.search(q, k);
        EXPECT_EQ(r1.size(), r2.size());
        if (!r1.empty() && !r2.empty()) {
            EXPECT_EQ(r1[0].id, r2[0].id);
        }
    }
    std::filesystem::remove(save_path);

    std::cout << "OK\n";
}

// ---------------------------------------------------------------------------
// Test 2: incremental insert and remove
// ---------------------------------------------------------------------------
void testInsertAndRemove() {
    std::cout << "testInsertAndRemove ... " << std::flush;

    const int D = 128;
    const int N = 100;
    auto base_vecs = randomGaussianVectors(N, D, 7);

    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 4;
    prop.max_edges = 16;
    prop.metric = ArcFlare::MetricType::L2;

    auto aq = buildIndex(base_vecs, D, prop);
    size_t initial_size = aq.size();
    EXPECT_GE(initial_size, static_cast<size_t>(N));

    // Insert a new vector
    auto extra = randomGaussianVectors(1, D, 999);
    const auto& new_vec = extra[0];
    uint32_t new_id = aq.insert(new_vec);
    EXPECT_EQ(aq.size(), initial_size + 1);

    auto results = aq.search(new_vec, 5);
    EXPECT_TRUE(!results.empty());
    for (const auto& r : results) {
        if (r.id == new_id) {
            EXPECT_TRUE(r.distance < 0.1f); // fp16 storage: roundtrip L2 error ~0.002 for D=128
            break;
        }
    }

    // Remove the inserted node
    aq.remove(new_id);
    EXPECT_EQ(aq.size(), initial_size);

    // Rebuild compacts tombstones
    aq.rebuild();
    EXPECT_EQ(aq.size(), initial_size);

    std::cout << "OK\n";
}

// ---------------------------------------------------------------------------
// Test 3 (WS-4 dynamic-update guard, task #4): insert() AFTER buildMultiTier().
// Regression for the vrec_flat_ out-of-bounds write: reserveVrecords sized the
// VectorRecord store to N at build time, and insert()'s encodeNewNodeMultiTier →
// set_centroid_id wrote past it. The fix grows vrec_flat_ in addNode(). This case
// was previously uncovered because the other dynamic guards insert WITHOUT a prior
// buildMultiTier() (has_multi_tier_ == false, so encodeNewNodeMultiTier is skipped).
//
// BUILD-MATRIX NOTE (task #6): this test ALSO guards the SQ4/SQ2 code stores, but those
// stores only exist in AF_SQ4=ON / AF_SQ2=ON builds. In the default build (AF_SQ4 OFF) the
// SQ4/SQ2 insert path is NOT exercised, which is exactly why the sq4_codes_/sq2_codes_
// "not grown on insert" bug (task #6, same shape as the vrec bug) slipped past task #4's
// green run. Run this test under -DAF_SQ4=ON -DAF_SQ2=ON (ideally with ASan) to cover it.
// ---------------------------------------------------------------------------
void testMultiTierInsert() {
    std::cout << "testMultiTierInsert ... " << std::flush;

    const int D = 128, N = 2000, k = 5;
    auto dataset = randomGaussianVectors(N, D, 123);

    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 32;
    prop.k_clusters = 32;
    prop.metric = ArcFlare::MetricType::L2;

    auto aq = buildMultiTierIndex(dataset, D, prop);
    const size_t n0 = aq.size();
    EXPECT_GE(n0, static_cast<size_t>(N));

    // Insert 100 new vectors AFTER buildMultiTier — the previously-OOB path.
    auto extra = randomGaussianVectors(100, D, 456);
    std::vector<uint32_t> new_ids;
    for (const auto& v : extra) new_ids.push_back(aq.insert(v));
    EXPECT_EQ(aq.size(), n0 + 100);

    // Each inserted vector must be self-retrievable (its record/centroid written in-bounds).
    int found = 0;
    for (size_t i = 0; i < extra.size(); ++i) {
        auto res = aq.search(extra[i], k);
        for (const auto& r : res)
            if (r.id == new_ids[i]) {
                ++found;
                break;
            }
    }
    std::cout << "self-retrieved " << found << "/100 ";
    EXPECT_GE(found, 90);

    // Recall on the original set must survive the dynamic inserts.
    auto queries = randomGaussianVectors(20, D, 789);
    int hit = 0, tot = 0;
    for (const auto& q : queries) {
        auto gt = bruteForceKNN(q, dataset, k);
        std::sort(gt.begin(), gt.end());
        auto res = aq.search(q, k);
        for (const auto& r : res)
            if (std::binary_search(gt.begin(), gt.end(), r.id)) ++hit;
        tot += k;
    }
    float recall = static_cast<float>(hit) / static_cast<float>(tot);
    std::cout << "recall@" << k << "=" << recall << " ";
    EXPECT_GE(recall, 0.70f);

    // reorderForLocality AFTER dynamic inserts: exercises applyPermutation() with a grown
    // vrec_flat_ (size == state_.size()*stride). Confirms the record store stays consistent.
    aq.reorderForLocality(ArcFlare::ArcFlareIndex::ReorderMode::GORDER);
    {
        auto r = aq.search(extra[1], k);
        EXPECT_TRUE(!r.empty());
    }

    // save/load roundtrip then insert AGAIN: proves the grown store round-trips through
    // saveVrecords/loadVrecords (n_recs == node count) and post-reload insert stays in-bounds.
    const std::string dir = "/tmp/arcflare_mt_insert_test";
    std::filesystem::create_directories(dir);
    aq.save(dir + "/aqindex");
    aq.saveMultiTier(dir);
    auto aq2 = ArcFlare::ArcFlareIndex::load(dir + "/aqindex");
    aq2.loadMultiTier(dir);
    EXPECT_EQ(aq2.size(), aq.size());
    auto more = randomGaussianVectors(20, D, 321);
    for (const auto& v : more) {
        uint32_t rid = aq2.insert(v); // previously would OOB again on the reloaded store
        auto rr = aq2.search(v, k);
        bool self = false;
        for (const auto& r : rr)
            if (r.id == rid) {
                self = true;
                break;
            }
        EXPECT_TRUE(self);
    }
    std::filesystem::remove_all(dir);

    // Remove half the inserted nodes; search must stay correct (no OOB on tombstoned recs).
    for (size_t i = 0; i < new_ids.size(); i += 2) aq.remove(new_ids[i]);
    EXPECT_EQ(aq.size(), n0 + 100 - 50);
    auto res = aq.search(extra[1], k); // an un-removed inserted node
    EXPECT_TRUE(!res.empty());

    std::cout << "OK\n";
}

// ---------------------------------------------------------------------------
// Test 4 (task #3): rebuild() must compact EVERY per-node store.
//
// Same bug family as task #4 (vrec_flat_) and task #6 (sq4/sq2), now in the
// COMPACTION path. rebuild() compacts raw_flat_, routing_pq_*, sq8_*, global_*,
// secondary_cid_, global_sign_codes_, id_to_external_ — but NOT sq4_codes_/meta_,
// sq2_codes_/meta_ (task #6 stores) or rabitq_x0_ (B3 Phase 1, default-ON). After
// remove()+rebuild() those stores keep their pre-rebuild size while the graph
// shrinks, so (a) the remapped nodes read stale codes / x0 scales, and (b) the very
// next insert() trips the Step 11 per-node invariant (size != (id+1)*stride) and
// aborts. rabitq_x0_ is enabled by default, so this reproduces WITHOUT AF_SQ4/SQ2;
// those flags additionally exercise sq4/sq2. Removing every OTHER inserted node
// keeps a live prefix (the originals) while forcing a >1-node remap.
// ---------------------------------------------------------------------------
void testRebuildCompaction() {
    std::cout << "testRebuildCompaction ... " << std::flush;

    const int D = 128, N = 2000, k = 5;
    auto dataset = randomGaussianVectors(N, D, 4242);

    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 32;
    prop.k_clusters = 32;
    prop.metric = ArcFlare::MetricType::L2;

    auto aq = buildMultiTierIndex(dataset, D, prop);
    const size_t n0 = aq.size();

    // Insert extras, then tombstone every other one so rebuild() must remap the
    // live nodes (active count strictly less than node count, by more than 1).
    auto extra = randomGaussianVectors(200, D, 4343);
    std::vector<uint32_t> new_ids;
    for (const auto& v : extra) new_ids.push_back(aq.insert(v));

    std::vector<std::vector<float>> survivors;
    for (size_t i = 0; i < new_ids.size(); ++i) {
        if (i % 2 == 0)
            aq.remove(new_ids[i]); // tombstone even-indexed inserts
        else
            survivors.push_back(extra[i]); // odd-indexed inserts survive
    }
    const size_t expect_active = n0 + survivors.size();
    EXPECT_EQ(aq.size(), expect_active);

    // Compact tombstones — must compact EVERY per-node store, not just some.
    aq.rebuild();
    EXPECT_EQ(aq.size(), expect_active);

    // (a) Correctness: each surviving inserted vector must still self-retrieve.
    // A remapped node reads its OWN code only if rebuild() compacted the store;
    // a stale code degrades that node's routing/scoring. Queried by vector (IDs
    // were remapped by rebuild), checking the nearest hit is the self (dist ~0).
    int self_found = 0;
    for (const auto& v : survivors) {
        auto res = aq.search(v, k);
        if (!res.empty() && res[0].distance < 0.1f) ++self_found;
    }
    std::cout << "post-rebuild self " << self_found << "/" << survivors.size() << " ";
    EXPECT_GE(self_found, static_cast<int>(survivors.size() * 9 / 10));

    // (b) Original-set recall must survive the compaction (originals keep ids 0..N-1
    // since all tombstones lie in the inserted suffix).
    auto queries = randomGaussianVectors(20, D, 4444);
    int hit = 0, tot = 0;
    for (const auto& q : queries) {
        auto gt = bruteForceKNN(q, dataset, k);
        std::sort(gt.begin(), gt.end());
        auto res = aq.search(q, k);
        for (const auto& r : res)
            if (std::binary_search(gt.begin(), gt.end(), r.id)) ++hit;
        tot += k;
    }
    float recall = static_cast<float>(hit) / static_cast<float>(tot);
    std::cout << "recall@" << k << "=" << recall << " ";
    EXPECT_GE(recall, 0.70f);

    // (c) insert AFTER rebuild: with an un-compacted store this trips the Step 11
    // per-node invariant (size != (id+1)*stride) and std::abort()s. After the fix
    // the store sizes are consistent and the new node self-retrieves.
    auto more = randomGaussianVectors(10, D, 4545);
    for (const auto& v : more) {
        uint32_t rid = aq.insert(v);
        auto rr = aq.search(v, k);
        bool self = false;
        for (const auto& r : rr)
            if (r.id == rid) {
                self = true;
                break;
            }
        EXPECT_TRUE(self);
    }

    std::cout << "OK\n";
}

// ---------------------------------------------------------------------------
// Test 5 (task #3 follow-up): legacy meta_version<4 indices load with routing_pq_m_==0
// ("inherit m_pq_"). encodeNewNodeMultiTier previously keyed the RPQ stride/divisor off
// the raw field, so the first insert() computed d_eff_/routing_pq_m_ == div-by-zero
// (SIGFPE) — a latent bug independent of task #3's compaction gap but the same
// routing_pq_m_/routingPQM() stride-mismatch family. Growth + encode now use
// routingPQM() (m_pq_ fallback), matching the store/scan/rebuild layout. Simulate the
// legacy state via the public setRoutingPQM(0) and confirm insert no longer crashes and
// the new node self-retrieves.
// ---------------------------------------------------------------------------
void testLegacyRoutingPQMZeroInsert() {
    std::cout << "testLegacyRoutingPQMZeroInsert ... " << std::flush;

    const int D = 128, N = 1000, k = 5;
    auto dataset = randomGaussianVectors(N, D, 5252);

    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 32;
    prop.k_clusters = 32;
    prop.metric = ArcFlare::MetricType::L2;

    auto aq = buildMultiTierIndex(dataset, D, prop);
    // Simulate a legacy meta_version<4 load: routing_pq_m_ reverts to 0 (inherit m_pq_),
    // while the store keeps the stride it was built with (== m_pq_ == routingPQM()).
    aq.setRoutingPQM(0);

    auto extra = randomGaussianVectors(20, D, 5353);
    int self_found = 0;
    for (const auto& v : extra) {
        uint32_t rid = aq.insert(v); // previously SIGFPE at d_eff_ / routing_pq_m_
        auto rr = aq.search(v, k);
        for (const auto& r : rr)
            if (r.id == rid) {
                ++self_found;
                break;
            }
    }
    std::cout << "legacy-insert self " << self_found << "/" << extra.size() << " ";
    EXPECT_GE(self_found, static_cast<int>(extra.size() * 9 / 10));

    std::cout << "OK\n";
}

// ---------------------------------------------------------------------------
// Test 6: searchBatchFlat matches searchBatch across beam and scan modes.
// ---------------------------------------------------------------------------
void testSearchBatchFlat() {
    std::cout << "testSearchBatchFlat ... " << std::flush;

    const int D = 256, N = 600, NQ = 24, K = 10;
    auto dataset = randomGaussianVectors(N, D, 6060);
    auto queries = randomGaussianVectors(NQ, D, 6161);

    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 32;
    prop.k_clusters = 16;
    prop.metric = ArcFlare::MetricType::L2;
    auto aq = buildMultiTierIndex(dataset, D, prop);

    auto check_mode = [&](const ArcFlare::SearchParameters& sp, const char* tag) {
        auto expected = aq.searchBatch(queries, sp, 4);
        std::vector<float> flat_q(static_cast<size_t>(NQ) * D);
        for (int qi = 0; qi < NQ; ++qi)
            std::memcpy(flat_q.data() + static_cast<size_t>(qi) * D, queries[qi].data(), D * sizeof(float));
        std::vector<uint32_t> flat_ids(static_cast<size_t>(NQ) * K);
        std::vector<float> flat_dists(static_cast<size_t>(NQ) * K);
        aq.searchBatchFlat(flat_q.data(), NQ, D, sp, 4, flat_ids.data(), flat_dists.data());
        for (int qi = 0; qi < NQ; ++qi) {
            const auto& exp_q = expected[qi];
            EXPECT_GE(static_cast<int>(exp_q.size()), 1);
            for (size_t i = 0; i < exp_q.size(); ++i) {
                if (flat_ids[qi * K + i] != exp_q[i].id ||
                    std::fabs(flat_dists[qi * K + i] - exp_q[i].distance) > 1e-4f) {
                    std::cerr << "\n  [" << tag << "] q=" << qi << " i=" << i << " got=(" << flat_ids[qi * K + i] << ","
                              << flat_dists[qi * K + i] << ")"
                              << " exp=(" << exp_q[i].id << "," << exp_q[i].distance << ")\n";
                    ++g_failures;
                    return;
                }
            }
        }
    };

    ArcFlare::SearchParameters beam_sp;
    beam_sp.k = K;
    beam_sp.ef = 64;
    beam_sp.beam_mode = ArcFlare::BeamMode::FP16;
    check_mode(beam_sp, "beam");

    if (aq.hasRoutingPQ()) {
        ArcFlare::SearchParameters scan_sp;
        scan_sp.k = K;
        scan_sp.n_probe = 8;
        scan_sp.scan_reorder = 40;
        check_mode(scan_sp, "scan");
    }

    std::cout << "OK\n";
}

// ---------------------------------------------------------------------------
// Test 7: Exact raw_u8_ [0,255] path, fractional query fallback & insert invalidation.
// ---------------------------------------------------------------------------
void testRawU8ExactPath() {
    std::cout << "testRawU8ExactPath ... " << std::flush;
    const int D = 128, N = 400, NQ = 16, K = 10;
    std::mt19937 rng(7070);
    std::uniform_int_distribution<int> u8dist(0, 255);
    std::vector<std::vector<float>> dataset(N, std::vector<float>(D));
    for (int i = 0; i < N; ++i)
        for (int d = 0; d < D; ++d) dataset[i][d] = static_cast<float>(u8dist(rng));

    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 32;
    prop.k_clusters = 16;
    prop.metric = ArcFlare::MetricType::L2;
    auto aq = buildMultiTierIndex(dataset, D, prop);

    // Search integer [0, 255] queries in BeamMode::FP16 (routes through raw_u8_ when enabled).
    ArcFlare::SearchParameters sp;
    sp.k = K;
    sp.ef = 64;
    sp.beam_mode = ArcFlare::BeamMode::FP16;
    ArcFlare::SearchContext ctx;
    for (int qi = 0; qi < NQ; ++qi) {
        std::vector<float> q = dataset[static_cast<size_t>(qi * 11)];
        q[0] = static_cast<float>((static_cast<int>(q[0]) + 1) & 255);
        auto res = aq.search(q, sp, ctx);
        EXPECT_EQ(static_cast<int>(res.size()), K);
        for (const auto& r : res) {
            double l2sq = 0.0;
            for (int d = 0; d < D; ++d) {
                const double diff = static_cast<double>(q[d]) - static_cast<double>(dataset[r.id][d]);
                l2sq += diff * diff;
            }
            const float exp_d = static_cast<float>(std::sqrt(l2sq));
            EXPECT_TRUE(std::fabs(r.distance - exp_d) < 1e-3f);
        }
    }

    // Fractional query falls back cleanly to fp16.
    {
        std::vector<float> q_frac = dataset[3];
        q_frac[0] += 0.5f;
        auto res = aq.search(q_frac, sp, ctx);
        EXPECT_EQ(static_cast<int>(res.size()), K);
        EXPECT_EQ(res[0].id, 3u);
        EXPECT_TRUE(std::fabs(res[0].distance - 0.5f) < 1e-3f);
    }

    // Dynamic insert of a non-integer vector invalidates raw_u8_ cleanly.
    {
        std::vector<float> non_int(D, 12.5f);
        uint32_t new_id = aq.insert(non_int);
        std::vector<float> q_near(D, 12.f); // integer query nearest to non_int!
        auto res = aq.search(q_near, sp, ctx);
        bool found = false;
        for (const auto& r : res) {
            if (r.id == new_id) {
                found = true;
                const float exp_d = std::sqrt(static_cast<float>(D) * 0.25f);
                EXPECT_TRUE(std::fabs(r.distance - exp_d) < 1e-2f);
            }
        }
        EXPECT_TRUE(found);
    }

    std::cout << "OK\n";
}

// ---------------------------------------------------------------------------
// Test 8: QCB v2 (BeamMode::RPQ + rebuildRoutingPQ raw_space) on L2 and
//         65D shifted-last-coord Angular (lastfm-like).
// ---------------------------------------------------------------------------
void testQcbRawSpaceAngularAndL2() {
    std::cout << "testQcbRawSpaceAngularAndL2 ... " << std::flush;
    auto build_nav_graph = [](const std::vector<std::vector<float>>& ds, bool angular, uint32_t seed) {
        const int N = static_cast<int>(ds.size());
        const int D = static_cast<int>(ds[0].size());
        std::mt19937 rng(seed);
        std::uniform_int_distribution<uint32_t> ur(0, static_cast<uint32_t>(N - 1));
        std::vector<std::vector<uint32_t>> adj(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) {
            std::vector<std::pair<float, uint32_t>> nn;
            nn.reserve(static_cast<size_t>(N - 1));
            for (int j = 0; j < N; ++j) {
                if (i == j) continue;
                double acc = 0.0;
                if (angular) {
                    for (int d = 0; d < D; ++d) acc += static_cast<double>(ds[i][d]) * ds[j][d];
                    acc = 1.0 - acc;
                } else {
                    for (int d = 0; d < D; ++d) {
                        const double diff = static_cast<double>(ds[i][d]) - ds[j][d];
                        acc += diff * diff;
                    }
                }
                nn.push_back({static_cast<float>(acc), static_cast<uint32_t>(j)});
            }
            std::partial_sort(nn.begin(), nn.begin() + 16, nn.end());
            for (int m = 0; m < 16; ++m) adj[static_cast<size_t>(i)].push_back(nn[m].second);
            for (int m = 0; m < 8; ++m) {
                uint32_t r = ur(rng);
                if (r != static_cast<uint32_t>(i)) adj[static_cast<size_t>(i)].push_back(r);
            }
        }
        return adj;
    };
    auto make_hu = [](const std::vector<std::vector<float>>& ds, bool angular) {
        const uint32_t N = static_cast<uint32_t>(ds.size());
        const int D = static_cast<int>(ds[0].size());
        ArcFlare::HnswUpper hu;
        hu.entry = 0;
        hu.maxlevel = 1;
        hu.off.assign(N, ArcFlare::HnswUpper::kNone);
        for (uint32_t i = 0; i < N; i += 8) {
            std::vector<std::pair<float, uint32_t>> nn;
            for (uint32_t j = 0; j < N; j += 8) {
                if (i == j) continue;
                double acc = 0.0;
                if (angular) {
                    for (int d = 0; d < D; ++d) acc += static_cast<double>(ds[i][d]) * ds[j][d];
                    acc = 1.0 - acc;
                } else {
                    for (int d = 0; d < D; ++d) {
                        const double diff = static_cast<double>(ds[i][d]) - ds[j][d];
                        acc += diff * diff;
                    }
                }
                nn.push_back({static_cast<float>(acc), j});
            }
            const size_t deg = std::min<size_t>(12, nn.size());
            std::partial_sort(nn.begin(), nn.begin() + deg, nn.end());
            hu.off[i] = static_cast<uint32_t>(hu.pool.size());
            hu.pool.push_back(1u);
            hu.pool.push_back(static_cast<uint32_t>(deg));
            for (size_t m = 0; m < deg; ++m) hu.pool.push_back(nn[m].second);
        }
        return hu;
    };

    // Part A: L2 (D=128, N=600) with rebuildRoutingPQ(64, NaN, true, false)
    {
        constexpr int D = 128, N = 600, NQ = 20, K = 10;
        std::mt19937 rng(9001);
        std::normal_distribution<float> nd(0.f, 1.f), noise(0.f, 0.4f);
        std::uniform_int_distribution<int> pick(0, 3);
        std::vector<std::vector<float>> centers(4, std::vector<float>(D));
        for (auto& c : centers)
            for (float& v : c) v = nd(rng);
        std::vector<std::vector<float>> ds(N, std::vector<float>(D));
        for (int i = 0; i < N; ++i) {
            const int c = pick(rng);
            for (int d = 0; d < D; ++d) ds[i][d] = centers[c][d] + noise(rng);
        }

        ArcFlare::ArcFlareIndex::Property prop;
        prop.dimension = D;
        prop.n_entry_points = 8;
        prop.max_edges = 24;
        prop.k_clusters = 32;
        prop.metric = ArcFlare::MetricType::L2;
        auto aq = buildMultiTierIndex(ds, D, prop);
        aq.replaceGraphEdges(build_nav_graph(ds, false, 9002u));
        aq.setHnswUpper(make_hu(ds, false));
        aq.rebuildRoutingPQ(64, std::numeric_limits<float>::quiet_NaN(), true, false);

        ArcFlare::SearchParameters sp;
        sp.k = K;
        sp.ef = 96;
        sp.beam_mode = ArcFlare::BeamMode::Auto;
        sp.rerank_n = 96;
        sp.scan_reorder = 96;
        sp.n_probe = 16;
        ArcFlare::SearchContext ctx;
        int hits = 0;
        for (int qi = 0; qi < NQ; ++qi) {
            std::vector<float> q(D);
            const int c = pick(rng);
            for (int d = 0; d < D; ++d) q[d] = centers[c][d] + noise(rng);
            auto res = aq.search(q, sp, ctx);
            auto gt = bruteForceKNN(q, ds, K);
            for (int a = 0; a < K; ++a)
                for (int b = 0; b < static_cast<int>(res.size()); ++b)
                    if (res[b].id == gt[a]) {
                        ++hits;
                        break;
                    }
        }
        const double rec = static_cast<double>(hits) / (NQ * K);
        std::cout << "L2_rec=" << rec << " ";
        EXPECT_TRUE(rec >= 0.95);
    }

    // Part B: Shifted-last-coord 65D Angular (lastfm-like) with rebuildRoutingPQ(33, 0.2f, true, false)
    {
        constexpr int D = 65, N = 800, NQ = 25, K = 10;
        std::mt19937 rng(9101);
        std::normal_distribution<float> nd(0.f, 1.f), noise(0.f, 0.15f);
        std::uniform_int_distribution<int> pick(0, 23);
        std::vector<std::vector<float>> centers(24, std::vector<float>(64));
        for (auto& c : centers)
            for (float& v : c) v = nd(rng);
        std::vector<std::vector<float>> ds(N, std::vector<float>(D));
        for (int i = 0; i < N; ++i) {
            const int c = pick(rng);
            double s2 = 0.0;
            for (int j = 0; j < 64; ++j) {
                ds[i][j] = 0.02f * (centers[c][j] + noise(rng));
                s2 += static_cast<double>(ds[i][j]) * ds[i][j];
            }
            ds[i][64] = 0.99f;
            s2 += 0.99 * 0.99;
            const float inv = 1.0f / static_cast<float>(std::sqrt(s2));
            for (int j = 0; j < D; ++j) ds[i][j] *= inv;
        }

        ArcFlare::ArcFlareIndex::Property prop;
        prop.dimension = D;
        prop.n_entry_points = 8;
        prop.max_edges = 24;
        prop.k_clusters = 16;
        prop.metric = ArcFlare::MetricType::Angular;
        auto aq = buildMultiTierIndex(ds, D, prop);
        aq.replaceGraphEdges(build_nav_graph(ds, true, 9102u));
        aq.setHnswUpper(make_hu(ds, true));
        aq.rebuildRoutingPQ(33, 0.2f, true, false);

        ArcFlare::SearchParameters sp;
        sp.k = K;
        sp.ef = 64;
        sp.beam_mode = ArcFlare::BeamMode::Auto;
        sp.rerank_n = 48;
        sp.scan_reorder = 48;
        sp.n_probe = 16;
        ArcFlare::SearchContext ctx;
        int hits = 0;
        for (int qi = 0; qi < NQ; ++qi) {
            std::vector<float> q(D, 0.f);
            const int c = pick(rng);
            double s2 = 0.0;
            for (int j = 0; j < 64; ++j) {
                q[j] = centers[c][j] + noise(rng);
                s2 += static_cast<double>(q[j]) * q[j];
            }
            const float inv = 1.0f / static_cast<float>(std::sqrt(s2));
            for (int j = 0; j < 64; ++j) q[j] *= inv;

            auto res = aq.search(q, sp, ctx);
            std::vector<std::pair<float, uint32_t>> gt;
            gt.reserve(N);
            for (int j = 0; j < N; ++j) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += static_cast<double>(q[d]) * ds[j][d];
                gt.push_back({static_cast<float>(1.0 - dot), static_cast<uint32_t>(j)});
            }
            std::partial_sort(gt.begin(), gt.begin() + K, gt.end());
            for (int a = 0; a < K; ++a)
                for (int b = 0; b < static_cast<int>(res.size()); ++b)
                    if (res[b].id == gt[a].second) {
                        ++hits;
                        break;
                    }
        }
        const double rec = static_cast<double>(hits) / (NQ * K);
        std::cout << "Ang65_rec=" << rec << " ";
        EXPECT_TRUE(rec >= 0.95);
    }

    std::cout << "OK\n";
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main() {
    std::cout << "=== ArcFlareIndex Integration Tests ===\n";
    try {
        testInsertAndSearch();
        testInsertAndRemove();
        testMultiTierInsert();
        testRebuildCompaction();
        testLegacyRoutingPQMZeroInsert();
        testSearchBatchFlat();
        testRawU8ExactPath();
        testQcbRawSpaceAngularAndL2();
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        ++g_failures;
    }
    if (g_failures == 0) {
        std::cout << "All tests PASSED\n";
        return 0;
    } else {
        std::cout << g_failures << " test(s) FAILED\n";
        return 1;
    }
}
