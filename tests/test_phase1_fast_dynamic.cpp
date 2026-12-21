#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <unistd.h>
#include <vector>

#include "arcflare/Sq4u.hpp"
#include "arcflare/HnswUpper.hpp"
#include "arcflare/SearchContext.hpp"

#define private public
#include "arcflare/Index.hpp"
#undef private

#include "test_common.hpp"

namespace fs = std::filesystem;
using namespace ArcFlare;

static float scalar_raw_dist(const uint16_t* a, const uint16_t* b, int D, MetricType m) {
    float acc = 0.0f;
    if (m == MetricType::Angular || m == MetricType::Cosine || m == MetricType::InnerProduct) {
        for (int j = 0; j < D; ++j) acc += fp16_to_float(a[j]) * fp16_to_float(b[j]);
        return (m == MetricType::InnerProduct) ? -acc : std::max(0.0f, 2.0f - 2.0f * acc);
    }
    for (int j = 0; j < D; ++j) {
        const float d = fp16_to_float(a[j]) - fp16_to_float(b[j]);
        acc += d * d;
    }
    return acc;
}

static void test_simd_raw_dist_parity() {
    const int dims[] = {7, 25, 65, 128, 784};
    const MetricType metrics[] = {MetricType::L2, MetricType::Angular, MetricType::InnerProduct};
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);

    for (MetricType m : metrics) {
        for (int D : dims) {
            std::vector<std::vector<float>> data(16, std::vector<float>(D));
            for (auto& row : data)
                for (float& x : row) x = nd(rng);
            ArcFlareIndex::Property prop;
            prop.dimension = D;
            prop.metric = m;
            prop.max_edges = 8;
            prop.n_entry_points = 2;
            ArcFlareIndex idx = qcbtest::buildMTWithProp(data, D, prop, false, 1);

            std::vector<uint16_t> qrow(D);
            for (int j = 0; j < D; ++j) qrow[j] = float_to_fp16(nd(rng));

            for (uint32_t u = 0; u < 16; ++u) {
                const float ref_rn =
                    scalar_raw_dist(qrow.data(), idx.raw_flat_.data() + static_cast<size_t>(u) * D, D, m);
                const float got_rn = idx.rawDistRowNode(qrow.data(), u);
                assert(std::fabs(ref_rn - got_rn) <= 1e-3f * (1.0f + std::fabs(ref_rn)));

                const float ref_nn =
                    scalar_raw_dist(idx.raw_flat_.data(), idx.raw_flat_.data() + static_cast<size_t>(u) * D, D, m);
                const float got_nn = idx.rawDistNodes(0, u);
                assert(std::fabs(ref_nn - got_nn) <= 1e-3f * (1.0f + std::fabs(ref_nn)));
            }
        }
    }

    // Raw u8 L2 parity (D=128 without perm and D=784 sparse with perm)
    for (int D : {128, 784}) {
        std::uniform_int_distribution<int> udist(0, 255);
        std::vector<std::vector<float>> data(32, std::vector<float>(D, 0.f));
        for (int i = 0; i < 32; ++i)
            for (int d = 0; d < D; ++d) data[i][d] = (D == 784 && (d % 3 != 0)) ? 0.f : static_cast<float>(udist(rng));
        ArcFlareIndex::Property prop;
        prop.dimension = D;
        prop.metric = MetricType::L2;
        prop.max_edges = 8;
        prop.n_entry_points = 2;
        ArcFlareIndex idx = qcbtest::buildMTWithProp(data, D, prop, false, 1);
        idx.releaseRedundantRawFp16();
        assert(idx.raw_flat_.empty() && idx.has_raw_u8_);

        std::vector<uint16_t> qrow(D);
        for (int d = 0; d < D; ++d) qrow[d] = float_to_fp16(static_cast<float>(udist(rng)));
        for (uint32_t u = 0; u < 32; ++u) {
            float ref_rn = 0.f, ref_nn = 0.f;
            for (int d = 0; d < D; ++d) {
                const float dr = fp16_to_float(qrow[d]) - data[u][d];
                ref_rn += dr * dr;
                const float dn = data[0][d] - data[u][d];
                ref_nn += dn * dn;
            }
            const float got_rn = idx.rawDistRowNode(qrow.data(), u);
            const float got_nn = idx.rawDistNodes(0, u);
            assert(std::fabs(ref_rn - got_rn) <= 1e-2f);
            assert(std::fabs(ref_nn - got_nn) <= 1e-2f);
        }
    }
    printf("[test_phase1] simd rawDist parity ok\n");
}

static void test_sq4u_rec_l2_parity() {
    const int D = 128;
    const int stride = sq4u::stride_for(D);
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(64 * D);
    for (float& v : x) v = nd(rng);
    sq4u::Codebook cb = sq4u::train(x.data(), 64, D);
    std::vector<uint8_t> ra(stride), rb(stride);
    sq4u::encode(x.data(), cb, ra.data(), stride);
    sq4u::encode(x.data() + D, cb, rb.data(), stride);
    std::vector<float> da(D), db(D);
    sq4u::decode(ra.data(), cb, D, da.data());
    sq4u::decode(rb.data(), cb, D, db.data());
    float ref = 0.f;
    for (int j = 0; j < D; ++j) {
        const float d = da[j] - db[j];
        ref += d * d;
    }
    const float got = sq4u::rec_l2_sq(ra.data(), rb.data(), stride, cb.step);
    assert(std::fabs(ref - got) <= 1e-3f * (1.0f + ref));
    printf("[test_phase1] sq4u::rec_l2_sq parity ok\n");
}

static void test_fast_dynamic_u8_zero_copy_and_nbr_leak_fix() {
    const int N = 400, D = 128;
    std::mt19937 rng(77);
    std::uniform_int_distribution<int> udist(0, 255);
    std::vector<std::vector<float>> data(N, std::vector<float>(D));
    for (auto& r : data)
        for (float& x : r) x = static_cast<float>(udist(rng));

    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.metric = MetricType::L2;
    prop.max_edges = 24;
    prop.k_clusters = 16;
    prop.n_entry_points = 4;
    prop.n_search_threads = 2;

    ArcFlareIndex idx = qcbtest::buildMTWithProp(data, D, prop, true, 1);
    idx.buildNativeUpper(HnswUpper::NativeParams{12, 64, 77});
    idx.buildSQ4U();

    const std::string dir = "/tmp/af_test_p1_fastdyn_" + std::to_string(getpid());
    fs::remove_all(dir);
    fs::create_directories(dir);
    idx.save(dir + "/aqindex");
    idx.saveMultiTier(dir);
    idx.saveHnswUpper(dir);
    idx.saveSQ4U(dir);

    ArcFlareIndex dyn = ArcFlareIndex::load(dir + "/aqindex");
    dyn.loadMultiTier(dir, true);
    dyn.releaseRedundantRawFp16();
    dyn.enableFastDynamic(true);
    assert(dyn.raw_flat_.empty());
    assert(!dyn.hasRoutingPQ());

    // Trigger lazy sq4u_nbr_blocks_ allocation via search
    SearchParameters sp;
    sp.k = 10;
    sp.ef = 48;
    sp.hnsw_seed = true;
    sp.sq4u = true;
    sp.beam_mode = BeamMode::SQ4U;
    {
        SearchContext ctx;
        auto res = dyn.search(data[0], sp, ctx);
        assert(res.size() == 10);
    }
    assert(!dyn.sq4u_nbr_blocks_.empty());

    // Insert 20 integer [0, 255] vectors one-by-one:
    //  - must keep raw_flat_ empty (zero-copy u8 append)
    //  - must keep rpq_deferred_ deferred (!hasRoutingPQ())
    //  - must release sq4u_nbr_blocks_ capacity (capacity() == 0)
    std::vector<std::vector<float>> extra(20, std::vector<float>(D));
    for (auto& r : extra)
        for (float& x : r) x = static_cast<float>(udist(rng));
    for (int i = 0; i < 10; ++i) {
        uint32_t id = dyn.insert(extra[i]);
        assert(id == static_cast<uint32_t>(N + i));
    }
    assert(dyn.raw_flat_.empty());
    assert(!dyn.hasRoutingPQ());
    assert(dyn.sq4u_nbr_blocks_.capacity() == 0);

    // Batch insert 10 integer vectors
    std::vector<float> flat_b(10 * D);
    for (int i = 0; i < 10; ++i)
        std::copy(extra[10 + i].begin(), extra[10 + i].end(), flat_b.data() + static_cast<size_t>(i) * D);
    dyn.insertBatch(flat_b.data(), 10, 2);
    assert(dyn.nodeCount() == static_cast<size_t>(N + 20));
    assert(dyn.raw_flat_.empty());
    assert(!dyn.hasRoutingPQ());
    assert(dyn.sq4u_nbr_blocks_.capacity() == 0);

    // Search for newly inserted vectors must find themselves at rank 0
    {
        SearchContext ctx;
        for (int i = 0; i < 20; ++i) {
            auto res = dyn.search(extra[i], sp, ctx);
            assert(!res.empty());
            assert(res[0].id == static_cast<uint32_t>(N + i));
        }
    }

    // Non-integer float insert must still promote raw_flat_ (test_milestone2 invariant)
    std::vector<float> non_int(D, 12.25f);
    uint32_t nid = dyn.insert(non_int);
    assert(nid == static_cast<uint32_t>(N + 20));
    assert(!dyn.raw_flat_.empty());

    // Save / load roundtrip on an index with fast_dynamic enabled (words intact)
    idx.enableFastDynamic(true);
    uint32_t fid = idx.insert(extra[0]);
    assert(fid == static_cast<uint32_t>(N));
    idx.save(dir + "/aqindex_after");
    ArcFlareIndex loaded = ArcFlareIndex::load(dir + "/aqindex_after");
    assert(loaded.nodeCount() == static_cast<size_t>(N + 1));

    fs::remove_all(dir);
    printf("[test_phase1] fast_dynamic + u8 zero-copy + nbr leak fix ok\n");
}

int main() {
    test_simd_raw_dist_parity();
    test_sq4u_rec_l2_parity();
    test_fast_dynamic_u8_zero_copy_and_nbr_leak_fix();
    return 0;
}
