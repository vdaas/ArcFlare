// examples/cpp/advanced_ood_dynamic.cpp
// Demonstrates AdvancedConfig, OOD adaptation (buildOod), dynamic insert/remove, and save/load.
#include "arcflare/ArcFlare.hpp"

#include <filesystem>
#include <iostream>
#include <random>
#include <vector>

namespace {
struct TempDirGuard {
    std::filesystem::path path;
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};
} // namespace

int main() {
    constexpr int N = 1000;
    constexpr int D = 64;
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> data(static_cast<size_t>(N) * D);
    for (float& v : data) v = nd(rng);

    std::vector<int32_t> learn_nbrs(50 * 16);
    for (int i = 0; i < 50 * 16; ++i) learn_nbrs[i] = i % N;

    ArcFlare::Config cfg;
    cfg.dimension = D;
    cfg.metric = ArcFlare::Metric::InnerProduct;
    cfg.m = 24;
    cfg.ef_construction = 200;
    cfg.quantization = ArcFlare::Quantization::PerDimSQ8;
    cfg.advanced.alpha = 1.1f;

    ArcFlare::Index index(cfg);
    index.buildOod(data.data(), N, data.data(), 50, learn_nbrs.data(), 16);

    // Dynamic update
    std::vector<float> extra(D, 0.5f);
    uint32_t new_id = index.insert(extra.data());
    index.remove(new_id);

    // Persistence round-trip
    TempDirGuard tmp{std::filesystem::temp_directory_path() / "af_example_ood_idx"};
    std::filesystem::remove_all(tmp.path);
    index.save(tmp.path.string());
    auto loaded = ArcFlare::Index::load(tmp.path.string());

    ArcFlare::SearchConfig sc;
    sc.k = 5;
    sc.ef = 100;
    sc.advanced.term_eps = 0.05f;
    auto hits = loaded.search(data.data() + 2 * D, sc);
    if (hits.empty()) return 1;
    std::cout << "ood/loaded top-1 id=" << hits[0].id << " size=" << loaded.size() << "\n";
    return 0;
}
