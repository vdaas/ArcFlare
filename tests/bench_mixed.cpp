// tests/bench_mixed.cpp
// Mixed insert + search driver (not a ctest): one thread alternates insert() and searches, which is the case where
// every insert used to invalidate O(N) lazy stores that the next search rebuilt.
//
// Usage: bench_mixed <idx_dir> <hdf5> [--count=N] [--searches=S] [--search-mode=hs|fp16hs|default] [--cand=sq4u|route]
// [--warmup=W] [--ef=E]
//   Loads <idx_dir> (an index over train[0, idx.size())), then N times: insert(train[idx.size() + i]), then S searches
//   (test queries in order). The first search after each insert is timed separately (post_insert_*): it is where the
//   lazy rebuild used to land.
//   --warmup=W   W untimed insert+search cycles first (the first insert after load() reallocates the stores once).
//   Prints one RESULT line plus `hash` = FNV-1a over every search result (id and distance bits): two builds that run
//   the same op sequence must print the same hash.
#include "arcflare/Index.hpp"
#include "hdf5_io.hpp"
#include "cli_common.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
                "Usage: %s <idx_dir> <hdf5> [--count=N] [--searches=S] [--search-mode=hs|fp16hs|default] "
                "[--cand=sq4u|route] [--warmup=W] [--ef=E]\n",
                argv[0]);
        return 1;
    }
    const std::string idx_dir = argv[1], h5 = argv[2];
    int count = 200, searches = 1, warmup = 3, ef = 48;
    std::string mode = "hs";
    bool cand_sq4u = false;
    try {
        for (int i = 3; i < argc; ++i) {
            const std::string a = argv[i];
            if (a.rfind("--count=", 0) == 0)
                count = parse_int_arg(a.substr(8), "count");
            else if (a.rfind("--searches=", 0) == 0)
                searches = parse_int_arg(a.substr(11), "searches");
            else if (a.rfind("--search-mode=", 0) == 0)
                mode = a.substr(14);
            else if (a == "--cand=sq4u")
                cand_sq4u = true;
            else if (a == "--cand=route")
                cand_sq4u = false;
            else if (a.rfind("--warmup=", 0) == 0)
                warmup = parse_int_arg(a.substr(9), "warmup");
            else if (a.rfind("--ef=", 0) == 0)
                ef = parse_int_arg(a.substr(5), "ef");
            else
                throw std::invalid_argument("unknown argument: " + a);
        }
        if (mode != "hs" && mode != "fp16hs" && mode != "default")
            throw std::invalid_argument("--search-mode must be hs, fp16hs or default");
        if (count <= 0 || searches <= 0) throw std::invalid_argument("--count/--searches must be > 0");

        H5FloatDataset train = h5_read_float(h5, "train"), test = h5_read_float(h5, "test");
        auto idx = ArcFlare::ArcFlareIndex::load(idx_dir + "/aqindex");
        idx.loadMultiTier(idx_dir);
        const int N0 = static_cast<int>(idx.size()), D = train.n_cols;
        if (idx.dim() != D || N0 + count + warmup > train.n_rows)
            throw std::runtime_error("index/count does not fit the train split");
        if (cand_sq4u) idx.setInsertSq4uCandidates(true, 0);

        ArcFlare::SearchParameters sp;
        sp.k = 10;
        sp.ef = ef;
        if (mode == "hs") {
            sp.sq4u = true;
            sp.hnsw_seed = true;
            sp.pf2hop = true;
            sp.beam_mode = ArcFlare::BeamMode::SQ4U;
        } else if (mode == "fp16hs") {
            sp.hnsw_seed = true;
            sp.pf2hop = true;
            sp.beam_mode = ArcFlare::BeamMode::FP16;
        }

        std::vector<float> v(static_cast<size_t>(D)), q(static_cast<size_t>(D));
        int qi = 0;
        uint64_t hash = 1469598103934665603ull;
        auto mix = [&](uint64_t x) { hash = (hash ^ x) * 1099511628211ull; };
        auto do_search = [&]() {
            const float* r = test.row(qi++ % test.n_rows);
            std::copy(r, r + D, q.begin());
            auto res = mode == "default" ? idx.search(q, 10) : idx.searchBatch({q}, sp, 1)[0];
            for (const auto& s : res) {
                uint32_t db;
                std::memcpy(&db, &s.distance, 4);
                mix(s.id);
                mix(db);
            }
            if (res.empty()) fprintf(stderr, "[warn] empty search result\n");
        };
        std::vector<double> ins_lat, first_lat, rest_lat;
        double wall = 0.0;
        for (int i = 0; i < warmup + count; ++i) {
            const bool timed = i >= warmup;
            std::copy(train.row(N0 + i), train.row(N0 + i) + D, v.begin());
            const double t0 = now_sec();
            idx.insert(v);
            const double t1 = now_sec();
            do_search();
            const double t2 = now_sec();
            for (int s = 1; s < searches; ++s) do_search();
            const double t3 = now_sec();
            if (!timed) continue;
            ins_lat.push_back(t1 - t0);
            first_lat.push_back(t2 - t1);
            if (searches > 1) rest_lat.push_back((t3 - t2) / (searches - 1));
            wall += t3 - t0;
        }
        auto pct = [](std::vector<double> x, double p) {
            if (x.empty()) return 0.0;
            std::sort(x.begin(), x.end());
            return x[std::min(x.size() - 1, static_cast<size_t>(p * static_cast<double>(x.size())))] * 1e6;
        };
        printf("RESULT idx=%s mode=%s cand=%s count=%d searches=%d wall_s=%.3f ops_per_s=%.1f insert_p50_us=%.1f "
               "insert_p99_us=%.1f "
               "post_insert_p50_us=%.1f post_insert_p99_us=%.1f post_insert_max_us=%.1f steady_search_p50_us=%.1f "
               "hash=%016llx\n",
               idx_dir.c_str(), mode.c_str(), cand_sq4u ? "sq4u" : "route", count, searches, wall,
               count * (1.0 + searches) / std::max(wall, 1e-9), pct(ins_lat, 0.5), pct(ins_lat, 0.99),
               pct(first_lat, 0.5), pct(first_lat, 0.99), pct(first_lat, 1.0), pct(rest_lat, 0.5),
               static_cast<unsigned long long>(hash));
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] bench_mixed: %s\n", e.what());
        return 1;
    }
    return 0;
}
