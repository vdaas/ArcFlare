// tests/bench_insert.cpp
// Insert-throughput driver (not a ctest). Uses only the long-standing public API (load / insert / insertBatch), so the
// same source builds against any revision and the numbers are comparable across revisions.
//
// Usage: bench_insert <idx_dir> <hdf5> <batch|single> [--count=N] [--n-threads=T] [--batch-size=B] [--cand=sq4u|route]
// [--cand-ef=E]
//                     [--search-threads=S] [--warmup=W] [--recall] [--recall-ef=E] [--search-mode=default|hs]
//   single mode runs T inserter threads (--n-threads), each taking the next row from a shared counter and calling
//   insert().
//   --search-threads=S  S extra threads call search(test query, 10) in a loop while the inserts run (mixed workload);
//   the RESULT line
//                       then also reports search_qps / search_p99_us measured over the insert wall time.
//   --search-mode=hs   the search threads use the champion beam (SQ4U + hnsw_seed + pf2hop, ef 48, searchBatch) instead
//   of search(): the default
//                       path rebuilds its O(N) lazy cluster tables after every insert (~0.8 s per search at sift 800k),
//                       which would hide the lock behaviour.
//   --warmup=W          insert W rows first, untimed (the first insert after load() reallocates the stores once).
//   --recall            single mode: after the inserts, search the test queries (search(q, 10), one thread) and print
//   recall_annb /
//                       recall_id against the hdf5 ground truth (--recall-ef=E: searchBatch with beam width E instead
//                       of search()); node ids are mapped back to train rows through the ids insert() returned.
//   --cand=sq4u  opt-in SQ4U candidate beam (setInsertSq4uCandidates; needs a build that has it) with beam width E
//   (default max_edges) Loads <idx_dir> (an index over train[0, idx.size())), inserts train[idx.size(), idx.size()+N)
//   and prints one RESULT line: points/s over the insert calls only, plus per-call latency percentiles (per insert() in
//   single mode, per batch in batch mode).
#include "arcflare/Index.hpp"
#include "hdf5_io.hpp"
#include "cli_common.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <exception>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <idx_dir> <hdf5> <batch|single> [--count=N] [--n-threads=T] [--batch-size=B]\n",
                argv[0]);
        return 1;
    }
    const std::string idx_dir = argv[1], h5 = argv[2], mode = argv[3];
    long count = -1;
    int n_threads = 1, batch_size = 50000, cand_ef = 0, search_threads = 0, warmup = 0;
    bool want_recall = false, search_hs = false;
    int recall_ef = 0;
    bool cand_sq4u = false;
    try {
        if (mode != "batch" && mode != "single") throw std::invalid_argument("mode must be batch or single");
        for (int i = 4; i < argc; ++i) {
            const std::string a = argv[i];
            if (a.rfind("--count=", 0) == 0)
                count = parse_int_arg(a.substr(8), "count");
            else if (a.rfind("--n-threads=", 0) == 0)
                n_threads = parse_int_arg(a.substr(12), "n-threads");
            else if (a.rfind("--batch-size=", 0) == 0)
                batch_size = parse_int_arg(a.substr(13), "batch-size");
            else if (a == "--cand=sq4u")
                cand_sq4u = true;
            else if (a == "--cand=route")
                cand_sq4u = false;
            else if (a.rfind("--cand-ef=", 0) == 0)
                cand_ef = parse_int_arg(a.substr(10), "cand-ef");
            else if (a.rfind("--search-threads=", 0) == 0)
                search_threads = parse_int_arg(a.substr(17), "search-threads");
            else if (a.rfind("--warmup=", 0) == 0)
                warmup = parse_int_arg(a.substr(9), "warmup");
            else if (a == "--recall")
                want_recall = true;
            else if (a == "--search-mode=hs")
                search_hs = true;
            else if (a == "--search-mode=default")
                search_hs = false;
            else if (a.rfind("--recall-ef=", 0) == 0) {
                want_recall = true;
                recall_ef = parse_int_arg(a.substr(12), "recall-ef");
            } else
                throw std::invalid_argument("unknown argument: " + a);
        }
        if (batch_size <= 0 || n_threads <= 0) throw std::invalid_argument("--batch-size/--n-threads must be > 0");

        H5FloatDataset train = h5_read_float(h5, "train");
        auto idx = ArcFlare::ArcFlareIndex::load(idx_dir + "/aqindex");
        idx.loadMultiTier(idx_dir);
        const int N0 = static_cast<int>(idx.size()), D = train.n_cols;
        if (idx.dim() != D || N0 > train.n_rows) throw std::runtime_error("index does not match the train split");
        std::vector<std::pair<uint32_t, int>> id2row; // (node id, train row) of every insert() in single mode
        int n_new = count < 0 ? train.n_rows - N0 : static_cast<int>(std::min<long>(count, train.n_rows - N0));
#ifndef BENCH_NO_SQ4U_CAND // set when building against a revision that predates setInsertSq4uCandidates
        if (cand_sq4u) idx.setInsertSq4uCandidates(true, cand_ef);
#else
        if (cand_sq4u) throw std::runtime_error("--cand=sq4u: not available in this build");
#endif
        if (warmup > 0 && mode == "single") {
            warmup = std::min(warmup, n_new);
            for (int i = 0; i < warmup; ++i)
                id2row.push_back({idx.insert(std::vector<float>(train.row(N0 + i), train.row(N0 + i) + D)), N0 + i});
            n_new -= warmup;
        } else
            warmup = 0;
        const int base_row = N0 + warmup;

        std::vector<double> lat;
        double total = 0.0, search_qps = 0.0, search_p99_us = 0.0;
        if (mode == "batch") {
            for (int b = 0; b < n_new;) {
                const int bn = std::min(batch_size, n_new - b);
                const double t = now_sec();
                idx.insertBatch(train.row(N0 + b), bn, n_threads);
                lat.push_back(now_sec() - t);
                total += lat.back();
                b += bn;
            }
        } else {
            H5FloatDataset test;
            if (search_threads > 0) test = h5_read_float(h5, "test");
            std::atomic<int> next{0};
            std::atomic<bool> done{false};
            std::vector<std::vector<double>> tlat(static_cast<size_t>(n_threads)),
                slat(static_cast<size_t>(search_threads));
            std::vector<std::vector<std::pair<uint32_t, int>>> tmap(static_cast<size_t>(n_threads));
            auto inserter = [&](int t) {
                std::vector<float> v(static_cast<size_t>(D));
                tlat[static_cast<size_t>(t)].reserve(static_cast<size_t>(n_new / n_threads + 16));
                for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n_new;) {
                    std::copy(train.row(base_row + i), train.row(base_row + i) + D, v.begin());
                    const double t0 = now_sec();
                    const uint32_t nid = idx.insert(v);
                    tlat[static_cast<size_t>(t)].push_back(now_sec() - t0);
                    if (want_recall) tmap[static_cast<size_t>(t)].push_back({nid, base_row + i});
                }
            };
            auto searcher = [&](int t) {
                std::vector<float> q(static_cast<size_t>(D));
                ArcFlare::SearchParameters sp;
                sp.k = 10;
                sp.ef = 48;
                sp.sq4u = true;
                sp.hnsw_seed = true;
                sp.pf2hop = true;
                sp.beam_mode = ArcFlare::BeamMode::SQ4U;
                for (int i = t * 7919; !done.load(std::memory_order_relaxed); ++i) {
                    const float* r = test.row(i % test.n_rows);
                    std::copy(r, r + D, q.begin());
                    const double t0 = now_sec();
                    auto res = search_hs ? idx.searchBatch({q}, sp, 1)[0] : idx.search(q, 10);
                    slat[static_cast<size_t>(t)].push_back(now_sec() - t0);
                    if (res.empty()) fprintf(stderr, "[warn] empty search result\n");
                }
            };
            const double t_start = now_sec();
            std::vector<std::thread> st, it;
            for (int t = 0; t < search_threads; ++t) st.emplace_back(searcher, t);
            for (int t = 1; t < n_threads; ++t) it.emplace_back(inserter, t);
            inserter(0);
            for (auto& th : it) th.join();
            total = now_sec() - t_start;
            done = true;
            for (auto& th : st) th.join();
            for (auto& v : tlat) lat.insert(lat.end(), v.begin(), v.end());
            for (auto& v : tmap) id2row.insert(id2row.end(), v.begin(), v.end());
            if (search_threads > 0) {
                std::vector<double> sl;
                for (auto& v : slat) sl.insert(sl.end(), v.begin(), v.end());
                std::sort(sl.begin(), sl.end());
                search_qps = static_cast<double>(sl.size()) / std::max(total, 1e-9);
                search_p99_us =
                    sl.empty()
                        ? 0.0
                        : sl[std::min(sl.size() - 1, static_cast<size_t>(0.99 * static_cast<double>(sl.size())))] * 1e6;
            }
        }
        std::sort(lat.begin(), lat.end());
        if (want_recall && mode == "single") {
            H5FloatDataset test = h5_read_float(h5, "test"), gtd = h5_read_float(h5, "distances");
            H5IntDataset gti = h5_read_int(h5, "neighbors");
            std::vector<int> id2r(idx.nodeCount(), -1);
            for (int i = 0; i < N0; ++i) id2r[static_cast<size_t>(i)] = i;
            for (const auto& pr : id2row)
                if (pr.first < id2r.size()) id2r[pr.first] = pr.second;
            const int nq = std::min(test.n_rows, 10000);
            std::vector<std::vector<int>> res(static_cast<size_t>(nq));
            std::vector<float> q(static_cast<size_t>(D));
            for (int qi = 0; qi < nq; ++qi) {
                std::copy(test.row(qi), test.row(qi) + D, q.begin());
                std::vector<ArcFlare::SearchResult> out;
                if (recall_ef > 0) {
                    ArcFlare::SearchParameters sp;
                    sp.k = 10;
                    sp.ef = recall_ef;
                    out = idx.searchBatch({q}, sp, 1)[0];
                } else
                    out = idx.search(q, 10);
                for (const auto& r : out) res[static_cast<size_t>(qi)].push_back(r.id < id2r.size() ? id2r[r.id] : -1);
            }
            gtd.n_rows = std::min(gtd.n_rows, nq);
            gti.n_rows = std::min(gti.n_rows, nq);
            printf("RECALL nodes=%zu recall_annb=%.5f recall_id=%.5f\n", idx.nodeCount(),
                   compute_recall_annb(train, test, gtd, res, 10, h5_is_angular(h5)), compute_recall_k(gti, res, 10));
        }
        auto pct = [&](double p) {
            return lat.empty()
                       ? 0.0
                       : lat[std::min(lat.size() - 1, static_cast<size_t>(p * static_cast<double>(lat.size())))];
        };
        printf("RESULT idx=%s mode=%s inserted=%d insert_s=%.3f points_per_s=%.1f call_p50_us=%.1f call_p99_us=%.1f "
               "call_max_us=%.1f threads=%d search_threads=%d search_qps=%.1f search_p99_us=%.1f\n",
               idx_dir.c_str(), mode.c_str(), n_new, total, n_new / std::max(total, 1e-9), pct(0.5) * 1e6,
               pct(0.99) * 1e6, (lat.empty() ? 0.0 : lat.back()) * 1e6, n_threads, search_threads, search_qps,
               search_p99_us);
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] bench_insert: %s\n", e.what());
        return 1;
    }
    return 0;
}
