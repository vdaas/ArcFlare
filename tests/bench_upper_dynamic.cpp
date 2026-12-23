// tests/bench_upper_dynamic.cpp
// D7 measurement driver (not a ctest): grow an index built on the first part of the ANN-Benchmarks train split by
// inserting the remaining rows, with the upper layer handled one of three ways, then optionally save the result so
// `arcflare bench` can compare recall/QPS.
//
// Usage: bench_upper_dynamic <idx_dir> <hdf5> <batch|single|remove> [--count=N] [--n-threads=T] [--batch-size=B]
//                            [--upper=keep|native] [--rebuild-upper] [--consolidate] [--save=<out_dir>]
//                            [--remove=K] [--remove-upper=U] [--cand=sq4u|route] [--cand-ef=E]
//   remove mode: remove K random ids and U random upper-layer ids (seed 1), timing every remove() call; prints
//   RESULT_REMOVE with p50/p99/max per class (any id / upper node) and the cost of removing the entry.
//   <idx_dir>  index over train[0, idx.size()); its mt_hnsw_upper.bin is a graft (stale: never maintained) or a native
//   hierarchy
//   --upper=native   build the native upper layers over the loaded index first (replaces the sidecar's hierarchy)
//   --rebuild-upper  call buildNativeUpper() again after the inserts ("native-rebuilt")
//   --consolidate    call rebuild() after the inserts (folds overflow backlinks into the CSR and rebuilds the RoutingPQ
//   blocks,
//                    which the hnsw_seed batch beam needs on a saved, grown index); applied before --rebuild-upper
//   --cand=sq4u      opt-in SQ4U insert-candidate beam (setInsertSq4uCandidates), beam width --cand-ef=E (default
//   max_edges)
//   --count=N        insert only train[idx.size(), idx.size()+N) (default: all remaining rows)
// Prints one `RESULT` line: inserted points, seconds spent in insert calls, points/s, upper-node counts.
#include "arcflare/Index.hpp"
#include "hdf5_io.hpp"
#include "cli_common.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <random>
#include <vector>
#include <string>

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr,
                "Usage: %s <idx_dir> <hdf5> <batch|single> [--count=N] [--n-threads=T] [--batch-size=B]"
                " [--upper=keep|native] [--rebuild-upper] [--save=<out_dir>]\n",
                argv[0]);
        return 1;
    }
    const std::string idx_dir = argv[1], h5 = argv[2], mode = argv[3];
    long count = -1;
    int n_threads = 1, batch_size = 50000;
    bool native_first = false, rebuild_after = false, consolidate = false;
    long n_remove = 0, n_remove_upper = 0;
    bool cand_sq4u = false;
    int cand_ef = 0;
    std::string save_dir;
    try {
        if (mode != "batch" && mode != "single" && mode != "remove")
            throw std::invalid_argument("mode must be batch, single or remove");
        for (int i = 4; i < argc; ++i) {
            const std::string a = argv[i];
            if (a.rfind("--count=", 0) == 0)
                count = parse_int_arg(a.substr(8), "count");
            else if (a.rfind("--n-threads=", 0) == 0)
                n_threads = parse_int_arg(a.substr(12), "n-threads");
            else if (a.rfind("--batch-size=", 0) == 0)
                batch_size = parse_int_arg(a.substr(13), "batch-size");
            else if (a == "--upper=native")
                native_first = true;
            else if (a == "--upper=keep")
                native_first = false;
            else if (a == "--rebuild-upper")
                rebuild_after = true;
            else if (a == "--consolidate")
                consolidate = true;
            else if (a.rfind("--remove=", 0) == 0)
                n_remove = parse_int_arg(a.substr(9), "remove");
            else if (a.rfind("--remove-upper=", 0) == 0)
                n_remove_upper = parse_int_arg(a.substr(15), "remove-upper");
            else if (a.rfind("--save=", 0) == 0)
                save_dir = a.substr(7);
            else if (a == "--cand=sq4u")
                cand_sq4u = true;
            else if (a == "--cand=route")
                cand_sq4u = false;
            else if (a.rfind("--cand-ef=", 0) == 0)
                cand_ef = parse_int_arg(a.substr(10), "cand-ef");
            else
                throw std::invalid_argument("unknown argument: " + a);
        }
        if (batch_size <= 0 || n_threads <= 0) throw std::invalid_argument("--batch-size/--n-threads must be > 0");

        H5FloatDataset train = h5_read_float(h5, "train");
        auto idx = ArcFlare::ArcFlareIndex::load(idx_dir + "/aqindex");
        idx.loadMultiTier(idx_dir);
        const int N0 = static_cast<int>(idx.size()), D = train.n_cols;
        if (idx.dim() != D || N0 > train.n_rows) throw std::runtime_error("index does not match the train split");
        if (native_first) {
            const double t = now_sec();
            const size_t n_up = idx.buildNativeUpper();
            fprintf(stderr, "[bench_upper_dynamic] buildNativeUpper %.2fs upper_nodes=%zu\n", now_sec() - t, n_up);
        }
        const bool maintained = idx.hasHnswUpper() && idx.hnswUpper().native;
        const uint32_t up_before = idx.hasHnswUpper() ? idx.hnswUpper().n_nodes : 0;
        const int n_new = (mode == "remove") ? 0
                          : count < 0        ? train.n_rows - N0
                                             : static_cast<int>(std::min<long>(count, train.n_rows - N0));

        if (cand_sq4u) idx.setInsertSq4uCandidates(true, cand_ef);
        double t_ins = 0.0;
        if (mode == "remove") {
            std::mt19937 rng(1);
            std::vector<double> any, up, ent;
            auto pct = [](std::vector<double> v, double p) {
                if (v.empty()) return 0.0;
                std::sort(v.begin(), v.end());
                return v[std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size())))] * 1e6;
            };
            std::vector<char> gone(static_cast<size_t>(N0), 0);
            auto timed_remove = [&](uint32_t id, std::vector<double>& into) {
                const double t = now_sec();
                idx.remove(id);
                into.push_back(now_sec() - t);
                gone[id] = 1;
            };
            if (idx.hasHnswUpper() && n_remove_upper > 0) {
                const ArcFlare::HnswUpper& u = idx.hnswUpper();
                std::vector<uint32_t> ups;
                for (uint32_t id = 0; id < static_cast<uint32_t>(N0); ++id)
                    if (u.off.size() > id && u.off[id] != ArcFlare::HnswUpper::kNone) ups.push_back(id);
                std::shuffle(ups.begin(), ups.end(), rng);
                const uint32_t entry = u.entry;
                for (long i = 0, k = 0; i < static_cast<long>(ups.size()) && k < n_remove_upper; ++i)
                    if (ups[static_cast<size_t>(i)] != entry && !gone[ups[static_cast<size_t>(i)]]) {
                        timed_remove(ups[static_cast<size_t>(i)], up);
                        ++k;
                    }
                if (!gone[entry]) timed_remove(entry, ent);
            }
            std::uniform_int_distribution<uint32_t> pick(0, static_cast<uint32_t>(N0) - 1);
            for (long k = 0; k < n_remove;) {
                const uint32_t id = pick(rng);
                if (gone[id]) continue;
                timed_remove(id, any);
                ++k;
            }
            printf(
                "RESULT_REMOVE idx=%s maintained=%d any_n=%zu any_p50_us=%.1f any_p99_us=%.1f any_max_us=%.1f "
                "upper_n=%zu upper_p50_us=%.1f upper_p99_us=%.1f upper_max_us=%.1f entry_us=%.1f upper_nodes_left=%u\n",
                idx_dir.c_str(), maintained ? 1 : 0, any.size(), pct(any, 0.5), pct(any, 0.99), pct(any, 1.0),
                up.size(), pct(up, 0.5), pct(up, 0.99), pct(up, 1.0), pct(ent, 0.5),
                idx.hasHnswUpper() ? idx.hnswUpper().n_nodes : 0u);
        } else if (mode == "batch") {
            for (int b = 0; b < n_new;) {
                const int bn = std::min(batch_size, n_new - b);
                const double t = now_sec();
                idx.insertBatch(train.row(N0 + b), bn, n_threads);
                t_ins += now_sec() - t;
                b += bn;
            }
        } else {
            std::vector<float> v(static_cast<size_t>(D));
            for (int i = 0; i < n_new; ++i) {
                std::copy(train.row(N0 + i), train.row(N0 + i) + D, v.begin());
                const double t = now_sec();
                idx.insert(v);
                t_ins += now_sec() - t;
            }
        }
        const uint32_t up_after = idx.hasHnswUpper() ? idx.hnswUpper().n_nodes : 0;
        if (consolidate) {
            const double t = now_sec();
            idx.rebuild();
            fprintf(stderr, "[bench_upper_dynamic] rebuild() %.2fs\n", now_sec() - t);
        }
        if (rebuild_after) {
            const double t = now_sec();
            const size_t n_up = idx.buildNativeUpper();
            fprintf(stderr, "[bench_upper_dynamic] rebuild buildNativeUpper %.2fs upper_nodes=%zu\n", now_sec() - t,
                    n_up);
        }
        if (mode != "remove")
            printf("RESULT idx=%s mode=%s maintained=%d inserted=%d insert_s=%.3f points_per_s=%.1f "
                   "upper_nodes_before=%u upper_nodes_after_insert=%u\n",
                   idx_dir.c_str(), mode.c_str(), maintained ? 1 : 0, n_new, t_ins, n_new / std::max(t_ins, 1e-9),
                   up_before, up_after);
        if (!save_dir.empty()) {
            save_index_dir(idx, save_dir);
            fprintf(stderr, "[bench_upper_dynamic] saved %s (N=%zu)\n", save_dir.c_str(), idx.size());
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] bench_upper_dynamic: %s\n", e.what());
        return 1;
    }
    return 0;
}
