#pragma once
// cmd/sub_bench.hpp — arcflare bench subcommand
#include "cli_common.hpp"
#include "hdf5_io.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/Index.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif

inline int run_bench(int argc, char** argv) {
    // Parse `--key=val` flags up front so positional parsing below sees only positional slots.
    //   --cap-members=N        cap members scored per probed cluster during seeding
    //   --hnsw-seed=1          seed beam from HNSW upper layers (needs mt_hnsw_upper.bin)
    //   --pf2hop=1             hop-end prefetch when hnsw_seed is active
    //   --sq4u=1               enable SQ4U store ranking for beam + upper layers
    //   --perdim-sq8=1         enable per-dim SQ8 VNNI beam on angular FP16 indices
    //   --rabitq=1|4           build opt-in RaBitQ (1-bit or 4-bit) and run BeamMode::RaBitQ
    //   --rerank-factor=N      SearchParameters::rerank_factor
    //   --rerank-n=N           SearchParameters::rerank_n (explicit fp16 rerank pool size)
    //   --rpq-raw=1 / --rpq-res=1 / --retrain-k=N / --save-dir=DIR
    //   --contend=N            1T pinned run + N pinned background threads (forces n_threads=1)
    //   --batch=0/1            override batch search selection
    int cli_cap_members = 0, cli_hnsw_seed = 0, cli_pf2hop = 0, cli_sq4u = 0, cli_perdim_sq8 = 0, cli_rabitq = 0,
        cli_rerank_factor = 0, cli_rerank_n = 0, cli_rpq_raw = 0, cli_rpq_res = 0, cli_retrain_k = 0, contend = 0,
        cli_batch = -1;
    std::string cli_save_dir;
    {
        bool arg_err = false;
        auto parse_str_flag = [&](const std::string& a, const char* key, std::string& out) -> bool {
            if (a.rfind(key, 0) != 0) return false;
            const std::string eqk = std::string(key) + "=";
            if (a.rfind(eqk, 0) != 0) {
                fprintf(stderr, "[error] %s requires a value: use %s=VALUE\n", key, key);
                arg_err = true;
                return true;
            }
            out = a.substr(eqk.size());
            if (out.empty()) {
                fprintf(stderr, "[error] %s= needs a non-empty string\n", key);
                arg_err = true;
            }
            return true;
        };
        // Parse a `--key=<int>` flag. Any arg that *starts* with `--key` is claimed by this
        // flag (so `--key`, `--key=`, `--keyfoo` can't silently fall through to a positional
        // std::stoi/stof slot and crash). Missing/empty/non-integer values are hard errors.
        auto parse_int_flag = [&](const std::string& a, const char* key, int& out, bool warn_zero = false) -> bool {
            if (a.rfind(key, 0) != 0) return false; // not this flag
            const std::string eqk = std::string(key) + "=";
            if (a.rfind(eqk, 0) != 0) { // "--key" / "--keyfoo" — no "=VALUE"
                fprintf(stderr, "[error] %s requires a value: use %s=N\n", key, key);
                arg_err = true;
                return true;
            }
            const std::string v = a.substr(eqk.size());
            if (v.empty()) {
                fprintf(stderr, "[error] %s= needs a non-empty integer\n", key);
                arg_err = true;
                return true;
            }
            try {
                out = parse_int_arg(v, key);
            } catch (...) {
                fprintf(stderr, "[error] %s: invalid integer '%s'\n", key, v.c_str());
                arg_err = true;
                return true;
            }
            if (warn_zero && out == 0) fprintf(stderr, "[warn] %s=0 is a no-op (0 = fall through to default)\n", key);
            return true;
        };
        int w = 1;
        for (int r = 1; r < argc; ++r) {
            const std::string a = argv[r];
            if (parse_int_flag(a, "--cap-members", cli_cap_members, true))
                continue;
            else if (parse_int_flag(a, "--hnsw-seed", cli_hnsw_seed))
                continue;
            else if (parse_int_flag(a, "--pf2hop", cli_pf2hop))
                continue;
            else if (parse_int_flag(a, "--sq4u", cli_sq4u))
                continue;
            else if (parse_int_flag(a, "--perdim-sq8", cli_perdim_sq8))
                continue;
            else if (parse_int_flag(a, "--rabitq", cli_rabitq))
                continue;
            else if (parse_int_flag(a, "--rerank-factor", cli_rerank_factor, true))
                continue;
            else if (parse_int_flag(a, "--rerank-n", cli_rerank_n, true))
                continue;
            else if (parse_int_flag(a, "--rpq-raw", cli_rpq_raw))
                continue;
            else if (parse_int_flag(a, "--rpq-res", cli_rpq_res))
                continue;
            else if (parse_int_flag(a, "--retrain-k", cli_retrain_k, true))
                continue;
            else if (parse_str_flag(a, "--save-dir", cli_save_dir))
                continue;
            else if (parse_int_flag(a, "--contend", contend))
                continue;
            else if (parse_int_flag(a, "--batch", cli_batch))
                continue;
            argv[w++] = argv[r];
        }
        argc = w;
        if (arg_err) return 1;
    }

    if (argc < 3) {
        fprintf(stderr,
                "Usage: %s <idx_dir> <hdf5_path>"
                " [k=10] [n_probe=16] [ef=60] [n_cluster_seeds=128]"
                " [presort_seed_mult=0] [n_threads=4] [beam_mode=auto]"
                " [adaptive_probe_ratio=0.0] [scan_reorder=-1]"
                " [rpq_m_retrain=0] [avq_threshold=-1] [term_eps=-1.0]\n",
                argv[0]);
        return 1;
    }

    const char* idx_dir = argv[1];
    const char* hdf5_path = argv[2];
    int k = 10;
    int n_probe = 16;
    int ef = 60;
    int n_cluster_seeds = 128;
    int presort_seed_mult = 0;
    int n_threads = 4;
    std::string beam_mode_str = (argc > 9) ? argv[9] : "auto";
    float adaptive_probe_ratio = 0.0f;
    int scan_reorder = -1;
    int rpq_m_retrain = 0;
    // avq arg: <=-1 -> NaN (min-L2 baseline); >0 -> ScaNN AVQ score threshold T.
    float avq_arg = -1.0f;
    float term_eps = -1.0f;
    try {
        if (argc > 3) k = parse_int_arg(argv[3], "k");
        if (argc > 4) n_probe = parse_int_arg(argv[4], "n_probe");
        if (argc > 5) ef = parse_int_arg(argv[5], "ef");
        if (argc > 6) n_cluster_seeds = parse_int_arg(argv[6], "n_cluster_seeds");
        if (argc > 7) presort_seed_mult = parse_int_arg(argv[7], "presort_seed_mult");
        if (argc > 8) n_threads = parse_int_arg(argv[8], "n_threads");
        if (argc > 10) adaptive_probe_ratio = parse_float_arg(argv[10], "adaptive_probe_ratio");
        if (argc > 11) scan_reorder = parse_int_arg(argv[11], "scan_reorder");
        if (argc > 12) rpq_m_retrain = parse_int_arg(argv[12], "rpq_m_retrain");
        if (argc > 13) avq_arg = parse_float_arg(argv[13], "avq_threshold");
        if (argc > 14) term_eps = parse_float_arg(argv[14], "term_eps");
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] invalid argument: %s\n", e.what());
        return 1;
    }
    if (k <= 0) {
        fprintf(stderr, "[Error] k must be > 0\n");
        return 1;
    }
    if (n_threads <= 0) n_threads = 1;

    // Contention mode: measured thread on the first allowed core, N background threads on the
    // next N allowed cores (honors an outer taskset/cgroup mask).
    std::vector<int> cont_cores;
    if (contend < 0) {
        fprintf(stderr, "[error] --contend must be >= 0\n");
        return 1;
    }
    if (contend > 0) {
#ifdef __linux__
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
            perror("sched_getaffinity");
            return 1;
        }
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &allowed)) cont_cores.push_back(c);
        if ((int)cont_cores.size() < contend + 1) {
            fprintf(stderr, "[error] --contend=%d needs %d allowed cores, have %zu\n", contend, contend + 1,
                    cont_cores.size());
            return 1;
        }
#else
        fprintf(stderr, "[error] --contend is only supported on Linux\n");
        return 1;
#endif
        if (n_threads != 1) fprintf(stderr, "[warn] --contend forces n_threads=1 (was %d)\n", n_threads);
        n_threads = 1;
    }

    fprintf(stderr, "[Load] ArcFlareIndex from: %s\n", idx_dir);
    ArcFlare::ArcFlareIndex idx = ArcFlare::ArcFlareIndex::load(std::string(idx_dir) + "/aqindex");
    const bool lazy_rpq = (cli_hnsw_seed > 0 && scan_reorder <= 0 && cli_rpq_raw == 0 && cli_rpq_res == 0 &&
                           rpq_m_retrain <= 0 && cli_save_dir.empty());
    idx.loadMultiTier(idx_dir, lazy_rpq);
    if (lazy_rpq) idx.releaseRedundantRawFp16();

    if (cli_retrain_k > 0) {
        fprintf(stderr, "[RetrainK] retrainKMeans(k=%d) ...\n", cli_retrain_k);
        idx.retrainKMeans(cli_retrain_k);
    }
    if (rpq_m_retrain > 0 || cli_rpq_raw > 0 || cli_rpq_res > 0) {
        const float avq_thr = (avq_arg > 0.0f) ? avq_arg : std::numeric_limits<float>::quiet_NaN();
        const bool use_raw = (cli_rpq_raw != 0) || (cli_rpq_res != 0);
        const bool use_res = (cli_rpq_res != 0);
        fprintf(stderr, "[Retrain] rebuildRoutingPQ(m=%d, avq_threshold=%s%.3f, raw=%d, res=%d) ...\n", rpq_m_retrain,
                (avq_arg > 0.0f ? "T=" : "NaN "), avq_arg > 0.0f ? avq_arg : 0.0f, use_raw ? 1 : 0, use_res ? 1 : 0);
        idx.rebuildRoutingPQ(rpq_m_retrain, avq_thr, use_raw, use_res);
    }
    if (!cli_save_dir.empty()) {
        save_index_dir(idx, cli_save_dir);
        fprintf(stderr, "[Save] saved retrained index to %s\n", cli_save_dir.c_str());
    }

    ArcFlare::SearchParameters params;
    params.k = k;
    if (n_probe > 0) params.n_probe = n_probe;
    if (ef > 0) params.ef = ef;
    if (n_cluster_seeds > 0) params.n_cluster_seeds = n_cluster_seeds;
    params.presort_seed_mult = presort_seed_mult;
    params.term_eps = term_eps;
    if (cli_rerank_factor != 0) params.rerank_factor = cli_rerank_factor;
    if (cli_rerank_n != 0) params.rerank_n = cli_rerank_n;
    params.beam_mode = parse_beam_mode(beam_mode_str);
    if (cli_cap_members > 0) {
        params.cap_cluster_members = cli_cap_members;
        fprintf(stderr, "[Seed] cap_cluster_members=%d\n", cli_cap_members);
    }
    if (cli_hnsw_seed > 0) {
        params.hnsw_seed = true;
        fprintf(stderr, "[Seed] hnsw_seed=1 (upper-layer descent seeding)\n");
    }
    if (cli_pf2hop > 0) {
        params.pf2hop = true;
        fprintf(stderr, "[Pf2hop] pf2hop=1 (acts only with hnsw_seed active)\n");
    }
    if (cli_sq4u > 0) {
        params.sq4u = true;
        fprintf(stderr, "[Sq4u] sq4u=1 (acts only with hnsw_seed active + mt_sq4u.bin; kernel isa=%s)\n",
                ArcFlare::sq4u::kernel_isa());
    }
    if (cli_perdim_sq8 > 0)
        params.perdim_sq8 = true;
    else if (cli_perdim_sq8 < 0)
        params.perdim_sq8 = false;
    if (cli_rabitq == 1 || cli_rabitq == 4) {
        idx.buildRaBitQ(cli_rabitq);
        idx.enableErrorBoundPruning(true);
        params.beam_mode = ArcFlare::BeamMode::RaBitQ;
        fprintf(stderr, "[RaBitQ] built %d-bit RaBitQ store + error-bound pruning\n", cli_rabitq);
    } else if (cli_rabitq != 0) {
        fprintf(stderr, "[error] --rabitq must be 1 or 4 (got %d)\n", cli_rabitq);
        return 1;
    }
    if (adaptive_probe_ratio > 0.0f) params.adaptive_probe_ratio = adaptive_probe_ratio;
    params.scan_reorder = scan_reorder;

    const int D_eff = idx.dEff();

    fprintf(stderr, "[Load] HDF5 from: %s\n", hdf5_path);
    H5FloatDataset test_ds = h5_read_float(hdf5_path, "test");
    H5IntDataset gt_ds = h5_read_int(hdf5_path, "neighbors");
    H5FloatDataset gt_dist = h5_read_float(hdf5_path, "distances");
    const int nq = test_ds.n_rows;
    const int D = test_ds.n_cols;
    if (nq <= 0 || D <= 0) throw std::runtime_error("bench: empty test dataset");
    if (gt_ds.n_rows != nq || gt_dist.n_rows != nq)
        throw std::runtime_error("bench: ground-truth row count mismatch with test dataset");
    fprintf(stderr,
            "  nq=%d  D=%d  D_eff=%d  k=%d  n_probe=%d  ef=%d"
            "  ncs=%d  psm=%d  teps=%.2f  beam=%s"
            "  apr=%.2f  scan_reorder=%d  threads=%d\n",
            nq, D, D_eff, k, n_probe, ef, n_cluster_seeds, presort_seed_mult, term_eps, beam_mode_str.c_str(),
            adaptive_probe_ratio, scan_reorder, n_threads);

    const int D_copy = std::min(D, D_eff);
    std::vector<std::vector<float>> queries(nq, std::vector<float>(D_eff, 0.f));
    for (int qi = 0; qi < nq; ++qi) {
        const float* src = test_ds.data.data() + (size_t)qi * D;
        std::copy(src, src + D_copy, queries[qi].begin());
    }

    const bool use_batch = (cli_batch > 0) || (cli_batch < 0 && n_threads > 1 && contend == 0);

    // Dispatcher check: with --sq4u=1 the sq4u path must actually run. Counted on a fresh
    // context over the first queries; a zero here means the run fell back off SQ4U.
    if (!use_batch && params.sq4u) {
        ArcFlare::SearchContext probe;
        uint64_t ev = 0, evb = 0;
        const int np = std::min(100, nq);
        for (int qi = 0; qi < np; ++qi) {
            idx.search(queries[qi], params, probe);
            ev += probe.stats.sq4u_evals;
            evb += probe.stats.sq4u_beam_evals;
        }
        fprintf(stderr, "[Sq4u] probe: sq4u_evals=%llu sq4u_beam_evals=%llu over %d queries  has_store=%d  isa=%s%s\n",
                (unsigned long long)ev, (unsigned long long)evb, np, (int)idx.hasSQ4U(), ArcFlare::sq4u::kernel_isa(),
                evb == 0 ? "  *** BEAM PATH NOT TAKEN: discard this run ***" : "");
    }

    const int WARMUP = std::min(200, nq);
    if (!use_batch) {
        ArcFlare::SearchContext warm_ctx;
        for (int qi = 0; qi < WARMUP; ++qi) idx.search(queries[qi % nq], params, warm_ctx);
    }

    std::vector<std::vector<int>> results(nq);
    std::vector<double> latencies(nq, 0.0);
    std::atomic<int> next_qi{0};
    std::vector<std::thread> threads;
    threads.reserve(n_threads);

    std::atomic<bool> stop_bg{false};
    std::vector<std::thread> bg;
    for (int b = 0; b < contend; ++b) {
        bg.emplace_back([&, b]() {
            pin_to_core(cont_cores[1 + b]);
            ArcFlare::SearchContext ctx;
            // Stagger start offsets so background threads don't run in lock-step.
            for (size_t i = (size_t)b * nq / contend; !stop_bg.load(std::memory_order_relaxed); ++i)
                idx.search(queries[i % nq], params, ctx);
        });
    }
    if (contend > 0) // let the background load reach steady state before measuring
        std::this_thread::sleep_for(std::chrono::milliseconds(500));

    double elapsed_s = 0.0;
    if (use_batch) {
        std::vector<float> flat_queries(static_cast<size_t>(nq) * D_copy);
        for (int qi = 0; qi < nq; ++qi)
            std::memcpy(flat_queries.data() + static_cast<size_t>(qi) * D_copy, queries[qi].data(),
                        static_cast<size_t>(D_copy) * sizeof(float));
        std::vector<uint32_t> flat_ids(static_cast<size_t>(nq) * k);
        std::vector<float> flat_dists(static_cast<size_t>(nq) * k);
        const int nwarm = std::min(512, nq);
        std::vector<uint32_t> warm_ids(static_cast<size_t>(nwarm) * k);
        std::vector<float> warm_dists(static_cast<size_t>(nwarm) * k);
        idx.searchBatchFlat(flat_queries.data(), nwarm, D_copy, params, n_threads, warm_ids.data(), warm_dists.data());
        const double t_start = now_us();
        idx.searchBatchFlat(flat_queries.data(), nq, D_copy, params, n_threads, flat_ids.data(), flat_dists.data());
        elapsed_s = (now_us() - t_start) / 1e6;
        const double avg_us = (elapsed_s * 1e6) / std::max(1, nq);
        for (int qi = 0; qi < nq; ++qi) {
            latencies[qi] = avg_us;
            results[qi].reserve(k);
            for (int i = 0; i < k; ++i) {
                const uint32_t id = flat_ids[static_cast<size_t>(qi) * k + i];
                if (id == UINT32_MAX) break;
                results[qi].push_back(static_cast<int>(id));
            }
        }
    } else {
        const double t_start = now_us();
        for (int t = 0; t < n_threads; ++t) {
            threads.emplace_back([&]() {
                if (contend > 0) pin_to_core(cont_cores[0]);
                ArcFlare::SearchContext ctx;
                for (;;) {
                    int qi = next_qi.fetch_add(1, std::memory_order_relaxed);
                    if (qi >= nq) break;
                    const double t0 = now_us();
                    auto sr = idx.search(queries[qi], params, ctx);
                    const double t1 = now_us();
                    latencies[qi] = t1 - t0;
                    results[qi].resize(sr.size());
                    for (int i = 0; i < (int)sr.size(); ++i) results[qi][i] = (int)sr[i].id;
                }
            });
        }
        for (auto& th : threads) th.join();
        elapsed_s = (now_us() - t_start) / 1e6;
    }
    stop_bg.store(true, std::memory_order_relaxed);
    for (auto& th : bg) th.join();

    const double qps = nq / elapsed_s;
    const double recall = compute_recall_k(gt_ds, results, k);
    // ann-benchmarks-compatible recall (distance threshold). Loaded after timing: train is large.
    H5FloatDataset train_ds = h5_read_float(hdf5_path, "train");
    const double recall_annb = compute_recall_annb(train_ds, test_ds, gt_dist, results, k, h5_is_angular(hdf5_path));
    std::vector<double> lats = latencies;
    std::sort(lats.begin(), lats.end());
    const double p50 = (nq > 0 && !lats.empty()) ? lats[(size_t)(nq * 0.50)] : 0.0;
    const double p99 = (nq > 0 && !lats.empty()) ? lats[(size_t)(nq * 0.99)] : 0.0;

    printf("=== ANN-Benchmarks Result ===\n");
    printf("Index   : %s\n", idx_dir);
    printf("Dataset : %s  nq=%d  D=%d  D_eff=%d\n", hdf5_path, nq, D, D_eff);
    printf("Config  : k=%d  n_probe=%d  ef=%d  ncs=%d  psm=%d  teps=%.2f  threads=%d\n", k, n_probe, ef,
           n_cluster_seeds, presort_seed_mult, term_eps, n_threads);
    if (contend > 0) printf("Contend : contend=%d  measured_core=%d\n", contend, cont_cores[0]);
    printf("recall@%d  = %.4f%s\n", k, recall, recall >= 0.99 ? "  *** >=0.99 ***" : "");
    printf("agg_QPS   = %.0f\n", qps);
    if (use_batch) {
        printf("elapsed_s = %.6f  avg_us/query = %.1f\n", elapsed_s, (elapsed_s * 1e6) / std::max(1, nq));
    } else {
        printf("P50(us)   = %.1f\n", p50);
        printf("P99(us)   = %.1f\n", p99);
    }
    printf("recall_id = %.4f  recall_annb = %.4f\n", recall, recall_annb);

    // AF_DUMP_IDS=PATH: write every query's result ids (int32, k per query, -1 padded) so two
    // builds can be compared bit-for-bit with cmp. Off by default.
    if (const char* dump_path = getenv("AF_DUMP_IDS")) {
        FILE* f = fopen(dump_path, "wb");
        if (!f) {
            fprintf(stderr, "[error] AF_DUMP_IDS: cannot open %s\n", dump_path);
            return 1;
        }
        for (int qi = 0; qi < nq; ++qi)
            for (int i = 0; i < k; ++i) {
                const int32_t id = (i < (int)results[qi].size()) ? (int32_t)results[qi][i] : -1;
                if (fwrite(&id, sizeof id, 1, f) != 1) {
                    fprintf(stderr, "[error] AF_DUMP_IDS: write failed\n");
                    fclose(f);
                    return 1;
                }
            }
        if (fclose(f) != 0) {
            fprintf(stderr, "[error] AF_DUMP_IDS: close failed\n");
            return 1;
        }
    }

    return (recall >= 0.99) ? 0 : 1;
}
