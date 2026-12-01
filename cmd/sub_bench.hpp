#pragma once
// cmd/sub_bench.hpp — arcflare bench subcommand
#include "common.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/Index.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>
#include <thread>
#include <vector>
#include <pthread.h>
#include <sched.h>

inline int run_bench(int argc, char** argv) {
    // Round-5C: pull `--` flags out of argv up front so the positional parsing below is
    // untouched (a flag mid-list must never reach a std::stoi/stof slot). Flags:
    //   --tune                 auto-calibrate SW-prefetch depths before the measured run
    //   --beam-pfah=N          force fp16 beam node-ahead (per-query param, isolates po)
    //   --seed-pfah=N          force seeding fp16-rescore node-ahead
    //   --beam-pl=N            force fp16 beam cachelines/vec prefetched (0=full)
    //   --sq4-pfah=N           force SQ4 beam prefetch-ahead depth (per-query param)
    //   --hnsw-seed=1          B1: seed the SQ4 beam from the HNSW upper layers (index needs mt_hnsw_upper.bin)
    //   --rerank-factor=N      D6/B3 step0: SearchParameters::rerank_factor (int; <0 = no fp16 rerank, approx
    //                          distances returned; 0 = default/no-op)
    //   --rerank-n=N           D6/B3 step0: SearchParameters::rerank_n (explicit fp16 rerank pool size; only
    //                          effective with AF_IMPLICIT_RERANK=0 on the batch path; 0 = default/no-op)
    //   --contend=N            1T pinned measured run + N pinned background threads running the
    //                          same search workload on other cores (emulates ann-benchmarks
    //                          --parallelism); forces n_threads=1. Absent = unchanged behavior.
    // The per-query overrides go through the SAME af_resolve_pfah path as the tuner, so
    // (b) forced-depth A/B on one binary cleanly isolates the prefetch-depth effect.
    bool do_tune = false;
    int  cli_beam_pfah = 0, cli_seed_pfah = 0, cli_beam_pl = 0, cli_sq4_pfah = 0, cli_cap_members = 0, cli_hnsw_seed = 0, cli_pf2hop = 0, cli_sq4u = 0, cli_perdim_sq8 = 0, cli_rerank_factor = 0, cli_rerank_n = 0, cli_rpq_raw = 0, cli_rpq_res = 0, cli_retrain_k = 0, cli_soar_on = 0, contend = 0, cli_batch = -1;
    std::string cli_save_dir;
    {
        bool arg_err = false;
        auto parse_str_flag = [&](const std::string& a, const char* key, std::string& out) -> bool {
            if (a.rfind(key, 0) != 0) return false;
            const std::string eqk = std::string(key) + "=";
            if (a.rfind(eqk, 0) != 0) {
                fprintf(stderr, "[error] %s requires a value: use %s=VALUE\n", key, key);
                arg_err = true; return true;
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
        auto parse_int_flag = [&](const std::string& a, const char* key, int& out) -> bool {
            if (a.rfind(key, 0) != 0) return false;       // not this flag
            const std::string eqk = std::string(key) + "=";
            if (a.rfind(eqk, 0) != 0) {                   // "--key" / "--keyfoo" — no "=VALUE"
                fprintf(stderr, "[error] %s requires a value: use %s=N\n", key, key);
                arg_err = true; return true;
            }
            const std::string v = a.substr(eqk.size());
            if (v.empty()) {
                fprintf(stderr, "[error] %s= needs a non-empty integer\n", key);
                arg_err = true; return true;
            }
            try { out = std::stoi(v); }
            catch (...) {
                fprintf(stderr, "[error] %s: invalid integer '%s'\n", key, v.c_str());
                arg_err = true; return true;
            }
            if (out == 0)
                fprintf(stderr, "[warn] %s=0 is a no-op (0 = fall through to default depth)\n", key);
            return true;
        };
        int w = 1;
        for (int r = 1; r < argc; ++r) {
            const std::string a = argv[r];
            if      (a == "--tune")                              { do_tune = true; continue; }
            else if (parse_int_flag(a, "--beam-pfah", cli_beam_pfah)) continue;
            else if (parse_int_flag(a, "--seed-pfah", cli_seed_pfah)) continue;
            else if (parse_int_flag(a, "--beam-pl",   cli_beam_pl))   continue;
            else if (parse_int_flag(a, "--sq4-pfah",  cli_sq4_pfah))  continue;
            else if (parse_int_flag(a, "--cap-members", cli_cap_members)) continue;
            else if (parse_int_flag(a, "--hnsw-seed", cli_hnsw_seed)) continue;
            else if (parse_int_flag(a, "--pf2hop", cli_pf2hop)) continue;
            else if (parse_int_flag(a, "--sq4u", cli_sq4u)) continue;
            else if (parse_int_flag(a, "--perdim-sq8", cli_perdim_sq8)) continue;
            else if (parse_int_flag(a, "--rerank-factor", cli_rerank_factor)) continue;
            else if (parse_int_flag(a, "--rerank-n", cli_rerank_n)) continue;
            else if (parse_int_flag(a, "--rpq-raw", cli_rpq_raw)) continue;
            else if (parse_int_flag(a, "--rpq-res", cli_rpq_res)) continue;
            else if (parse_int_flag(a, "--retrain-k", cli_retrain_k)) continue;
            else if (parse_int_flag(a, "--soar-on", cli_soar_on)) continue;
            else if (parse_str_flag(a, "--save-dir", cli_save_dir)) continue;
            else if (parse_int_flag(a, "--contend",   contend))       continue;
            else if (parse_int_flag(a, "--batch",     cli_batch))     continue;
            argv[w++] = argv[r];
        }
        argc = w;
        if (arg_err) return 1;
    }

    if (argc < 3) {
        fprintf(stderr,
            "Usage: %s <idx_dir> <hdf5_path>"
            " [k=10] [n_probe=16] [ef=60] [n_cluster_seeds=128]"
            " [presort_seed_mult=0] [crinn_no_improve_limit=-1]"
            " [beam_rpq_gate_margin=-1.0] [term_eps_fp16=-1.0]"
            " [n_threads=4] [beam_mode=auto]"
            " [adaptive_probe_ratio=0.0] [seed_rpq_gate=-1.0]"
            " [fp16_early_exit_factor=-1.0] [finger_gate_factor=-1.0]"
            " [weighted_seed_budget=0] [nbr_chunk=-1] [scan_reorder=-1]"
            " [rpq_m_retrain=0] [avq_threshold=-1] [enable_soar=0]"
            " [term_eps=-1.0] [adaptive_ef_threshold=-1.0] [adaptive_ef_extended=0]"
            " [result_expansion=0]\n",
            argv[0]);
        return 1;
    }

    const char* idx_dir   = argv[1];
    const char* hdf5_path = argv[2];
    int   k                    = (argc > 3)  ? std::stoi(argv[3])  : 10;
    int   n_probe              = (argc > 4)  ? std::stoi(argv[4])  : 16;
    int   ef                   = (argc > 5)  ? std::stoi(argv[5])  : 60;
    int   n_cluster_seeds      = (argc > 6)  ? std::stoi(argv[6])  : 128;
    int   presort_seed_mult    = (argc > 7)  ? std::stoi(argv[7])  : 0;
    int   crinn                = (argc > 8)  ? std::stoi(argv[8])  : -1;
    float beam_rpq_gate_margin = (argc > 9)  ? std::stof(argv[9])  : -1.0f;
    float term_eps_fp16        = (argc > 10) ? std::stof(argv[10]) : -1.0f;
    int   n_threads            = (argc > 11) ? std::stoi(argv[11]) : 4;
    std::string beam_mode_str  = (argc > 12) ? argv[12] : "auto";
    float adaptive_probe_ratio    = (argc > 13) ? std::stof(argv[13]) : 0.0f;
    float seed_rpq_gate           = (argc > 14) ? std::stof(argv[14]) : -1.0f;
    float fp16_early_exit_factor  = (argc > 15) ? std::stof(argv[15]) : -1.0f;
    float finger_gate_factor      = (argc > 16) ? std::stof(argv[16]) : -1.0f;
    bool  wsb                     = (argc > 17) && std::string(argv[17]) == "1";
    int   nbr_chunk               = (argc > 18) ? std::stoi(argv[18]) : -1;
    int   scan_reorder            = (argc > 19) ? std::stoi(argv[19]) : -1;
    int   rpq_m_retrain           = (argc > 20) ? std::stoi(argv[20]) : 0;
    // avq arg: <=-1 → NaN (min-L2 baseline); >0 → ScaNN AVQ score threshold T.
    float avq_arg                 = (argc > 21) ? std::stof(argv[21]) : -1.0f;
    // enable_soar: 0=off, 1=plain 2nd-nearest spill, 2=ScaNN orthogonal-residual SOAR.
    int   enable_soar             = (argc > 22) ? std::stoi(argv[22]) : 0;
    // term_eps: early-term coefficient on the pool's already-computed approximate distance
    // (SearchParameters::term_eps, Index.cpp ~3069-3168). Structurally identical to NGT/ONNG's
    // `distance > explorationRadius` cutoff but reuses the existing pool distance `dx` — no
    // extra distance computation, unlike term_eps_fp16 which recomputes exact fp16 L2 per node.
    float term_eps                = (argc > 23) ? std::stof(argv[23]) : -1.0f;
    // Adaptive ef (fp16 beam only, SearchContext.hpp:233-238 / Index.cpp:3023-3038):
    // if the best-seed fp16 L2² after seeding exceeds adaptive_ef_threshold, ef is extended
    // to adaptive_ef_extended before the main beam loop starts. -1.0/0 = disabled (no-op).
    float adaptive_ef_threshold    = (argc > 24) ? std::stof(argv[24]) : -1.0f;
    int   adaptive_ef_extended     = (argc > 25) ? std::stoi(argv[25]) : 0;
    // beam_mode=rpq only: final fp16 rerank pool = result_expansion x k (0 = default 10).
    int   result_expansion         = (argc > 26) ? std::stoi(argv[26]) : 0;

    // Contention mode: measured thread on the first allowed core, N background threads on the
    // next N allowed cores (honors an outer taskset/cgroup mask).
    std::vector<int> cont_cores;
    if (contend < 0) { fprintf(stderr, "[error] --contend must be >= 0\n"); return 1; }
    if (contend > 0) {
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
            perror("sched_getaffinity"); return 1;
        }
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &allowed)) cont_cores.push_back(c);
        if ((int)cont_cores.size() < contend + 1) {
            fprintf(stderr, "[error] --contend=%d needs %d allowed cores, have %zu\n",
                    contend, contend + 1, cont_cores.size());
            return 1;
        }
        if (n_threads != 1)
            fprintf(stderr, "[warn] --contend forces n_threads=1 (was %d)\n", n_threads);
        n_threads = 1;
    }
    auto pin_to_core = [](int core) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(core, &cs);
        if (pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs) != 0)
            fprintf(stderr, "[warn] pthread_setaffinity_np(core %d) failed\n", core);
    };

    fprintf(stderr, "[Load] ArcFlareIndex from: %s\n", idx_dir);
    ArcFlare::ArcFlareIndex idx =
        ArcFlare::ArcFlareIndex::load(std::string(idx_dir) + "/aqindex");
    idx.loadMultiTier(idx_dir);

    if (cli_retrain_k > 0) {
        fprintf(stderr, "[RetrainK] retrainKMeans(k=%d) ...\n", cli_retrain_k);
        idx.retrainKMeans(cli_retrain_k);
    }
    if (rpq_m_retrain > 0 || cli_rpq_raw > 0 || cli_rpq_res > 0) {
        const float avq_thr = (avq_arg > 0.0f) ? avq_arg
                                               : std::numeric_limits<float>::quiet_NaN();
        const bool use_raw = (cli_rpq_raw != 0) || (cli_rpq_res != 0);
        const bool use_res = (cli_rpq_res != 0);
        fprintf(stderr, "[Retrain] rebuildRoutingPQ(m=%d, avq_threshold=%s%.3f, raw=%d, res=%d) ...\n",
                rpq_m_retrain, (avq_arg > 0.0f ? "T=" : "NaN "), avq_arg > 0.0f ? avq_arg : 0.0f,
                use_raw ? 1 : 0, use_res ? 1 : 0);
        idx.rebuildRoutingPQ(rpq_m_retrain, avq_thr, use_raw, use_res);
    }
    if (enable_soar > 0) {
        fprintf(stderr, "[SOAR] enableSoarSecondary(orthogonal=%d) ...\n", enable_soar == 2);
        idx.enableSoarSecondary(enable_soar == 2);
    } else if (cli_soar_on > 0) {
        idx.setSoarEnabled(true);
    }
    if (!cli_save_dir.empty()) {
        std::filesystem::create_directories(cli_save_dir);
        idx.save(cli_save_dir + "/aqindex");
        idx.saveMultiTier(cli_save_dir);
        fprintf(stderr, "[Save] saved retrained index to %s\n", cli_save_dir.c_str());
    }

    ArcFlare::SearchParameters params;
    params.k = k;
    if (n_probe > 0)          params.n_probe          = n_probe;
    if (ef > 0)               params.ef               = ef;
    if (n_cluster_seeds > 0)  params.n_cluster_seeds  = n_cluster_seeds;
    params.presort_seed_mult      = presort_seed_mult;
    params.crinn_no_improve_limit = crinn;
    params.beam_rpq_gate_margin   = beam_rpq_gate_margin;
    params.term_eps_fp16          = term_eps_fp16;
    params.term_eps               = term_eps;
    params.adaptive_ef_threshold   = adaptive_ef_threshold;
    params.adaptive_ef_extended    = adaptive_ef_extended;
    // B3 Phase 2: implicit rerank. DEFAULT ON (params default true); AF_IMPLICIT_RERANK=0 rolls back.
    if (const char* e = getenv("AF_IMPLICIT_RERANK")) params.implicit_rerank = (atoi(e) != 0);
    if (cli_rerank_factor != 0) params.rerank_factor = cli_rerank_factor;
    if (cli_rerank_n != 0)      params.rerank_n      = cli_rerank_n;
    if      (beam_mode_str == "fp16") params.beam_mode = ArcFlare::BeamMode::FP16;
    else if (beam_mode_str == "sq8")  params.beam_mode = ArcFlare::BeamMode::SQ8;
    else if (beam_mode_str == "sq4")  params.beam_mode = ArcFlare::BeamMode::SQ4;
    else if (beam_mode_str == "sq2")  params.beam_mode = ArcFlare::BeamMode::SQ2;
    else if (beam_mode_str == "rpq")  params.beam_mode = ArcFlare::BeamMode::RPQ;  // QCB (RoutingPQ-only beam)
    params.result_expansion = result_expansion;  // read only by beam_mode=rpq
    // Round-5C forced per-query prefetch depths (b) — isolate the po/pl effect on one binary.
    if (cli_beam_pfah > 0) params.beam_pfah = cli_beam_pfah;
    if (cli_seed_pfah > 0) params.seed_pfah = cli_seed_pfah;
    if (cli_beam_pl   > 0) params.beam_pl   = cli_beam_pl;
    if (cli_cap_members > 0) { params.cap_cluster_members = cli_cap_members; fprintf(stderr, "[Seed] cap_cluster_members=%d\n", cli_cap_members); }
    if (cli_hnsw_seed > 0) { params.hnsw_seed = true; fprintf(stderr, "[Seed] hnsw_seed=1 (upper-layer descent seeding)\n"); }
    if (cli_pf2hop > 0) { params.pf2hop = true; fprintf(stderr, "[Pf2hop] pf2hop=1 (acts only with hnsw_seed active)\n"); }
    if (cli_sq4u > 0) { params.sq4u = true; fprintf(stderr, "[Sq4u] sq4u=1 (acts only with hnsw_seed active + mt_sq4u.bin; kernel isa=%s)\n", ArcFlare::sq4u::kernel_isa()); }
    if (const char* e = getenv("AF_PERDIM_SQ8")) params.perdim_sq8 = (atoi(e) != 0);
    if (cli_perdim_sq8 > 0) params.perdim_sq8 = true;
    else if (cli_perdim_sq8 < 0) params.perdim_sq8 = false;
    if (cli_sq4_pfah  > 0) { params.sq4_pfah = cli_sq4_pfah; fprintf(stderr, "[Pfah] forced sq4_pfah=%d\n", cli_sq4_pfah); }
    if (cli_beam_pfah > 0 || cli_seed_pfah > 0 || cli_beam_pl > 0)
        fprintf(stderr, "[Pfah] forced per-query: beam_pfah=%d seed_pfah=%d beam_pl=%d\n",
                cli_beam_pfah, cli_seed_pfah, cli_beam_pl);
    if (adaptive_probe_ratio > 0.0f)    params.adaptive_probe_ratio   = adaptive_probe_ratio;
    if (seed_rpq_gate >= 0.0f)          params.seed_rpq_gate          = seed_rpq_gate;
    if (fp16_early_exit_factor >= 0.0f) params.fp16_early_exit_factor = fp16_early_exit_factor;
    if (finger_gate_factor >= 0.0f)     params.finger_gate_factor     = finger_gate_factor;
    if (wsb)                            params.weighted_seed_budget   = true;
    params.nbr_chunk = nbr_chunk;
    params.scan_reorder = scan_reorder;

    const int D_eff = idx.dEff();

    fprintf(stderr, "[Load] HDF5 from: %s\n", hdf5_path);
    H5FloatDataset test_ds = h5_read_float(hdf5_path, "test");
    H5IntDataset   gt_ds   = h5_read_int(hdf5_path, "neighbors");
    H5FloatDataset gt_dist = h5_read_float(hdf5_path, "distances");
    const int nq = test_ds.n_rows;
    const int D  = test_ds.n_cols;
    fprintf(stderr,
        "  nq=%d  D=%d  D_eff=%d  k=%d  n_probe=%d  ef=%d"
        "  ncs=%d  psm=%d  crinn=%d  rpqgm=%.2f  eps=%.2f  teps=%.2f  beam=%s"
        "  apr=%.2f  srg=%.2f  feef=%.2f  fgf=%.2f  nbrchunk=%d  scan_reorder=%d"
        "  aeft=%.2f  aefx=%d  re=%d  threads=%d\n",
        nq, D, D_eff, k, n_probe, ef, n_cluster_seeds, presort_seed_mult,
        crinn, beam_rpq_gate_margin, term_eps_fp16, term_eps, beam_mode_str.c_str(),
        adaptive_probe_ratio, seed_rpq_gate,
        fp16_early_exit_factor, finger_gate_factor, nbr_chunk, scan_reorder,
        adaptive_ef_threshold, adaptive_ef_extended, result_expansion, n_threads);

    std::vector<std::vector<float>> queries(nq, std::vector<float>(D_eff, 0.f));
    for (int qi = 0; qi < nq; ++qi) {
        const float* src = test_ds.data.data() + (size_t)qi * D;
        std::copy(src, src + D, queries[qi].begin());
    }

    // Dispatcher check (Core Discipline #1): with --sq4u=1 the sq4u path must actually run. Counted on a fresh
    // context over the first queries; a zero here means the run measures the default SQ4 path and must be discarded.
    if (params.sq4u) {
        ArcFlare::SearchContext probe;
        uint64_t ev = 0, evb = 0; const int np = std::min(100, nq);
        for (int qi = 0; qi < np; ++qi) { idx.search(queries[qi], params, probe); ev += probe.stats.sq4u_evals; evb += probe.stats.sq4u_beam_evals; }
        fprintf(stderr, "[Sq4u] probe: sq4u_evals=%llu sq4u_beam_evals=%llu over %d queries  has_store=%d  isa=%s%s\n", (unsigned long long)ev, (unsigned long long)evb, np,
                (int)idx.hasSQ4U(), ArcFlare::sq4u::kernel_isa(), evb == 0 ? "  *** BEAM PATH NOT TAKEN: discard this run ***" : "");
    }

    const int WARMUP = std::min(200, nq);
    {
        ArcFlare::SearchContext warm_ctx;
        for (int qi = 0; qi < WARMUP; ++qi)
            idx.search(queries[qi % nq], params, warm_ctx);
    }

    // Round-5C: prefetch-depth auto-calibration (Glass Optimize() analog). Runs the
    // grid search single-threaded on the first min(1000,nq) test queries under the SAME
    // params (ef/n_probe/beam_mode) as the measured run, then adopts the winner into the
    // index's mutable prefetch_tune_ (params.*_pfah stay 0 → tune wins per af_resolve_pfah).
    // Off by default → byte-identical to pre-5C. Chosen depths printed for A/B verification.
    if (do_tune) {
        const int ncal = std::min(1000, nq);
        std::vector<std::vector<float>> cal(queries.begin(), queries.begin() + ncal);
        ArcFlare::PrefetchTuneOptions opt;   // defaults: R=3, stability_runs=3, min_gain=0.03
        fprintf(stderr, "[Tune] optimizePrefetch on %d cal queries (R=%d stability=%d min_gain=%.2f)...\n",
                ncal, opt.repeats, opt.stability_runs, opt.min_gain);
        const auto tr = idx.optimizePrefetch(cal, params, opt);
        for (const auto& line : tr.log) fprintf(stderr, "[Tune]   %s\n", line.c_str());
        const auto& c = tr.chosen;
        fprintf(stderr, "[Tune] stable=%d  default_qps=%.0f  chosen_qps=%.0f  (+%.1f%%)\n",
                (int)tr.stable, tr.default_qps, tr.chosen_qps,
                tr.default_qps > 0 ? 100.0 * (tr.chosen_qps / tr.default_qps - 1.0) : 0.0);
        fprintf(stderr, "[Tune] chosen: active=%d beam=%d seed=%d sq8=%d sq4=%d sq2=%d scan=%d pl=%d\n",
                (int)c.active, c.beam_pfah, c.seed_pfah, c.sq8_pfah, c.sq4_pfah,
                c.sq2_pfah, c.scan_pf_dist, c.beam_pl);
        // Re-warm after the single-thread calibration churn.
        ArcFlare::SearchContext warm_ctx;
        for (int qi = 0; qi < WARMUP; ++qi)
            idx.search(queries[qi % nq], params, warm_ctx);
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
    if (contend > 0)   // let the background load reach steady state before measuring
        std::this_thread::sleep_for(std::chrono::milliseconds(500));

    const bool use_batch = (cli_batch > 0) || (cli_batch < 0 && n_threads > 1 && contend == 0);
    double elapsed_s = 0.0;
    if (use_batch) {
        std::vector<float> flat_queries(static_cast<size_t>(nq) * D);
        for (int qi = 0; qi < nq; ++qi)
            std::memcpy(flat_queries.data() + static_cast<size_t>(qi) * D,
                        queries[qi].data(), static_cast<size_t>(D) * sizeof(float));
        std::vector<uint32_t> flat_ids(static_cast<size_t>(nq) * k);
        std::vector<float>    flat_dists(static_cast<size_t>(nq) * k);
        const int nwarm = std::min(512, nq);
        std::vector<uint32_t> warm_ids(static_cast<size_t>(nwarm) * k);
        std::vector<float>    warm_dists(static_cast<size_t>(nwarm) * k);
        idx.searchBatchFlat(flat_queries.data(), nwarm, D, params, n_threads, warm_ids.data(), warm_dists.data());
        const double t_start = now_us();
        idx.searchBatchFlat(flat_queries.data(), nq, D, params, n_threads, flat_ids.data(), flat_dists.data());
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
                    for (int i = 0; i < (int)sr.size(); ++i)
                        results[qi][i] = (int)sr[i].id;
                }
            });
        }
        for (auto& th : threads) th.join();
        elapsed_s = (now_us() - t_start) / 1e6;
    }
    stop_bg.store(true, std::memory_order_relaxed);
    for (auto& th : bg) th.join();

    const double qps    = nq / elapsed_s;
    const double recall = compute_recall_k(gt_ds, results, k);
    // ann-benchmarks-compatible recall (distance threshold). Loaded after timing: train is large.
    H5FloatDataset train_ds = h5_read_float(hdf5_path, "train");
    const double recall_annb = compute_recall_annb(train_ds, test_ds, gt_dist, results, k,
                                                   h5_is_angular(hdf5_path));
    std::vector<double> lats = latencies;
    std::sort(lats.begin(), lats.end());
    const double p50 = lats[(size_t)(nq * 0.50)];
    const double p99 = lats[(size_t)(nq * 0.99)];

    printf("=== ANN-Benchmarks Result ===\n");
    printf("Index   : %s\n", idx_dir);
    printf("Dataset : %s  nq=%d  D=%d  D_eff=%d\n", hdf5_path, nq, D, D_eff);
    printf("Config  : k=%d  n_probe=%d  ef=%d  ncs=%d  psm=%d"
           "  crinn=%d  rpqgm=%.2f  eps=%.2f  teps=%.2f  nbrchunk=%d  threads=%d\n",
           k, n_probe, ef, n_cluster_seeds, presort_seed_mult,
           crinn, beam_rpq_gate_margin, term_eps_fp16, term_eps, nbr_chunk, n_threads);
    if (contend > 0) printf("Contend : contend=%d  measured_core=%d\n", contend, cont_cores[0]);
    printf("recall@%d  = %.4f%s\n", k, recall,
           recall >= 0.99 ? "  *** >=0.99 ***" : "");
    printf("agg_QPS   = %.0f\n", qps);
    printf("P50(us)   = %.1f\n", p50);
    printf("P99(us)   = %.1f\n", p99);
    printf("recall_id = %.4f  recall_annb = %.4f\n", recall, recall_annb);

    // AF_DUMP_IDS=PATH: write every query's result ids (int32, k per query, -1 padded) so two
    // builds can be compared bit-for-bit with cmp. Off by default.
    if (const char* dump_path = getenv("AF_DUMP_IDS")) {
        FILE* f = fopen(dump_path, "wb");
        if (!f) { fprintf(stderr, "[error] AF_DUMP_IDS: cannot open %s\n", dump_path); return 1; }
        for (int qi = 0; qi < nq; ++qi)
            for (int i = 0; i < k; ++i) {
                const int32_t id = (i < (int)results[qi].size()) ? (int32_t)results[qi][i] : -1;
                if (fwrite(&id, sizeof id, 1, f) != 1) { fprintf(stderr, "[error] AF_DUMP_IDS: write failed\n"); fclose(f); return 1; }
            }
        if (fclose(f) != 0) { fprintf(stderr, "[error] AF_DUMP_IDS: close failed\n"); return 1; }
    }

    return (recall >= 0.99) ? 0 : 1;
}
