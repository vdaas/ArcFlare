// tests/dyn_update_bench.cpp
// Dynamic update benchmark: remove → re-insert recall maintenance.
//
// Usage: dyn_update_bench <idx_dir> <hdf5_path> <frac_pct> <np> <ef> <ncs>
//
// Phase A: Baseline recall@10 + QPS (n_threads=1, beam_mode=FP16)
// Phase B: Remove frac_pct% of train; measure violation rate and recall on filtered GT
//           (GT filtered to exclude removed IDs, top-10 of remaining)
// Phase C: Re-insert removed vectors; measure recall@10 vs GT with remapped IDs
//           (removed vectors re-inserted get new IDs; remap old GT IDs accordingly)
//
// API semantics:
//   remove(internal_id): tombstone — node stays in graph until rebuild(); filtered from search
//   insert(vec): appends new node, returns new internal ID; encodeNewNodeMultiTier called auto
//   id_to_external_: set by reorderForLocality(); search() translates internal→external
//                    new nodes get id_to_external_[new_id]=new_id (identity mapping)
//   rebuild(): compacts tombstones — NOT called here to preserve ID stability

#include "hdf5_io.hpp"
#include "arcflare/Index.hpp"
#include "arcflare/SearchContext.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace ArcFlare;

static double now_us_local() {
    using namespace std::chrono;
    return duration<double, std::micro>(steady_clock::now().time_since_epoch()).count();
}

// Compute recall@k. gt[qi] contains the reference IDs (-1 = pad sentinel).
// results[qi] contains search result IDs.
static double recall_k(const std::vector<std::vector<int>>& results,
                        const std::vector<std::vector<int>>& gt,
                        int k)
{
    const int nq = (int)results.size();
    double total = 0.0;
    for (int qi = 0; qi < nq; ++qi) {
        const auto& res = results[qi];
        const auto& g   = gt[qi];
        int found = 0;
        const int res_k = (int)res.size();
        for (int i = 0; i < k && i < res_k; ++i) {
            for (int j = 0; j < k && j < (int)g.size(); ++j) {
                if (g[j] < 0) break;  // sentinel: no more valid GT entries
                if (res[i] == g[j]) { ++found; break; }
            }
        }
        total += (double)found / k;
    }
    return total / nq;
}

// Single-threaded search over all queries using injected SearchParameters+SearchContext.
// Returns elapsed seconds.
static double run_search(ArcFlareIndex& idx,
                         const std::vector<std::vector<float>>& queries,
                         const SearchParameters& params,
                         std::vector<std::vector<int>>& out_results)
{
    const int nq = (int)queries.size();
    out_results.resize(nq);
    SearchContext ctx;
    const double t0 = now_us_local();
    for (int qi = 0; qi < nq; ++qi) {
        auto sr = idx.search(queries[qi], params, ctx);
        out_results[qi].resize(sr.size());
        for (int i = 0; i < (int)sr.size(); ++i)
            out_results[qi][i] = (int)sr[i].id;
    }
    const double t1 = now_us_local();
    return (t1 - t0) / 1e6;
}

int main(int argc, char** argv)
{
    if (argc < 7) {
        fprintf(stderr,
            "Usage: %s <idx_dir> <hdf5_path> <frac_pct> <np> <ef> <ncs>\n"
            "  frac_pct : percent of train vectors to remove/reinsert (e.g. 5)\n"
            "  np       : n_probe for beam search\n"
            "  ef       : beam width\n"
            "  ncs      : n_cluster_seeds\n",
            argv[0]);
        return 1;
    }

    const std::string idx_dir   = argv[1];
    const std::string hdf5_path = argv[2];
    const int frac_pct          = std::stoi(argv[3]);
    const int np                = std::stoi(argv[4]);
    const int ef                = std::stoi(argv[5]);
    const int ncs               = std::stoi(argv[6]);
    const int k                 = 10;

    // --- Load index ---
    fprintf(stderr, "[Load] ArcFlareIndex from %s\n", idx_dir.c_str());
    ArcFlareIndex idx = ArcFlareIndex::load(idx_dir + "/aqindex");
    idx.loadMultiTier(idx_dir);
    fprintf(stderr, "[Load] size=%zu  hasMultiTier=%d  dim=%d\n",
            idx.size(), (int)idx.hasMultiTier(), idx.dim());

    if (!idx.hasMultiTier()) {
        fprintf(stderr, "[Error] Index has no multi-tier state. Abort.\n");
        return 1;
    }

    // --- Load HDF5 datasets ---
    fprintf(stderr, "[Load] HDF5 from %s\n", hdf5_path.c_str());
    H5FloatDataset train_ds = h5_read_float(hdf5_path, "train");
    H5FloatDataset test_ds  = h5_read_float(hdf5_path, "test");
    H5IntDataset   gt_ds    = h5_read_int(hdf5_path, "neighbors");

    const int N     = train_ds.n_rows;
    const int D     = train_ds.n_cols;
    const int nq    = test_ds.n_rows;
    const int gt_k  = gt_ds.n_cols;
    fprintf(stderr, "  train N=%d  D=%d  nq=%d  gt_k=%d\n", N, D, nq, gt_k);
    fprintf(stderr, "  params: np=%d  ef=%d  ncs=%d  frac=%d%%\n", np, ef, ncs, frac_pct);

    // --- Build queries (raw float, dimension D = prop_.dimension) ---
    std::vector<std::vector<float>> queries(nq, std::vector<float>(D, 0.0f));
    for (int qi = 0; qi < nq; ++qi)
        std::copy(test_ds.row(qi), test_ds.row(qi) + D, queries[qi].begin());

    // --- SearchParameters: fp16 beam, injected np/ef/ncs ---
    SearchParameters params;
    params.k               = k;
    params.n_probe         = np;
    params.ef              = ef;
    params.n_cluster_seeds = ncs;
    params.beam_mode       = BeamMode::FP16;

    // --- Build external_id → internal_id inverse map ---
    // id_to_external_[internal] = external (original train row index after reorderForLocality)
    // If empty: search returns internal IDs directly; internal == train row index for original nodes.
    const auto& ext_map = idx.idToExternal();
    // We need the total node count (including tombstones) to build the inverse map.
    // Use ext_map.size() when available; otherwise use N (train size, which equals the original
    // number of nodes for a freshly built index).
    const size_t total_nodes = ext_map.empty() ? (size_t)N : ext_map.size();

    std::unordered_map<uint32_t, uint32_t> ext_to_internal;
    ext_to_internal.reserve(total_nodes);
    if (!ext_map.empty()) {
        for (uint32_t i = 0; i < (uint32_t)ext_map.size(); ++i)
            ext_to_internal[ext_map[i]] = i;
    } else {
        // identity mapping: external_id == internal_id == train row index
        for (uint32_t i = 0; i < (uint32_t)N; ++i)
            ext_to_internal[i] = i;
    }

    // --- Build original GT: nq × k (top k entries from gt_ds) ---
    std::vector<std::vector<int>> orig_gt(nq, std::vector<int>(k, -1));
    for (int qi = 0; qi < nq; ++qi)
        for (int j = 0; j < k && j < gt_k; ++j)
            orig_gt[qi][j] = (int)gt_ds.data[(size_t)qi * gt_k + j];

    // =====================================================================
    // Phase A: Baseline recall@10 + QPS
    // =====================================================================
    fprintf(stderr, "[Phase A] Baseline recall@10 (single-threaded)...\n");
    std::vector<std::vector<int>> results_a;
    double elapsed_a = run_search(idx, queries, params, results_a);
    double qps_a     = nq / elapsed_a;
    double recall_a  = recall_k(results_a, orig_gt, k);
    printf("[DYN] phase=A recall=%.4f qps=%.0f\n", recall_a, qps_a);

    // =====================================================================
    // Phase B: Remove frac_pct% of train vectors
    // =====================================================================
    const int n_remove = std::max(1, N * frac_pct / 100);
    fprintf(stderr, "[Phase B] Selecting and removing %d vectors...\n", n_remove);

    // Random selection of train row indices (= external IDs in original insertion order)
    std::mt19937 rng(42);
    std::vector<uint32_t> all_ids((size_t)N);
    for (int i = 0; i < N; ++i) all_ids[(size_t)i] = (uint32_t)i;
    std::shuffle(all_ids.begin(), all_ids.end(), rng);
    std::vector<uint32_t> R_vec(all_ids.begin(), all_ids.begin() + n_remove);
    std::unordered_set<uint32_t> R_set(R_vec.begin(), R_vec.end());

    // Remove: mark tombstones; tombstoned nodes stay in graph but are filtered from search
    const double t_rem0 = now_us_local();
    for (uint32_t ext_id : R_vec) {
        auto it = ext_to_internal.find(ext_id);
        if (it == ext_to_internal.end()) {
            fprintf(stderr, "[Warn] ext_id=%u not in ext_to_internal map, skipping\n", ext_id);
            continue;
        }
        idx.remove(it->second);
    }
    const double t_rem1 = now_us_local();
    double remove_ops_s = (double)n_remove / ((t_rem1 - t_rem0) / 1e6);
    printf("[DYN] phase=B_remove ops_per_sec=%.0f  n=%d\n", remove_ops_s, n_remove);

    // Build Phase B GT: filter out removed IDs, collect top-k remaining GT neighbors
    std::vector<std::vector<int>> filtered_gt(nq, std::vector<int>(k, -1));
    for (int qi = 0; qi < nq; ++qi) {
        int fill = 0;
        for (int j = 0; j < gt_k && fill < k; ++j) {
            int gid = (int)gt_ds.data[(size_t)qi * gt_k + j];
            if (gid < 0) break;
            if (R_set.count((uint32_t)gid) == 0)
                filtered_gt[qi][fill++] = gid;
        }
    }

    // Search after removals: tombstoned nodes are filtered by isTombstone() in search path
    std::vector<std::vector<int>> results_b;
    double elapsed_b = run_search(idx, queries, params, results_b);
    double qps_b     = nq / elapsed_b;
    double recall_b  = recall_k(results_b, filtered_gt, k);

    // Count violations: results containing IDs of tombstoned nodes
    // (should be 0 since isTombstone check filters them in search)
    int violations = 0;
    for (int qi = 0; qi < nq; ++qi)
        for (int id : results_b[qi])
            if (R_set.count((uint32_t)id)) ++violations;

    printf("[DYN] phase=B recall=%.4f qps=%.0f violations=%d\n", recall_b, qps_b, violations);

    // =====================================================================
    // Phase C: Re-insert removed vectors
    // =====================================================================
    fprintf(stderr, "[Phase C] Re-inserting %d vectors...\n", n_remove);

    // Re-insert each removed vector. insert() returns new internal ID and automatically
    // calls encodeNewNodeMultiTier(new_id) since has_multi_tier_==true.
    // After insert+encode: search returns new_id for this node (either directly via
    // id_to_external_[new_id]=new_id identity, or raw new_id when ext_map empty).
    std::unordered_map<uint32_t, uint32_t> remap;  // old_ext_id → new search result ID
    remap.reserve((size_t)n_remove);

    const double t_ins0 = now_us_local();
    for (uint32_t ext_id : R_vec) {
        std::vector<float> vec(train_ds.row((int)ext_id),
                               train_ds.row((int)ext_id) + D);
        uint32_t new_id = idx.insert(vec);
        remap[ext_id] = new_id;
    }
    const double t_ins1 = now_us_local();
    double insert_ops_s = (double)n_remove / ((t_ins1 - t_ins0) / 1e6);
    printf("[DYN] phase=C_insert ops_per_sec=%.0f  n=%d\n", insert_ops_s, n_remove);

    // Build Phase C GT: same as original GT but remap removed IDs to their new IDs
    // (the re-inserted vectors have the same content but new node IDs)
    std::vector<std::vector<int>> c_gt(nq, std::vector<int>(k, -1));
    for (int qi = 0; qi < nq; ++qi) {
        for (int j = 0; j < k; ++j) {
            int gid = orig_gt[qi][j];
            if (gid < 0) break;
            auto it = remap.find((uint32_t)gid);
            c_gt[qi][j] = (it != remap.end()) ? (int)it->second : gid;
        }
    }

    // Search after re-insertion
    std::vector<std::vector<int>> results_c;
    double elapsed_c = run_search(idx, queries, params, results_c);
    double qps_c     = nq / elapsed_c;
    double recall_c  = recall_k(results_c, c_gt, k);
    double recall_deg = (recall_a > 0.0) ? (recall_a - recall_c) / recall_a : 0.0;

    printf("[DYN] phase=C recall=%.4f qps=%.0f recall_degradation=%.4f\n",
           recall_c, qps_c, recall_deg);

    return 0;
}
