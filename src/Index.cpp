// src/Index.cpp
#include "arcflare/Index.h"
#include "arcflare/SearchContext.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <omp.h>
#include <queue>
#include <random>
#include <shared_mutex>
#include <stdexcept>

// ---------------------------------------------------------------------------
// AF_PROFILE: compile-time-gated per-region timers for search (diagnostic).
// ---------------------------------------------------------------------------
#ifdef AF_PROFILE
#include <chrono>
namespace { struct SearchProfiler { double seed=0,dabs=0,refine=0,expand=0,rerank=0,setup=0;
  double srht=0,lut=0; double hops=0,npops=0; long n=0;
  double stab_sum=0; long stab_n=0; std::vector<int> stab_samples;
  ~SearchProfiler(){ if(n) { fprintf(stderr,
    "[AF_PROFILE] n=%ld setup=%.1f (srht=%.1f lut=%.1f) seed=%.1f dabs=%.1f refine=%.1f expand=%.1f rerank=%.1f us/query | hops=%.1f npops=%.1f ns/hop=%.1f\n",
    n, setup/n, srht/n, lut/n, seed/n, dabs/n, refine/n, expand/n, rerank/n,
    hops/n, npops/n, hops>0?dabs*1000.0/hops:0.0);
    if (stab_n) { auto s = stab_samples; std::sort(s.begin(), s.end());
      auto pc=[&](double p){ return s.empty()?0:s[(size_t)(p*(s.size()-1))]; };
      fprintf(stderr, "[AF_STAB] stabilization-hop mean=%.1f p50=%d p90=%d p99=%d  (vs hops=%.1f) "
        "=> wasted-frac mean=%.2f\n", stab_sum/stab_n, pc(0.50), pc(0.90), pc(0.99),
        hops/n, 1.0 - (stab_sum/stab_n)/(hops/n>0?hops/n:1)); } } } };
  thread_local SearchProfiler g_profiler; }
#define AF_T0() auto _t=std::chrono::steady_clock::now(); auto _ts=_t
#define AF_ADD(f) do{auto _e=std::chrono::steady_clock::now(); \
  g_profiler.f+=std::chrono::duration<double,std::micro>(_e-_t).count(); _t=_e;}while(0)
#define AF_MARK() do{ _ts=std::chrono::steady_clock::now(); }while(0)
#define AF_SUB(f) do{auto _e=std::chrono::steady_clock::now(); \
  g_profiler.f+=std::chrono::duration<double,std::micro>(_e-_ts).count(); _ts=_e;}while(0)
#define AF_CNT(f,v) do{ g_profiler.f += (double)(v); }while(0)
#else
#define AF_T0()
#define AF_ADD(f)
#define AF_MARK()
#define AF_SUB(f)
#define AF_CNT(f,v)
#endif

namespace ArcFlare {

// ---------------------------------------------------------------------------
// SearchConfig: process-wide search tuning resolved once from AF_* env vars.
//
// AF_USE_GLOBAL_ROUTING  Use the Stage-A global PQ (K=256) for coarse routing.
//                        Mutually exclusive with batch_routing; batch takes precedence.
// AF_BATCH_ROUTING       Use RoutingPQ (K=16) batch vpshufb routing (default on).
//                        Scores all 16 centroids per subspace in one _mm_shuffle_epi8.
// AF_DIST_LUT            Accumulate ||q_sub - c||² directly into the LUT so per-neighbor
//                        ||x||² gathers are eliminated (saves an L3 miss per neighbor).
//                        Default on; set AF_DIST_LUT=0 to use the IP-based path.
// AF_SQ8                 Replace RoutingPQ with SQ8 symmetric int8 routing in the beam loop.
//                        Trades one VNNI dot product per neighbor for higher accuracy at
//                        the cost of loading full int8 codes from memory.
// AF_GRAPH_ENTRY         Skip cluster seeding; seed the beam pool directly from the
//                        pre-selected entry_points. Useful when the graph is very dense
//                        or when coarse quantizer accuracy is marginal.
// AF_VERSIONED_VIS       Use a versioned uint16 visited array instead of a bitset.
//                        Avoids memset cost when the query count exceeds ~1M;
//                        roll-over is handled by zeroing on wrap-around.
// AF_EF                  Override the beam pool capacity (ef). >0 caps the number of
//                        candidates held in the pool. 0 means auto (4096 or max_visits*2).
// AF_CQ_PROBE            Number of clusters to probe for seeding (default 4).
//                        Angular metrics benefit from 1; L2 metrics benefit from 3–5.
// AF_SEEDS               Override the number of seeds inserted per cluster at the
//                        start of beam search. 0 means use the property default.
// AF_SEED_CAP_TOPK       When true, select the top-seed_cap seeds per cluster via
//                        nth_element instead of taking a contiguous prefix.
// AF_TERM_EPS            Early-termination coefficient for the beam loop (>= 0 to enable).
//                        The loop exits when the current frontier distance exceeds
//                        (1 + term_eps) * d_k, where d_k is the k-th best score so far.
// AF_TERM_EPS_FP16       Same early-termination gate but computed from exact fp16 L2
//                        distances instead of routing PQ distances.
// AF_REFINE_MULT         Candidate multiplier for the reranking pool: refine_n = k * mult.
//                        0 means auto (15× for L2, 100× for angular).
// AF_RERANK_N            Hard override for the reranking pool size (takes precedence
//                        over AF_REFINE_MULT when use_batch is active).
// AF_RERANK_SQ8          If > 0 and SQ8 is available, rescore the candidates with SQ8
//                        and keep only the top rerank_sq8 before exact L2 rerank.
// ---------------------------------------------------------------------------
namespace {

inline const char* af_env(const char* k) { return std::getenv(k); }
inline bool   env_bool (const char* k, bool dflt) { const char* e=af_env(k); return e ? (std::atoi(e)!=0) : dflt; }
inline int    env_int  (const char* k, int dflt)  { const char* e=af_env(k); return e ? std::atoi(e) : dflt; }
inline float  env_float(const char* k, float dflt){ const char* e=af_env(k); return e ? (float)std::atof(e) : dflt; }

struct SearchConfig {
    bool  use_global_routing; // AF_USE_GLOBAL_ROUTING
    bool  batch_routing;      // AF_BATCH_ROUTING  (RoutingPQ K=16 vpshufb path)
    bool  dist_lut;           // AF_DIST_LUT       (accumulate L2² directly into LUT)
    bool  use_sq8;            // AF_SQ8            (int8 routing in beam loop)
    bool  graph_entry;        // AF_GRAPH_ENTRY    (skip cluster seeding)
    bool  versioned_vis;      // AF_VERSIONED_VIS  (uint16 versioned visited array)
    int   ef;                 // AF_EF             (beam pool capacity; 0 = auto)
    int   n_cluster_probe;    // AF_CQ_PROBE       (clusters to probe for seeding)
    int   seeds;              // AF_SEEDS          (override seeds per cluster)
    bool  seed_cap_topk;      // AF_SEED_CAP_TOPK  (top-k seed selection per cluster)
    float term_eps;           // AF_TERM_EPS       (early-term coefficient; <0 = off)
    float term_eps_fp16;      // AF_TERM_EPS_FP16  (early-term via fp16 exact dist)
    int   refine_mult;        // AF_REFINE_MULT    (rerank pool = k * mult)
    int   rerank_n;           // AF_RERANK_N       (hard rerank pool size override)
    int   rerank_sq8;         // AF_RERANK_SQ8     (SQ8 pre-filter pool size)

    SearchConfig()
        : use_global_routing(env_bool ("AF_USE_GLOBAL_ROUTING", false)),
          batch_routing     (env_bool ("AF_BATCH_ROUTING",      true)),
          dist_lut          ([]{ const char* e = af_env("AF_DIST_LUT"); return !(e && std::atoi(e)==0); }()),
          use_sq8           (env_bool ("AF_SQ8",                false)),
          graph_entry       (env_bool ("AF_GRAPH_ENTRY",        false)),
          versioned_vis     (env_bool ("AF_VERSIONED_VIS",      false)),
          ef                (env_int  ("AF_EF",                 0)),
          n_cluster_probe          ([]{ int v = env_int("AF_CQ_PROBE", 4); return v > 0 ? v : 4; }()),
          seeds             (env_int  ("AF_SEEDS",              0)),
          seed_cap_topk     (env_bool ("AF_SEED_CAP_TOPK",      false)),
          term_eps          (env_float("AF_TERM_EPS",           -1.0f)),
          term_eps_fp16     (env_float("AF_TERM_EPS_FP16",      -1.0f)),
          refine_mult       (env_int  ("AF_REFINE_MULT",        0)),
          rerank_n          (env_int  ("AF_RERANK_N",           0)),
          rerank_sq8        (env_int  ("AF_RERANK_SQ8",         0)) {}
};

inline const SearchConfig& searchConfig() { static const SearchConfig c; return c; }

}  // anonymous namespace

// ---------------------------------------------------------------------------
// Private constructor
// ---------------------------------------------------------------------------
ArcFlareIndex::ArcFlareIndex(Property prop, SignQuantizer bq,
                       std::unique_ptr<SoAGraph> graph,
                       std::vector<uint32_t> eps,
                       std::vector<uint16_t> raw_flat)
    : prop_(prop)
    , bq_(std::move(bq))
    , graph_(std::move(graph))
    , pruner_(prop.alpha, prop.kappa)
    , entry_points_(std::move(eps))
    , raw_flat_(std::move(raw_flat))
{
    searcher_.gamma_enq      = prop_.gamma_enq;
    searcher_.gamma_term     = prop_.gamma_term;
    searcher_.k_prime_factor = prop_.k_prime_factor;

    cfg_.use_global_routing = searchConfig().use_global_routing;
    cfg_.batch_routing      = searchConfig().batch_routing;
    cfg_.dist_lut           = searchConfig().dist_lut;
    cfg_.use_sq8            = searchConfig().use_sq8;
    cfg_.graph_entry        = searchConfig().graph_entry;
    cfg_.versioned_vis      = searchConfig().versioned_vis;
}

// ---------------------------------------------------------------------------
// search (2-argument dispatch)
//
// Two paths depending on whether the multi-tier index has been built:
//
// has_multi_tier_ == true:
//   Delegates to the full ADC search path (search(query, params, ctx)) using
//   default beam parameters (gamma_enq=0.2, gamma_term=0.4).  This is the
//   primary high-recall path used after buildMultiTier().
//
// has_multi_tier_ == false (fallback):
//   BQ encode → BeamSearcher::route() graph navigation →
//   exact L2/cosine rerank from fp16 raw_flat_.
//   Used for index instances that have not been through the multi-tier build.
//   Prefetches raw_flat_ 8 slots ahead to hide memory latency during rerank.
// ---------------------------------------------------------------------------
std::vector<SearchResult> ArcFlareIndex::search(
    const std::vector<float>& query, int k) const
{
    if (has_multi_tier_) {
        // Full multi-tier ADC path: delegate with default beam parameters.
        SearchParameters p = buildLegacyParams(k, 0.2f, 0.4f, 0, 0);
        SearchContextGuard g(*ctx_pool_);
        return search(query, p, *g);
    }

    if (static_cast<int>(query.size()) < prop_.dimension)
        throw std::invalid_argument("ArcFlareIndex::search: query dimension mismatch");
    const int D = prop_.dimension;
    const int words = D / 64;

    // Encode query to 2-plane sign representation for beam navigation.
    std::vector<uint64_t> q_bq(static_cast<size_t>(words) * 2);
    bq_.encode(query.data(), q_bq.data());

    std::shared_lock<std::shared_mutex> lock(graph_->mutex());

    // Navigate the graph using sign-bit routing distances.
    auto cand_ids = searcher_.route(q_bq.data(), k, *graph_, entry_points_);

    // Prefetch fp16 vectors 8 candidates ahead to overlap memory latency with scoring.
    constexpr int PREFETCH_AHEAD = 8;
    const int n_cands = static_cast<int>(cand_ids.size());
    for (int ci = 0; ci < n_cands; ++ci) {
        if (ci + PREFETCH_AHEAD < n_cands) {
            uint32_t nxt = cand_ids[static_cast<size_t>(ci + PREFETCH_AHEAD)];
            if (nxt * static_cast<size_t>(D) < raw_flat_.size()) {
                __builtin_prefetch(raw_flat_.data() + nxt * static_cast<size_t>(D), 0, 1);
            }
        }
    }

    // For cosine/angular metrics, L2-normalize the query for exact dot product rerank.
    const bool is_cosine = (prop_.metric != ArcFlare::MetricType::L2);
    std::vector<float> qn;
    if (is_cosine) {
        qn.assign(query.data(), query.data() + D);
        float norm_sq = 0.0f;
        for (float x : qn) norm_sq += x * x;
        if (norm_sq > 0.0f) {
            float inv_norm = 1.0f / std::sqrt(norm_sq);
            for (float& x : qn) x *= inv_norm;
        }
    }

    // Exact rerank: L2² via SIMD fp16→f32 expansion, or cosine via dot product.
    // Both use raw_flat_ (fp16 stored, exact enough for reranking).
    std::vector<SearchResult> results;
    results.reserve(cand_ids.size());
    for (uint32_t id : cand_ids) {
        if (static_cast<size_t>(id) * D + D > raw_flat_.size()) continue;
        const uint16_t* vec = raw_flat_.data() + static_cast<size_t>(id) * D;
        float exact_dist = 0.0f;
        if (!is_cosine) {
            exact_dist = std::sqrt(l2_sq_f32_fp16(query.data(), vec, D));
        } else {
            float dot = 0.0f;
            for (int j = 0; j < D; ++j) dot += qn[j] * fp16_to_float(vec[j]);
            exact_dist = 1.0f - dot;
        }
        float bq_dist = signDist(q_bq.data(), graph_->getNodeSign(id), words, D);
        results.push_back({id, exact_dist, bq_dist});
    }

    std::sort(results.begin(), results.end(),
        [](const SearchResult& a, const SearchResult& b) {
            return a.distance < b.distance;
        });
    if (static_cast<int>(results.size()) > k)
        results.resize(static_cast<size_t>(k));
    return results;
}

// ---------------------------------------------------------------------------
// searchBatch
//
// Parallelises search() across queries using OpenMP.
// schedule(dynamic, 8): queries vary in cost (different beam depths, different
// cluster distributions), so dynamic scheduling prevents load imbalance that
// static chunking would produce.  Chunk size 8 balances scheduling overhead
// against work granularity.
// ---------------------------------------------------------------------------
std::vector<std::vector<SearchResult>> ArcFlareIndex::searchBatch(
    const std::vector<std::vector<float>>& queries, int k) const
{
    const int nq = static_cast<int>(queries.size());
    std::vector<std::vector<SearchResult>> out(static_cast<size_t>(nq));

    const int nt = (prop_.n_search_threads <= 0)
                   ? omp_get_max_threads()
                   : prop_.n_search_threads;

#pragma omp parallel for schedule(dynamic, 8) num_threads(nt)
    for (int qi = 0; qi < nq; ++qi) {
        out[static_cast<size_t>(qi)] = search(queries[static_cast<size_t>(qi)], k);
    }
    return out;
}

// ---------------------------------------------------------------------------
// insert
//
// Online insertion flow:
//   1. Encode the vector into 2-plane sign bits (SignQuantizer::encode).
//   2. Acquire exclusive write lock on the graph mutex.
//   3. Allocate a new graph node (SoAGraph::addNode) — assigns new_id.
//   4. Append fp16-encoded vector to raw_flat_.
//      Angular/Cosine metrics: L2-normalize the stored fp16 copy so that
//      dot-product rerank and exact distance comparisons are consistent.
//   5. Finalise the CSR neighbour list to include the new node.
//   6. Use BeamSearcher::route() to find up to max_edges candidate neighbours.
//   7. Score candidates with signDist and sort ascending.
//   8. Prune with AlphaRNGPruner (α-RNG occlusion pruning) to bound out-degree
//      while preserving graph navigability.
//   9. Commit pruned neighbour list with SoAGraph::setNeighbors.
// ---------------------------------------------------------------------------
uint32_t ArcFlareIndex::insert(const std::vector<float>& vec) {
    if (static_cast<int>(vec.size()) < prop_.dimension)
        throw std::invalid_argument("ArcFlareIndex::insert: vector dimension mismatch");
    const int D = prop_.dimension;
    const int words = D / 64;

    // Step 1: 2-plane sign encoding for graph routing.
    std::vector<uint64_t> bq_buf(static_cast<size_t>(words) * 2);
    bq_.encode(vec.data(), bq_buf.data());

    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    uint32_t new_id = graph_->addNode(bq_buf.data());

    raw_flat_.reserve(raw_flat_.size() + static_cast<size_t>(D));
    for (int j = 0; j < D; ++j)
        raw_flat_.push_back(float_to_fp16(vec[j]));
    if (prop_.metric == ArcFlare::MetricType::Angular ||
        prop_.metric == ArcFlare::MetricType::Cosine) {
        uint16_t* h = raw_flat_.data() + static_cast<size_t>(new_id) * D;
        float norm_sq = 0.0f;
        for (int j = 0; j < D; ++j) {
            float f = fp16_to_float(h[j]);
            norm_sq += f * f;
        }
        if (norm_sq > 0.0f) {
            float inv_norm = 1.0f / std::sqrt(norm_sq);
            for (int j = 0; j < D; ++j)
                h[j] = float_to_fp16(fp16_to_float(h[j]) * inv_norm);
        }
    }

    if (graph_->size() > 1) {
        graph_->finalizeCSR();

        auto cand_ids = searcher_.route(bq_buf.data(),
            std::min(prop_.max_edges, static_cast<int>(graph_->size()) - 1),
            *graph_, entry_points_);

        std::vector<std::pair<uint32_t, float>> candidates;
        candidates.reserve(cand_ids.size());
        for (uint32_t cid : cand_ids) {
            if (cid == new_id) continue;
            float d = signDist(graph_->getNodeSign(new_id), graph_->getNodeSign(cid), words, D);
            candidates.push_back({cid, d});
        }
        std::sort(candidates.begin(), candidates.end(),
            [](const auto& a, const auto& b) { return a.second < b.second; });

        auto dist_fn = [&](uint32_t v, uint32_t u) -> float {
            return signDist(graph_->getNodeSign(v), graph_->getNodeSign(u), words, D);
        };
        auto pruned = pruner_.prune(candidates, bq_.tau(), dist_fn);
        graph_->setNeighbors(new_id, pruned);
    } else {
        graph_->finalizeCSR();
    }
    return new_id;
}

// ---------------------------------------------------------------------------
// remove
// ---------------------------------------------------------------------------
void ArcFlareIndex::remove(uint32_t id) {
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    graph_->removeNode(id);
}

// ---------------------------------------------------------------------------
// rebuild
//
// Compacts tombstoned (removed) nodes from the graph and raw_flat_ store.
//
// Steps:
//   1. Build old_to_new mapping: maps each live node's old ID → new contiguous ID.
//      Tombstoned nodes receive sentinel (uint32_t)-1 and are skipped.
//   2. Copy raw_flat_ rows for live nodes only, into a compacted new_flat.
//   3. Call SoAGraph::rebuild() to compact sign bits and CSR neighbour lists,
//      remapping all stored neighbour IDs via old_to_new internally.
//   4. Re-select entry_points from the rebuilt graph (k-means++ style).
// ---------------------------------------------------------------------------
void ArcFlareIndex::rebuild() {
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());

    const size_t N = graph_->size();
    const int D = prop_.dimension;
    // Step 1: Build old→new contiguous ID mapping; skip tombstoned nodes.
    std::vector<uint32_t> old_to_new(N, static_cast<uint32_t>(-1));
    uint32_t next_id = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i) {
        if (!graph_->isTombstone(i)) old_to_new[i] = next_id++;
    }

    std::vector<uint16_t> new_flat(static_cast<size_t>(next_id) * D);
    for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i) {
        if (old_to_new[i] == static_cast<uint32_t>(-1)) continue;
        size_t src_off = static_cast<size_t>(i) * D;
        size_t dst_off = static_cast<size_t>(old_to_new[i]) * D;
        if (src_off + D <= raw_flat_.size()) {
            std::copy(raw_flat_.begin() + static_cast<ptrdiff_t>(src_off),
                      raw_flat_.begin() + static_cast<ptrdiff_t>(src_off + D),
                      new_flat.begin() + static_cast<ptrdiff_t>(dst_off));
        }
    }
    raw_flat_ = std::move(new_flat);

    graph_->rebuild();

    int n_ep = std::min(prop_.n_entry_points, static_cast<int>(graph_->size()));
    entry_points_ = selectEntryPoints(*graph_, n_ep);
}

// ---------------------------------------------------------------------------
// size
// ---------------------------------------------------------------------------
size_t ArcFlareIndex::size() const {
    return graph_->activeCount();
}

// ---------------------------------------------------------------------------
// save / load
//
// Binary file layout (single-file index, fp16 raw vectors):
//
//   [4 bytes]  kPropMagicFp16  = 0xAE17AE18  — fp16 format sentinel
//   [4 bytes]  prop_size       — sizeof(Property) at write time
//   [prop_size bytes]  prop_   — Property struct (dimension, metric, alpha, ...)
//   [variable] SignQuantizer   — serialized rotation matrix + tau/sigma
//   [variable] SoAGraph        — sign bits array + CSR + VectorRecord flat store
//   [4 bytes]  n_ep            — entry point count
//   [n_ep × 4 bytes]  entry_points_
//   [8 bytes]  n_elems         — raw_flat_ element count (uint16_t)
//   [n_elems × 2 bytes]  raw_flat_  — fp16-encoded vector store
//
// Forward compatibility: if stored prop_size > sizeof(Property), the excess
// bytes are seeked over so older code can read files written by newer versions.
//
// kPropMagicFp16 = 0xAE17AE18: chosen to be unlikely as a valid dimension value
// and to indicate the fp16 raw_flat_ format unambiguously.
// ---------------------------------------------------------------------------
static constexpr uint32_t kPropMagicFp16 = 0xAE17AE18u;

static_assert(sizeof(std::streamsize) >= 8, "ArcFlare index I/O assumes 64-bit streamsize");

void ArcFlareIndex::save(const std::string& path) const {
    std::ofstream os(path, std::ios::binary);
    if (!os) throw std::runtime_error("ArcFlareIndex::save: cannot open " + path);

    const uint32_t prop_size = sizeof(prop_);
    os.write(reinterpret_cast<const char*>(&kPropMagicFp16), 4);
    os.write(reinterpret_cast<const char*>(&prop_size),  4);
    os.write(reinterpret_cast<const char*>(&prop_), prop_size);

    bq_.serialize(os);
    graph_->serialize(os);

    uint32_t n_ep = static_cast<uint32_t>(entry_points_.size());
    os.write(reinterpret_cast<const char*>(&n_ep), sizeof(n_ep));
    if (n_ep > 0)
        os.write(reinterpret_cast<const char*>(entry_points_.data()),
                 n_ep * sizeof(uint32_t));

    uint64_t n_elems = static_cast<uint64_t>(raw_flat_.size());
    os.write(reinterpret_cast<const char*>(&n_elems), sizeof(n_elems));
    if (n_elems > 0)
        os.write(reinterpret_cast<const char*>(raw_flat_.data()),
                 static_cast<std::streamsize>(n_elems * sizeof(uint16_t)));

    os.flush();
    if (!os) throw std::runtime_error("ArcFlareIndex::save: write error on " + path);
}

ArcFlareIndex ArcFlareIndex::load(const std::string& path) {
    std::ifstream is(path, std::ios::binary);
    if (!is) throw std::runtime_error("ArcFlareIndex::load: cannot open " + path);

    Property prop;
    memset(&prop, 0, sizeof(prop));
    prop.k_clusters       = 0;
    prop.n_cluster_seeds  = 32;
    prop.seeds_per_cluster = 64;

    uint32_t maybe_magic;
    is.read(reinterpret_cast<char*>(&maybe_magic), 4);
    if (!is) throw std::runtime_error("ArcFlareIndex::load: failed to read header from " + path);

    if (maybe_magic != kPropMagicFp16) {
        throw std::runtime_error(
            "index format mismatch; rebuild the index with the current version");
    }

    {
        uint32_t stored_size;
        is.read(reinterpret_cast<char*>(&stored_size), 4);
        if (!is) throw std::runtime_error("ArcFlareIndex::load: failed to read prop_size from " + path);
        const uint32_t read_size = std::min(stored_size, static_cast<uint32_t>(sizeof(prop)));
        is.read(reinterpret_cast<char*>(&prop), read_size);
        if (!is) throw std::runtime_error("ArcFlareIndex::load: failed to read property from " + path);
        if (stored_size > static_cast<uint32_t>(sizeof(prop)))
            is.seekg(static_cast<std::streamoff>(stored_size - sizeof(prop)), std::ios::cur);
    }

    if (prop.dimension <= 0 || prop.dimension > 65536)
        throw std::runtime_error("ArcFlareIndex::load: invalid dimension in file");

    SignQuantizer bq;
    bq.deserialize(is);

    auto graph = std::make_unique<SoAGraph>(prop.dimension / 64);
    graph->deserialize(is);

    uint32_t n_ep = 0;
    is.read(reinterpret_cast<char*>(&n_ep), sizeof(n_ep));
    if (!is) throw std::runtime_error("ArcFlareIndex::load: failed to read entry point count");
    if (n_ep > static_cast<uint64_t>(graph->size()))
        throw std::runtime_error("ArcFlareIndex::load: n_ep exceeds graph size (file corrupt?)");
    std::vector<uint32_t> entry_points(n_ep);
    if (n_ep > 0)
        is.read(reinterpret_cast<char*>(entry_points.data()), n_ep * sizeof(uint32_t));

    uint64_t n_elems = 0;
    is.read(reinterpret_cast<char*>(&n_elems), sizeof(n_elems));
    if (!is) throw std::runtime_error("ArcFlareIndex::load: failed to read vec count");
    const uint64_t max_reasonable = static_cast<uint64_t>(prop.dimension) * 20000000ULL;
    if (n_elems > max_reasonable)
        throw std::runtime_error("ArcFlareIndex::load: n_elems exceeds limit (file corrupt?)");
    std::vector<uint16_t> raw_flat(n_elems);
    if (n_elems > 0)
        is.read(reinterpret_cast<char*>(raw_flat.data()),
                static_cast<std::streamsize>(n_elems * sizeof(uint16_t)));

    if (!is)
        throw std::runtime_error("ArcFlareIndex::load: stream error reading " + path);

    return ArcFlareIndex(prop, std::move(bq), std::move(graph),
                      std::move(entry_points), std::move(raw_flat));
}

// ---------------------------------------------------------------------------
// selectEntryPoints
//
// Selects n graph entry points using an approximate k-means++ strategy:
//   1. Pick a random non-tombstoned node as the first entry point.
//   2. Repeatedly sample up to 200 random candidates.
//      For each candidate, compute its minimum sign distance to the already-
//      selected set.  Select the candidate with the highest minimum distance
//      (maximally spread from existing entry points).
//   3. Repeat until n entry points are selected.
//
// This ensures entry points are well-distributed across the graph, providing
// good seeding coverage for beam search across diverse query directions.
// The 200-candidate limit makes the selection O(n × 200) rather than O(n × N).
// ---------------------------------------------------------------------------
std::vector<uint32_t> ArcFlareIndex::selectEntryPoints(
    const SoAGraph& graph, int n, uint32_t seed)
{
    if (n <= 0 || graph.size() == 0) return {};

    const int words = graph.words();
    const int D = words * 64;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> pick(
        0, static_cast<uint32_t>(graph.size()) - 1);

    std::vector<uint32_t> selected;
    selected.reserve(static_cast<size_t>(n));

    for (int attempt = 0; attempt < 1000 && selected.empty(); ++attempt) {
        uint32_t c = pick(rng);
        if (!graph.isTombstone(c)) selected.push_back(c);
    }
    if (selected.empty()) return {};

    while (static_cast<int>(selected.size()) < n) {
        const int cand_size = std::min(200, static_cast<int>(graph.activeCount()));
        if (cand_size == 0) break;
        float best_min_dist = -1.0f;
        uint32_t best_id = selected[0];

        for (int t = 0; t < cand_size; ++t) {
            uint32_t c = pick(rng);
            if (graph.isTombstone(c)) continue;

            bool already = false;
            for (uint32_t s : selected) {
                if (s == c) { already = true; break; }
            }
            if (already) continue;

            float min_d = std::numeric_limits<float>::infinity();
            for (uint32_t s : selected) {
                float d = signDist(graph.getNodeSign(s), graph.getNodeSign(c), words, D);
                if (d < min_d) min_d = d;
            }
            if (min_d > best_min_dist) {
                best_min_dist = min_d;
                best_id = c;
            }
        }
        if (best_min_dist < 0.0f) break;
        selected.push_back(best_id);
    }
    return selected;
}

// ---------------------------------------------------------------------------
// buildGlobalLUT — Stage-A: global PQ (K=256) per-query LUT
//
// Builds a M×256 float LUT for scoring all nodes via the global PQ codebook.
// Flow:
//   1. For angular metrics, L2-normalize the query.
//   2. Zero-pad to d_eff_ and apply SRHT (ensures isotropy in PQ space).
//   3. Call build_tier2_lut_fast_m: computes LUT[m][k] = q_rot·c[m][k] (IP)
//      using the transposed global PQ codebook.
//   4. Return ||q_rot||² for use in the L2² = ||q||² + ||x||² - 2·IP formula.
// ---------------------------------------------------------------------------
float ArcFlareIndex::buildGlobalLUT(const std::vector<float>& query, float* lut,
                                 SearchContext& ctx) const {
    if (!has_global_pq_)
        throw std::runtime_error("buildGlobalLUT: index has no global PQ tier");
    const int D      = (d_eff_ > 0) ? d_eff_ : prop_.dimension;
    const int M_PQ   = (m_pq_ > 0) ? m_pq_ : 16;
    const int D_orig = (int)query.size();

    const float* q_src = query.data();
    if (is_angular_) {
        ctx.q_norm_lut.assign(query.begin(), query.begin() + std::min(D_orig, D));
        float n2 = 0.f;
        for (float x : ctx.q_norm_lut) n2 += x * x;
        if (n2 > 1e-12f) { float inv = 1.f/std::sqrt(n2); for (float& x : ctx.q_norm_lut) x *= inv; }
        q_src = ctx.q_norm_lut.data();
    }

    ctx.q_padded_lut.assign(static_cast<size_t>(D), 0.f);
    std::copy(q_src, q_src + std::min(D_orig, D), ctx.q_padded_lut.begin());
    ctx.q_rot_lut.resize(static_cast<size_t>(D));
    srht_->apply(ctx.q_padded_lut.data(), ctx.q_rot_lut.data());

    build_tier2_lut_fast_m(ctx.q_rot_lut.data(), M_PQ,
                           global_pq_codebook_T_.data(), lut);

    float q_norm_sq = 0.f;
    for (int d = 0; d < D; ++d) q_norm_sq += ctx.q_rot_lut[d] * ctx.q_rot_lut[d];
    return q_norm_sq;
}

float ArcFlareIndex::globalPQDist(uint32_t node_id, const float* lut, float q_norm_sq) const {
    const int M_PQ = (m_pq_ > 0) ? m_pq_ : 16;
    const uint8_t* codes = global_codes_.data() + (size_t)node_id * M_PQ;
    float ip = tier2_adc_pq_m(lut, codes, M_PQ);
    return q_norm_sq + global_pq_norm_sq_[node_id] - 2.0f * ip;
}

// ---------------------------------------------------------------------------
// buildGlobalLUT16 — RoutingPQ (K=16) per-query uint8 batch LUT
//
// Builds the packed uint8 RoutingPQLUT used by gpq4_batch_ip (vpshufb kernel).
// The LUT encodes M×16 scores (one per subspace centroid) as uint8 values so
// that a single _mm_shuffle_epi8 / vpshufb instruction scores all 16 centroids
// for one neighbor across M subspaces in parallel.
//
// Flow:
//   1. For angular metrics, L2-normalize and zero-pad to d_eff_.
//   2. Apply SRHT to rotate into PQ space (same rotation used at encode time).
//   3. If dist_lut:
//        gpq4_dist_table: accumulate ||q_sub - c||² per subspace per centroid.
//        Avoids per-neighbor ||x||² lookup; scoring is a single LUT gather.
//      Else:
//        gpq4_ip_table: compute q_rot·c[m][k] inner products.
//        Per-neighbor L2 = ||q||² + ||x||² - 2·IP requires routing_pq_norm_sq_.
//   4. gpq4_build_lut: quantise float table → uint8 LUT with bias/scale.
//   5. Return ||q_rot||² for the IP-mode L2² formula.
// ---------------------------------------------------------------------------
float ArcFlareIndex::buildGlobalLUT16(const std::vector<float>& query,
                                   RoutingPQLUT& lut,
                                   SearchContext& ctx,
                                   float* ip_out, bool dist_lut) const {
    const int D      = (d_eff_ > 0) ? d_eff_ : prop_.dimension;
    const int M_PQ   = routingPQM();
    const int D_sub  = (M_PQ > 0) ? D / M_PQ : 8;
    const int D_orig = (int)query.size();

    const float* q_src = query.data();
    if (is_angular_) {
        ctx.q_norm_lut.assign(query.begin(), query.begin() + std::min(D_orig, D));
        float n2 = 0.f;
        for (float x : ctx.q_norm_lut) n2 += x * x;
        if (n2 > 1e-12f) { float inv = 1.f/std::sqrt(n2); for (float& x : ctx.q_norm_lut) x *= inv; }
        q_src = ctx.q_norm_lut.data();
    }
    ctx.q_padded_lut.assign(static_cast<size_t>(D), 0.f);
    std::copy(q_src, q_src + std::min(D_orig, D), ctx.q_padded_lut.begin());
    ctx.q_rot_lut.resize(static_cast<size_t>(D));
    srht_->apply(ctx.q_padded_lut.data(), ctx.q_rot_lut.data());

    ctx.routing_pq_ip_scratch.resize((size_t)M_PQ * ROUTING_PQ_K);
    if (dist_lut) {
        gpq4_dist_table(ctx.q_rot_lut.data(), M_PQ, routing_pq_codebook_T_.data(), D_sub, ctx.routing_pq_ip_scratch.data());
    } else {
        gpq4_ip_table(ctx.q_rot_lut.data(), M_PQ, routing_pq_codebook_T_.data(), D_sub, ctx.routing_pq_ip_scratch.data());
    }
    gpq4_build_lut(ctx.routing_pq_ip_scratch.data(), M_PQ, lut);
    if (ip_out) std::copy(ctx.routing_pq_ip_scratch.begin(), ctx.routing_pq_ip_scratch.end(), ip_out);

    float q_norm_sq = 0.f;
    for (int d = 0; d < D; ++d) q_norm_sq += ctx.q_rot_lut[d] * ctx.q_rot_lut[d];
    return q_norm_sq;
}

// graphLocalityStats: returns (mean_id_gap, mean_degree) over the live CSR.
// mean_id_gap is the average |u - v| across all directed edges; lower values
// indicate better sequential memory access patterns during beam traversal.
std::pair<double,double> ArcFlareIndex::graphLocalityStats() const {
    const size_t N = graph_->size();
    double sum_gap = 0.0, sum_deg = 0.0; size_t cnt = 0;
    for (uint32_t i = 0; i < (uint32_t)N; ++i) {
        if (graph_->isTombstone(i)) continue;
        auto nbrs = graph_->getNeighbors(i);
        sum_deg += (double)nbrs.size();
        for (size_t k = 0; k < nbrs.size(); ++k) {
            uint32_t u = nbrs[k];
            sum_gap += (u > i) ? (double)(u - i) : (double)(i - u);
            ++cnt;
        }
    }
    return { cnt ? sum_gap / cnt : 0.0, N ? sum_deg / N : 0.0 };
}

// ---------------------------------------------------------------------------
// reorderForLocality
//
// Re-numbers all node IDs to improve sequential memory access during beam search.
// Requires a tombstone-free graph (call rebuild() first).
//
// Three reordering strategies:
//
// BFS (default):
//   Traverse from entry_points in breadth-first order.  Nodes visited together
//   during typical queries receive adjacent IDs, improving cache hit rates when
//   iterating neighbour lists.
//
// RCM (Reverse Cuthill-McKee):
//   Start from the minimum-degree node; expand in BFS order sorted by degree
//   (lower-degree neighbours first), then reverse the resulting permutation.
//   Minimises graph bandwidth — the maximum |u - v| over all edges.  Good for
//   reducing L2 cache misses when the graph has high-degree hubs.
//
// GORDER (window-based greedy):
//   Maintains a sliding window of W=5 recently placed nodes.  At each step,
//   selects the unplaced candidate with the highest number of shared neighbours
//   with the current window.  Greedily maximises neighbor co-locality within
//   the window, improving cache reuse for the typical beam traversal pattern
//   without the high cost of SGD-based methods.
//
// After computing the permutation (o2n), all data stores are reordered to match:
//   - SoAGraph (sign bits, CSR, VectorRecord) via graph_->applyPermutation
//   - raw_flat_, routing_pq_codes_, routing_pq_norm_sq_  (raw vector store)
//   - global_codes_, global_pq_norm_sq_  (global PQ codes, if present)
//   - sq8_codes_, sq8_max_, sq8_norm_  (SQ8 int8 codes, if present)
//   - entry_points_ and id_to_external_ mapping
//   - SoAGraph RoutingPQ contiguous store (rebuilt from reordered codes)
// ---------------------------------------------------------------------------
void ArcFlareIndex::reorderForLocality(ReorderMode mode) {
    const size_t N = graph_->size();
    if (N == 0) return;
    if (graph_->hasTombstones())
        throw std::runtime_error("reorderForLocality: rebuild() to compact tombstones first");

    std::vector<uint32_t> o2n(N, UINT32_MAX);
    uint32_t next_id = 0;
    auto place = [&](uint32_t old_id) {
        if (o2n[old_id] == UINT32_MAX) { o2n[old_id] = next_id++; return true; }
        return false;
    };

    if (mode == ReorderMode::GORDER) {
        const int W = 5;
        std::vector<uint32_t> order; order.reserve(N);
        uint32_t seed = 0, best_deg = 0;
        for (uint32_t i = 0; i < (uint32_t)N; ++i) {
            uint32_t d = graph_->neighborCount(i);
            if (d > best_deg) { best_deg = d; seed = i; }
        }
        std::vector<uint8_t> in_window(N, 0);
        std::vector<int>     gain(N, 0);
        std::vector<uint32_t> cand;
        auto add_to_window = [&](uint32_t x) {
            in_window[x] = 1;
            for (uint32_t u : graph_->getNeighbors(x)) {
                if (u >= N || o2n[u] != UINT32_MAX) continue;
                if (gain[u] == 0) cand.push_back(u);
                ++gain[u];
            }
        };
        auto remove_from_window = [&](uint32_t x) {
            in_window[x] = 0;
            for (uint32_t u : graph_->getNeighbors(x)) {
                if (u >= N || o2n[u] != UINT32_MAX) continue;
                if (gain[u] > 0) --gain[u];
            }
        };
        std::vector<uint32_t> window;
        place(seed); order.push_back(seed); add_to_window(seed); window.push_back(seed);
        for (size_t step = 1; step < N; ++step) {
            uint32_t best = UINT32_MAX; int bg = -1;
            for (uint32_t c : cand) {
                if (o2n[c] != UINT32_MAX) continue;
                if (gain[c] > bg) { bg = gain[c]; best = c; }
            }
            if (best == UINT32_MAX) {
                for (uint32_t i = 0; i < (uint32_t)N; ++i) if (o2n[i] == UINT32_MAX) { best = i; break; }
            }
            place(best); order.push_back(best);
            if ((int)window.size() == W) { remove_from_window(window.front());
                                           window.erase(window.begin()); }
            add_to_window(best); window.push_back(best);
            if ((step & 1023) == 0) {
                cand.erase(std::remove_if(cand.begin(), cand.end(),
                    [&](uint32_t c){ return o2n[c] != UINT32_MAX || gain[c] == 0; }), cand.end());
            }
        }
    } else {
        std::vector<uint32_t> queue; queue.reserve(N);
        auto push = [&](uint32_t old_id){ if (place(old_id)) queue.push_back(old_id); };
        if (mode == ReorderMode::RCM) {
            uint32_t seed = 0, mind = UINT32_MAX;
            for (uint32_t i = 0; i < (uint32_t)N; ++i) {
                uint32_t d = graph_->neighborCount(i);
                if (d < mind) { mind = d; seed = i; }
            }
            push(seed);
            for (size_t head = 0; head < queue.size(); ++head) {
                uint32_t x = queue[head];
                std::vector<uint32_t> nb;
                for (uint32_t u : graph_->getNeighbors(x)) if (u < N && o2n[u] == UINT32_MAX) nb.push_back(u);
                std::sort(nb.begin(), nb.end(), [&](uint32_t a, uint32_t b){
                    return graph_->neighborCount(a) < graph_->neighborCount(b); });
                for (uint32_t u : nb) push(u);
            }
        } else {
            for (uint32_t ep : entry_points_) if (ep < N) push(ep);
            if (next_id == 0) push(0);
            for (size_t head = 0; head < queue.size(); ++head) {
                uint32_t x = queue[head];
                for (uint32_t u : graph_->getNeighbors(x)) if (u < N) push(u);
            }
        }
        for (uint32_t i = 0; i < (uint32_t)N; ++i) if (o2n[i] == UINT32_MAX) o2n[i] = next_id++;
        if (mode == ReorderMode::RCM) {
            for (uint32_t i = 0; i < (uint32_t)N; ++i) o2n[i] = (uint32_t)(N - 1) - o2n[i];
        }
    }

    graph_->applyPermutation(o2n);

    auto permute_rows = [&](auto& vec, size_t stride) {
        if (vec.empty()) return;
        using T = typename std::decay_t<decltype(vec)>::value_type;
        std::vector<T> nv(vec.size());
        for (uint32_t i = 0; i < (uint32_t)N; ++i)
            std::memcpy(&nv[(size_t)o2n[i] * stride], &vec[(size_t)i * stride], stride * sizeof(T));
        vec.swap(nv);
    };
    permute_rows(raw_flat_,          (size_t)dEff());
    permute_rows(routing_pq_codes_,        (size_t)routingPQM());
    permute_rows(routing_pq_norm_sq_,      1);
    if (has_global_pq_) { permute_rows(global_codes_, (size_t)m_pq_); permute_rows(global_pq_norm_sq_, 1); }
    if (has_sq8_) { permute_rows(sq8_codes_, (size_t)sq8_dim_align_); permute_rows(sq8_max_, 1); permute_rows(sq8_norm_, 1); }

    for (auto& ep : entry_points_) if (ep < N) ep = o2n[ep];
    coarse_entry_points_ = entry_points_;
    cluster_members_.clear();
    cluster_neighbors_.clear();
    cluster_members_once_ = std::make_unique<std::once_flag>();

    if (has_routing_pq_)
        graph_->buildRoutingPQ(routingPQM(), routing_pq_codes_.data(), routing_pq_norm_sq_.data());

    std::vector<uint32_t> prev_ext = id_to_external_;
    id_to_external_.assign(N, 0);
    for (uint32_t old_i = 0; old_i < (uint32_t)N; ++old_i) {
        uint32_t ext = prev_ext.empty() ? old_i : prev_ext[old_i];
        id_to_external_[o2n[old_i]] = ext;
    }
}

// Diagnostic: rotate a raw query through SRHT
void ArcFlareIndex::rotateForDiag(const float* q, int q_dim, float* out) const {
    const int D = (d_eff_ > 0) ? d_eff_ : prop_.dimension;
    std::vector<float> padded(static_cast<size_t>(D), 0.f);
    std::copy(q, q + std::min(q_dim, D), padded.begin());
    srht_->apply(padded.data(), out);
}

// ---------------------------------------------------------------------------
// search (full multi-tier ADC path)
//
// Implements the complete ArcFlare search pipeline:
//
// Phase 1 — Query setup:
//   Angular: L2-normalize the query.  Zero-pad to d_eff_.  Apply SRHT to rotate
//   into PQ space (same transform applied at build time; ensures that sign-bit
//   and PQ encodings are comparable with the query representation).
//
// Phase 2 — Coarse routing:
//   KMeans::nearest_2level or nearest_public → active_cid (primary cluster).
//   Selects n_probe nearest clusters for multi-probe seeding.
//
// Phase 3 — ADC query state (non-coarse path):
//   compute_residual_and_tier1: q_res = q_rot - centroid; encode q_res as int8
//   (scaled by 127/max) for asymmetric distance computation (Tier-1 ADC).
//   q_sum = Σ q_int8[i] is pre-computed for the VNNI 2·sum_pos - q_sum trick.
//
// Phase 4 — Visited set:
//   versioned_vis: uint16 version-stamped array; no memset between queries.
//   bitset: 1-bit flat array; requires N/64 word zeroing per query.
//
// Phase 5 — RoutingPQ LUT (batch path):
//   buildGlobalLUT16 builds the M×16 uint8 LUT used by gpq4_batch_ip.
//   dist_lut mode: LUT already encodes L2² so no per-neighbor norm lookup.
//
// Phase 6 — SQ8 encoding (if enabled):
//   sq8_encode_sym encodes q_rot to symmetric int8 (max-abs scale, [-127,127]).
//   Used as a cheaper scoring stage before exact fp16 rerank.
//
// Phase 7 — Seeding:
//   graph_entry mode: score entry_points_ directly and enqueue into BeamPool.
//   Standard mode: score cluster members from n_probe clusters using coarse_dist
//   (RoutingPQ) or ADC tier-2.  Sort and insert top seeds into BeamPool/cand_q.
//
// Phase 8 — Beam loop (use_batch path, BeamPool):
//   Pop the best node from BeamPool → prefetch its RoutingPQ block and neighbours.
//   For each block of 16 neighbours: gpq4_batch_ip scores all 16 with one vpshufb.
//   dist_lut: insert score directly.  IP path: L2 = q_ns + nsq - 2·IP.
//   SQ8 path: replace RoutingPQ scoring with dot_s8_s8 VNNI for all neighbours.
//   Early termination: stop if frontier distance > (1 + term_eps) × d_k.
//
// Phase 8 — Beam loop (cand_q path, non-batch):
//   Priority queue with gamma_enq / gamma_term gates.  Per-neighbor:
//   maybe_rebuild_adc swaps the cached ADC state when the centroid changes.
//   tier1_adc_fast_d: VNNI/AVX2 sign-bit ADC with RABITQ_SCALE correction.
//   Neighbours grouped by centroid_id and sorted to minimize ADC state swaps.
//
// Phase 9 — Exact rerank:
//   SQ8 pre-filter (if rerank_sq8 > 0): rescore with dot_s8_s8 and trim pool.
//   Angular expansion: traverse neighbours of top-200 results to find missed
//   true neighbours (necessary because angular space clusters are sparse).
//   Final: l2_sq_f32_fp16 for each surviving candidate → partial_sort → top-k.
//
// Phase 10 — ID remapping:
//   If id_to_external_ is non-empty (set by reorderForLocality), translate
//   internal permuted IDs back to the original user-visible external IDs.
// ---------------------------------------------------------------------------
SearchParameters ArcFlareIndex::buildLegacyParams(int k, float gamma_enq, float gamma_term,
        int rerank_factor, int max_visits) const {
    SearchParameters p;
    p.k = k; p.gamma_enq = gamma_enq; p.gamma_term = gamma_term;
    p.rerank_factor = rerank_factor; p.max_visits = max_visits;
    const auto& c = searchConfig();
    p.ef = c.ef; p.rerank_n = c.rerank_n; p.refine_mult = c.refine_mult;
    p.rerank_sq8 = c.rerank_sq8; p.n_cluster_probe = c.n_cluster_probe; p.seeds = c.seeds;
    p.seed_cap_topk = c.seed_cap_topk; p.term_eps = c.term_eps; p.term_eps_fp16 = c.term_eps_fp16;
    p.k_prime_factor    = searcher_.k_prime_factor;
    p.n_cluster_seeds   = prop_.n_cluster_seeds;
    p.seeds_per_cluster = prop_.seeds_per_cluster;
    p.n_probe           = 0;
    return p;
}

std::vector<SearchResult> ArcFlareIndex::search(const std::vector<float>& query, int k,
        float gamma_enq, float gamma_term, int rerank_factor, int max_visits) const {
    SearchParameters p = buildLegacyParams(k, gamma_enq, gamma_term, rerank_factor, max_visits);
    SearchContextGuard g(*ctx_pool_);
    return search(query, p, *g);
}

std::vector<SearchResult> ArcFlareIndex::search(const std::vector<float>& query,
        const SearchParameters& params, SearchContext& ctx) const
{
    int   k             = params.k;
    float gamma_enq     = params.gamma_enq;
    float gamma_term    = params.gamma_term;
    int   rerank_factor = params.rerank_factor;
    int   max_visits    = params.max_visits;

    if (!has_multi_tier_)
        throw std::runtime_error("search: call buildIndex() first");
    if (static_cast<int>(query.size()) < prop_.dimension)
        throw std::invalid_argument("search: query dimension mismatch");

    AF_T0();

    const int k_beam = (rerank_factor > 1) ? k * rerank_factor : k;
    const int k_out  = k;

    const int D     = (d_eff_ > 0) ? d_eff_ : prop_.dimension;
    const int M_PQ  = (m_pq_ > 0) ? m_pq_ : 16;
    const int D_orig = (int)query.size();

    const bool use_batch_e  = hasRoutingPQ() && cfg_.batch_routing;
    const bool use_global_e = (has_global_pq_ && cfg_.use_global_routing) && !use_batch_e;
    const bool use_coarse_e = use_batch_e || use_global_e;

    // --- Phase 1: Query setup ---
    // Angular: L2-normalize so inner products equal cosines.
    const float* q_src = query.data();
    if (is_angular_) {
        ctx.q_normalized.assign(query.begin(), query.begin() + std::min(D_orig, D));
        float norm2 = 0.f;
        for (float x : ctx.q_normalized) norm2 += x * x;
        if (norm2 > 1e-12f) {
            float inv = 1.f / std::sqrt(norm2);
            for (float& x : ctx.q_normalized) x *= inv;
        }
        q_src = ctx.q_normalized.data();
    }

    // Zero-pad to d_eff_ so SRHT sees the expected dimension.
    ctx.q_padded.assign(static_cast<size_t>(D), 0.f);
    std::copy(q_src, q_src + std::min(D_orig, D), ctx.q_padded.begin());
    const float* q_ptr = ctx.q_padded.data();

    // Apply SRHT: diag × WHT × (1/√D) rotation into PQ space.
    ctx.q_rot.resize(static_cast<size_t>(D));
    AF_MARK();
    srht_->apply(q_ptr, ctx.q_rot.data());
    AF_SUB(srht);

    // --- Phase 2: Coarse cluster routing ---
    // nearest_2level uses two-level quantizer for multi-probe;
    // nearest_public uses single nearest cluster (cheaper, used in non-coarse path).
    const int n_cluster_probe = params.n_cluster_probe;
    uint32_t active_cid = use_coarse_e ? kmeans_->nearest_2level(ctx.q_rot.data(), n_cluster_probe)
                                       : kmeans_->nearest_public(ctx.q_rot.data());
    ctx.q_res.resize(static_cast<size_t>(D));

    // --- Phase 3: Tier-1 ADC query state ---
    // compute_residual_and_tier1: q_res = q_rot - centroid[active_cid],
    // then encodes q_res into int8 (127/max scale) for asymmetric distance.
    // q_sum = Σ q_int8[i]; used to recover signed dot from unsigned VNNI:
    //   signed_dot = 2 * sum_pos_bits - q_sum.
    if (static_cast<int>(ctx.adc.q_int8.size()) < D)
        ctx.adc.q_int8.assign(static_cast<size_t>(D), int8_t(0));
    AsymDistQueryState& adc = ctx.adc;
    adc.q_norm_sq = 0.f; adc.q_norm = 0.f; adc.q_sum = 0;
    float q_norm_sq = 0.f;
    if (!use_coarse_e) {
        compute_residual_and_tier1(
            ctx.q_rot.data(), kmeans_->centroid(active_cid), D,
            ctx.q_res.data(), adc.q_norm_sq, adc.q_int8.data(), adc.q_sum);
        adc.q_norm = std::sqrt(adc.q_norm_sq);
        q_norm_sq = adc.q_norm_sq;
    }
    const float inv_sqrt_D = 1.f / std::sqrt((float)D);

    const uint32_t initial_cid = active_cid;
    if (!use_coarse_e)
        ctx.q_res_init.assign(ctx.q_res.begin(), ctx.q_res.end());
    const float q_norm_sq_initial = q_norm_sq;

    std::shared_lock<std::shared_mutex> lock(graph_->mutex());
    const size_t N = graph_->size();

    const int n_probe_param = params.n_probe;
    // Build cluster membership and cluster-neighbourhood tables once per index load.
    // Protected by std::call_once to be thread-safe for concurrent search() calls.
    // cluster_members_[cid]: list of node IDs assigned to cluster cid.
    // cluster_neighbors_[cid]: nearest CLUSTER_NBRS other clusters to cid
    //   (used for multi-probe seeding to cover n_probe neighbouring clusters).
    std::call_once(*cluster_members_once_, [this, N, n_probe_param]() {
        const uint32_t K = kmeans_->num_clusters();
        const int Dim    = prop_.dimension;

        cluster_members_.resize(K);
        for (size_t i = 0; i < N; ++i) {
            if (graph_->isTombstone(static_cast<uint32_t>(i))) continue;
            uint32_t cid = graph_->getRecordConstView(static_cast<uint32_t>(i)).centroid_id();
            if (cid < K)
                cluster_members_[cid].push_back(static_cast<uint32_t>(i));
        }

        const int default_nbrs = is_angular_ ? 20 : 4;
        const int CLUSTER_NBRS = std::max(default_nbrs, n_probe_param);
        cluster_neighbors_.resize(K);
        using CD = std::pair<float, uint32_t>;
        std::vector<CD> dists;
        dists.reserve(K);
        for (uint32_t c = 0; c < K; ++c) {
            const float* cc = kmeans_->centroid(c);
            dists.clear();
            for (uint32_t c2 = 0; c2 < K; ++c2) {
                if (c2 == c) continue;
                const float* cc2 = kmeans_->centroid(c2);
                float d2 = KMeansCentering::l2sq(cc, cc2, Dim);
                dists.push_back({d2, c2});
            }
            int take = std::min((int)dists.size(), CLUSTER_NBRS);
            std::partial_sort(dists.begin(), dists.begin() + take, dists.end());
            cluster_neighbors_[c].resize(static_cast<size_t>(take));
            for (int i = 0; i < take; ++i)
                cluster_neighbors_[c][i] = dists[i].second;
        }

        kmeans_->buildCoarseQuantizer();
    });

    using Entry = std::pair<float, uint32_t>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> cand_q;
    std::priority_queue<float> dk_tracker;
    BeamPool& lp = ctx.lp;
    ctx.results.clear();
    if (ctx.results.capacity() < static_cast<size_t>(k_beam * 30))
        ctx.results.reserve(static_cast<size_t>(k_beam * 30));
    auto& results = ctx.results;

    // --- Phase 4: Visited set initialisation ---
    // versioned_vis: increment vis_cur; a node is visited iff vis_ver[id]==vis_cur.
    //   Avoids zeroing the full array each query; wrap-around zeroes and resets.
    // bitset: zero N/64 uint64 words; simple and cache-friendly for small N.
    const bool use_versioned_vis = cfg_.versioned_vis;
    if (use_versioned_vis) {
        if (ctx.vis_ver.size() < N) ctx.vis_ver.assign(N, 0);
        if (++ctx.vis_cur == 0) {
            std::fill(ctx.vis_ver.begin(), ctx.vis_ver.end(), uint16_t(0));
            ctx.vis_cur = 1;
        }
    } else {
        ctx.vis.assign((N + 63) / 64, 0ULL);
    }
    const uint16_t vis_cur = ctx.vis_cur;
    uint16_t* __restrict vis_ver = ctx.vis_ver.data();
    auto is_visited = [&](uint32_t id) -> bool {
        return use_versioned_vis ? (vis_ver[id] == vis_cur)
                                 : ((ctx.vis[id >> 6] >> (id & 63)) & 1ULL);
    };
    auto mark_visited = [&](uint32_t id) {
        if (use_versioned_vis) vis_ver[id] = vis_cur;
        else                   ctx.vis[id >> 6] |= 1ULL << (id & 63);
    };
    float d_k = std::numeric_limits<float>::infinity();

    const size_t visit_budget = (max_visits > 0)
        ? static_cast<size_t>(max_visits)
        : std::numeric_limits<size_t>::max();
    size_t n_visits = 0;

    const int ef_env = params.ef;
    int lp_ef = (ef_env > 0) ? ef_env
              : (max_visits > 0 ? std::max(k_beam * 2, max_visits)
                                : 4096);
    if (lp_ef < k_out) lp_ef = k_out;
    if (use_batch_e) lp.reset(lp_ef);

    int adc_cache_hand = 1;
    if (!use_coarse_e) {
        ctx.adc_int8.resize(static_cast<size_t>(ASYMDIST_SLOTS) * static_cast<size_t>(D));
        for (auto& m : ctx.adc_meta) m.cid = UINT32_MAX;
        ctx.adc_meta[0] = {active_cid, adc.q_norm_sq, adc.q_norm, adc.q_sum};
        std::memcpy(ctx.adc_int8.data(), adc.q_int8.data(), static_cast<size_t>(D));
    }

    // adc_dist: Tier-1 asymmetric distance estimate using RaBitQ scaling.
    //   t1 = Σ q_int8[i] * sign_x[i]  (tier1_adc_fast_d via VNNI/AVX2)
    //   IP_est = ||q|| * ||x|| * √(π/2) * t1 / (127 * √D)
    //   dist²  = ||q||² + ||x||² - 2 * IP_est
    // RABITQ_SCALE = √(π/2) ≈ 1.2533 corrects for the expected magnitude of a
    // 1-bit sign encoding of a Gaussian-distributed rotated component.
    auto adc_dist = [&](const VectorRecordConstView& rec) -> float {
        float norm_x = fp16_to_float(rec.norm_fp16());
        float t1 = tier1_adc_fast_d(adc.q_int8.data(), rec.tier1(), adc.q_sum, D);
        float t1_ip = adc.q_norm * norm_x * RABITQ_SCALE * t1 * inv_sqrt_D / 127.f;
        return adc.q_norm_sq + norm_x * norm_x - 2.0f * t1_ip;
    };

    // maybe_rebuild_adc: switches the ADC query state when the active centroid changes.
    // ASYMDIST_SLOTS cached states avoid recomputing residuals for recently seen clusters.
    // Cache miss: recompute residual q_rot - centroid[cid] → int8 encoding, then
    // store in a round-robin slot for future reuse within the same query.
    auto maybe_rebuild_adc = [&](uint32_t cid) {
        if (cid == active_cid) return;
        for (int s = 0; s < ASYMDIST_SLOTS; ++s) {
            if (ctx.adc_meta[s].cid == cid) {
                active_cid    = cid;
                q_norm_sq     = ctx.adc_meta[s].q_norm_sq;
                adc.q_norm_sq = ctx.adc_meta[s].q_norm_sq;
                adc.q_norm    = ctx.adc_meta[s].q_norm;
                adc.q_sum     = ctx.adc_meta[s].q_sum;
                std::memcpy(adc.q_int8.data(),
                            ctx.adc_int8.data() + static_cast<size_t>(s) * static_cast<size_t>(D),
                            static_cast<size_t>(D));
                return;
            }
        }
        active_cid = cid;
        compute_residual_and_tier1(
            ctx.q_rot.data(), kmeans_->centroid(active_cid), D,
            ctx.q_res.data(), adc.q_norm_sq, adc.q_int8.data(), adc.q_sum);
        adc.q_norm = std::sqrt(adc.q_norm_sq);
        q_norm_sq = adc.q_norm_sq;
        const int slot = adc_cache_hand;
        adc_cache_hand = (adc_cache_hand + 1) % ASYMDIST_SLOTS;
        ctx.adc_meta[slot] = {cid, adc.q_norm_sq, adc.q_norm, adc.q_sum};
        std::memcpy(ctx.adc_int8.data() + static_cast<size_t>(slot) * static_cast<size_t>(D),
                    adc.q_int8.data(), static_cast<size_t>(D));
    };

    if (!use_coarse_e) {
        ctx.t2_lut.resize(static_cast<size_t>(M_PQ) * 256);
        build_tier2_lut_fast_m(ctx.q_res_init.data(), M_PQ,
                               tier2_codebook_T_.data(),
                               ctx.t2_lut.data());
    }

    const bool use_batch = hasRoutingPQ() && cfg_.batch_routing;
    const bool use_global_pq = (has_global_pq_ && cfg_.use_global_routing) && !use_batch;

    // --- Phase 5: Build routing LUT ---
    // Global PQ (K=256): M×256 float LUT for Stage-A scoring.
    float q_ns_global = 0.f;
    if (use_global_pq) {
        ctx.global_lut.resize(static_cast<size_t>(M_PQ) * 256);
        q_ns_global = buildGlobalLUT(query, ctx.global_lut.data(), ctx);
    }
    // RoutingPQ (K=16): packed uint8 LUT for vpshufb batch scoring.
    // dist_lut mode encodes L2² directly; IP mode needs per-node norm_sq.
    float q_ns_batch = 0.f;
    const bool use_dist_lut = use_batch && cfg_.dist_lut;
    if (use_batch) {
        ctx.batch_ip.resize((size_t)routingPQM() * ROUTING_PQ_K);
        AF_MARK();
        q_ns_batch = buildGlobalLUT16(query, ctx.batch_lut, ctx, ctx.batch_ip.data(), use_dist_lut);
        AF_SUB(lut);
    }
    // --- Phase 6: SQ8 query encoding ---
    // sq8_encode_sym: per-vector max-abs scale → int8 ∈ [-127, 127].
    // q_nsq_sq8 = ||q_rot||² for the SQ8 L2² formula.
    const bool use_sq8 = use_batch && cfg_.use_sq8 && hasSQ8();
    float q_max_sq8 = 0.f, q_nsq_sq8 = 0.f;
    const bool need_sq8_q = (use_sq8 || (params.rerank_sq8 > 0 && use_batch)) && hasSQ8();
    if (need_sq8_q) {
        ctx.q_sq8.assign((size_t)sq8_dim_align_, 0);
        q_max_sq8 = sq8_encode_sym(ctx.q_rot.data(), ctx.q_sq8.data(), D);
        for (int d = 0; d < D; ++d) q_nsq_sq8 += ctx.q_rot[d] * ctx.q_rot[d];
    }
    auto sq8_dist1 = [&](uint32_t id) -> float {
        return sq8Dist(id, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8);
    };
    auto route_dist = [&](uint32_t id) -> float {
        return globalPQDist(id, ctx.global_lut.data(), q_ns_global);
    };
    auto batch_dist1 = [&](uint32_t id) -> float {
        if (use_sq8)      return sq8_dist1(id);
        if (use_dist_lut) return routingPQDistL2(id, ctx.batch_ip.data());
        return routingPQDist(id, ctx.batch_ip.data(), q_ns_batch);
    };
    auto coarse_dist = [&](uint32_t id) -> float {
        return use_batch ? batch_dist1(id) : route_dist(id);
    };
    const bool use_coarse = use_batch || use_global_pq;

    AF_ADD(setup);

    const int coarse_seeds_env = params.seeds;
    const int N_CLUSTER_SEEDS =
        use_coarse ? (coarse_seeds_env > 0 ? coarse_seeds_env : 8)
                   : ((params.n_cluster_seeds > 0) ? params.n_cluster_seeds
                                                   : prop_.n_cluster_seeds);
    const bool batch_angular = is_angular_ && use_coarse;
    const int angular_default = batch_angular ? 1 : 20;
    const int n_probe = (params.n_probe > 0) ? params.n_probe
                                             : (is_angular_ ? angular_default : 3);

    // --- Phase 7: Seeding ---
    // Inserts initial candidates into the beam pool before the main loop.
    //
    // graph_entry mode: score pre-selected entry_points directly; skip cluster routing.
    // Standard mode: probe n_probe nearest clusters, score members with coarse_dist
    //   (RoutingPQ batch dist or ADC tier-2), sort, and insert top seeds.
    //   Angular + seed_cap_topk: use nth_element within each cluster to select
    //   top seeds_per_cluster instead of taking a contiguous prefix — avoids
    //   bias toward nodes ordered early in the cluster members list.
    const bool graph_entry = cfg_.graph_entry;
    if (graph_entry && use_batch) {
        auto& scored = ctx.scored;
        scored.clear();
        for (uint32_t ep : entry_points_) {
            if (ep >= N || graph_->isTombstone(ep)) continue;
            scored.push_back({coarse_dist(ep), ep});
        }
        if (scored.empty() && N > 0) scored.push_back({coarse_dist(0u), 0u});
        std::sort(scored.begin(), scored.end(),
                  [](const SeedScore& a, const SeedScore& b){ return a.score < b.score; });
        for (const auto& s : scored) {
            if (is_visited(s.id)) continue;
            mark_visited(s.id);
            lp.insert(s.id, s.score);
        }
        goto seeds_done;
    }
    {
        auto& probe_clusters = ctx.probe_clusters;
        probe_clusters.clear();
        probe_clusters.push_back(initial_cid);
        if (initial_cid < cluster_neighbors_.size()) {
            for (uint32_t c2 : cluster_neighbors_[initial_cid]) {
                if (static_cast<int>(probe_clusters.size()) >= n_probe) break;
                probe_clusters.push_back(c2);
            }
        }

        auto& scored = ctx.scored;
        scored.clear();
        if (scored.capacity() < static_cast<size_t>(n_probe) * 200)
            scored.reserve(static_cast<size_t>(n_probe) * 200);

        if (is_angular_ && !use_coarse)
            ctx.t2_lut_probe.resize(static_cast<size_t>(M_PQ) * 256);
        for (uint32_t cid_p : probe_clusters) {
            if (cid_p >= cluster_members_.size()) continue;
            const auto& members = cluster_members_[cid_p];
            if (members.empty()) continue;

            if (is_angular_ && !use_coarse) {
                maybe_rebuild_adc(cid_p);
                build_tier2_lut_fast_m(ctx.q_res.data(), M_PQ,
                                       tier2_codebook_T_.data(),
                                       ctx.t2_lut_probe.data());
            }
            const float q_ns  = is_angular_ ? adc.q_norm_sq : q_norm_sq_initial;
            const float* lut_p = is_angular_ ? ctx.t2_lut_probe.data() : ctx.t2_lut.data();
            const bool seed_cap_topk = params.seed_cap_topk;
            const int seed_cap = params.seeds_per_cluster;
            const bool angular_capped =
                is_angular_ && seed_cap > 0 &&
                members.size() > static_cast<size_t>(seed_cap);
            const size_t take = is_angular_
                ? ((angular_capped && !seed_cap_topk)
                       ? static_cast<size_t>(seed_cap)
                       : members.size())
                : std::min(members.size(), static_cast<size_t>(N_CLUSTER_SEEDS));
            if (!use_coarse) {
                for (size_t mi = 0; mi < take; ++mi)
                    if (members[mi] < N) graph_->prefetchRecord(members[mi]);
            } else if (use_batch) {
                for (size_t mi = 0; mi < take; ++mi)
                    if (members[mi] < N) __builtin_prefetch(&routing_pq_norm_sq_[members[mi]], 0, 1);
            }
            const bool stage_topk = angular_capped && seed_cap_topk;
            auto& clus_buf = ctx.clus_buf;
            if (stage_topk) { clus_buf.clear(); clus_buf.reserve(take); }
            for (size_t mi = 0; mi < take; ++mi) {
                uint32_t ep = members[mi];
                if (ep >= N || graph_->isTombstone(ep)) continue;
                float d_approx;
                if (use_coarse) {
                    d_approx = coarse_dist(ep);
                } else {
                    auto rec = graph_->getRecordConstView(ep);
                    float norm_x = fp16_to_float(rec.norm_fp16());
                    float t2_ip  = tier2_adc_pq_m(lut_p, rec.tier2(), M_PQ);
                    d_approx = q_ns + norm_x * norm_x - 2.0f * t2_ip;
                }
                (stage_topk ? clus_buf : scored).push_back({d_approx, ep});
            }
            if (stage_topk) {
                if (clus_buf.size() > static_cast<size_t>(seed_cap)) {
                    std::nth_element(clus_buf.begin(),
                                     clus_buf.begin() + seed_cap,
                                     clus_buf.end(),
                                     [](const SeedScore& a, const SeedScore& b){
                                         return a.score < b.score; });
                    clus_buf.resize(static_cast<size_t>(seed_cap));
                }
                scored.insert(scored.end(), clus_buf.begin(), clus_buf.end());
            }
        }

        if (scored.empty()) {
            for (uint32_t ep : entry_points_) {
                if (ep < N && !graph_->isTombstone(ep)) {
                    scored.push_back({std::numeric_limits<float>::infinity(), ep});
                }
            }
        }

        std::sort(scored.begin(), scored.end(),
                  [](const SeedScore& a, const SeedScore& b){ return a.score < b.score; });

        if (rebuild_max_seeds_ > 0 &&
            static_cast<int>(scored.size()) > rebuild_max_seeds_)
            scored.resize(static_cast<size_t>(rebuild_max_seeds_));

        {
            for (const auto& s : scored) {
                if (is_visited(s.id)) continue;
                mark_visited(s.id);
                float d;
                if (use_coarse) {
                    d = s.score;
                } else {
                    auto rec = graph_->getRecordConstView(s.id);
                    maybe_rebuild_adc(rec.centroid_id());
                    d = adc_dist(rec);
                }
                if (use_batch) lp.insert(s.id, d);
                else           cand_q.push({d, s.id});
                graph_->prefetchOffset(s.id);
            }

            if (is_angular_ && !use_coarse) {
                build_tier2_lut_fast_m(ctx.q_res_init.data(), M_PQ,
                                       tier2_codebook_T_.data(),
                                       ctx.t2_lut.data());
                maybe_rebuild_adc(initial_cid);
            }
        }
    }

seeds_done:
    AF_ADD(seed);

    // --- Phase 8: Beam loop ---
    if (use_batch) {
        // RoutingPQ batch beam loop.
        // Each iteration pops the nearest unvisited node, scores all its
        // neighbours in blocks of 16 using gpq4_batch_ip (single vpshufb per block),
        // and inserts unvisited neighbours into the sorted BeamPool.
        //
        // Early termination (term_eps path):
        //   Stop when the frontier distance exceeds (1+term_eps) × d_{k_out-1}.
        //   Works because BeamPool is a sorted array: once the best remaining
        //   candidate is already worse than the k-th result by this margin, no
        //   further improvement is possible.
        //
        // fp16 gate (term_eps_fp16):
        //   Compute exact fp16 L2 of the frontier node; stop if it already
        //   exceeds the k-th fp16 distance by (1+term_eps_fp16).  Provides a
        //   tighter gate when routing PQ distances under-estimate true distances.
        const bool use_packed = graph_->hasPackedNodes();
        const bool has_tomb = graph_->hasTombstones();
        const float term_eps = params.term_eps;
        const float term_coeff = 1.0f + term_eps;
        const float term_eps_fp16 = params.term_eps_fp16;
        const bool use_fp16_gate = (term_eps_fp16 >= 0.0f) && use_batch && !raw_flat_.empty();
        const float term_coeff_fp16 = 1.0f + term_eps_fp16;
        std::priority_queue<float> dk_fp16;
        auto exact_fp16 = [&](uint32_t id) -> float {
            if ((size_t)id * D + D > raw_flat_.size()) return std::numeric_limits<float>::max();
            return l2_sq_f32_fp16(q_ptr, raw_flat_.data() + (size_t)id * D, D);
        };
        while (lp.has_next()) {
            float dx = lp.data_[lp.cur_].dist;
            if (term_eps >= 0.0f && lp.size_ >= k_out &&
                dx > term_coeff * lp.data_[k_out - 1].dist)
                break;
            uint32_t frontier_id = BeamPool::rawid(lp.data_[lp.cur_].id);
            float dxf = 0.f;
            if (use_fp16_gate) {
                dxf = exact_fp16(frontier_id);
                if ((int)dk_fp16.size() >= k_out && dxf > term_coeff_fp16 * dk_fp16.top())
                    break;
            }
            uint32_t x = lp.pop();
            if (lp.cur_ < lp.size_) {
                uint32_t nxt = BeamPool::rawid(lp.data_[lp.cur_].id);
                graph_->prefetchRoutingPQ(nxt);
                if (use_packed) graph_->prefetchPackedNode(nxt);
                else            graph_->prefetchNeighbors(nxt);
            }
            results.push_back({dx, x});
            ++n_visits;
            if (use_fp16_gate) {
                if ((int)dk_fp16.size() < k_out) dk_fp16.push(dxf);
                else if (dxf < dk_fp16.top()) { dk_fp16.pop(); dk_fp16.push(dxf); }
            }

            const uint8_t* blocks = graph_->rpqBlocks(x);
            const uint32_t nblk   = graph_->rpqNumBlocks(x);
            if (!blocks || nblk == 0) continue;
            graph_->prefetchRoutingPQ(x);
            const size_t blk_bytes = graph_->rpqBlockBytes();
            const uint32_t* nbr_ids;
            size_t n_nbrs;
            SoAGraph::NeighborView csr_nbrs{nullptr, 0};
            const SoAGraph::PackedGraphNode* pn = use_packed ? graph_->getPackedNode(x) : nullptr;
            const uint32_t csr_deg = graph_->neighborCount(x);
            if (pn && csr_deg <= SoAGraph::PACKED_NODE_MAX_NBRS && pn->n_nbrs == csr_deg) {
                nbr_ids = pn->nbrs;
                n_nbrs  = pn->n_nbrs;
            } else {
                csr_nbrs = graph_->getNeighbors(x);
                nbr_ids  = csr_nbrs.data;
                n_nbrs   = csr_nbrs.size();
            }
            if (use_sq8) {
                for (size_t ni = 0; ni < n_nbrs; ++ni) {
                    uint32_t u = nbr_ids[ni];
                    if (u < N) __builtin_prefetch(
                        sq8_codes_.data() + (size_t)u * sq8_dim_align_, 0, 1);
                }
                for (size_t ni = 0; ni < n_nbrs; ++ni) {
                    uint32_t u = nbr_ids[ni];
                    if (u >= N || graph_->isTombstone(u)) continue;
                    if (is_visited(u)) continue;
                    mark_visited(u);
                    lp.insert(u, sq8_dist1(u));
                }
                continue;
            }
            // Score all neighbours in blocks of 16 via gpq4_batch_ip (vpshufb).
            // Each block call scores 16 neighbours across all M PQ subspaces in
            // one pass using a single _mm_shuffle_epi8 per subspace per block.
            ctx.block_ip.resize((size_t)nblk * 16);
            for (uint32_t b = 0; b < nblk; ++b)
                gpq4_batch_ip(blocks + (size_t)b * blk_bytes,
                              ctx.batch_lut, ctx.block_ip.data() + (size_t)b * 16);
            if (use_dist_lut) {
                // dist_lut mode: block_ip already holds L2²; insert directly.
                for (size_t ni = 0; ni < n_nbrs; ++ni) {
                    uint32_t u = nbr_ids[ni];
                    if (u >= N) [[unlikely]] continue;
                    if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;
                    if (is_visited(u)) continue;
                    mark_visited(u);
                    const uint32_t b = (uint32_t)(ni / 16), pos = (uint32_t)(ni % 16);
                    lp.insert(u, ctx.block_ip[(size_t)b * 16 + pos]);
                }
            } else {
                // IP mode: L2² = q_ns_batch + ||x||² - 2·IP.
                // fused norm: ||x||² stored inline in the RoutingPQ block (avoids
                // a scatter load from routing_pq_norm_sq_).
                const bool fused = graph_->rpqFusedNorm();
                if (!fused) {
                    // Prefetch per-node norm_sq for all neighbours before scoring.
                    for (size_t ni = 0; ni < n_nbrs; ++ni) {
                        uint32_t u = nbr_ids[ni];
                        if (u < N) __builtin_prefetch(&routing_pq_norm_sq_[u], 0, 1);
                    }
                }
                for (size_t ni = 0; ni < n_nbrs; ++ni) {
                    uint32_t u = nbr_ids[ni];
                    if (u >= N || graph_->isTombstone(u)) continue;
                    if (is_visited(u)) continue;
                    mark_visited(u);
                    const uint32_t b = (uint32_t)(ni / 16), pos = (uint32_t)(ni % 16);
                    float ip   = ctx.block_ip[(size_t)b * 16 + pos];
                    float nsq  = fused ? graph_->rpqBlockNorm(blocks + (size_t)b * blk_bytes, pos)
                                       : routing_pq_norm_sq_[u];
                    float d_u  = q_ns_batch + nsq - 2.0f * ip;
                    lp.insert(u, d_u);
                }
            }
        }
        AF_ADD(dabs);
        AF_CNT(hops, n_visits);
        AF_CNT(npops, results.size());
        goto post_dabs;
    }

    // Non-batch beam loop (priority queue, used when RoutingPQ is not available).
    // gamma_term gate: stop if the frontier distance exceeds (1+gamma_term)*d_k;
    //   a factor of 2 soft gate is applied first for early coarse rejection.
    // gamma_enq gate: skip neighbours whose estimated distance exceeds (1+gamma_enq)*d_k.
    // Neighbours are grouped by centroid_id before scoring to batch ADC state switches.
    while (!cand_q.empty()) {
        if (n_visits >= visit_budget) break;

        auto [dist_x, x] = cand_q.top(); cand_q.pop();

        if (graph_->isTombstone(x)) continue;

        if (dk_tracker.size() >= static_cast<size_t>(k_beam) &&
            dist_x > (1.f + gamma_term) * d_k * 2.0f) break;

        if (!cand_q.empty()) {
            uint32_t nxt = cand_q.top().second;
            if (use_batch) { graph_->prefetchRoutingPQ(nxt); graph_->prefetchNeighbors(nxt); }
            else           { graph_->prefetchRecord(nxt); graph_->prefetchNeighbors(nxt); }
        }
        graph_->prefetchNeighbors(x);

        auto rec_x = graph_->getRecordConstView(x);

        if (dk_tracker.size() >= static_cast<size_t>(k_beam) &&
            dist_x > (1.f + gamma_term) * d_k) {
            if (use_coarse) {
                break;
            } else if (!is_angular_) {
                float nx2  = fp16_to_float(rec_x.norm_fp16());
                float t2ip = tier2_adc_pq_m(ctx.t2_lut.data(), rec_x.tier2(), M_PQ);
                float d_t2 = q_norm_sq_initial + nx2 * nx2 - 2.0f * t2ip;
                if (d_t2 > (1.f + gamma_term) * d_k) break;
            } else {
                break;
            }
        }

        float d_approx;
        if (use_coarse) {
            d_approx = dist_x;
        } else {
            maybe_rebuild_adc(rec_x.centroid_id());
            d_approx = adc_dist(rec_x);
        }

        ++n_visits;

        results.push_back({d_approx, x});
        dk_tracker.push(d_approx);
        if (static_cast<int>(dk_tracker.size()) > k_beam) {
            dk_tracker.pop();
            d_k = dk_tracker.top();
        } else if (static_cast<int>(dk_tracker.size()) == k_beam) {
            d_k = dk_tracker.top();
        }

        auto neighbors = graph_->getNeighbors(x);
        const size_t n_nbrs = neighbors.size();

        constexpr int PFDIST = 8;
        for (size_t pf = 0; pf < std::min((size_t)PFDIST, n_nbrs); ++pf)
            graph_->prefetchRecord(neighbors[pf]);

        auto& nbr_buf_tl = ctx.nbr_buf;
        nbr_buf_tl.clear();
        if (nbr_buf_tl.capacity() < n_nbrs) nbr_buf_tl.reserve(n_nbrs);
        for (size_t ni = 0; ni < n_nbrs; ++ni) {
            if (ni + PFDIST < n_nbrs)
                graph_->prefetchRecord(neighbors[ni + PFDIST]);
            uint32_t u = neighbors[ni];
            if (u >= N || graph_->isTombstone(u)) continue;
            if (is_visited(u)) continue;
            mark_visited(u);
            uint32_t cid_u = use_coarse ? 0u
                                         : graph_->getRecordConstView(u).centroid_id();
            nbr_buf_tl.push_back({cid_u, u});
        }
        if (!use_coarse)
            std::sort(nbr_buf_tl.begin(), nbr_buf_tl.end(),
                      [](const NbrCand& a, const NbrCand& b){ return a.cid < b.cid; });

        for (const auto& nc : nbr_buf_tl) {
            uint32_t u = nc.id;
            float d_u;
            if (use_coarse) {
                d_u = coarse_dist(u);
            } else {
                auto rec_u = graph_->getRecordConstView(u);
                maybe_rebuild_adc(nc.cid);
                d_u = adc_dist(rec_u);
            }
            if (static_cast<int>(dk_tracker.size()) >= k_beam &&
                d_u > (1.f + gamma_enq) * d_k)
                continue;
            cand_q.push({d_u, u});
            graph_->prefetchOffset(u);
        }
    }

    AF_ADD(dabs);

post_dabs:

    if (rerank_factor < 0) {
        const size_t out_n = std::min(static_cast<size_t>(k_out), results.size());
        std::partial_sort(results.begin(), results.begin() + out_n, results.end());
        std::vector<SearchResult> approx_results;
        approx_results.reserve(out_n);
        for (size_t i = 0; i < out_n; ++i) {
            uint32_t id = results[i].second;
            if (graph_->isTombstone(id)) continue;
            approx_results.push_back({id, results[i].first, results[i].first});
        }
        if (!id_to_external_.empty())
            for (auto& r : approx_results)
                if (r.id < id_to_external_.size()) r.id = id_to_external_[r.id];
        AF_ADD(refine);
        AF_ADD(expand);
        AF_ADD(rerank);
#ifdef AF_PROFILE
        ++g_profiler.n;
#endif
        return approx_results;
    }

    // --- Phase 9: Exact rerank ---
    // Select a refine pool of refine_n candidates, then score each with
    // l2_sq_f32_fp16 (exact fp16 L2²) and partial_sort to find the true top-k.
    // refine_mult auto: 100× for angular (sparser ground truth), 15× for L2.
    const int refine_mult_env = params.refine_mult;
    const size_t refine_mult = (refine_mult_env > 0)
        ? static_cast<size_t>(refine_mult_env)
        : (is_angular_ ? (size_t)100 : (size_t)15);
    const size_t refine_floor = use_batch ? (size_t)64
                                          : (use_global_pq ? (size_t)1000 : (size_t)0);
    size_t refine_n;
    if (use_batch && refine_mult_env == 0) {
        refine_n = std::max<size_t>(refine_floor,
            static_cast<size_t>(k_out) * static_cast<size_t>(rerank_factor > 0 ? rerank_factor : 1));
    } else {
        refine_n = std::max<size_t>(
            std::max<size_t>(static_cast<size_t>(k_beam) * refine_mult, refine_floor),
            static_cast<size_t>(k_out) * static_cast<size_t>(rerank_factor > 0 ? rerank_factor : 1));
    }
    const int rerank_n_env = params.rerank_n;
    if (use_batch && rerank_n_env > 0) refine_n = static_cast<size_t>(rerank_n_env);
    if (results.size() > refine_n) {
        std::nth_element(results.begin(), results.begin() + refine_n, results.end());
        results.resize(refine_n);
    }

    AF_ADD(refine);

    {
        // Angular expansion: traverse neighbours of top-200 approximate results
        // to recover true near-neighbours that the beam loop may have missed.
        // Angular metrics cluster vectors by direction; neighbours of top results
        // are disproportionately likely to be true answers not yet scored.
        const size_t EXPAND_N = is_angular_ ? 200 : 0;
        const size_t expand_from = std::min(EXPAND_N, results.size());
        for (size_t ei = 0; ei < expand_from; ++ei) {
            uint32_t node = results[ei].second;
            for (uint32_t u : graph_->getNeighbors(node)) {
                if (u >= static_cast<uint32_t>(N) || graph_->isTombstone(u)) continue;
                if (is_visited(u)) continue;
                mark_visited(u);
                float d_u;
                if (use_coarse) {
                    d_u = coarse_dist(u);
                } else {
                    auto rec_u = graph_->getRecordConstView(u);
                    maybe_rebuild_adc(rec_u.centroid_id());
                    d_u = adc_dist(rec_u);
                }
                results.push_back({d_u, u});
            }
        }
    }

    AF_ADD(expand);

    {
        const int sq8_rr = params.rerank_sq8;
        if (sq8_rr > 0 && use_batch && need_sq8_q && results.size() > (size_t)sq8_rr) {
            for (auto& [d, id] : results) d = sq8Dist(id, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8);
            std::nth_element(results.begin(), results.begin() + sq8_rr, results.end());
            results.resize(sq8_rr);
        }
    }

#ifdef AF_PROFILE
    if (use_batch && !results.empty()) {
        std::vector<std::pair<float,int>> ex; ex.reserve(results.size());
        for (size_t i = 0; i < results.size(); ++i) {
            uint32_t id = results[i].second;
            if ((size_t)id * D + D > raw_flat_.size() || graph_->isTombstone(id)) continue;
            const uint16_t* v = raw_flat_.data() + (size_t)id * D;
            ex.push_back({ l2_sq_f32_fp16(q_ptr, v, D), (int)i });
        }
        size_t kk = std::min((size_t)k_out, ex.size());
        std::partial_sort(ex.begin(), ex.begin() + kk, ex.end(),
            [](const auto&a, const auto&b){ return a.first < b.first; });
        int stab = 0; for (size_t i = 0; i < kk; ++i) stab = std::max(stab, ex[i].second);
        g_profiler.stab_sum += stab; g_profiler.stab_n += 1; g_profiler.stab_samples.push_back(stab);
    }
#endif
    std::vector<SearchResult> final_results;
    final_results.reserve(results.size());
    for (auto& [approx_d, id] : results) {
        if (static_cast<size_t>(id) * D + D > raw_flat_.size()) continue;
        if (graph_->isTombstone(static_cast<uint32_t>(id))) continue;
        const uint16_t* vec = raw_flat_.data() + static_cast<size_t>(id) * D;
        float exact_sq = l2_sq_f32_fp16(q_ptr, vec, D);
        final_results.push_back({id, exact_sq, approx_d});
    }
    const size_t out_n = std::min(static_cast<size_t>(k_out), final_results.size());
    std::partial_sort(final_results.begin(), final_results.begin() + out_n,
        final_results.end(),
        [](const SearchResult& a, const SearchResult& b) {
            return a.distance < b.distance;
        });
    final_results.resize(out_n);
    for (auto& r : final_results) r.distance = std::sqrt(r.distance);
    // --- Phase 10: ID remapping ---
    // If reorderForLocality() was called, translate permuted internal IDs back
    // to the original user-visible external IDs stored in id_to_external_.
    if (!id_to_external_.empty())
        for (auto& r : final_results)
            if (r.id < id_to_external_.size()) r.id = id_to_external_[r.id];

    AF_ADD(rerank);
#ifdef AF_PROFILE
    ++g_profiler.n;
#endif
    return final_results;
}

// ---------------------------------------------------------------------------
// fixHoleTombstones
//
// Scans raw_flat_ for nodes whose stored fp16 vector has zero L2 norm.
// Zero-norm nodes indicate uninitialized slots (index build artifacts) that
// would otherwise produce NaN distances and corrupt search results.
// Each zero-norm node is tombstoned via removeNode() and counted.
// ---------------------------------------------------------------------------
int ArcFlareIndex::fixHoleTombstones() {
    const int D = (d_eff_ > 0) ? d_eff_ : prop_.dimension;
    const size_t N = graph_->size();
    int n_fixed = 0;
    for (size_t i = 0; i < N; ++i) {
        if (graph_->isTombstone(static_cast<uint32_t>(i))) continue;
        const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(D);
        float norm2 = 0.f;
        for (int d = 0; d < D; ++d) {
            float f = fp16_to_float(h[d]);
            norm2 += f * f;
        }
        if (norm2 < 1e-12f) {
            graph_->removeNode(static_cast<uint32_t>(i));
            ++n_fixed;
        }
    }
    fprintf(stderr, "[fixHoleTombstones] tombstoned %d zero-norm (hole) nodes\n", n_fixed);
    return n_fixed;
}

// ---------------------------------------------------------------------------
// rebuildGraphSelf
//
// Rebuilds the neighbour graph by re-searching each node against the current
// index and re-running α-RNG pruning.  Useful after bulk insertion (when the
// graph was built with degraded quality) or after parameter changes (new_alpha,
// new_max_edges).
//
// Flow per node:
//   1. Decode the fp16-stored vector back to float.
//   2. Call search() with k = k_search+1 (excludes self from results).
//   3. Split candidates into in-cluster and cross-cluster sets.
//   4. Re-score in-cluster candidates with signDist (cheaper than exact L2).
//   5. Run AlphaRNGPruner::prune() on in-cluster candidates.
//      α-RNG ensures the pruned set forms an α-ε-RNG: node u is pruned if
//      there exists an accepted v with d(v,u) < (1/α_eff)·(d(p,u)-(α_eff+1)·τ).
//   6. Append cross-cluster candidates up to max_edges without pruning
//      (cross-cluster edges preserve global graph connectivity).
//
// Angular mode: sets rebuild_max_seeds_ = K_clusters so that during rebuild
// the seeding step probes all clusters (maximising recall for the search()
// calls used to build the new adjacency lists).  Reset to 0 after rebuild.
//
// Parallelism: OMP parallel for with schedule(dynamic, 512) — node cost varies
// significantly based on cluster membership, so dynamic scheduling prevents
// thread stalls on imbalanced partitions.
// ---------------------------------------------------------------------------
void ArcFlareIndex::rebuildGraphSelf(int   k_search,
                                   float gamma,
                                   int   n_threads,
                                   float new_alpha,
                                   int   new_max_edges)
{
    if (new_alpha    > 0.0f) prop_.alpha     = new_alpha;
    if (new_max_edges > 0)   prop_.max_edges = new_max_edges;

    const size_t N    = graph_->size();
    const int    D    = prop_.dimension;
    const int    words = D / 64;

    AlphaRNGPruner pruner(prop_.alpha, prop_.kappa);
    const float   tau  = bq_.tau();

    if (!raw_flat_.empty()) {
        std::vector<float> dummy(D);
        const uint16_t* h = raw_flat_.data();
        for (int d = 0; d < D; ++d) dummy[d] = fp16_to_float(h[d]);
        search(dummy, 1, gamma, gamma);
    }

    int rebuild_n_probe = 0;
    if (is_angular_) {
        const int K_clusters = static_cast<int>(kmeans_ ? kmeans_->num_clusters() : 0);
        if (K_clusters > 0) {
            rebuild_n_probe    = K_clusters;
            rebuild_max_seeds_ = K_clusters;
        }
    }

    SearchParameters rebuild_params =
        buildLegacyParams(k_search + 1, gamma, gamma, /*rerank_factor=*/0, /*max_visits=*/0);
    rebuild_params.n_probe = rebuild_n_probe;

    std::vector<std::vector<uint32_t>> adj(N);

#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads)
#endif
    {
    SearchContext ctx;
#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 512)
#endif
    for (size_t i = 0; i < N; ++i) {
        if (graph_->isTombstone(static_cast<uint32_t>(i))) continue;
        std::vector<float> q(D);
        const uint16_t* h = raw_flat_.data() + i * static_cast<size_t>(D);
        for (int d = 0; d < D; ++d) q[d] = fp16_to_float(h[d]);
        auto results = search(q, rebuild_params, ctx);

        std::vector<std::pair<uint32_t, float>> candidates;
        candidates.reserve(results.size());
        for (auto& r : results) {
            if (r.id == static_cast<uint32_t>(i)) continue;
            candidates.push_back({r.id, r.distance});
        }

        std::sort(candidates.begin(), candidates.end(),
            [](const auto& a, const auto& b) { return a.second < b.second; });
        if (static_cast<int>(candidates.size()) > prop_.max_edges)
            candidates.resize(static_cast<size_t>(prop_.max_edges));

        const uint32_t cid_i = graph_->getRecordConstView(static_cast<uint32_t>(i)).centroid_id();

        std::vector<std::pair<uint32_t, float>> in_cluster_cands;
        std::vector<uint32_t> cross_cluster_ids;
        in_cluster_cands.reserve(candidates.size());
        for (auto& c : candidates) {
            const uint32_t cid_c = graph_->getRecordConstView(c.first).centroid_id();
            const float bq_d = signDist(graph_->getNodeSign(static_cast<uint32_t>(i)),
                                        graph_->getNodeSign(c.first), words, D);
            if (cid_c == cid_i) {
                in_cluster_cands.push_back({c.first, bq_d});
            } else {
                cross_cluster_ids.push_back(c.first);
            }
        }

        std::sort(in_cluster_cands.begin(), in_cluster_cands.end(),
            [](const auto& a, const auto& b) { return a.second < b.second; });

        auto dist_fn = [&](uint32_t v, uint32_t u) -> float {
            return signDist(graph_->getNodeSign(v), graph_->getNodeSign(u), words, D);
        };

        adj[i] = pruner.prune(in_cluster_cands, tau, dist_fn);

        const int max_adj = prop_.max_edges;
        for (uint32_t ccid : cross_cluster_ids) {
            if (static_cast<int>(adj[i].size()) >= max_adj) break;
            adj[i].push_back(ccid);
        }
    }
    }

    rebuild_max_seeds_ = 0;

    graph_->resetEdges(adj);

    int n_ep = std::min(prop_.n_entry_points, static_cast<int>(N));
    entry_points_    = selectEntryPoints(*graph_, n_ep);
    coarse_entry_points_ = entry_points_;

    cluster_members_once_ = std::make_unique<std::once_flag>();
    cluster_members_.clear();
    cluster_neighbors_.clear();
}

// ---------------------------------------------------------------------------
// saveMultiTier / loadMultiTier
//
// Persists the multi-tier index state to a directory.  Each component is
// written to a separate binary file for independent loading and versioning.
//
// File layout in dir/:
//   mt_records.bin          VectorRecord flat store (tier1 sign bits, tier2 nibbles,
//                           fp16 norm, centroid_id) for all N nodes.
//   mt_srht.bin             SRHT diagonal vector (d_eff_ float32 entries).
//   mt_kmeans.bin           K×Dim float32 cluster centroids.
//   mt_pca.bin              PCA components (Top×Dim), mean (Dim), eigenvalues (Top).
//   mt_codebook.bin         Tier-2 PQ codebook: M×256×D_sub float32.
//   mt_global_pq.bin        Global PQ codebook (K=256): M×256×D_sub float32.  (optional)
//   mt_global_codes.bin     Per-node global PQ codes (M uint8) + norm_sq.  (optional)
//   mt_routing_pq_codebook.bin  RoutingPQ codebook: M_rpq×16×D_sub float32.
//   mt_routing_pq_codes.bin    Per-node RoutingPQ codes (M_rpq uint8) + norm_sq.
//   mt_routing_pq_store.bin    SoAGraph contiguous per-node neighbour-code store.
//   sq8.bin                 SQ8 int8 codes (N×dim_align int8) + max scale + norm.
//   mt_idmap.bin            id_to_external_ mapping (N uint32, optional).
//   mt_meta.bin             5 × int32: [is_angular, d_eff, m_pq, meta_version, routing_pq_m].
//
// meta_version history (for loadMultiTier forward compat):
//   1 = tier2 + kmeans + srht only
//   2 = + global PQ files
//   3 = + routing PQ files (no routing_pq_m in meta)
//   4 = + routing_pq_m in meta[4]
// ---------------------------------------------------------------------------
void ArcFlareIndex::saveMultiTier(const std::string& dir) const {
    if (!has_multi_tier_) return;
    graph_->saveVrecords(dir + "/mt_records.bin");
    {
        std::vector<float> diag;
        srht_->serialize(diag);
        std::ofstream f(dir + "/mt_srht.bin", std::ios::binary);
        uint32_t Dsz = (uint32_t)diag.size();
        f.write(reinterpret_cast<const char*>(&Dsz), sizeof(Dsz));
        f.write(reinterpret_cast<const char*>(diag.data()), Dsz * sizeof(float));
    }
    {
        std::ofstream f(dir + "/mt_kmeans.bin", std::ios::binary);
        uint32_t K = kmeans_->num_clusters();
        uint32_t Dim = (uint32_t)kmeans_->dim();
        f.write(reinterpret_cast<const char*>(&K), sizeof(K));
        f.write(reinterpret_cast<const char*>(&Dim), sizeof(Dim));
        const auto& c = kmeans_->centroids_data();
        f.write(reinterpret_cast<const char*>(c.data()), c.size() * sizeof(float));
    }
    {
        std::ofstream f(dir + "/mt_pca.bin", std::ios::binary);
        uint32_t Dim = (uint32_t)pca_->in_dim();
        uint32_t Top = (uint32_t)pca_->out_dim();
        f.write(reinterpret_cast<const char*>(&Dim), sizeof(Dim));
        f.write(reinterpret_cast<const char*>(&Top), sizeof(Top));
        const auto& comp = pca_->components();
        const auto& mean = pca_->mean();
        const auto& eig  = pca_->eigenvalues();
        f.write(reinterpret_cast<const char*>(comp.data()), comp.size() * sizeof(float));
        f.write(reinterpret_cast<const char*>(mean.data()), mean.size() * sizeof(float));
        f.write(reinterpret_cast<const char*>(eig.data()),  eig.size()  * sizeof(float));
    }
    {
        std::ofstream f(dir + "/mt_codebook.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(tier2_codebook_.data()),
                tier2_codebook_.size() * sizeof(float));
    }
    if (has_global_pq_) {
        {
            std::ofstream f(dir + "/mt_global_pq.bin", std::ios::binary);
            f.write(reinterpret_cast<const char*>(global_pq_codebook_.data()),
                    global_pq_codebook_.size() * sizeof(float));
        }
        {
            std::ofstream f(dir + "/mt_global_codes.bin", std::ios::binary);
            uint64_t n = (uint64_t)global_pq_norm_sq_.size();
            f.write(reinterpret_cast<const char*>(&n), sizeof(n));
            f.write(reinterpret_cast<const char*>(global_codes_.data()),
                    global_codes_.size() * sizeof(uint8_t));
            f.write(reinterpret_cast<const char*>(global_pq_norm_sq_.data()),
                    global_pq_norm_sq_.size() * sizeof(float));
        }
    }
    const bool save_routing_pq = has_routing_pq_ && graph_ && graph_->hasRoutingPQ();
    if (save_routing_pq) {
        {
            std::ofstream f(dir + "/mt_routing_pq_codebook.bin", std::ios::binary);
            f.write(reinterpret_cast<const char*>(routing_pq_codebook_.data()),
                    routing_pq_codebook_.size() * sizeof(float));
        }
        {
            std::ofstream f(dir + "/mt_routing_pq_codes.bin", std::ios::binary);
            uint64_t n = (uint64_t)routing_pq_norm_sq_.size();
            f.write(reinterpret_cast<const char*>(&n), sizeof(n));
            f.write(reinterpret_cast<const char*>(routing_pq_codes_.data()),
                    routing_pq_codes_.size() * sizeof(uint8_t));
            f.write(reinterpret_cast<const char*>(routing_pq_norm_sq_.data()),
                    routing_pq_norm_sq_.size() * sizeof(float));
        }
        graph_->saveRoutingPQ(dir + "/mt_routing_pq_store.bin");
    }
    if (has_sq8_ && !sq8_codes_.empty()) {
        std::ofstream f(dir + "/sq8.bin", std::ios::binary);
        uint64_t n  = (uint64_t)sq8_max_.size();
        uint32_t da = (uint32_t)sq8_dim_align_;
        f.write(reinterpret_cast<const char*>(&n),  sizeof(n));
        f.write(reinterpret_cast<const char*>(&da), sizeof(da));
        f.write(reinterpret_cast<const char*>(sq8_codes_.data()), sq8_codes_.size() * sizeof(int8_t));
        f.write(reinterpret_cast<const char*>(sq8_max_.data()),   sq8_max_.size()   * sizeof(float));
        f.write(reinterpret_cast<const char*>(sq8_norm_.data()),  sq8_norm_.size()  * sizeof(float));
    }
    if (!id_to_external_.empty()) {
        std::ofstream f(dir + "/mt_idmap.bin", std::ios::binary);
        uint64_t n = (uint64_t)id_to_external_.size();
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        f.write(reinterpret_cast<const char*>(id_to_external_.data()), n * sizeof(uint32_t));
    }
    {
        std::string meta_path = dir + "/mt_meta.bin";
        FILE* f = fopen(meta_path.c_str(), "wb");
        if (f) {
            const int32_t gm = (routing_pq_m_ > 0) ? routing_pq_m_ : m_pq_;
            int32_t meta_version = save_routing_pq ? 4 : (has_global_pq_ ? 2 : 1);
            int32_t meta[5] = {(int32_t)is_angular_, d_eff_, m_pq_, meta_version, gm};
            fwrite(meta, sizeof(meta), 1, f);
            fclose(f);
        }
    }
}

void ArcFlareIndex::loadMultiTier(const std::string& dir) {
    graph_->loadVrecords(dir + "/mt_records.bin");
    {
        std::ifstream f(dir + "/mt_srht.bin", std::ios::binary);
        uint32_t Dsz; f.read(reinterpret_cast<char*>(&Dsz), sizeof(Dsz));
        std::vector<float> diag(Dsz);
        f.read(reinterpret_cast<char*>(diag.data()), Dsz * sizeof(float));
        srht_ = std::make_unique<SRHT>((int)Dsz, 0);
        srht_->deserialize(diag);
    }
    {
        std::ifstream f(dir + "/mt_kmeans.bin", std::ios::binary);
        uint32_t K, Dim;
        f.read(reinterpret_cast<char*>(&K), sizeof(K));
        f.read(reinterpret_cast<char*>(&Dim), sizeof(Dim));
        kmeans_ = std::make_unique<KMeansCentering>(K, (int)Dim, 0);
        std::vector<float> c((size_t)K * Dim);
        f.read(reinterpret_cast<char*>(c.data()), c.size() * sizeof(float));
        kmeans_->set_centroids(std::move(c));
    }
    {
        std::ifstream f(dir + "/mt_pca.bin", std::ios::binary);
        uint32_t Dim, Top;
        f.read(reinterpret_cast<char*>(&Dim), sizeof(Dim));
        f.read(reinterpret_cast<char*>(&Top), sizeof(Top));
        pca_ = std::make_unique<PCAProjector>((int)Dim, (int)Top, 0);
        std::vector<float> comp((size_t)Top*Dim), mean(Dim), eig(Top);
        f.read(reinterpret_cast<char*>(comp.data()), comp.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(mean.data()), mean.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(eig.data()),  eig.size()  * sizeof(float));
        pca_->set_state(std::move(comp), std::move(mean), std::move(eig));
    }
    int32_t meta_version = 1;
    routing_pq_m_ = 0;
    {
        std::string meta_path = dir + "/mt_meta.bin";
        FILE* f = fopen(meta_path.c_str(), "rb");
        if (f) {
            int32_t meta[5] = {0, 0, 16, 1, 0};
            size_t got = fread(meta, sizeof(int32_t), 5, f);
            if (got >= 4) {
                is_angular_  = (bool)meta[0];
                d_eff_       = meta[1];
                m_pq_        = meta[2];
                meta_version = meta[3];
                if (got >= 5 && meta_version >= 4 && meta[4] > 0) routing_pq_m_ = meta[4];
            }
            fclose(f);
        }
        if (m_pq_ <= 0) m_pq_ = 16;
        if (d_eff_ <= 0) d_eff_ = prop_.dimension;
    }
    {
        std::ifstream f(dir + "/mt_codebook.bin", std::ios::binary);
        const int M_cb  = m_pq_;
        const int D_sub = 8;
        tier2_codebook_.resize((size_t)M_cb * 256 * D_sub);
        f.read(reinterpret_cast<char*>(tier2_codebook_.data()),
               tier2_codebook_.size() * sizeof(float));
        tier2_codebook_T_.resize(tier2_codebook_.size());
        build_tier2_codebook_T(
            tier2_codebook_.data(), M_cb, 256, D_sub,
            tier2_codebook_T_.data());
    }
    has_global_pq_ = false;
    if (meta_version >= 2) {
        const int M_cb  = m_pq_;
        const int D_sub = 8;
        std::ifstream fc(dir + "/mt_global_pq.bin", std::ios::binary);
        std::ifstream fx(dir + "/mt_global_codes.bin", std::ios::binary);
        if (fc && fx) {
            global_pq_codebook_.resize((size_t)M_cb * 256 * D_sub);
            fc.read(reinterpret_cast<char*>(global_pq_codebook_.data()),
                    global_pq_codebook_.size() * sizeof(float));
            uint64_t n = 0;
            fx.read(reinterpret_cast<char*>(&n), sizeof(n));
            global_codes_.resize((size_t)n * M_cb);
            global_pq_norm_sq_.resize((size_t)n);
            fx.read(reinterpret_cast<char*>(global_codes_.data()),
                    global_codes_.size() * sizeof(uint8_t));
            fx.read(reinterpret_cast<char*>(global_pq_norm_sq_.data()),
                    global_pq_norm_sq_.size() * sizeof(float));
            global_pq_codebook_T_.resize(global_pq_codebook_.size());
            build_tier2_codebook_T(
                global_pq_codebook_.data(), M_cb, 256, D_sub,
                global_pq_codebook_T_.data());
            has_global_pq_ = (fc.good() || fc.eof()) && (fx.good() || fx.eof());
        }
    }
    has_routing_pq_ = false;
    if (meta_version >= 3) {
        const int M_cb  = routingPQM();
        const int D_sub = dEff() / M_cb;
        std::ifstream fc(dir + "/mt_routing_pq_codebook.bin", std::ios::binary);
        if (fc) {
            routing_pq_codebook_.resize((size_t)M_cb * ROUTING_PQ_K * D_sub);
            fc.read(reinterpret_cast<char*>(routing_pq_codebook_.data()),
                    routing_pq_codebook_.size() * sizeof(float));
            routing_pq_codebook_T_.resize(routing_pq_codebook_.size());
            build_tier2_codebook_T(
                routing_pq_codebook_.data(), M_cb, ROUTING_PQ_K, D_sub,
                routing_pq_codebook_T_.data());
            bool codes_ok = false;
            {
                std::ifstream fx(dir + "/mt_routing_pq_codes.bin", std::ios::binary);
                if (fx) {
                    uint64_t n = 0;
                    fx.read(reinterpret_cast<char*>(&n), sizeof(n));
                    routing_pq_codes_.resize((size_t)n * M_cb);
                    routing_pq_norm_sq_.resize((size_t)n);
                    fx.read(reinterpret_cast<char*>(routing_pq_codes_.data()),
                            routing_pq_codes_.size() * sizeof(uint8_t));
                    fx.read(reinterpret_cast<char*>(routing_pq_norm_sq_.data()),
                            routing_pq_norm_sq_.size() * sizeof(float));
                    codes_ok = (fx.good() || fx.eof());
                }
            }
            bool store_ok = graph_->loadRoutingPQ(dir + "/mt_routing_pq_store.bin");
            has_routing_pq_ = (fc.good() || fc.eof()) && codes_ok && store_ok && graph_->hasRoutingPQ();
        }
    }
    {
        std::ifstream f(dir + "/sq8.bin", std::ios::binary);
        if (f) {
            uint64_t n = 0; uint32_t da = 0;
            f.read(reinterpret_cast<char*>(&n),  sizeof(n));
            f.read(reinterpret_cast<char*>(&da), sizeof(da));
            if (f && n > 0 && da > 0) {
                sq8_dim_align_ = (int)da;
                sq8_codes_.resize((size_t)n * da);
                sq8_max_.resize((size_t)n);
                sq8_norm_.resize((size_t)n);
                f.read(reinterpret_cast<char*>(sq8_codes_.data()), sq8_codes_.size() * sizeof(int8_t));
                f.read(reinterpret_cast<char*>(sq8_max_.data()),   sq8_max_.size()   * sizeof(float));
                f.read(reinterpret_cast<char*>(sq8_norm_.data()),  sq8_norm_.size()  * sizeof(float));
                has_sq8_ = (f.good() || f.eof());
            }
        }
    }
    {
        std::ifstream f(dir + "/mt_idmap.bin", std::ios::binary);
        if (f) {
            uint64_t n = 0;
            f.read(reinterpret_cast<char*>(&n), sizeof(n));
            if (f && n > 0) {
                id_to_external_.resize((size_t)n);
                f.read(reinterpret_cast<char*>(id_to_external_.data()), n * sizeof(uint32_t));
                if (!(f.good() || f.eof())) id_to_external_.clear();
            }
        }
    }
    {
        const char* e = std::getenv("AF_PACKED");
        if (e && std::atoi(e) != 0) graph_->buildPackedNodes();
    }
    has_multi_tier_ = true;
}

} // namespace ArcFlare
