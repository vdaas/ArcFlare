// src/UnifiedIndex.cpp
// Unified ArcFlare::Index implementation bridging dense (ArcFlareIndex) and binary (BinaryIndex)
// engines with zero overhead on the search hot path.

#include "arcflare/ArcFlare.hpp"
#include "arcflare/BinaryIO.hpp"
#include "arcflare/Compiler.hpp"
#include "arcflare/HnswBuild.hpp"
#include "StreamHashInternal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fs = std::filesystem;

namespace ArcFlare {

namespace {

constexpr uint32_t kUnifiedMetaMagic = 0x41465549u; // "AFUI"
constexpr uint32_t kUnifiedMetaVersionV1 = 1u;
constexpr uint32_t kUnifiedMetaVersionV2 = 2u;

// Fixed internal defaults for removed AdvancedConfig knobs (kept in UnifiedMetaDisk for format compat).
constexpr int kDefaultUpperM = 16;
constexpr int kDefaultBatchSize = 50000;
constexpr int kDefaultKClusters = 32;
constexpr int kDefaultNEntryPoints = 8;
constexpr int kDefaultNClusterSeeds = 32;

Quantization resolveQuantizationMode(const Config& cfg) noexcept {
    if (cfg.metric == Metric::Hamming) {
        return Quantization::Auto;
    }
    if (cfg.quantization == Quantization::Auto) {
        if (cfg.metric == Metric::InnerProduct && cfg.dimension <= 256) {
            return Quantization::PerDimSQ8;
        }
        return Quantization::SQ4U;
    }
    return cfg.quantization;
}

float computeMaxNormParallel(const float* data, size_t n, int dim, int n_threads) {
    float max_sq = 0.0f;
#ifdef _OPENMP
    const int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
#pragma omp parallel for reduction(max : max_sq) schedule(static) num_threads(nt) if (n >= 4096)
#else
    (void)n_threads;
#endif
    for (size_t i = 0; i < n; ++i) {
        const float* row = data + i * static_cast<size_t>(dim);
        float s = 0.0f;
        for (int d = 0; d < dim; ++d) {
            s += row[d] * row[d];
        }
        if (s > max_sq) max_sq = s;
    }
    const float mn = std::sqrt(max_sq);
    return (mn > 0.0f) ? mn : 1.0f;
}

float computeMaxNormParallelUint8(const uint8_t* data, size_t n, int dim, int n_threads) {
    uint64_t max_sq = 0;
#ifdef _OPENMP
    const int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
#pragma omp parallel for reduction(max : max_sq) schedule(static) num_threads(nt) if (n >= 4096)
#else
    (void)n_threads;
#endif
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* row = data + i * static_cast<size_t>(dim);
        uint64_t s = 0;
        for (int d = 0; d < dim; ++d) {
            const uint64_t v = row[d];
            s += v * v;
        }
        if (s > max_sq) max_sq = s;
    }
    const float mn = std::sqrt(static_cast<float>(max_sq));
    return (mn > 0.0f) ? mn : 1.0f;
}

ArcFlareIndex::ReorderMode toDenseReorderMode(ReorderMode mode) noexcept {
    switch (mode) {
    case ReorderMode::BFS:
        return ArcFlareIndex::ReorderMode::BFS;
    case ReorderMode::Auto:
    case ReorderMode::Gorder:
    case ReorderMode::None:
    default:
        return ArcFlareIndex::ReorderMode::GORDER;
    }
}

void transformSphericalIPChunk(const float* src_base, float* dst_base, size_t cnt, int dim, float inv, int n_threads) {
    const int ext_dim = dim + 1;
#ifdef _OPENMP
    const int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nt) if (cnt >= 4096)
#else
    (void)n_threads;
#endif
    for (size_t i = 0; i < cnt; ++i) {
        const float* src = src_base + i * static_cast<size_t>(dim);
        float* dst = dst_base + i * static_cast<size_t>(ext_dim);
        float s2 = 0.0f;
        for (int d = 0; d < dim; ++d) {
            const float v = src[d] * inv;
            dst[d] = v;
            s2 += v * v;
        }
        const float rem = 1.0f - s2;
        dst[dim] = (rem > 0.0f) ? std::sqrt(rem) : 0.0f;
    }
}

ArcFlareIndex::RawF32Metric toRawF32Metric(Metric metric) noexcept {
    switch (metric) {
    case Metric::InnerProduct:
        return ArcFlareIndex::RawF32Metric::InnerProduct;
    case Metric::Cosine:
        return ArcFlareIndex::RawF32Metric::Cosine;
    case Metric::L2:
        return ArcFlareIndex::RawF32Metric::L2;
    case Metric::Hamming:
    default:
        return ArcFlareIndex::RawF32Metric::None;
    }
}

} // namespace

Index::Index(const Config& cfg) : cfg_(cfg) {
    if (cfg_.dimension <= 0) {
        throw std::invalid_argument("ArcFlare::Index: dimension must be > 0");
    }
    if (cfg_.m < 2) {
        throw std::invalid_argument("ArcFlare::Index: m must be >= 2");
    }
    if (cfg_.ef_construction < 1) {
        throw std::invalid_argument("ArcFlare::Index: ef_construction must be >= 1");
    }
    if (cfg_.metric == Metric::Hamming && (cfg_.dimension % 8) != 0) {
        throw std::invalid_argument("ArcFlare::Index: Metric::Hamming requires dimension (bits) to be a multiple of 8");
    }
    resolved_quant_ = resolveQuantizationMode(cfg_);
    internal_dim_ = (cfg_.metric == Metric::InnerProduct) ? (cfg_.dimension + 1) : cfg_.dimension;
    if (cfg_.metric == Metric::Hamming) {
        binary_ = std::make_unique<BinaryIndex>(static_cast<size_t>(cfg_.dimension / 8));
    }
}

int Index::resolvePcaDim(int dim) const noexcept {
    if (resolved_quant_ != Quantization::SQ4U) {
        return 0;
    }
    if (cfg_.advanced.pca_dim >= 0) {
        return (cfg_.advanced.pca_dim >= dim) ? 0 : cfg_.advanced.pca_dim;
    }
    if (cfg_.advanced.sq4u_layout == sq42u::Sq4uLayout::Mixed42b) {
        if (dim >= 384) return 384;
        if (dim >= 192) return 192;
        return 0;
    }
    if (cfg_.metric == Metric::InnerProduct && dim > 256) {
        return 0;
    }
    return (dim <= 256) ? 0 : 256;
}

void Index::initEngine(size_t n_hint) {
    if (cfg_.metric == Metric::Hamming) {
        if (!binary_) {
            binary_ = std::make_unique<BinaryIndex>(static_cast<size_t>(cfg_.dimension / 8));
        }
        return;
    }
    ArcFlareIndex::Property prop;
    prop.dimension = internal_dim_;
    prop.alpha = 1.2f;
    prop.max_edges = 0;
    prop.metric = (cfg_.metric == Metric::L2) ? MetricType::L2 : MetricType::Angular;
    const int k_cap = (n_hint >= 16) ? static_cast<int>(n_hint / 16) : 1;
    prop.k_clusters = std::min(kDefaultKClusters, k_cap);
    prop.n_entry_points = kDefaultNEntryPoints;
    prop.n_cluster_seeds = kDefaultNClusterSeeds;

    SignQuantizer bq;
    bq.init(internal_dim_);
    bq.setRandomRotation(cfg_.advanced.seed);
    auto graph = std::make_unique<SoAGraph>((internal_dim_ + 63) / 64);
    dense_ = std::make_unique<ArcFlareIndex>(prop, std::move(bq), std::move(graph), std::vector<uint32_t>{},
                                             std::vector<uint16_t>{});
}

void Index::finalizeDenseBuild(const float* pca_learn_data, size_t n_learn) {
    if (cfg_.advanced.coloc_ram_cap_bytes > 0) {
        dense_->setColocRamCapBytes(cfg_.advanced.coloc_ram_cap_bytes);
    }
    if (cfg_.advanced.reorder && cfg_.advanced.reorder_mode != ReorderMode::None) {
        dense_->reorderForLocality(toDenseReorderMode(cfg_.advanced.reorder_mode));
    }
    resolved_pca_dim_ = resolvePcaDim(internal_dim_);
    if (resolved_quant_ == Quantization::SQ4U) {
        sq42u::ScopedBuildLayout layout_guard(cfg_.advanced.sq4u_layout);
        dense_->buildSQ4U(resolved_pca_dim_, pca_learn_data, n_learn);
    } else if (resolved_quant_ == Quantization::RaBitQFS) {
        dense_->buildRaBitQFS(cfg_.advanced.rabitq_fs_bits, cfg_.advanced.rabitq_fs_dim,
                              cfg_.advanced.coloc_ram_cap_bytes);
    }
    if (cfg_.advanced.emeans_clusters > 0 && !dense_->hasMedoidRouter()) {
        dense_->buildMedoidRouter(cfg_.advanced.emeans_clusters);
    }
    SearchConfig warm_cfg;
    warm_cfg.k = 10;
    warm_cfg.ef = 64;
    dense_->warmupSearchCaches(resolveSearchParameters(warm_cfg));
}

void Index::ingestFloat32(const float* data, size_t n) {
    const int nt = cfg_.advanced.n_threads;
    const size_t bs = static_cast<size_t>(kDefaultBatchSize);
    dense_->reserveRaw(n);

    if (cfg_.metric == Metric::InnerProduct) {
        ip_max_norm_ = computeMaxNormParallel(data, n, cfg_.dimension, nt);
        const size_t ip_bs = std::min<size_t>(bs, 65536u);
        const float inv = 1.0f / ip_max_norm_;
        std::vector<float> sph_buf(std::min(ip_bs, n) * static_cast<size_t>(internal_dim_));
        for (size_t off = 0; off < n; off += ip_bs) {
            const size_t cnt = std::min(ip_bs, n - off);
            transformSphericalIPChunk(data + off * static_cast<size_t>(cfg_.dimension), sph_buf.data(), cnt,
                                      cfg_.dimension, inv, nt);
            dense_->insertBatch(sph_buf.data(), static_cast<int>(cnt), nt);
        }
    } else {
        for (size_t off = 0; off < n; off += bs) {
            const int cnt = static_cast<int>(std::min(bs, n - off));
            dense_->insertBatch(data + off * static_cast<size_t>(internal_dim_), cnt, nt);
        }
    }
}

void Index::ingestUint8(const uint8_t* data, size_t n) {
    const int nt = cfg_.advanced.n_threads;
    const size_t bs = static_cast<size_t>(kDefaultBatchSize);
    const int dim = cfg_.dimension;
    if (cfg_.metric == Metric::L2 && dim <= 4096) {
        dense_->releaseSignMag();
        dense_->setRawU8(data, n, dim, nt);
        return;
    }
    const size_t chunk = std::min(bs, n);
    dense_->reserveRaw(n);

    if (cfg_.metric == Metric::InnerProduct) {
        ip_max_norm_ = computeMaxNormParallelUint8(data, n, dim, nt);
        const float inv = 1.0f / ip_max_norm_;
        std::vector<float> sph_buf(chunk * static_cast<size_t>(internal_dim_));
        for (size_t off = 0; off < n; off += bs) {
            const size_t cnt = std::min(bs, n - off);
            const uint8_t* src_base = data + off * static_cast<size_t>(dim);
#ifdef _OPENMP
            const int eff_nt = (nt > 0) ? nt : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(eff_nt) if (cnt >= 4096)
#endif
            for (size_t i = 0; i < cnt; ++i) {
                const uint8_t* src = src_base + i * static_cast<size_t>(dim);
                float* dst = sph_buf.data() + i * static_cast<size_t>(internal_dim_);
                float s2 = 0.0f;
                for (int d = 0; d < dim; ++d) {
                    const float v = static_cast<float>(src[d]) * inv;
                    dst[d] = v;
                    s2 += v * v;
                }
                const float rem = 1.0f - s2;
                dst[dim] = (rem > 0.0f) ? std::sqrt(rem) : 0.0f;
            }
            dense_->insertBatch(sph_buf.data(), static_cast<int>(cnt), nt);
        }
    } else {
        std::vector<float> f32_buf(chunk * static_cast<size_t>(dim));
        for (size_t off = 0; off < n; off += bs) {
            const size_t cnt = std::min(bs, n - off);
            const uint8_t* src = data + off * static_cast<size_t>(dim);
            const size_t elems = cnt * static_cast<size_t>(dim);
            for (size_t j = 0; j < elems; ++j) {
                f32_buf[j] = static_cast<float>(src[j]);
            }
            dense_->insertBatch(f32_buf.data(), static_cast<int>(cnt), nt);
        }
    }
}

void Index::buildGraphAndFinalize(const float* learn_data, size_t n_learn, const int32_t* learn_nbrs, int k_nbrs) {
    dense_->buildMultiTierLight();
    if (cfg_.advanced.skip_global_graph) {
        resolved_pca_dim_ = resolvePcaDim(internal_dim_);
        if (resolved_quant_ == Quantization::SQ4U) {
            sq42u::ScopedBuildLayout layout_guard(cfg_.advanced.sq4u_layout);
            dense_->buildSQ4U(resolved_pca_dim_, nullptr, 0);
        } else if (resolved_quant_ == Quantization::RaBitQFS) {
            dense_->buildRaBitQFS(cfg_.advanced.rabitq_fs_bits, cfg_.advanced.rabitq_fs_dim,
                                  cfg_.advanced.coloc_ram_cap_bytes);
        }
        SearchConfig warm_cfg;
        warm_cfg.k = 10;
        warm_cfg.ef = 64;
        dense_->warmupSearchCaches(resolveSearchParameters(warm_cfg));
        return;
    }
    HnswBuildParams hp;
    hp.M = cfg_.m;
    hp.M0 = (cfg_.advanced.m0 > 0) ? cfg_.advanced.m0 : (2 * cfg_.m);
    hp.M_upper = kDefaultUpperM;
    hp.ef_construction = cfg_.ef_construction;
    hp.alpha = cfg_.advanced.alpha;
    hp.keep_pruned = cfg_.advanced.keep_pruned;
    hp.seed = cfg_.advanced.seed;
    hp.n_threads = cfg_.advanced.n_threads;
    hp.quantized_build = cfg_.advanced.quantized_build;
    hp.shuffle_order = cfg_.advanced.shuffle_order;
    hp.refine_passes = cfg_.advanced.refine_passes;
    hp.refine_alpha = cfg_.advanced.refine_alpha;
    hp.refine_efc = 0;
    buildHnswGraph(*dense_, hp);
    dense_->setMaxEdges(hp.M0);

    if (learn_nbrs && n_learn > 0 && k_nbrs > 0) {
        const int k_use = cfg_.m;
        const int max_extra = cfg_.m;
        const int max_total = std::max(64, 3 * cfg_.m);
        dense_->injectOodEdges(learn_nbrs, n_learn, k_nbrs, k_use, max_extra, max_total);
    }

    std::vector<float> learn_sph;
    const float* pca_ptr = learn_data;
    if (learn_data && n_learn > 0 && cfg_.metric == Metric::InnerProduct) {
        learn_sph.resize(n_learn * static_cast<size_t>(internal_dim_));
        for (size_t i = 0; i < n_learn; ++i) {
            const float* src = learn_data + i * static_cast<size_t>(cfg_.dimension);
            float* dst = learn_sph.data() + i * static_cast<size_t>(internal_dim_);
            std::memcpy(dst, src, static_cast<size_t>(cfg_.dimension) * sizeof(float));
            dst[cfg_.dimension] = 0.0f;
        }
        pca_ptr = learn_sph.data();
    }
    if (learn_data && n_learn > 0 && learn_nbrs && k_nbrs > 0) {
        const int max_total = std::max(64, 3 * cfg_.m);
        dense_->injectOodBridgeEdges(pca_ptr, learn_nbrs, n_learn, k_nbrs, 24, std::max(1, cfg_.m / 2), max_total);
        if (n_learn >= 1024) {
            const int ood_k = (cfg_.advanced.emeans_clusters > 0) ? cfg_.advanced.emeans_clusters : 256;
            dense_->buildOodQueryRouter(pca_ptr, n_learn, learn_nbrs, k_nbrs, ood_k, 4);
        }
    }
    finalizeDenseBuild(pca_ptr, (learn_data && n_learn > 0) ? n_learn : 0);
}

void Index::build(const float* data, size_t n) {
    if (cfg_.metric == Metric::Hamming) {
        throw std::invalid_argument("ArcFlare::Index::build: use buildBinary() for Metric::Hamming");
    }
    if (!data && n > 0) {
        throw std::invalid_argument("ArcFlare::Index::build: data is null");
    }
    initEngine(n);
    if (n == 0) return;

    ingestFloat32(data, n);
    if (cfg_.advanced.fp32_rerank) {
        const auto mode = toRawF32Metric(cfg_.metric);
        if (mode != ArcFlareIndex::RawF32Metric::None) {
            dense_->setRawF32(data, n, cfg_.dimension, mode);
        }
    }
    if (cfg_.advanced.defer_build) return;
    buildGraphAndFinalize(nullptr, 0, nullptr, 0);
}

void Index::buildUint8(const uint8_t* data, size_t n) {
    if (cfg_.metric == Metric::Hamming) {
        buildBinary(data, n);
        return;
    }
    if (!data && n > 0) {
        throw std::invalid_argument("ArcFlare::Index::buildUint8: data is null");
    }
    initEngine(n);
    if (n == 0) return;

    ingestUint8(data, n);
    if (cfg_.advanced.defer_build) return;
    buildGraphAndFinalize(nullptr, 0, nullptr, 0);
}

void Index::buildBinary(const uint8_t* data, size_t n) {
    if (cfg_.metric != Metric::Hamming) {
        throw std::invalid_argument("ArcFlare::Index::buildBinary requires Metric::Hamming");
    }
    if (!data && n > 0) {
        throw std::invalid_argument("ArcFlare::Index::buildBinary: data is null");
    }
    if (!binary_) {
        binary_ = std::make_unique<BinaryIndex>(static_cast<size_t>(cfg_.dimension / 8));
    }
    BinaryBuildParams bp;
    bp.M = cfg_.m;
    bp.M0 = cfg_.advanced.m0;
    bp.M_upper = kDefaultUpperM;
    bp.ef_construction = cfg_.ef_construction;
    bp.alpha = cfg_.advanced.alpha;
    bp.keep_pruned = cfg_.advanced.keep_pruned;
    bp.seed = cfg_.advanced.seed;
    bp.n_threads = (cfg_.advanced.n_threads > 0) ? cfg_.advanced.n_threads : 0;
    bp.reorder = cfg_.advanced.reorder && (cfg_.advanced.reorder_mode != ReorderMode::None);
    binary_->build(data, n, bp);
}

void Index::buildOod(const float* data, size_t n, const float* learn_data, size_t n_learn, const int32_t* learn_nbrs,
                     int k_nbrs) {
    if (cfg_.metric == Metric::Hamming) {
        throw std::invalid_argument("ArcFlare::Index::buildOod is not applicable to Metric::Hamming");
    }
    if (!data && n > 0) {
        throw std::invalid_argument("ArcFlare::Index::buildOod: data is null");
    }
    initEngine(n);
    if (n == 0) return;

    ingestFloat32(data, n);
    if (cfg_.advanced.fp32_rerank) {
        const auto mode = toRawF32Metric(cfg_.metric);
        if (mode != ArcFlareIndex::RawF32Metric::None) {
            dense_->setRawF32(data, n, cfg_.dimension, mode);
        }
    }
    buildGraphAndFinalize(learn_data, n_learn, learn_nbrs, k_nbrs);
}

void Index::buildOodUint8(const uint8_t* data, size_t n, const float* learn_data, size_t n_learn,
                          const int32_t* learn_nbrs, int k_nbrs) {
    if (cfg_.metric == Metric::Hamming) {
        throw std::invalid_argument("ArcFlare::Index::buildOodUint8 is not applicable to Metric::Hamming");
    }
    if (!data && n > 0) {
        throw std::invalid_argument("ArcFlare::Index::buildOodUint8: data is null");
    }
    initEngine(n);
    if (n == 0) return;

    ingestUint8(data, n);
    buildGraphAndFinalize(learn_data, n_learn, learn_nbrs, k_nbrs);
}

void Index::beginBuild(size_t expected_n) {
    if (cfg_.metric == Metric::Hamming) {
        throw std::invalid_argument("ArcFlare::Index::beginBuild: Hamming is not supported");
    }
    initEngine(expected_n);
    dense_->releaseSignMag();
    if (expected_n > 0) dense_->reserveRaw(expected_n);
    ip_max_norm_ = 0.0f;
    build_in_progress_ = true;
    build_expected_n_ = expected_n;
    build_ingested_n_ = 0;
}

void Index::appendBuildChunk(const float* data, size_t n) {
    if (!build_in_progress_) {
        throw std::logic_error("ArcFlare::Index::appendBuildChunk: call beginBuild() first");
    }
    if (n == 0) return;
    if (!data) {
        throw std::invalid_argument("ArcFlare::Index::appendBuildChunk: data is null");
    }
    if (n > build_expected_n_ - build_ingested_n_) {
        throw std::length_error("ArcFlare::Index::appendBuildChunk: chunk exceeds expected_n");
    }
    const int nt = cfg_.advanced.n_threads;
    if (cfg_.metric == Metric::InnerProduct) {
        const float chunk_max = computeMaxNormParallel(data, n, cfg_.dimension, nt);
        if (chunk_max > ip_max_norm_) ip_max_norm_ = chunk_max;
        dense_->appendRawBuildChunk(data, n, cfg_.dimension, /*normalize_unit=*/false, nt);
    } else {
        const bool normalize_unit = (cfg_.metric == Metric::Cosine);
        dense_->appendRawBuildChunk(data, n, cfg_.dimension, normalize_unit, nt);
    }
    build_ingested_n_ += n;
}

void Index::finalizeBuild() {
    if (!build_in_progress_) {
        throw std::logic_error("ArcFlare::Index::finalizeBuild: call beginBuild() first");
    }
    build_in_progress_ = false;
    const size_t n = build_ingested_n_;
    build_expected_n_ = 0;
    build_ingested_n_ = 0;
    if (n == 0) {
        throw std::runtime_error("ArcFlare::Index::finalizeBuild: no vectors appended");
    }
    const int nt = cfg_.advanced.n_threads;
    if (cfg_.metric == Metric::InnerProduct) {
        if (ip_max_norm_ <= 0.0f) ip_max_norm_ = 1.0f;
        dense_->finalizeRawSphericalIP(ip_max_norm_, nt);
    }
    dense_->finalizeRawBuild();
    if (cfg_.advanced.defer_build) return;
    buildGraphAndFinalize(nullptr, 0, nullptr, 0);
}

uint32_t Index::insert(const float* vec) {
    if (cfg_.metric == Metric::Hamming) {
        throw std::invalid_argument("ArcFlare::Index::insert: use insertBinary() for Metric::Hamming");
    }
    if (!vec) throw std::invalid_argument("ArcFlare::Index::insert: vec is null");
    if (!dense_) initEngine(0);
    const bool deferred = cfg_.advanced.defer_build && !dense_->hasMultiTier();
    if (!deferred) {
        if (dense_->prop().max_edges <= 0) {
            dense_->setMaxEdges((cfg_.advanced.m0 > 0) ? cfg_.advanced.m0 : (2 * cfg_.m));
        }
        if (dense_->hasSQ4U()) {
            dense_->enableFastDynamic(true);
            const int ef_cand = std::max(cfg_.ef_construction, std::max(48, std::min(2 * cfg_.m, 256)));
            dense_->setInsertSq4uCandidates(true, ef_cand);
        }
    }

    std::vector<float> v(static_cast<size_t>(internal_dim_));
    if (cfg_.metric == Metric::InnerProduct) {
        float s2 = 0.0f;
        for (int d = 0; d < cfg_.dimension; ++d) s2 += vec[d] * vec[d];
        const float norm = std::sqrt(s2);
        if (dense_->size() == 0) {
            ip_max_norm_ = (norm > 0.0f) ? norm : 1.0f;
        } else if (norm > ip_max_norm_ * 1.0001f) {
            throw std::invalid_argument(
                "ArcFlare::Index::insert: InnerProduct vector norm exceeds build ip_max_norm; rebuild index");
        }
        const float denom = (ip_max_norm_ > 0.0f) ? ip_max_norm_ : 1.0f;
        const float inv = 1.0f / denom;
        float scaled_s2 = 0.0f;
        for (int d = 0; d < cfg_.dimension; ++d) {
            const float sv = vec[d] * inv;
            v[static_cast<size_t>(d)] = sv;
            scaled_s2 += sv * sv;
        }
        const float rem = 1.0f - scaled_s2;
        v[static_cast<size_t>(cfg_.dimension)] = (rem > 0.0f) ? std::sqrt(rem) : 0.0f;
    } else {
        std::memcpy(v.data(), vec, static_cast<size_t>(cfg_.dimension) * sizeof(float));
    }
    if (deferred) {
        const size_t new_id = dense_->nodeCount();
        dense_->insertBatch(v.data(), 1, 1);
        if (cfg_.advanced.fp32_rerank || dense_->hasRawF32()) {
            const auto mode = toRawF32Metric(cfg_.metric);
            if (mode != ArcFlareIndex::RawF32Metric::None) {
                dense_->appendRawF32Row(static_cast<uint32_t>(new_id), vec, cfg_.dimension, mode);
            }
        }
        return dense_->externalIdOf(static_cast<uint32_t>(new_id));
    }
    const uint32_t iid = dense_->insert(v);
    if (cfg_.advanced.fp32_rerank || dense_->hasRawF32()) {
        const auto mode = toRawF32Metric(cfg_.metric);
        if (mode != ArcFlareIndex::RawF32Metric::None) {
            dense_->appendRawF32Row(iid, vec, cfg_.dimension, mode);
        }
    }
    return dense_->externalIdOf(iid);
}

void Index::insertBatch(const float* data, size_t n, int n_threads) {
    if (cfg_.metric == Metric::Hamming) {
        throw std::invalid_argument("ArcFlare::Index::insertBatch: use insertBinary() for Metric::Hamming");
    }
    if (n == 0) return;
    if (!data) throw std::invalid_argument("ArcFlare::Index::insertBatch: data is null");
    if (!dense_) initEngine(n);
    const bool deferred = cfg_.advanced.defer_build && !dense_->hasMultiTier();
    if (!deferred) {
        if (dense_->prop().max_edges <= 0) {
            dense_->setMaxEdges((cfg_.advanced.m0 > 0) ? cfg_.advanced.m0 : (2 * cfg_.m));
        }
        if (dense_->hasSQ4U()) {
            dense_->enableFastDynamic(true);
            const int ef_cand = std::max(cfg_.ef_construction, std::max(48, std::min(2 * cfg_.m, 256)));
            dense_->setInsertSq4uCandidates(true, ef_cand);
        }
    }

    const int nt = (n_threads > 0) ? n_threads : cfg_.advanced.n_threads;
    const size_t bs = static_cast<size_t>(kDefaultBatchSize);

    if (cfg_.metric == Metric::InnerProduct) {
        ip_max_norm_ = std::max(ip_max_norm_, computeMaxNormParallel(data, n, cfg_.dimension, nt));
        const size_t ip_bs = std::min<size_t>(bs, 65536u);
        const float inv = 1.0f / ip_max_norm_;
        std::vector<float> sph_buf(std::min(ip_bs, n) * static_cast<size_t>(internal_dim_));
        for (size_t off = 0; off < n; off += ip_bs) {
            const size_t cnt = std::min(ip_bs, n - off);
            const size_t base_id = dense_->nodeCount();
            transformSphericalIPChunk(data + off * static_cast<size_t>(cfg_.dimension), sph_buf.data(), cnt,
                                      cfg_.dimension, inv, nt);
            dense_->insertBatch(sph_buf.data(), static_cast<int>(cnt), nt);
            if (cfg_.advanced.fp32_rerank || dense_->hasRawF32()) {
                for (size_t i = 0; i < cnt; ++i) {
                    dense_->appendRawF32Row(static_cast<uint32_t>(base_id + i),
                                            data + (off + i) * static_cast<size_t>(cfg_.dimension), cfg_.dimension,
                                            ArcFlareIndex::RawF32Metric::InnerProduct);
                }
            }
        }
    } else {
        for (size_t off = 0; off < n; off += bs) {
            const int cnt = static_cast<int>(std::min(bs, n - off));
            const size_t base_id = dense_->nodeCount();
            dense_->insertBatch(data + off * static_cast<size_t>(internal_dim_), cnt, nt);
            if (cfg_.advanced.fp32_rerank || dense_->hasRawF32()) {
                const auto mode = toRawF32Metric(cfg_.metric);
                if (mode != ArcFlareIndex::RawF32Metric::None) {
                    for (int i = 0; i < cnt; ++i) {
                        dense_->appendRawF32Row(static_cast<uint32_t>(base_id + static_cast<size_t>(i)),
                                                data + (off + static_cast<size_t>(i)) *
                                                           static_cast<size_t>(cfg_.dimension),
                                                cfg_.dimension, mode);
                    }
                }
            }
        }
    }
}

uint32_t Index::insertBinary(const uint8_t* vec) {
    if (cfg_.metric != Metric::Hamming || !binary_) {
        throw std::invalid_argument("ArcFlare::Index::insertBinary requires Metric::Hamming");
    }
    return binary_->insert(vec);
}

__attribute__((noinline, cold)) bool Index::update(uint32_t id, const float* vec) {
    if (cfg_.metric == Metric::Hamming) {
        throw std::invalid_argument("ArcFlare::Index::update: use updateBinary() for Metric::Hamming");
    }
    if (!vec) throw std::invalid_argument("ArcFlare::Index::update: vec is null");
    if (!dense_ || dense_->size() == 0) return false;
    const bool deferred = cfg_.advanced.defer_build && !dense_->hasMultiTier();
    if (!deferred) {
        if (dense_->prop().max_edges <= 0) {
            dense_->setMaxEdges((cfg_.advanced.m0 > 0) ? cfg_.advanced.m0 : (2 * cfg_.m));
        }
        if (dense_->hasSQ4U()) {
            dense_->enableFastDynamic(true);
            const int ef_cand = std::max(cfg_.ef_construction, std::max(48, std::min(2 * cfg_.m, 256)));
            dense_->setInsertSq4uCandidates(true, ef_cand);
        }
    }
    std::vector<float> v(static_cast<size_t>(internal_dim_));
    if (cfg_.metric == Metric::InnerProduct) {
        float s2 = 0.0f;
        for (int d = 0; d < cfg_.dimension; ++d) s2 += vec[d] * vec[d];
        const float norm = std::sqrt(s2);
        if (norm > ip_max_norm_ * 1.0001f) {
            throw std::invalid_argument(
                "ArcFlare::Index::update: InnerProduct vector norm exceeds build ip_max_norm; rebuild index");
        }
        const float denom = (ip_max_norm_ > 0.0f) ? ip_max_norm_ : 1.0f;
        const float inv = 1.0f / denom;
        float scaled_s2 = 0.0f;
        for (int d = 0; d < cfg_.dimension; ++d) {
            const float sv = vec[d] * inv;
            v[static_cast<size_t>(d)] = sv;
            scaled_s2 += sv * sv;
        }
        const float rem = 1.0f - scaled_s2;
        v[static_cast<size_t>(cfg_.dimension)] = (rem > 0.0f) ? std::sqrt(rem) : 0.0f;
    } else {
        std::memcpy(v.data(), vec, static_cast<size_t>(cfg_.dimension) * sizeof(float));
    }
    return dense_->updateByExternalId(id, v, dense_->hasRawF32() ? vec : nullptr, cfg_.dimension);
}

__attribute__((noinline, cold)) bool Index::updateBinary(uint32_t id, const uint8_t* vec) {
    if (cfg_.metric != Metric::Hamming || !binary_) {
        throw std::invalid_argument("ArcFlare::Index::updateBinary requires Metric::Hamming");
    }
    if (!vec) throw std::invalid_argument("ArcFlare::Index::updateBinary: vec is null");
    return binary_->update(id, vec);
}

__attribute__((noinline, cold)) void Index::flush() {
    if (cfg_.metric == Metric::Hamming) {
        if (binary_) binary_->flush();
    } else if (dense_) {
        dense_->flush();
        if (dense_->hasMultiTier()) {
            SearchConfig warm_cfg;
            warm_cfg.k = 10;
            warm_cfg.ef = 64;
            dense_->warmupSearchCaches(resolveSearchParameters(warm_cfg));
        }
    }
    if (!bound_dir_.empty()) {
        save(bound_dir_);
    }
}

__attribute__((noinline, cold)) void Index::flush(const std::string& dir) {
    if (dir.empty()) {
        flush();
        return;
    }
    if (cfg_.metric == Metric::Hamming) {
        if (binary_) binary_->flush();
    } else if (dense_) {
        dense_->flush();
        if (dense_->hasMultiTier()) {
            SearchConfig warm_cfg;
            warm_cfg.k = 10;
            warm_cfg.ef = 64;
            dense_->warmupSearchCaches(resolveSearchParameters(warm_cfg));
        }
    }
    save(dir);
}

bool Index::remove(uint32_t id) {
    if (cfg_.metric == Metric::Hamming) {
        if (!binary_) return false;
        const bool ok = binary_->remove(id);
        if (ok && metadata_) metadata_->removeId(id);
        return ok;
    }
    if (!dense_) return false;
    const bool ok = dense_->removeByExternalId(id);
    if (ok && metadata_) metadata_->removeId(id);
    return ok;
}

void Index::rebalance(size_t new_m, size_t new_ef_construction) {
    if (new_m > 0) {
        if (new_m < 2) throw std::invalid_argument("ArcFlare::Index::rebalance: new_m must be >= 2");
        cfg_.m = static_cast<int>(new_m);
    }
    if (new_ef_construction > 0) {
        cfg_.ef_construction = static_cast<int>(new_ef_construction);
    }
    if (cfg_.metric == Metric::Hamming || !dense_) return;
    dense_->rebuild();
    if (dense_->size() == 0) return;
    dense_->buildMultiTierLight();
    HnswBuildParams hp;
    hp.M = cfg_.m;
    hp.M0 = (cfg_.advanced.m0 > 0) ? cfg_.advanced.m0 : (2 * cfg_.m);
    hp.M_upper = kDefaultUpperM;
    hp.ef_construction = cfg_.ef_construction;
    hp.alpha = cfg_.advanced.alpha;
    hp.keep_pruned = cfg_.advanced.keep_pruned;
    hp.seed = cfg_.advanced.seed;
    hp.n_threads = cfg_.advanced.n_threads;
    hp.quantized_build = cfg_.advanced.quantized_build;
    hp.shuffle_order = cfg_.advanced.shuffle_order;
    hp.refine_passes = cfg_.advanced.refine_passes;
    hp.refine_alpha = cfg_.advanced.refine_alpha;
    hp.refine_efc = 0;
    buildHnswGraph(*dense_, hp, /*allow_reordered=*/true);
    dense_->setMaxEdges(hp.M0);
    finalizeDenseBuild(nullptr, 0);
}

MetadataStore& Index::metadata() {
    if (!metadata_) metadata_ = std::make_unique<MetadataStore>();
    return *metadata_;
}

void Index::setAttrInt(uint32_t id, std::string_view field, int64_t val) {
    metadata().setInt(id, field, val);
}
void Index::setAttrDouble(uint32_t id, std::string_view field, double val) {
    metadata().setDouble(id, field, val);
}
void Index::setAttrString(uint32_t id, std::string_view field, std::string val) {
    metadata().setString(id, field, std::move(val));
}
void Index::removeAttributes(uint32_t id) {
    if (metadata_) metadata_->removeId(id);
}

SearchParameters Index::resolveSearchParameters(const SearchConfig& cfg) const noexcept {
    SearchParameters sp;
    sp.k = (cfg.k > 0) ? cfg.k : 1;
    sp.ef = (cfg.ef > 0) ? cfg.ef : std::max(64, sp.k);

    const auto& adv = cfg.advanced;
    sp.term_eps = adv.term_eps;
    sp.hnsw_seed = true;
    sp.max_visits = 0;
    sp.rerank_factor = 0;
    sp.adaptive_stop = adv.adaptive_stop;

    if (resolved_quant_ == Quantization::SQ4U && dense_ && dense_->hasSQ4U()) {
        sp.beam_mode = BeamMode::SQ4U;
        sp.sq4u = true;
        sp.perdim_sq8 = false;
        sp.pf2hop = true;
        sp.rerank_n = (adv.rerank_n != 0) ? adv.rerank_n : std::max(sp.ef, sp.k);
    } else if (resolved_quant_ == Quantization::PerDimSQ8) {
        sp.beam_mode = BeamMode::FP16;
        sp.sq4u = false;
        sp.perdim_sq8 = true;
        sp.pf2hop = true;
        sp.rerank_n = (adv.rerank_n != 0) ? adv.rerank_n
                                          : ((sp.k <= 32) ? std::min(sp.ef, std::max(sp.k * 2, 24))
                                                          : std::max(sp.k, std::min(sp.ef, 128)));
    } else if (resolved_quant_ == Quantization::RaBitQFS && dense_ && dense_->hasRaBitQFS()) {
        sp.beam_mode = BeamMode::RaBitQ;
        sp.sq4u = false;
        sp.perdim_sq8 = false;
        sp.pf2hop = true;
        sp.rerank_n = (adv.rerank_n != 0) ? adv.rerank_n : std::max(sp.ef, sp.k);
    } else {
        sp.beam_mode = BeamMode::FP16;
        sp.sq4u = false;
        sp.perdim_sq8 = false;
        sp.pf2hop = false;
        sp.rerank_n = (adv.rerank_n != 0) ? adv.rerank_n : std::max(sp.ef, sp.k);
    }
    return sp;
}

void Index::searchPreparedInto(const float* query, const SearchParameters& sp, SearchContext& ctx, uint32_t* out_ids,
                               float* out_dists) const {
    if (cfg_.metric == Metric::Hamming || !dense_) {
        throw std::runtime_error("ArcFlare::Index::searchPreparedInto: dense index is not initialized");
    }
    if (cfg_.metric == Metric::InnerProduct) {
        StackOrHeapBuf<float, 1024> q_pad(static_cast<size_t>(internal_dim_));
        std::memcpy(q_pad.data(), query, static_cast<size_t>(cfg_.dimension) * sizeof(float));
        q_pad[static_cast<size_t>(cfg_.dimension)] = 0.0f;
        dense_->searchFlat(q_pad.data(), internal_dim_, sp, ctx, out_ids, out_dists);
    } else {
        dense_->searchFlat(query, internal_dim_, sp, ctx, out_ids, out_dists);
    }
}

void Index::searchInto(const float* query, const SearchConfig& cfg, SearchContext& ctx, uint32_t* out_ids,
                       float* out_dists) const {
    searchPreparedInto(query, resolveSearchParameters(cfg), ctx, out_ids, out_dists);
}

std::vector<SearchResult> Index::search(const float* query, const SearchConfig& cfg) const {
    if (cfg_.metric == Metric::Hamming || !dense_) {
        throw std::runtime_error("ArcFlare::Index::search: dense index is not initialized");
    }
    const int k = (cfg.k > 0) ? cfg.k : 1;
    StackOrHeapBuf<uint32_t, 64> ids(static_cast<size_t>(k));
    StackOrHeapBuf<float, 64> dists(static_cast<size_t>(k));
    thread_local SearchContext tl_ctx;
    searchPreparedInto(query, resolveSearchParameters(cfg), tl_ctx, ids.data(), dists.data());

    std::vector<SearchResult> res;
    res.reserve(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) {
        if (ids[static_cast<size_t>(i)] == UINT32_MAX) break;
        res.push_back({ids[static_cast<size_t>(i)], dists[static_cast<size_t>(i)], 0.0f});
    }
    return res;
}

void Index::searchBatchPrepared(const float* queries, size_t nq, const SearchParameters& sp, int n_threads,
                                uint32_t* out_ids, float* out_dists) const {
    if (cfg_.metric == Metric::Hamming || !dense_) {
        throw std::runtime_error("ArcFlare::Index::searchBatchPrepared: dense index is not initialized");
    }
    if (nq == 0) return;

    if (cfg_.metric == Metric::InnerProduct) {
        const size_t dim = static_cast<size_t>(cfg_.dimension);
        const size_t idim = static_cast<size_t>(internal_dim_);
        const size_t need = nq * idim;
        thread_local std::vector<float> tl_q_pad;
        if (tl_q_pad.size() < need) {
            tl_q_pad.resize(need);
        }
        float* pad_ptr = tl_q_pad.data();
#ifdef _OPENMP
        const int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nt) if (nq >= 256)
#endif
        for (size_t i = 0; i < nq; ++i) {
            float* dst = pad_ptr + i * idim;
            std::memcpy(dst, queries + i * dim, dim * sizeof(float));
            dst[dim] = 0.0f;
        }
        dense_->searchBatchFlat(pad_ptr, static_cast<int>(nq), internal_dim_, sp, n_threads, out_ids, out_dists);
    } else {
        dense_->searchBatchFlat(queries, static_cast<int>(nq), internal_dim_, sp, n_threads, out_ids, out_dists);
    }
}

void Index::searchBatch(const float* queries, size_t nq, const SearchConfig& cfg, uint32_t* out_ids,
                        float* out_dists) const {
    searchBatchPrepared(queries, nq, resolveSearchParameters(cfg), cfg.n_threads, out_ids, out_dists);
}

std::vector<std::vector<SearchResult>> Index::searchBatch(const float* queries, size_t nq,
                                                          const SearchConfig& cfg) const {
    if (cfg_.metric == Metric::Hamming || !dense_) {
        throw std::runtime_error("ArcFlare::Index::searchBatch: dense index is not initialized");
    }
    if (nq == 0) return {};
    const size_t k = static_cast<size_t>(cfg.k > 0 ? cfg.k : 1);
    std::vector<uint32_t> ids(nq * k, UINT32_MAX);
    std::vector<float> dists(nq * k, 0.0f);
    searchBatch(queries, nq, cfg, ids.data(), dists.data());

    std::vector<std::vector<SearchResult>> out(nq);
    for (size_t i = 0; i < nq; ++i) {
        auto& row = out[i];
        row.reserve(k);
        const size_t base = i * k;
        for (size_t j = 0; j < k; ++j) {
            if (ids[base + j] == UINT32_MAX) break;
            row.push_back({ids[base + j], dists[base + j], 0.0f});
        }
    }
    return out;
}

void Index::searchBinaryInto(const uint8_t* query, const SearchConfig& cfg, int64_t* out_ids,
                             uint32_t* out_dists) const {
    if (cfg_.metric != Metric::Hamming || !binary_) {
        throw std::runtime_error("ArcFlare::Index::searchBinaryInto: binary index is not initialized");
    }
    const int k = (cfg.k > 0) ? cfg.k : 1;
    const int ef = (cfg.ef > 0) ? cfg.ef : std::max(64, k);
    binary_->searchSingle1T(query, k, ef, out_ids, out_dists, cfg.advanced.term_eps);
}

void Index::searchBinaryBatch(const uint8_t* queries, size_t nq, const SearchConfig& cfg, int64_t* out_ids,
                              uint32_t* out_dists) const {
    if (cfg_.metric != Metric::Hamming || !binary_) {
        throw std::runtime_error("ArcFlare::Index::searchBinaryBatch: binary index is not initialized");
    }
    const int k = (cfg.k > 0) ? cfg.k : 1;
    const int ef = (cfg.ef > 0) ? cfg.ef : std::max(64, k);
    binary_->searchBatch(queries, nq, k, ef, out_ids, out_dists, cfg.n_threads, cfg.advanced.term_eps);
}

std::vector<std::vector<SearchResult>> Index::searchBinaryBatch(const uint8_t* queries, size_t nq,
                                                                const SearchConfig& cfg) const {
    if (cfg_.metric != Metric::Hamming || !binary_) {
        throw std::runtime_error("ArcFlare::Index::searchBinaryBatch: binary index is not initialized");
    }
    if (nq == 0) return {};
    const size_t k = static_cast<size_t>(cfg.k > 0 ? cfg.k : 1);
    std::vector<int64_t> ids(nq * k, int64_t(-1));
    std::vector<uint32_t> dists(nq * k, uint32_t(0));
    searchBinaryBatch(queries, nq, cfg, ids.data(), dists.data());

    std::vector<std::vector<SearchResult>> out(nq);
    for (size_t i = 0; i < nq; ++i) {
        auto& row = out[i];
        row.reserve(k);
        const size_t base = i * k;
        for (size_t j = 0; j < k; ++j) {
            if (ids[base + j] < 0) break;
            row.push_back({static_cast<uint32_t>(ids[base + j]), static_cast<float>(dists[base + j]), 0.0f});
        }
    }
    return out;
}

std::vector<SearchResult> Index::searchBinary(const uint8_t* query, const SearchConfig& cfg) const {
    const int k = (cfg.k > 0) ? cfg.k : 1;
    StackOrHeapBuf<int64_t, 64> ids(static_cast<size_t>(k));
    StackOrHeapBuf<uint32_t, 64> dists(static_cast<size_t>(k));
    std::fill_n(ids.data(), static_cast<size_t>(k), int64_t(-1));
    std::fill_n(dists.data(), static_cast<size_t>(k), uint32_t(0));
    searchBinaryInto(query, cfg, ids.data(), dists.data());

    std::vector<SearchResult> res;
    res.reserve(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) {
        if (ids[static_cast<size_t>(i)] < 0) break;
        res.push_back({static_cast<uint32_t>(ids[static_cast<size_t>(i)]),
                       static_cast<float>(dists[static_cast<size_t>(i)]), 0.0f});
    }
    return res;
}

void Index::searchInto(const float* query, const FilterView& filter, const SearchConfig& cfg, SearchContext& ctx,
                       uint32_t* out_ids, float* out_dists) const {
    if (cfg_.metric == Metric::Hamming || !dense_) {
        throw std::runtime_error("ArcFlare::Index::searchInto: dense index is not initialized");
    }
    const SearchParameters sp = resolveSearchParameters(cfg);
    if (cfg_.metric == Metric::InnerProduct) {
        StackOrHeapBuf<float, 1024> q_pad(static_cast<size_t>(internal_dim_));
        std::memcpy(q_pad.data(), query, static_cast<size_t>(cfg_.dimension) * sizeof(float));
        q_pad[static_cast<size_t>(cfg_.dimension)] = 0.0f;
        dense_->searchFiltered(q_pad.data(), internal_dim_, filter, sp, ctx, out_ids, out_dists);
    } else {
        dense_->searchFiltered(query, internal_dim_, filter, sp, ctx, out_ids, out_dists);
    }
}

void Index::buildTags(const uint64_t* doc_indptr, const uint32_t* doc_tags, size_t n_docs, size_t n_tags) {
    if (cfg_.metric == Metric::Hamming || !dense_) {
        throw std::runtime_error("ArcFlare::Index::buildTags: dense index is not initialized");
    }
    dense_->buildTagIndex(doc_indptr, doc_tags, n_docs, n_tags);
}

void Index::searchBatchTags(const float* queries, size_t nq, const uint64_t* q_indptr, const uint32_t* q_tags,
                            const SearchConfig& cfg, uint32_t* out_ids, float* out_dists) const {
    if (cfg_.metric == Metric::Hamming || !dense_) {
        throw std::runtime_error("ArcFlare::Index::searchBatchTags: dense index is not initialized");
    }
    if (nq == 0) return;
    const SearchParameters sp = resolveSearchParameters(cfg);
    if (cfg_.metric == Metric::InnerProduct) {
        std::vector<float> q_pad(nq * static_cast<size_t>(internal_dim_), 0.0f);
        for (size_t i = 0; i < nq; ++i) {
            std::memcpy(q_pad.data() + i * static_cast<size_t>(internal_dim_),
                        queries + i * static_cast<size_t>(cfg_.dimension),
                        static_cast<size_t>(cfg_.dimension) * sizeof(float));
        }
        dense_->searchBatchFilteredTags(q_pad.data(), static_cast<int>(nq), internal_dim_, q_indptr, q_tags, sp,
                                        cfg.n_threads, out_ids, out_dists);
    } else {
        dense_->searchBatchFilteredTags(queries, static_cast<int>(nq), internal_dim_, q_indptr, q_tags, sp,
                                        cfg.n_threads, out_ids, out_dists);
    }
}

void Index::searchInto(const float* query, const Filter& filter, const SearchConfig& cfg, SearchContext& ctx,
                       uint32_t* out_ids, float* out_dists) const {
    if (filter.empty()) {
        searchInto(query, FilterView::none(), cfg, ctx, out_ids, out_dists);
        return;
    }
    if (!metadata_) {
        throw std::runtime_error("ArcFlare::Index::searchInto: Filter expression requires MetadataStore");
    }
    auto& scratch = ctx.ensureFilterScratch();
    const int k_out = (cfg.k > 0) ? cfg.k : 1;
    const size_t max_fast_ids = std::max<size_t>(4096u, 4u * static_cast<size_t>(k_out));
    if (metadata_->tryEvaluateToIds(filter, max_fast_ids, scratch.batch_ids)) {
        const FilterView fv =
            FilterView::fromIds(scratch.batch_ids.data(), scratch.batch_ids.size(), FilterScope::External);
        searchInto(query, fv, cfg, ctx, out_ids, out_dists);
        return;
    }
    const size_t n_nodes = std::max(dense_->nodeCount(), metadata_->maxNodeSpan());
    const size_t n_words = (n_nodes + 63u) >> 6;
    scratch.eval_words.resize(std::max<size_t>(1u, n_words), 0ULL);
    metadata_->evaluateToBitset(filter, n_nodes, scratch.eval_words.data());
    const FilterView fv = FilterView::fromBitset(scratch.eval_words.data(), n_nodes, FilterScope::External);
    searchInto(query, fv, cfg, ctx, out_ids, out_dists);
}

std::vector<SearchResult> Index::search(const float* query, const FilterView& filter, const SearchConfig& cfg) const {
    const int k = (cfg.k > 0) ? cfg.k : 1;
    StackOrHeapBuf<uint32_t, 64> ids(static_cast<size_t>(k));
    StackOrHeapBuf<float, 64> dists(static_cast<size_t>(k));
    thread_local SearchContext tl_ctx;
    searchInto(query, filter, cfg, tl_ctx, ids.data(), dists.data());
    std::vector<SearchResult> res;
    res.reserve(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) {
        if (ids[static_cast<size_t>(i)] == UINT32_MAX) break;
        res.push_back({ids[static_cast<size_t>(i)], dists[static_cast<size_t>(i)], 0.0f});
    }
    return res;
}

std::vector<SearchResult> Index::search(const float* query, const Filter& filter, const SearchConfig& cfg) const {
    if (filter.empty()) return search(query, FilterView::none(), cfg);
    if (!metadata_) {
        throw std::runtime_error("ArcFlare::Index::search: Filter expression requires MetadataStore");
    }
    const int k = (cfg.k > 0) ? cfg.k : 1;
    StackOrHeapBuf<uint32_t, 64> ids(static_cast<size_t>(k));
    StackOrHeapBuf<float, 64> dists(static_cast<size_t>(k));
    thread_local SearchContext tl_ctx;
    searchInto(query, filter, cfg, tl_ctx, ids.data(), dists.data());
    std::vector<SearchResult> res;
    res.reserve(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) {
        if (ids[static_cast<size_t>(i)] == UINT32_MAX) break;
        res.push_back({ids[static_cast<size_t>(i)], dists[static_cast<size_t>(i)], 0.0f});
    }
    return res;
}

void Index::searchBatch(const float* queries, size_t nq, const FilterView& shared_filter, const SearchConfig& cfg,
                        uint32_t* out_ids, float* out_dists) const {
    if (cfg_.metric == Metric::Hamming || !dense_) {
        throw std::runtime_error("ArcFlare::Index::searchBatch: dense index is not initialized");
    }
    if (nq == 0) return;
    const SearchParameters sp = resolveSearchParameters(cfg);
    if (cfg_.metric == Metric::InnerProduct) {
        const size_t dim = static_cast<size_t>(cfg_.dimension);
        const size_t idim = static_cast<size_t>(internal_dim_);
        thread_local std::vector<float> tl_q_pad;
        if (tl_q_pad.size() < nq * idim) tl_q_pad.resize(nq * idim);
        for (size_t i = 0; i < nq; ++i) {
            float* dst = tl_q_pad.data() + i * idim;
            std::memcpy(dst, queries + i * dim, dim * sizeof(float));
            dst[dim] = 0.0f;
        }
        dense_->searchBatchFiltered(tl_q_pad.data(), static_cast<int>(nq), internal_dim_, &shared_filter, 1, sp,
                                    cfg.n_threads, out_ids, out_dists);
    } else {
        dense_->searchBatchFiltered(queries, static_cast<int>(nq), internal_dim_, &shared_filter, 1, sp, cfg.n_threads,
                                    out_ids, out_dists);
    }
}

void Index::searchBatch(const float* queries, size_t nq, const FilterView* per_query_filters, const SearchConfig& cfg,
                        uint32_t* out_ids, float* out_dists) const {
    if (cfg_.metric == Metric::Hamming || !dense_) {
        throw std::runtime_error("ArcFlare::Index::searchBatch: dense index is not initialized");
    }
    if (nq == 0) return;
    const SearchParameters sp = resolveSearchParameters(cfg);
    const size_t nf = per_query_filters ? nq : 0;
    if (cfg_.metric == Metric::InnerProduct) {
        const size_t dim = static_cast<size_t>(cfg_.dimension);
        const size_t idim = static_cast<size_t>(internal_dim_);
        thread_local std::vector<float> tl_q_pad;
        if (tl_q_pad.size() < nq * idim) tl_q_pad.resize(nq * idim);
        for (size_t i = 0; i < nq; ++i) {
            float* dst = tl_q_pad.data() + i * idim;
            std::memcpy(dst, queries + i * dim, dim * sizeof(float));
            dst[dim] = 0.0f;
        }
        dense_->searchBatchFiltered(tl_q_pad.data(), static_cast<int>(nq), internal_dim_, per_query_filters, nf, sp,
                                    cfg.n_threads, out_ids, out_dists);
    } else {
        dense_->searchBatchFiltered(queries, static_cast<int>(nq), internal_dim_, per_query_filters, nf, sp,
                                    cfg.n_threads, out_ids, out_dists);
    }
}

void Index::searchBatch(const float* queries, size_t nq, const Filter& shared_filter, const SearchConfig& cfg,
                        uint32_t* out_ids, float* out_dists) const {
    if (shared_filter.empty()) {
        searchBatch(queries, nq, FilterView::none(), cfg, out_ids, out_dists);
        return;
    }
    if (!metadata_) {
        throw std::runtime_error("ArcFlare::Index::searchBatch: Filter expression requires MetadataStore");
    }
    const size_t n_nodes = std::max(dense_->nodeCount(), metadata_->maxNodeSpan());
    const size_t n_words = (n_nodes + 63u) >> 6;
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> words(std::max<size_t>(1u, n_words), 0ULL);
    metadata_->evaluateToBitset(shared_filter, n_nodes, words.data());
    searchBatch(queries, nq, FilterView::fromBitset(words.data(), n_nodes, FilterScope::External), cfg, out_ids,
                out_dists);
}

void Index::searchBinaryInto(const uint8_t* query, const FilterView& filter, const SearchConfig& cfg, int64_t* out_ids,
                             uint32_t* out_dists) const {
    if (cfg_.metric != Metric::Hamming || !binary_) {
        throw std::runtime_error("ArcFlare::Index::searchBinaryInto: binary index is not initialized");
    }
    const int k = (cfg.k > 0) ? cfg.k : 1;
    const int ef = (cfg.ef > 0) ? cfg.ef : std::max(64, k);
    thread_local FilteredSearchScratch tl_scratch;
    binary_->searchFiltered(query, filter, k, ef, tl_scratch, out_ids, out_dists, cfg.advanced.term_eps);
}

std::vector<SearchResult> Index::searchBinary(const uint8_t* query, const FilterView& filter,
                                              const SearchConfig& cfg) const {
    const int k = (cfg.k > 0) ? cfg.k : 1;
    StackOrHeapBuf<int64_t, 64> ids(static_cast<size_t>(k));
    StackOrHeapBuf<uint32_t, 64> dists(static_cast<size_t>(k));
    searchBinaryInto(query, filter, cfg, ids.data(), dists.data());
    std::vector<SearchResult> res;
    res.reserve(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) {
        if (ids[static_cast<size_t>(i)] < 0) break;
        res.push_back({static_cast<uint32_t>(ids[static_cast<size_t>(i)]),
                       static_cast<float>(dists[static_cast<size_t>(i)]), 0.0f});
    }
    return res;
}

std::vector<SearchResult> Index::searchBinary(const uint8_t* query, const Filter& filter,
                                              const SearchConfig& cfg) const {
    if (filter.empty()) return searchBinary(query, FilterView::none(), cfg);
    if (!metadata_) {
        throw std::runtime_error("ArcFlare::Index::searchBinary: Filter expression requires MetadataStore");
    }
    const size_t n_nodes = std::max(binary_ ? binary_->size() : 0, metadata_->maxNodeSpan());
    const size_t n_words = (n_nodes + 63u) >> 6;
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> words(std::max<size_t>(1u, n_words), 0ULL);
    metadata_->evaluateToBitset(filter, n_nodes, words.data());
    return searchBinary(query, FilterView::fromBitset(words.data(), n_nodes, FilterScope::External), cfg);
}

void Index::searchBinaryBatch(const uint8_t* queries, size_t nq, const FilterView& shared_filter,
                              const SearchConfig& cfg, int64_t* out_ids, uint32_t* out_dists) const {
    if (cfg_.metric != Metric::Hamming || !binary_) {
        throw std::runtime_error("ArcFlare::Index::searchBinaryBatch: binary index is not initialized");
    }
    if (nq == 0) return;
    const int k = (cfg.k > 0) ? cfg.k : 1;
    const int ef = (cfg.ef > 0) ? cfg.ef : std::max(64, k);
    binary_->searchBatchFiltered(queries, nq, &shared_filter, 1, k, ef, out_ids, out_dists, cfg.n_threads,
                                 cfg.advanced.term_eps);
}

void Index::searchBinaryBatch(const uint8_t* queries, size_t nq, const FilterView* per_query_filters,
                              const SearchConfig& cfg, int64_t* out_ids, uint32_t* out_dists) const {
    if (cfg_.metric != Metric::Hamming || !binary_) {
        throw std::runtime_error("ArcFlare::Index::searchBinaryBatch: binary index is not initialized");
    }
    if (nq == 0) return;
    const int k = (cfg.k > 0) ? cfg.k : 1;
    const int ef = (cfg.ef > 0) ? cfg.ef : std::max(64, k);
    const size_t nf = per_query_filters ? nq : 0;
    binary_->searchBatchFiltered(queries, nq, per_query_filters, nf, k, ef, out_ids, out_dists, cfg.n_threads,
                                 cfg.advanced.term_eps);
}

void Index::searchBinaryBatch(const uint8_t* queries, size_t nq, const Filter& shared_filter, const SearchConfig& cfg,
                              int64_t* out_ids, uint32_t* out_dists) const {
    if (shared_filter.empty()) {
        searchBinaryBatch(queries, nq, FilterView::none(), cfg, out_ids, out_dists);
        return;
    }
    if (!metadata_) {
        throw std::runtime_error("ArcFlare::Index::searchBinaryBatch: Filter expression requires MetadataStore");
    }
    const size_t n_nodes = std::max(binary_ ? binary_->size() : 0, metadata_->maxNodeSpan());
    const size_t n_words = (n_nodes + 63u) >> 6;
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> words(std::max<size_t>(1u, n_words), 0ULL);
    metadata_->evaluateToBitset(shared_filter, n_nodes, words.data());
    searchBinaryBatch(queries, nq, FilterView::fromBitset(words.data(), n_nodes, FilterScope::External), cfg, out_ids,
                      out_dists);
}

size_t Index::size() const noexcept {
    if (cfg_.metric == Metric::Hamming) {
        return binary_ ? binary_->liveSize() : 0;
    }
    return dense_ ? dense_->size() : 0;
}

namespace {

struct UnifiedMetaDisk {
    uint32_t magic;
    uint32_t version;
    int32_t dimension;
    int32_t metric;
    int32_t m;
    int32_t ef_construction;
    int32_t quantization;
    int32_t resolved_quant;
    int32_t resolved_pca_dim;
    int32_t internal_dim;
    float ip_max_norm;
    float alpha;
    int32_t m0;
    int32_t upper_m;
    uint8_t keep_pruned;
    uint8_t reorder;
    uint8_t reorder_mode;
    uint8_t reserved[1];
    int32_t pca_dim;
    uint64_t seed;
    int32_t n_threads;
    int32_t batch_size;
    int32_t k_clusters;
    int32_t n_entry_points;
    int32_t n_cluster_seeds;
    int32_t ood_k_use;
    int32_t ood_max_extra_deg;
    int32_t ood_max_total_deg;
};

struct UnifiedMetaDiskV2Ext {
    uint64_t coloc_ram_cap_bytes;
    int32_t emeans_clusters;
    int32_t sq4u_layout;
    int32_t rabitq_fs_bits;
    int32_t rabitq_fs_dim;
    int32_t refine_passes;
    float refine_alpha;
    uint8_t quantized_build;
    uint8_t shuffle_order;
    uint8_t fp32_rerank;
    uint8_t reserved[5];
    uint64_t checksum;
};

static uint64_t unifiedMetaV2Checksum(const UnifiedMetaDisk& meta, const UnifiedMetaDiskV2Ext& ext) noexcept {
    detail::StreamHash h;
    h.update(&meta, sizeof(meta));
    h.update(&ext, offsetof(UnifiedMetaDiskV2Ext, checksum));
    return h.finish();
}

} // namespace

__attribute__((noinline, cold)) void Index::save(const std::string& dir) const {
    fs::create_directories(dir);
    UnifiedMetaDisk meta{};
    meta.magic = kUnifiedMetaMagic;
    meta.version = kUnifiedMetaVersionV2;
    meta.dimension = cfg_.dimension;
    meta.metric = static_cast<int32_t>(cfg_.metric);
    meta.m = cfg_.m;
    meta.ef_construction = cfg_.ef_construction;
    meta.quantization = static_cast<int32_t>(cfg_.quantization);
    meta.resolved_quant = static_cast<int32_t>(resolved_quant_);
    meta.resolved_pca_dim = resolved_pca_dim_;
    meta.internal_dim = internal_dim_;
    meta.ip_max_norm = ip_max_norm_;
    meta.alpha = cfg_.advanced.alpha;
    meta.m0 = cfg_.advanced.m0;
    meta.upper_m = kDefaultUpperM;
    meta.keep_pruned = cfg_.advanced.keep_pruned ? 1 : 0;
    meta.reorder = cfg_.advanced.reorder ? 1 : 0;
    meta.reorder_mode = static_cast<uint8_t>(cfg_.advanced.reorder_mode);
    meta.pca_dim = cfg_.advanced.pca_dim;
    meta.seed = cfg_.advanced.seed;
    meta.n_threads = cfg_.advanced.n_threads;
    meta.batch_size = kDefaultBatchSize;
    meta.k_clusters = kDefaultKClusters;
    meta.n_entry_points = kDefaultNEntryPoints;
    meta.n_cluster_seeds = kDefaultNClusterSeeds;
    meta.ood_k_use = 0;
    meta.ood_max_extra_deg = 0;
    meta.ood_max_total_deg = 0;
    meta.reserved[0] = ((metadata_ && !metadata_->empty()) ? 1u : 0u) | (cfg_.advanced.skip_global_graph ? 2u : 0u) |
                       (cfg_.advanced.defer_build ? 4u : 0u);

    UnifiedMetaDiskV2Ext ext{};
    ext.coloc_ram_cap_bytes = static_cast<uint64_t>(cfg_.advanced.coloc_ram_cap_bytes);
    ext.emeans_clusters = cfg_.advanced.emeans_clusters;
    ext.sq4u_layout = static_cast<int32_t>(cfg_.advanced.sq4u_layout);
    ext.rabitq_fs_bits = cfg_.advanced.rabitq_fs_bits;
    ext.rabitq_fs_dim = cfg_.advanced.rabitq_fs_dim;
    ext.refine_passes = cfg_.advanced.refine_passes;
    ext.refine_alpha = cfg_.advanced.refine_alpha;
    ext.quantized_build = cfg_.advanced.quantized_build ? 1 : 0;
    ext.shuffle_order = cfg_.advanced.shuffle_order ? 1 : 0;
    ext.fp32_rerank = cfg_.advanced.fp32_rerank ? 1 : 0;
    ext.checksum = unifiedMetaV2Checksum(meta, ext);

    {
        const std::string meta_path = (fs::path(dir) / "arcflare_unified.meta").string();
        io::AtomicOutFile out(meta_path, "ArcFlare::Index::save", 4096);
        io::write_pod(out.stream(), meta);
        io::write_pod(out.stream(), ext);
        out.commit();
    }

    if (cfg_.metric == Metric::Hamming) {
        if (!binary_) throw std::runtime_error("ArcFlare::Index::save: binary index is null");
        binary_->save((fs::path(dir) / "binary.afidx").string());
    } else {
        if (!dense_) throw std::runtime_error("ArcFlare::Index::save: dense index is null");
        dense_->saveCompatible((fs::path(dir) / "aqindex").string());
        dense_->saveMultiTier(dir);
    }
    if (metadata_ && !metadata_->empty()) {
        metadata_->save(dir);
    } else {
        io::remove_if_exists(fs::path(dir) / "mt_filter_meta.bin");
    }
    io::fsync_dir(dir);
    bound_dir_ = dir;
}

__attribute__((noinline, cold)) Index Index::load(const std::string& dir) {
    const std::string meta_path = (fs::path(dir) / "arcflare_unified.meta").string();
    std::ifstream ifs(meta_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("ArcFlare::Index::load: failed to open " + meta_path);
    UnifiedMetaDisk meta{};
    ifs.read(reinterpret_cast<char*>(&meta), sizeof(meta));
    if (!ifs || meta.magic != kUnifiedMetaMagic ||
        (meta.version != kUnifiedMetaVersionV1 && meta.version != kUnifiedMetaVersionV2)) {
        throw std::runtime_error("ArcFlare::Index::load: invalid arcflare_unified.meta");
    }

    Config cfg;
    cfg.dimension = meta.dimension;
    cfg.metric = static_cast<Metric>(meta.metric);
    cfg.m = meta.m;
    cfg.ef_construction = meta.ef_construction;
    cfg.quantization = (meta.quantization == 4 || meta.quantization == 5 || meta.quantization == 6)
                           ? Quantization::Auto
                           : static_cast<Quantization>(meta.quantization);
    cfg.advanced.alpha = meta.alpha;
    cfg.advanced.m0 = meta.m0;
    cfg.advanced.keep_pruned = (meta.keep_pruned != 0);
    cfg.advanced.reorder = (meta.reorder != 0);
    cfg.advanced.reorder_mode =
        (meta.reorder_mode == 3) ? ReorderMode::Auto : static_cast<ReorderMode>(meta.reorder_mode);
    cfg.advanced.pca_dim = meta.pca_dim;
    cfg.advanced.seed = meta.seed;
    cfg.advanced.n_threads = meta.n_threads;
    cfg.advanced.skip_global_graph = ((meta.reserved[0] & 2u) != 0u);
    cfg.advanced.defer_build = ((meta.reserved[0] & 4u) != 0u);

    if (meta.version == kUnifiedMetaVersionV2) {
        UnifiedMetaDiskV2Ext ext{};
        ifs.read(reinterpret_cast<char*>(&ext), sizeof(ext));
        if (!ifs || ext.checksum != unifiedMetaV2Checksum(meta, ext)) {
            throw std::runtime_error("ArcFlare::Index::load: corrupt v2 extension in arcflare_unified.meta");
        }
        cfg.advanced.coloc_ram_cap_bytes = static_cast<size_t>(ext.coloc_ram_cap_bytes);
        cfg.advanced.emeans_clusters = ext.emeans_clusters;
        cfg.advanced.sq4u_layout = static_cast<sq42u::Sq4uLayout>(ext.sq4u_layout);
        cfg.advanced.rabitq_fs_bits = ext.rabitq_fs_bits;
        cfg.advanced.rabitq_fs_dim = ext.rabitq_fs_dim;
        cfg.advanced.refine_passes = ext.refine_passes;
        cfg.advanced.refine_alpha = ext.refine_alpha;
        cfg.advanced.quantized_build = (ext.quantized_build != 0);
        cfg.advanced.shuffle_order = (ext.shuffle_order != 0);
        cfg.advanced.fp32_rerank = (ext.fp32_rerank != 0);
    }

    Index idx(cfg);
    idx.resolved_quant_ = (meta.resolved_quant == 4 || meta.resolved_quant == 5 || meta.resolved_quant == 6)
                              ? Quantization::SQ4U
                              : static_cast<Quantization>(meta.resolved_quant);
    idx.resolved_pca_dim_ = meta.resolved_pca_dim;
    idx.internal_dim_ = meta.internal_dim;
    idx.ip_max_norm_ = meta.ip_max_norm;

    if (cfg.metric == Metric::Hamming) {
        idx.binary_->load((fs::path(dir) / "binary.afidx").string());
    } else {
        auto loaded = ArcFlareIndex::load((fs::path(dir) / "aqindex").string());
        loaded.loadMultiTier(dir);
        if (cfg.advanced.coloc_ram_cap_bytes > 0) {
            loaded.setColocRamCapBytes(cfg.advanced.coloc_ram_cap_bytes);
        }
        idx.dense_ = std::make_unique<ArcFlareIndex>(std::move(loaded));
        SearchConfig warm_cfg;
        warm_cfg.k = 10;
        warm_cfg.ef = 64;
        idx.dense_->warmupSearchCaches(idx.resolveSearchParameters(warm_cfg));
    }
    if ((meta.reserved[0] & 1u) != 0u) {
        auto ms = std::make_unique<MetadataStore>();
        if (ms->load(dir)) {
            idx.metadata_ = std::move(ms);
        }
    }
    idx.bound_dir_ = dir;
    return idx;
}

} // namespace ArcFlare
