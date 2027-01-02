#pragma once
#include "arcflare/ArcFlare.hpp"
#include "arcflare/Index.hpp"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

inline double now_sec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

inline double now_us() {
    using namespace std::chrono;
    return duration<double, std::micro>(steady_clock::now().time_since_epoch()).count();
}

inline ArcFlare::MetricType parse_metric(const std::string& s) {
    if (s == "angular" || s == "cosine") return ArcFlare::MetricType::Angular;
    if (s == "ip" || s == "inner_product" || s == "dot") return ArcFlare::MetricType::InnerProduct;
    return ArcFlare::MetricType::L2;
}

inline std::optional<ArcFlare::ArcFlareIndex::ReorderMode> parse_reorder_mode(const std::string& s) {
    if (s == "none") return std::nullopt;
    if (s == "gorder") return ArcFlare::ArcFlareIndex::ReorderMode::GORDER;
    if (s == "bfs") return ArcFlare::ArcFlareIndex::ReorderMode::BFS;
    throw std::invalid_argument("unknown reorder mode '" + s + "' (expected gorder|bfs|none)");
}

inline int parse_int_arg(const std::string& s, const char* name = "value") {
    try {
        size_t pos = 0;
        int v = std::stoi(s, &pos);
        if (pos == s.size()) return v;
    } catch (const std::exception&) {
    }
    throw std::invalid_argument(std::string("invalid ") + name + ": " + s);
}

inline uint32_t parse_u32_arg(const std::string& s, const char* name = "id") {
    try {
        if (!s.empty() && s[0] != '-') {
            size_t pos = 0;
            unsigned long v = std::stoul(s, &pos);
            if (pos == s.size() && v <= UINT32_MAX) return static_cast<uint32_t>(v);
        }
    } catch (const std::exception&) {
    }
    throw std::invalid_argument(std::string("invalid ") + name + ": " + s);
}

inline float parse_float_arg(const std::string& s, const char* name = "value") {
    try {
        size_t pos = 0;
        float v = std::stof(s, &pos);
        if (pos == s.size() && std::isfinite(v)) return v;
    } catch (const std::exception&) {
    }
    throw std::invalid_argument(std::string("invalid ") + name + ": " + s);
}

inline void pin_to_core(int core) {
#ifdef __linux__
    if (core < 0 || core >= CPU_SETSIZE) {
        fprintf(stderr, "[warn] pin_to_core: core %d out of range [0, %d)\n", core, CPU_SETSIZE);
        return;
    }
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(core, &cs);
    if (pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs) != 0)
        fprintf(stderr, "[warn] pthread_setaffinity_np(core %d) failed\n", core);
#else
    (void)core;
#endif
}

// Load graph from idx_dir/aqindex.
// Attempts loadMultiTier silently; continues if multi-tier files are absent.
inline ArcFlare::ArcFlareIndex load_index(const std::string& idx_dir) {
    auto idx = ArcFlare::ArcFlareIndex::load(idx_dir + "/aqindex");
    try {
        idx.loadMultiTier(idx_dir);
    } catch (...) {
    }
    return idx;
}

inline void ensure_dir(const std::string& path) {
    std::filesystem::create_directories(path);
}

inline void save_index_dir(const ArcFlare::ArcFlareIndex& idx, const std::string& idx_dir) {
    ensure_dir(idx_dir);
    idx.save(idx_dir + "/aqindex");
    idx.saveMultiTier(idx_dir);
}

inline ArcFlare::BeamMode parse_beam_mode(const std::string& s) {
    if (s == "fp16") return ArcFlare::BeamMode::FP16;
    if (s == "sq4u") return ArcFlare::BeamMode::SQ4U;
    if (s == "rabitq") return ArcFlare::BeamMode::RaBitQ;
    if (s != "auto" && !s.empty()) {
        fprintf(stderr, "[warn] unknown beam_mode '%s', falling back to auto\n", s.c_str());
    }
    return ArcFlare::BeamMode::Auto;
}

inline bool is_unified_index_dir(const std::string& dir) {
    namespace fs = std::filesystem;
    return fs::exists(fs::path(dir) / "arcflare_unified.meta") || fs::exists(fs::path(dir) / "binary.afidx");
}

inline bool is_legacy_index_dir(const std::string& dir) {
    return std::filesystem::exists(std::filesystem::path(dir) / "aqindex");
}

inline const char* metric_name_unified(ArcFlare::Metric m) noexcept {
    switch (m) {
    case ArcFlare::Metric::L2:
        return "l2";
    case ArcFlare::Metric::Cosine:
        return "cosine";
    case ArcFlare::Metric::InnerProduct:
        return "inner_product";
    case ArcFlare::Metric::Hamming:
        return "hamming";
    }
    return "l2";
}

inline const char* quant_name_unified(ArcFlare::Quantization q) noexcept {
    switch (q) {
    case ArcFlare::Quantization::Auto:
        return "auto";
    case ArcFlare::Quantization::SQ4U:
        return "sq4u";
    case ArcFlare::Quantization::PerDimSQ8:
        return "perdim_sq8";
    case ArcFlare::Quantization::FP16:
        return "fp16";
    case ArcFlare::Quantization::RaBitQFS:
        return "rabitq_fs";
    }
    return "auto";
}

inline ArcFlare::Metric parse_unified_metric(const std::string& s) {
    if (s == "angular" || s == "cosine") return ArcFlare::Metric::Cosine;
    if (s == "ip" || s == "inner_product" || s == "dot") return ArcFlare::Metric::InnerProduct;
    if (s == "hamming" || s == "binary") return ArcFlare::Metric::Hamming;
    if (s == "l2" || s == "euclidean" || s.empty()) return ArcFlare::Metric::L2;
    throw std::invalid_argument("unknown metric '" + s + "' (expected l2|cosine|ip|hamming)");
}

inline ArcFlare::Quantization parse_unified_quant(const std::string& s) {
    if (s == "auto" || s.empty()) return ArcFlare::Quantization::Auto;
    if (s == "sq4u") return ArcFlare::Quantization::SQ4U;
    if (s == "perdim-sq8" || s == "perdim_sq8" || s == "sq8") return ArcFlare::Quantization::PerDimSQ8;
    if (s == "fp16") return ArcFlare::Quantization::FP16;
    if (s == "rabitq" || s == "rabitq_fs" || s == "rabitq-fs") return ArcFlare::Quantization::RaBitQFS;
    throw std::invalid_argument("unknown quantization '" + s + "' (expected auto|sq4u|perdim-sq8|fp16|rabitq-fs)");
}

inline ArcFlare::ReorderMode parse_unified_reorder(const std::string& s) {
    if (s == "auto" || s.empty()) return ArcFlare::ReorderMode::Auto;
    if (s == "none") return ArcFlare::ReorderMode::None;
    if (s == "bfs") return ArcFlare::ReorderMode::BFS;
    if (s == "gorder") return ArcFlare::ReorderMode::Gorder;
    throw std::invalid_argument("unknown reorder mode '" + s + "' (expected auto|gorder|bfs|none)");
}
