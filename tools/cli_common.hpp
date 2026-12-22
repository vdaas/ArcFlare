#pragma once
#include "arcflare/Index.hpp"
#include <chrono>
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
    if (s == "rcm") return ArcFlare::ArcFlareIndex::ReorderMode::RCM;
    throw std::invalid_argument("unknown reorder mode '" + s + "' (expected gorder|bfs|rcm|none)");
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
        if (pos == s.size()) return v;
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
