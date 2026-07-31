#pragma once
#include "arcflare/Index.hpp"
#include "hdf5_io.hpp"
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>

#ifdef _OPENMP
#include <omp.h>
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
    if (s == "angular" || s == "cosine")
        return ArcFlare::MetricType::Angular;
    return ArcFlare::MetricType::L2;
}

// Load graph from idx_dir/aqindex.
// Attempts loadMultiTier silently; continues if multi-tier files are absent.
inline ArcFlare::ArcFlareIndex load_index(const std::string& idx_dir) {
    auto idx = ArcFlare::ArcFlareIndex::load(idx_dir + "/aqindex");
    try { idx.loadMultiTier(idx_dir); } catch (...) {}
    return idx;
}

inline void ensure_dir(const std::string& path) {
    std::filesystem::create_directories(path);
}
