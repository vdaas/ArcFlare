// tests/gen_sq4sq2.cpp
// Add sq4.bin and sq2.bin to an existing ArcFlare index that was built without
// AF_SQ4 / AF_SQ2. Must be compiled with -DAF_SQ4 -DAF_SQ2.
//
// Usage: gen_sq4sq2 <index_dir>
//
// Steps: load aqindex + loadMultiTier → buildSQ4SQ2Only → saveMultiTier
// The existing mt_*.bin and sq8.bin are rewritten (same content); sq4.bin and
// sq2.bin are newly created.
#include "arcflare/Index.hpp"

#include <chrono>
#include <cstdio>
#include <string>

static double now_sec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <index_dir>\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[1];
    fprintf(stderr, "[gen_sq4sq2] dir=%s\n", dir.c_str());

    double t0 = now_sec();
    fprintf(stderr, "[Load] loading aqindex...\n");
    auto idx = ArcFlare::ArcFlareIndex::load(dir + "/aqindex");
    fprintf(stderr, "  aqindex loaded in %.2fs  N=%zu\n", now_sec() - t0, idx.size());

    t0 = now_sec();
    fprintf(stderr, "[Load] loadMultiTier...\n");
    idx.loadMultiTier(dir);
    fprintf(stderr, "  loadMultiTier done in %.2fs\n", now_sec() - t0);

    t0 = now_sec();
    fprintf(stderr, "[buildSQ4SQ2Only] encoding %zu vectors...\n", idx.size());
    idx.buildSQ4SQ2Only();
    fprintf(stderr, "  buildSQ4SQ2Only done in %.2fs\n", now_sec() - t0);

    t0 = now_sec();
    fprintf(stderr, "[Save] saveMultiTier to %s...\n", dir.c_str());
    idx.saveMultiTier(dir);
    fprintf(stderr, "  saveMultiTier done in %.2fs\n", now_sec() - t0);

    fprintf(stderr, "[Done]\n");
    return 0;
}
