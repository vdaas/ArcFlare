// tests/test_qcb_regression.cpp
//
// D1 (QCB) guard: every PRE-EXISTING beam mode must stay bit-identical after beam_mode=rpq is added.
//
// Usage:
//   test_qcb_regression <golden>          compare current output against the golden (ctest)
//   test_qcb_regression <golden> --gen    (re)generate the golden
//
// Golden provenance: tests/golden/qcb_regression.golden was generated with `--gen` from the PRE-CHANGE
// tree (commit 789bd61, i.e. before any QCB edit to src/ or include/) by:
//   cmake --build <build> --target test_qcb_regression -j4
//   <build>/tests/test_qcb_regression tests/golden/qcb_regression.golden --gen
// --gen builds the index twice and refuses to write unless both runs are bit-identical, so the golden
// is deterministic on the generating machine. It records exact float bit patterns, so it is tied to
// the compiler / -march=native of that machine; regenerate ONLY from a pre-change tree.
//
// SQ2 note: with AF_SQ2=OFF, BeamMode::SQ2 falls through to the coarse-RPQ batch beam (+ implicit
// rerank), which is the path the QCB change sits next to — deliberately covered here.
#include "qcb_test_common.hpp"

#include <cstdio>
#include <cstring>
#include <string>

using namespace ArcFlare;
using namespace qcbtest;

namespace {
constexpr int D = 128, N = 4000, NQ = 50, K = 10;

struct Cfg { const char* name; SearchParameters p; };

std::vector<Cfg> configs() {
    std::vector<Cfg> v;
    auto base = [] { SearchParameters p; p.k = K; p.ef = 64; p.n_cluster_probe = 8; return p; };
    auto add = [&](const char* n, auto&& mut) { SearchParameters p = base(); mut(p); v.push_back({n, p}); };
    add("auto",          [](SearchParameters&) {});
    add("fp16",          [](SearchParameters& p) { p.beam_mode = BeamMode::FP16; });
    add("sq8",           [](SearchParameters& p) { p.beam_mode = BeamMode::SQ8; });
    add("sq4",           [](SearchParameters& p) { p.beam_mode = BeamMode::SQ4; });
    add("sq2_fallback",  [](SearchParameters& p) { p.beam_mode = BeamMode::SQ2; });
    add("sq4_noimplicit",[](SearchParameters& p) { p.beam_mode = BeamMode::SQ4; p.implicit_rerank = false; });
    add("sq4_teps",      [](SearchParameters& p) { p.beam_mode = BeamMode::SQ4; p.term_eps = 0.3f; });
    add("sq4_teps_fp16", [](SearchParameters& p) { p.beam_mode = BeamMode::SQ4; p.term_eps_fp16 = 0.3f; });
    add("sq2fb_teps",    [](SearchParameters& p) { p.beam_mode = BeamMode::SQ2; p.term_eps = 0.3f; });
    add("sq2fb_teps_fp16",[](SearchParameters& p) { p.beam_mode = BeamMode::SQ2; p.term_eps_fp16 = 0.3f; });
    add("sq2fb_rr_neg",  [](SearchParameters& p) { p.beam_mode = BeamMode::SQ2; p.rerank_factor = -1; });
    add("sq2fb_rerankn", [](SearchParameters& p) { p.beam_mode = BeamMode::SQ2; p.rerank_n = 40; });
    add("fp16_rr_neg",   [](SearchParameters& p) { p.beam_mode = BeamMode::FP16; p.rerank_factor = -1; });
    add("scan_tier",     [](SearchParameters& p) { p.scan_reorder = 100; p.n_cluster_probe = 8; });
    return v;
}

// One record per (config, query): K × (id, distance bits); short results padded with 0xFFFFFFFF.
std::vector<uint32_t> runAll() {
    auto ds = gaussianVecs(N, D, 42);
    auto qs = gaussianVecs(NQ, D, 99);
    auto idx = buildMT(ds, D);
    std::vector<uint32_t> out;
    for (const auto& c : configs()) {
        SearchContext ctx;
        for (int i = 0; i < NQ; ++i) {
            auto r = idx.search(qs[i], c.p, ctx);
            for (int j = 0; j < K; ++j) {
                uint32_t id = 0xFFFFFFFFu, db = 0xFFFFFFFFu;
                if (j < (int)r.size()) { id = r[j].id; std::memcpy(&db, &r[j].distance, 4); }
                out.push_back(id); out.push_back(db);
            }
        }
    }
    return out;
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) { std::fprintf(stderr, "usage: %s <golden> [--gen]\n", argv[0]); return 2; }
    const std::string path = argv[1];
    const bool gen = argc > 2 && std::string(argv[2]) == "--gen";
    auto cur = runAll();
    if (gen) {
        auto again = runAll();
        if (again != cur) { std::printf("FAIL: index build / search not deterministic; refusing to write golden\n"); return 1; }
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) { std::perror("fopen"); return 1; }
        std::fwrite(cur.data(), 4, cur.size(), f);
        std::fclose(f);
        std::printf("wrote %zu words (%zu configs) to %s\n", cur.size(), configs().size(), path.c_str());
        return 0;
    }
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::printf("FAIL: cannot open golden %s\n", path.c_str()); return 1; }
    std::vector<uint32_t> gold(cur.size() + 1);
    size_t n = std::fread(gold.data(), 4, gold.size(), f);
    std::fclose(f);
    if (n != cur.size()) { std::printf("FAIL: golden size %zu != current %zu\n", n, cur.size()); return 1; }
    gold.resize(n);
    const size_t per_cfg = (size_t)NQ * K * 2;
    int bad = 0;
    auto cfgs = configs();
    for (size_t c = 0; c < cfgs.size(); ++c) {
        size_t diff = 0;
        for (size_t i = 0; i < per_cfg; ++i) diff += (cur[c * per_cfg + i] != gold[c * per_cfg + i]);
        std::printf("[%-16s] %s (%zu/%zu words differ)\n", cfgs[c].name, diff ? "MISMATCH" : "identical", diff, per_cfg);
        bad += diff != 0;
    }
    if (bad) { std::printf("QCB REGRESSION FAILED: %d config(s) changed\n", bad); return 1; }
    std::printf("ALL QCB REGRESSION CHECKS PASSED\n");
    return 0;
}
