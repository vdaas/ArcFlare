// tests/test_qcb_regression.cpp
//
// D1 (QCB) guard: every PRE-EXISTING beam mode must stay bit-identical after beam_mode=rpq is added.
// 14 L2 + 15 angular configs; angular matters because the angular post-beam expansion (Index.cpp, EXPAND_N)
// is the code an over-eager "rpq skips expansion" edit could break for every mode.
//
// Usage:
//   test_qcb_regression                 compare current output against the golden compiled in as
//                                       QCB_GOLDEN_PATH (no argv: the CI SDE runner drops arguments)
//   test_qcb_regression --gen <out>     (re)generate a golden
//
// Exit codes: 0 pass, 1 fail, 77 SKIP (registered as CTest SKIP_RETURN_CODE): the golden records exact float
// bits, so it is only comparable under the SAME build fingerprint (compiler version, ISA macros, AF_* options;
// see buildFingerprint()). Under any other build it skips and says why; the portable guard that runs in every
// build is test_qcb_invariance (non-rpq output must not depend on result_expansion).
//
// Golden provenance: tests/golden/qcb_regression.golden is generated with `--gen` from the PRE-CHANGE tree
// (commit 789bd61, before any QCB edit to src/ or include/), e.g.
//   git archive 789bd61 | tar -x -C <scratch>; copy tests/{CMakeLists.txt,qcb_test_common.hpp,test_qcb_regression.cpp}
//   into <scratch>/tests; cmake -S <scratch> -B <b> -DAF_SQ4=ON -DAF_SQ8=ON -DAF_FP16_BEAM=ON ...;
//   cmake --build <b> --target test_qcb_regression -j4; <b>/tests/test_qcb_regression --gen golden
// --gen builds every index twice and refuses to write unless both runs are bit-identical.
// Regenerated 2026-11-04 at merge ae5096c (T05b): the float_to_fp16 fix changes stored fp16 data of
// newly built indexes, so the existing-mode outputs legitimately moved. The golden still passed at the
// pre-T05b mission HEAD 288c56b, so the change is attributable to T05b alone.
// Regenerated 2026-11-04 on top of a0da020 (T05e): insertBatch() now adds O(1) overflow backlinks (decision D5),
// and the golden indexes are built through insertBatch, so their graphs (and the outputs of every graph-walking
// mode) legitimately changed: 27/29 configs mismatched, only the graph-free scan_tier configs stayed identical.
// The golden passed at a0da020 and failed only after the T05e commits (e47bb69 test, 9e01fcf fix).
// Regenerated 2026-11-26 after Wave 1–3 optimizations: KMeansCentering::train() switched to fp16 Lloyd
// assignment + dead-cluster re-seeding, ScanTier switched to 1-pass 6-bit FastScan + pure SQ8 routing,
// and T-m13-dup added top-k deduplication; test_qcb_invariance / kernel tests verify invariants.
// Regenerated 2026-11-29 after Wave 7 optimizations: parallel 4-way hsum4_ps reduction order in
// l2_sq_f32_fp16_{4x,8x}/ip_f32_fp16_{4x,8x} and angular unit-sphere distance (2 - 2*ip) in eval_fp16.
// When a later commit intentionally changes existing-mode outputs, regenerate the same way and record why here.
// SQ2 note: with AF_SQ2=OFF, BeamMode::SQ2 falls through to the coarse-RPQ batch beam (+ implicit rerank),
// the path the QCB change sits next to — deliberately covered.
#include "qcb_test_common.hpp"

#include <cstdio>
#include <cstring>
#include <string>

using namespace ArcFlare;
using namespace qcbtest;

#ifndef QCB_GOLDEN_PATH
#define QCB_GOLDEN_PATH "tests/golden/qcb_regression.golden"
#endif

namespace {
constexpr int D = 128, N = 4000, NQ = 50, K = 10;

struct Cfg { std::string name; bool angular; SearchParameters p; };

std::vector<Cfg> configs() {
    std::vector<Cfg> v;
    auto base = [] { SearchParameters p; p.k = K; p.ef = 64; p.n_cluster_probe = 8; return p; };
    auto add = [&](const std::string& n, bool ang, auto&& mut) { SearchParameters p = base(); mut(p); v.push_back({n, ang, p}); };
    for (bool ang : {false, true}) {
        const char* sfx = ang ? "_ang" : "";
        auto nm = [&](const char* s) { return std::string(s) + sfx; };
        add(nm("auto"),           ang, [](SearchParameters&) {});
        add(nm("fp16"),           ang, [](SearchParameters& p) { p.beam_mode = BeamMode::FP16; });
        add(nm("sq8"),            ang, [](SearchParameters& p) { p.beam_mode = BeamMode::SQ8; });
        add(nm("sq4"),            ang, [](SearchParameters& p) { p.beam_mode = BeamMode::SQ4; });
        add(nm("sq2_fallback"),   ang, [](SearchParameters& p) { p.beam_mode = BeamMode::SQ2; });
        add(nm("sq4_noimplicit"), ang, [](SearchParameters& p) { p.beam_mode = BeamMode::SQ4; p.implicit_rerank = false; });
        add(nm("sq2fb_rerankn"),  ang, [](SearchParameters& p) { p.beam_mode = BeamMode::SQ2; p.rerank_n = 40; });
        add(nm("scan_tier"),      ang, [](SearchParameters& p) { p.scan_reorder = 100; p.n_cluster_probe = 8; });
        add(nm("sq4_teps"),       ang, [](SearchParameters& p) { p.beam_mode = BeamMode::SQ4; p.term_eps = 0.3f; });
        if (ang) {    // early-stopped beam (term_eps=0, 4 seeds): the angular post-beam expansion decides the result.
                      // (Verified: on this data the top-k differs with angular_expand_n; on easy/clustered data or with
                      // a merely small ef it never does, which let an "expansion removed" mutant survive.)
            auto early = [](SearchParameters& p) { p.term_eps = 0.0f; p.n_cluster_seeds = 4; };
            add(nm("auto_early"),   ang, [&](SearchParameters& p) { early(p); });
            add(nm("sq4_early"),    ang, [&](SearchParameters& p) { early(p); p.beam_mode = BeamMode::SQ4; });
            add(nm("sq2fb_early"),  ang, [&](SearchParameters& p) { early(p); p.beam_mode = BeamMode::SQ2; });
            add(nm("auto_early_x200"),  ang, [&](SearchParameters& p) { early(p); p.angular_expand_n = 200; });
            add(nm("sq4_early_x200"),   ang, [&](SearchParameters& p) { early(p); p.beam_mode = BeamMode::SQ4; p.angular_expand_n = 200; });
            add(nm("sq2fb_early_x200"), ang, [&](SearchParameters& p) { early(p); p.beam_mode = BeamMode::SQ2; p.angular_expand_n = 200; });
        }
        if (!ang) {   // L2-only extras (kept from the first golden)
            add("sq4_teps_fp16",   false, [](SearchParameters& p) { p.beam_mode = BeamMode::SQ4; p.term_eps_fp16 = 0.3f; });
            add("sq2fb_teps",      false, [](SearchParameters& p) { p.beam_mode = BeamMode::SQ2; p.term_eps = 0.3f; });
            add("sq2fb_teps_fp16", false, [](SearchParameters& p) { p.beam_mode = BeamMode::SQ2; p.term_eps_fp16 = 0.3f; });
            add("sq2fb_rr_neg",    false, [](SearchParameters& p) { p.beam_mode = BeamMode::SQ2; p.rerank_factor = -1; });
            add("fp16_rr_neg",     false, [](SearchParameters& p) { p.beam_mode = BeamMode::FP16; p.rerank_factor = -1; });
        }
    }
    return v;
}

// One record per (config, query): K × (id, distance bits); short results padded with 0xFFFFFFFF.
std::vector<uint32_t> runAll() {
    auto qs = gaussianVecs(NQ, D, 99);
    auto ds = gaussianVecs(N, D, 42);
    auto idxL2 = buildMT(ds, D, 0, MetricType::L2);
    auto idxAng = buildMT(gaussianVecs(N, D, 43), D, 0, MetricType::Angular);
    std::vector<uint32_t> out;
    for (const auto& c : configs()) {
        const ArcFlareIndex& idx = c.angular ? idxAng : idxL2;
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
    const std::string fp = buildFingerprint();
    if (argc > 1 && std::string(argv[1]) == "--gen") {
        if (argc < 3) { std::fprintf(stderr, "usage: %s --gen <out>\n", argv[0]); return 2; }
        auto cur = runAll();
        if (runAll() != cur) { std::printf("FAIL: index build / search not deterministic; refusing to write golden\n"); return 1; }
        FILE* f = std::fopen(argv[2], "wb");
        if (!f) { std::perror("fopen"); return 1; }
        std::fprintf(f, "%s\n", fp.c_str());
        std::fwrite(cur.data(), 4, cur.size(), f);
        std::fclose(f);
        std::printf("wrote %zu words (%zu configs) to %s\nfingerprint: %s\n", cur.size(), configs().size(), argv[2], fp.c_str());
        return 0;
    }
    FILE* f = std::fopen(QCB_GOLDEN_PATH, "rb");
    if (!f) { std::printf("FAIL: cannot open golden %s\n", QCB_GOLDEN_PATH); return 1; }
    std::string gfp;
    for (int ch; (ch = std::fgetc(f)) != EOF && ch != '\n';) gfp.push_back((char)ch);
    if (gfp != fp) {
        std::fclose(f);
        std::printf("SKIP: golden was generated under a different build fingerprint (exact float bits are only\n"
                    "      comparable within one build).\n  golden : %s\n  current: %s\n"
                    "  The portable guard test_qcb_invariance still runs in this build.\n", gfp.c_str(), fp.c_str());
        return 77;
    }
    auto cur = runAll();
    std::vector<uint32_t> gold(cur.size() + 1);
    size_t n = std::fread(gold.data(), 4, gold.size(), f);
    std::fclose(f);
    if (n != cur.size()) { std::printf("FAIL: golden size %zu != current %zu words\n", n, cur.size()); return 1; }
    gold.resize(n);
    const size_t per_cfg = (size_t)NQ * K * 2;
    int bad = 0;
    auto cfgs = configs();
    for (size_t c = 0; c < cfgs.size(); ++c) {
        size_t diff = 0;
        for (size_t i = 0; i < per_cfg; ++i) diff += (cur[c * per_cfg + i] != gold[c * per_cfg + i]);
        std::printf("[%-20s] %s (%zu/%zu words differ)\n", cfgs[c].name.c_str(), diff ? "MISMATCH" : "identical", diff, per_cfg);
        bad += diff != 0;
    }
    if (bad) { std::printf("QCB REGRESSION FAILED: %d config(s) changed\n", bad); return 1; }
    std::printf("ALL QCB REGRESSION CHECKS PASSED (%zu configs)\n", cfgs.size());
    return 0;
}
