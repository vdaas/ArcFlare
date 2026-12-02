// tests/test_sq4u.cpp
//
// D6/B2 stage 2 (T-sq4u): index integration of the opt-in meta-less global-scale SQ4 store.
//   U1  buildSQ4U() from the SQ8 store; every record == encode(xrot recovered from SQ8) (self-consistent, R8).
//   U2  flag off is bit-identical (ids + distance bits) with and without the store; sq4u inert unless
//       hnsw_seed is active (hnsw_seed off / Auto beam / FINGER gate / RPQ filter => same as flag off).
//   U3  path taken: sq4u_evals > 0 only for the eligible config; ONE process-wide warning when requested but
//       not applicable (no sidecar); flag-on recall smoke.
//   U4  sidecar mt_sq4u.bin: save/load round trip (bytes + search results); absent / truncated / bad magic /
//       N / d_eff / stride mismatch => warning + store disabled, load still succeeds.
//   U5  EVERY id-renumbering / store-mutating path (enumerated in the comment above testRenumbering).
//   U10 the BEAM (flush + tail batches) ranks with the sq4u distance: every (id, distance) the sq4u beam evaluated is
//       recomputed bit-for-bit (SearchContext::sq4u_trace test hook) and is distinguishable from the SQ4 distance.
//   U11 descent fallback (all upper nodes tombstoned) uses the sq4u quantizer in both fallback loops.
//   U12 pf2hop acts in the sq4u block (pf2hop_hops > 0) and is prefetch-only (results unchanged).
//   U14 the trained codebook equals one recomputed from all live SQ8-recovered rows (sample size/order, tombstones).
//   U13 buildSQ4U takes the graph unique lock (deterministic: blocked while a reader holds the shared lock).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <atomic>
#include <limits>
#include <utility>
#include <chrono>
#include <functional>
#include <shared_mutex>
#include <thread>
#include <string>
#include <unistd.h>
#include <vector>
#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/BeamSearcher.hpp"
#define private public
#include "arcflare/Index.hpp"
#undef private
#include "qcb_test_common.hpp"
#include "arcflare/HnswUpper.hpp"

#if !defined(AF_SQ4U_INDEX)
// RED stage: the feature does not exist yet; fail at run time (repo convention: RED compiles).
int main() { std::printf("FAIL test_sq4u: Index has no sq4u support (AF_SQ4U_INDEX undefined: feature not implemented)\n"); return 1; }
#else
#include "arcflare/Sq4u.hpp"
using namespace ArcFlare;
using namespace qcbtest;

static int g_fail = 0;
static bool g_skipped_sq4 = false;
// mt_sq4u.bin header bytes before lo[]: magic ver N d_eff stride step fp payloadhash.
static constexpr size_t SQ4U_HDR = 44;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

// beam-only counter (RED compiles before the field exists)
template <class S> static uint64_t beamEvals(const S& s) { if constexpr (requires { s.sq4u_beam_evals; }) return s.sq4u_beam_evals; else return 0; }
// tombstoned ids the sq4u BEAM evaluated (must stay 0); descent end node + its distance (for the descent-quantizer check)
template <class S> static uint64_t beamTomb(const S& s) { if constexpr (requires { s.sq4u_beam_tomb_evals; }) return s.sq4u_beam_tomb_evals; else return 0; }
template <class S> static constexpr bool kHasTomb = requires(const S& s) { s.sq4u_beam_tomb_evals; };
static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
template <class C> static constexpr bool kHasTrace = requires(C& c) { c.sq4u_trace; };
template <class C, class V> static void setTrace(C& c, V* v) { if constexpr (requires { c.sq4u_trace; }) c.sq4u_trace = v; }
template <class S> static constexpr bool kHasSeedFields = requires(const S& s) { s.hnsw_seed_dist; s.hnsw_seed_id; };
template <class S> static float seedDist(const S& s) { if constexpr (requires { s.hnsw_seed_dist; }) return s.hnsw_seed_dist; else return 0.f; }
template <class S> static uint32_t seedId(const S& s) { if constexpr (requires { s.hnsw_seed_id; }) return s.hnsw_seed_id; else return 0u; }

static void removeDir(const std::string& d) { std::error_code ec; std::filesystem::remove_all(d, ec); }
static std::string tmpdir() { char t[] = "/tmp/af_sq4u_XXXXXX"; char* d = mkdtemp(t); return d ? std::string(d) : std::string(); }

// Same synthetic 3-level hierarchy as test_hnsw_upper (id == row: no reorder).
static HnswUpper makeHierarchy(const std::vector<std::vector<float>>& ds, uint32_t step1, uint32_t step2, uint32_t entry) {
    const size_t N = ds.size();
    HnswUpper u; u.maxlevel = 2; u.entry = entry; u.off.assign(N, UINT32_MAX);
    auto lvl = [&](uint32_t id) { return id % step2 == 0 ? 2 : (id % step1 == 0 ? 1 : 0); };
    auto nearest = [&](uint32_t id, int level, int m) {
        std::vector<std::pair<float, uint32_t>> c;
        for (uint32_t j = 0; j < N; ++j) {
            if (j == id || lvl(j) < level) continue;
            float s = 0; for (size_t d = 0; d < ds[id].size(); ++d) { float t = ds[id][d] - ds[j][d]; s += t * t; }
            c.push_back({s, j});
        }
        std::sort(c.begin(), c.end());
        std::vector<uint32_t> r; for (int i = 0; i < m && i < (int)c.size(); ++i) r.push_back(c[i].second);
        return r;
    };
    for (uint32_t id = 0; id < N; ++id) {
        const int L = lvl(id); if (!L) continue;
        u.off[id] = (uint32_t)u.pool.size(); u.pool.push_back((uint32_t)L);
        for (int l = 1; l <= L; ++l) { auto nb = nearest(id, l, 6); u.pool.push_back((uint32_t)nb.size()); for (uint32_t x : nb) u.pool.push_back(x); }
    }
    return u;
}

struct Run { std::vector<uint32_t> ids; uint64_t evals = 0, beam = 0, tomb = 0, visits = 0; };
static Run run(const ArcFlareIndex& idx, const std::vector<std::vector<float>>& qs, bool seed, bool u,
               BeamMode bm = BeamMode::SQ4, int ef = 64, float finger = -1.f, int rpqk = 0) {
    Run r; SearchParameters p; p.k = 10; p.ef = ef; p.beam_mode = bm; p.hnsw_seed = seed; p.sq4u = u;
    p.finger_gate_factor = finger; p.beam_rpq_filter_k = rpqk;
    SearchContext ctx;
    for (const auto& q : qs) {
        auto res = idx.search(q, p, ctx);
        r.evals += ctx.stats.sq4u_evals;
        r.beam += beamEvals(ctx.stats);
        r.tomb += beamTomb(ctx.stats);
        r.visits += ctx.stats.visits;
        for (int j = 0; j < 10; ++j) {
            uint32_t id = 0xFFFFFFFFu, db = 0xFFFFFFFFu;
            if (j < (int)res.size()) { id = res[j].id; std::memcpy(&db, &res[j].distance, 4); }
            r.ids.push_back(id); r.ids.push_back(db);
        }
    }
    return r;
}
static double recall(const std::vector<uint32_t>& res, const std::vector<std::vector<float>>& qs, const std::vector<std::vector<float>>& ds) {
    size_t hit = 0, tot = 0;
    for (size_t i = 0; i < qs.size(); ++i) {
        auto gt = bruteKNN(qs[i], ds, 10);
        for (int j = 0; j < 10; ++j) { if (std::find(gt.begin(), gt.end(), res[(i * 10 + j) * 2]) != gt.end()) ++hit; ++tot; }
    }
    return (double)hit / (double)tot;
}
static std::string capture_stderr(const std::function<void()>& fn) {
    fflush(stderr);
    const std::string f = tmpdir() + "/err.txt";
    int saved = dup(2);
    FILE* fp = freopen(f.c_str(), "w", stderr); (void)fp;
    fn();
    fflush(stderr); dup2(saved, 2); close(saved);
    std::ifstream in(f); return std::string((std::istreambuf_iterator<char>(in)), {});
}
static int count_of(const std::string& s, const char* needle) { int n = 0; for (size_t p = s.find(needle); p != std::string::npos; p = s.find(needle, p + 1)) ++n; return n; }

static ArcFlareIndex build(const std::vector<std::vector<float>>& ds, int D) { return buildMT(ds, D); }
static std::vector<uint8_t> rec(const ArcFlareIndex& i, size_t id) { return std::vector<uint8_t>(i.sq4u_rec_.data() + id * i.sq4u_stride_, i.sq4u_rec_.data() + (id + 1) * i.sq4u_stride_); }
// xrot recovered from SQ8 (the only source buildSQ4U has on an existing index), then encoded with the index codebook.
static std::vector<uint8_t> expected_rec(const ArcFlareIndex& i, size_t id) {
    std::vector<float> x(i.d_eff_); const float inv = i.sq8_max_[id] * (1.f / 127.f);
    for (int d = 0; d < i.d_eff_; ++d) x[d] = (float)i.sq8_codes_[id * i.sq8_dim_align_ + d] * inv;
    sq4u::Codebook cb; cb.step = i.sq4u_step_; cb.lo = i.sq4u_lo_;
    std::vector<uint8_t> out((size_t)i.sq4u_stride_); sq4u::encode(x.data(), cb, out.data(), i.sq4u_stride_); return out;
}

// ---------- U1 ----------
static void testBuild(const std::vector<std::vector<float>>& ds, int D) {
    ArcFlareIndex idx = build(ds, D);
    if (!idx.hasSQ4()) { g_skipped_sq4 = true; return; }
    CHECK(!idx.hasSQ4U(), "store present before buildSQ4U()");
    idx.buildSQ4U();
    CHECK(idx.hasSQ4U(), "buildSQ4U did not produce a store");
    CHECK(idx.sq4u_stride_ == sq4u::stride_for(idx.d_eff_), "stride %d", idx.sq4u_stride_);
    CHECK(idx.sq4u_rec_.size() == ds.size() * (size_t)idx.sq4u_stride_, "size %zu", idx.sq4u_rec_.size());
    CHECK(((uintptr_t)idx.sq4u_rec_.data() & 63) == 0, "record base not 64B aligned");
    CHECK(idx.sq4u_step_ > 0.f && (int)idx.sq4u_lo_.size() == idx.d_eff_, "codebook");
    for (size_t i = 0; i < ds.size(); i += 7) CHECK(rec(idx, i) == expected_rec(idx, i), "record %zu != encode(SQ8-recovered xrot)", i);
    // Registration in AF_INDEX_PER_NODE_STORES (Index.cpp-local macro) is proven behaviourally: testRenumbering
    // (rebuild / reorder / insert / insertBatch) fails if the store is not in the registry.
}

// ---------- U2/U3 ----------
static void testSearch(const std::vector<std::vector<float>>& ds, const std::vector<std::vector<float>>& qs, int D) {
    ArcFlareIndex bare = build(ds, D);
    if (!bare.hasSQ4()) { g_skipped_sq4 = true; return; }
    bare.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
    // (a) requested but not applicable (no store): exactly ONE warning for the whole process, results == flag off.
    Run off_bare, on_bare;
    const std::string err = capture_stderr([&] { on_bare = run(bare, qs, true, true, BeamMode::SQ4, 64); });
    off_bare = run(bare, qs, true, false, BeamMode::SQ4, 64);
    CHECK(count_of(err, "sq4u requested but not applicable") == 1, "expected 1 'sq4u requested but not applicable' warning, got %d", count_of(err, "sq4u requested but not applicable"));
    CHECK(on_bare.ids == off_bare.ids && on_bare.evals == 0, "no store: flag on must equal flag off with no sq4u evals");

    ArcFlareIndex idx = build(ds, D);
    idx.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
    idx.buildSQ4U();
    // (b) flag off: bit-identical with / without the store, nothing counted.
    for (int ef : {32, 128}) {
        Run a = run(bare, qs, true, false, BeamMode::SQ4, ef), b = run(idx, qs, true, false, BeamMode::SQ4, ef);
        CHECK(a.ids == b.ids, "flag off differs with/without store (ef=%d)", ef);
        CHECK(b.evals == 0, "flag off counted sq4u evals");
        Run c = run(bare, qs, false, false, BeamMode::SQ4, ef), d = run(idx, qs, false, false, BeamMode::SQ4, ef);
        CHECK(c.ids == d.ids, "legacy seeding differs with/without store (ef=%d)", ef);
    }
    // (c) eligible config takes the path; recall smoke vs flag off.
    const Run on = run(idx, qs, true, true, BeamMode::SQ4, 128);
    const Run off = run(idx, qs, true, false, BeamMode::SQ4, 128);
    CHECK(on.evals > 0 && on.evals < qs.size() * ds.size() * 2, "sq4u path not taken / too many evals (%llu)", (unsigned long long)on.evals);
    // The beam block must be what ran: descent alone satisfies evals>0 and a visits difference, so the beam has its own
    // counter. Descent evals are ~170/query, beam evals thousands: the beam must dominate.
    CHECK(on.beam > 0 && on.beam < on.evals && on.beam > on.evals / 2,
          "sq4u BEAM block not taken (beam evals %llu of %llu total)", (unsigned long long)on.beam, (unsigned long long)on.evals);
    CHECK(off.beam == 0, "flag off counted beam evals");
    // Returned distances are exact (implicit rerank), so ids can legitimately coincide on a small set; the beam's
    // traversal (pool order from a different quantizer) must still differ: compare expanded-node totals at a low ef.
    { const Run a = run(idx, qs, true, true, BeamMode::SQ4, 24), b = run(idx, qs, true, false, BeamMode::SQ4, 24);
      CHECK(a.visits != b.visits || a.ids != b.ids, "sq4u on traversed identically to off (visits %llu): path not taken?", (unsigned long long)a.visits); }
    CHECK(recall(on.ids, qs, ds) >= 0.88 && recall(on.ids, qs, ds) >= recall(off.ids, qs, ds) - 0.03,
          "sq4u recall %.3f vs off %.3f at ef=128", recall(on.ids, qs, ds), recall(off.ids, qs, ds));
    // (d) inert when ineligible: result equals flag off, no sq4u evals.
    struct Cfg { const char* name; bool seed; BeamMode bm; float finger; int rpqk; };
    for (const Cfg& c : {Cfg{"hnsw_seed off", false, BeamMode::SQ4, -1.f, 0}, Cfg{"beam_mode=auto", true, BeamMode::Auto, -1.f, 0},
                         Cfg{"finger gate", true, BeamMode::SQ4, 1.0f, 0},
                         Cfg{"finger gate == 0 (gate on)", true, BeamMode::SQ4, 0.0f, 0}, Cfg{"rpq filter", true, BeamMode::SQ4, -1.f, 8}}) {
        Run x = run(idx, qs, c.seed, true, c.bm, 64, c.finger, c.rpqk), y = run(idx, qs, c.seed, false, c.bm, 64, c.finger, c.rpqk);
        CHECK(x.ids == y.ids, "%s: sq4u changed results of an ineligible config", c.name);
        CHECK(x.evals == 0 && x.beam == 0, "%s: sq4u evals counted (%llu / beam %llu)", c.name, (unsigned long long)x.evals, (unsigned long long)x.beam);
    }
    // tombstoned nodes are never returned (descent + beam skip them).
    idx.remove(0); idx.remove(8);
    const Run rm = run(idx, qs, true, true, BeamMode::SQ4, 128);
    for (size_t i = 0; i < rm.ids.size(); i += 2) CHECK(rm.ids[i] != 0 && rm.ids[i] != 8, "tombstoned id returned");
}

// Independent re-implementation of the documented v4 file hash: covers every byte of the file except the hash field itself
// (bytes 36..43): header bytes 0..35 (4 u64 words + 1 u32), then lo[nlo], then records. Lets a test build a corrupt
// sidecar whose hash is VALID, so that only the check under test can reject it.
static std::string forgePayloadHash(std::string b, size_t nlo) {
    const size_t loOff = SQ4U_HDR, recOff = loOff + 4 * nlo;
    uint64_t h = 0xC2B2AE3D27D4EB4Full ^ ((uint64_t)nlo << 32) ^ (uint64_t)(b.size() - recOff);
    auto mix = [&h](uint64_t v) { h ^= v; h *= 0xFF51AFD7ED558CCDull; h ^= h >> 32; };
    uint64_t v;
    for (size_t i = 0; i < 32; i += 8) { std::memcpy(&v, &b[i], 8); mix(v); }
    v = 0; std::memcpy(&v, &b[32], 4); mix(v);
    for (size_t i = 0; i < nlo; ++i) { v = 0; std::memcpy(&v, &b[loOff + 4 * i], 4); mix(v); }
    for (size_t i = 0; i + 8 <= b.size() - recOff; i += 8) { std::memcpy(&v, &b[recOff + i], 8); mix(v); }
    std::memcpy(&b[36], &h, 8); return b;
}

// ---------- U4 ----------
static void testPersistence(const std::vector<std::vector<float>>& ds, const std::vector<std::vector<float>>& qs, int D) {
    ArcFlareIndex idx = build(ds, D);
    if (!idx.hasSQ4()) { g_skipped_sq4 = true; return; }
    const std::string dir = tmpdir(); CHECK(!dir.empty(), "mkdtemp"); if (dir.empty()) return;
    const std::string sec = dir + "/mt_sq4u.bin";
    idx.save(dir + "/aqindex"); idx.saveMultiTier(dir);
    CHECK(access(sec.c_str(), F_OK) != 0, "sidecar written without a store");
    { auto a = ArcFlareIndex::load(dir + "/aqindex"); a.loadMultiTier(dir); CHECK(!a.hasSQ4U(), "phantom store"); }
    idx.setHnswUpper(makeHierarchy(ds, 8, 64, 0)); idx.buildSQ4U(); idx.saveMultiTier(dir);
    CHECK(access(sec.c_str(), F_OK) == 0, "sidecar not written");
    {
        auto a = ArcFlareIndex::load(dir + "/aqindex"); a.loadMultiTier(dir);
        CHECK(a.hasSQ4U(), "sidecar not loaded");
        CHECK(a.sq4u_rec_ == idx.sq4u_rec_ && a.sq4u_lo_ == idx.sq4u_lo_ && a.sq4u_step_ == idx.sq4u_step_, "round trip bytes differ");
        a.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
        CHECK(run(a, qs, true, true).ids == run(idx, qs, true, true).ids, "search differs after reload");
    }
    auto slurp = [&]() { std::ifstream f(sec, std::ios::binary); return std::string((std::istreambuf_iterator<char>(f)), {}); };
    const std::string good = slurp();
    auto put = [&](const std::string& s) { std::ofstream f(sec, std::ios::binary | std::ios::trunc); f.write(s.data(), (std::streamsize)s.size()); };
    auto disabled = [&](const char* what) {
        try {
            std::string e = capture_stderr([&] { auto a = ArcFlareIndex::load(dir + "/aqindex"); a.loadMultiTier(dir);
                                                  if (a.hasSQ4U()) std::fputs("PHANTOM-ACCEPTED\n", stderr); });
            CHECK(e.find("PHANTOM-ACCEPTED") == std::string::npos, "%s: bad sidecar accepted", what);
            CHECK(e.find("mt_sq4u.bin") != std::string::npos, "%s: no warning naming mt_sq4u.bin", what);
        } catch (const std::exception& ex) { CHECK(false, "%s: load threw %s", what, ex.what()); }
    };
    put(good.substr(0, good.size() / 2)); disabled("truncated");
    put(good.substr(0, 20));              disabled("short header");
    { std::string b = good; b[0] ^= 0x5A; put(b); disabled("magic"); }
    { std::string b = good; b[4] ^= 0x01; put(b); disabled("version"); }
    { std::string b = good; b[8] ^= 0x01; put(b); disabled("N mismatch"); }       // u64 N at 8
    { std::string b = good; b[16] ^= 0x01; put(b); disabled("d_eff mismatch"); }  // u32 d_eff at 16
    { std::string b = good; b[20] ^= 0x10; put(b); disabled("stride mismatch"); } // u32 stride at 20
    {   // Length-consistent sidecar with another stride (every record padded by 16 B): the stride check is the only thing
        // that rejects it (header 36 B = magic ver N d_eff stride step fp, then lo[d_eff], then N records).
        const size_t N = ds.size(), st0 = (size_t)idx.sq4u_stride_, hdr = SQ4U_HDR + 4 * (size_t)idx.d_eff_;
        std::string b = good.substr(0, hdr); const uint32_t st1 = (uint32_t)st0 + 16; std::memcpy(&b[20], &st1, 4);
        for (size_t i = 0; i < N; ++i) { b += good.substr(hdr + i * st0, st0); b.append(16, '\0'); }
        put(forgePayloadHash(b, (size_t)idx.d_eff_)); disabled("stride mismatch, consistent length");
    }
    put(good + "x"); disabled("trailing bytes");
    {   // Finite, positive but WRONG step (valid hash would be needed if the step were not hashed): x4, x0.25, x1e6 must be rejected.
        float step; std::memcpy(&step, &good[24], 4);
        for (float mul : {4.f, 0.25f, 1e6f}) {
            std::string b = good; const float bad = step * mul; std::memcpy(&b[24], &bad, 4); put(b);
            disabled(("step x" + std::to_string(mul)).c_str());
        }
    }
    {   // Every single-bit flip of EVERY header byte (incl. magic/version/N/d_eff/stride/step/fingerprint/hash field) and a sample
        // of lo[]/record offsets is rejected: a header field left out of the hash would be caught here.
        const size_t D_ = (size_t)idx.d_eff_, recOff = SQ4U_HDR + 4 * D_;
        for (size_t off = 0; off < SQ4U_HDR; ++off) for (int bit = 0; bit < 8; ++bit) {
            std::string b = good; b[off] = (char)(b[off] ^ (1 << bit)); put(b);
            disabled(("hdr byte " + std::to_string(off) + " bit " + std::to_string(bit)).c_str());
        }
        std::vector<size_t> offs;
        for (size_t o = SQ4U_HDR; o < recOff; ++o) offs.push_back(o);
        for (size_t o = recOff; o < good.size(); o += good.size() / 97 + 1) offs.push_back(o);
        offs.push_back(good.size() - 1);
        for (size_t o : offs) { std::string b = good; b[o] = (char)(b[o] ^ 0x01); put(b); disabled(("payload byte " + std::to_string(o)).c_str()); }
    }
    {   // Old layouts with an otherwise self-consistent (v4-hashed) file: only the version check can reject them.
        for (uint32_t v : {2u, 3u}) { std::string b = good; std::memcpy(&b[4], &v, 4); put(forgePayloadHash(b, (size_t)idx.d_eff_)); disabled(("v" + std::to_string(v) + " version, valid hash").c_str()); }
    }
    // The step is not covered by the fingerprint: a corrupt step (0, negative, NaN, Inf) must be rejected by its own check.
    for (float bad : {0.f, -0.363163f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        std::string b = good; std::memcpy(&b[24], &bad, 4); put(b); disabled(("corrupt step " + std::to_string(bad)).c_str());   // f32 step at 24
        put(forgePayloadHash(b, (size_t)idx.d_eff_)); disabled(("corrupt step " + std::to_string(bad) + ", valid hash").c_str());     // only the step check can reject
    }
    { std::string b = good; b[28] ^= 0x01; put(b); disabled("fingerprint (u64 at 28)"); }
    { std::string b = good; b[36] ^= 0x01; put(b); disabled("payload hash (u64 at 36)"); }
    {   // v2 layout (no payload hash) is rejected: version 2 header + the same body minus the 8 hash bytes.
        std::string b = good; b.erase(36, 8); const uint32_t v2 = 2; std::memcpy(&b[4], &v2, 4); put(b); disabled("v2 sidecar");
    }
    {   // The SQ8 fingerprint binds the sidecar to the SQ8 content, not the sidecar's own bytes: lo[] and the records
        // must be protected by their own payload hash (and lo[] must be finite).
        const size_t D_ = (size_t)idx.d_eff_, st0 = (size_t)idx.sq4u_stride_, loOff = SQ4U_HDR, recOff = loOff + 4 * D_;
        const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
        auto setLo = [&](size_t from, size_t cnt, float v) { std::string b = good; for (size_t i = from; i < from + cnt; ++i) std::memcpy(&b[loOff + 4 * i], &v, 4); return b; };
        put(setLo(0, D_, nan));  disabled("lo all NaN");
        put(setLo(0, 1, inf));   disabled("lo[0] = Inf");
        put(setLo(0, 1, nan));   disabled("lo[0] = NaN");
        put(setLo(0, D_, 1e30f)); disabled("lo all 1e30");
        { std::string b = good; for (size_t i = 0; i < 200 && recOff + i * 7 < b.size(); ++i) b[recOff + i * 7] ^= 0xFF; put(b); disabled("200 flipped record bytes"); }
        { std::string b = good; b[recOff + st0 * ds.size() - 1] ^= 0x01; put(b); disabled("last record byte flipped"); }
        { std::string b = good; b[recOff] ^= 0x01; put(b); disabled("first record byte flipped"); }
        // Forged payload hash (independent re-implementation of the documented v4 hash): only the finite-lo[] check can reject.
        auto forge = [&](std::string b) { return forgePayloadHash(std::move(b), D_); };
        { std::string b = forge(good); put(b); CHECK(b == good, "forge self-check: re-implemented hash != stored hash"); }
        put(forge(setLo(0, 1, nan))); disabled("lo[0] NaN, valid hash");
        put(forge(setLo(D_ - 1, 1, inf))); disabled("lo[last] Inf, valid hash");
    }
    put(good);

    // Stale sidecar #1: save() of an index WITHOUT a store must not leave an old mt_sq4u.bin behind
    // (`arcflare build`: load -> buildMultiTier -> reorder -> save into the same dir).
    {
        auto a = ArcFlareIndex::load(dir + "/aqindex"); a.loadMultiTier(dir);
        CHECK(a.hasSQ4U(), "setup: store must load");
        a.buildMultiTier();
        CHECK(!a.hasSQ4U(), "buildMultiTier must invalidate");
        a.save(dir + "/aqindex"); a.saveMultiTier(dir);
        CHECK(access(sec.c_str(), F_OK) != 0, "save without a store left the stale mt_sq4u.bin in place");
    }
    // Stale sidecar #2: a sidecar that no longer matches the SQ8 store (reordered ids, same N/d_eff/stride) is rejected.
    {
        ArcFlareIndex r = build(ds, D);
        r.reorderForLocality(ArcFlareIndex::ReorderMode::BFS);
        r.save(dir + "/aqindex"); r.saveMultiTier(dir);     // no store => (b) removes any sidecar
        put(good);                                          // plant the sidecar of the un-reordered index
        const std::string e = capture_stderr([&] { auto a = ArcFlareIndex::load(dir + "/aqindex"); a.loadMultiTier(dir);
                                                    if (a.hasSQ4U()) std::fputs("PHANTOM-ACCEPTED\n", stderr); });
        CHECK(e.find("PHANTOM-ACCEPTED") == std::string::npos, "stale sidecar (different id order) accepted");
        CHECK(e.find("mt_sq4u.bin") != std::string::npos, "stale sidecar: no warning naming mt_sq4u.bin");
    }
    // Stale sidecar #3: the fingerprint must cover EVERY SQ8 byte and every per-node max. Each variant keeps row 0's first
    // 64 bytes (and N / d_eff / stride) intact, so a fingerprint over only the head of the code store cannot see it.
    {
        auto accepts = [&](const std::function<void(ArcFlareIndex&)>& mutate) {
            ArcFlareIndex r = build(ds, D); mutate(r);
            r.save(dir + "/aqindex"); r.saveMultiTier(dir);
            put(good);
            const std::string e = capture_stderr([&] { auto a = ArcFlareIndex::load(dir + "/aqindex"); a.loadMultiTier(dir);
                                                        if (a.hasSQ4U()) std::fputs("PHANTOM-ACCEPTED\n", stderr); });
            return e.find("PHANTOM-ACCEPTED") != std::string::npos;
        };
        CHECK(accepts([](ArcFlareIndex&) {}), "setup: the sidecar of an identical SQ8 store must be accepted");
        const size_t al = (size_t)idx.sq8_dim_align_;
        CHECK(!accepts([&](ArcFlareIndex& r) { r.sq8_codes_[(ds.size() - 1) * al + 5] ^= 1; }), "stale: last row's SQ8 code changed, sidecar accepted");
        CHECK(!accepts([&](ArcFlareIndex& r) { r.sq8_codes_[100] ^= 1; }), "stale: row 0 dim 100 (outside the first 64 B) changed, sidecar accepted");
        CHECK(!accepts([&](ArcFlareIndex& r) { r.sq8_codes_[(ds.size() / 2) * al + 70] ^= 1; }), "stale: middle row's SQ8 code changed, sidecar accepted");
        CHECK(!accepts([&](ArcFlareIndex& r) { r.sq8_max_[7] *= 1.01f; }), "stale: one per-node SQ8 max changed, sidecar accepted");
        // A reorder that MOVES row 0 (swap rows 0 and N-1 of codes and max; all other bytes identical).
        CHECK(!accepts([&](ArcFlareIndex& r) {
                  const size_t last = ds.size() - 1;
                  for (size_t j = 0; j < al; ++j) std::swap(r.sq8_codes_[j], r.sq8_codes_[last * al + j]);
                  std::swap(r.sq8_max_[0], r.sq8_max_[last]); }),
              "stale: rows 0 and N-1 swapped, sidecar accepted");
    }
    // load into an index that ALREADY holds a store, from a dir without a sidecar: the old store must not survive
    // (loadMultiTier clears it first; only the "sidecar present but invalid" branches clear it themselves).
    {
        ArcFlareIndex b = build(ds, D); b.save(dir + "/aqindex"); b.saveMultiTier(dir);     // no store => no sidecar
        CHECK(access(sec.c_str(), F_OK) != 0, "setup: sidecar must be absent");
        ArcFlareIndex a = build(ds, D); a.buildSQ4U();
        CHECK(a.hasSQ4U(), "setup: store");
        a.loadMultiTier(dir);
        CHECK(!a.hasSQ4U() && a.sq4u_rec_.empty() && a.sq4u_lo_.empty(), "loadMultiTier kept the previous sq4u store (no sidecar in the dir)");
    }
    removeDir(dir);
}

// ---------- U14: the trained codebook comes from the specified sample ----------
// Spec: a deterministic stride sample of <= 100000 LIVE rows (all live rows, in order, when N <= 100000), xrot recovered
// from SQ8. Recompute the codebook independently from the SQ8 store and require bit equality.
static void testTrainingSample(const std::vector<std::vector<float>>& ds, int D) {
    { ArcFlareIndex t = build(ds, D); if (!t.hasSQ4()) { g_skipped_sq4 = true; return; } }
    for (int variant = 0; variant < 2; ++variant) {
        ArcFlareIndex idx = build(ds, D);
        if (variant) for (uint32_t id : {3u, 5u, 64u, 300u, 599u}) idx.remove(id);
        idx.buildSQ4U();
        auto rows = [&](size_t count) {
            std::vector<float> out; size_t c = 0;
            for (uint32_t id = 0; id < ds.size() && c < count; ++id) {
                if (idx.graph_->isTombstone(id)) continue;
                const float inv = idx.sq8_max_[id] * (1.f / 127.f);
                for (int d = 0; d < idx.d_eff_; ++d) out.push_back((float)idx.sq8_codes_[(size_t)id * idx.sq8_dim_align_ + d] * inv);
                ++c;
            }
            return std::pair<std::vector<float>, size_t>(out, c);
        };
        auto [all, nall] = rows(ds.size());
        CHECK(nall == (variant ? ds.size() - 5 : ds.size()), "live rows %zu", nall);
        const sq4u::Codebook want = sq4u::train(all.data(), nall, idx.d_eff_);
        CHECK(fbits(want.step) == fbits(idx.sq4u_step_), "variant %d: step %g != %g trained on all %zu live rows", variant, idx.sq4u_step_, want.step, nall);
        CHECK(want.lo == idx.sq4u_lo_, "variant %d: lo differs from the codebook trained on all %zu live rows", variant, nall);
        auto [few, nfew] = rows(64);
        const sq4u::Codebook small = sq4u::train(few.data(), nfew, idx.d_eff_);
        CHECK(fbits(small.step) != fbits(want.step) || small.lo != want.lo, "variant %d: a 64-row codebook equals the full one: check is vacuous", variant);
    }
}

// ---------- U7: the descent must rank with the sq4u quantizer ----------
// The descent's result distance is exposed in stats (hnsw_seed_dist/id). Recompute it from the stored record with the
// reference query preparation: it must match bit-for-bit, and differ from the SQ4 distance of the same node (else the
// check could not tell the quantizers apart).
static void testDescentQuantizer(const std::vector<std::vector<float>>& ds, const std::vector<std::vector<float>>& qs, int D) {
    ArcFlareIndex idx = build(ds, D);
    if (!idx.hasSQ4()) { g_skipped_sq4 = true; return; }
    idx.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
    idx.buildSQ4U();
    CHECK(kHasSeedFields<SearchStats>, "SearchStats lacks hnsw_seed_dist/hnsw_seed_id (descent quantizer not observable)");
    SearchParameters p; p.k = 10; p.ef = 32; p.beam_mode = BeamMode::SQ4; p.hnsw_seed = true; p.sq4u = true;
    SearchContext ctx;
    const int stride = idx.sq4u_stride_;
    size_t differ = 0, n = 0;
    for (const auto& q : qs) {
        (void)idx.search(q, p, ctx);
        std::vector<float> qrot((size_t)D);
        idx.srht_->apply(q.data(), qrot.data());
        std::vector<int8_t> qperm((size_t)2 * stride + D); int32_t qq2 = 0;
        sq4u::prepare_query(qrot.data(), D, idx.sq4u_lo_.data(), idx.sq4u_step_, stride, qperm.data() + 2 * stride, qperm.data(), &qq2);
        const uint32_t id = seedId(ctx.stats);
        CHECK(id < ds.size(), "descent end id %u", id);
        if (id >= ds.size()) continue;
        const float ref = idx.sq4uDist1(id, qperm.data(), qq2);
        uint32_t a, b; const float got = seedDist(ctx.stats); std::memcpy(&a, &ref, 4); std::memcpy(&b, &got, 4);
        CHECK(a == b, "descent distance %g != sq4u reference %g for node %u (descent used another quantizer?)", got, ref, id);
        std::vector<int8_t> q8((size_t)idx.sq8_dim_align_, 0);
        const float qmax = sq8_encode_sym(qrot.data(), q8.data(), D);
        float qn = 0.f; int32_t qsum = 0;
        for (int d = 0; d < D; ++d) { qn += qrot[d] * qrot[d]; qsum += (int32_t)q8[d]; }
        const float d4 = idx.sq4Dist(id, q8.data(), qmax, qn, qsum);
        uint32_t c; std::memcpy(&c, &d4, 4); differ += (a != c); ++n;
    }
    CHECK(differ * 4 >= n * 3, "sq4u and SQ4 distances coincide for %zu/%zu queries: descent check is vacuous", n - differ, n);
}

// ---------- U8: the sq4u beam must not evaluate tombstoned nodes ----------
// Final output drops tombstones anyway, so a missing skip is invisible there; the beam counts the tombstoned ids it evaluates.
static void testBeamTombstones(const std::vector<std::vector<float>>& ds, const std::vector<std::vector<float>>& qs, int D) {
    ArcFlareIndex idx = build(ds, D);
    if (!idx.hasSQ4()) { g_skipped_sq4 = true; return; }
    idx.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
    idx.buildSQ4U();
    size_t removed = 0;
    for (uint32_t id = 1; id < ds.size(); id += 4) { idx.remove(id); ++removed; }   // not in the hierarchy (levels are multiples of 8)
    CHECK(removed > 100, "setup");
    CHECK(kHasTomb<SearchStats>, "SearchStats lacks sq4u_beam_tomb_evals (beam tombstone skip not observable)");
    const Run on = run(idx, qs, true, true, BeamMode::SQ4, 64);
    CHECK(on.beam > 0, "sq4u beam did not run");
    CHECK(on.tomb == 0, "sq4u beam evaluated %llu tombstoned nodes", (unsigned long long)on.tomb);
    for (size_t i = 0; i < on.ids.size(); i += 2) CHECK(on.ids[i] % 4 != 1 || on.ids[i] == 0xFFFFFFFFu, "tombstoned id %u returned", on.ids[i]);
}

// ---------- U9: a sidecar saved from a live store is accepted after every id-changing operation ----------
// The fingerprint written at save must describe the SQ8 store AS SAVED (not the one at buildSQ4U time).
static void testSaveAfterMutation(const std::vector<std::vector<float>>& ds, int D) {
    { ArcFlareIndex t = build(ds, D); if (!t.hasSQ4()) { g_skipped_sq4 = true; return; } }
    auto roundtrip = [&](ArcFlareIndex& idx, const char* what) {
        const std::string dir = tmpdir(); CHECK(!dir.empty(), "mkdtemp"); if (dir.empty()) return;
        idx.save(dir + "/aqindex"); idx.saveMultiTier(dir);
        CHECK(access((dir + "/mt_sq4u.bin").c_str(), F_OK) == 0, "%s: no sidecar written for a live store", what);
        const std::string e = capture_stderr([&] {
            auto a = ArcFlareIndex::load(dir + "/aqindex"); a.loadMultiTier(dir);
            if (!a.hasSQ4U()) std::fputs("DISCARDED\n", stderr);
            else if (a.sq4u_rec_ != idx.sq4u_rec_ || a.sq4u_lo_ != idx.sq4u_lo_ || a.sq4u_step_ != idx.sq4u_step_) std::fputs("DIFFERENT\n", stderr);
        });
        CHECK(e.find("DISCARDED") == std::string::npos, "%s: a valid sidecar was discarded on load (%s)", what, e.substr(0, 160).c_str());
        CHECK(e.find("DIFFERENT") == std::string::npos, "%s: sidecar round trip changed the store", what);
        removeDir(dir);
    };
    { ArcFlareIndex idx = build(ds, D); idx.buildSQ4U(); roundtrip(idx, "plain"); }
    { ArcFlareIndex idx = build(ds, D); idx.buildSQ4U(); idx.reorderForLocality(ArcFlareIndex::ReorderMode::BFS); roundtrip(idx, "after reorderForLocality"); }
    { ArcFlareIndex idx = build(ds, D); idx.buildSQ4U(); for (uint32_t id : {3u, 5u, 7u, 64u, 100u}) idx.remove(id); idx.rebuild(); roundtrip(idx, "after remove + rebuild"); }
    { ArcFlareIndex idx = build(ds, D); idx.buildSQ4U();
      auto nv = clusteredVecs(5, D, 777); for (const auto& v : nv) idx.insert(v); roundtrip(idx, "after insert x5"); }
    { ArcFlareIndex idx = build(ds, D); idx.buildSQ4U();
      auto nv = clusteredVecs(5, D, 778); std::vector<float> flat; for (const auto& v : nv) flat.insert(flat.end(), v.begin(), v.end());
      idx.insertBatch(flat.data(), (int)nv.size(), 1); roundtrip(idx, "after insertBatch x5"); }
    { ArcFlareIndex idx = build(ds, D); idx.buildSQ4U(); for (uint32_t id : {2u, 9u, 77u}) idx.remove(id); roundtrip(idx, "after remove (tombstones only)"); }
    { ArcFlareIndex idx = build(ds, D); idx.buildSQ4U();
      std::vector<std::vector<uint32_t>> adj(idx.nodeCount());
      for (size_t i = 0; i < adj.size(); ++i) for (uint32_t k = 1; k <= 8; ++k) adj[i].push_back((uint32_t)((i + k) % adj.size()));
      idx.replaceGraphEdges(adj); roundtrip(idx, "after replaceGraphEdges");
      idx.rebuildGraphBruteForce(16); roundtrip(idx, "after rebuildGraphBruteForce"); }
    { ArcFlareIndex idx = build(ds, D); idx.buildSQ4U(); idx.buildSQ4SQ2Only(); roundtrip(idx, "after buildSQ4SQ2Only"); }
}

// ---------- U6: build/clear racing searches (sq4u_active must be decided under the graph lock) ----------
static void testConcurrentBuild(const std::vector<std::vector<float>>& ds, const std::vector<std::vector<float>>& qs, int D) {
    ArcFlareIndex idx = build(ds, D);
    if (!idx.hasSQ4()) { g_skipped_sq4 = true; return; }
    idx.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
    idx.buildSQ4U();
    // Deterministic form of the race: a search that already did its pre-lock work is blocked on the graph lock while
    // the store is cleared under the unique lock. Deciding sq4u_active before the lock would then run the sq4u path on
    // an empty store (evals > 0, distances from stale memory); deciding after the lock must fall back to SQ4.
    {
        SearchParameters p; p.k = 10; p.ef = 32; p.beam_mode = BeamMode::SQ4; p.hnsw_seed = true; p.sq4u = true;
        SearchContext ctx; std::vector<SearchResult> res;
        std::unique_lock<std::shared_mutex> lk(idx.graph_->mutex());
        std::thread t([&] { res = idx.search(qs[0], p, ctx); });
        std::this_thread::sleep_for(std::chrono::milliseconds(150));   // t is now blocked on the shared lock
        idx.clearSQ4U();
        lk.unlock(); t.join();
        CHECK(ctx.stats.sq4u_evals == 0, "search used the sq4u path on a store cleared while it waited for the lock (evals=%llu)", (unsigned long long)ctx.stats.sq4u_evals);
        CHECK(res.size() == 10, "search after concurrent clear returned %zu results", res.size());
        idx.buildSQ4U();
    }
    // U13: buildSQ4U must take the graph UNIQUE lock: while a reader holds the shared lock it cannot complete.
    {
        ArcFlareIndex b = build(ds, D);
        std::atomic<bool> finished{false};
        std::shared_lock<std::shared_mutex> reader(b.graph_->mutex());
        std::thread t([&] { b.buildSQ4U(); finished = true; });
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        CHECK(!finished.load(), "buildSQ4U completed while a reader held the shared graph lock (no unique lock)");
        reader.unlock(); t.join();
        CHECK(finished.load() && b.hasSQ4U(), "buildSQ4U did not complete after the reader released the lock");
    }
    std::atomic<bool> done{false}; std::atomic<int> bad{0}; std::atomic<uint64_t> n{0};
    auto searcher = [&] {
        SearchParameters p; p.k = 10; p.ef = 32; p.beam_mode = BeamMode::SQ4; p.hnsw_seed = true; p.sq4u = true;
        SearchContext ctx;
        while (!done.load()) for (const auto& q : qs) { if (idx.search(q, p, ctx).size() != 10) ++bad; ++n; }
    };
    std::thread t1(searcher), t2(searcher);
    for (int i = 0; i < 40; ++i) {
        { std::unique_lock<std::shared_mutex> lk(idx.graph_->mutex()); idx.clearSQ4U(); }
        std::this_thread::sleep_for(std::chrono::milliseconds(3));   // searches run here with no store
        idx.buildSQ4U();
    }
    done = true; t1.join(); t2.join();
    CHECK(bad == 0, "%d searches returned a short result while the store was rebuilt", bad.load());
    CHECK(n > 100, "stress test did not run searches (%llu)", (unsigned long long)n.load());
}

// Shared by U10/U11: reference sq4u and SQ4 distances of one node for query q (same preparation as the search).
struct QRef {
    std::vector<int8_t> qperm; int32_t qq2 = 0; std::vector<int8_t> q8; float qmax = 0.f, qn = 0.f; int32_t qsum = 0;
};
static QRef prepRef(const ArcFlareIndex& idx, const std::vector<float>& q, int D) {
    QRef r; const int stride = idx.sq4u_stride_;
    std::vector<float> qrot((size_t)D); idx.srht_->apply(q.data(), qrot.data());
    r.qperm.assign((size_t)2 * stride + D, 0);
    sq4u::prepare_query(qrot.data(), D, idx.sq4u_lo_.data(), idx.sq4u_step_, stride, r.qperm.data() + 2 * stride, r.qperm.data(), &r.qq2);
    r.q8.assign((size_t)idx.sq8_dim_align_, 0);
    r.qmax = sq8_encode_sym(qrot.data(), r.q8.data(), D);
    for (int d = 0; d < D; ++d) { r.qn += qrot[d] * qrot[d]; r.qsum += (int32_t)r.q8[d]; }
    return r;
}

// ---------- U10: the beam ranks with the sq4u distance (flush AND tail batches) ----------
static void testBeamQuantizer(const std::vector<std::vector<float>>& ds, const std::vector<std::vector<float>>& qs, int D) {
    ArcFlareIndex idx = build(ds, D);
    if (!idx.hasSQ4()) { g_skipped_sq4 = true; return; }
    idx.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
    idx.buildSQ4U();
    CHECK(kHasTrace<SearchContext>, "SearchContext lacks sq4u_trace (beam distances not observable)");
    {
        SearchParameters p; p.k = 10; p.ef = 64; p.beam_mode = BeamMode::SQ4; p.hnsw_seed = true; p.sq4u = true;
        SearchContext ctx; std::vector<std::pair<uint32_t, float>> tr;
        size_t n = 0, differ = 0;
        for (const auto& q : qs) {
            tr.clear(); setTrace(ctx, &tr);
            (void)idx.search(q, p, ctx);
            setTrace(ctx, static_cast<std::vector<std::pair<uint32_t, float>>*>(nullptr));
            CHECK(tr.size() == ctx.stats.sq4u_beam_evals, "trace has %zu entries, beam evals %llu", tr.size(), (unsigned long long)ctx.stats.sq4u_beam_evals);
            const QRef r = prepRef(idx, q, D);
            for (const auto& [id, got] : tr) {
                if (id >= ds.size()) { CHECK(false, "traced id %u", id); continue; }
                const float ref = idx.sq4uDist1(id, r.qperm.data(), r.qq2);
                CHECK(fbits(ref) == fbits(got), "beam distance %g != sq4u reference %g for node %u (beam used another quantizer?)", got, ref, id);
                differ += fbits(idx.sq4Dist(id, r.q8.data(), r.qmax, r.qn, r.qsum)) != fbits(got); ++n;
            }
        }
        CHECK(n > 10000, "only %zu beam evals traced", n);
        CHECK(differ * 4 >= n * 3, "sq4u and SQ4 distances coincide for %zu/%zu beam evals: check is vacuous", n - differ, n);
    }
}

// ---------- U11: descent fallback quantizer ----------
// Every upper-hierarchy node is tombstoned (levels are multiples of 8), so descend() finds nothing and the code falls back
// to (a) the best live global entry point, then (b) the first live id when no entry point is live.
static void testDescentFallback(const std::vector<std::vector<float>>& ds, const std::vector<std::vector<float>>& qs, int D) {
    ArcFlareIndex idx = build(ds, D);
    if (!idx.hasSQ4()) { g_skipped_sq4 = true; return; }
    idx.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
    idx.buildSQ4U();
    for (uint32_t id = 0; id < ds.size(); id += 8) idx.remove(id);
    bool live_ep = false; for (uint32_t ep : idx.entry_points_) live_ep = live_ep || (ep % 8 != 0);
    CHECK(live_ep, "setup: no live entry point (fallback loop (a) would not run)");
    CHECK(kHasSeedFields<SearchStats>, "SearchStats lacks hnsw_seed_dist/hnsw_seed_id");
    for (int scenario = 0; scenario < 2; ++scenario) {
        if (scenario == 1) idx.entry_points_.clear();
        SearchParameters p; p.k = 10; p.ef = 32; p.beam_mode = BeamMode::SQ4; p.hnsw_seed = true; p.sq4u = true;
        SearchContext ctx; size_t n = 0, differ = 0;
        for (const auto& q : qs) {
            (void)idx.search(q, p, ctx);
            const uint32_t id = seedId(ctx.stats);
            CHECK(id < ds.size() && id % 8 != 0, "scenario %d: seed %u is not from the fallback", scenario, id);
            if (id >= ds.size()) continue;
            if (scenario == 1) CHECK(id == 1, "scenario %d: first live id expected, got %u", scenario, id);
            else CHECK(std::find(idx.entry_points_.begin(), idx.entry_points_.end(), id) != idx.entry_points_.end(), "scenario 0: seed %u is not an entry point", id);
            const QRef r = prepRef(idx, q, D);
            const float ref = idx.sq4uDist1(id, r.qperm.data(), r.qq2), got = seedDist(ctx.stats);
            CHECK(fbits(ref) == fbits(got), "scenario %d: fallback distance %g != sq4u reference %g for node %u (fallback used SQ4?)", scenario, got, ref, id);
            differ += fbits(idx.sq4Dist(id, r.q8.data(), r.qmax, r.qn, r.qsum)) != fbits(got); ++n;
        }
        CHECK(differ * 4 >= n * 3, "scenario %d: sq4u and SQ4 distances coincide for %zu/%zu queries: vacuous", scenario, n - differ, n);
    }
}

// ---------- U12: pf2hop in the sq4u block ----------
static void testPf2hop(const std::vector<std::vector<float>>& ds, const std::vector<std::vector<float>>& qs, int D) {
    ArcFlareIndex idx = build(ds, D);
    if (!idx.hasSQ4()) { g_skipped_sq4 = true; return; }
    idx.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
    idx.buildSQ4U();
    auto go = [&](bool pf) {
        SearchParameters p; p.k = 10; p.ef = 64; p.beam_mode = BeamMode::SQ4; p.hnsw_seed = true; p.sq4u = true; p.pf2hop = pf;
        SearchContext ctx; Run r;
        for (const auto& q : qs) {
            auto res = idx.search(q, p, ctx);
            r.visits += ctx.stats.pf2hop_hops; r.beam += ctx.stats.sq4u_beam_evals;
            for (int j = 0; j < 10; ++j) { r.ids.push_back(j < (int)res.size() ? res[j].id : 0xFFFFFFFFu); r.ids.push_back(j < (int)res.size() ? fbits(res[j].distance) : 0u); }
        }
        return r;
    };
    const Run on = go(true), off = go(false);
    CHECK(on.beam > 0, "sq4u beam did not run");
    CHECK(on.visits > 0, "sq4u + pf2hop issued no pf2hop hops (pf2hop branch missing from the sq4u block)");
    CHECK(off.visits == 0, "pf2hop off counted %llu hops", (unsigned long long)off.visits);
    CHECK(on.ids == off.ids, "pf2hop changed results (it must be prefetch only)");
}

// ---------- U5 ----------
// Every id-renumbering / store-mutating path of ArcFlareIndex (enumerated by grep over src/Index.cpp, bb52ea7):
//   id-renumbering (the sq4u store must move with its node):
//     1. rebuild()               compaction by AF_INDEX_PER_NODE_STORES            -> tested (rebuild)
//     2. reorderForLocality()    AF_PERMUTE over the same registry                 -> tested (reorder)
//   store growth (the always-on Step-11 invariant aborts if a registered store is not grown):
//     3. insert() / insertBatch() both end in encodeNewNodeMultiTier()             -> tested (insert, insertBatch)
//   store (re)creation / invalidation:
//     4. buildMultiTier()        re-encodes xrot from raw: old codebook is stale   -> invalidated (tested)
//     5. buildSQ4SQ2Only()       re-derives sq4/sq2 from SQ8 only: sq4u untouched  -> tested (still valid)
//     6. loadMultiTier()         short/invalid sidecar => disabled (no far-pad row exists for a meta-less store) -> testPersistence
//   id-stable edits (store must be untouched):
//     7. replaceGraphEdges(), rebuildGraphBruteForce()                             -> tested (records identical)
//     8. remove()                tombstone only                                    -> tested in testSearch / below
static void testRenumbering(const std::vector<std::vector<float>>& ds, const std::vector<std::vector<float>>& qs, int D) {
    auto fresh = [&] { ArcFlareIndex i = build(ds, D); if (i.hasSQ4()) i.buildSQ4U(); return i; };
    { ArcFlareIndex t = build(ds, D); if (!t.hasSQ4()) { g_skipped_sq4 = true; return; } }
    const size_t N = ds.size();
    // 1. rebuild()
    {
        ArcFlareIndex idx = fresh();
        std::vector<std::vector<uint8_t>> old; for (size_t i = 0; i < N; ++i) old.push_back(rec(idx, i));
        std::vector<bool> dead(N, false);
        for (uint32_t id : {0u, 3u, 5u, 64u, 100u, (uint32_t)N - 1}) { idx.remove(id); dead[id] = true; }
        idx.rebuild();
        CHECK(idx.hasSQ4U() && idx.sq4u_rec_.size() == idx.nodeCount() * (size_t)idx.sq4u_stride_, "rebuild: store size %zu", idx.sq4u_rec_.size());
        size_t n = 0; for (size_t i = 0; i < N; ++i) if (!dead[i]) { CHECK(rec(idx, n) == old[i], "rebuild: record of old id %zu not at new id %zu", i, n); ++n; }
    }
    // 2. reorderForLocality(): internal i now holds external idToExternal()[i].
    {
        ArcFlareIndex idx = fresh();
        std::vector<std::vector<uint8_t>> old; for (size_t i = 0; i < N; ++i) old.push_back(rec(idx, i));
        idx.reorderForLocality(ArcFlareIndex::ReorderMode::BFS);
        CHECK(idx.hasSQ4U() && idx.sq4u_rec_.size() == N * (size_t)idx.sq4u_stride_, "reorder: store size");
        const auto& ext = idx.idToExternal(); size_t moved = 0;
        for (size_t i = 0; i < N; ++i) { CHECK(rec(idx, i) == old[ext[i]], "reorder: record at %zu is not that of external %u", i, ext[i]); moved += (ext[i] != i); }
        CHECK(moved > N / 4, "reorder did not permute (moved %zu): test is vacuous", moved);
    }
    // 3. insert / insertBatch: new node's record == encode(SQ8-recovered xrot) up to the SQ8 round-off (+-1 code, >=90% exact).
    for (int batch = 0; batch < 2; ++batch) {
        ArcFlareIndex idx = fresh();
        auto nv = clusteredVecs(5, D, 555 + batch);
        if (batch == 0) for (const auto& v : nv) idx.insert(v);
        else { std::vector<float> flat; for (const auto& v : nv) flat.insert(flat.end(), v.begin(), v.end()); idx.insertBatch(flat.data(), (int)nv.size(), 1); }
        CHECK(idx.hasSQ4U() && idx.sq4u_rec_.size() == (N + 5) * (size_t)idx.sq4u_stride_, "%s: store not grown (%zu)", batch ? "insertBatch" : "insert", idx.sq4u_rec_.size());
        size_t tot = 0, same = 0;
        for (size_t id = N; id < N + 5; ++id) {
            auto got = rec(idx, id), want = expected_rec(idx, id);
            for (int d = 0; d < idx.d_eff_; ++d) {
                int g = (d & 1) ? got[d / 2] >> 4 : got[d / 2] & 15, w = (d & 1) ? want[d / 2] >> 4 : want[d / 2] & 15;
                CHECK(std::abs(g - w) <= 1, "%s: new node %zu dim %d code %d vs %d", batch ? "insertBatch" : "insert", id, d, g, w);
                ++tot; same += (g == w);
            }
        }
        CHECK(same * 10 >= tot * 9, "%s: only %zu/%zu codes exact", batch ? "insertBatch" : "insert", same, tot);
    }
    // 4. buildMultiTier() invalidates (codebook was trained on the previous xrot encoding).
    { ArcFlareIndex idx = fresh(); idx.buildMultiTier(); CHECK(!idx.hasSQ4U() && idx.sq4u_rec_.empty(), "buildMultiTier left a stale sq4u store"); }
    // 5. buildSQ4SQ2Only() keeps it.
    { ArcFlareIndex idx = fresh(); std::vector<uint8_t> a = std::vector<uint8_t>(idx.sq4u_rec_.begin(), idx.sq4u_rec_.end()); idx.buildSQ4SQ2Only();
      CHECK(idx.hasSQ4U() && std::equal(a.begin(), a.end(), idx.sq4u_rec_.begin()), "buildSQ4SQ2Only touched the sq4u store"); }
    // 7. id-stable edits.
    {
        ArcFlareIndex idx = fresh(); idx.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
        std::vector<uint8_t> a(idx.sq4u_rec_.begin(), idx.sq4u_rec_.end());
        std::vector<std::vector<uint32_t>> adj(idx.nodeCount());
        for (size_t i = 0; i < adj.size(); ++i) for (uint32_t k = 1; k <= 8; ++k) adj[i].push_back((uint32_t)((i + k) % adj.size()));
        idx.replaceGraphEdges(adj);
        CHECK(idx.hasSQ4U() && std::equal(a.begin(), a.end(), idx.sq4u_rec_.begin()), "replaceGraphEdges touched/dropped the sq4u store");
        idx.rebuildGraphBruteForce(16);
        CHECK(idx.hasSQ4U() && std::equal(a.begin(), a.end(), idx.sq4u_rec_.begin()), "rebuildGraphBruteForce touched/dropped the sq4u store");
        // the hierarchy is dropped by those edits => flag-on search falls back to legacy seeding, never reads sq4u.
        CHECK(run(idx, qs, true, true).evals == 0, "sq4u evals without a hierarchy");
    }
    // 8. remove(): record untouched.
    { ArcFlareIndex idx = fresh(); auto r5 = rec(idx, 5); idx.remove(5); CHECK(rec(idx, 5) == r5, "remove() changed a record"); }
}

// ---------- Angular hnsw_seed + sq4u + pf2hop ----------
static void testAngular() {
    constexpr int D = 64, N = 400;
    auto ds = clusteredVecs(N, D, 123);
    auto qs = clusteredVecs(40, D, 456);
    // Deliberately scale stored & query vectors by non-unit norms so angular normalization is exercised.
    for (size_t i = 0; i < ds.size(); ++i) {
        const float s = 0.5f + 2.0f * (float)((i % 7) + 1);
        for (float& x : ds[i]) x *= s;
    }
    for (size_t i = 0; i < qs.size(); ++i) {
        const float s = 0.3f + 3.0f * (float)((i % 5) + 1);
        for (float& x : qs[i]) x *= s;
    }
    auto ds_norm = ds;
    for (auto& v : ds_norm) {
        double n2 = 0.0; for (float x : v) n2 += (double)x * x;
        float inv = 1.f / (float)std::sqrt(n2); for (float& x : v) x *= inv;
    }
    ArcFlareIndex idx = buildMT(ds, D, 0, MetricType::Angular);
    if (!idx.hasSQ4()) { g_skipped_sq4 = true; return; }
    idx.setHnswUpper(makeHierarchy(ds_norm, 8, 64, 0));
    idx.buildSQ4U();
    CHECK(idx.hasSQ4U(), "angular buildSQ4U failed");

    auto run_ang = [&](int ef, bool pf2) {
        Run r; SearchParameters p; p.k = 10; p.ef = ef; p.beam_mode = BeamMode::SQ4;
        p.hnsw_seed = true; p.sq4u = true; p.pf2hop = pf2;
        SearchContext ctx;
        for (const auto& q : qs) {
            auto res = idx.search(q, p, ctx);
            r.evals += ctx.stats.sq4u_evals;
            r.beam += beamEvals(ctx.stats);
            r.visits += ctx.stats.visits;
            for (int j = 0; j < 10; ++j) {
                uint32_t id = 0xFFFFFFFFu, db = 0xFFFFFFFFu;
                if (j < (int)res.size()) { id = res[j].id; std::memcpy(&db, &res[j].distance, 4); }
                r.ids.push_back(id); r.ids.push_back(db);
            }
        }
        return r;
    };

    const Run r16 = run_ang(16, false);
    const Run r64 = run_ang(64, false);
    const Run r64_pf2 = run_ang(64, true);
    CHECK(r64.evals > 0 && r64.beam > 0, "angular sq4u path not taken (evals=%llu beam=%llu)",
          (unsigned long long)r64.evals, (unsigned long long)r64.beam);
    CHECK(r16.visits < r64.visits, "angular lp_ef clamped (ef=16 visits %llu >= ef=64 visits %llu)",
          (unsigned long long)r16.visits, (unsigned long long)r64.visits);
    CHECK(r64.ids == r64_pf2.ids, "angular pf2hop changed results");

    std::vector<std::vector<float>> qs_norm = qs;
    for (auto& v : qs_norm) {
        double n2 = 0.0; for (float x : v) n2 += (double)x * x;
        float inv = 1.f / (float)std::sqrt(n2); for (float& x : v) x *= inv;
    }
    const double rec64 = recall(r64.ids, qs_norm, ds_norm);
    CHECK(rec64 >= 0.90, "angular hnsw_seed+sq4u ef=64 recall %.3f < 0.90", rec64);
}

// ---------- PCA+SRHT Compressed SQ4U (v5, s32_fast coloc kernel) ----------
static std::string forgePayloadHashV5(std::string b, size_t nlo, size_t nproj) {
    const size_t loOff = SQ4U_HDR, projOff = loOff + 4 * nlo, recOff = projOff + 4 * nproj;
    uint64_t h = 0xC2B2AE3D27D4EB4Full ^ ((uint64_t)nlo << 32) ^ (uint64_t)(b.size() - recOff) ^ ((uint64_t)nproj << 17);
    auto mix = [&h](uint64_t v) { h ^= v; h *= 0xFF51AFD7ED558CCDull; h ^= h >> 32; };
    uint64_t v;
    for (size_t i = 0; i < 32; i += 8) { std::memcpy(&v, &b[i], 8); mix(v); }
    v = 0; std::memcpy(&v, &b[32], 4); mix(v);
    for (size_t i = 0; i < nlo; ++i) { v = 0; std::memcpy(&v, &b[loOff + 4 * i], 4); mix(v); }
    for (size_t i = 0; i < nproj; ++i) { v = 0; std::memcpy(&v, &b[projOff + 4 * i], 4); mix(v); }
    for (size_t i = 0; i + 8 <= b.size() - recOff; i += 8) { std::memcpy(&v, &b[recOff + i], 8); mix(v); }
    std::memcpy(&b[36], &h, 8);
    return b;
}

static void testPcaSq4u(const std::vector<std::vector<float>>& ds, const std::vector<std::vector<float>>& qs, int D) {
    ArcFlareIndex idx = build(ds, D);
    if (!idx.hasSQ4()) { g_skipped_sq4 = true; return; }
    constexpr int kPcaDim = 64;
    idx.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
    idx.buildSQ4U(kPcaDim);
    CHECK(idx.hasSQ4U() && idx.has_sq4u_proj_ && idx.sq4u_dim_ == kPcaDim && idx.sq4u_stride_ == 32,
          "PCA buildSQ4U failed (proj=%d dim=%d stride=%d)", (int)idx.has_sq4u_proj_, idx.sq4u_dim_, idx.sq4u_stride_);
    CHECK(idx.sq4u_proj_mat_.size() == static_cast<size_t>(kPcaDim) * D, "proj_mat size mismatch");

    // Verify s32_fast coloc kernel computes bit-identical distance to scalar ref on traced beam evals.
    {
        SearchParameters p; p.k = 10; p.ef = 64; p.beam_mode = BeamMode::SQ4; p.hnsw_seed = true; p.sq4u = true;
        SearchContext ctx; std::vector<std::pair<uint32_t, float>> tr;
        std::vector<float> qproj((size_t)kPcaDim);
        std::vector<int8_t> qq((size_t)kPcaDim), qperm((size_t)64);
        int32_t qq2 = 0;
        size_t total_beam = 0;
        for (const auto& q : qs) {
            tr.clear(); setTrace(ctx, &tr);
            (void)idx.search(q, p, ctx);
            setTrace(ctx, static_cast<std::vector<std::pair<uint32_t, float>>*>(nullptr));
            total_beam += tr.size();
            idx.sq4uProjectQuery(q.data(), qproj.data());
            sq4u::prepare_query(qproj.data(), kPcaDim, idx.sq4u_lo_.data(), idx.sq4u_step_, idx.sq4u_stride_,
                                qq.data(), qperm.data(), &qq2);
            for (const auto& [id, got] : tr) {
                const float ref = sq4u::dist_ref(idx.sq4uAt(id), qq.data(), kPcaDim, qq2, idx.sq4u_step_);
                CHECK(fbits(ref) == fbits(got), "PCA coloc s32_fast id=%u got=%g ref=%g", id, got, ref);
            }
        }
        CHECK(total_beam > 1000, "PCA coloc beam trace too small (%zu)", total_beam);
        CHECK(!idx.sq4u_nbr_blocks_.empty(), "coloc blocks should auto-enable for stride=32");
    }

    const Run on = run(idx, qs, true, true, BeamMode::SQ4, 64);
    CHECK(recall(on.ids, qs, ds) >= 0.90, "PCA SQ4U recall %.3f < 0.90", recall(on.ids, qs, ds));

    // Persistence v5 round-trip + proj_mat corruption checks.
    const std::string dir = tmpdir(); CHECK(!dir.empty(), "mkdtemp"); if (dir.empty()) return;
    idx.save(dir + "/aqindex"); idx.saveMultiTier(dir);
    {
        auto a = ArcFlareIndex::load(dir + "/aqindex"); a.loadMultiTier(dir);
        CHECK(a.hasSQ4U() && a.has_sq4u_proj_ && a.sq4u_dim_ == kPcaDim && a.sq4u_stride_ == 32, "v5 reload failed");
        CHECK(a.sq4u_proj_mat_ == idx.sq4u_proj_mat_ && a.sq4u_lo_ == idx.sq4u_lo_ && a.sq4u_rec_ == idx.sq4u_rec_,
              "v5 roundtrip bytes differ");
        a.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
        CHECK(run(a, qs, true, true, BeamMode::SQ4, 64).ids == on.ids, "v5 search mismatch after reload");
    }
    const std::string sec = dir + "/mt_sq4u.bin";
    std::ifstream ifs(sec, std::ios::binary);
    const std::string good((std::istreambuf_iterator<char>(ifs)), {});
    ifs.close();
    auto put = [&](const std::string& s) { std::ofstream f(sec, std::ios::binary | std::ios::trunc); f.write(s.data(), (std::streamsize)s.size()); };
    {
        std::string b = good;
        const size_t projOff = SQ4U_HDR + 4 * (size_t)kPcaDim;
        b[projOff + 7] ^= 0x04;
        put(b);
        auto a = ArcFlareIndex::load(dir + "/aqindex");
        const std::string e = capture_stderr([&] { a.loadMultiTier(dir); });
        CHECK(!a.hasSQ4U() && e.find("mt_sq4u.bin") != std::string::npos, "flipped proj_mat accepted");
    }
    {
        std::string b = good;
        const size_t projOff = SQ4U_HDR + 4 * (size_t)kPcaDim;
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(&b[projOff], &nan, 4);
        put(forgePayloadHashV5(b, (size_t)kPcaDim, (size_t)kPcaDim * D));
        auto a = ArcFlareIndex::load(dir + "/aqindex");
        const std::string e = capture_stderr([&] { a.loadMultiTier(dir); });
        CHECK(!a.hasSQ4U() && e.find("mt_sq4u.bin") != std::string::npos, "NaN proj_mat with valid hash accepted");
    }
    // Dynamic insert + reorder round-trip with PCA SQ4U.
    {
        auto nv = clusteredVecs(3, D, 888);
        for (const auto& v : nv) idx.insert(v);
        idx.reorderForLocality(ArcFlareIndex::ReorderMode::BFS);
        idx.save(dir + "/aqindex"); idx.saveMultiTier(dir);
        auto a = ArcFlareIndex::load(dir + "/aqindex"); a.loadMultiTier(dir);
        CHECK(a.hasSQ4U() && a.has_sq4u_proj_ && a.sq4u_rec_.size() == (ds.size() + 3) * 32,
              "v5 after insert+reorder failed");
    }
    removeDir(dir);
}

// ---------- Angular IP-mode SQ4U (no train/query box clamping; S_ip_kernel parity) ----------
static void testSq4uIpKernelAndShiftedAngular() {
    std::mt19937 rng(202611);
    std::uniform_int_distribution<int> nib(0, 15);
    std::uniform_int_distribution<int> qdist(-127, 127);

    // 1. Bit-exact int32 parity between S_ip_kernel / S4x_ip_kernel and S_ip_ref across strides.
    for (int stride : {16, 32, 64, 128}) {
        const int d = stride * 2;
        std::vector<uint8_t> recs(4 * (size_t)stride, 0);
        for (int r = 0; r < 4; ++r)
            for (int j = 0; j < d; ++j)
                recs[(size_t)r * stride + (j >> 1)] |= (uint8_t)(nib(rng) << ((j & 1) * 4));
        std::vector<int8_t> qq((size_t)d), qperm(2 * (size_t)stride);
        for (int j = 0; j < d; ++j) qq[j] = (int8_t)qdist(rng);
        // Inject extreme endpoints in the first few dims.
        qq[0] = 127; qq[1] = -127; qq[2] = 0; qq[3] = 127;
        sq4u::permute_query(qq.data(), d, stride, qperm.data());

        int32_t out4[4] = {};
        sq4u::S4x_ip_kernel(&recs[0], &recs[stride], &recs[2 * stride], &recs[3 * stride], qperm.data(), stride, out4);
        for (int r = 0; r < 4; ++r) {
            const int32_t ref = sq4u::S_ip_ref(&recs[(size_t)r * stride], qq.data(), d);
            const int32_t got1 = sq4u::S_ip_kernel(&recs[(size_t)r * stride], qperm.data(), stride);
            CHECK(got1 == ref && out4[r] == ref,
                  "IP kernel mismatch stride=%d r=%d: s1=%d s4=%d ref=%d", stride, r, got1, out4[r], ref);
        }
    }

    // 1b. prepare_query_ip + dist_ip_from_S accuracy vs exact float IP distance.
    {
        constexpr int KD = 65;
        const int stride = sq4u::stride_for(KD);
        std::vector<float> xs((size_t)128 * KD);
        for (int i = 0; i < 128; ++i) {
            double s2 = 0.0;
            for (int j = 0; j < 64; ++j) {
                xs[(size_t)i * KD + j] = 0.02f * ((i == 0 ? 1.f : -0.5f) + 0.1f * ((i + j) % 7));
                s2 += (double)xs[(size_t)i * KD + j] * xs[(size_t)i * KD + j];
            }
            xs[(size_t)i * KD + 64] = 0.99f;
            s2 += 0.99 * 0.99;
            const float inv = 1.f / (float)std::sqrt(s2);
            for (int j = 0; j < KD; ++j) xs[(size_t)i * KD + j] *= inv;
        }
        const sq4u::Codebook cb = sq4u::train(xs.data(), 128, KD);
        std::vector<uint8_t> rec((size_t)stride, 0);
        sq4u::encode(xs.data(), cb, rec.data(), stride);
        std::vector<float> xhat(KD);
        sq4u::decode(rec.data(), cb, KD, xhat.data());
        std::vector<float> q(KD, 0.f);
        q[0] = 0.7f; q[1] = -0.5f; q[63] = 0.5099f;
        std::vector<int8_t> qq(KD), qperm(2 * (size_t)stride);
        float bias = 0.f, scale = 0.f;
        sq4u::prepare_query_ip(q.data(), KD, cb.lo.data(), cb.step, stride, qq.data(), qperm.data(), &bias, &scale);
        const float got_d = sq4u::dist_ip_from_S(sq4u::S_ip_kernel(rec.data(), qperm.data(), stride), bias, scale);
        double dot = 0.0;
        for (int j = 0; j < KD; ++j) dot += (double)q[j] * xhat[j];
        const float exp_d = (float)(1.0 - dot);
        CHECK(std::fabs(got_d - exp_d) < 1e-3f, "dist_ip_from_S mismatch: got=%g exp=%g", got_d, exp_d);
    }

    // 2. Shifted-last-coord clustered search check only when AF_SQ4U_IP=1 is explicitly enabled.
    const char* env_ip = std::getenv("AF_SQ4U_IP");
    if (!env_ip || env_ip[0] != '1') return;
    constexpr int D = 65, N = 2000, NQ = 50;
    auto centers = gaussianVecs(32, 64, 777);
    std::uniform_int_distribution<int> pick(0, 31);
    std::normal_distribution<float> noise(0.0f, 0.15f);
    std::vector<std::vector<float>> ds(N, std::vector<float>(D));
    for (int i = 0; i < N; ++i) {
        const int c = pick(rng);
        double s2 = 0.0;
        for (int j = 0; j < 64; ++j) {
            ds[i][j] = 0.02f * (centers[c][j] + noise(rng));
            s2 += (double)ds[i][j] * ds[i][j];
        }
        ds[i][64] = 0.99f;
        s2 += 0.99 * 0.99;
        const float inv = 1.0f / (float)std::sqrt(s2);
        for (int j = 0; j < D; ++j) ds[i][j] *= inv;
    }
    std::vector<std::vector<float>> qs(NQ, std::vector<float>(D, 0.f));
    for (int i = 0; i < NQ; ++i) {
        const int c = pick(rng);
        double s2 = 0.0;
        for (int j = 0; j < 64; ++j) {
            qs[i][j] = centers[c][j] + noise(rng);
            s2 += (double)qs[i][j] * qs[i][j];
        }
        qs[i][64] = 0.0f;
        const float inv = 1.0f / (float)std::sqrt(s2);
        for (int j = 0; j < 64; ++j) qs[i][j] *= inv;
    }

    auto test_variant = [&](int pca_dim) {
        ArcFlareIndex idx = buildMT(ds, D, 0, MetricType::Angular);
        if (!idx.hasSQ4()) { g_skipped_sq4 = true; return; }
        // Build a navigable graph (16 exact NN + 8 long-range hops) so graph connectivity never masks quantizer accuracy.
        {
            std::vector<std::vector<uint32_t>> adj(N);
            std::mt19937 grng(9001);
            std::uniform_int_distribution<uint32_t> ur(0, N - 1);
            for (int i = 0; i < N; ++i) {
                std::vector<std::pair<float, uint32_t>> nn;
                nn.reserve(N - 1);
                for (int j = 0; j < N; ++j) {
                    if (i == j) continue;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += (double)ds[i][d] * ds[j][d];
                    nn.push_back({(float)(1.0 - dot), (uint32_t)j});
                }
                std::partial_sort(nn.begin(), nn.begin() + 16, nn.end());
                for (int m = 0; m < 16; ++m) adj[i].push_back(nn[m].second);
                for (int m = 0; m < 8; ++m) {
                    uint32_t r = ur(grng);
                    if (r != (uint32_t)i) adj[i].push_back(r);
                }
            }
            idx.replaceGraphEdges(adj);
        }
        idx.setHnswUpper(makeHierarchy(ds, 16, 100, 0));
        idx.buildSQ4U(pca_dim);
        CHECK(idx.hasSQ4U(), "shifted angular buildSQ4U(%d) failed", pca_dim);
        SearchParameters p; p.k = 10; p.ef = 64; p.beam_mode = BeamMode::SQ4;
        p.hnsw_seed = true; p.sq4u = true; p.pf2hop = true;
        p.implicit_rerank = false; p.rerank_n = 48;
        SearchContext ctx;
        std::vector<uint32_t> packed;
        packed.reserve(NQ * 20);
        for (const auto& q : qs) {
            auto res = idx.search(q, p, ctx);
            for (int j = 0; j < 10; ++j) {
                uint32_t id = 0xFFFFFFFFu, db = 0xFFFFFFFFu;
                if (j < (int)res.size()) { id = res[j].id; std::memcpy(&db, &res[j].distance, 4); }
                packed.push_back(id); packed.push_back(db);
            }
        }
        const double rec = recall(packed, qs, ds);
        CHECK(rec >= 0.95, "shifted angular pca_dim=%d recall %.3f < 0.95", pca_dim, rec);
    };
    test_variant(0);
    test_variant(64);
}

static void testPcaSq4uI8Projection() {
    constexpr int D = 256, kPcaDim = 64, N = 800, NQ = 19;
    auto ds = clusteredVecs(N, D, 314);
    auto qs = clusteredVecs(NQ, D, 271);
    ArcFlareIndex idx = build(ds, D);
    if (!idx.hasSQ4()) { g_skipped_sq4 = true; return; }
    idx.setHnswUpper(makeHierarchy(ds, 16, 100, 0));
    idx.buildSQ4U(kPcaDim);
    CHECK(idx.hasSQ4U() && idx.has_sq4u_proj_ && idx.sq4u_dim_ == kPcaDim, "256D PCA SQ4U build failed");

    // 1. Check relative L2 error vs exact FP32 matvec < 1.5% across clustered queries + constant query.
    std::vector<float> flat_qs((size_t)NQ * (D + 7), 123.f);
    std::vector<float> got_single((size_t)NQ * kPcaDim);
    double max_rel = 0.0;
    for (int qi = 0; qi < NQ; ++qi) {
        std::memcpy(flat_qs.data() + (size_t)qi * (D + 7), qs[qi].data(), D * sizeof(float));
        idx.sq4uProjectQuery(qs[qi].data(), got_single.data() + (size_t)qi * kPcaDim);
        double err2 = 0.0, ref2 = 0.0;
        for (int r = 0; r < kPcaDim; ++r) {
            double acc = 0.0;
            for (int c = 0; c < D; ++c) acc += (double)idx.sq4u_proj_mat_[(size_t)r * D + c] * qs[qi][c];
            const double diff = (double)got_single[(size_t)qi * kPcaDim + r] - acc;
            err2 += diff * diff;
            ref2 += acc * acc;
        }
        const double rel = ref2 > 0.0 ? std::sqrt(err2 / ref2) : 0.0;
        if (rel > max_rel) max_rel = rel;
    }
    CHECK(max_rel < 0.015, "INT8 sq4uProjectQuery relative L2 error %.5f >= 0.015", max_rel);

    // Constant query edge case (span == 0).
    {
        std::vector<float> cq(D, 3.5f), got_c(kPcaDim), ref_c(kPcaDim);
        idx.sq4uProjectQuery(cq.data(), got_c.data());
        for (int r = 0; r < kPcaDim; ++r) {
            double acc = 0.0;
            for (int c = 0; c < D; ++c) acc += (double)idx.sq4u_proj_mat_[(size_t)r * D + c] * 3.5;
            CHECK(std::fabs((double)got_c[r] - acc) < 0.5, "constant query proj mismatch r=%d: got=%g ref=%g", r, got_c[r], acc);
        }
        std::vector<float> got_cb(kPcaDim);
        idx.sq4uProjectQueryBatch(cq.data(), 1, D, got_cb.data());
        CHECK(std::memcmp(got_c.data(), got_cb.data(), (size_t)kPcaDim * 4) == 0, "constant batch != single");
    }

    // 2. Check sq4uProjectQueryBatch exact parity with sq4uProjectQuery (with strided qdim = D + 7).
    std::vector<float> got_batch((size_t)NQ * kPcaDim);
    idx.sq4uProjectQueryBatch(flat_qs.data(), NQ, D + 7, got_batch.data());
    double max_diff = 0.0;
    for (size_t i = 0; i < got_single.size(); ++i) {
        const double d = std::fabs((double)got_single[i] - got_batch[i]);
        if (d > max_diff) max_diff = d;
    }
    CHECK(max_diff < 1e-5, "sq4uProjectQueryBatch != sq4uProjectQuery (max_diff=%g)", max_diff);

    // 3. End-to-end searchBatchFlat recall >= 0.90 on 256D clustered dataset.
    SearchParameters p; p.k = 10; p.ef = 64; p.beam_mode = BeamMode::SQ4;
    p.hnsw_seed = true; p.sq4u = true; p.pf2hop = true; p.implicit_rerank = false; p.rerank_n = 48;
    std::vector<uint32_t> out_ids((size_t)NQ * 10);
    std::vector<float> out_dists((size_t)NQ * 10);
    idx.searchBatchFlat(flat_qs.data(), NQ, D + 7, p, 2, out_ids.data(), out_dists.data());
    std::vector<uint32_t> packed; packed.reserve(NQ * 20);
    for (int qi = 0; qi < NQ; ++qi) {
        for (int j = 0; j < 10; ++j) {
            uint32_t db = 0; std::memcpy(&db, &out_dists[(size_t)qi * 10 + j], 4);
            packed.push_back(out_ids[(size_t)qi * 10 + j]);
            packed.push_back(db);
        }
    }
    const double rec = recall(packed, qs, ds);
    CHECK(rec >= 0.90, "256D PCA INT8 searchBatchFlat recall %.3f < 0.90", rec);
}

int main() {
    constexpr int D = 128, N = 600;
    auto ds = clusteredVecs(N, D, 42);
    auto qs = clusteredVecs(40, D, 99);
    testSearch(ds, qs, D);        // first: owns the process-wide 'not applicable' warning count
    testBuild(ds, D);
    testPersistence(ds, qs, D);
    testRenumbering(ds, qs, D);
    testConcurrentBuild(ds, qs, D);
    testDescentQuantizer(ds, qs, D);
    testBeamTombstones(ds, qs, D);
    testSaveAfterMutation(ds, D);
    testBeamQuantizer(ds, qs, D);
    testDescentFallback(ds, qs, D);
    testPf2hop(ds, qs, D);
    testTrainingSample(ds, D);
    testAngular();
    testPcaSq4u(ds, qs, D);
    testSq4uIpKernelAndShiftedAngular();
    testPcaSq4uI8Projection();
    if (g_fail) { std::printf("test_sq4u: %d failure(s)\n", g_fail); return 1; }
    if (g_skipped_sq4) { std::printf("test_sq4u: SKIP (needs AF_SQ4=ON)\n"); return 77; }
    std::printf("test_sq4u: OK\n");
    return 0;
}
#endif
