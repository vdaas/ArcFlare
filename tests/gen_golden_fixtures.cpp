// tests/gen_golden_fixtures.cpp
//
// Regenerates the golden fixtures in tests/data/:
//   golden_index_n160_d64.afidx  ArcFlareIndex::save() output (kPropMagicFp16 format, no checksum trailer)
//   golden_setidx02.setidx       SetIndex SETIDX02 file (setindex.bin of a save() directory)
//
// Usage: gen_golden_fixtures <output-dir>
//
// The committed fixtures were produced by the code BEFORE the main-index checksum trailer was added,
// so they are the reference for "files written by older code still load". Do not regenerate them with
// a newer writer: that would silently replace the legacy sample with a new-format one. The data and
// parameters live in golden_fixture_common.hpp.
#include "golden_fixture_common.hpp"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <output-dir>\n", argv[0]);
        return 2;
    }
    namespace fs = std::filesystem;
    try {
        const fs::path out = argv[1];
        fs::create_directories(out);

        golden::buildDense().save((out / "golden_index_n160_d64.afidx").string());

        ArcFlare::SetIndex sidx(golden::setParams());
        golden::buildSet(sidx);
        const fs::path tmp = out / "golden_setidx02.tmpdir";
        sidx.save(tmp.string());
        fs::rename(tmp / "setindex.bin", out / "golden_setidx02.setidx");
        fs::remove_all(tmp);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "gen_golden_fixtures: %s\n", e.what());
        return 1;
    }
    return 0;
}
