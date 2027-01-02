// src/IndexIO.cpp — Index binary serialization, multi-tier persistence, and integrity checksums.
#include "arcflare/Index.hpp"
#include "arcflare/Sq42u.hpp"
#include "IndexInternal.hpp"
#include "StreamHashInternal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <mutex>
#include <shared_mutex>
#include <stdexcept>

namespace ArcFlare {
// ---------------------------------------------------------------------------
// save / load
//
// Binary file layout (single-file index, fp16 raw vectors):
//
//   [4 bytes]  kPropMagicFp16  = 0xAE17AE18  — fp16 format sentinel
//   [4 bytes]  prop_size       — sizeof(Property) at write time
//   [prop_size bytes]  prop_   — Property struct (dimension, metric, alpha, ...)
//   [variable] SignQuantizer   — serialized rotation matrix + tau/sigma
//   [variable] SoAGraph        — sign bits array + CSR edge lists
//   [4 bytes]  n_ep            — entry point count
//   [n_ep × 4 bytes]  entry_points_
//   [8 bytes]  n_elems         — raw_flat_ element count (uint16_t)
//   [n_elems × 2 bytes]  raw_flat_  — fp16-encoded vector store
//   [8 bytes]  kChecksumMagic  — optional integrity trailer (absent in files written before it existed)
//   [8 bytes]  checksum        — StreamHash of every byte above, including kChecksumMagic
//
// Forward compatibility: if stored prop_size > sizeof(Property), the excess
// bytes are skipped (and hashed) so older code can read files written by newer versions.
// The trailer is optional so the format version does not change: a file without it is a valid
// pre-checksum file and loads unverified; a file with it is refused on any mismatch. After the
// body only nothing or exactly one trailer is accepted, so a trailer cut short or garbage
// appended to a file is refused. A truncation exactly at the trailer boundary is
// indistinguishable from a pre-checksum file and cannot be detected. Older readers ignore the
// trailer, so new files stay loadable by old code.
//
// kPropMagicFp16 = 0xAE17AE18: chosen to be unlikely as a valid dimension value
// and to indicate the fp16 raw_flat_ format unambiguously.
// ---------------------------------------------------------------------------
static constexpr uint32_t kPropMagicFp16 = 0xAE17AE18u;
static constexpr char kChecksumMagic[8] = {'A', 'F', 'I', 'X', 'S', 'U', 'M', '1'};
static constexpr size_t kChecksumTrailerBytes = sizeof(kChecksumMagic) + sizeof(uint64_t);

#ifndef __EMSCRIPTEN__
static_assert(sizeof(std::streamsize) >= 8, "ArcFlare index I/O assumes 64-bit streamsize");
#endif

namespace {
using detail::HashingInBuf;
using detail::HashingOutBuf;
using detail::StreamHash;
} // namespace

void ArcFlareIndex::save(const std::string& path) const {
    std::unique_lock<std::shared_mutex> lock;
    if (graph_) lock = graph_->lockExclusive();
    ensureRawFp16();
    io::AtomicOutFile out(path, "ArcFlareIndex::save", size_t{1} << 20);
    std::ofstream& file = out.stream();
    StreamHash hash;
    HashingOutBuf hashing(file.rdbuf(), hash);
    std::ostream os(&hashing);

    const uint32_t prop_size = sizeof(prop_);
    io::write_pod(os, kPropMagicFp16);
    io::write_pod(os, prop_size);
    os.write(reinterpret_cast<const char*>(&prop_), prop_size);

    bq_.serialize(os);
    graph_->serialize(os);

    const uint32_t n_ep = static_cast<uint32_t>(entry_points_.size());
    io::write_pod(os, n_ep);
    io::write_span(os, entry_points_.data(), n_ep);

    const uint64_t n_elems = static_cast<uint64_t>(raw_flat_.size());
    io::write_pod(os, n_elems);
    io::write_span(os, raw_flat_.data(), n_elems);

    // The magic is part of the hashed bytes; the digest itself is written past the hash.
    os.write(kChecksumMagic, sizeof(kChecksumMagic));
    os.flush();
    const uint64_t digest = hash.finish();
    io::write_pod(file, digest);
    if (!os || !file) throw std::runtime_error("ArcFlareIndex::save: write error on " + path);
    out.commit();
    io::fsync_dir(std::filesystem::path(path).parent_path());
}

ArcFlareIndex ArcFlareIndex::load(const std::string& path) {
    io::BufferedIn bio(path, std::ios::binary, 1u << 20);
    std::ifstream& file = bio.stream;
    if (!file) throw std::runtime_error("ArcFlareIndex::load: cannot open " + path);
    StreamHash hash;
    HashingInBuf hashing(file.rdbuf(), hash);
    std::istream is(&hashing);

    Property prop{};
    prop.k_clusters = 0;
    prop.n_cluster_seeds = 32;

    uint32_t maybe_magic = 0;
    if (!io::read_pod(is, maybe_magic))
        throw std::runtime_error("ArcFlareIndex::load: failed to read header from " + path);

    if (maybe_magic != kPropMagicFp16) {
        throw std::runtime_error("index format mismatch; rebuild the index with the current version");
    }

    {
        uint32_t stored_size = 0;
        if (!io::read_pod(is, stored_size))
            throw std::runtime_error("ArcFlareIndex::load: failed to read prop_size from " + path);
        const uint32_t read_size = std::min(stored_size, static_cast<uint32_t>(sizeof(prop)));
        is.read(reinterpret_cast<char*>(&prop), read_size);
        if (!is) throw std::runtime_error("ArcFlareIndex::load: failed to read property from " + path);
        if (stored_size > static_cast<uint32_t>(sizeof(prop))) {
            // Read (not seek) over the excess so it is covered by the checksum.
            const uint32_t excess_u32 = stored_size - static_cast<uint32_t>(sizeof(prop));
#ifdef __EMSCRIPTEN__
            if (excess_u32 > static_cast<uint32_t>(std::numeric_limits<std::streamsize>::max()))
                throw std::runtime_error("ArcFlareIndex::load: property block exceeds streamsize in " + path);
#endif
            const std::streamsize excess = static_cast<std::streamsize>(excess_u32);
            is.ignore(excess);
            if (!is || is.gcount() != excess)
                throw std::runtime_error("ArcFlareIndex::load: property block truncated in " + path);
        }
    }

    if (prop.dimension <= 0 || prop.dimension > 65536)
        throw std::runtime_error("ArcFlareIndex::load: invalid dimension in file");

    SignQuantizer bq;
    bq.deserialize(is);
    if (bq.dim() != prop.dimension) throw std::runtime_error("ArcFlareIndex::load: SignQuantizer dimension mismatch");

    const int expected_words = (prop.dimension + 63) / 64;
    auto graph = std::make_unique<SoAGraph>(expected_words);
    graph->deserialize(is);
    if (!is || graph->words() != expected_words)
        throw std::runtime_error("ArcFlareIndex::load: SoAGraph corrupt or word count mismatch");

    uint32_t n_ep = 0;
    if (!io::read_pod(is, n_ep)) throw std::runtime_error("ArcFlareIndex::load: failed to read entry point count");
    if (n_ep > static_cast<uint64_t>(graph->size()))
        throw std::runtime_error("ArcFlareIndex::load: n_ep exceeds graph size (file corrupt?)");
    std::vector<uint32_t> entry_points(n_ep);
    if (n_ep > 0) {
        if (!io::read_span(is, entry_points.data(), n_ep))
            throw std::runtime_error("ArcFlareIndex::load: failed to read entry points");
        for (uint32_t ep : entry_points) {
            if (ep >= graph->size()) throw std::runtime_error("ArcFlareIndex::load: entry point ID out of range");
        }
    }

    uint64_t n_elems = 0;
    if (!io::read_pod(is, n_elems)) throw std::runtime_error("ArcFlareIndex::load: failed to read vec count");
    const uint64_t expected_elems = static_cast<uint64_t>(graph->size()) * static_cast<uint64_t>(prop.dimension);
    if (n_elems != expected_elems)
        throw std::runtime_error("ArcFlareIndex::load: raw_flat_ size mismatch with graph size (file corrupt?)");
#ifdef __EMSCRIPTEN__
    if (n_elems > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(uint16_t)) ||
        n_elems > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max() / sizeof(uint16_t)))
        throw std::runtime_error("ArcFlareIndex::load: raw_flat_ exceeds wasm32 addressable size");
#endif
    std::vector<uint16_t, AlignedAlloc<uint16_t, 64>> raw_flat(static_cast<size_t>(n_elems));
    if (!io::read_span(is, raw_flat.data(), static_cast<size_t>(n_elems)))
        throw std::runtime_error("ArcFlareIndex::load: stream error reading " + path);

    // Optional integrity trailer (see the layout comment above). Read past the hash: the magic is
    // hashed by hand, the stored digest is not.
    char trailer[kChecksumTrailerBytes + 1];
    file.read(trailer, sizeof(trailer));
    const size_t extra = static_cast<size_t>(file.gcount());
    if (extra != 0) {
        if (extra != kChecksumTrailerBytes || std::memcmp(trailer, kChecksumMagic, sizeof(kChecksumMagic)) != 0)
            throw std::runtime_error(
                "ArcFlareIndex::load: unexpected " + std::to_string(extra) +
                " trailing bytes after the index body (truncated checksum trailer or corrupt file) in " + path);
        hash.update(trailer, sizeof(kChecksumMagic));
        uint64_t stored;
        std::memcpy(&stored, trailer + sizeof(kChecksumMagic), sizeof(stored));
        if (hash.finish() != stored)
            throw std::runtime_error("ArcFlareIndex::load: checksum mismatch, index file is corrupt: " + path);
    }

    ArcFlareIndex idx(prop, std::move(bq), std::move(graph), std::move(entry_points), {});
    idx.raw_flat_ = std::move(raw_flat);
    // Tombstone zero-norm vectors: for angular metric, zero-norm training vectors
    // are stored as all-zeros in raw_flat_.  L2(normalized_q, zero_v)^2 = 1.0,
    // which is LESS than L2 to true NN (cos~0.36 → L2^2~1.27), so they flood
    // the beam pool and collapse recall.  fixHoleTombstones() marks them dead.
    idx.fixHoleTombstones();

    return idx;
}

uint64_t ArcFlareIndex::rawFingerprint() const {
    ensureRawFp16();
    const uint64_t gn = graph_ ? static_cast<uint64_t>(graph_->size()) : 0ull;
    uint64_t h = 0x9E3779B97F4A7C15ull ^ ((uint64_t)raw_flat_.size() * 0x100000001B3ull) ^ (gn << 17) ^
                 static_cast<uint64_t>(d_eff_);
    auto mix = [&h](uint64_t v) {
        h ^= v;
        h *= 0xFF51AFD7ED558CCDull;
        h ^= h >> 32;
    };
    const uint8_t* b = reinterpret_cast<const uint8_t*>(raw_flat_.data());
    const size_t n = raw_flat_.size() * sizeof(uint16_t);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        std::memcpy(&v, b + i, 8);
        mix(v);
    }
    uint64_t t = 0;
    if (i < n) {
        std::memcpy(&t, b + i, n - i);
        mix(t ^ ((uint64_t)(n - i) << 56));
    }
    return h;
}

// 64-bit hash over the WHOLE sidecar except the hash field itself: the 36 header bytes before it (read raw, so no field
// can be left out), then lo[], then records. Non-cryptographic corruption detector: every step is a bijection of h, so
// a change confined to one word always changes the result. lo[] is mixed per float (any d_eff), records per 8 B word:
// nrec is N*stride with stride a multiple of 16 (sq4u::stride_for), so there is no partial tail word. Cost: one
// dependent mul+xorshift per word (~12.6 ms per 64 MB of records, measured).
static constexpr size_t kSq4uHashedHdr = 36;
static constexpr size_t kSq4uV6HashedHdr = 52;
static uint64_t sq4uFileHash(const uint8_t* hdr, const float* lo, size_t nlo, const float* proj, size_t nproj,
                             const uint8_t* rec, size_t nrec, size_t hdr_len = kSq4uHashedHdr) {
    uint64_t h = 0xC2B2AE3D27D4EB4Full ^ ((uint64_t)nlo << 32) ^ (uint64_t)nrec ^ ((uint64_t)nproj << 17);
    auto mix = [&h](uint64_t v) {
        h ^= v;
        h *= 0xFF51AFD7ED558CCDull;
        h ^= h >> 32;
    };
    size_t i = 0;
    for (; i + 8 <= hdr_len; i += 8) {
        uint64_t v;
        std::memcpy(&v, hdr + i, 8);
        mix(v);
    }
    if (i + 4 <= hdr_len) {
        uint32_t v;
        std::memcpy(&v, hdr + i, 4);
        mix(v);
    }
    for (size_t j = 0; j < nlo; ++j) {
        uint32_t v;
        std::memcpy(&v, lo + j, 4);
        mix(v);
    }
    for (size_t j = 0; j < nproj; ++j) {
        uint32_t v;
        std::memcpy(&v, proj + j, 4);
        mix(v);
    }
    for (size_t j = 0; j + 8 <= nrec; j += 8) {
        uint64_t v;
        std::memcpy(&v, rec + j, 8);
        mix(v);
    }
    return h;
}

void ArcFlareIndex::saveHnswUpper(const std::string& dir) const {
    const std::string path = dir + "/mt_hnsw_upper.bin";
    if (!graph_ || !hasHnswUpper()) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        if (ec) throw std::runtime_error("saveHnswUpper: cannot remove stale " + path + ": " + ec.message());
        return;
    }
    io::AtomicOutFile out(path, "saveHnswUpper", size_t{1} << 18);
    std::ofstream& f = out.stream();
    hnsw_upper_.write(f, (uint64_t)graph_->size());
    out.commit();
}

__attribute__((noinline, cold)) void ArcFlareIndex::saveRawF32(const std::string& dir) const {
    const std::string path = dir + "/mt_raw_f32.bin";
    if (!hasRawF32() || !graph_) {
        io::remove_if_exists(path);
        return;
    }
    const uint64_t n = static_cast<uint64_t>(graph_->size());
    const int32_t dim = raw_f32_dim_;
    if (dim <= 0 || raw_f32_.size() != static_cast<size_t>(n) * static_cast<size_t>(dim)) {
        throw std::runtime_error("saveRawF32: raw_f32_ size mismatch with graph size");
    }
    io::AtomicOutFile out(path, "saveRawF32", size_t{1} << 20);
    std::ofstream& file = out.stream();
    StreamHash hash;
    HashingOutBuf hashing(file.rdbuf(), hash);
    std::ostream os(&hashing);

    constexpr uint32_t kMagic = 0x32334641u; // "AF32"
    constexpr uint32_t kVer = 1u;
    const int32_t metric = static_cast<int32_t>(raw_f32_metric_);
    const uint64_t fp = rawFingerprint();
    io::write_pod(os, kMagic);
    io::write_pod(os, kVer);
    io::write_pod(os, n);
    io::write_pod(os, dim);
    io::write_pod(os, metric);
    io::write_pod(os, fp);
    io::write_span(os, raw_f32_.data(), raw_f32_.size());
    os.flush();
    if (!os) throw std::runtime_error("saveRawF32: write error on " + path);
    const uint64_t digest = hash.finish();
    io::write_pod(file, digest);
    out.commit();
}

__attribute__((noinline, cold)) void ArcFlareIndex::loadRawF32(const std::string& dir) {
    raw_f32_.clear();
    raw_f32_dim_ = 0;
    raw_f32_metric_ = RawF32Metric::None;
    const std::string path = dir + "/mt_raw_f32.bin";
    if (!std::filesystem::exists(path)) return;
    if (!graph_) throw std::runtime_error("loadRawF32: graph not initialized");

    io::BufferedIn bio(path, std::ios::binary, size_t{1} << 20);
    std::ifstream& file = bio.stream;
    if (!file) throw std::runtime_error("loadRawF32: cannot open " + path);
    StreamHash hash;
    HashingInBuf hashing(file.rdbuf(), hash);
    std::istream is(&hashing);

    uint32_t magic = 0, ver = 0;
    uint64_t n = 0, fp = 0;
    int32_t dim = 0, metric = 0;
    if (!io::read_pod(is, magic) || !io::read_pod(is, ver) || !io::read_pod(is, n) || !io::read_pod(is, dim) ||
        !io::read_pod(is, metric) || !io::read_pod(is, fp)) {
        throw std::runtime_error("loadRawF32: truncated header in " + path);
    }
    if (magic != 0x32334641u || ver != 1u) {
        throw std::runtime_error("loadRawF32: invalid magic/version in " + path);
    }
    if (n != static_cast<uint64_t>(graph_->size())) {
        throw std::runtime_error("loadRawF32: node count mismatch in " + path);
    }
    if (dim <= 0 || dim > 65536) {
        throw std::runtime_error("loadRawF32: invalid dim in " + path);
    }
    if (metric != static_cast<int32_t>(RawF32Metric::InnerProduct) &&
        metric != static_cast<int32_t>(RawF32Metric::Cosine) && metric != static_cast<int32_t>(RawF32Metric::L2)) {
        throw std::runtime_error("loadRawF32: invalid metric in " + path);
    }
    if (fp != rawFingerprint()) {
        throw std::runtime_error("loadRawF32: raw fingerprint mismatch in " + path);
    }
    if (n > 0 && n > raw_f32_.max_size() / static_cast<size_t>(dim)) {
        throw std::runtime_error("loadRawF32: size overflow in " + path);
    }
    std::vector<float, AlignedAlloc<float, 64>> buf(static_cast<size_t>(n) * static_cast<size_t>(dim));
    if (!io::read_span(is, buf.data(), buf.size())) {
        throw std::runtime_error("loadRawF32: truncated payload in " + path);
    }
    uint64_t stored_digest = 0;
    if (!io::read_pod(file, stored_digest) || file.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error("loadRawF32: missing/corrupt trailer in " + path);
    }
    if (hash.finish() != stored_digest) {
        throw std::runtime_error("loadRawF32: checksum mismatch in " + path);
    }
    raw_f32_ = std::move(buf);
    raw_f32_dim_ = dim;
    raw_f32_metric_ = static_cast<RawF32Metric>(metric);
}

__attribute__((noinline, cold)) void ArcFlareIndex::saveMedoidRouter(const std::string& dir) const {
    const std::string path = dir + "/mt_medoid_router.bin";
    if (medoid_router_.empty() || !graph_) {
        io::remove_if_exists(path);
        return;
    }
    io::AtomicOutFile out(path, "saveMedoidRouter", size_t{1} << 18);
    std::ofstream& file = out.stream();
    StreamHash hash;
    HashingOutBuf hashing(file.rdbuf(), hash);
    std::ostream os(&hashing);

    constexpr uint32_t kMagic = 0x524D4641u; // "AFMR"
    constexpr uint32_t kVer = 1u;
    const uint64_t n = static_cast<uint64_t>(graph_->size());
    const uint64_t fp = rawFingerprint();
    io::write_pod(os, kMagic);
    io::write_pod(os, kVer);
    io::write_pod(os, n);
    io::write_pod(os, fp);
    medoid_router_.serialize(os);
    os.flush();
    if (!os) throw std::runtime_error("saveMedoidRouter: write error on " + path);
    const uint64_t digest = hash.finish();
    io::write_pod(file, digest);
    out.commit();
}

__attribute__((noinline, cold)) void ArcFlareIndex::loadMedoidRouter(const std::string& dir) {
    medoid_router_.clear();
    const std::string path = dir + "/mt_medoid_router.bin";
    if (!std::filesystem::exists(path)) return;
    if (!graph_) throw std::runtime_error("loadMedoidRouter: graph not initialized");

    io::BufferedIn bio(path, std::ios::binary, size_t{1} << 18);
    std::ifstream& file = bio.stream;
    if (!file) throw std::runtime_error("loadMedoidRouter: cannot open " + path);
    StreamHash hash;
    HashingInBuf hashing(file.rdbuf(), hash);
    std::istream is(&hashing);

    uint32_t magic = 0, ver = 0;
    uint64_t n = 0, fp = 0;
    if (!io::read_pod(is, magic) || !io::read_pod(is, ver) || !io::read_pod(is, n) || !io::read_pod(is, fp)) {
        throw std::runtime_error("loadMedoidRouter: truncated header in " + path);
    }
    if (magic != 0x524D4641u || ver != 1u) {
        throw std::runtime_error("loadMedoidRouter: invalid magic/version in " + path);
    }
    if (n != static_cast<uint64_t>(graph_->size())) {
        throw std::runtime_error("loadMedoidRouter: node count mismatch in " + path);
    }
    if (fp != rawFingerprint()) {
        throw std::runtime_error("loadMedoidRouter: raw fingerprint mismatch in " + path);
    }
    if (!medoid_router_.deserialize(is, static_cast<size_t>(n))) {
        throw std::runtime_error("loadMedoidRouter: corrupt payload in " + path);
    }
    uint64_t stored_digest = 0;
    if (!io::read_pod(file, stored_digest) || file.peek() != std::ifstream::traits_type::eof()) {
        medoid_router_.clear();
        throw std::runtime_error("loadMedoidRouter: missing/corrupt trailer in " + path);
    }
    if (hash.finish() != stored_digest) {
        medoid_router_.clear();
        throw std::runtime_error("loadMedoidRouter: checksum mismatch in " + path);
    }
}

void ArcFlareIndex::saveSQ4U(const std::string& dir) const {
    // SQ4U (opt-in): little-endian  u32 'SQ4U' | u32 ver (4=raw SRHT, 5=+PCA proj_mat, 6=SQ2U/SQ42U) | u64 N |
    // u32 udim | u32 stride | f32 step | u64 raw fingerprint |
    // [v6: u32 layout_flags (bit 8 = has_proj) | u32 d_hi | u32 d_lo | f32 step_lo] | u64 file hash |
    // f32 lo[udim] | [v5 or v6+proj: f32 proj_mat[udim*D]] | N*stride record bytes.
    if (!hasSQ4U()) {
        std::error_code ec;
        std::filesystem::remove(dir + "/mt_sq4u.bin", ec);
        if (ec) throw std::runtime_error("saveSQ4U: cannot remove stale " + dir + "/mt_sq4u.bin: " + ec.message());
        return;
    }
    if (!graph_) return;
    {
        io::AtomicOutFile out(dir + "/mt_sq4u.bin", "saveSQ4U", size_t{1} << 18);
        std::ofstream& f = out.stream();
        const bool is_proj = has_sq4u_proj_ && sq4u_dim_ > 0 &&
                             sq4u_proj_mat_.size() == static_cast<size_t>(sq4u_dim_) * prop_.dimension;
        const sq42u::Sq42uMeta meta = sq42u::read_meta(sq4u_lo_, sq4u_dim_, sq4u_step_, sq4u_stride_);
        const bool is_v6 = !meta.is_uniform4b();
        const uint32_t magic = 0x55345153u /* 'SQ4U' little-endian bytes S,Q,4,U */;
        const uint32_t ver = is_v6 ? 6u : (is_proj ? 5u : 4u);
        const uint64_t fp = rawFingerprint();
        const uint64_t n = (uint64_t)sq4u_rec_.size() / (uint64_t)sq4u_stride_;
        const uint32_t de = (uint32_t)(is_v6 || is_proj ? sq4u_dim_ : d_eff_), st = (uint32_t)sq4u_stride_;
        const float hdr_step = is_v6 ? ((meta.d_hi > 0) ? meta.step_hi : meta.step_lo) : sq4u_step_;
        uint8_t hdr[kSq4uV6HashedHdr] = {};
        std::memcpy(hdr, &magic, 4);
        std::memcpy(hdr + 4, &ver, 4);
        std::memcpy(hdr + 8, &n, 8);
        std::memcpy(hdr + 16, &de, 4);
        std::memcpy(hdr + 20, &st, 4);
        std::memcpy(hdr + 24, &hdr_step, 4);
        std::memcpy(hdr + 28, &fp, 8);
        size_t hdr_len = kSq4uHashedHdr;
        if (is_v6) {
            const uint32_t layout_flags = static_cast<uint32_t>(meta.layout) | (is_proj ? 0x100u : 0u);
            const uint32_t d_hi_u = static_cast<uint32_t>(meta.d_hi);
            const uint32_t d_lo_u = static_cast<uint32_t>(meta.d_lo);
            std::memcpy(hdr + 36, &layout_flags, 4);
            std::memcpy(hdr + 40, &d_hi_u, 4);
            std::memcpy(hdr + 44, &d_lo_u, 4);
            std::memcpy(hdr + 48, &meta.step_lo, 4);
            hdr_len = kSq4uV6HashedHdr;
        }
        const size_t nlo_write = is_v6 ? static_cast<size_t>(de) : sq4u_lo_.size();
        const float* pdata = is_proj ? sq4u_proj_mat_.data() : nullptr;
        const size_t psize = is_proj ? sq4u_proj_mat_.size() : 0;
        const uint64_t ph =
            sq4uFileHash(hdr, sq4u_lo_.data(), nlo_write, pdata, psize, sq4u_rec_.data(), sq4u_rec_.size(), hdr_len);
        f.write(reinterpret_cast<const char*>(hdr), (std::streamsize)hdr_len);
        f.write(reinterpret_cast<const char*>(&ph), 8);
        f.write(reinterpret_cast<const char*>(sq4u_lo_.data()), (std::streamsize)(nlo_write * 4));
        if (is_proj)
            f.write(reinterpret_cast<const char*>(sq4u_proj_mat_.data()), (std::streamsize)(sq4u_proj_mat_.size() * 4));
        f.write(reinterpret_cast<const char*>(sq4u_rec_.data()), (std::streamsize)sq4u_rec_.size());
        out.commit();
    }
}

// ---------------------------------------------------------------------------
// saveMultiTier / loadMultiTier
//
// Persists the multi-tier index state to a directory.  Each component is
// written to a separate binary file for independent loading and versioning.
//
// File layout in dir/:
//   mt_srht.bin             SRHT diagonal vector (d_eff_ float32 entries).
//   mt_idmap.bin            id_to_external_ mapping (N uint32, optional).
//   mt_hnsw_upper.bin       HnswUpper hierarchy (optional).
//   mt_sq4u.bin             SQ4U global-scale 4-bit store (optional).
//   mt_meta.bin             5 × int32: [metric_code, d_eff, 0, meta_version, 0].
// ---------------------------------------------------------------------------
void ArcFlareIndex::saveMultiTier(const std::string& dir) const {
    std::shared_lock<std::shared_mutex> lock;
    if (graph_) lock = std::shared_lock<std::shared_mutex>(graph_->mutex());
    std::filesystem::create_directories(dir);
    if (!has_multi_tier_) {
        if (hasRawF32()) {
            ensureRawFp16();
            saveRawF32(dir);
            io::fsync_dir(dir);
        }
        return;
    }
    ensureRawFp16();
    {
        std::vector<float> diag;
        srht_->serialize(diag);
        io::AtomicOutFile out(dir + "/mt_srht.bin", "saveMultiTier(mt_srht.bin)", size_t{1} << 18);
        std::ofstream& f = out.stream();
        const uint32_t Dsz = static_cast<uint32_t>(diag.size());
        io::write_pod(f, Dsz);
        io::write_span(f, diag.data(), Dsz);
        out.commit();
    }
    if (!id_to_external_.empty()) {
        io::AtomicOutFile out(dir + "/mt_idmap.bin", "saveMultiTier(mt_idmap.bin)", size_t{1} << 18);
        std::ofstream& f = out.stream();
        const uint64_t n = static_cast<uint64_t>(id_to_external_.size());
        io::write_pod(f, n);
        io::write_span(f, id_to_external_.data(), n);
        out.commit();
    } else {
        io::remove_if_exists(dir + "/mt_idmap.bin");
    }
    saveHnswUpper(dir);
    saveSQ4U(dir);
    saveRawF32(dir);
    saveMedoidRouter(dir);
    saveRaBitQFS(dir);
    saveTagIndex(dir);
    {
        const std::string meta_path = dir + "/mt_meta.bin";
        io::AtomicOutFile out(meta_path, "saveMultiTier(mt_meta.bin)", 4096);
        constexpr int32_t meta_version = 5;
        int32_t metric_code = is_inner_product_ ? 2 : (is_angular_ ? 1 : 0);
        int32_t meta[5] = {metric_code, d_eff_, 0, meta_version, 0};
        io::write_span(out.stream(), meta, 5);
        out.commit();
    }
    io::fsync_dir(dir);
}

void ArcFlareIndex::loadMultiTier(const std::string& dir, bool lazy_rpq_store) {
    ++struct_epoch_;
    const bool defer_sign_mag = lazy_rpq_store && std::filesystem::exists(dir + "/mt_hnsw_upper.bin");
    {
        std::string meta_path = dir + "/mt_meta.bin";
        FILE* f = fopen(meta_path.c_str(), "rb");
        if (f) {
            int32_t meta[5] = {0, 0, 0, 5, 0};
            size_t got = fread(meta, sizeof(int32_t), 5, f);
            if (got >= 4) {
                is_angular_ = (meta[0] == 1);
                is_inner_product_ = (meta[0] == 2);
                d_eff_ = meta[1];
            }
            fclose(f);
        }
        if (d_eff_ <= 0) d_eff_ = prop_.dimension;
        if (d_eff_ < prop_.dimension || d_eff_ > (1 << 20))
            throw std::runtime_error("ArcFlareIndex::loadMultiTier: invalid d_eff");
    }
    {
        std::ifstream f(dir + "/mt_srht.bin", std::ios::binary);
        uint32_t Dsz = 0;
        if (!f.read(reinterpret_cast<char*>(&Dsz), sizeof(Dsz)) || !SRHT::isValidDim(static_cast<int>(Dsz)) ||
            Dsz != static_cast<uint32_t>(dEff()))
            throw std::runtime_error("ArcFlareIndex::loadMultiTier: invalid mt_srht.bin header");
        std::vector<float> diag(Dsz);
        if (!f.read(reinterpret_cast<char*>(diag.data()), static_cast<std::streamsize>(Dsz * sizeof(float))))
            throw std::runtime_error("ArcFlareIndex::loadMultiTier: truncated mt_srht.bin");
        srht_ = std::make_unique<SRHT>((int)Dsz, 0);
        srht_->deserialize(diag);
    }
    hnsw_upper_.clear();
    upper_sq4u_once_ = std::make_unique<std::once_flag>();
    freeVecMem(upper_sq4u_codes_);
    upper_pdsq8_once_ = std::make_unique<std::once_flag>();
    freeVecMem(upper_pdsq8_codes_);
    clearSQ4U();

    auto load_idmap = [&]() {
        io::BufferedIn bio(dir + "/mt_idmap.bin", std::ios::binary, 1u << 18);
        std::ifstream& f = bio.stream;
        if (f) {
            uint64_t n = 0;
            f.read(reinterpret_cast<char*>(&n), sizeof(n));
            if (f && n > 0 && (graph_->size() == 0 || n == static_cast<uint64_t>(graph_->size())) &&
                n <= id_to_external_.max_size()) {
                id_to_external_.resize(static_cast<size_t>(n));
                f.read(reinterpret_cast<char*>(id_to_external_.data()),
                       static_cast<std::streamsize>(n * sizeof(uint32_t)));
                if (!f) id_to_external_.clear();
            }
        }
        next_external_id_ = static_cast<uint32_t>(graph_->size());
        for (uint32_t ext_id : id_to_external_) {
            if (ext_id != UINT32_MAX && ext_id >= next_external_id_) next_external_id_ = ext_id + 1u;
        }
        if (ext_to_internal_mtx_) {
            std::lock_guard<std::mutex> g(*ext_to_internal_mtx_);
            ext_to_internal_.clear();
        }
    };
    auto load_hnsw_upper = [&]() {
        io::BufferedIn bio(dir + "/mt_hnsw_upper.bin", std::ios::binary, 1u << 18);
        std::ifstream& f = bio.stream;
        if (f && !HnswUpper::read(f, (uint64_t)graph_->size(), hnsw_upper_)) {
            hnsw_upper_.clear();
            fprintf(stderr, "[loadMultiTier] mt_hnsw_upper.bin invalid or N mismatch — ignored (hnsw_seed falls back "
                            "to entry-point seeding)\n");
        }
    };
    auto load_sq4u = [&]() {
        const std::string path = dir + "/mt_sq4u.bin";
        io::BufferedIn bio(path, std::ios::binary, 1u << 18);
        std::ifstream& f = bio.stream;
        if (f) {
            auto bad = [&](const char* why) {
                clearSQ4U();
                fprintf(stderr, "[loadMultiTier] mt_sq4u.bin invalid (%s) — sq4u disabled\n", why);
            };
            uint32_t magic = 0, ver = 0, de = 0, st = 0;
            uint32_t layout_flags = 0, d_hi_u = 0, d_lo_u = 0;
            uint64_t n = 0, fp = 0, ph = 0;
            float step = 0.f, step_lo = 0.f;
            uint8_t hdr[kSq4uV6HashedHdr] = {};
            size_t hdr_len = kSq4uHashedHdr;
            f.read(reinterpret_cast<char*>(hdr), (std::streamsize)kSq4uHashedHdr);
            if (f) {
                std::memcpy(&magic, hdr, 4);
                std::memcpy(&ver, hdr + 4, 4);
                std::memcpy(&n, hdr + 8, 8);
                std::memcpy(&de, hdr + 16, 4);
                std::memcpy(&st, hdr + 20, 4);
                std::memcpy(&step, hdr + 24, 4);
                std::memcpy(&fp, hdr + 28, 8);
                if (ver == 6) {
                    f.read(reinterpret_cast<char*>(hdr + kSq4uHashedHdr),
                           (std::streamsize)(kSq4uV6HashedHdr - kSq4uHashedHdr));
                    hdr_len = kSq4uV6HashedHdr;
                    if (f) {
                        std::memcpy(&layout_flags, hdr + 36, 4);
                        std::memcpy(&d_hi_u, hdr + 40, 4);
                        std::memcpy(&d_lo_u, hdr + 44, 4);
                        std::memcpy(&step_lo, hdr + 48, 4);
                    }
                }
            }
            f.read(reinterpret_cast<char*>(&ph), 8);
            const bool v6_proj = (ver == 6) && ((layout_flags & 0x100u) != 0);
            const sq42u::Sq4uLayout v6_layout = static_cast<sq42u::Sq4uLayout>(layout_flags & 0xFFu);
            const bool has_proj = (ver == 5) || v6_proj;
            const sq42u::LayoutSpec v6_spec =
                sq42u::make_spec(v6_layout, static_cast<int>(d_hi_u), static_cast<int>(d_lo_u));
            const bool v6_valid =
                (ver == 6) && (v6_layout == sq42u::Sq4uLayout::Compact2b || v6_layout == sq42u::Sq4uLayout::Mixed42b) &&
                ((v6_layout == sq42u::Sq4uLayout::Compact2b && d_hi_u == 0 && d_lo_u >= 16) ||
                 (v6_layout == sq42u::Sq4uLayout::Mixed42b && d_hi_u >= 16 && d_lo_u >= 16)) &&
                static_cast<uint32_t>(v6_spec.udim()) == de && static_cast<uint32_t>(v6_spec.stride) == st &&
                (!v6_proj || static_cast<int>(de) <= prop_.dimension) && (v6_proj || static_cast<int>(de) == d_eff_) &&
                (step_lo > 0.f && std::isfinite(step_lo));
            if (!f)
                bad("short header");
            else if (magic != 0x55345153u || (ver != 4 && ver != 5 && ver != 6))
                bad("magic/version");
            else if (n != (uint64_t)graph_->size())
                bad("N mismatch");
            else if (ver == 4 && ((int)de != d_eff_ || (int)st != sq4u::stride_for(d_eff_)))
                bad("d_eff/stride mismatch");
            else if (ver == 5 && (de < 16 || (de & (de - 1)) != 0 || (int)de > prop_.dimension ||
                                  (int)st != sq4u::stride_for((int)de)))
                bad("pca_dim/stride mismatch");
            else if (ver == 6 && !v6_valid)
                bad("v6 layout/dims/stride mismatch");
            else if (!(step > 0.f) || !std::isfinite(step))
                bad("step");
            else if (fp != rawFingerprint())
                bad("raw fingerprint mismatch: built for a different node order/content");
            else {
                std::vector<float> lo((size_t)de);
                f.read(reinterpret_cast<char*>(lo.data()), (std::streamsize)(lo.size() * 4));
                std::vector<float, AlignedAlloc<float, 64>> proj;
                if (has_proj) {
                    proj.resize(static_cast<size_t>(de) * prop_.dimension);
                    if (f) f.read(reinterpret_cast<char*>(proj.data()), (std::streamsize)(proj.size() * 4));
                }
                std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> rec((size_t)n * st);
                if (f) f.read(reinterpret_cast<char*>(rec.data()), (std::streamsize)rec.size());
                if (!f)
                    bad("truncated");
                else if (f.peek() != std::ifstream::traits_type::eof())
                    bad("trailing bytes");
                else if (!std::all_of(lo.begin(), lo.end(), [](float v) { return std::isfinite(v); }))
                    bad("non-finite lo[]");
                else if (has_proj && !std::all_of(proj.begin(), proj.end(), [](float v) { return std::isfinite(v); }))
                    bad("non-finite proj_mat[]");
                else if (ph != sq4uFileHash(hdr, lo.data(), lo.size(), has_proj ? proj.data() : nullptr,
                                            has_proj ? proj.size() : 0, rec.data(), rec.size(), hdr_len))
                    bad("file hash mismatch: header/lo[]/records corrupted");
                else {
                    if (ver == 6) {
                        sq42u::Sq42uMeta meta;
                        meta.layout = v6_layout;
                        meta.d_hi = static_cast<int>(d_hi_u);
                        meta.d_lo = static_cast<int>(d_lo_u);
                        meta.step_hi = (meta.d_hi > 0) ? step : 0.f;
                        meta.step_lo = step_lo;
                        sq42u::compute_q10_weights(meta.step_hi, meta.step_lo, meta.d_hi, meta.d_lo, meta.w_hi_q10,
                                                   meta.w_lo_q10);
                        sq42u::append_meta_footer(lo, meta);
                    }
                    sq4u_lo_ = std::move(lo);
                    sq4u_proj_mat_ = std::move(proj);
                    resetSq4uProjI8();
                    has_sq4u_proj_ = has_proj;
                    sq4u_dim_ = (int)de;
                    sq4u_rec_ = std::move(rec);
                    sq4u_step_ = step;
                    sq4u_stride_ = (int)st;
                    has_sq4u_ = true;
                }
            }
        }
    };
    // Materialize raw_flat_ before any parallel sections call rawFingerprint().
    ensureRawFp16();
#ifdef _OPENMP
#pragma omp parallel sections if (omp_get_max_threads() >= 2 && !omp_in_parallel())
    {
#pragma omp section
        {
            load_idmap();
        }
#pragma omp section
        {
            load_hnsw_upper();
        }
#pragma omp section
        {
            load_sq4u();
        }
    }
#else
    load_idmap();
    load_hnsw_upper();
    load_sq4u();
#endif
    loadRawF32(dir);
    loadMedoidRouter(dir);
    loadRaBitQFS(dir);
    // loadTagIndex must run after load_sq4u() so hasSQ4U() / sq4u_rec_ are ready.
    loadTagIndex(dir);
    resetRawU8();
    if (defer_sign_mag) releaseSignMag();
    has_multi_tier_ = true;
}

} // namespace ArcFlare
