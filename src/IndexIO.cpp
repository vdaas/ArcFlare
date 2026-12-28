// src/IndexIO.cpp — Index binary serialization, multi-tier persistence, and integrity checksums.
#include "arcflare/Index.hpp"
#include "arcflare/Sq42u.hpp"
#include "IndexInternal.hpp"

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
#include <stdexcept>
#include <streambuf>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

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

static_assert(sizeof(std::streamsize) >= 8, "ArcFlare index I/O assumes 64-bit streamsize");

namespace {
// Streaming integrity hash over the file bytes (64-bit digest; not cryptographic: it detects
// corruption, not forgery). Same shape as SetIndex's Hash64 (state = ((state ^ w) * odd), then a
// xorshift; both steps are bijections, so a change in any single word always changes that lane's
// state), but over 16 interleaved 32-bit lanes with a 64-bit final fold. A single 64-bit chain is
// latency-bound (~6 cycles per word); 32-bit lanes also let the compiler use SIMD multiplies where
// available. That is what keeps the cost within a few percent of save/load time on large indexes
// (measured: docs/design-decisions.md#checksum-trailer-cost). Word i of the stream
// (little-endian) feeds lane i % 16; the lanes and the total byte count are folded at the end. A
// random multi-word corruption is missed with probability ~2^-32 (single-word changes: never).
struct StreamHash {
    static constexpr size_t kLanes = 16, kBlock = kLanes * 4;
    uint32_t lane[kLanes];
    unsigned char tail[kBlock];
    size_t ntail = 0;
    uint64_t total = 0;

    StreamHash() {
        for (size_t i = 0; i < kLanes; ++i) lane[i] = 0x9E3779B9u + static_cast<uint32_t>(i) * 0x85EBCA6Bu;
    }
    void block(const unsigned char* p) {
        uint32_t w[kLanes];
        std::memcpy(w, p, kBlock);
        for (size_t i = 0; i < kLanes; ++i) {
            const uint32_t h = (lane[i] ^ w[i]) * 0x85EBCA6Bu;
            lane[i] = h ^ (h >> 15);
        }
    }
    void update(const void* v, size_t len) {
        const unsigned char* p = static_cast<const unsigned char*>(v);
        total += len;
        if (ntail) {
            const size_t take = std::min(len, kBlock - ntail);
            std::memcpy(tail + ntail, p, take);
            ntail += take;
            p += take;
            len -= take;
            if (ntail < kBlock) return;
            block(tail);
            ntail = 0;
        }
#if defined(__AVX512F__)
        if (len >= kBlock) {
            __m512i acc = _mm512_loadu_si512(reinterpret_cast<const void*>(lane));
            const __m512i mult = _mm512_set1_epi32(static_cast<int>(0x85EBCA6Bu));
            for (; len >= kBlock; p += kBlock, len -= kBlock) {
                acc = _mm512_xor_si512(acc, _mm512_loadu_si512(reinterpret_cast<const void*>(p)));
                acc = _mm512_mullo_epi32(acc, mult);
                acc = _mm512_xor_si512(acc, _mm512_srli_epi32(acc, 15));
            }
            _mm512_storeu_si512(reinterpret_cast<void*>(lane), acc);
        }
#elif defined(__AVX2__)
        if (len >= kBlock) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lane));
            __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lane + 8));
            const __m256i mult = _mm256_set1_epi32(static_cast<int>(0x85EBCA6Bu));
            for (; len >= kBlock; p += kBlock, len -= kBlock) {
                v0 = _mm256_xor_si256(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
                v1 = _mm256_xor_si256(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)));
                v0 = _mm256_mullo_epi32(v0, mult);
                v1 = _mm256_mullo_epi32(v1, mult);
                v0 = _mm256_xor_si256(v0, _mm256_srli_epi32(v0, 15));
                v1 = _mm256_xor_si256(v1, _mm256_srli_epi32(v1, 15));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lane), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lane + 8), v1);
        }
#else
        if (len >= kBlock) {
            uint32_t l[kLanes];
            std::memcpy(l, lane, sizeof(l));
            for (; len >= kBlock; p += kBlock, len -= kBlock) {
                uint32_t w[kLanes];
                std::memcpy(w, p, kBlock);
                for (size_t i = 0; i < kLanes; ++i) {
                    const uint32_t h = (l[i] ^ w[i]) * 0x85EBCA6Bu;
                    l[i] = h ^ (h >> 15);
                }
            }
            std::memcpy(lane, l, sizeof(l));
        }
#endif
        if (len) {
            std::memcpy(tail, p, len);
            ntail = len;
        }
    }
    // Does not modify the running state; call once after the last update().
    uint64_t finish() const {
        StreamHash f = *this;
        if (f.ntail) {
            std::memset(f.tail + f.ntail, 0, kBlock - f.ntail);
            f.block(f.tail);
        }
        uint64_t s = 0x9E3779B97F4A7C15ull;
        auto fold = [&s](uint64_t w) {
            s = (s ^ w) * 0xFF51AFD7ED558CCDull;
            s ^= s >> 29;
        };
        for (size_t i = 0; i < kLanes; ++i) fold(f.lane[i]);
        fold(total);
        return s;
    }
};

// Hashing is done on 256 KiB pieces right after each piece is copied, while it is still in cache.
constexpr size_t kHashChunk = 256 * 1024;

// Pass-through streambufs that feed every byte read from / written to the file into a StreamHash, so
// SignQuantizer/SoAGraph (de)serialize can keep taking plain std::istream/ostream. No get/put area:
// position queries and seeks go straight to the file buffer, and only consumed bytes are hashed.
class HashingInBuf : public std::streambuf {
public:
    HashingInBuf(std::streambuf* src, StreamHash& h) : src_(src), h_(h) {}

protected:
    int_type underflow() override { return src_->sgetc(); }
    int_type uflow() override {
        const int_type c = src_->sbumpc();
        if (!traits_type::eq_int_type(c, traits_type::eof())) {
            const unsigned char b = static_cast<unsigned char>(c);
            h_.update(&b, 1);
        }
        return c;
    }
    std::streamsize xsgetn(char* dst, std::streamsize n) override {
        std::streamsize done = 0;
        while (done < n) {
            const std::streamsize want = std::min<std::streamsize>(n - done, static_cast<std::streamsize>(kHashChunk));
            const std::streamsize got = src_->sgetn(dst + done, want);
            if (got <= 0) break;
            h_.update(dst + done, static_cast<size_t>(got));
            done += got;
            if (got < want) break;
        }
        return done;
    }
    pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode m) override {
        return src_->pubseekoff(off, dir, m);
    }
    pos_type seekpos(pos_type pos, std::ios_base::openmode m) override { return src_->pubseekpos(pos, m); }

private:
    std::streambuf* src_;
    StreamHash& h_;
};

class HashingOutBuf : public std::streambuf {
public:
    HashingOutBuf(std::streambuf* dst, StreamHash& h) : dst_(dst), h_(h) {}

protected:
    int_type overflow(int_type c) override {
        if (traits_type::eq_int_type(c, traits_type::eof())) return traits_type::not_eof(c);
        const unsigned char b = static_cast<unsigned char>(c);
        h_.update(&b, 1);
        return dst_->sputc(traits_type::to_char_type(c));
    }
    std::streamsize xsputn(const char* src, std::streamsize n) override {
        std::streamsize done = 0;
        while (done < n) {
            const std::streamsize piece = std::min<std::streamsize>(n - done, static_cast<std::streamsize>(kHashChunk));
            h_.update(src + done, static_cast<size_t>(piece));
            const std::streamsize put = dst_->sputn(src + done, piece);
            done += put;
            if (put < piece) break;
        }
        return done;
    }
    int sync() override { return dst_->pubsync(); }

private:
    std::streambuf* dst_;
    StreamHash& h_;
};
} // namespace

void ArcFlareIndex::save(const std::string& path) const {
    ensureRawFp16();
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("ArcFlareIndex::save: cannot open " + path);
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
    file.flush();
    if (!os || !file) throw std::runtime_error("ArcFlareIndex::save: write error on " + path);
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
            const std::streamsize excess = static_cast<std::streamsize>(stored_size - sizeof(prop));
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
    std::vector<uint16_t, AlignedAlloc<uint16_t, 64>> raw_flat(n_elems);
    if (!io::read_span(is, raw_flat.data(), n_elems))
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
    io::BufferedOut bio(path, std::ios::binary, 1 << 18);
    std::ofstream& f = bio.stream;
    if (!f) throw std::runtime_error("saveHnswUpper: cannot write " + path);
    hnsw_upper_.write(f, (uint64_t)graph_->size());
    f.flush();
    if (!f) throw std::runtime_error("saveHnswUpper: write error on " + path);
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
        io::BufferedOut bio(dir + "/mt_sq4u.bin", std::ios::binary, 1 << 18);
        std::ofstream& f = bio.stream;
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
        f.flush();
        if (!f) throw std::runtime_error("saveSQ4U: cannot write " + dir + "/mt_sq4u.bin");
    }
}

// ---------------------------------------------------------------------------
// saveMultiTier / loadMultiTier
//
// Persists the multi-tier index state to a directory.  Each component is
// written to a separate binary file for independent loading and versioning.
//
// File layout in dir/:
//   mt_cids.bin             Per-node KMeans centroid IDs (uint32).
//   mt_srht.bin             SRHT diagonal vector (d_eff_ float32 entries).
//   mt_kmeans.bin           K×Dim float32 cluster centroids.
//   mt_routing_pq_codebook.bin  RoutingPQ codebook: M_rpq×16×D_sub float32.
//   mt_routing_pq_codes.bin     Per-node RoutingPQ codes (M_rpq uint8) + norm_sq.
//   mt_routing_pq_store.bin     SoAGraph contiguous per-node neighbour-code store.
//   mt_idmap.bin            id_to_external_ mapping (N uint32, optional).
//   mt_sq4u.bin             SQ4U global-scale 4-bit store (optional).
//   mt_meta.bin             5 × int32: [metric_code, d_eff, 0, meta_version, routing_pq_m].
// ---------------------------------------------------------------------------
void ArcFlareIndex::saveMultiTier(const std::string& dir) const {
    if (!has_multi_tier_) return;
    ensureRpqLoaded();
    ensureRawFp16();
    if (graph_ && graph_->hasCids()) {
        graph_->saveCids(dir + "/mt_cids.bin");
    } else {
        io::remove_if_exists(dir + "/mt_cids.bin");
    }
    auto check_out = [&](std::ofstream& os, const char* fname) {
        os.flush();
        if (!os) throw std::runtime_error(std::string("saveMultiTier: write error on ") + dir + "/" + fname);
    };
    {
        std::vector<float> diag;
        srht_->serialize(diag);
        std::ofstream f(dir + "/mt_srht.bin", std::ios::binary);
        if (!f) throw std::runtime_error("saveMultiTier: cannot write mt_srht.bin to " + dir);
        const uint32_t Dsz = static_cast<uint32_t>(diag.size());
        io::write_pod(f, Dsz);
        io::write_span(f, diag.data(), Dsz);
        check_out(f, "mt_srht.bin");
    }
    if (kmeans_) {
        std::ofstream f(dir + "/mt_kmeans.bin", std::ios::binary);
        if (!f) throw std::runtime_error("saveMultiTier: cannot write mt_kmeans.bin to " + dir);
        const uint32_t K = kmeans_->num_clusters();
        const uint32_t Dim = static_cast<uint32_t>(kmeans_->dim());
        io::write_pod(f, K);
        io::write_pod(f, Dim);
        const auto& c = kmeans_->centroids_data();
        io::write_span(f, c.data(), c.size());
        check_out(f, "mt_kmeans.bin");
    } else {
        io::remove_if_exists(dir + "/mt_kmeans.bin");
    }
    const bool save_routing_pq = has_routing_pq_ && !routing_pq_codes_.empty() && !routing_pq_codebook_.empty();
    if (save_routing_pq) {
        {
            io::BufferedOut bio(dir + "/mt_routing_pq_codebook.bin", std::ios::binary, 256u << 10);
            if (!bio) throw std::runtime_error("saveMultiTier: cannot write mt_routing_pq_codebook.bin to " + dir);
            io::write_span(bio.stream, routing_pq_codebook_.data(), routing_pq_codebook_.size());
            check_out(bio.stream, "mt_routing_pq_codebook.bin");
        }
        {
            io::BufferedOut bio(dir + "/mt_routing_pq_codes.bin", std::ios::binary, 256u << 10);
            if (!bio) throw std::runtime_error("saveMultiTier: cannot write mt_routing_pq_codes.bin to " + dir);
            const uint64_t n = static_cast<uint64_t>(routing_pq_norm_sq_.size());
            io::write_pod(bio.stream, n);
            io::write_span(bio.stream, routing_pq_codes_.data(), routing_pq_codes_.size());
            io::write_span(bio.stream, routing_pq_norm_sq_.data(), routing_pq_norm_sq_.size());
            check_out(bio.stream, "mt_routing_pq_codes.bin");
        }
        if (graph_) graph_->saveRoutingPQ(dir + "/mt_routing_pq_store.bin");
    } else {
        io::remove_if_exists(dir + "/mt_routing_pq_codebook.bin");
        io::remove_if_exists(dir + "/mt_routing_pq_codes.bin");
        io::remove_if_exists(dir + "/mt_routing_pq_store.bin");
    }
    if (!bapq_perm_.empty()) {
        std::ofstream f(dir + "/bapq_perm.bin", std::ios::binary);
        if (!f) throw std::runtime_error("saveMultiTier: cannot write bapq_perm.bin to " + dir);
        const uint32_t n = static_cast<uint32_t>(bapq_perm_.size());
        io::write_pod(f, n);
        io::write_span(f, bapq_perm_.data(), n);
        check_out(f, "bapq_perm.bin");
    } else {
        io::remove_if_exists(dir + "/bapq_perm.bin");
    }
    if (!saq_rots_.empty() && routing_pq_m_ > 0) {
        io::BufferedOut bio(dir + "/saq_rots.bin", std::ios::binary, 256u << 10);
        if (!bio) throw std::runtime_error("saveMultiTier: cannot write saq_rots.bin to " + dir);
        const uint32_t m = static_cast<uint32_t>(routing_pq_m_);
        const uint32_t dsub = static_cast<uint32_t>(routingPQDSub());
        io::write_pod(bio.stream, m);
        io::write_pod(bio.stream, dsub);
        io::write_span(bio.stream, saq_rots_.data(), saq_rots_.size());
        check_out(bio.stream, "saq_rots.bin");
    } else {
        io::remove_if_exists(dir + "/saq_rots.bin");
    }
    if (rpq_raw_space_) {
        std::ofstream f(dir + "/mt_rpq_meta.bin", std::ios::binary);
        if (!f) throw std::runtime_error("saveMultiTier: cannot write mt_rpq_meta.bin to " + dir);
        const uint32_t hdr[4] = {0x314D5052u /*RPQM1*/, 1u, (uint32_t)routingPQDSub(), (uint32_t)routingPQM()};
        io::write_span(f, hdr, 4);
        check_out(f, "mt_rpq_meta.bin");
    } else {
        io::remove_if_exists(dir + "/mt_rpq_meta.bin");
    }
    if (rpq_residual_ && !rpq_raw_centroids_.empty() && kmeans_ && kmeans_->num_clusters() > 0) {
        const uint32_t K_res = kmeans_->num_clusters();
        const uint32_t rpq_dim = static_cast<uint32_t>(routingPQM() * routingPQDSub());
        if (rpq_dim > 0 && rpq_raw_centroids_.size() == static_cast<size_t>(K_res) * rpq_dim) {
            io::BufferedOut bio(dir + "/mt_rpq_res.bin", std::ios::binary, 256u << 10);
            if (!bio) throw std::runtime_error("saveMultiTier: cannot write mt_rpq_res.bin to " + dir);
            const uint32_t hdr[3] = {0x31525052u /*RPR1*/, K_res, rpq_dim};
            io::write_span(bio.stream, hdr, 3);
            io::write_span(bio.stream, rpq_raw_centroids_.data(), rpq_raw_centroids_.size());
            check_out(bio.stream, "mt_rpq_res.bin");
        }
    } else {
        io::remove_if_exists(dir + "/mt_rpq_res.bin");
    }
    if (!id_to_external_.empty()) {
        io::BufferedOut bio(dir + "/mt_idmap.bin", std::ios::binary, 256u << 10);
        if (!bio) throw std::runtime_error("saveMultiTier: cannot write mt_idmap.bin to " + dir);
        const uint64_t n = static_cast<uint64_t>(id_to_external_.size());
        io::write_pod(bio.stream, n);
        io::write_span(bio.stream, id_to_external_.data(), n);
        check_out(bio.stream, "mt_idmap.bin");
    } else {
        io::remove_if_exists(dir + "/mt_idmap.bin");
    }
    saveHnswUpper(dir);
    saveSQ4U(dir);
    {
        std::string meta_path = dir + "/mt_meta.bin";
        FILE* f = fopen(meta_path.c_str(), "wb");
        if (!f) throw std::runtime_error("saveMultiTier: cannot write mt_meta.bin to " + dir);
        const int32_t gm = routing_pq_m_;
        int32_t meta_version = save_routing_pq ? 4 : (kmeans_ ? 1 : 5);
        int32_t metric_code = is_inner_product_ ? 2 : (is_angular_ ? 1 : 0);
        int32_t meta[5] = {metric_code, d_eff_, 0, meta_version, gm};
        const bool ok = fwrite(meta, sizeof(meta), 1, f) == 1;
        if (fclose(f) != 0 || !ok) throw std::runtime_error("saveMultiTier: write error on " + meta_path);
    }
}

void ArcFlareIndex::loadMultiTier(const std::string& dir, bool lazy_rpq_store) {
    ++struct_epoch_;
    mt_dir_ = dir;
    rpq_deferred_ = false;
    rpq_deferred_m_ = 0;
    rpq_load_once_ = std::make_unique<std::once_flag>();
    const bool defer_rpq = lazy_rpq_store && std::filesystem::exists(dir + "/mt_hnsw_upper.bin");
    if (!defer_rpq && std::filesystem::exists(dir + "/mt_cids.bin")) graph_->loadCids(dir + "/mt_cids.bin");
    int32_t meta_version = 1;
    routing_pq_m_ = 0;
    {
        std::string meta_path = dir + "/mt_meta.bin";
        FILE* f = fopen(meta_path.c_str(), "rb");
        if (f) {
            int32_t meta[5] = {0, 0, 0, 1, 0};
            size_t got = fread(meta, sizeof(int32_t), 5, f);
            if (got >= 4) {
                is_angular_ = (meta[0] == 1);
                is_inner_product_ = (meta[0] == 2);
                d_eff_ = meta[1];
                meta_version = meta[3];
                if (got >= 5 && meta_version >= 4 && meta[4] > 0) routing_pq_m_ = meta[4];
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
    if (meta_version == 5 && !std::filesystem::exists(dir + "/mt_kmeans.bin")) {
        kmeans_.reset();
    } else {
        std::ifstream f(dir + "/mt_kmeans.bin", std::ios::binary);
        uint32_t K = 0, Dim = 0;
        f.read(reinterpret_cast<char*>(&K), sizeof(K));
        f.read(reinterpret_cast<char*>(&Dim), sizeof(Dim));
        if (!f || K == 0 || Dim != static_cast<uint32_t>(dEff()) || K > (1u << 24))
            throw std::runtime_error("ArcFlareIndex::loadMultiTier: invalid mt_kmeans.bin header");
        const std::streamoff pos0 = f.tellg();
        f.seekg(0, std::ios::end);
        const std::streamoff pos_end = f.tellg();
        const uint64_t need_bytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(Dim) * sizeof(float);
        if (pos0 < 0 || pos_end < pos0 || static_cast<uint64_t>(pos_end - pos0) < need_bytes)
            throw std::runtime_error("ArcFlareIndex::loadMultiTier: truncated mt_kmeans.bin");
        f.seekg(pos0);
        kmeans_ = std::make_unique<KMeansCentering>(K, (int)Dim, 0);
        std::vector<float> c(static_cast<size_t>(K) * Dim);
        if (!f.read(reinterpret_cast<char*>(c.data()), static_cast<std::streamsize>(c.size() * sizeof(float))))
            throw std::runtime_error("ArcFlareIndex::loadMultiTier: truncated mt_kmeans.bin");
        kmeans_->set_centroids(std::move(c));
    }
    rpq_raw_space_ = false;
    rpq_residual_ = false;
    rpq_raw_centroids_.clear();
    clearRpqRawCentroidCaches();
    routing_pq_d_sub_ = 0;
    {
        std::ifstream fr(dir + "/mt_rpq_meta.bin", std::ios::binary);
        if (fr) {
            uint32_t hdr[4] = {0, 0, 0, 0};
            fr.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
            if (fr && hdr[0] == 0x314D5052u && hdr[2] > 0 && hdr[2] <= 65536u && hdr[3] > 0 && hdr[3] <= 4096u) {
                rpq_raw_space_ = (hdr[1] != 0);
                routing_pq_d_sub_ = static_cast<int>(hdr[2]);
                routing_pq_m_ = static_cast<int>(hdr[3]);
            }
        }
    }
    const int inferred_rpq_m = routing_pq_m_ > 0 ? routing_pq_m_ : (meta_version >= 3 ? std::max(1, dEff() / 8) : 0);
    const int inferred_rpq_dsub =
        routing_pq_d_sub_ > 0 ? routing_pq_d_sub_ : (inferred_rpq_m > 0 ? std::max(1, dEff() / inferred_rpq_m) : 8);
    {
        std::ifstream fr(dir + "/mt_rpq_res.bin", std::ios::binary);
        if (fr) {
            uint32_t hdr[3] = {0, 0, 0};
            fr.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
            const uint64_t expected_dim64 =
                (inferred_rpq_m > 0 && inferred_rpq_dsub > 0)
                    ? static_cast<uint64_t>(inferred_rpq_m) * static_cast<uint64_t>(inferred_rpq_dsub)
                    : 0ULL;
            const uint32_t expected_dim =
                (expected_dim64 > 0 && expected_dim64 <= UINT32_MAX) ? static_cast<uint32_t>(expected_dim64) : 0u;
            if (fr && hdr[0] == 0x31525052u && kmeans_ && hdr[1] > 0 && hdr[1] == kmeans_->num_clusters() &&
                expected_dim > 0 && hdr[2] == expected_dim &&
                static_cast<size_t>(hdr[1]) <= rpq_raw_centroids_.max_size() / static_cast<size_t>(hdr[2])) {
                std::vector<float> cbuf(static_cast<size_t>(hdr[1]) * hdr[2]);
                fr.read(reinterpret_cast<char*>(cbuf.data()),
                        static_cast<std::streamsize>(cbuf.size() * sizeof(float)));
                if (fr) {
                    rpq_raw_centroids_ = std::move(cbuf);
                    rpq_residual_ = true;
                }
            }
        }
    }
    has_routing_pq_ = false;
    const bool rpq_dims_ok =
        inferred_rpq_m > 0 && inferred_rpq_dsub > 0 &&
        static_cast<uint64_t>(inferred_rpq_m) * static_cast<uint64_t>(inferred_rpq_dsub) <= UINT32_MAX &&
        (rpq_raw_space_ || static_cast<uint64_t>(inferred_rpq_m) * static_cast<uint64_t>(inferred_rpq_dsub) <=
                               static_cast<uint64_t>(dEff()));
    if (meta_version >= 3 && rpq_dims_ok &&
        static_cast<size_t>(inferred_rpq_m) <=
            routing_pq_codebook_.max_size() /
                (static_cast<size_t>(ROUTING_PQ_K) * static_cast<size_t>(inferred_rpq_dsub))) {
        const int M_cb = inferred_rpq_m;
        const int D_sub = inferred_rpq_dsub;
        std::ifstream fc(dir + "/mt_routing_pq_codebook.bin", std::ios::binary);
        std::error_code cb_ec;
        const uintmax_t cb_bytes = std::filesystem::file_size(dir + "/mt_routing_pq_codebook.bin", cb_ec);
        const uint64_t cb_need = static_cast<uint64_t>(M_cb) * ROUTING_PQ_K * D_sub * sizeof(float);
        if (fc && !cb_ec && cb_bytes >= cb_need) {
            routing_pq_codebook_.resize(static_cast<size_t>(M_cb) * ROUTING_PQ_K * D_sub);
            fc.read(reinterpret_cast<char*>(routing_pq_codebook_.data()), routing_pq_codebook_.size() * sizeof(float));
            const bool cb_ok = static_cast<bool>(fc);
            if (!cb_ok) routing_pq_codebook_.clear();
            routing_pq_codebook_T_.resize(routing_pq_codebook_.size());
            if (cb_ok) {
                build_routing_pq_codebook_T(routing_pq_codebook_.data(), M_cb, ROUTING_PQ_K, D_sub,
                                            routing_pq_codebook_T_.data());
            }
            if (defer_rpq) {
                rpq_deferred_ = true;
                rpq_deferred_m_ = M_cb;
                if (routing_pq_m_ == 0) routing_pq_m_ = M_cb;
            } else {
                loadRpqCodesAndStore(dir, M_cb, cb_ok);
            }
        }
    }
    {
        std::ifstream f(dir + "/bapq_perm.bin", std::ios::binary);
        if (f) {
            uint32_t n = 0;
            f.read(reinterpret_cast<char*>(&n), sizeof(n));
            const int d_exp = dEff();
            if (f && d_exp > 0 && n == static_cast<uint32_t>(d_exp)) {
                bapq_perm_.resize(n);
                f.read(reinterpret_cast<char*>(bapq_perm_.data()), static_cast<std::streamsize>(n * sizeof(int)));
                bool perm_ok = static_cast<bool>(f);
                for (size_t i = 0; perm_ok && i < bapq_perm_.size(); ++i) {
                    if (bapq_perm_[i] < 0 || bapq_perm_[i] >= d_exp) perm_ok = false;
                }
                if (!perm_ok) bapq_perm_.clear();
            }
        }
    }
    saq_rots_.clear();
    {
        std::ifstream f(dir + "/saq_rots.bin", std::ios::binary);
        if (f) {
            uint32_t m = 0, dsub = 0;
            f.read(reinterpret_cast<char*>(&m), sizeof(uint32_t));
            f.read(reinterpret_cast<char*>(&dsub), sizeof(uint32_t));
            if (f && m > 0 && dsub > 0) {
                const uint32_t exp_m = (uint32_t)routing_pq_m_;
                const uint32_t exp_dsub = routing_pq_m_ > 0 ? (uint32_t)routingPQDSub() : 0u;
                if (m != exp_m || dsub != exp_dsub ||
                    static_cast<uint64_t>(m) * static_cast<uint64_t>(dsub) > static_cast<uint64_t>(dEff()) ||
                    static_cast<size_t>(m) >
                        saq_rots_.max_size() / (static_cast<size_t>(dsub) * static_cast<size_t>(dsub))) {
                    fprintf(stderr,
                            "[loadMultiTier] SAQ: saq_rots.bin mismatch "
                            "(file m=%u dsub=%u, index m=%u dsub=%u) — skipping SAQ\n",
                            m, dsub, exp_m, exp_dsub);
                } else {
                    saq_rots_.resize((size_t)m * dsub * dsub);
                    f.read(reinterpret_cast<char*>(saq_rots_.data()), saq_rots_.size() * sizeof(float));
                    if (!f) saq_rots_.clear();
                }
            }
        }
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
                            "to legacy seeding)\n");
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
    resetRawU8();
    if (defer_rpq) releaseSignMag();
    has_multi_tier_ = true;
}

__attribute__((noinline, cold)) bool ArcFlareIndex::loadRpqCodesAndStore(const std::string& dir, int M_cb, bool cb_ok) {
    bool codes_ok = false;
    if (M_cb > 0 && cb_ok) {
        io::BufferedIn bio(dir + "/mt_routing_pq_codes.bin", std::ios::binary, 1u << 18);
        std::ifstream& fx = bio.stream;
        if (fx) {
            uint64_t n = 0;
            fx.read(reinterpret_cast<char*>(&n), sizeof(n));
            const bool n_ok = fx && n > 0 && (graph_->size() == 0 || n == static_cast<uint64_t>(graph_->size())) &&
                              n <= routing_pq_codes_.max_size() / static_cast<size_t>(M_cb) &&
                              n <= routing_pq_norm_sq_.max_size();
            if (n_ok) {
                routing_pq_codes_.resize(static_cast<size_t>(n) * M_cb);
                routing_pq_norm_sq_.resize(static_cast<size_t>(n));
                fx.read(reinterpret_cast<char*>(routing_pq_codes_.data()),
                        static_cast<std::streamsize>(routing_pq_codes_.size() * sizeof(uint8_t)));
                fx.read(reinterpret_cast<char*>(routing_pq_norm_sq_.data()),
                        static_cast<std::streamsize>(routing_pq_norm_sq_.size() * sizeof(float)));
                codes_ok = static_cast<bool>(fx);
                if (codes_ok) {
                    uint8_t bad = 0;
                    const uint8_t* cp = routing_pq_codes_.data();
                    const size_t ncodes = routing_pq_codes_.size();
                    for (size_t ci = 0; ci < ncodes; ++ci) bad |= static_cast<uint8_t>(cp[ci] >= ROUTING_PQ_K);
                    if (bad) codes_ok = false;
                }
                if (!codes_ok) {
                    freeVecMem(routing_pq_codes_);
                    freeVecMem(routing_pq_norm_sq_);
                }
            }
        }
    }
    const std::string store_path = dir + "/mt_routing_pq_store.bin";
    bool store_ok = graph_->loadRoutingPQ(store_path);
    if (store_ok && graph_->rpqM() != M_cb) store_ok = false;
    std::error_code store_ec;
    if (!store_ok && cb_ok && codes_ok && graph_->size() > 0 && std::filesystem::exists(store_path, store_ec)) {
        graph_->buildRoutingPQ(M_cb, routing_pq_codes_.data(), routing_pq_norm_sq_.data());
        store_ok = graph_->hasRoutingPQ();
        fprintf(stderr, "[loadMultiTier] RoutingPQ store stale or invalid (%s); rebuilt from codes\n",
                store_path.c_str());
    }
    has_routing_pq_ = cb_ok && codes_ok && store_ok && !routing_pq_codes_.empty();
    if (!has_routing_pq_) {
        freeVecMem(routing_pq_codes_);
        freeVecMem(routing_pq_norm_sq_);
        freeVecMem(routing_pq_codebook_);
        freeVecMem(routing_pq_codebook_T_);
    } else if (routing_pq_m_ == 0) {
        routing_pq_m_ = M_cb;
    }
    return has_routing_pq_;
}

__attribute__((noinline, cold)) void ArcFlareIndex::loadRpqDeferred() const {
    if (!rpq_deferred_ || mt_dir_.empty()) return;
    if (!rpq_load_once_) rpq_load_once_ = std::make_unique<std::once_flag>();
    std::call_once(*rpq_load_once_, [this]() {
        auto* self = const_cast<ArcFlareIndex*>(this);
        if (!rpq_deferred_ || mt_dir_.empty()) return;
        const std::string& dir = mt_dir_;
        if (self->graph_ && !self->graph_->hasCids() && std::filesystem::exists(dir + "/mt_cids.bin")) {
            self->graph_->loadCids(dir + "/mt_cids.bin");
        }
        self->loadRpqCodesAndStore(dir, rpq_deferred_m_, !routing_pq_codebook_.empty());
        rpq_deferred_ = false;
    });
}

} // namespace ArcFlare
