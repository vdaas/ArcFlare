// src/StreamHashInternal.hpp
// Shared SIMD-accelerated streaming 64-bit integrity hash and pass-through streambufs.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <streambuf>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace ArcFlare::detail {

// Streaming integrity hash over file bytes (64-bit digest; corruption detector, not cryptographic).
// 16 interleaved 32-bit lanes with a 64-bit final fold so AVX-512/AVX2 can multiply in parallel.
struct StreamHash {
    static constexpr size_t kLanes = 16, kBlock = kLanes * 4;
    uint32_t lane[kLanes];
    unsigned char tail[kBlock];
    size_t ntail = 0;
    uint64_t total = 0;

    StreamHash() noexcept {
        for (size_t i = 0; i < kLanes; ++i) lane[i] = 0x9E3779B9u + static_cast<uint32_t>(i) * 0x85EBCA6Bu;
    }
    void block(const unsigned char* p) noexcept {
        uint32_t w[kLanes];
        std::memcpy(w, p, kBlock);
        for (size_t i = 0; i < kLanes; ++i) {
            const uint32_t h = (lane[i] ^ w[i]) * 0x85EBCA6Bu;
            lane[i] = h ^ (h >> 15);
        }
    }
    void update(const void* v, size_t len) noexcept {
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
    uint64_t finish() const noexcept {
        StreamHash f = *this;
        if (f.ntail) {
            std::memset(f.tail + f.ntail, 0, kBlock - f.ntail);
            f.block(f.tail);
        }
        uint64_t s = 0x9E3779B97F4A7C15ull;
        auto fold = [&s](uint64_t w) noexcept {
            s = (s ^ w) * 0xFF51AFD7ED558CCDull;
            s ^= s >> 29;
        };
        for (size_t i = 0; i < kLanes; ++i) fold(f.lane[i]);
        fold(total);
        return s;
    }
};

inline constexpr size_t kHashChunk = 256 * 1024;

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

} // namespace ArcFlare::detail
