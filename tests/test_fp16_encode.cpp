// float_to_fp16 must be bit-identical to hardware F16C _cvtss_sh(RNE) for every float32 input:
// round-to-nearest-even, subnormal outputs, overflow to +-inf (>= 65520), NaN kept as quiet NaN.
//
// ctest runs edge classes + all fp16 rounding boundaries + a strided sweep of the 2^32 space.
// Full exhaustive run (all 2^32 inputs, ~tens of seconds):  AF_FP16_EXHAUSTIVE=1 ./test_fp16_encode
#include <arcflare/VectorRecord.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <bit>

#if defined(__F16C__)
#include <immintrin.h>

namespace {

uint16_t hw(float f) {
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

struct Stat {
    uint64_t checked = 0, bad = 0;
};

template <class Fn> void check(Fn fn, const char* name, uint32_t u, Stat& st) {
    const float f = std::bit_cast<float>(u);
    const uint16_t got = fn(f), want = hw(f);
    ++st.checked;
    if (got != want) {
        if (++st.bad <= 8)
            fprintf(stderr, "  [%s] f=0x%08x (%a): got 0x%04x want 0x%04x\n", name, u, (double)f, got, want);
    }
}

// Every edge class + the neighbourhood (+-4 ulp32) of every fp16 value and every midpoint between
// adjacent fp16 values (the RNE decision points), both signs.
template <class Fn> Stat run_structured(Fn fn, const char* name) {
    Stat st;
    auto around = [&](uint32_t c) {
        for (int d = -4; d <= 4; ++d) {
            const uint32_t u = c + (uint32_t)d;
            check(fn, name, u, st);
            check(fn, name, u ^ 0x80000000u, st);
        }
    };
    for (uint32_t h = 0; h < 0x7C00u; ++h) {
        const uint32_t a = std::bit_cast<uint32_t>(_cvtsh_ss((unsigned short)h));
        const uint32_t b = std::bit_cast<uint32_t>(_cvtsh_ss((unsigned short)(h + 1)));
        around(a);
        if (h != 0)
            around(a + (b - a) / 2); // exact midpoint (tie) for h >= 1
        else
            around(0x33000000u); // 2^-25: tie between 0 and 2^-24
    }
    // Named values from the bug report / spec.
    const float named[] = {0.4998809f,     std::nextafterf(2.0f, 0.0f),
                           65504.0f,       65519.0f,
                           65519.996f,     65520.0f,
                           65536.0f,       32768.0f,
                           1e30f,          6.1035156e-05f,
                           5.9604645e-08f, 2.9802322e-08f,
                           0.0f,           -0.0f};
    for (float v : named) around(std::bit_cast<uint32_t>(v));
    // inf, NaN classes: payload in high/low mantissa bits, signalling vs quiet, both signs.
    for (uint32_t sign : {0u, 0x80000000u}) {
        check(fn, name, sign | 0x7F800000u, st);
        for (uint32_t p :
             {1u, 2u, 0x1FFFu, 0x2000u, 0x3FFFFFu, 0x400000u, 0x400001u, 0x7FE000u, 0x7FFFFFu, 0x555555u, 0x2AAAAAu})
            check(fn, name, sign | 0x7F800000u | p, st);
    }
    return st;
}

template <class Fn> Stat run_strided(Fn fn, const char* name) {
    Stat st;
    for (uint64_t u = 0; u < (1ull << 32); u += 4099) check(fn, name, (uint32_t)u, st);
    return st;
}

template <class Fn> Stat run_exhaustive(Fn fn, const char* name) {
    Stat st;
    for (uint64_t u = 0; u < (1ull << 32); ++u) check(fn, name, (uint32_t)u, st);
    return st;
}

int report(const char* what, const Stat& s) {
    fprintf(stderr, "%-34s checked=%llu mismatches=%llu\n", what, (unsigned long long)s.checked,
            (unsigned long long)s.bad);
    return s.bad ? 1 : 0;
}

} // namespace

int main() {
    int fail = 0;
    const auto prod = [](float f) { return ArcFlare::float_to_fp16(f); };
    fail |= report("float_to_fp16 structured", run_structured(prod, "float_to_fp16"));
    fail |= report("float_to_fp16 strided 4099", run_strided(prod, "float_to_fp16"));
    // Portable fallback, compiled and checked even when F16C is available.
    const auto scal = [](float f) { return ArcFlare::float_to_fp16_scalar(f); };
    fail |= report("float_to_fp16_scalar structured", run_structured(scal, "scalar"));
    fail |= report("float_to_fp16_scalar strided 4099", run_strided(scal, "scalar"));
    const char* ex = std::getenv("AF_FP16_EXHAUSTIVE");
    if (ex && ex[0] == '1') fail |= report("float_to_fp16 EXHAUSTIVE 2^32", run_exhaustive(prod, "float_to_fp16"));
    if (ex && ex[0] == '1') fail |= report("scalar EXHAUSTIVE 2^32", run_exhaustive(scal, "scalar"));
    fprintf(stderr, fail ? "FAILED\n" : "OK\n");
    return fail;
}

#else
int main() {
    fprintf(stderr, "SKIP: built without F16C (__F16C__ undefined); no hardware reference\n");
    return 0;
}
#endif
