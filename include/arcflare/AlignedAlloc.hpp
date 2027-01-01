#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace ArcFlare {

// 64B-aligned allocator (AVX-512 / cache-line friendly) with THP MADV_HUGEPAGE hint for >= 1.5 MiB buffers.
template <class T, size_t Align = 64> struct AlignedAlloc {
    using value_type = T;
    template <class U> struct rebind {
        using other = AlignedAlloc<U, Align>;
    };
    static constexpr size_t kHugePageSize = size_t(2) << 20;
    static constexpr size_t kThpThreshold = size_t(1536) << 10; // 1.5 MiB
    AlignedAlloc() = default;
    template <class U> AlignedAlloc(const AlignedAlloc<U, Align>&) noexcept {}
    T* allocate(size_t n) {
        if (n == 0) return nullptr;
        const size_t bytes = n * sizeof(T);
#ifdef __linux__
        const bool use_thp = (bytes >= kThpThreshold);
        const size_t eff_align = use_thp ? std::max(Align, kHugePageSize) : Align;
        const size_t alloc_bytes = use_thp ? ((bytes + kHugePageSize - 1) & ~(kHugePageSize - 1)) : bytes;
#else
        constexpr size_t eff_align = Align;
        const size_t alloc_bytes = bytes;
#endif
        void* p = ::operator new(alloc_bytes, std::align_val_t(eff_align));
#ifdef __linux__
        if (use_thp) {
            (void)::madvise(p, alloc_bytes, MADV_HUGEPAGE);
        }
#endif
        return static_cast<T*>(p);
    }
    void deallocate(T* p, size_t n) noexcept {
        if (!p) return;
#ifdef __linux__
        const size_t bytes = n * sizeof(T);
        const bool use_thp = (bytes >= kThpThreshold);
        const size_t eff_align = use_thp ? std::max(Align, kHugePageSize) : Align;
        const size_t alloc_bytes = use_thp ? ((bytes + kHugePageSize - 1) & ~(kHugePageSize - 1)) : bytes;
#if defined(__cpp_sized_deallocation)
        ::operator delete(p, alloc_bytes, std::align_val_t(eff_align));
#else
        (void)alloc_bytes;
        ::operator delete(p, std::align_val_t(eff_align));
#endif
#else
        (void)n;
        constexpr size_t eff_align = Align;
        ::operator delete(p, std::align_val_t(eff_align));
#endif
    }
    template <class U> bool operator==(const AlignedAlloc<U, Align>&) const noexcept { return true; }
    template <class U> bool operator!=(const AlignedAlloc<U, Align>&) const noexcept { return false; }
};

} // namespace ArcFlare
