#pragma once
#include <cstddef>
#include <cstdint>
#include <new>
#ifdef __linux__
#  include <sys/mman.h>
#endif

namespace ArcFlare {

// 64B-aligned allocator (AVX-512 / cache-line friendly) with THP MADV_HUGEPAGE hint for >= 2 MiB buffers.
template <class T, size_t Align = 64>
struct AlignedAlloc {
    using value_type = T;
    template <class U> struct rebind { using other = AlignedAlloc<U, Align>; };
    AlignedAlloc() = default;
    template <class U> AlignedAlloc(const AlignedAlloc<U, Align>&) {}
    T* allocate(size_t n) {
        if (n == 0) return nullptr;
        const size_t bytes = n * sizeof(T);
        void* p = ::operator new(bytes, std::align_val_t(Align));
#ifdef __linux__
        if (bytes >= (size_t(2) << 20)) {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
            const uintptr_t base = addr & ~uintptr_t(4095);
            const size_t len = (addr + bytes) - base;
            (void)::madvise(reinterpret_cast<void*>(base), len, MADV_HUGEPAGE);
        }
#endif
        return static_cast<T*>(p);
    }
    void deallocate(T* p, size_t) noexcept {
        if (p) ::operator delete(p, std::align_val_t(Align));
    }
    template <class U> bool operator==(const AlignedAlloc<U, Align>&) const { return true; }
    template <class U> bool operator!=(const AlignedAlloc<U, Align>&) const { return false; }
};

} // namespace ArcFlare
