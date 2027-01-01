#pragma once

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

#if __has_include(<version>)
#include <version>
#endif

// Portable C++23 [[assume]] / __builtin_assume wrapper.
// Expression must be side-effect free.
#if defined(__has_cpp_attribute)
#if __has_cpp_attribute(assume) >= 202207L
#define AF_ASSUME(expr) [[assume(expr)]]
#elif defined(__clang__)
#define AF_ASSUME(expr) __builtin_assume(expr)
#elif defined(__GNUC__)
#define AF_ASSUME(expr)                                                                                                \
    do {                                                                                                               \
        if (!(expr)) __builtin_unreachable();                                                                          \
    } while (0)
#else
#define AF_ASSUME(expr) ((void)0)
#endif
#elif defined(__clang__)
#define AF_ASSUME(expr) __builtin_assume(expr)
#elif defined(__GNUC__)
#define AF_ASSUME(expr)                                                                                                \
    do {                                                                                                               \
        if (!(expr)) __builtin_unreachable();                                                                          \
    } while (0)
#else
#define AF_ASSUME(expr) ((void)0)
#endif

#define AF_ASSUME_ALIGNED(ptr, N) (std::assume_aligned<(N)>(ptr))

namespace ArcFlare {

[[noreturn]] inline void af_unreachable() noexcept {
#if defined(__cpp_lib_unreachable) && __cpp_lib_unreachable >= 202202L
    std::unreachable();
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_unreachable();
#else
    std::abort();
#endif
}

// Stack-or-heap aligned buffer for trivially destructible types (avoids heap
// allocation on the common small-N hot path while supporting arbitrary n).
template <typename T, std::size_t StackN, std::size_t Align = 64> class StackOrHeapBuf {
    static_assert(std::is_trivially_destructible_v<T>, "StackOrHeapBuf requires trivially destructible T");
    static_assert(Align >= alignof(T) && (Align & (Align - 1)) == 0, "Align must be a power of two >= alignof(T)");

public:
    explicit StackOrHeapBuf(std::size_t n) : size_(n) {
        if (n <= StackN) {
            ptr_ = stack_;
        } else {
            heap_ = static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{Align}));
            ptr_ = heap_;
        }
    }

    ~StackOrHeapBuf() {
        if (heap_) {
            ::operator delete(heap_, std::align_val_t{Align});
        }
    }

    StackOrHeapBuf(const StackOrHeapBuf&) = delete;
    StackOrHeapBuf& operator=(const StackOrHeapBuf&) = delete;
    StackOrHeapBuf(StackOrHeapBuf&&) = delete;
    StackOrHeapBuf& operator=(StackOrHeapBuf&&) = delete;

    T* data() noexcept { return AF_ASSUME_ALIGNED(ptr_, Align); }
    const T* data() const noexcept { return AF_ASSUME_ALIGNED(ptr_, Align); }
    std::size_t size() const noexcept { return size_; }
    T& operator[](std::size_t i) noexcept { return data()[i]; }
    const T& operator[](std::size_t i) const noexcept { return data()[i]; }

private:
    alignas(Align) T stack_[StackN];
    T* heap_ = nullptr;
    T* ptr_ = nullptr;
    std::size_t size_ = 0;
};

} // namespace ArcFlare
