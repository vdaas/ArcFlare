// include/arcflare/PagedAdj.hpp
// Paged fixed-slot mutable level-0 adjacency with optimistic seqlock readers,
// striped writer locks, bounded in-place alpha-RNG backlink pruning, and EBR.
#pragma once

#include "arcflare/SIMDUtils.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ArcFlare {

class EpochManager {
public:
    static constexpr uint64_t kInactive = std::numeric_limits<uint64_t>::max();
    static constexpr size_t kMaxSlots = 256;

    struct alignas(64) Slot {
        std::atomic<uint64_t> epoch{kInactive};
        std::atomic<bool> in_use{false};
    };

    struct SlotTable {
        std::array<Slot, kMaxSlots> slots{};
        std::mutex overflow_mtx;
        std::vector<std::unique_ptr<Slot>> overflow_slots;
    };

    EpochManager() : table_(std::make_shared<SlotTable>()) {}
    EpochManager(const EpochManager&) = delete;
    EpochManager& operator=(const EpochManager&) = delete;
    EpochManager(EpochManager&&) = delete;
    EpochManager& operator=(EpochManager&&) = delete;

    class Guard {
    public:
        explicit Guard(EpochManager& mgr) noexcept : mgr_(mgr), slot_(mgr.acquireThreadSlot()) {
            const uint64_t e = mgr_.global_epoch_.load(std::memory_order_acquire);
            slot_->epoch.store(e, std::memory_order_seq_cst);
        }
        ~Guard() noexcept { slot_->epoch.store(kInactive, std::memory_order_release); }
        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;

    private:
        EpochManager& mgr_;
        Slot* slot_;
    };

    void retire(uint32_t id) {
        const uint64_t e = global_epoch_.fetch_add(1, std::memory_order_acq_rel);
        std::lock_guard<std::mutex> lk(retire_mtx_);
        retired_.push_back({e, id});
        has_retired_.store(true, std::memory_order_release);
    }

    void waitForQuiescent() noexcept {
        const uint64_t target = global_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1;
        for (;;) {
            bool busy = false;
            const size_t lim = std::min(kMaxSlots, high_water_slot_.load(std::memory_order_acquire));
            for (size_t i = 0; i < lim; ++i) {
                const uint64_t e = table_->slots[i].epoch.load(std::memory_order_acquire);
                if (e != kInactive && e < target) {
                    busy = true;
                    break;
                }
            }
            if (!busy && hasOverflowSlots()) {
                std::lock_guard<std::mutex> lk(table_->overflow_mtx);
                for (const auto& sp : table_->overflow_slots) {
                    const uint64_t e = sp->epoch.load(std::memory_order_acquire);
                    if (e != kInactive && e < target) {
                        busy = true;
                        break;
                    }
                }
            }
            if (!busy) return;
            af_cpu_relax();
        }
    }

    // Moves all retired slot IDs whose retire_epoch < min_active_epoch into out_free.
    void reclaim(std::vector<uint32_t>& out_free) {
        if (!has_retired_.load(std::memory_order_acquire)) return;
        uint64_t min_e = global_epoch_.load(std::memory_order_acquire);
        const size_t lim = std::min(kMaxSlots, high_water_slot_.load(std::memory_order_acquire));
        for (size_t i = 0; i < lim; ++i) {
            const uint64_t e = table_->slots[i].epoch.load(std::memory_order_acquire);
            if (e < min_e) min_e = e;
        }
        if (hasOverflowSlots()) {
            std::lock_guard<std::mutex> lk(table_->overflow_mtx);
            for (const auto& sp : table_->overflow_slots) {
                const uint64_t e = sp->epoch.load(std::memory_order_acquire);
                if (e < min_e) min_e = e;
            }
        }
        std::lock_guard<std::mutex> lk(retire_mtx_);
        size_t keep = 0;
        for (size_t i = 0; i < retired_.size(); ++i) {
            if (retired_[i].first < min_e) {
                out_free.push_back(retired_[i].second);
            } else {
                retired_[keep++] = retired_[i];
            }
        }
        retired_.resize(keep);
        if (retired_.empty()) has_retired_.store(false, std::memory_order_release);
    }

private:
    bool hasOverflowSlots() const noexcept { return has_overflow_.load(std::memory_order_acquire); }

    Slot* acquireThreadSlot() noexcept {
        struct ThreadSlotHolder {
            std::shared_ptr<SlotTable> owner;
            Slot* s = nullptr;
            void release() noexcept {
                if (s != nullptr) {
                    if (owner) {
                        s->epoch.store(kInactive, std::memory_order_release);
                        s->in_use.store(false, std::memory_order_release);
                    }
                    s = nullptr;
                    owner.reset();
                }
            }
            ~ThreadSlotHolder() { release(); }
        };
        thread_local ThreadSlotHolder tls;
        if (tls.owner.get() == table_.get() && tls.s != nullptr) {
            return tls.s;
        }
        tls.release();
        for (size_t i = 0; i < kMaxSlots; ++i) {
            bool expected = false;
            if (table_->slots[i].in_use.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                size_t hw = high_water_slot_.load(std::memory_order_relaxed);
                while (hw <= i && !high_water_slot_.compare_exchange_weak(hw, i + 1, std::memory_order_release,
                                                                          std::memory_order_relaxed)) {
                }
                tls.owner = table_;
                tls.s = &table_->slots[i];
                return tls.s;
            }
        }
        std::lock_guard<std::mutex> lk(table_->overflow_mtx);
        for (const auto& sp : table_->overflow_slots) {
            bool expected = false;
            if (sp->in_use.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                tls.owner = table_;
                tls.s = sp.get();
                return tls.s;
            }
        }
        auto sp = std::make_unique<Slot>();
        sp->in_use.store(true, std::memory_order_relaxed);
        Slot* raw = sp.get();
        table_->overflow_slots.push_back(std::move(sp));
        has_overflow_.store(true, std::memory_order_release);
        tls.owner = table_;
        tls.s = raw;
        return raw;
    }

    std::atomic<uint64_t> global_epoch_{1};
    std::shared_ptr<SlotTable> table_;
    std::atomic<size_t> high_water_slot_{0};
    std::atomic<bool> has_overflow_{false};
    std::atomic<bool> has_retired_{false};
    mutable std::mutex retire_mtx_;
    std::vector<std::pair<uint64_t, uint32_t>> retired_;
};

class PagedAdj {
public:
    static constexpr uint32_t kPageBits = 16;
    static constexpr uint32_t kPageSize = 1u << kPageBits;
    static constexpr uint32_t kPageMask = kPageSize - 1u;
    static constexpr size_t kMaxPages = 16384;
    static constexpr size_t kNumStripes = 4096;

    explicit PagedAdj(uint32_t max_deg)
        : max_deg_(std::max<uint32_t>(1u, max_deg)), slot_u32s_(((2u + max_deg_ + 15u) / 16u) * 16u) {
        for (auto& p : pages_) p.store(nullptr, std::memory_order_relaxed);
        for (auto& tp : tomb_pages_) tp.store(nullptr, std::memory_order_relaxed);
    }

    ~PagedAdj() {
        for (auto& p : pages_) {
            uint32_t* ptr = p.load(std::memory_order_relaxed);
            if (ptr) std::free(ptr);
        }
        for (auto& tp : tomb_pages_) {
            uint64_t* ptr = tp.load(std::memory_order_relaxed);
            if (ptr) std::free(ptr);
        }
    }

    PagedAdj(const PagedAdj&) = delete;
    PagedAdj& operator=(const PagedAdj&) = delete;
    PagedAdj(PagedAdj&&) = delete;
    PagedAdj& operator=(PagedAdj&&) = delete;

    [[nodiscard]] uint32_t maxDeg() const noexcept { return max_deg_; }

    void ensureNode(uint32_t id) {
        const uint32_t p = id >> kPageBits;
        if (p >= kMaxPages) {
            throw std::length_error("PagedAdj: node id exceeds maximum page capacity");
        }
        if (pages_[p].load(std::memory_order_acquire) != nullptr &&
            tomb_pages_[p].load(std::memory_order_acquire) != nullptr)
            return;
        std::lock_guard<std::mutex> lk(page_alloc_mtx_);
        if (pages_[p].load(std::memory_order_relaxed) == nullptr) {
            const size_t bytes = static_cast<size_t>(kPageSize) * static_cast<size_t>(slot_u32s_) * sizeof(uint32_t);
            uint32_t* ptr = static_cast<uint32_t*>(std::aligned_alloc(64, bytes));
            if (!ptr) throw std::bad_alloc();
            std::memset(ptr, 0, bytes);
            pages_[p].store(ptr, std::memory_order_release);
        }
        if (tomb_pages_[p].load(std::memory_order_relaxed) == nullptr) {
            constexpr size_t kTombBytes = (kPageSize / 64u) * sizeof(uint64_t);
            uint64_t* tptr = static_cast<uint64_t*>(std::aligned_alloc(64, kTombBytes));
            if (!tptr) throw std::bad_alloc();
            std::memset(tptr, 0, kTombBytes);
            tomb_pages_[p].store(tptr, std::memory_order_release);
        }
    }

    void setTombstone(uint32_t id, bool dead) {
        ensureNode(id);
        uint64_t* tp = tomb_pages_[id >> kPageBits].load(std::memory_order_acquire);
        const uint32_t local = id & kPageMask;
        std::atomic_ref<uint64_t> word(tp[local >> 6]);
        const uint64_t mask = uint64_t{1} << (local & 63u);
        if (dead)
            word.fetch_or(mask, std::memory_order_release);
        else
            word.fetch_and(~mask, std::memory_order_release);
    }

    bool isTombstone(uint32_t id) const noexcept {
        const uint32_t p = id >> kPageBits;
        if (p >= kMaxPages) return true;
        uint64_t* tp = tomb_pages_[p].load(std::memory_order_acquire);
        if (!tp) return false;
        const uint32_t local = id & kPageMask;
        const uint64_t w = std::atomic_ref<uint64_t>(tp[local >> 6]).load(std::memory_order_acquire);
        return ((w >> (local & 63u)) & 1ULL) != 0ULL;
    }

    // Lock-free optimistic seqlock reader snapshot into caller's stack buffer.
    uint32_t readRow(uint32_t id, uint32_t* out_buf, uint32_t max_out) const noexcept {
        const uint32_t p = id >> kPageBits;
        if (p >= kMaxPages) return 0;
        uint32_t* page = pages_[p].load(std::memory_order_acquire);
        if (!page) return 0;
        uint32_t* row = page + static_cast<size_t>(id & kPageMask) * slot_u32s_;
        std::atomic_ref<uint32_t> seq_ref(row[0]);
        std::atomic_ref<uint32_t> deg_ref(row[1]);
        for (;;) {
            const uint32_t s1 = seq_ref.load(std::memory_order_acquire);
            if (s1 & 1u) {
                af_cpu_relax();
                continue;
            }
            uint32_t deg = deg_ref.load(std::memory_order_relaxed);
            if (deg > max_out) deg = max_out;
            for (uint32_t i = 0; i < deg; ++i) {
                out_buf[i] = std::atomic_ref<uint32_t>(row[2 + i]).load(std::memory_order_relaxed);
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t s2 = seq_ref.load(std::memory_order_relaxed);
            if (s1 == s2) return deg;
        }
    }

    void prefetchRow(uint32_t id) const noexcept {
        const uint32_t p = id >> kPageBits;
        if (p >= kMaxPages) return;
        const uint32_t* page = pages_[p].load(std::memory_order_relaxed);
        if (!page) return;
        const char* base = reinterpret_cast<const char*>(page + static_cast<size_t>(id & kPageMask) * slot_u32s_);
        const size_t bytes = std::min<size_t>(static_cast<size_t>(slot_u32s_) * sizeof(uint32_t), 192);
        for (size_t off = 0; off < bytes; off += 64) __builtin_prefetch(base + off, 0, 1);
    }

    void setRow(uint32_t id, const uint32_t* nbrs, uint32_t deg) {
        ensureNode(id);
        std::lock_guard<std::mutex> lk(locks_[id & (kNumStripes - 1)].mtx);
        uint32_t* row = rowPtr(id);
        std::atomic_ref<uint32_t> seq_ref(row[0]);
        const uint32_t s = seq_ref.load(std::memory_order_relaxed);
        seq_ref.store(s + 1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        const uint32_t d = std::min(deg, max_deg_);
        std::atomic_ref<uint32_t>(row[1]).store(d, std::memory_order_relaxed);
        for (uint32_t i = 0; i < d; ++i) {
            std::atomic_ref<uint32_t>(row[2 + i]).store(nbrs[i], std::memory_order_relaxed);
        }
        seq_ref.store(s + 2u, std::memory_order_release);
    }

    // Bounded in-place backlink insertion: appends if degree < max_deg_, else runs local
    // alpha-RNG prune over (existing + nbr) and keeps <= max_deg_ neighbors.
    template <typename DistFn> void addEdgeOrPrune(uint32_t target, uint32_t nbr, DistFn&& dist_fn, float alpha) {
        ensureNode(target);
        std::lock_guard<std::mutex> lk(locks_[target & (kNumStripes - 1)].mtx);
        uint32_t* row = rowPtr(target);
        std::atomic_ref<uint32_t> seq_ref(row[0]);
        std::atomic_ref<uint32_t> deg_ref(row[1]);
        const uint32_t deg = std::min(deg_ref.load(std::memory_order_relaxed), max_deg_);
        for (uint32_t i = 0; i < deg; ++i) {
            if (std::atomic_ref<uint32_t>(row[2 + i]).load(std::memory_order_relaxed) == nbr) return;
        }
        if (deg < max_deg_) {
            const uint32_t s = seq_ref.load(std::memory_order_relaxed);
            seq_ref.store(s + 1u, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_release);
            std::atomic_ref<uint32_t>(row[2 + deg]).store(nbr, std::memory_order_relaxed);
            std::atomic_ref<uint32_t>(row[1]).store(deg + 1u, std::memory_order_relaxed);
            seq_ref.store(s + 2u, std::memory_order_release);
            return;
        }

        // Full row: bounded local alpha-RNG prune over max_deg_ + 1 candidates.
        std::pair<float, uint32_t> stack_cands[128];
        std::vector<std::pair<float, uint32_t>> heap_cands;
        std::pair<float, uint32_t>* cands = stack_cands;
        const uint32_t n_cands = deg + 1u;
        if (n_cands > 128u) {
            heap_cands.resize(n_cands);
            cands = heap_cands.data();
        }
        for (uint32_t i = 0; i < deg; ++i) {
            const uint32_t u = std::atomic_ref<uint32_t>(row[2 + i]).load(std::memory_order_relaxed);
            cands[i] = {dist_fn(target, u), u};
        }
        cands[deg] = {dist_fn(target, nbr), nbr};
        std::sort(cands, cands + n_cands, [](const auto& a, const auto& b) { return a.first < b.first; });

        uint32_t stack_pruned[128];
        std::vector<uint32_t> heap_pruned;
        uint32_t* pruned = stack_pruned;
        if (max_deg_ > 128u) {
            heap_pruned.resize(max_deg_);
            pruned = heap_pruned.data();
        }
        uint32_t pruned_n = 0;
        for (uint32_t ci = 0; ci < n_cands; ++ci) {
            if (pruned_n >= max_deg_) break;
            const float d_tc = cands[ci].first;
            const uint32_t c = cands[ci].second;
            bool occluded = false;
            for (uint32_t pi = 0; pi < pruned_n; ++pi) {
                if (alpha * dist_fn(c, pruned[pi]) < d_tc) {
                    occluded = true;
                    break;
                }
            }
            if (!occluded) pruned[pruned_n++] = c;
        }
        if (pruned_n == 0 && n_cands > 0) pruned[pruned_n++] = cands[0].second;

        const uint32_t s = seq_ref.load(std::memory_order_relaxed);
        seq_ref.store(s + 1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        const uint32_t new_deg = pruned_n;
        std::atomic_ref<uint32_t>(row[1]).store(new_deg, std::memory_order_relaxed);
        for (uint32_t i = 0; i < new_deg; ++i) {
            std::atomic_ref<uint32_t>(row[2 + i]).store(pruned[i], std::memory_order_relaxed);
        }
        seq_ref.store(s + 2u, std::memory_order_release);
    }

private:
    struct alignas(64) StripeLock {
        std::mutex mtx;
    };

    uint32_t* rowPtr(uint32_t id) noexcept {
        uint32_t* page = pages_[id >> kPageBits].load(std::memory_order_acquire);
        return page + static_cast<size_t>(id & kPageMask) * slot_u32s_;
    }

    uint32_t max_deg_;
    size_t slot_u32s_;
    std::array<std::atomic<uint32_t*>, kMaxPages> pages_{};
    std::array<std::atomic<uint64_t*>, kMaxPages> tomb_pages_{};
    std::mutex page_alloc_mtx_;
    std::array<StripeLock, kNumStripes> locks_{};
};

} // namespace ArcFlare
