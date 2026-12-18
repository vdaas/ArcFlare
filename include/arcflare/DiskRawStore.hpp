// include/arcflare/DiskRawStore.hpp
// Hybrid NVMe disk-backed fp16 vector store using mmap(MAP_SHARED) + MADV_RANDOM +
// batched MADV_WILLNEED prefetching + appendable backing file for dynamic inserts.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace ArcFlare {

class DiskRawStore {
public:
    DiskRawStore() = default;
    ~DiskRawStore() { closeStore(); }

    DiskRawStore(const DiskRawStore&) = delete;
    DiskRawStore& operator=(const DiskRawStore&) = delete;
    DiskRawStore(DiskRawStore&&) = delete;
    DiskRawStore& operator=(DiskRawStore&&) = delete;

    struct Snapshot {
        const uint16_t* base = nullptr;
        size_t n = 0;
        int D = 0;
        [[nodiscard]] inline const uint16_t* rowPtr(uint32_t id) const noexcept {
            if (!base || static_cast<size_t>(id) >= n) return nullptr;
            return base + static_cast<size_t>(id) * static_cast<size_t>(D);
        }
    };

    [[nodiscard]] Snapshot snapshot() const noexcept {
        return {mapped_.load(std::memory_order_acquire),
                n_nodes_.load(std::memory_order_acquire),
                D_};
    }

    void createFromRaw(const std::string& path, int D, const uint16_t* raw, size_t n_nodes) {
        closeStore();
        if (D <= 0) throw std::invalid_argument("DiskRawStore: D must be > 0");
        path_ = path;
        D_ = D;
        n_nodes_.store(n_nodes, std::memory_order_relaxed);
        cap_nodes_ = std::max<size_t>(n_nodes * 2, n_nodes + 65536);
        map_bytes_ = cap_nodes_ * static_cast<size_t>(D_) * sizeof(uint16_t);

        fd_ = ::open(path_.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd_ < 0) throw std::runtime_error("DiskRawStore: failed to open " + path_);
        if (::ftruncate(fd_, static_cast<off_t>(map_bytes_)) != 0) {
            closeStore();
            throw std::runtime_error("DiskRawStore: ftruncate failed for " + path_);
        }
        void* addr = ::mmap(nullptr, map_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (addr == MAP_FAILED) {
            closeStore();
            throw std::runtime_error("DiskRawStore: mmap failed for " + path_);
        }
        allocResidentBitset(map_bytes_);
        mapped_.store(static_cast<uint16_t*>(addr), std::memory_order_release);
        ::madvise(addr, map_bytes_, MADV_RANDOM);
        if (n_nodes > 0 && raw != nullptr) {
            const size_t init_bytes = n_nodes * static_cast<size_t>(D_) * sizeof(uint16_t);
            std::memcpy(addr, raw, init_bytes);
            markResidentRange(0, init_bytes);
        }
    }

    void closeStore() noexcept {
        uint16_t* cur = mapped_.exchange(nullptr, std::memory_order_acq_rel);
        if (cur != nullptr && map_bytes_ > 0) {
            ::munmap(cur, map_bytes_);
            map_bytes_ = 0;
        }
        for (auto& [ptr, bytes] : retired_maps_) {
            if (ptr != nullptr && bytes > 0) ::munmap(ptr, bytes);
        }
        retired_maps_.clear();
        res_bits_.store(nullptr, std::memory_order_release);
        res_pages_.store(0, std::memory_order_release);
        owned_bitset_.reset();
        retired_bitsets_.clear();
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        n_nodes_.store(0, std::memory_order_release);
        cap_nodes_ = 0;
    }

    [[nodiscard]] size_t size() const noexcept { return n_nodes_.load(std::memory_order_acquire); }

    [[nodiscard]] const uint16_t* rowPtr(uint32_t id) const noexcept {
        const uint16_t* base = mapped_.load(std::memory_order_acquire);
        const size_t n = n_nodes_.load(std::memory_order_acquire);
        if (!base || static_cast<size_t>(id) >= n) return nullptr;
        return base + static_cast<size_t>(id) * static_cast<size_t>(D_);
    }

    void prefetchBatch(const uint32_t* ids, int cnt) const noexcept {
        const uint16_t* base = mapped_.load(std::memory_order_acquire);
        const size_t n = n_nodes_.load(std::memory_order_acquire);
        if (!base || cnt <= 0) return;
        const size_t row_bytes = static_cast<size_t>(D_) * sizeof(uint16_t);
        static const size_t kPageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        static const size_t kPageMask = ~(kPageSize - 1u);
        const size_t rpages = res_pages_.load(std::memory_order_acquire);
        const std::atomic<uint64_t>* rbits = res_bits_.load(std::memory_order_acquire);
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base);

        std::pair<uintptr_t, uintptr_t> ranges[128];
        int nr = 0;
        for (int i = 0; i < cnt; ++i) {
            const uint32_t id = ids[i];
            if (static_cast<size_t>(id) >= n) continue;
            const uint16_t* row_p = base + static_cast<size_t>(id) * static_cast<size_t>(D_);
            __builtin_prefetch(row_p, 0, 1);
            if (nr >= 128) continue;
            const uintptr_t ptr = reinterpret_cast<uintptr_t>(row_p);
            const uintptr_t p_beg = ptr & kPageMask;
            const uintptr_t p_end = (ptr + row_bytes + kPageSize - 1u) & kPageMask;
            if (rbits) {
                const size_t pg0 = (p_beg - base_addr) / kPageSize;
                const size_t pg1 = (p_end - base_addr) / kPageSize;
                bool all_res = (pg1 <= rpages);
                if (all_res) {
                    for (size_t pg = pg0; pg < pg1; ++pg) {
                        if ((rbits[pg >> 6].load(std::memory_order_relaxed) & (1ULL << (pg & 63))) == 0ULL) {
                            all_res = false;
                            break;
                        }
                    }
                }
                if (all_res) continue;
            }
            ranges[nr++] = {p_beg, p_end};
        }
        if (nr <= 0) return;
        std::sort(ranges, ranges + nr, [](const auto& a, const auto& b) { return a.first < b.first; });
        uintptr_t cur_beg = ranges[0].first;
        uintptr_t cur_end = ranges[0].second;
        auto issue_and_mark = [&](uintptr_t b, uintptr_t e) {
            ::madvise(reinterpret_cast<void*>(b), e - b, MADV_WILLNEED);
            if (rbits) {
                const size_t pg0 = (b - base_addr) / kPageSize;
                const size_t pg1 = std::min(rpages, (e - base_addr) / kPageSize);
                std::atomic<uint64_t>* mut_bits = const_cast<std::atomic<uint64_t>*>(rbits);
                for (size_t pg = pg0; pg < pg1; ++pg) {
                    mut_bits[pg >> 6].fetch_or(1ULL << (pg & 63), std::memory_order_relaxed);
                }
            }
        };
        for (int i = 1; i < nr; ++i) {
            if (ranges[i].first <= cur_end) {
                if (ranges[i].second > cur_end) cur_end = ranges[i].second;
            } else {
                issue_and_mark(cur_beg, cur_end);
                cur_beg = ranges[i].first;
                cur_end = ranges[i].second;
            }
        }
        issue_and_mark(cur_beg, cur_end);
    }

    uint32_t appendRow(const uint16_t* row) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (fd_ < 0 || cap_nodes_ == 0 || D_ <= 0) {
            throw std::logic_error("DiskRawStore: appendRow called before createFromRaw");
        }
        const size_t cur_n = n_nodes_.load(std::memory_order_relaxed);
        if (cur_n >= cap_nodes_) {
            const size_t new_cap = cap_nodes_ * 2;
            const size_t new_bytes = new_cap * static_cast<size_t>(D_) * sizeof(uint16_t);
            if (::ftruncate(fd_, static_cast<off_t>(new_bytes)) != 0)
                throw std::runtime_error("DiskRawStore: ftruncate grow failed");
            void* addr = ::mmap(nullptr, new_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
            if (addr == MAP_FAILED) throw std::runtime_error("DiskRawStore: mmap grow failed");
            ::madvise(addr, new_bytes, MADV_RANDOM);
            growResidentBitset(new_bytes);
            uint16_t* old_map = mapped_.exchange(static_cast<uint16_t*>(addr), std::memory_order_acq_rel);
            if (old_map != nullptr && map_bytes_ > 0) {
                retired_maps_.emplace_back(old_map, map_bytes_);
            }
            map_bytes_ = new_bytes;
            cap_nodes_ = new_cap;
        }
        const uint32_t id = static_cast<uint32_t>(cur_n);
        uint16_t* cur_map = mapped_.load(std::memory_order_relaxed);
        const size_t row_bytes = static_cast<size_t>(D_) * sizeof(uint16_t);
        const size_t byte_off = static_cast<size_t>(id) * row_bytes;
        std::memcpy(cur_map + static_cast<size_t>(id) * static_cast<size_t>(D_), row, row_bytes);
        markResidentRange(byte_off, row_bytes);
        n_nodes_.store(cur_n + 1, std::memory_order_release);
        return id;
    }

private:
    void allocResidentBitset(size_t total_bytes) {
        static const size_t kPageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        const size_t np = (total_bytes + kPageSize - 1u) / kPageSize;
        const size_t nw = (np + 63u) / 64u;
        auto buf = std::make_unique<std::atomic<uint64_t>[]>(nw);
        for (size_t i = 0; i < nw; ++i) buf[i].store(0ULL, std::memory_order_relaxed);
        res_bits_.store(buf.get(), std::memory_order_release);
        res_pages_.store(np, std::memory_order_release);
        owned_bitset_ = std::move(buf);
    }

    void growResidentBitset(size_t total_bytes) {
        static const size_t kPageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        const size_t new_np = (total_bytes + kPageSize - 1u) / kPageSize;
        const size_t new_nw = (new_np + 63u) / 64u;
        const size_t old_np = res_pages_.load(std::memory_order_relaxed);
        const size_t old_nw = (old_np + 63u) / 64u;
        auto buf = std::make_unique<std::atomic<uint64_t>[]>(new_nw);
        const std::atomic<uint64_t>* old_p = res_bits_.load(std::memory_order_relaxed);
        for (size_t i = 0; i < old_nw && old_p; ++i) {
            buf[i].store(old_p[i].load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
        for (size_t i = old_nw; i < new_nw; ++i) buf[i].store(0ULL, std::memory_order_relaxed);
        if (owned_bitset_) retired_bitsets_.push_back(std::move(owned_bitset_));
        owned_bitset_ = std::move(buf);
        res_bits_.store(owned_bitset_.get(), std::memory_order_release);
        res_pages_.store(new_np, std::memory_order_release);
    }

    void markResidentRange(size_t byte_off, size_t len) noexcept {
        if (len == 0) return;
        static const size_t kPageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        std::atomic<uint64_t>* rbits = res_bits_.load(std::memory_order_relaxed);
        const size_t rpages = res_pages_.load(std::memory_order_relaxed);
        if (!rbits) return;
        const size_t pg0 = byte_off / kPageSize;
        const size_t pg1 = std::min(rpages, (byte_off + len + kPageSize - 1u) / kPageSize);
        for (size_t pg = pg0; pg < pg1; ++pg) {
            rbits[pg >> 6].fetch_or(1ULL << (pg & 63), std::memory_order_relaxed);
        }
    }

    int          fd_ = -1;
    std::atomic<uint16_t*> mapped_{nullptr};
    size_t       map_bytes_ = 0;
    size_t       cap_nodes_ = 0;
    std::atomic<size_t> n_nodes_{0};
    int          D_ = 0;
    std::string  path_;
    std::vector<std::pair<void*, size_t>> retired_maps_;
    std::atomic<std::atomic<uint64_t>*> res_bits_{nullptr};
    std::atomic<size_t> res_pages_{0};
    std::unique_ptr<std::atomic<uint64_t>[]> owned_bitset_;
    std::vector<std::unique_ptr<std::atomic<uint64_t>[]>> retired_bitsets_;
    mutable std::mutex mtx_;
};

} // namespace ArcFlare
