// include/arcflare/DiskRawStore.hpp
// Hybrid NVMe disk-backed fp16 vector store using mmap(MAP_SHARED) + MADV_RANDOM +
// batched MADV_WILLNEED prefetching + appendable backing file for dynamic inserts.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>

namespace ArcFlare {

class DiskRawStore {
public:
    DiskRawStore() = default;
    ~DiskRawStore() { closeStore(); }

    DiskRawStore(const DiskRawStore&) = delete;
    DiskRawStore& operator=(const DiskRawStore&) = delete;
    DiskRawStore(DiskRawStore&&) = delete;
    DiskRawStore& operator=(DiskRawStore&&) = delete;

    void createFromRaw(const std::string& path, int D, const uint16_t* raw, size_t n_nodes) {
        closeStore();
        if (D <= 0) throw std::invalid_argument("DiskRawStore: D must be > 0");
        path_ = path;
        D_ = D;
        n_nodes_ = n_nodes;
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
        mapped_ = static_cast<uint16_t*>(addr);
        ::madvise(mapped_, map_bytes_, MADV_RANDOM);
        if (n_nodes > 0 && raw != nullptr) {
            std::memcpy(mapped_, raw, n_nodes * static_cast<size_t>(D_) * sizeof(uint16_t));
        }
    }

    void closeStore() noexcept {
        if (mapped_ != nullptr && map_bytes_ > 0) {
            ::munmap(mapped_, map_bytes_);
            mapped_ = nullptr;
            map_bytes_ = 0;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        n_nodes_ = 0;
        cap_nodes_ = 0;
    }

    [[nodiscard]] size_t size() const noexcept { return n_nodes_; }
    [[nodiscard]] int dim() const noexcept { return D_; }
    [[nodiscard]] const std::string& path() const noexcept { return path_; }

    [[nodiscard]] const uint16_t* rowPtr(uint32_t id) const noexcept {
        if (!mapped_ || static_cast<size_t>(id) >= n_nodes_) return nullptr;
        return mapped_ + static_cast<size_t>(id) * static_cast<size_t>(D_);
    }

    void prefetchBatch(const uint32_t* ids, int cnt) const noexcept {
        if (!mapped_ || cnt <= 0) return;
        const size_t row_bytes = static_cast<size_t>(D_) * sizeof(uint16_t);
        static const size_t kPageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        static const size_t kPageMask = ~(kPageSize - 1u);
        std::pair<uintptr_t, uintptr_t> ranges[128];
        int nr = 0;
        for (int i = 0; i < cnt && nr < 128; ++i) {
            const uint32_t id = ids[i];
            if (static_cast<size_t>(id) >= n_nodes_) continue;
            const uint16_t* row_p = mapped_ + static_cast<size_t>(id) * static_cast<size_t>(D_);
            __builtin_prefetch(row_p, 0, 1);
            const uintptr_t ptr = reinterpret_cast<uintptr_t>(row_p);
            const uintptr_t p_beg = ptr & kPageMask;
            const uintptr_t p_end = (ptr + row_bytes + kPageSize - 1u) & kPageMask;
            ranges[nr++] = {p_beg, p_end};
        }
        if (nr <= 0) return;
        std::sort(ranges, ranges + nr, [](const auto& a, const auto& b) { return a.first < b.first; });
        uintptr_t cur_beg = ranges[0].first;
        uintptr_t cur_end = ranges[0].second;
        for (int i = 1; i < nr; ++i) {
            if (ranges[i].first <= cur_end) {
                if (ranges[i].second > cur_end) cur_end = ranges[i].second;
            } else {
                ::madvise(reinterpret_cast<void*>(cur_beg), cur_end - cur_beg, MADV_WILLNEED);
                cur_beg = ranges[i].first;
                cur_end = ranges[i].second;
            }
        }
        ::madvise(reinterpret_cast<void*>(cur_beg), cur_end - cur_beg, MADV_WILLNEED);
    }

    uint32_t appendRow(const uint16_t* row) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (fd_ < 0 || cap_nodes_ == 0 || D_ <= 0) {
            throw std::logic_error("DiskRawStore: appendRow called before createFromRaw");
        }
        if (n_nodes_ >= cap_nodes_) {
            const size_t new_cap = cap_nodes_ * 2;
            const size_t new_bytes = new_cap * static_cast<size_t>(D_) * sizeof(uint16_t);
            if (::ftruncate(fd_, static_cast<off_t>(new_bytes)) != 0)
                throw std::runtime_error("DiskRawStore: ftruncate grow failed");
            if (mapped_ != nullptr) {
                ::munmap(mapped_, map_bytes_);
                mapped_ = nullptr;
                map_bytes_ = 0;
            }
            void* addr = ::mmap(nullptr, new_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
            if (addr == MAP_FAILED) throw std::runtime_error("DiskRawStore: mmap grow failed");
            mapped_ = static_cast<uint16_t*>(addr);
            map_bytes_ = new_bytes;
            cap_nodes_ = new_cap;
            ::madvise(mapped_, map_bytes_, MADV_RANDOM);
        }
        const uint32_t id = static_cast<uint32_t>(n_nodes_);
        std::memcpy(mapped_ + static_cast<size_t>(id) * static_cast<size_t>(D_),
                    row, static_cast<size_t>(D_) * sizeof(uint16_t));
        ++n_nodes_;
        return id;
    }

private:
    int          fd_ = -1;
    uint16_t*    mapped_ = nullptr;
    size_t       map_bytes_ = 0;
    size_t       cap_nodes_ = 0;
    size_t       n_nodes_ = 0;
    int          D_ = 0;
    std::string  path_;
    mutable std::mutex mtx_;
};

} // namespace ArcFlare
