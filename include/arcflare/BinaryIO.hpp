// include/arcflare/BinaryIO.hpp
// Shared binary I/O helpers, stream bounds checks, RAII FILE* handle, and atomic file writer.
#pragma once

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <istream>
#include <limits>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace ArcFlare::io {

struct FileCloser {
    void operator()(std::FILE* f) const noexcept {
        if (f != nullptr) std::fclose(f);
    }
};
using UniqueFile = std::unique_ptr<std::FILE, FileCloser>;

template <class T>
inline bool write_pod(std::ostream& os, const T& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    os.write(reinterpret_cast<const char*>(&v), sizeof(T));
    return static_cast<bool>(os);
}

template <class T>
inline bool read_pod(std::istream& is, T& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    is.read(reinterpret_cast<char*>(&v), sizeof(T));
    return static_cast<bool>(is);
}

template <class T>
inline bool write_span(std::ostream& os, const T* data, size_t count) {
    static_assert(std::is_trivially_copyable_v<T>);
    if (count == 0) return static_cast<bool>(os);
    if (count > std::numeric_limits<std::streamsize>::max() / sizeof(T)) return false;
    os.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
    return static_cast<bool>(os);
}

template <class T>
inline bool read_span(std::istream& is, T* data, size_t count) {
    static_assert(std::is_trivially_copyable_v<T>);
    if (count == 0) return static_cast<bool>(is);
    if (count > std::numeric_limits<std::streamsize>::max() / sizeof(T)) return false;
    is.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
    return static_cast<bool>(is);
}

inline void remove_if_exists(const std::filesystem::path& p) noexcept {
    std::error_code ec;
    std::filesystem::remove(p, ec);
}

struct BufferedOut {
    std::vector<char> buf;
    std::ofstream stream;
    explicit BufferedOut(const std::filesystem::path& path,
                         std::ios::openmode mode = std::ios::binary,
                         size_t buf_bytes = (size_t{4} << 20))
        : buf(buf_bytes) {
        stream.rdbuf()->pubsetbuf(buf.data(), static_cast<std::streamsize>(buf.size()));
        stream.open(path, mode);
    }
    explicit operator bool() const { return static_cast<bool>(stream); }
};

struct BufferedIn {
    std::vector<char> buf;
    std::ifstream stream;
    explicit BufferedIn(const std::filesystem::path& path,
                        std::ios::openmode mode = std::ios::binary,
                        size_t buf_bytes = (size_t{4} << 20))
        : buf(buf_bytes) {
        stream.rdbuf()->pubsetbuf(buf.data(), static_cast<std::streamsize>(buf.size()));
        stream.open(path, mode);
    }
    explicit operator bool() const { return static_cast<bool>(stream); }
};

// Verify that at least need_bytes remain readable from the current stream position without mutating position.
[[nodiscard]] inline bool check_remaining_bytes(std::istream& is, uint64_t need_bytes) {
    const std::streampos cur = is.tellg();
    if (cur < 0) return false;
    is.seekg(0, std::ios::end);
    const std::streampos end = is.tellg();
    is.seekg(cur);
    if (!is || end < cur) return false;
    return static_cast<uint64_t>(end - cur) >= need_bytes;
}

// Writes to a unique temp file in the target directory, fsyncs, and atomically renames over final_path.
// Uncommitted instances clean up their temporary file in the destructor.
class AtomicFileWriter {
public:
    AtomicFileWriter(const std::filesystem::path& final_path, const char* ctx)
        : final_path_(final_path), ctx_(ctx ? ctx : "AtomicFileWriter") {
        std::filesystem::create_directories(final_path_.parent_path());
        static std::atomic<uint64_t> seq{0};
        for (int attempt = 0; fd_ < 0 && attempt < 1000; ++attempt) {
            tmp_path_ = final_path_.parent_path() /
                        (final_path_.filename().string() + ".tmp." +
                         std::to_string(::getpid()) + "." + std::to_string(seq.fetch_add(1)));
            fd_ = ::open(tmp_path_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
            if (fd_ < 0 && errno != EEXIST) break;
        }
        if (fd_ < 0) {
            throw std::runtime_error(ctx_ + ": cannot create temp file in " +
                                     final_path_.parent_path().string() + ": " + std::strerror(errno));
        }
    }

    ~AtomicFileWriter() { cleanup(); }

    AtomicFileWriter(const AtomicFileWriter&) = delete;
    AtomicFileWriter& operator=(const AtomicFileWriter&) = delete;
    AtomicFileWriter(AtomicFileWriter&&) = delete;
    AtomicFileWriter& operator=(AtomicFileWriter&&) = delete;

    void write_all(const void* data, size_t len) {
        const char* p = static_cast<const char*>(data);
        while (len > 0) {
            const ssize_t w = ::write(fd_, p, len);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) {
                const int err = errno;
                cleanup();
                throw std::runtime_error(ctx_ + ": write failed: " + std::strerror(err));
            }
            p += w;
            len -= static_cast<size_t>(w);
        }
    }

    void commit() {
        if (::fsync(fd_) != 0) {
            const int err = errno;
            cleanup();
            throw std::runtime_error(ctx_ + ": fsync failed: " + std::strerror(err));
        }
        if (::close(fd_) != 0) {
            const int err = errno;
            fd_ = -1;
            cleanup();
            throw std::runtime_error(ctx_ + ": close failed: " + std::strerror(err));
        }
        fd_ = -1;
        std::error_code ec;
        std::filesystem::rename(tmp_path_, final_path_, ec);
        if (ec) {
            std::error_code ec2;
            std::filesystem::remove(tmp_path_, ec2);
            throw std::runtime_error(ctx_ + ": rename failed: " + ec.message());
        }
        committed_ = true;
    }

private:
    void cleanup() noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        if (!committed_ && !tmp_path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(tmp_path_, ec);
        }
    }

    std::filesystem::path final_path_;
    std::filesystem::path tmp_path_;
    std::string ctx_;
    int fd_ = -1;
    bool committed_ = false;
};

}  // namespace ArcFlare::io
