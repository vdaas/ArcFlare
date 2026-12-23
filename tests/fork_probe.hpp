// tests/fork_probe.hpp
//
// Helpers for corruption tests: whole-file read/write and running one load-and-search attempt in a
// forked child, so a crash or hang on a corrupted file is a test failure and not a dead test binary.
#pragma once
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;
using Bytes = std::vector<char>;

inline Bytes readFile(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return Bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
inline void writeFile(const std::string& p, const Bytes& b) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(b.data(), static_cast<std::streamsize>(b.size()));
}

// One scratch directory per test binary run.
struct TmpDir {
    std::string path;
    TmpDir() {
        char t[] = "/tmp/af_golden_XXXXXX";
        if (!mkdtemp(t)) {
            std::perror("mkdtemp");
            std::exit(2);
        }
        path = t;
    }
    ~TmpDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

// Runs `fn` in a forked child with an alarm and (outside sanitizer builds) an address-space cap, so a
// corrupted size field turns into std::bad_alloc instead of exhausting the host.
// Child exit codes (returned by `fn`): 0 = refused (threw a std::exception), 1 = loaded and searched
// cleanly; anything else, a signal, or the alarm = unsafe.
enum class Outcome { Refused, LoadedClean, Unsafe };
template <class Fn> inline Outcome runIsolated(Fn fn) {
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid == 0) {
        alarm(30);
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#if defined(__has_feature)
#if !__has_feature(address_sanitizer) && !__has_feature(thread_sanitizer) && !__has_feature(memory_sanitizer)
        struct rlimit rl{8ull << 30, 8ull << 30};
        setrlimit(RLIMIT_AS, &rl);
#endif
#else
        struct rlimit rl{8ull << 30, 8ull << 30};
        setrlimit(RLIMIT_AS, &rl);
#endif
#endif
        _exit(fn());
    }
    int st = 0;
    waitpid(pid, &st, 0);
    if (!WIFEXITED(st)) return Outcome::Unsafe;
    switch (WEXITSTATUS(st)) {
    case 0:
        return Outcome::Refused;
    case 1:
        return Outcome::LoadedClean;
    default:
        return Outcome::Unsafe;
    }
}
