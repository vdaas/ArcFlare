// Tests are built with -UNDEBUG (tests/CMakeLists.txt) so assert() in test code and in the headers it
// pulls in is live even in Release. This fails at compile time if that flag is dropped, and at run
// time if assert() does not actually abort (checked in a forked child so this binary survives).
#ifdef NDEBUG
#error "tests must be built with assert enabled (-UNDEBUG); see tests/CMakeLists.txt"
#endif
#include <cassert>
#include <csignal>
#include <cstdio>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

int main() {
    pid_t pid = fork();
    if (pid < 0) {
        std::perror("fork");
        return 1;
    }
    if (pid == 0) {
        const rlimit nocore{0, 0};
        setrlimit(RLIMIT_CORE, &nocore);
        assert(false && "expected abort from test_assert_active");
        _exit(0); // reached only if assert is a no-op
    }
    int st = 0;
    if (waitpid(pid, &st, 0) != pid) {
        std::perror("waitpid");
        return 1;
    }
    if (!WIFSIGNALED(st) || WTERMSIG(st) != SIGABRT) {
        std::fprintf(stderr, "FAIL: assert(false) did not abort (status=0x%x)\n", st);
        return 1;
    }
    std::puts("test_assert_active: PASS");
    return 0;
}
