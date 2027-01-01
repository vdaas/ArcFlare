# Contributing to ArcFlare

Thank you for your interest in contributing to ArcFlare.

## Development Workflow

1. **Build & Test**: Run a Release build with tests enabled (`cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DARCFLARE_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure`). See [docs/development.md](docs/development.md) for SDK test targets.
2. **Documentation Doctests**: Verify documentation code blocks and links via `make doctest-selftest` and `make doctest`.
3. **Zero-Regression Policy**: Performance-sensitive changes must include before/after benchmarks on fixed hardware (`python3 scripts/reproduce_bench.py` or `make bench`) across both recall and QPS. Negative results belong in [docs/design-decisions.md](docs/design-decisions.md).

On Nix, run `nix develop --no-write-lock-file -c make format` to format with the dev shell's native Ruff instead of downloading it via `uvx`.

## Pull Requests

- Keep changes scoped to the issue or feature.
- Add tests covering any new behavior or bug fix.
- Verify C++ (`ctest`), SDK tests (`sdks/python`, `sdks/rust`, `sdks/go`, `sdks/c`, `sdks/typescript`), and `make doctest` pass before opening a PR.
