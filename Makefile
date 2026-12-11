# ArcFlare workspace maintenance helper.
#
# CMake owns the build (see CMakeLists.txt / README.md). `clean` only removes
# regenerable artifacts; it never touches version-controlled sources, git/CI
# metadata, or git worktrees. `bench` delegates to the shared ISA launcher.

.PHONY: clean bench

ISA ?= auto
# BENCH_ARGS is a list of trusted shell words, expanded directly in the recipe.
BENCH_ARGS ?=

# CMake out-of-source build directories: build/, Build/, build-*/, build_*/
BUILD_DIRS := $(wildcard build Build build-* build_*)

# Regenerable tool caches / indexes / per-SDK build outputs
CACHE_DIRS := .cache .gocache .codegraph graphify-out vcpkg_installed Testing \
              sdks/go/arcflare/_cbuild sdks/rust/target \
              sdks/python/_build sdks/python/dist

# Paths that must never be traversed/deleted by clean (git/CI metadata,
# git worktrees, session/history data).
PROTECT := -path ./.git -o -path ./.github -o -path ./.claude -o -path ./.worktrees -o -path ./.superpowers

clean:
	@for d in $(BUILD_DIRS) $(CACHE_DIRS); do \
		if [ -d "$$d" ]; then rm -rf -- "$$d"; echo "removed $$d/"; fi; \
	done
	@find . \( $(PROTECT) \) -prune -o \
		-type d \( -name '__pycache__' -o -name '*.egg-info' \) -print -prune -exec rm -rf -- {} +
	@find . \( $(PROTECT) \) -prune -o \
		-type f \( \
			   -name '*.o'   -o -name '*.obj'   -o -name '*.slo' -o -name '*.lo' \
			-o -name '*.so'  -o -name '*.so.*'  -o -name '*.dylib' -o -name '*.dll' \
			-o -name '*.a'   -o -name '*.la'    -o -name '*.lai' -o -name '*.lib' \
			-o -name '*.gch' -o -name '*.pch'   -o -name '*.ilk' -o -name '*.pdb' \
			-o -name '*.dwo' -o -name '*.d' \
			-o -name '*.tmp' -o -name '*.bak'   -o -name '*.swp' \
		\) -print -exec rm -f -- {} +

bench:
	python3 scripts/bench_isa.py --isa "$(ISA)" $(BENCH_ARGS)
