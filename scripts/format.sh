#!/usr/bin/env bash
set -euo pipefail

MODE="write"
if [[ "${1:-}" == "--check" ]]; then
  MODE="check"
elif [[ -n "${1:-}" ]]; then
  echo "Usage: $0 [--check]" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Collect tracked files + newly added config/script files if untracked yet
mapfile -t ALL_FILES < <(
  {
    git ls-files
    git ls-files --others --exclude-standard
  } | sort -u
)

filter_files() {
  local pat="$1"
  local f
  for f in "${ALL_FILES[@]}"; do
    [[ -f "$f" ]] || continue
    case "$f" in
      include/arcflare/unordered_dense.h | tests/data/* | *.svg | *.lock | build*/* | sdks/rust/target/* | sdks/go/arcflare/_cbuild/* | sdks/wasm/build-*/* | sdks/wasm/dist/*)
        continue
        ;;
      docs/benchmarks/*/results.json)
        continue
        ;;
    esac
    if [[ "$f" =~ $pat ]]; then
      printf '%s\n' "$f"
    fi
  done
}

rc=0

# 1. C / C++ (clang-format)
mapfile -t CPP_FILES < <(filter_files '\.(c|h|cpp|hpp)$')
if ((${#CPP_FILES[@]} > 0)); then
  if command -v clang-format >/dev/null 2>&1; then
    echo "[format] clang-format (${#CPP_FILES[@]} C/C++ files)"
    if [[ "$MODE" == "check" ]]; then
      clang-format --dry-run --Werror "${CPP_FILES[@]}" || rc=1
    else
      clang-format -i "${CPP_FILES[@]}"
    fi
  else
    echo "[format] WARN: clang-format not found, skipping C/C++" >&2
  fi
fi

# 2. Python (ruff format, or uvx ruff format)
mapfile -t PY_FILES < <(filter_files '\.py$')
if ((${#PY_FILES[@]} > 0)); then
  RUFF_CMD=()
  if command -v ruff >/dev/null 2>&1; then
    RUFF_CMD=(ruff)
  elif command -v uvx >/dev/null 2>&1; then
    RUFF_CMD=(uvx ruff)
  fi
  if ((${#RUFF_CMD[@]} > 0)); then
    echo "[format] ${RUFF_CMD[*]} format (${#PY_FILES[@]} Python files)"
    if [[ "$MODE" == "check" ]]; then
      "${RUFF_CMD[@]}" format --check "${PY_FILES[@]}" || rc=1
    else
      "${RUFF_CMD[@]}" format "${PY_FILES[@]}"
    fi
  else
    echo "[format] WARN: ruff/uvx not found, skipping Python" >&2
  fi
fi

# 3. Go (gofmt -s, plus goimports if available)
mapfile -t GO_FILES < <(filter_files '\.go$')
if ((${#GO_FILES[@]} > 0)); then
  if command -v gofmt >/dev/null 2>&1; then
    echo "[format] gofmt -s (${#GO_FILES[@]} Go files)"
    if [[ "$MODE" == "check" ]]; then
      out="$(gofmt -s -l "${GO_FILES[@]}")"
      if [[ -n "$out" ]]; then
        printf '%s\n' "$out"
        rc=1
      fi
    else
      gofmt -s -w "${GO_FILES[@]}"
      if command -v goimports >/dev/null 2>&1; then
        goimports -w "${GO_FILES[@]}"
      fi
    fi
  else
    echo "[format] WARN: gofmt not found, skipping Go" >&2
  fi
fi

# 4. Rust (rustfmt)
mapfile -t RS_FILES < <(filter_files '\.rs$')
if ((${#RS_FILES[@]} > 0)); then
  if command -v rustfmt >/dev/null 2>&1; then
    echo "[format] rustfmt (${#RS_FILES[@]} Rust files)"
    if [[ "$MODE" == "check" ]]; then
      rustfmt --edition 2021 --check "${RS_FILES[@]}" || rc=1
    else
      rustfmt --edition 2021 "${RS_FILES[@]}"
    fi
  else
    echo "[format] WARN: rustfmt not found, skipping Rust" >&2
  fi
fi

# 5. Shell (shfmt)
mapfile -t SH_FILES < <(filter_files '\.sh$')
if ((${#SH_FILES[@]} > 0)); then
  if command -v shfmt >/dev/null 2>&1; then
    echo "[format] shfmt (${#SH_FILES[@]} Shell files)"
    if [[ "$MODE" == "check" ]]; then
      shfmt -i 2 -ci -d "${SH_FILES[@]}" || rc=1
    else
      shfmt -i 2 -ci -w "${SH_FILES[@]}"
    fi
  else
    echo "[format] WARN: shfmt not found, skipping Shell" >&2
  fi
fi

# 6. CMake (gersemi if available)
mapfile -t CMAKE_FILES < <(filter_files '(^|/)CMakeLists\.txt$|\.cmake$')
if ((${#CMAKE_FILES[@]} > 0)); then
  if command -v gersemi >/dev/null 2>&1; then
    echo "[format] gersemi (${#CMAKE_FILES[@]} CMake files)"
    if [[ "$MODE" == "check" ]]; then
      gersemi --check "${CMAKE_FILES[@]}" || rc=1
    else
      gersemi -i "${CMAKE_FILES[@]}"
    fi
  else
    echo "[format] INFO: gersemi not installed, skipping CMake (${#CMAKE_FILES[@]} files)"
  fi
fi

# 7. TOML (taplo if available)
mapfile -t TOML_FILES < <(filter_files '\.toml$')
if ((${#TOML_FILES[@]} > 0)); then
  if command -v taplo >/dev/null 2>&1; then
    echo "[format] taplo (${#TOML_FILES[@]} TOML files)"
    if [[ "$MODE" == "check" ]]; then
      taplo fmt --check "${TOML_FILES[@]}" || rc=1
    else
      taplo fmt "${TOML_FILES[@]}"
    fi
  else
    echo "[format] INFO: taplo not installed, skipping TOML (${#TOML_FILES[@]} files)"
  fi
fi

# 8. YAML / JSON / Markdown (prettier)
mapfile -t PRETTIER_FILES < <(filter_files '\.(yml|yaml|json|md)$')
if ((${#PRETTIER_FILES[@]} > 0)); then
  if command -v prettier >/dev/null 2>&1; then
    echo "[format] prettier (${#PRETTIER_FILES[@]} YAML/JSON/Markdown files)"
    if [[ "$MODE" == "check" ]]; then
      prettier --check "${PRETTIER_FILES[@]}" || rc=1
    else
      prettier --write --log-level warn "${PRETTIER_FILES[@]}"
    fi
  else
    echo "[format] WARN: prettier not found, skipping YAML/JSON/Markdown" >&2
  fi
fi

if [[ "$MODE" == "check" && "$rc" -ne 0 ]]; then
  echo "[format] FAIL: formatting check failed. Run 'make format'." >&2
  exit 1
fi

echo "[format] OK ($MODE)"
