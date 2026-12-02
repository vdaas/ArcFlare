cmake_minimum_required(VERSION 3.16)
project(ArcFlare VERSION 1.0.0 LANGUAGES CXX)

# ---------------------------------------------------------------------------
# C++ standard
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------------------------------------------------------------------------
# Build type default
# ---------------------------------------------------------------------------
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---------------------------------------------------------------------------
# Compiler options
# ---------------------------------------------------------------------------
add_compile_options(-Wall -Wextra -Wpedantic)
if(CMAKE_BUILD_TYPE STREQUAL "Release")
  add_compile_options(-O3 -DNDEBUG)
  # AVX2 by default; override with -DARCFLARE_MARCH=... cmake arg
  if(NOT ARCFLARE_MARCH)
    add_compile_options(-march=native)
  else()
    add_compile_options(-march=${ARCFLARE_MARCH})
  endif()
endif()

# ---------------------------------------------------------------------------
# Optional: AF_PROFILE diagnostic timers
# ---------------------------------------------------------------------------
option(AF_PROFILE "Enable per-region search diagnostic timers" OFF)
if(AF_PROFILE)
  add_compile_definitions(AF_PROFILE)
endif()

# ---------------------------------------------------------------------------
# Search code-path flags (compile-time; ON = benchmark-validated default)
# ---------------------------------------------------------------------------
option(AF_BATCH_ROUTING  "K=16 RoutingPQ vpshufb batch scoring (primary high-QPS path)"   ON)
if(AF_BATCH_ROUTING)
  add_compile_definitions(AF_BATCH_ROUTING)
endif()
option(AF_DIST_LUT       "Accumulate L2² directly into LUT (no per-neighbor norm gather)" ON)
if(AF_DIST_LUT)
  add_compile_definitions(AF_DIST_LUT)
endif()
option(AF_FP16_BEAM      "FP16 exact distance for early-termination gate"                   ON)
if(AF_FP16_BEAM)
  add_compile_definitions(AF_FP16_BEAM)
endif()
option(AF_BAPQ           "Variance-based dimension permutation for RoutingPQ subspaces"      ON)
if(AF_BAPQ)
  add_compile_definitions(AF_BAPQ)
endif()
option(AF_SAQ            "Per-subspace OPQ/PCA rotation for RoutingPQ (SAQ-inspired)"        ON)
if(AF_SAQ)
  add_compile_definitions(AF_SAQ)
endif()

# Alternative beam modes (off by default; benchmarked primarily with AF_FP16_BEAM=ON).
# Useful when raw_flat_ is unavailable or memory bandwidth is the bottleneck
# (e.g. GIST-960: SQ2 yields ~+69% QPS vs RoutingPQ when AF_FP16_BEAM=OFF).
option(AF_SQ8 "SQ8 symmetric int8 routing in beam loop" OFF)
if(AF_SQ8)
  add_compile_definitions(AF_SQ8)
endif()
option(AF_SQ4 "4-bit nibble-packed SQ4 beam search (L2 only; 4× less DRAM than fp16)" OFF)
if(AF_SQ4)
  add_compile_definitions(AF_SQ4)
endif()
option(AF_SQ2 "2-bit SQ2 beam search (L2 only; 8× less DRAM; requires routing_pq_m>=32)" OFF)
if(AF_SQ2)
  add_compile_definitions(AF_SQ2)
endif()

# ---------------------------------------------------------------------------
# OpenMP (optional but recommended for searchBatch / build parallelism)
# ---------------------------------------------------------------------------
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  message(STATUS "OpenMP found: ${OpenMP_CXX_VERSION}")
else()
  message(WARNING "OpenMP not found — parallel builds will be single-threaded")
endif()

# ---------------------------------------------------------------------------
# Core library target: arcflare
# ---------------------------------------------------------------------------
add_library(arcflare STATIC
  src/Index.cpp
  src/ScanTier.cpp
  src/SetIndex.cpp
)

target_include_directories(arcflare
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_features(arcflare PUBLIC cxx_std_20)

if(OpenMP_CXX_FOUND)
  target_link_libraries(arcflare PUBLIC OpenMP::OpenMP_CXX)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
option(ARCFLARE_BUILD_TESTS "Build ArcFlare test executables" ON)
if(ARCFLARE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

add_subdirectory(cmd)

# ---------------------------------------------------------------------------
# Install rules
# ---------------------------------------------------------------------------
install(TARGETS arcflare
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/arcflare DESTINATION include)
