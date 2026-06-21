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
# Optional feature flags
# ---------------------------------------------------------------------------
option(AF_SOAR "Enable SOAR spilled orthogonality-amplified residual multi-assignment" OFF)
if(AF_SOAR)
  add_compile_definitions(AF_SOAR)
endif()

option(AF_LVQ "Enable LVQ-8: encode centroid residual instead of full xrot in SQ8" OFF)
if(AF_LVQ)
  add_compile_definitions(AF_LVQ)
endif()

option(AF_BATCH_LOW_DIM "Enable BeamPool batch routing for d_eff<128 (experimental)" OFF)
if(AF_BATCH_LOW_DIM)
  add_compile_definitions(AF_BATCH_LOW_DIM)
endif()

# Search code-path flags (compile-time; default ON flags must be explicitly set here).
option(AF_BATCH_ROUTING  "K=16 RoutingPQ vpshufb batch scoring (primary high-QPS path)"   ON)
if(AF_BATCH_ROUTING)
  add_compile_definitions(AF_BATCH_ROUTING)
endif()
option(AF_DIST_LUT       "Accumulate L2² directly into LUT (no per-neighbor norm gather)" ON)
if(AF_DIST_LUT)
  add_compile_definitions(AF_DIST_LUT)
endif()
option(AF_USE_GLOBAL_ROUTING "Use K=256 global PQ for coarse routing instead of RoutingPQ" OFF)
if(AF_USE_GLOBAL_ROUTING)
  add_compile_definitions(AF_USE_GLOBAL_ROUTING)
endif()
option(AF_SQ8            "SQ8 symmetric int8 routing in beam loop"                          OFF)
if(AF_SQ8)
  add_compile_definitions(AF_SQ8)
endif()
option(AF_GRAPH_ENTRY    "Skip cluster seeding; use entry_points_ directly"                 OFF)
if(AF_GRAPH_ENTRY)
  add_compile_definitions(AF_GRAPH_ENTRY)
endif()
option(AF_VERSIONED_VIS  "Versioned uint16 visited array instead of bitset"                 OFF)
if(AF_VERSIONED_VIS)
  add_compile_definitions(AF_VERSIONED_VIS)
endif()
option(AF_SEED_CAP_TOPK  "Top-k seed selection per cluster via nth_element"                 OFF)
if(AF_SEED_CAP_TOPK)
  add_compile_definitions(AF_SEED_CAP_TOPK)
endif()
option(AF_BQ_BEAM        "BQ global-sign Hamming beam mode"                                 OFF)
if(AF_BQ_BEAM)
  add_compile_definitions(AF_BQ_BEAM)
endif()
option(AF_FP16_BEAM      "FP16 exact distance for early-termination gate"                   OFF)
if(AF_FP16_BEAM)
  add_compile_definitions(AF_FP16_BEAM)
endif()
option(AF_PACKED         "Cache-aligned packed node overlay for beam search"                OFF)
if(AF_PACKED)
  add_compile_definitions(AF_PACKED)
endif()
option(AF_SQ4            "4-bit nibble-packed SQ4 quantised beam search"                    OFF)
if(AF_SQ4)
  add_compile_definitions(AF_SQ4)
endif()

option(AF_SQ2            "2-bit packed SQ2 quantised beam search"                           OFF)
if(AF_SQ2)
  add_compile_definitions(AF_SQ2)
endif()

option(AF_BAPQ           "Variance-based dimension permutation for RoutingPQ subspaces"      OFF)
if(AF_BAPQ)
  add_compile_definitions(AF_BAPQ)
endif()

option(AF_SAQ            "Per-subspace OPQ/PCA rotation for RoutingPQ (SAQ-inspired)"        OFF)
if(AF_SAQ)
  add_compile_definitions(AF_SAQ)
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
  add_subdirectory(tests)
endif()

# ---------------------------------------------------------------------------
# Install rules
# ---------------------------------------------------------------------------
install(TARGETS arcflare
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/arcflare DESTINATION include)
