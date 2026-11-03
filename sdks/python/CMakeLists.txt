cmake_minimum_required(VERSION 3.17)
project(arcflare_python LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------------------------------------------------------------------------
# Find Python and nanobind
# ---------------------------------------------------------------------------
find_package(Python 3.8 REQUIRED COMPONENTS Interpreter Development.Module)

# Support pip-installed nanobind (python -m nanobind --cmake_dir)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE _NB_CMAKE_DIR
  ERROR_QUIET
)
if(_NB_CMAKE_DIR)
  list(APPEND CMAKE_PREFIX_PATH "${_NB_CMAKE_DIR}")
endif()
find_package(nanobind CONFIG REQUIRED)

# ---------------------------------------------------------------------------
# OpenMP (optional)
# ---------------------------------------------------------------------------
find_package(OpenMP QUIET)

# ---------------------------------------------------------------------------
# Build flags: match parent CMakeLists.txt
# ---------------------------------------------------------------------------
set(ARCFLARE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---------------------------------------------------------------------------
# nanobind extension: arcflare_ext
# ---------------------------------------------------------------------------
nanobind_add_module(arcflare_ext
  STABLE_ABI
  src/arcflare_binding.cpp
  "${ARCFLARE_ROOT}/src/Index.cpp"
  "${ARCFLARE_ROOT}/src/ScanTier.cpp"
  "${ARCFLARE_ROOT}/src/SetIndex.cpp"
)

target_include_directories(arcflare_ext PRIVATE
  "${ARCFLARE_ROOT}/include"
)

target_compile_options(arcflare_ext PRIVATE
  -O3 -DNDEBUG -march=native
  -Wall -Wextra
)

# Search code-path flags (mirror parent CMakeLists.txt options)
option(AF_BATCH_ROUTING  "K=16 RoutingPQ vpshufb batch scoring (default ON)" ON)
option(AF_DIST_LUT       "Accumulate L2² directly into LUT (default ON)" ON)
option(AF_FP16_BEAM      "FP16 exact distance for early-termination gate" ON)
option(AF_BAPQ           "Variance-based dimension permutation for RoutingPQ subspaces" ON)
option(AF_SAQ            "Per-subspace OPQ/PCA rotation for RoutingPQ (SAQ-inspired)" ON)
option(AF_SQ8            "SQ8 symmetric int8 routing in beam loop" OFF)
option(AF_SQ4            "4-bit nibble-packed SQ4 beam search (L2 only)" OFF)
option(AF_SQ2            "2-bit SQ2 beam search (L2 only; requires routing_pq_m>=32)" OFF)

foreach(_flag AF_BATCH_ROUTING AF_DIST_LUT AF_FP16_BEAM AF_BAPQ AF_SAQ AF_SQ8 AF_SQ4 AF_SQ2)
  if(${_flag})
    target_compile_definitions(arcflare_ext PRIVATE ${_flag})
  endif()
endforeach()

if(OpenMP_CXX_FOUND)
  target_link_libraries(arcflare_ext PRIVATE OpenMP::OpenMP_CXX)
endif()

# ---------------------------------------------------------------------------
# Install the extension into the wheel root so it is importable as
# `import arcflare_ext` directly (scikit-build-core picks up DESTINATION .)
# ---------------------------------------------------------------------------
install(TARGETS arcflare_ext LIBRARY DESTINATION .)
