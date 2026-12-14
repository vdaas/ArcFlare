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
  src/SmallN.cpp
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
# HDF5 (optional, shared by HDF5 test/benchmark tools and CLI)
# ---------------------------------------------------------------------------
find_package(HDF5 QUIET COMPONENTS C)
if(NOT HDF5_FOUND)
  find_library(HDF5_C_LIB NAMES hdf5 hdf5_serial hdf5-serial)
  if(HDF5_C_LIB)
    set(HDF5_C_LIBRARIES ${HDF5_C_LIB})
    set(HDF5_INCLUDE_DIRS "/usr/include" "/usr/include/hdf5/serial")
    set(HDF5_FOUND TRUE)
  endif()
endif()
if(HDF5_FOUND)
  message(STATUS "HDF5 found: ${HDF5_C_LIBRARIES}")
endif()

# ---------------------------------------------------------------------------
# Tests & CLI
# ---------------------------------------------------------------------------
option(ARCFLARE_BUILD_TESTS "Build ArcFlare test executables" ON)
if(ARCFLARE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

option(ARCFLARE_BUILD_CLI "Build ArcFlare CLI binary" ON)
if(ARCFLARE_BUILD_CLI)
  add_subdirectory(cmd)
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
