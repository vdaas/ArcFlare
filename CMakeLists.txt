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
