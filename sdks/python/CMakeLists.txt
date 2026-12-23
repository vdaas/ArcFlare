cmake_minimum_required(VERSION 3.20)
project(arcflare_python LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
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
if(Python_VERSION VERSION_GREATER_EQUAL "3.12")
  set(_ARCFLARE_NB_ABI STABLE_ABI)
else()
  set(_ARCFLARE_NB_ABI "")
endif()

include("${ARCFLARE_ROOT}/cmake/ArcFlareSources.cmake")
list(TRANSFORM ARCFLARE_CORE_SOURCES PREPEND "${ARCFLARE_ROOT}/")

option(ARCFLARE_ENABLE_LTO "Enable LTO for Python extension" OFF)
set(_ARCFLARE_NB_LTO "")
if(ARCFLARE_ENABLE_LTO)
  set(_ARCFLARE_NB_LTO LTO)
endif()

nanobind_add_module(arcflare_ext
  NOMINSIZE
  NB_DOMAIN arcflare
  ${_ARCFLARE_NB_LTO}
  ${_ARCFLARE_NB_ABI}
  src/arcflare_binding.cpp
  ${ARCFLARE_CORE_SOURCES}
)

target_include_directories(arcflare_ext PRIVATE
  "${ARCFLARE_ROOT}/include"
)

set(ARCFLARE_MARCH "" CACHE STRING "Target -march flag (defaults to native)")
if(NOT ARCFLARE_MARCH)
  set(_ARCFLARE_PY_MARCH "-march=native")
else()
  set(_ARCFLARE_PY_MARCH "-march=${ARCFLARE_MARCH}")
endif()

target_compile_options(arcflare_ext PRIVATE
  -Wall -Wextra
  $<$<CONFIG:Release,RelWithDebInfo>:-O3>
  $<$<CONFIG:Release,RelWithDebInfo>:-falign-functions=64>
  $<$<CONFIG:Release,RelWithDebInfo>:-fno-math-errno>
  $<$<CONFIG:Release,RelWithDebInfo>:-fno-trapping-math>
  $<$<CONFIG:Release>:-fomit-frame-pointer>
  $<$<CONFIG:Release,RelWithDebInfo>:-fno-semantic-interposition>
  $<$<CONFIG:Release,RelWithDebInfo>:-fvisibility=hidden>
  $<$<CONFIG:Release,RelWithDebInfo>:-fvisibility-inlines-hidden>
  $<$<CONFIG:Release,RelWithDebInfo>:${_ARCFLARE_PY_MARCH}>
  $<$<CONFIG:Release>:-DNDEBUG>
)

if(OpenMP_CXX_FOUND)
  target_link_libraries(arcflare_ext PRIVATE OpenMP::OpenMP_CXX)
endif()

# ---------------------------------------------------------------------------
# Install the extension into the wheel root so it is importable as
# `import arcflare_ext` directly (scikit-build-core picks up DESTINATION .)
# ---------------------------------------------------------------------------
install(TARGETS arcflare_ext LIBRARY DESTINATION .)
