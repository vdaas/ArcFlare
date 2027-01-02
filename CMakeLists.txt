cmake_minimum_required(VERSION 3.20)
project(ArcFlare VERSION 0.1.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_ARCFLARE_TOP_LEVEL ON)
else()
  set(_ARCFLARE_TOP_LEVEL OFF)
endif()

if(_ARCFLARE_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(ARCFLARE_MARCH "" CACHE STRING "Target -march flag for Release/RelWithDebInfo builds (defaults to native)")
option(ARCFLARE_ENABLE_LTO "Enable LTO/ThinLTO for Release/RelWithDebInfo builds" OFF)
option(ARCFLARE_PREFER_512 "Prefer 512-bit vector width on AVX-512 targets" OFF)
option(ARCFLARE_DISABLE_SIMD "Disable explicit SIMD kernels (for non-SIMD benchmarking)" OFF)

if(NOT ARCFLARE_MARCH)
  set(_ARCFLARE_MARCH_FLAG "-march=native")
else()
  set(_ARCFLARE_MARCH_FLAG "-march=${ARCFLARE_MARCH}")
endif()

set(ARCFLARE_COMPILE_OPTIONS
  -Wall -Wextra -Wpedantic
  $<$<CONFIG:Release,RelWithDebInfo>:-O3>
  $<$<CONFIG:Release,RelWithDebInfo>:-falign-functions=64>
  $<$<CONFIG:Release,RelWithDebInfo>:-fno-math-errno>
  $<$<CONFIG:Release>:-fomit-frame-pointer>
  $<$<CONFIG:Release,RelWithDebInfo>:-fvisibility-inlines-hidden>
  $<$<CONFIG:Release,RelWithDebInfo>:${_ARCFLARE_MARCH_FLAG}>
  $<$<CONFIG:Release>:-DNDEBUG>
)
if(NOT ARCFLARE_DISABLE_SIMD)
  list(APPEND ARCFLARE_COMPILE_OPTIONS $<$<CONFIG:Release,RelWithDebInfo>:-fno-trapping-math>)
endif()
if(ARCFLARE_PREFER_512)
  list(APPEND ARCFLARE_COMPILE_OPTIONS $<$<CONFIG:Release,RelWithDebInfo>:-mprefer-vector-width=512>)
endif()
if(ARCFLARE_ENABLE_LTO)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    list(APPEND ARCFLARE_COMPILE_OPTIONS $<$<CONFIG:Release,RelWithDebInfo>:-flto=thin>)
  else()
    list(APPEND ARCFLARE_COMPILE_OPTIONS $<$<CONFIG:Release,RelWithDebInfo>:-flto=auto> $<$<CONFIG:Release,RelWithDebInfo>:-ffat-lto-objects>)
  endif()
endif()

find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  message(STATUS "OpenMP found: ${OpenMP_CXX_VERSION}")
else()
  message(WARNING "OpenMP not found — parallel builds will be single-threaded")
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ArcFlareSources.cmake")

add_library(arcflare STATIC ${ARCFLARE_CORE_SOURCES})
add_library(arcflare::arcflare ALIAS arcflare)

target_include_directories(arcflare
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_compile_features(arcflare PUBLIC cxx_std_23)
target_compile_options(arcflare PRIVATE ${ARCFLARE_COMPILE_OPTIONS})
if(ARCFLARE_DISABLE_SIMD)
  target_compile_definitions(arcflare PUBLIC ARCFLARE_DISABLE_SIMD)
endif()
if(ARCFLARE_ENABLE_LTO)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_link_options(arcflare INTERFACE $<$<CONFIG:Release,RelWithDebInfo>:-flto=thin>)
  else()
    target_link_options(arcflare INTERFACE $<$<CONFIG:Release,RelWithDebInfo>:-flto=auto>)
  endif()
endif()

if(OpenMP_CXX_FOUND)
  target_link_libraries(arcflare PUBLIC OpenMP::OpenMP_CXX)
endif()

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

option(ARCFLARE_BUILD_TESTS "Build ArcFlare test executables" ${_ARCFLARE_TOP_LEVEL})
if(ARCFLARE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

option(ARCFLARE_BUILD_CLI "Build ArcFlare CLI binary" ${_ARCFLARE_TOP_LEVEL})
if(ARCFLARE_BUILD_CLI)
  option(ARCFLARE_CLI_ENABLE_HDF5 "Enable HDF5 dataset support in arcflare CLI when available" ON)
  add_subdirectory(cmd)
endif()

option(ARCFLARE_BUILD_C_API "Build ArcFlare C API static library" OFF)
if(ARCFLARE_BUILD_C_API)
  set(ARCFLARE_C_BUILD_TESTS ${ARCFLARE_BUILD_TESTS} CACHE BOOL "Build C API tests" FORCE)
  add_subdirectory(sdks/c)
endif()

install(TARGETS arcflare
  EXPORT ArcFlareTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)
install(DIRECTORY include/arcflare DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT ArcFlareTargets
  FILE ArcFlareTargets.cmake
  NAMESPACE arcflare::
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/ArcFlare"
)
configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ArcFlareConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/ArcFlareConfig.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/ArcFlare"
)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/ArcFlareConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/ArcFlareConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/ArcFlareConfigVersion.cmake"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/ArcFlare"
)
