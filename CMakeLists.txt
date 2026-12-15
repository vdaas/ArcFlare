cmake_minimum_required(VERSION 3.16)
project(ArcFlare VERSION 1.0.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_CXX_STANDARD 20)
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

set(ARCFLARE_MARCH "" CACHE STRING "Target -march flag for Release builds (defaults to native)")

set(ARCFLARE_COMPILE_OPTIONS -Wall -Wextra -Wpedantic)
if(CMAKE_BUILD_TYPE STREQUAL "Release")
  list(APPEND ARCFLARE_COMPILE_OPTIONS -O3 -DNDEBUG -falign-functions=64)
  if(NOT ARCFLARE_MARCH)
    list(APPEND ARCFLARE_COMPILE_OPTIONS -march=native)
  else()
    list(APPEND ARCFLARE_COMPILE_OPTIONS -march=${ARCFLARE_MARCH})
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

target_compile_features(arcflare PUBLIC cxx_std_20)
target_compile_options(arcflare PRIVATE ${ARCFLARE_COMPILE_OPTIONS})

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
  add_subdirectory(cmd)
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
