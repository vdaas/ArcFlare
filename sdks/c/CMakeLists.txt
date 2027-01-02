cmake_minimum_required(VERSION 3.20)
project(arcflare_c LANGUAGES CXX)

include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(ARCFLARE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

find_package(OpenMP QUIET)

include("${ARCFLARE_ROOT}/cmake/ArcFlareSources.cmake")
list(TRANSFORM ARCFLARE_CORE_SOURCES PREPEND "${ARCFLARE_ROOT}/")

add_library(arcflare_c STATIC
  src/arcflare_c.cpp
  ${ARCFLARE_CORE_SOURCES}
)

add_library(arcflare_c_shared SHARED EXCLUDE_FROM_ALL
  src/arcflare_c.cpp
  ${ARCFLARE_CORE_SOURCES}
)
set_target_properties(arcflare_c_shared PROPERTIES
  OUTPUT_NAME arcflare_c
  POSITION_INDEPENDENT_CODE ON
)

set(ARCFLARE_MARCH "" CACHE STRING "Target -march flag (defaults to native)")
if(NOT ARCFLARE_MARCH)
  set(_ARCFLARE_C_MARCH "-march=native")
else()
  set(_ARCFLARE_C_MARCH "-march=${ARCFLARE_MARCH}")
endif()

foreach(_tgt IN ITEMS arcflare_c arcflare_c_shared)
  target_include_directories(${_tgt}
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${ARCFLARE_ROOT}/include"
  )

  target_compile_options(${_tgt} PRIVATE
    -Wall -Wextra -Wpedantic
    $<$<CONFIG:Release,RelWithDebInfo>:-O3>
    $<$<CONFIG:Release,RelWithDebInfo>:-falign-functions=64>
    $<$<CONFIG:Release,RelWithDebInfo>:-fno-math-errno>
    $<$<CONFIG:Release,RelWithDebInfo>:-fno-trapping-math>
    $<$<CONFIG:Release>:-fomit-frame-pointer>
    $<$<CONFIG:Release,RelWithDebInfo>:-fvisibility-inlines-hidden>
    $<$<CONFIG:Release,RelWithDebInfo>:${_ARCFLARE_C_MARCH}>
  )

  target_compile_definitions(${_tgt} PRIVATE
    $<$<CONFIG:Release>:NDEBUG>
  )

  if(OpenMP_CXX_FOUND)
    target_link_libraries(${_tgt} PUBLIC OpenMP::OpenMP_CXX)
  endif()
endforeach()

enable_testing()

option(ARCFLARE_C_BUILD_TESTS "Build C API tests" ON)
if(ARCFLARE_C_BUILD_TESTS)
  add_executable(test_c_set_api tests/test_c_set_api.cpp)
  target_link_libraries(test_c_set_api PRIVATE arcflare_c)
  target_include_directories(test_c_set_api PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_compile_options(test_c_set_api PRIVATE -O2 -march=native -UNDEBUG)
  add_test(NAME test_c_set_api COMMAND test_c_set_api)

  add_executable(test_c_unified_api tests/test_c_unified_api.cpp)
  target_link_libraries(test_c_unified_api PRIVATE arcflare_c)
  target_include_directories(test_c_unified_api PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_compile_options(test_c_unified_api PRIVATE -O2 -march=native -UNDEBUG)
  add_test(NAME test_c_unified_api COMMAND test_c_unified_api)
endif()

install(TARGETS arcflare_c ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES include/arcflare_c.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/arcflare_c.pc.in")
  if(DEFINED PROJECT_VERSION AND NOT PROJECT_VERSION STREQUAL "")
    set(ARCFLARE_C_VERSION "${PROJECT_VERSION}")
  else()
    set(ARCFLARE_C_VERSION "0.1.0")
  endif()
  if(OpenMP_CXX_FOUND)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      set(ARCFLARE_OMP_LINK_FLAG "-lomp")
    else()
      set(ARCFLARE_OMP_LINK_FLAG "-lgomp")
    endif()
  else()
    set(ARCFLARE_OMP_LINK_FLAG "")
  endif()
  if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
    set(ARCFLARE_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
  else()
    set(ARCFLARE_PC_LIBDIR "\${prefix}/${CMAKE_INSTALL_LIBDIR}")
  endif()
  if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
    set(ARCFLARE_PC_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
  else()
    set(ARCFLARE_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
  endif()
  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/arcflare_c.pc.in"
    "${CMAKE_CURRENT_BINARY_DIR}/arcflare_c.pc"
    @ONLY
  )
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/arcflare_c.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
  )
endif()
