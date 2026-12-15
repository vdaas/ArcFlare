cmake_minimum_required(VERSION 3.16)
project(arcflare_c LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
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

target_include_directories(arcflare_c
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${ARCFLARE_ROOT}/include"
)

target_compile_options(arcflare_c PRIVATE
  -O3 -march=native -Wall -Wextra
)

target_compile_definitions(arcflare_c PRIVATE
  NDEBUG
)

if(OpenMP_CXX_FOUND)
  target_link_libraries(arcflare_c PUBLIC OpenMP::OpenMP_CXX)
endif()

enable_testing()

option(ARCFLARE_C_BUILD_TESTS "Build C API tests" ON)
if(ARCFLARE_C_BUILD_TESTS)
  add_executable(test_c_api tests/test_c_api.cpp)
  target_link_libraries(test_c_api PRIVATE arcflare_c)
  target_include_directories(test_c_api PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_compile_options(test_c_api PRIVATE -O2 -march=native -UNDEBUG)
  add_test(NAME test_c_api COMMAND test_c_api)

  add_executable(test_c_set_api tests/test_c_set_api.cpp)
  target_link_libraries(test_c_set_api PRIVATE arcflare_c)
  target_include_directories(test_c_set_api PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_compile_options(test_c_set_api PRIVATE -O2 -march=native -UNDEBUG)
  add_test(NAME test_c_set_api COMMAND test_c_set_api)
endif()

install(TARGETS arcflare_c ARCHIVE DESTINATION lib)
install(FILES include/arcflare_c.h DESTINATION include)
