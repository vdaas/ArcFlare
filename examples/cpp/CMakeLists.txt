cmake_minimum_required(VERSION 3.20)
project(arcflare_examples LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ARCFLARE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ARCFLARE_BUILD_CLI OFF CACHE BOOL "" FORCE)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../.." arcflare_core)

foreach(EX quickstart hamming_binary advanced_ood_dynamic filtered_search)
    add_executable(${EX} "${EX}.cpp")
    target_link_libraries(${EX} PRIVATE arcflare::arcflare)
    target_compile_options(${EX} PRIVATE -O3 -march=native)
endforeach()
