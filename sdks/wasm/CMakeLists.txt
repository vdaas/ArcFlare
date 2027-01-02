cmake_minimum_required(VERSION 3.20)
project(arcflare_wasm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(ARCFLARE_WASM_PTHREADS "Build with Emscripten pthreads (requires COOP/COEP SharedArrayBuffer)" OFF)

set(ARCFLARE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
include("${ARCFLARE_ROOT}/cmake/ArcFlareSources.cmake")
list(TRANSFORM ARCFLARE_CORE_SOURCES PREPEND "${ARCFLARE_ROOT}/")

if(ARCFLARE_WASM_PTHREADS)
  set(_AF_TARGET arcflare-threads)
else()
  set(_AF_TARGET arcflare)
endif()

add_executable(${_AF_TARGET}
  src/arcflare_wasm.cpp
  ${ARCFLARE_CORE_SOURCES}
)

target_include_directories(${_AF_TARGET} PRIVATE
  "${ARCFLARE_ROOT}/include"
)

set(_AF_WASM_COMPILE_FLAGS
  -O3
  -msimd128
  -fno-math-errno
  -fno-trapping-math
  -fvisibility=hidden
  -fexceptions
  -DNDEBUG
)

set(_AF_WASM_LINK_FLAGS
  -O3
  -msimd128
  -fexceptions
  -sDISABLE_EXCEPTION_CATCHING=0
  -sMODULARIZE=1
  -sEXPORT_ES6=1
  -sALLOW_MEMORY_GROWTH=1
  -sINITIAL_MEMORY=33554432
  -sMAXIMUM_MEMORY=2147483648
  -sENVIRONMENT=web,webview,worker,node
  -sFILESYSTEM=1
  -sSTACK_SIZE=2097152
  "-sEXPORTED_RUNTIME_METHODS=['HEAPU8','HEAPU32','HEAPF32','HEAP64','UTF8ToString','stringToUTF8','lengthBytesUTF8']"
  "-sEXPORTED_FUNCTIONS=['_malloc','_free','_af_wasm_last_error','_af_wasm_has_simd128','_af_wasm_has_pthreads','_af_wasm_create','_af_wasm_free','_af_wasm_size','_af_wasm_dim','_af_wasm_metric','_af_wasm_resolved_quantization','_af_wasm_build_f32','_af_wasm_build_u8','_af_wasm_build_binary','_af_wasm_build_ood_f32','_af_wasm_build_ood_u8','_af_wasm_insert','_af_wasm_insert_batch','_af_wasm_insert_binary','_af_wasm_update','_af_wasm_update_binary','_af_wasm_remove','_af_wasm_flush','_af_wasm_rebalance','_af_wasm_query_flat','_af_wasm_query_batch_flat','_af_wasm_query_binary_flat','_af_wasm_query_binary_batch_flat','_af_wasm_set_attr_int','_af_wasm_set_attr_double','_af_wasm_set_attr_str','_af_wasm_remove_attrs','_af_wasm_filter_free','_af_wasm_filter_eq_int','_af_wasm_filter_eq_double','_af_wasm_filter_eq_str','_af_wasm_filter_ne_int','_af_wasm_filter_ne_double','_af_wasm_filter_ne_str','_af_wasm_filter_lt_int','_af_wasm_filter_lt_double','_af_wasm_filter_le_int','_af_wasm_filter_le_double','_af_wasm_filter_gt_int','_af_wasm_filter_gt_double','_af_wasm_filter_ge_int','_af_wasm_filter_ge_double','_af_wasm_filter_between_int','_af_wasm_filter_between_double','_af_wasm_filter_in_int','_af_wasm_filter_in_double','_af_wasm_filter_in_str','_af_wasm_filter_and','_af_wasm_filter_or','_af_wasm_filter_not','_af_wasm_query_filter_flat','_af_wasm_query_batch_filter_flat','_af_wasm_query_binary_filter_flat','_af_wasm_query_binary_batch_filter_flat','_af_wasm_query_bitset_flat','_af_wasm_query_batch_bitset_flat','_af_wasm_query_binary_bitset_flat','_af_wasm_query_binary_batch_bitset_flat','_af_wasm_save_bytes','_af_wasm_load_bytes','_af_wasm_set_new','_af_wasm_set_free','_af_wasm_set_build','_af_wasm_set_search','_af_wasm_set_size']"
)

if(ARCFLARE_WASM_PTHREADS)
  list(APPEND _AF_WASM_COMPILE_FLAGS -pthread)
  list(APPEND _AF_WASM_LINK_FLAGS
    -pthread
    -sPTHREAD_POOL_SIZE=0
    -sALLOW_MEMORY_GROWTH=1
  )
endif()

target_compile_options(${_AF_TARGET} PRIVATE ${_AF_WASM_COMPILE_FLAGS})
target_link_options(${_AF_TARGET} PRIVATE ${_AF_WASM_LINK_FLAGS})

set_target_properties(${_AF_TARGET} PROPERTIES
  SUFFIX ".mjs"
)
