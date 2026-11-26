cmake_minimum_required(VERSION 3.16)

# Unit tests (no HDF5 required)
foreach(TEST_SRC
    test_sign_distance
    test_sign_quantizer
    test_soa_graph
    test_overflow_edges
    test_alpha_rng
    test_beam_searcher
    test_vector_record
    test_fp16_encode
    test_srht
    test_kmeans
    test_pca
    test_asym_dist
    test_rabitq_x0
    test_rabitq_ext
    bench_rabitq_ext
    test_implicit_rerank
    test_l2_fp16
    test_routing_pq_kernel
    test_routing_pq_deferred_maskshift
    test_routing_pq_store
    test_avq_rpq
    test_index
    test_reorder_stores
    test_insert_batch_encode
    test_rpqless_search
    test_insert_batch_backlinks
    test_prefetch_tune
    test_scantier_batch_order_independence
    test_search_ctx_reuse
    test_set_index
    test_assert_active
    test_qcb_regression
    test_qcb_invariance
    test_qcb_stats
    test_qcb_rpq
    test_sq4_layout
    test_seed_cap
    test_hnsw_upper
    test_sq4u_kernel
    test_sq4u
    test_topk_dedup
    test_inner_product
    gen_sq4sq2
    graft_hnsw_graph
)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${TEST_SRC}.cpp")
        add_executable(${TEST_SRC} "${TEST_SRC}.cpp")
        target_link_libraries(${TEST_SRC} PRIVATE arcflare)
        target_compile_features(${TEST_SRC} PRIVATE cxx_std_20)
        target_include_directories(${TEST_SRC} PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        # Only self-contained test_* binaries are CTest cases; bench_*/gen_*/
        # graft_* tools need datasets or arguments.
        if(TEST_SRC MATCHES "^test_")
            # Release adds -DNDEBUG globally, which would turn every assert() in a test into a no-op.
            # Per-target so it never reaches the arcflare library; test_assert_active enforces it.
            target_compile_options(${TEST_SRC} PRIVATE -UNDEBUG)
        endif()
        if(TEST_SRC STREQUAL "test_hnsw_upper")
            target_compile_definitions(${TEST_SRC} PRIVATE AF_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
        endif()
        if(TEST_SRC STREQUAL "test_qcb_regression")
            # Golden path is compiled in (not argv): the CI SDE runner executes `.command[0]` only.
            # Exit 77 = golden recorded under another build fingerprint -> SKIP (see the test header).
            target_compile_definitions(${TEST_SRC} PRIVATE
                QCB_GOLDEN_PATH="${CMAKE_CURRENT_SOURCE_DIR}/golden/qcb_regression.golden")
            add_test(NAME ${TEST_SRC} COMMAND ${TEST_SRC})
            set_tests_properties(${TEST_SRC} PROPERTIES SKIP_RETURN_CODE 77)
        elseif(TEST_SRC MATCHES "^test_")
            add_test(NAME ${TEST_SRC} COMMAND ${TEST_SRC})
            if(TEST_SRC STREQUAL "test_hnsw_upper" OR TEST_SRC STREQUAL "test_sq4u" OR
               TEST_SRC STREQUAL "test_sq4_layout" OR TEST_SRC STREQUAL "test_seed_cap")
                # exit 77 = SQ4-dependent parts skipped (AF_SQ4=OFF); for test_hnsw_upper the parse/remap/persistence parts still ran.
                set_tests_properties(${TEST_SRC} PROPERTIES SKIP_RETURN_CODE 77)
            endif()
        endif()
    endif()
endforeach()

# The SIMD kernel is selected by __AVX2__ in Sq4u.hpp; no ctest otherwise compiles the scalar fallback. Same source, built
# with -mno-avx2 (appended after the directory-wide -march=native, so it wins) and AF_EXPECT_SCALAR_ISA (asserts "scalar").
# Header-only dependency: do not link `arcflare` (its interface flags must not re-enable AVX2).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_sq4u_kernel.cpp")
    add_executable(test_sq4u_kernel_scalar test_sq4u_kernel.cpp)
    target_include_directories(test_sq4u_kernel_scalar PRIVATE "${PROJECT_SOURCE_DIR}/include")
    target_compile_features(test_sq4u_kernel_scalar PRIVATE cxx_std_20)
    target_compile_options(test_sq4u_kernel_scalar PRIVATE -UNDEBUG -mno-avx2)
    target_compile_definitions(test_sq4u_kernel_scalar PRIVATE AF_EXPECT_SCALAR_ISA)
    add_test(NAME test_sq4u_kernel_scalar COMMAND test_sq4u_kernel_scalar)
endif()

# HDF5-dependent targets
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
    message(STATUS "HDF5 found: ${HDF5_C_LIBRARIES} -- building ann_bench and related tools")
    foreach(HDF5_SRC
        ann_bench
        build_index
        test_fvecs_io
        test_recall_annb
        bench_fp16_early_exit
        bench_aniso_rpq
        bench_finger
        dyn_update_bench
        bench_set_index
        bench_sq4u_gates
    )
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${HDF5_SRC}.cpp")
            add_executable(${HDF5_SRC} "${HDF5_SRC}.cpp")
            target_include_directories(${HDF5_SRC} PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}"
                ${HDF5_INCLUDE_DIRS}
            )
            target_link_libraries(${HDF5_SRC} PRIVATE arcflare ${HDF5_C_LIBRARIES})
            target_compile_features(${HDF5_SRC} PRIVATE cxx_std_20)
            if(AF_PROFILE)
                target_compile_definitions(${HDF5_SRC} PRIVATE AF_PROFILE)
            endif()
            # test_fvecs_io / test_recall_annb are self-contained (no dataset);
            # the rest are benchmark tools needing HDF5 data files.
            if(HDF5_SRC MATCHES "^test_")
                target_compile_options(${HDF5_SRC} PRIVATE -UNDEBUG)
                add_test(NAME ${HDF5_SRC} COMMAND ${HDF5_SRC})
            endif()
        endif()
    endforeach()
else()
    message(WARNING "HDF5 not found -- skipping ann_bench and related tools")
endif()
