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
    test_l2_fp16
    test_routing_pq_kernel
    test_routing_pq_store
    test_avq_rpq
    test_index
    test_reorder_stores
    test_insert_batch
    test_insert_sq4u_cand
    test_insert_concurrent
    test_lazy_stores
    test_small_n_batch
    test_rpq_reload
    test_search_invariants
    test_scantier_batch_order_independence
    test_set_index
    test_assert_active
    test_hnsw_upper
    test_hnsw_build
    test_hnsw_upper_native
    test_sq4u_kernel
    test_sq4u
    test_topk_dedup
    test_fuzz_oracle
    test_degenerate_inputs
    test_fuzzfix_b
    test_inner_product
    graft_hnsw_graph
    gen_golden_fixtures
    bench_save_load
    test_golden_fixtures
    test_index_checksum
)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${TEST_SRC}.cpp")
        add_executable(${TEST_SRC} "${TEST_SRC}.cpp")
        target_link_libraries(${TEST_SRC} PRIVATE arcflare)
        target_compile_features(${TEST_SRC} PRIVATE cxx_std_20)
        target_include_directories(${TEST_SRC} PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}"
            "${PROJECT_SOURCE_DIR}/tools"
        )
        # Only self-contained test_* binaries are CTest cases; bench_*/graft_* tools
        # need datasets or arguments.
        if(TEST_SRC MATCHES "^test_")
            # Release adds -DNDEBUG globally, which would turn every assert() in a test into a no-op.
            # Per-target so it never reaches the arcflare library; test_assert_active enforces it.
            target_compile_options(${TEST_SRC} PRIVATE -UNDEBUG)
        endif()
        if(TEST_SRC STREQUAL "test_hnsw_upper" OR TEST_SRC STREQUAL "test_golden_fixtures" OR TEST_SRC STREQUAL "test_index_checksum")
            target_compile_definitions(${TEST_SRC} PRIVATE AF_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
        endif()
        if(TEST_SRC MATCHES "^test_")
            add_test(NAME ${TEST_SRC} COMMAND ${TEST_SRC})
        endif()
        # Seeded differential fuzz (AF_FUZZ_SEED / AF_FUZZ_COUNT / AF_FUZZ_BASE, see the file header); ctest -L fuzz.
        if(TEST_SRC STREQUAL "test_fuzz_oracle")
            set_tests_properties(${TEST_SRC} PROPERTIES LABELS "fuzz" TIMEOUT 600)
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

# HDF5-dependent targets (HDF5_FOUND / HDF5_C_LIBRARIES / HDF5_INCLUDE_DIRS set at root)
if(HDF5_FOUND)
    message(STATUS "HDF5 found: ${HDF5_C_LIBRARIES} -- building HDF5 benchmark and test tools")
    foreach(HDF5_SRC
        build_index
        test_recall_annb
        bench_set_index
        bench_upper_dynamic
        bench_insert
        bench_build
        bench_mixed
        bench_reach_probe
    )
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${HDF5_SRC}.cpp")
            add_executable(${HDF5_SRC} "${HDF5_SRC}.cpp")
            target_include_directories(${HDF5_SRC} PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}"
                "${PROJECT_SOURCE_DIR}/tools"
                ${HDF5_INCLUDE_DIRS}
            )
            target_link_libraries(${HDF5_SRC} PRIVATE arcflare ${HDF5_C_LIBRARIES})
            target_compile_features(${HDF5_SRC} PRIVATE cxx_std_20)
            # test_recall_annb is self-contained (no dataset);
            # the rest are benchmark tools needing HDF5 data files.
            if(HDF5_SRC MATCHES "^test_")
                target_compile_options(${HDF5_SRC} PRIVATE -UNDEBUG)
                add_test(NAME ${HDF5_SRC} COMMAND ${HDF5_SRC})
            endif()
        endif()
    endforeach()
else()
    message(WARNING "HDF5 not found -- skipping HDF5 benchmark and test tools")
endif()
