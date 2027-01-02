# Unit tests (no HDF5 required)
set(ARCFLARE_UNIT_TESTS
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
    test_index
    test_reorder_stores
    test_insert_batch
    test_insert_sq4u_cand
    test_insert_concurrent
    test_lazy_stores
    test_small_n_batch
    test_search_invariants
    test_set_index
    test_sparse_index
    test_assert_active
    test_hnsw_upper
    test_hnsw_build
    test_hnsw_upper_native
    test_sq4u_kernel
    test_sq4u
    test_sq4u_highd_coloc
    test_sq42u_turbo
    test_pdsq8_coloc
    test_sq4u_outlier_split
    test_topk_dedup
    test_fuzz_oracle
    test_degenerate_inputs
    test_fuzzfix_b
    test_inner_product
    test_golden_fixtures
    test_index_checksum
    test_milestone2_mem_dyn
    test_milestone3_dynamic
    test_phase1_fast_dynamic
    test_phase2_paged_ebr
    test_phase3_rabitq_kernel
    test_rabitq_fastloop
    test_rabitqfs_parity
    test_binary_index
    test_vibe_opts
    test_unified_index
    test_rerank_fp32
    test_filter_kernel
    test_filtered_search
    test_filtered_dynamic
    test_persistence_flush_update
)

set(ARCFLARE_HELPER_TOOLS
    gen_golden_fixtures
    bench_save_load
)

foreach(TEST_SRC ${ARCFLARE_UNIT_TESTS})
    add_executable(${TEST_SRC} "${TEST_SRC}.cpp")
    target_link_libraries(${TEST_SRC} PRIVATE arcflare::arcflare)
    target_include_directories(${TEST_SRC} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${PROJECT_SOURCE_DIR}/tools"
    )
    # Release adds -DNDEBUG, which would turn every assert() in a test into a no-op.
    # Per-target so it never reaches the arcflare library; test_assert_active enforces it.
    target_compile_options(${TEST_SRC} PRIVATE ${ARCFLARE_COMPILE_OPTIONS} -UNDEBUG)
    if(TEST_SRC STREQUAL "test_hnsw_upper" OR TEST_SRC STREQUAL "test_golden_fixtures" OR TEST_SRC STREQUAL "test_index_checksum")
        target_compile_definitions(${TEST_SRC} PRIVATE AF_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
    endif()
    add_test(NAME ${TEST_SRC} COMMAND ${TEST_SRC})
    # Seeded differential fuzz (AF_FUZZ_SEED / AF_FUZZ_COUNT / AF_FUZZ_BASE, see the file header); ctest -L fuzz.
    if(TEST_SRC STREQUAL "test_fuzz_oracle")
        set_tests_properties(${TEST_SRC} PROPERTIES LABELS "fuzz" TIMEOUT 600)
    endif()
endforeach()

foreach(TOOL_SRC ${ARCFLARE_HELPER_TOOLS})
    add_executable(${TOOL_SRC} "${TOOL_SRC}.cpp")
    target_link_libraries(${TOOL_SRC} PRIVATE arcflare::arcflare)
    target_include_directories(${TOOL_SRC} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${PROJECT_SOURCE_DIR}/tools"
    )
    target_compile_options(${TOOL_SRC} PRIVATE ${ARCFLARE_COMPILE_OPTIONS})
endforeach()

# Scalar fallback kernel verification (x86-64 only, compiled without `arcflare` so AVX2 flags do not leak).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|i[3-6]86)$")
    add_executable(test_sq4u_kernel_scalar test_sq4u_kernel.cpp)
    target_include_directories(test_sq4u_kernel_scalar PRIVATE "${PROJECT_SOURCE_DIR}/include")
    target_compile_features(test_sq4u_kernel_scalar PRIVATE cxx_std_23)
    target_compile_options(test_sq4u_kernel_scalar PRIVATE ${ARCFLARE_COMPILE_OPTIONS} -UNDEBUG -mno-avx2)
    target_compile_definitions(test_sq4u_kernel_scalar PRIVATE AF_EXPECT_SCALAR_ISA)
    add_test(NAME test_sq4u_kernel_scalar COMMAND test_sq4u_kernel_scalar)

    add_executable(test_phase3_rabitq_scalar test_phase3_rabitq_kernel.cpp)
    target_include_directories(test_phase3_rabitq_scalar PRIVATE "${PROJECT_SOURCE_DIR}/include")
    target_compile_features(test_phase3_rabitq_scalar PRIVATE cxx_std_23)
    target_compile_options(test_phase3_rabitq_scalar PRIVATE ${ARCFLARE_COMPILE_OPTIONS} -UNDEBUG -mno-avx2)
    target_compile_definitions(test_phase3_rabitq_scalar PRIVATE AF_EXPECT_SCALAR_ISA)
    add_test(NAME test_phase3_rabitq_scalar COMMAND test_phase3_rabitq_scalar)

    add_executable(test_filter_kernel_scalar test_filter_kernel.cpp)
    target_include_directories(test_filter_kernel_scalar PRIVATE "${PROJECT_SOURCE_DIR}/include")
    target_compile_features(test_filter_kernel_scalar PRIVATE cxx_std_23)
    target_compile_options(test_filter_kernel_scalar PRIVATE ${ARCFLARE_COMPILE_OPTIONS} -UNDEBUG -mno-avx2)
    target_compile_definitions(test_filter_kernel_scalar PRIVATE AF_EXPECT_SCALAR_ISA)
    add_test(NAME test_filter_kernel_scalar COMMAND test_filter_kernel_scalar)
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
        add_executable(${HDF5_SRC} "${HDF5_SRC}.cpp")
        target_include_directories(${HDF5_SRC} PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}"
            "${PROJECT_SOURCE_DIR}/tools"
            ${HDF5_INCLUDE_DIRS}
        )
        target_link_libraries(${HDF5_SRC} PRIVATE arcflare::arcflare ${HDF5_C_LIBRARIES})
        target_compile_options(${HDF5_SRC} PRIVATE ${ARCFLARE_COMPILE_OPTIONS})
        if(HDF5_SRC MATCHES "^test_")
            target_compile_options(${HDF5_SRC} PRIVATE -UNDEBUG)
            add_test(NAME ${HDF5_SRC} COMMAND ${HDF5_SRC})
        endif()
    endforeach()
else()
    message(WARNING "HDF5 not found -- skipping HDF5 benchmark and test tools")
endif()

if(ARCFLARE_BUILD_CLI)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_FOUND)
        add_test(NAME test_cli COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_cli.py" "$<TARGET_FILE:arcflare_cli>")
    endif()
endif()
