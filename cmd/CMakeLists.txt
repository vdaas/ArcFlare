add_executable(arcflare_cli main.cpp)
set_target_properties(arcflare_cli PROPERTIES OUTPUT_NAME arcflare)
target_include_directories(arcflare_cli PRIVATE
    "${PROJECT_SOURCE_DIR}/tools"
)
target_compile_definitions(arcflare_cli PRIVATE
    ARCFLARE_VERSION="${PROJECT_VERSION}"
)
target_link_libraries(arcflare_cli PRIVATE arcflare::arcflare)

if(ARCFLARE_CLI_ENABLE_HDF5 AND HDF5_FOUND)
    target_compile_definitions(arcflare_cli PRIVATE ARCFLARE_HAS_HDF5=1)
    target_include_directories(arcflare_cli PRIVATE ${HDF5_INCLUDE_DIRS})
    target_link_libraries(arcflare_cli PRIVATE ${HDF5_C_LIBRARIES})
    message(STATUS "arcflare CLI: HDF5 support enabled")
else()
    message(STATUS "arcflare CLI: building without HDF5 support (.fvecs/.bvecs/.csv/.jsonl still enabled)")
endif()

target_compile_options(arcflare_cli PRIVATE ${ARCFLARE_COMPILE_OPTIONS})
install(TARGETS arcflare_cli RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
