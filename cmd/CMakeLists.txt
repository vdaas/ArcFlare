if(NOT HDF5_FOUND)
    message(WARNING "HDF5 not found -- skipping arcflare CLI")
    return()
endif()

add_executable(arcflare_cli main.cpp)
set_target_properties(arcflare_cli PROPERTIES OUTPUT_NAME arcflare)
target_include_directories(arcflare_cli PRIVATE
    "${PROJECT_SOURCE_DIR}/tools"
    ${HDF5_INCLUDE_DIRS}
)
target_link_libraries(arcflare_cli PRIVATE arcflare ${HDF5_C_LIBRARIES})
target_compile_features(arcflare_cli PRIVATE cxx_std_20)
install(TARGETS arcflare_cli RUNTIME DESTINATION bin)
