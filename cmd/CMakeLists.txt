find_package(HDF5 QUIET COMPONENTS C)
if(NOT HDF5_FOUND)
    find_library(HDF5_C_LIB NAMES hdf5 hdf5_serial hdf5-serial)
    if(HDF5_C_LIB)
        set(HDF5_C_LIBRARIES ${HDF5_C_LIB})
        set(HDF5_INCLUDE_DIRS "/usr/include" "/usr/include/hdf5/serial")
        set(HDF5_FOUND TRUE)
    endif()
endif()

if(NOT HDF5_FOUND)
    message(WARNING "HDF5 not found -- skipping arcflare CLI")
    return()
endif()

add_executable(arcflare_cli main.cpp)
set_target_properties(arcflare_cli PROPERTIES OUTPUT_NAME arcflare)
target_include_directories(arcflare_cli PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/tools"
    ${HDF5_INCLUDE_DIRS}
)
target_link_libraries(arcflare_cli PRIVATE arcflare ${HDF5_C_LIBRARIES})
target_compile_features(arcflare_cli PRIVATE cxx_std_20)
if(OpenMP_CXX_FOUND)
    target_link_libraries(arcflare_cli PRIVATE OpenMP::OpenMP_CXX)
endif()
install(TARGETS arcflare_cli RUNTIME DESTINATION bin)
