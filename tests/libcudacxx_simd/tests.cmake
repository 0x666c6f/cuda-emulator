# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, such as that of CUDA 13.5, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI. Moved here from CMakeLists.txt as it was in #315.
fixture_tests(NAMES libcudacxx_simd libcudacxx_simd_refused libcudacxx_simd_fault libcudacxx_simd_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
add_executable(libcudacxx_simd tests/libcudacxx_simd/check.cpp)
target_link_libraries(libcudacxx_simd PRIVATE cuda_emulator::cuda_emulator)
target_compile_definitions(libcudacxx_simd PRIVATE CCCL_DISABLE_FP16_SUPPORT CUDA_EMU_ENABLE_VECTORS)
target_include_directories(libcudacxx_simd SYSTEM PRIVATE "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_simd COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_simd/check.py" "$<TARGET_FILE:libcudacxx_simd>" legacy ascending descending interleaved:3)
add_test(NAME libcudacxx_simd_refused COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_simd/check.py" --refused "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_simd_fault COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_simd/check.py" --fault "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_simd_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_simd/check.py" --installed "${CMAKE_BINARY_DIR}" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_simd libcudacxx_simd_refused libcudacxx_simd_fault libcudacxx_simd_installed PROPERTIES TIMEOUT 120)
