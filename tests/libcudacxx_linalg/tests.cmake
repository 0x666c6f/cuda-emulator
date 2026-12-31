# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, such as that of CUDA 13.5, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI. Moved here from CMakeLists.txt as it was in #304.
fixture_tests(NAMES libcudacxx_linalg libcudacxx_linalg_refused libcudacxx_linalg_fault libcudacxx_linalg_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
add_executable(libcudacxx_linalg tests/libcudacxx_linalg/check.cpp)
target_link_libraries(libcudacxx_linalg PRIVATE cuda_emulator::cuda_emulator)
target_compile_definitions(libcudacxx_linalg PRIVATE CCCL_DISABLE_FP16_SUPPORT CUDA_EMU_ENABLE_VECTORS)
target_include_directories(libcudacxx_linalg SYSTEM PRIVATE "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_linalg COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_linalg/check.py" "$<TARGET_FILE:libcudacxx_linalg>" legacy ascending descending interleaved:3)
add_test(NAME libcudacxx_linalg_refused COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_linalg/check.py" --refused "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_linalg_fault COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_linalg/check.py" --fault "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_linalg_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_linalg/check.py" --installed "${CMAKE_BINARY_DIR}" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_linalg libcudacxx_linalg_refused libcudacxx_linalg_fault libcudacxx_linalg_installed PROPERTIES TIMEOUT 120)
