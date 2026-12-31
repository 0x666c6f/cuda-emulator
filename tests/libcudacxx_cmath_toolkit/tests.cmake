# The test of ../libcudacxx_cmath with libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI
fixture_tests(NAMES libcudacxx_cmath_replay NEEDS CUDA_EMULATOR_LIBCUDACXX)
add_test(NAME libcudacxx_cmath_replay COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_cmath/check.py" replay
  "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_cmath_replay PROPERTIES TIMEOUT 600 PROCESSORS 2)
