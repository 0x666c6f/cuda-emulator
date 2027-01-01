fixture_tests(NAMES runtime_library_enumerate_kernels_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME runtime_library_enumerate_kernels_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_library_enumerate_kernels_installed/installed.sh"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(runtime_library_enumerate_kernels_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
