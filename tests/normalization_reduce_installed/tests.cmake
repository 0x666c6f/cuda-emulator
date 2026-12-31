fixture_tests(NAMES normalization_reduce_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME normalization_reduce_installed COMMAND bash
  "${CMAKE_CURRENT_LIST_DIR}/check-package.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(normalization_reduce_installed PROPERTIES LABELS standalone_fixture TIMEOUT 240 RUN_SERIAL TRUE)
