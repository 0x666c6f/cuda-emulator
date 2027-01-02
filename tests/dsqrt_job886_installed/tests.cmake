fixture_tests(NAMES dsqrt_job886_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME dsqrt_job886_installed COMMAND bash
  "${CMAKE_CURRENT_LIST_DIR}/run.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(dsqrt_job886_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
