fixture_tests(NAMES dadd_job858_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME dadd_job858_installed COMMAND bash
  "${CMAKE_CURRENT_LIST_DIR}/run.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(dadd_job858_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
