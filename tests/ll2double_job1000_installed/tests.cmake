fixture_tests(NAMES ll2double_job1000_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME ll2double_job1000_installed COMMAND bash
  "${CMAKE_CURRENT_LIST_DIR}/run.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(ll2double_job1000_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
