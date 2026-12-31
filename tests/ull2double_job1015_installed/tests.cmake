fixture_tests(NAMES ull2double_job1015_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME ull2double_job1015_installed COMMAND bash
  "${CMAKE_CURRENT_LIST_DIR}/run.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(ull2double_job1015_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
