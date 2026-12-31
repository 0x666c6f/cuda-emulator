fixture_tests(NAMES double2uint_job1119_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME double2uint_job1119_installed COMMAND bash
  "${CMAKE_CURRENT_LIST_DIR}/run.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(double2uint_job1119_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
