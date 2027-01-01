fixture_tests(NAMES device_count_null_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME device_count_null_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_count_null_installed/installed.sh"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(device_count_null_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
