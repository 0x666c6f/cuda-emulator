fixture_tests(NAMES stream_priority_special_handles_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME stream_priority_special_handles_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/stream_priority_special_handles_installed/installed.sh"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(stream_priority_special_handles_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
