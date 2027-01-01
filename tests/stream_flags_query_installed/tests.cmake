fixture_tests(NAMES stream_flags_query_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME stream_flags_query_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/stream_flags_query_installed/installed.sh"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(stream_flags_query_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
