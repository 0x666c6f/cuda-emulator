fixture_tests(NAMES installed_replay_controls)
add_test(NAME installed_replay_controls COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_replay_controls/check.py"
  "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(installed_replay_controls PROPERTIES TIMEOUT 180)
