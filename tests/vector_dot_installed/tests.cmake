# The three faults of controls.py need a build each, so they stay with replay-installed.sh.
fixture_tests(NAMES vector_dot_installed)
add_test(NAME vector_dot_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_replay.py"
  "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/vector_dot_installed/fixture")
set_tests_properties(vector_dot_installed PROPERTIES TIMEOUT 180)
