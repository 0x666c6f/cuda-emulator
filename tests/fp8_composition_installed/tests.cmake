fixture_tests(NAMES fp8_composition_installed)
add_test(NAME fp8_composition_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_replay.py"
  "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8_composition_installed/fixture")
set_tests_properties(fp8_composition_installed PROPERTIES TIMEOUT 180)
