fixture_tests(NAMES fmad_explicit_installed)
add_test(NAME fmad_explicit_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_replay.py"
  "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/fmad_explicit")
set_tests_properties(fmad_explicit_installed PROPERTIES TIMEOUT 180)
