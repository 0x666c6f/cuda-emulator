# The fault of run.sh needs a second build of the library, so it stays with that script.
fixture_tests(NAMES mxf4_grouped_installed)
add_test(NAME mxf4_grouped_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_replay.py"
  "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/mxf4_grouped_installed/fixture" -DREPLAY_ARM=nominal)
set_tests_properties(mxf4_grouped_installed PROPERTIES TIMEOUT 180)
