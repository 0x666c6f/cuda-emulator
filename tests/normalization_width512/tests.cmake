fixture_tests(NAMES normalization_width512_installed)
add_test(NAME normalization_width512_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_replay.py"
  "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/normalization_width512/fixture")
set_tests_properties(normalization_width512_installed PROPERTIES TIMEOUT 180)
