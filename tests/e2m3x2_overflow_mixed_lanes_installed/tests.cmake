fixture_tests(NAMES e2m3x2_overflow_mixed_lanes_installed)
add_test(NAME e2m3x2_overflow_mixed_lanes_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/e2m3x2_overflow_mixed_lanes_installed/check.py" "${CMAKE_CXX_COMPILER}"
  "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
set_tests_properties(e2m3x2_overflow_mixed_lanes_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)
