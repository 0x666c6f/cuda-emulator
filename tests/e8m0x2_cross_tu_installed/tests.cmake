fixture_tests(NAMES e8m0x2_cross_tu_installed)
add_test(NAME e8m0x2_cross_tu_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/e8m0x2_cross_tu_installed/check.py" "${CMAKE_CXX_COMPILER}"
  "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
set_tests_properties(e8m0x2_cross_tu_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)
