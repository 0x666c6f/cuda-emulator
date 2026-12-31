fixture_tests(NAMES surface_array_d2d_invalid_installed)
add_test(NAME surface_array_d2d_invalid_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_array_d2d_invalid/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(surface_array_d2d_invalid_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
