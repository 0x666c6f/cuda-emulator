fixture_tests(NAMES surface_3d_trap_x_high_installed)
add_test(NAME surface_3d_trap_x_high_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_3d_trap_x_high/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(surface_3d_trap_x_high_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
