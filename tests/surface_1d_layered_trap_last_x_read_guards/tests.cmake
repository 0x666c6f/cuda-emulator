fixture_tests(NAMES surface_1d_layered_trap_last_x_read_guards_installed)
add_test(NAME surface_1d_layered_trap_last_x_read_guards_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_1d_layered_trap_last_x_read_guards/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(surface_1d_layered_trap_last_x_read_guards_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
