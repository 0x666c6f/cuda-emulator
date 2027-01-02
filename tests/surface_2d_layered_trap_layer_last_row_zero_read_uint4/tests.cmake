fixture_tests(NAMES surface_2d_layered_trap_layer_last_row_zero_read_uint4_installed)
add_test(NAME surface_2d_layered_trap_layer_last_row_zero_read_uint4_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_2d_layered_trap_layer_last_row_zero_read_uint4/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(surface_2d_layered_trap_layer_last_row_zero_read_uint4_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
