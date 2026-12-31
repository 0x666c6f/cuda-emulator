fixture_tests(NAMES f32_div_layout_job2045_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME f32_div_layout_job2045_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(f32_div_layout_job2045_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
