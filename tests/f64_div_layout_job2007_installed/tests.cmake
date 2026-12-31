fixture_tests(NAMES f64_div_layout_job2007_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME f64_div_layout_job2007_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(f64_div_layout_job2007_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
