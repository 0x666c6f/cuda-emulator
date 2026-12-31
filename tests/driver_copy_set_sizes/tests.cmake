fixture_tests(NAMES driver_copy_set_sizes_installed)
add_test(NAME driver_copy_set_sizes_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_copy_set_sizes/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_copy_set_sizes_installed PROPERTIES TIMEOUT 120)
