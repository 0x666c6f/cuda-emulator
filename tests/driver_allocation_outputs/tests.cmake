fixture_tests(NAMES driver_allocation_outputs_installed)
add_test(NAME driver_allocation_outputs_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_allocation_outputs/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_allocation_outputs_installed PROPERTIES TIMEOUT 120)
