fixture_tests(NAMES driver_capture_allocations_installed)
add_test(NAME driver_capture_allocations_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_capture_allocations/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_capture_allocations_installed PROPERTIES TIMEOUT 120)
