fixture_tests(NAMES driver_empty_semaphore_calls_installed)
add_test(NAME driver_empty_semaphore_calls_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_empty_semaphore_calls/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_empty_semaphore_calls_installed PROPERTIES TIMEOUT 120)
