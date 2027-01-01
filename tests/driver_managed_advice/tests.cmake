fixture_tests(NAMES driver_managed_advice_installed)
add_test(NAME driver_managed_advice_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_managed_advice/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_managed_advice_installed PROPERTIES TIMEOUT 120)
