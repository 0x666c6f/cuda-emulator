fixture_tests(NAMES driver_pointer_attributes_installed)
add_test(NAME driver_pointer_attributes_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_pointer_attributes/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_pointer_attributes_installed PROPERTIES TIMEOUT 120)
