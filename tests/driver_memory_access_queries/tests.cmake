fixture_tests(NAMES driver_memory_access_queries_installed)
add_test(NAME driver_memory_access_queries_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_memory_access_queries/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_memory_access_queries_installed PROPERTIES TIMEOUT 120)
