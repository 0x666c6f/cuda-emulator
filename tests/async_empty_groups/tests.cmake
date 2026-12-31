fixture_tests(NAMES async_empty_groups)
add_test(NAME async_empty_groups COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/async_empty_groups/check.py" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(async_empty_groups PROPERTIES TIMEOUT 240 PROCESSORS 3)
