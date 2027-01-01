fixture_tests(NAMES async_deep_waits)
add_test(NAME async_deep_waits COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/async_deep_waits/check.py" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(async_deep_waits PROPERTIES TIMEOUT 240 PROCESSORS 3)
