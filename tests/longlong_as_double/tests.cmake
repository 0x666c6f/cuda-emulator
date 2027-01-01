fixture_tests(NAMES longlong_as_double)
add_test(NAME longlong_as_double COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/longlong_as_double/verify.py")
set_tests_properties(longlong_as_double PROPERTIES TIMEOUT 120)
