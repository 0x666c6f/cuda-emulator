fixture_tests(NAMES short2)
add_test(NAME short2 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/short2/verify.py")
set_tests_properties(short2 PROPERTIES TIMEOUT 120)
