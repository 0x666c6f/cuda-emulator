fixture_tests(NAMES installed_sqrt_bf16)
add_test(NAME installed_sqrt_bf16 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_sqrt_bf16/check.py" --build "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(installed_sqrt_bf16 PROPERTIES TIMEOUT 180)
