fixture_tests(NAMES relocated_import)
add_test(NAME relocated_import COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/relocated_import/check.py" --build "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(relocated_import PROPERTIES TIMEOUT 180)
