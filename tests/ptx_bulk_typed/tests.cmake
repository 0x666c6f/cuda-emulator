fixture_tests(NAMES inline_ptx_bulk_typed)
add_test(NAME inline_ptx_bulk_typed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_bulk_typed/check.py"
  "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(inline_ptx_bulk_typed PROPERTIES TIMEOUT 240 PROCESSORS 3)
