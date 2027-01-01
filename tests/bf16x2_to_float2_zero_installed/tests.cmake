fixture_tests(NAMES bf16x2_to_float2_zero_installed)
add_test(NAME bf16x2_to_float2_zero_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/bf16x2_to_float2_zero_installed/check.py" "${CMAKE_CXX_COMPILER}"
  "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
set_tests_properties(bf16x2_to_float2_zero_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)
