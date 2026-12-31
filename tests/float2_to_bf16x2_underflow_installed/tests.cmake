fixture_tests(NAMES float2_to_bf16x2_underflow_installed)
add_test(NAME float2_to_bf16x2_underflow_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/float2_to_bf16x2_underflow_installed/check.py" "${CMAKE_CXX_COMPILER}"
  "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
set_tests_properties(float2_to_bf16x2_underflow_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)
