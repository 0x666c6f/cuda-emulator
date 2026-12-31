fixture_tests(NAMES fp32_pair_fused_installed)
add_test(NAME fp32_pair_fused_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_replay.py"
  "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp32_pair_fused")
set_tests_properties(fp32_pair_fused_installed PROPERTIES TIMEOUT 180)
