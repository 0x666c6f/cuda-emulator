fixture_tests(NAMES packed_bf16_e2m1_installed)
add_test(NAME packed_bf16_e2m1_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_replay.py"
  "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/packed_bf16_e2m1/installed")
set_tests_properties(packed_bf16_e2m1_installed PROPERTIES TIMEOUT 180)
