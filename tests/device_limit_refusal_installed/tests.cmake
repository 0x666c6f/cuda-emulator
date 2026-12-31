fixture_tests(NAMES device_limit_refusal_installed)
add_test(NAME device_limit_refusal_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_replay.py"
  "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_limit_refusal_installed/consumer"
  "-DCOMPARE=${CMAKE_CURRENT_SOURCE_DIR}/tests/device_limit_refusal_installed/compare.py")
set_tests_properties(device_limit_refusal_installed PROPERTIES TIMEOUT 180)
