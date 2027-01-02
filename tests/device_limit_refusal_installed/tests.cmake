fixture_tests(NAMES device_limit_refusal_installed limits_legacy limits_per-thread)
set(device_limit_replay python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_replay.py"
  "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_limit_refusal_installed/consumer"
  "-DCOMPARE=${CMAKE_CURRENT_SOURCE_DIR}/tests/device_limit_refusal_installed/compare.py")
add_test(NAME device_limit_refusal_installed COMMAND ${device_limit_replay})
# Each test of the fixture under its own name, run alone in its own installed replay.
add_test(NAME limits_legacy COMMAND ${device_limit_replay} --only=limits_legacy)
add_test(NAME limits_per-thread COMMAND ${device_limit_replay} --only=limits_per-thread)
set_tests_properties(device_limit_refusal_installed limits_legacy limits_per-thread PROPERTIES TIMEOUT 180)
