fixture_tests(NAMES rsq_installed rsq_route_0 rsq_route_1 rsq_0_nominal rsq_0_wrong-output rsq_1_nominal rsq_1_wrong-output)
set(rsq_replay python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_replay.py"
  "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/rsq_installed/fixture"
  "-DTRANSLATOR=${CMAKE_CURRENT_SOURCE_DIR}/tools/inline_ptx.py")
add_test(NAME rsq_installed COMMAND ${rsq_replay})
# Each test of the fixture under its own name, run alone in its own installed replay.
add_test(NAME rsq_route_0 COMMAND ${rsq_replay} --only=rsq_route_0)
add_test(NAME rsq_route_1 COMMAND ${rsq_replay} --only=rsq_route_1)
add_test(NAME rsq_0_nominal COMMAND ${rsq_replay} --only=rsq_0_nominal)
add_test(NAME rsq_0_wrong-output COMMAND ${rsq_replay} --only=rsq_0_wrong-output)
add_test(NAME rsq_1_nominal COMMAND ${rsq_replay} --only=rsq_1_nominal)
add_test(NAME rsq_1_wrong-output COMMAND ${rsq_replay} --only=rsq_1_wrong-output)
set_tests_properties(rsq_installed rsq_route_0 rsq_route_1 rsq_0_nominal rsq_0_wrong-output rsq_1_nominal rsq_1_wrong-output PROPERTIES TIMEOUT 180)
