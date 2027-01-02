fixture_tests(NAMES graph_launch_attribute_types_installed layout_API_FIRST layout_RUNTIME_FIRST)
set(graph_launch_attribute_replay python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_replay.py"
  "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/graph_launch_attribute_types")
add_test(NAME graph_launch_attribute_types_installed COMMAND ${graph_launch_attribute_replay})
# Each test of the fixture under its own name, run alone in its own installed replay.
add_test(NAME layout_API_FIRST COMMAND ${graph_launch_attribute_replay} --only=layout_API_FIRST)
add_test(NAME layout_RUNTIME_FIRST COMMAND ${graph_launch_attribute_replay} --only=layout_RUNTIME_FIRST)
set_tests_properties(graph_launch_attribute_types_installed layout_API_FIRST layout_RUNTIME_FIRST PROPERTIES TIMEOUT 180)
