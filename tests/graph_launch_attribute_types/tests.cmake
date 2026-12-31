fixture_tests(NAMES graph_launch_attribute_types_installed)
add_test(NAME graph_launch_attribute_types_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_replay.py"
  "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/graph_launch_attribute_types")
set_tests_properties(graph_launch_attribute_types_installed PROPERTIES TIMEOUT 180)
