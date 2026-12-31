fixture_tests(NAMES e3m2x2_upper_transition_neighbors_installed)
add_test(NAME e3m2x2_upper_transition_neighbors_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/e3m2x2_upper_transition_neighbors_installed/check.py" "${CMAKE_CXX_COMPILER}"
  "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
set_tests_properties(e3m2x2_upper_transition_neighbors_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)
