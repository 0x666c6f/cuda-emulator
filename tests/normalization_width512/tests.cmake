fixture_tests(NAMES normalization_width512_installed width512_reference width512_nominal width512_partial-only)
set(normalization_width512_replay python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_replay.py"
  "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/normalization_width512/fixture")
add_test(NAME normalization_width512_installed COMMAND ${normalization_width512_replay})
# Each test of the fixture under its own name, run alone in its own installed replay.
add_test(NAME width512_reference COMMAND ${normalization_width512_replay} --only=width512_reference)
add_test(NAME width512_nominal COMMAND ${normalization_width512_replay} --only=width512_nominal)
add_test(NAME width512_partial-only COMMAND ${normalization_width512_replay} --only=width512_partial-only)
set_tests_properties(normalization_width512_installed width512_reference width512_nominal width512_partial-only PROPERTIES TIMEOUT 180)
