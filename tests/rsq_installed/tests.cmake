fixture_tests(NAMES rsq_installed)
add_test(NAME rsq_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_replay.py"
  "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/rsq_installed/fixture"
  "-DTRANSLATOR=${CMAKE_CURRENT_SOURCE_DIR}/tools/inline_ptx.py")
set_tests_properties(rsq_installed PROPERTIES TIMEOUT 180)
