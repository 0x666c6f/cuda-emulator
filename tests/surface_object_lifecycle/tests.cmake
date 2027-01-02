fixture_tests(NAMES surface_object_lifecycle_installed)
add_test(NAME surface_object_lifecycle_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_object_lifecycle/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(surface_object_lifecycle_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
