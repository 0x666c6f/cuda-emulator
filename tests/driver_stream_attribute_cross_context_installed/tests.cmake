fixture_tests(NAMES driver_stream_attribute_cross_context_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME driver_stream_attribute_cross_context_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_stream_attribute_cross_context_installed/installed.sh"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_INSTALL_INCLUDEDIR}" "${CMAKE_INSTALL_LIBDIR}")
set_tests_properties(driver_stream_attribute_cross_context_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
