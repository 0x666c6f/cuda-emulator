fixture_tests(NAMES driver_cluster_occupancy_mode_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME driver_cluster_occupancy_mode_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_cluster_occupancy_mode_installed/installed.sh"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(driver_cluster_occupancy_mode_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
