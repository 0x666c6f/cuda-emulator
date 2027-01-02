fixture_tests(NAMES driver_cluster_nonzero_anisotropic_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME driver_cluster_nonzero_anisotropic_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_cluster_nonzero_anisotropic_installed/installed.sh"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_INSTALL_LIBDIR}")
set_tests_properties(driver_cluster_nonzero_anisotropic_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
