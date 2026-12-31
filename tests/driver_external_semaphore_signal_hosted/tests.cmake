fixture_tests(NAMES installed_driver_external_semaphore_signal_abi NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME installed_driver_external_semaphore_signal_abi COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_external_semaphore_signal_hosted/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(installed_driver_external_semaphore_signal_abi PROPERTIES LABELS standalone_fixture TIMEOUT 90)
