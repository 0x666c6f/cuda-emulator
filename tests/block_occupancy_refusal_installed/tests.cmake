fixture_tests(NAMES block_occupancy_public_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME block_occupancy_public_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/block_occupancy_refusal_installed/installed.sh"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "")
set_tests_properties(block_occupancy_public_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
