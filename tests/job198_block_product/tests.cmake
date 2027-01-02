fixture_tests(NAMES installed_job198_block_product NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME installed_job198_block_product COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/job198_block_product/installed.sh"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(installed_job198_block_product PROPERTIES LABELS standalone_fixture TIMEOUT 90)
