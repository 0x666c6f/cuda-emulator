fixture_tests(NAMES cluster_dsmem_1x8x1_y8 cluster_dsmem_1x8x1_y8_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_dsmem_1x8x1_y8 tests/cluster_dsmem_1x8x1_y8/check.cpp)
target_link_libraries(cluster_dsmem_1x8x1_y8 PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_dsmem_1x8x1_y8 COMMAND cluster_dsmem_1x8x1_y8
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x8x1_y8/gb10.txt")
add_test(NAME cluster_dsmem_1x8x1_y8_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x8x1_y8/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x8x1_y8/gb10.txt"
  "$<CONFIG>")
set_tests_properties(cluster_dsmem_1x8x1_y8 cluster_dsmem_1x8x1_y8_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
