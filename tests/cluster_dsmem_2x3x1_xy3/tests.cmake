fixture_tests(NAMES cluster_dsmem_2x3x1_xy3 cluster_dsmem_2x3x1_xy3_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_dsmem_2x3x1_xy3 tests/cluster_dsmem_2x3x1_xy3/check.cpp)
target_link_libraries(cluster_dsmem_2x3x1_xy3 PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_dsmem_2x3x1_xy3 COMMAND cluster_dsmem_2x3x1_xy3
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_2x3x1_xy3/gb10.txt")
add_test(NAME cluster_dsmem_2x3x1_xy3_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_2x3x1_xy3/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_2x3x1_xy3/gb10.txt"
  "$<CONFIG>")
set_tests_properties(cluster_dsmem_2x3x1_xy3 cluster_dsmem_2x3x1_xy3_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
