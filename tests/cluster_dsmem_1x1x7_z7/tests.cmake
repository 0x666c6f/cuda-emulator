fixture_tests(NAMES cluster_dsmem_1x1x7_z7 cluster_dsmem_1x1x7_z7_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_dsmem_1x1x7_z7 tests/cluster_dsmem_1x1x7_z7/check.cpp)
target_link_libraries(cluster_dsmem_1x1x7_z7 PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_dsmem_1x1x7_z7 COMMAND cluster_dsmem_1x1x7_z7
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x1x7_z7/gb10.txt")
add_test(NAME cluster_dsmem_1x1x7_z7_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x1x7_z7/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x1x7_z7/gb10.txt"
  "$<CONFIG>")
set_tests_properties(cluster_dsmem_1x1x7_z7 cluster_dsmem_1x1x7_z7_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
