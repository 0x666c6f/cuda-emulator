fixture_tests(NAMES cluster_dsmem_4x1x2_split cluster_dsmem_4x1x2_split_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_dsmem_4x1x2_split tests/cluster_dsmem_4x1x2_split/check.cpp)
target_link_libraries(cluster_dsmem_4x1x2_split PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_dsmem_4x1x2_split COMMAND cluster_dsmem_4x1x2_split
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_4x1x2_split/gb10.txt")
add_test(NAME cluster_dsmem_4x1x2_split_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_4x1x2_split/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_4x1x2_split/gb10.txt"
  "$<CONFIG>")
set_tests_properties(cluster_dsmem_4x1x2_split cluster_dsmem_4x1x2_split_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
