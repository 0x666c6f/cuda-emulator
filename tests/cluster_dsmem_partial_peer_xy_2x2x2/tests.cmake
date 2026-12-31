fixture_tests(NAMES cluster_dsmem_partial_peer_xy_2x2x2 cluster_dsmem_partial_peer_xy_2x2x2_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_dsmem_partial_peer_xy_2x2x2 tests/cluster_dsmem_partial_peer_xy_2x2x2/check.cpp)
target_link_libraries(cluster_dsmem_partial_peer_xy_2x2x2 PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_dsmem_partial_peer_xy_2x2x2 COMMAND cluster_dsmem_partial_peer_xy_2x2x2
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_partial_peer_xy_2x2x2/gb10.txt")
add_test(NAME cluster_dsmem_partial_peer_xy_2x2x2_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_partial_peer_xy_2x2x2/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_partial_peer_xy_2x2x2/gb10.txt"
  "$<CONFIG>")
set_tests_properties(cluster_dsmem_partial_peer_xy_2x2x2 cluster_dsmem_partial_peer_xy_2x2x2_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
