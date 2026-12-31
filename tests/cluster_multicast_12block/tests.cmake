fixture_tests(NAMES cluster_multicast_12block cluster_multicast_12block_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_multicast_12block tests/cluster_multicast_12block/check.cpp)
target_link_libraries(cluster_multicast_12block PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_multicast_12block COMMAND cluster_multicast_12block)
add_test(NAME cluster_multicast_12block_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_multicast_12block/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_multicast_12block cluster_multicast_12block_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
