fixture_tests(NAMES cluster_dsmem_3x1x2_xpeer cluster_dsmem_3x1x2_xpeer_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_dsmem_3x1x2_xpeer tests/cluster_dsmem_3x1x2_xpeer/check.cpp)
target_link_libraries(cluster_dsmem_3x1x2_xpeer PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_dsmem_3x1x2_xpeer COMMAND cluster_dsmem_3x1x2_xpeer
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_3x1x2_xpeer/gb10.txt")
add_test(NAME cluster_dsmem_3x1x2_xpeer_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_3x1x2_xpeer/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_3x1x2_xpeer/gb10.txt"
  "$<CONFIG>")
set_tests_properties(cluster_dsmem_3x1x2_xpeer cluster_dsmem_3x1x2_xpeer_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
