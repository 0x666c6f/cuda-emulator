fixture_tests(NAMES cluster_launch_duplicate_dim cluster_launch_duplicate_dim_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_launch_duplicate_dim tests/cluster_launch_duplicate_dim/check.cpp)
target_link_libraries(cluster_launch_duplicate_dim PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_launch_duplicate_dim COMMAND cluster_launch_duplicate_dim)
add_test(NAME cluster_launch_duplicate_dim_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_launch_duplicate_dim/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_launch_duplicate_dim cluster_launch_duplicate_dim_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
