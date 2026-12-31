fixture_tests(NAMES cluster_query_rank cluster_query_rank_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_query_rank tests/cluster_query_rank_installed/check.cpp)
target_link_libraries(cluster_query_rank PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_query_rank COMMAND cluster_query_rank
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster/gb10.json")
add_test(NAME cluster_query_rank_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_query_rank_installed/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster/gb10.json"
  "$<CONFIG>")
set_tests_properties(cluster_query_rank cluster_query_rank_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
