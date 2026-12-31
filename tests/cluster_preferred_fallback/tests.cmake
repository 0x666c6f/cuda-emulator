fixture_tests(NAMES cluster_preferred_fallback cluster_preferred_fallback_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_preferred_fallback tests/cluster_preferred_fallback/check.cpp)
target_link_libraries(cluster_preferred_fallback PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_preferred_fallback COMMAND cluster_preferred_fallback
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster/preferred.json")
add_test(NAME cluster_preferred_fallback_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_preferred_fallback/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster/preferred.json"
  "$<CONFIG>")
set_tests_properties(cluster_preferred_fallback cluster_preferred_fallback_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
