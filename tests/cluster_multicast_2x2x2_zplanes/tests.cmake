fixture_tests(NAMES cluster_multicast_2x2x2_zplanes cluster_multicast_2x2x2_zplanes_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_multicast_2x2x2_zplanes tests/cluster_multicast_2x2x2_zplanes/check.cpp)
target_link_libraries(cluster_multicast_2x2x2_zplanes PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_multicast_2x2x2_zplanes COMMAND cluster_multicast_2x2x2_zplanes
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_multicast_2x2x2_zplanes/gb10.txt")
add_test(NAME cluster_multicast_2x2x2_zplanes_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_multicast_2x2x2_zplanes/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_multicast_2x2x2_zplanes/gb10.txt"
  "$<CONFIG>")
set_tests_properties(cluster_multicast_2x2x2_zplanes cluster_multicast_2x2x2_zplanes_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
