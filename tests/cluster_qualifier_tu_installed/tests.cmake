fixture_tests(NAMES cluster_qualifier_tu cluster_qualifier_tu_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_qualifier_tu
  tests/cluster_qualifier_tu_installed/check.cpp
  tests/cluster_qualifier_tu_installed/tu_1d.cpp
  tests/cluster_qualifier_tu_installed/tu_2d.cpp
  tests/cluster_qualifier_tu_installed/tu_3d.cpp
  tests/cluster_qualifier_tu_installed/tu_plain.cpp)
target_link_libraries(cluster_qualifier_tu PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_qualifier_tu COMMAND cluster_qualifier_tu
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_geometry_fixed/gb10.txt"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster/gb10.json")
add_test(NAME cluster_qualifier_tu_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_qualifier_tu_installed/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_geometry_fixed/gb10.txt"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster/gb10.json"
  "$<CONFIG>")
set_tests_properties(cluster_qualifier_tu cluster_qualifier_tu_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
