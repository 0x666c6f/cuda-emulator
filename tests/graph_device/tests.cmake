# Graphs that kernels launch, and nodes that they change
set(names graph_device_replay graph_device_driver graph_device_faults)
fixture_tests(NAMES ${names} NEEDS CUDA_EMULATOR_FIXTURES)
foreach(name IN LISTS names)
  string(REPLACE "graph_device_" "" part ${name})
  add_test(NAME ${name} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/graph_device/check.py" ${part} "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>")
endforeach()
set_tests_properties(${names} PROPERTIES TIMEOUT 420)
