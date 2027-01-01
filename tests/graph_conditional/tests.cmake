# Conditional nodes of CUDA graphs
set(names graph_conditional_replay graph_conditional_driver graph_conditional_faults)
fixture_tests(NAMES ${names} NEEDS CUDA_EMULATOR_FIXTURES)
foreach(name IN LISTS names)
  string(REPLACE "graph_conditional_" "" part ${name})
  add_test(NAME ${name} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/graph_conditional/check.py" ${part} "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>")
endforeach()
set_tests_properties(${names} PROPERTIES TIMEOUT 420)
