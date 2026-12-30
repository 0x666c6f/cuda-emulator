# Launches and graph nodes with attributes
set(names launch_attributes_replay launch_attributes_driver launch_attributes_stops launch_attributes_faults)
fixture_tests(NAMES ${names} NEEDS CUDA_EMULATOR_FIXTURES)
foreach(name IN LISTS names)
  string(REPLACE "launch_attributes_" "" part ${name})
  add_test(NAME ${name} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/launch_attributes/check.py" ${part} "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>")
endforeach()
set_tests_properties(${names} PROPERTIES TIMEOUT 420)
