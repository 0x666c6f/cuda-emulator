# The functions of the runtime that a kernel can call
set(names device_runtime_replay device_runtime_driver device_runtime_stops device_runtime_faults)
fixture_tests(NAMES ${names} NEEDS CUDA_EMULATOR_FIXTURES)
foreach(name IN LISTS names)
  string(REPLACE "device_runtime_" "" part ${name})
  add_test(NAME ${name} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_runtime/check.py" ${part} "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>")
endforeach()
set_tests_properties(${names} PROPERTIES TIMEOUT 420)
