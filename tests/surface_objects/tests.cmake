fixture_tests(NAMES surface_objects_replay surface_objects_identity surface_objects_stops surface_objects_faults)
foreach(part replay identity stops faults) # the runtime's surface objects over CUDA arrays against a GB10, and the table the driver shares
  add_test(NAME surface_objects_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_objects/check.py" ${part}
    "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>")
  set_tests_properties(surface_objects_${part} PROPERTIES TIMEOUT 600)
endforeach()
