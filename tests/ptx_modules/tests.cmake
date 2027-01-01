# Kernels of PTX modules, launched by the driver's functions
fixture_tests(NAMES ptx_modules_forms ptx_modules_launch ptx_modules_ahead ptx_modules_faults ptx_modules_stops NEEDS CUDA_EMULATOR_FIXTURES)
foreach(part forms launch ahead faults stops)
  add_test(NAME ptx_modules_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_modules/check.py" ${part}
    "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>")
  set_tests_properties(ptx_modules_${part} PROPERTIES TIMEOUT 420)
endforeach()
