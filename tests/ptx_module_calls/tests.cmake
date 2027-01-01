# Indirect calls of PTX modules: the targets that they may reach, against a GB10
fixture_tests(NAMES ptx_module_calls_calls ptx_module_calls_faults ptx_module_calls_host NEEDS CUDA_EMULATOR_FIXTURES)
foreach(part calls faults host)
  add_test(NAME ptx_module_calls_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_module_calls/check.py" ${part}
    "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>")
  set_tests_properties(ptx_module_calls_${part} PROPERTIES TIMEOUT 900)
endforeach()
