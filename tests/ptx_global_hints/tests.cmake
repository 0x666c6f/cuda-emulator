fixture_tests(NAMES inline_ptx_global_hints)
add_test(NAME inline_ptx_global_hints COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_global_hints/check.py"
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_global_hints PROPERTIES TIMEOUT 1200)
