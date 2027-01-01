fixture_tests(NAMES inline_ptx_tf32_narrow)
add_test(NAME inline_ptx_tf32_narrow COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_tf32_narrow/check.py"
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_tf32_narrow PROPERTIES TIMEOUT 180)
