fixture_tests(NAMES inline_ptx_f64_short_round)
add_test(NAME inline_ptx_f64_short_round COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_f64_short_round/check.py"
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_f64_short_round PROPERTIES TIMEOUT 240)
