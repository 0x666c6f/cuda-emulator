fixture_tests(NAMES inline_ptx_short_round_integral)
add_test(NAME inline_ptx_short_round_integral COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_short_round_integral/check.py"
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_short_round_integral PROPERTIES TIMEOUT 240)
