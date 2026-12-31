fixture_tests(NAMES inline_ptx_s2f6_expand_scale)
add_test(NAME inline_ptx_s2f6_expand_scale COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_s2f6_expand_scale/check.py"
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_s2f6_expand_scale PROPERTIES TIMEOUT 240)
