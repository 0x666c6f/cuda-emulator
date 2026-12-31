fixture_tests(NAMES inline_ptx_fp46_half)
add_test(NAME inline_ptx_fp46_half COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_fp46_half/check.py"
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_fp46_half PROPERTIES TIMEOUT 240)
