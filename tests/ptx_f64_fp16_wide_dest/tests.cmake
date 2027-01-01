fixture_tests(NAMES inline_ptx_f64_fp16_wide_dest)
add_test(NAME inline_ptx_f64_fp16_wide_dest COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_f64_fp16_wide_dest/check.py"
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_f64_fp16_wide_dest PROPERTIES TIMEOUT 240)
