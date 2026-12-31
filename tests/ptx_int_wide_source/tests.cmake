fixture_tests(NAMES inline_ptx_int_wide_source)
add_test(NAME inline_ptx_int_wide_source COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_int_wide_source/check.py"
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_int_wide_source PROPERTIES TIMEOUT 240)
