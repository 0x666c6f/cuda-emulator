fixture_tests(NAMES inline_ptx_narrow_int_to_float)
add_test(NAME inline_ptx_narrow_int_to_float COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_narrow_int_to_float/check.py"
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_narrow_int_to_float PROPERTIES TIMEOUT 240)
