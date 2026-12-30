fixture_tests(NAMES inline_ptx_packed_int_wrap)
add_test(NAME inline_ptx_packed_int_wrap COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_packed_int_wrap/check.py"
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_packed_int_wrap PROPERTIES TIMEOUT 240)
