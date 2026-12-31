fixture_tests(NAMES inline_ptx_createpolicy)
add_test(NAME inline_ptx_createpolicy COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_createpolicy/check.py"
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_createpolicy PROPERTIES TIMEOUT 600)
