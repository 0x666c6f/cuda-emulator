fixture_tests(NAMES inline_ptx_constants_values inline_ptx_constants_statements inline_ptx_constants_products inline_ptx_constants_faults)
foreach(part values statements products faults) # constant expressions as selectors of mma.sp and block-scaled mma against a GB10
  add_test(NAME inline_ptx_constants_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_constants/check.py" ${part}
    "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>")
  set_tests_properties(inline_ptx_constants_${part} PROPERTIES TIMEOUT 900)
endforeach()
