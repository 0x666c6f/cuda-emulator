fixture_tests(NAMES fp16_bf16_div_allpairs fp16_bf16_div_allpairs_installed NEEDS CUDA_EMULATOR_FIXTURES)
# __hdiv and __h2div of __half and __nv_bfloat16: 4,333 rows of all 65,536 second words against GB10, and two controls. It builds its own programs.
# The sweep of all 4,294,967,296 pairs is opt-in: python3 -IB tests/fp16_bf16_div_allpairs/check.py full CXX (README.md).
add_test(NAME fp16_bf16_div_allpairs COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_div_allpairs/check.py" subset "${CMAKE_CXX_COMPILER}")
add_test(NAME fp16_bf16_div_allpairs_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_div_allpairs/check.py" subset
  "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(fp16_bf16_div_allpairs fp16_bf16_div_allpairs_installed PROPERTIES TIMEOUT 600 PROCESSORS 4)
