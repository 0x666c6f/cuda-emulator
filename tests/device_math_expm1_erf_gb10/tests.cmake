# The CUDA 13.5 f-named expm1 and erf sequences against the frozen GB10 sweep.
fixture_tests(NAMES device_math_expm1_erf_gb10_replay device_math_expm1_erf_gb10_faults device_math_expm1_erf_gb10_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME device_math_expm1_erf_gb10_replay COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_math_expm1_erf_gb10/check.py" replay "${CMAKE_CXX_COMPILER}")
add_test(NAME device_math_expm1_erf_gb10_faults COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_math_expm1_erf_gb10/check.py" faults "${CMAKE_CXX_COMPILER}")
add_test(NAME device_math_expm1_erf_gb10_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_math_expm1_erf_gb10/check.py" installed
  "${CMAKE_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(device_math_expm1_erf_gb10_replay device_math_expm1_erf_gb10_faults device_math_expm1_erf_gb10_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 300 PROCESSORS 2)
