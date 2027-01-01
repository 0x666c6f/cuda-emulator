# With the library of this build the ten faults are left out: each needs the emulator built again. They stay a check by hand.
fixture_tests(NAMES shfl_down_sync)
add_test(NAME shfl_down_sync COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/shfl_down_sync/verify.py" "$<TARGET_FILE:cuda_emulator_sim>")
set_tests_properties(shfl_down_sync PROPERTIES TIMEOUT 120)
