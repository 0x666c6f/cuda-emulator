fixture_tests(NAMES columns_exponent)
add_executable(columns_exponent_check tests/columns_exponent/count.cpp)
target_link_libraries(columns_exponent_check PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME columns_exponent COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/columns_exponent/check.py" "$<TARGET_FILE:columns_exponent_check>")
set_tests_properties(columns_exponent PROPERTIES TIMEOUT 120)
