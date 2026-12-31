fixture_tests(NAMES l2_write_count)
add_executable(l2_write_count_check tests/l2_write_count/check.cpp)
target_link_libraries(l2_write_count_check PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME l2_write_count COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/l2_write_count/verify.py" "$<TARGET_FILE:l2_write_count_check>")
set_tests_properties(l2_write_count PROPERTIES TIMEOUT 120)
