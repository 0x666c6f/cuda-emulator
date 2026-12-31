fixture_tests(NAMES prefix_copy)
add_executable(prefix_copy_check tests/prefix_copy/launch.cpp)
target_link_libraries(prefix_copy_check PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME prefix_copy COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/prefix_copy/check.py" "$<TARGET_FILE:prefix_copy_check>")
set_tests_properties(prefix_copy PROPERTIES TIMEOUT 120)
