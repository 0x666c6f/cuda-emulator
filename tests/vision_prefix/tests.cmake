fixture_tests(NAMES vision_prefix)
add_executable(vision_prefix_check tests/vision_prefix/launch.cpp)
target_link_libraries(vision_prefix_check PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME vision_prefix COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/vision_prefix/check.py" "$<TARGET_FILE:vision_prefix_check>")
set_tests_properties(vision_prefix PROPERTIES TIMEOUT 120)
