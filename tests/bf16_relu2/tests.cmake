fixture_tests(NAMES bf16_relu2)
add_executable(bf16_relu2_check tests/bf16_relu2/launch.cpp)
target_link_libraries(bf16_relu2_check PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME bf16_relu2 COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/bf16_relu2/check.py" "$<TARGET_FILE:bf16_relu2_check>")
set_tests_properties(bf16_relu2 PROPERTIES TIMEOUT 120)
