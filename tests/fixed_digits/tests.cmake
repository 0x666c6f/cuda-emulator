fixture_tests(NAMES fixed_digits)
add_executable(fixed_digits_check tests/fixed_digits/stage.cpp)
target_link_libraries(fixed_digits_check PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME fixed_digits COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixed_digits/check.py" "$<TARGET_FILE:fixed_digits_check>")
set_tests_properties(fixed_digits PROPERTIES TIMEOUT 120)
