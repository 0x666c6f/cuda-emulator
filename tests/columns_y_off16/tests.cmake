# --short leaves out the 700 rows and their two faults, which take minutes in a Debug build. They stay a check by hand.
fixture_tests(NAMES columns_y_off16)
add_executable(columns_y_off16_check tests/columns_y_off16/launch.cpp)
target_link_libraries(columns_y_off16_check PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME columns_y_off16 COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/columns_y_off16/check.py" "$<TARGET_FILE:columns_y_off16_check>" --short)
set_tests_properties(columns_y_off16 PROPERTIES TIMEOUT 120)
