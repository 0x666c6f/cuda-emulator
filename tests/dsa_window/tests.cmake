# --falsify builds eight changed copies of the fixture, so it stays a check by hand.
fixture_tests(NAMES dsa_window)
add_executable(dsa_window_check tests/dsa_window/dsa_window.cpp)
target_link_libraries(dsa_window_check PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME dsa_window COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/dsa_window/dsa_window.py" --binary "$<TARGET_FILE:dsa_window_check>")
set_tests_properties(dsa_window PROPERTIES TIMEOUT 120)
