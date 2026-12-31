# --falsify builds eleven changed copies of the fixture, so it stays a check by hand.
fixture_tests(NAMES paged_hole)
add_executable(paged_hole_check tests/paged_hole/paged_hole.cpp)
target_link_libraries(paged_hole_check PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME paged_hole COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/paged_hole/paged_hole.py" --binary "$<TARGET_FILE:paged_hole_check>")
set_tests_properties(paged_hole PROPERTIES TIMEOUT 120)
