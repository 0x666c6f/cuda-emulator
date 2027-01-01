fixture_tests(NAMES shadow_draft)
add_executable(shadow_draft_check tests/shadow_draft/producer.cpp)
target_link_libraries(shadow_draft_check PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME shadow_draft COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/shadow_draft/check.py" "$<TARGET_FILE:shadow_draft_check>")
set_tests_properties(shadow_draft PROPERTIES TIMEOUT 120)
