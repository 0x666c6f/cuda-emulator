fixture_tests(NAMES cli_shadow cli_shadow_self_check)
add_executable(cli_shadow_check tests/cli_shadow/producer.cpp)
target_link_libraries(cli_shadow_check PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cli_shadow COMMAND bash -c "set -o pipefail; \"$0\" | python3 -IB \"$1\""
  "$<TARGET_FILE:cli_shadow_check>" "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_shadow/check.py")
add_test(NAME cli_shadow_self_check COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_shadow/check.py" --self-check)
set_tests_properties(cli_shadow cli_shadow_self_check PROPERTIES TIMEOUT 60)
