fixture_tests(NAMES clz_core)
add_executable(clz_core_check tests/clz_core/check.cpp tests/clz_core/coexist_probe.cpp tests/clz_core/optin_probe.cpp)
target_link_libraries(clz_core_check PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME clz_core COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/clz_core/check.py" --binary "$<TARGET_FILE:clz_core_check>")
set_tests_properties(clz_core PROPERTIES TIMEOUT 120)
