fixture_tests(NAMES device_last_error_job503 NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(device_last_error_job503_probe tests/device_last_error_job503/replay.cpp)
target_compile_features(device_last_error_job503_probe PRIVATE cxx_std_17)
target_compile_options(device_last_error_job503_probe PRIVATE -Wall -Wextra -Werror -pedantic)
add_test(NAME device_last_error_job503 COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_last_error_job503/check.py"
  "$<TARGET_FILE:device_last_error_job503_probe>")
set_tests_properties(device_last_error_job503 PROPERTIES LABELS standalone_fixture TIMEOUT 90)
