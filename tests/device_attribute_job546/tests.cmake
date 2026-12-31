fixture_tests(NAMES device_attribute_job546 NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(device_attribute_job546_probe tests/device_attribute_job546/replay.cpp)
target_compile_features(device_attribute_job546_probe PRIVATE cxx_std_17)
target_compile_options(device_attribute_job546_probe PRIVATE -Wall -Wextra -Werror -pedantic)
add_test(NAME device_attribute_job546 COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_attribute_job546/check.py"
  "$<TARGET_FILE:device_attribute_job546_probe>")
set_tests_properties(device_attribute_job546 PROPERTIES LABELS standalone_fixture TIMEOUT 90)
