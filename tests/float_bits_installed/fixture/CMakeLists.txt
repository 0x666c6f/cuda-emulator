cmake_minimum_required(VERSION 3.16)
project(installed_float_bits LANGUAGES CXX)
find_package(cuda_emulator CONFIG REQUIRED)
include(CTest)

if(BUILD_TESTING)
  add_executable(float_bits_replay replay.cpp)
  target_link_libraries(float_bits_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME float_bits_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/check.py" "$<TARGET_FILE:float_bits_replay>" "${REPLAY_ARM}")
  set_tests_properties(float_bits_installed PROPERTIES TIMEOUT 20)
endif()
