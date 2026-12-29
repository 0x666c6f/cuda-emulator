# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(installed_activation_replay LANGUAGES CXX)
find_package(cuda_emulator CONFIG REQUIRED)
include(CTest)

if(BUILD_TESTING)
  add_executable(activation_replay launch.cpp)
  target_link_libraries(activation_replay PRIVATE cuda_emulator::cuda_emulator)
  target_compile_options(activation_replay PRIVATE -ffp-contract=off)
  add_test(NAME activation_installed
    COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/check.py"
      "$<TARGET_FILE:activation_replay>")
  set_tests_properties(activation_installed PROPERTIES TIMEOUT 120)
endif()
