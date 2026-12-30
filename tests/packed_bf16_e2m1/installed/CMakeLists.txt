# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(packed_bf16_e2m1_installed LANGUAGES CXX)

find_package(cuda_emulator CONFIG REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
enable_testing()

foreach(target packed_replay packed_swap)
  add_executable(${target} consumer.cpp)
  target_link_libraries(${target} PRIVATE cuda_emulator::cuda_emulator)
endforeach()
target_compile_definitions(packed_swap PRIVATE SWAP_OUTPUT_LANES)

add_test(NAME packed_bf16_e2m1_installed
  COMMAND Python3::Interpreter -IB "${CMAKE_CURRENT_SOURCE_DIR}/check.py"
    "$<TARGET_FILE:packed_replay>" "$<TARGET_FILE:packed_swap>")
set_tests_properties(packed_bf16_e2m1_installed PROPERTIES TIMEOUT 30)
