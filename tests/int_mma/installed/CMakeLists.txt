# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(int_mma_installed_replay LANGUAGES CXX)

find_package(cuda_emulator CONFIG REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
enable_testing()

add_executable(int_mma_replay ../check.cpp)
target_link_libraries(int_mma_replay PRIVATE cuda_emulator::cuda_emulator)
foreach(form u4s4 u8s8)
  add_test(NAME int_mma_installed_${form}
    COMMAND Python3::Interpreter -IB "${CMAKE_CURRENT_SOURCE_DIR}/replay.py"
      "$<TARGET_FILE:int_mma_replay>" "${form}")
  set_tests_properties(int_mma_installed_${form} PROPERTIES TIMEOUT 30)
endforeach()
