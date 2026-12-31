# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(installed_group_async_reduce LANGUAGES CXX)

find_package(cuda_emulator 0.2 CONFIG REQUIRED)
enable_testing()
add_executable(cg_async_reduce fixture.cpp)
target_link_libraries(cg_async_reduce PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cg_async_reduce_gb10 COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/check.py" "$<TARGET_FILE:cg_async_reduce>"
  "${CMAKE_CURRENT_SOURCE_DIR}/gb10.bin")
set_tests_properties(cg_async_reduce_gb10 PROPERTIES TIMEOUT 90)
