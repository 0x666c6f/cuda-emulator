# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(installed_multiwarp_scan_update LANGUAGES CXX)

find_package(cuda_emulator 0.2 CONFIG REQUIRED)
enable_testing()
add_executable(cg_multiwarp_scan_update fixture.cpp)
target_link_libraries(cg_multiwarp_scan_update PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cg_multiwarp_scan_update_gb10 COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/check.py" "$<TARGET_FILE:cg_multiwarp_scan_update>"
  "${CMAKE_CURRENT_SOURCE_DIR}/gb10.bin")
set_tests_properties(cg_multiwarp_scan_update_gb10 PROPERTIES TIMEOUT 90)
