# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(installed_w25_replay LANGUAGES CXX)
find_package(cuda_emulator CONFIG REQUIRED)
include(CTest)

if(BUILD_TESTING)
  add_executable(w25_groups check.cpp)
  add_executable(w25_replay replay.cpp)
  foreach(target w25_groups w25_replay)
    target_link_libraries(${target} PRIVATE cuda_emulator::cuda_emulator)
  endforeach()
  add_test(NAME w25_integer_reference COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/check.py" "$<TARGET_FILE:w25_groups>")
  add_test(NAME w25_retained_gb10 COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/replay.py" "$<TARGET_FILE:w25_replay>")
  add_test(NAME w25_split_rounding_control COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/replay.py" "$<TARGET_FILE:w25_replay>" --separate-default)
  set_tests_properties(w25_integer_reference w25_retained_gb10 w25_split_rounding_control
    PROPERTIES TIMEOUT 150)
endif()
