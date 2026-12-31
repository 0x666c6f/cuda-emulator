# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(graph_launch_attribute_types LANGUAGES CXX)
find_package(cuda_emulator CONFIG REQUIRED)
enable_testing()

# sdk.txt is what layout.cpp writes with the headers of CUDA 13.5, the same in both orders.
foreach(order API_FIRST RUNTIME_FIRST)
  foreach(config emu wrong)
    add_executable(${config}_${order} layout.cpp)
    target_compile_definitions(${config}_${order} PRIVATE ${order} $<$<STREQUAL:${config},wrong>:WRONG_LAYOUT>)
    target_link_libraries(${config}_${order} PRIVATE cuda_emulator::cuda_emulator)
    add_custom_command(TARGET ${config}_${order} POST_BUILD COMMAND ${config}_${order} > "${config}-${order}.txt")
  endforeach()
endforeach()
add_test(NAME layout_API_FIRST COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/check-layout.py"
  "${CMAKE_CURRENT_SOURCE_DIR}/sdk.txt" "emu-API_FIRST.txt" "wrong-API_FIRST.txt")
add_test(NAME layout_RUNTIME_FIRST COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/check-layout.py"
  "${CMAKE_CURRENT_SOURCE_DIR}/sdk.txt" "emu-RUNTIME_FIRST.txt" "wrong-RUNTIME_FIRST.txt")
