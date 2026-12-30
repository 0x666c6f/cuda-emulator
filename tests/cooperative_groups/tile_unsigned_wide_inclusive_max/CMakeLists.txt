# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(installed_tile_unsigned_wide_inclusive_max LANGUAGES CXX)
find_package(cuda_emulator 0.2 CONFIG REQUIRED)
enable_testing()
set_source_files_properties(fixture.cu PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x c++")
add_executable(cg_tile_unsigned_wide_inclusive_max fixture.cu)
target_link_libraries(cg_tile_unsigned_wide_inclusive_max PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cg_tile_unsigned_wide_inclusive_max_gb10 COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/check.py" "$<TARGET_FILE:cg_tile_unsigned_wide_inclusive_max>")
set_tests_properties(cg_tile_unsigned_wide_inclusive_max_gb10 PROPERTIES TIMEOUT 90)
