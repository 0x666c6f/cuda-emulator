# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(sparse_unsigned_ref_xor_update_acceptance LANGUAGES CXX)

find_package(cuda_emulator 0.2 CONFIG REQUIRED)
enable_testing()
set_source_files_properties(fixture.cu PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x c++")
add_executable(cg_sparse_unsigned_ref_xor_update fixture.cu)
target_link_libraries(cg_sparse_unsigned_ref_xor_update PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cg_sparse_unsigned_ref_xor_update_gb10 COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/check.py" "$<TARGET_FILE:cg_sparse_unsigned_ref_xor_update>"
  "${CMAKE_CURRENT_SOURCE_DIR}/gb10.bin"
  "${CMAKE_CURRENT_SOURCE_DIR}/gb10-control.bin")
set_tests_properties(cg_sparse_unsigned_ref_xor_update_gb10 PROPERTIES TIMEOUT 90)
