# SPDX-License-Identifier: Apache-2.0
add_executable(cg_async_reduce "${CMAKE_CURRENT_LIST_DIR}/fixture.cpp")
target_link_libraries(cg_async_reduce PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cg_async_reduce_gb10 COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/check.py" "$<TARGET_FILE:cg_async_reduce>"
  "${CMAKE_CURRENT_LIST_DIR}/gb10.bin")
set_tests_properties(cg_async_reduce_gb10 PROPERTIES TIMEOUT 90)
