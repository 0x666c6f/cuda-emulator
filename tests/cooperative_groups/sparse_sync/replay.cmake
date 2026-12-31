# SPDX-License-Identifier: Apache-2.0
add_executable(cg_sparse_sync "${CMAKE_CURRENT_LIST_DIR}/fixture.cpp")
target_link_libraries(cg_sparse_sync PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cg_sparse_sync COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/check.py"
  "$<TARGET_FILE:cg_sparse_sync>")
set_tests_properties(cg_sparse_sync PROPERTIES TIMEOUT 90)
