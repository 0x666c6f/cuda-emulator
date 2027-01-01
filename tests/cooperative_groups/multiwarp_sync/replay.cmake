# SPDX-License-Identifier: Apache-2.0
add_executable(cg_multiwarp_sync_fixture "${CMAKE_CURRENT_LIST_DIR}/sync.cpp")
target_link_libraries(cg_multiwarp_sync_fixture PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cg_multiwarp_sync_fixture COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/check.py"
  "$<TARGET_FILE:cg_multiwarp_sync_fixture>")
set_tests_properties(cg_multiwarp_sync_fixture PROPERTIES TIMEOUT 90)
add_test(NAME cg_multiwarp_sibling_reference COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/sibling_reference.py")
set_tests_properties(cg_multiwarp_sibling_reference PROPERTIES TIMEOUT 30)
