# SPDX-License-Identifier: Apache-2.0
foreach(target IN ITEMS cg_copy cg_copy_eager_submit cg_copy_eager_wait)
  add_executable(${target} "${CMAKE_CURRENT_LIST_DIR}/fixture.cpp")
  target_link_libraries(${target} PRIVATE cuda_emulator::cuda_emulator)
endforeach()
target_compile_definitions(cg_copy_eager_submit PRIVATE CG_COPY_EARLY_SUBMIT)
target_compile_definitions(cg_copy_eager_wait PRIVATE CG_COPY_EARLY_WAIT)
add_test(NAME cg_copy_gb10 COMMAND python3 -IB "${CMAKE_CURRENT_LIST_DIR}/check.py"
  "$<TARGET_FILE:cg_copy>" "$<TARGET_FILE:cg_copy_eager_submit>" "$<TARGET_FILE:cg_copy_eager_wait>")
set_tests_properties(cg_copy_gb10 PROPERTIES TIMEOUT 90)
