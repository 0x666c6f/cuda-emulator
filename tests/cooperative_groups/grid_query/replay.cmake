# SPDX-License-Identifier: Apache-2.0
foreach(target IN ITEMS cg_grid cg_grid_bad_valid cg_grid_bad_rank)
  add_executable(${target} "${CMAKE_CURRENT_LIST_DIR}/fixture.cpp")
  target_link_libraries(${target} PRIVATE cuda_emulator::cuda_emulator)
endforeach()
target_compile_definitions(cg_grid_bad_valid PRIVATE CG_GRID_VALID_FAULT)
target_compile_definitions(cg_grid_bad_rank PRIVATE CG_GRID_RANK_FAULT)
add_test(NAME cg_grid_gb10 COMMAND python3 -IB "${CMAKE_CURRENT_LIST_DIR}/check.py"
  "$<TARGET_FILE:cg_grid>" "$<TARGET_FILE:cg_grid_bad_valid>" "$<TARGET_FILE:cg_grid_bad_rank>")
set_tests_properties(cg_grid_gb10 PROPERTIES TIMEOUT 90)
