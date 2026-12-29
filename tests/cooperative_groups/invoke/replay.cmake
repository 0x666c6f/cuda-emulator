# SPDX-License-Identifier: Apache-2.0
set(here "${CMAKE_CURRENT_LIST_DIR}")
# Positive control. Vary all three elections in a private header.
# The checker must independently infer the winner of each individual call.
set(header "cooperative_groups/details/invoke.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${cg_invoke_header_dir}/${header}")
file(READ "${cg_invoke_header_dir}/${header}" original)
string(REPLACE "source = invoke_rank(group);" "source = (invoke_rank(group) + (sizeof(Result) == 4 ? group.size() / 2 : (group.size() - 1) / 2)) % group.size();"
       alternate "${original}")
string(REPLACE "source = details::invoke_rank(group);" "source = group.size() - 1 - details::invoke_rank(group);"
       varied "${alternate}")
if(alternate STREQUAL original OR varied STREQUAL alternate)
  message(FATAL_ERROR "Could not vary the broadcast election")
endif()
set(control "${CMAKE_CURRENT_BINARY_DIR}/cg_invoke_control")
file(CONFIGURE OUTPUT "${control}/${header}" CONTENT "${varied}" @ONLY)
foreach(target IN ITEMS cg_invoke cg_invoke_alternate)
  add_executable(${target} "${here}/invoke.cpp")
  target_link_libraries(${target} PRIVATE cuda_emulator::cuda_emulator)
endforeach()
target_include_directories(cg_invoke_alternate BEFORE PRIVATE "${control}")
add_test(NAME cg_invoke_gb10 COMMAND python3 -IB "${here}/check.py"
         "$<TARGET_FILE:cg_invoke>" "$<TARGET_FILE:cg_invoke_alternate>")
set_tests_properties(cg_invoke_gb10 PROPERTIES TIMEOUT 180)
