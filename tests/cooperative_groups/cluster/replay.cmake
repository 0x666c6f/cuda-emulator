# SPDX-License-Identifier: Apache-2.0
set(here "${CMAKE_CURRENT_LIST_DIR}")
# Inject a real one-bit write error before the barrier in a separate
# executable. Leave the kernel used for the GB10 comparison unchanged.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${here}/cluster.cpp")
file(READ "${here}/cluster.cpp" source)
string(REPLACE "0xb0000000u | (b << 8) | t;"
       "0xb0000000u | (b << 8) | (t ^ unsigned(group.num_blocks() == 2 && b == 1 && t == 63));"
       faulty "${source}")
if(faulty STREQUAL source)
  message(FATAL_ERROR "Could not inject the corrupted peer write")
endif()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/cg_bad_peer.cpp" CONTENT "${faulty}" @ONLY)
add_executable(cg_bad_peer "${CMAKE_CURRENT_BINARY_DIR}/cg_bad_peer.cpp")
add_executable(cg_cluster "${here}/cluster.cpp")
foreach(target IN ITEMS cg_cluster cg_bad_peer)
  target_compile_definitions(${target} PRIVATE CUDA_EMU_ENABLE_CLUSTER)
  target_link_libraries(${target} PRIVATE cuda_emulator::cuda_emulator)
endforeach()
add_test(NAME cg_cluster_gb10 COMMAND python3 -IB "${here}/check_cluster.py"
         "${here}/cg-cluster-gb10.bin" "$<TARGET_FILE:cg_cluster>" "$<TARGET_FILE:cg_bad_peer>")
set_tests_properties(cg_cluster_gb10 PROPERTIES TIMEOUT 180)
# Register both block tests under literal names. The off mode builds the
# same source without cluster support and only runs in the standalone
# consumer; the root build already covers that schedule.
add_executable(cg_blocks_on "${here}/../groups.cpp")
target_compile_definitions(cg_blocks_on PRIVATE CUDA_EMU_ENABLE_CLUSTER)
target_link_libraries(cg_blocks_on PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cg_blocks_on COMMAND python3 -IB "${here}/../check.py" "$<TARGET_FILE:cg_blocks_on>")
set_tests_properties(cg_blocks_on PROPERTIES TIMEOUT 90)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_CURRENT_LIST_DIR)
  add_executable(cg_blocks_off "${here}/../groups.cpp")
  target_link_libraries(cg_blocks_off PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME cg_blocks_off COMMAND python3 -IB "${here}/../check.py" "$<TARGET_FILE:cg_blocks_off>")
  set_tests_properties(cg_blocks_off PROPERTIES TIMEOUT 90)
endif()
