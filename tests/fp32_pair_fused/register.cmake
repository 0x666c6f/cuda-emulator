if(BUILD_TESTING)
  add_executable(fp32_pair_fused_replay "${CMAKE_CURRENT_LIST_DIR}/replay.cpp")
  target_link_libraries(fp32_pair_fused_replay PRIVATE cuda_emulator::cuda_emulator)
  foreach(arm fused split swap)
    add_test(NAME fp32_pair_fused_${arm} COMMAND python3 -IB
      "${CMAKE_CURRENT_LIST_DIR}/check.py" "$<TARGET_FILE:fp32_pair_fused_replay>" "${arm}")
    set_tests_properties(fp32_pair_fused_${arm} PROPERTIES TIMEOUT 20)
  endforeach()
endif()
