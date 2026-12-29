cmake_minimum_required(VERSION 3.16)
project(installed_nonfused_pairs LANGUAGES CXX)
find_package(cuda_emulator CONFIG REQUIRED)
include(CTest)

if(BUILD_TESTING)
  add_executable(pair_replay replay.cpp)
  target_link_libraries(pair_replay PRIVATE cuda_emulator::cuda_emulator)
  foreach(arm nominal single-lane)
    add_test(NAME pairs_${arm} COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/check.py" "$<TARGET_FILE:pair_replay>" "${arm}")
    set_tests_properties(pairs_${arm} PROPERTIES TIMEOUT 45)
  endforeach()
endif()
