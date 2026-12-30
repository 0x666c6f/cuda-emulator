cmake_minimum_required(VERSION 3.16)
project(installed_mxf4_replay LANGUAGES CXX)
find_package(cuda_emulator CONFIG REQUIRED)
include(CTest)

if(BUILD_TESTING)
  add_executable(mxf4_replay warp.cpp)
  target_link_libraries(mxf4_replay PRIVATE cuda_emulator::cuda_emulator)
  target_compile_options(mxf4_replay PRIVATE -ffp-contract=off)
  add_test(NAME mxf4_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/check.py" "$<TARGET_FILE:mxf4_replay>" "${REPLAY_ARM}")
  set_tests_properties(mxf4_installed PROPERTIES TIMEOUT 100)
endif()
