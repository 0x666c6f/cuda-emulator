cmake_minimum_required(VERSION 3.16)
project(installed_mx_underflow LANGUAGES CXX)
find_package(cuda_emulator CONFIG REQUIRED)
include(CTest)

if(BUILD_TESTING)
  foreach(path scalar warp)
    add_executable(${path} ${path}.cpp)
    target_link_libraries(${path} PRIVATE cuda_emulator::cuda_emulator)
    target_compile_options(${path} PRIVATE -ffp-contract=off)
  endforeach()
  add_test(NAME underflow_installed
    COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/check.py"
      "$<TARGET_FILE:scalar>" "$<TARGET_FILE:warp>" "${WRONG_FLOOR}")
  set_tests_properties(underflow_installed PROPERTIES TIMEOUT 150)
endif()
