cmake_minimum_required(VERSION 3.16)
project(installed_vector_dot_replay LANGUAGES CXX)
find_package(cuda_emulator CONFIG REQUIRED)
include(CTest)

if(BUILD_TESTING)
  add_executable(vector_dot_replay cpu.cpp)
  target_link_libraries(vector_dot_replay PRIVATE cuda_emulator::cuda_emulator)
  target_compile_definitions(vector_dot_replay PRIVATE CUDA_EMU_ENABLE_VECTORS)
  add_test(NAME vector_dot_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/check.py" "$<TARGET_FILE:vector_dot_replay>")
  set_tests_properties(vector_dot_installed PROPERTIES TIMEOUT 120) # its checker works out 320,764 cases in Python
endif()
