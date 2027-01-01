cmake_minimum_required(VERSION 3.16)
project(device_limit_refusal LANGUAGES CXX)
find_package(cuda_emulator CONFIG REQUIRED)
add_executable(legacy replay.cpp)
add_executable(per-thread replay.cpp)
target_compile_definitions(per-thread PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM)
target_link_libraries(legacy PRIVATE cuda_emulator::sim)
target_link_libraries(per-thread PRIVATE cuda_emulator::sim)

if(DEFINED COMPARE) # compare.py of the fixture: then CTest runs it for both programs
  enable_testing()
  add_test(NAME limits_legacy COMMAND python3 -IB "${COMPARE}" "$<TARGET_FILE:legacy>" "legacy" "${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME limits_per-thread COMMAND python3 -IB "${COMPARE}" "$<TARGET_FILE:per-thread>" "per-thread" "${CMAKE_CURRENT_BINARY_DIR}")
endif()
