cmake_minimum_required(VERSION 3.16)
project(fmad_subnormal_installed_replay LANGUAGES CXX)
find_package(cuda_emulator CONFIG REQUIRED)
include(CTest)

if(BUILD_TESTING)
  add_executable(replay replay.cpp)
  add_executable(force_split replay.cpp)
  add_executable(force_fused replay.cpp)
  target_compile_definitions(force_split PRIVATE INJECT_SPLIT)
  target_compile_definitions(force_fused PRIVATE INJECT_FUSED)
  foreach(target replay force_split force_fused)
    target_link_libraries(${target} PRIVATE cuda_emulator::cuda_emulator)
  endforeach()
  add_test(NAME fmad_capture_integrity COMMAND sha256sum --check captures.sha256)
  set_tests_properties(fmad_capture_integrity PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" FIXTURES_SETUP capture)
  add_test(NAME fmad_installed_gb10 COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/compare.py" "${CMAKE_CURRENT_SOURCE_DIR}" "$<TARGET_FILE:replay>")
  add_test(NAME fmad_installed_swapped COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/controls.py" "${CMAKE_CURRENT_SOURCE_DIR}"
    "$<TARGET_FILE:force_split>" "$<TARGET_FILE:force_fused>")
  set_tests_properties(fmad_installed_gb10 fmad_installed_swapped PROPERTIES TIMEOUT 20 FIXTURES_REQUIRED capture)
endif()
