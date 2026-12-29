cmake_minimum_required(VERSION 3.18)
project(surface_array_flags_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

function(add_matrix_target name)
  add_executable(${name} consumer.cpp)
  target_link_libraries(${name} PRIVATE cuda_emulator::cuda_emulator)
  target_compile_features(${name} PRIVATE cxx_std_17)
endfunction()

add_matrix_target(flags_consumer)
add_matrix_target(flags_bad_channel)
target_compile_definitions(flags_bad_channel PRIVATE FAULT_BAD_CHANNEL=1)
add_matrix_target(flags_bad_status)
target_compile_definitions(flags_bad_status PRIVATE FAULT_BAD_STATUS=1)
add_matrix_target(flags_bad_desc)
target_compile_definitions(flags_bad_desc PRIVATE FAULT_BAD_DESC=1)
