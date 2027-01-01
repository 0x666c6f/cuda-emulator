cmake_minimum_required(VERSION 3.18)
project(texture_driver_arrays_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(driver_arrays_replay ../replay.cpp)
target_compile_features(driver_arrays_replay PRIVATE cxx_std_17)
target_link_libraries(driver_arrays_replay PRIVATE cuda_emulator::cuda_emulator)
