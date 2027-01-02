cmake_minimum_required(VERSION 3.18)
project(texture_driver_objects_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(driver_objects_replay ../replay.cpp)
target_compile_features(driver_objects_replay PRIVATE cxx_std_17)
target_link_libraries(driver_objects_replay PRIVATE cuda_emulator::cuda_emulator)
