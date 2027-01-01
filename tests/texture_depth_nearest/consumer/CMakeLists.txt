cmake_minimum_required(VERSION 3.18)
project(texture_depth_nearest_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(depth_nearest_replay ../replay.cpp)
target_compile_features(depth_nearest_replay PRIVATE cxx_std_17)
target_link_libraries(depth_nearest_replay PRIVATE cuda_emulator::cuda_emulator)
