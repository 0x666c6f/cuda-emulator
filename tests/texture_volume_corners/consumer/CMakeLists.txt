cmake_minimum_required(VERSION 3.18)
project(texture_volume_corners_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(volume_corners_replay ../replay.cpp)
target_compile_features(volume_corners_replay PRIVATE cxx_std_17)
target_link_libraries(volume_corners_replay PRIVATE cuda_emulator::cuda_emulator)
