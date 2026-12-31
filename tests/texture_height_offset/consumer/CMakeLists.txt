cmake_minimum_required(VERSION 3.18)
project(texture_height_offset_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(height_offset_replay ../replay.cpp)
target_compile_features(height_offset_replay PRIVATE cxx_std_17)
target_link_libraries(height_offset_replay PRIVATE cuda_emulator::cuda_emulator)
