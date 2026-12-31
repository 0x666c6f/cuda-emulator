cmake_minimum_required(VERSION 3.18)
project(texture_long_levels_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(long_levels_replay ../replay.cpp)
target_compile_features(long_levels_replay PRIVATE cxx_std_17)
target_link_libraries(long_levels_replay PRIVATE cuda_emulator::cuda_emulator)
