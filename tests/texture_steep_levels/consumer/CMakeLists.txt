cmake_minimum_required(VERSION 3.18)
project(texture_steep_levels_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(steep_levels_replay ../replay.cpp)
target_compile_features(steep_levels_replay PRIVATE cxx_std_17)
target_link_libraries(steep_levels_replay PRIVATE cuda_emulator::cuda_emulator)
