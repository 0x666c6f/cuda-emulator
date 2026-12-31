cmake_minimum_required(VERSION 3.18)
project(texture_corner_texels_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(corner_texels_replay ../replay.cpp)
target_compile_features(corner_texels_replay PRIVATE cxx_std_17)
target_link_libraries(corner_texels_replay PRIVATE cuda_emulator::cuda_emulator)
