cmake_minimum_required(VERSION 3.18)
project(texture_layer_blend_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(layer_blend_replay ../replay.cpp)
target_compile_features(layer_blend_replay PRIVATE cxx_std_17)
target_link_libraries(layer_blend_replay PRIVATE cuda_emulator::cuda_emulator)
