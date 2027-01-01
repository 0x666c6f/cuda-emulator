cmake_minimum_required(VERSION 3.18)
project(texture_gather_layers_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(gather_layers_replay ../replay.cpp)
target_compile_features(gather_layers_replay PRIVATE cxx_std_17)
target_link_libraries(gather_layers_replay PRIVATE cuda_emulator::cuda_emulator)
