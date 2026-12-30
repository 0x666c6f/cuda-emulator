cmake_minimum_required(VERSION 3.18)
project(texture_modes_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(modes_replay ../replay.cpp)
target_compile_features(modes_replay PRIVATE cxx_std_17)
target_link_libraries(modes_replay PRIVATE cuda_emulator::cuda_emulator)
