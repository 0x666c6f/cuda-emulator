cmake_minimum_required(VERSION 3.18)
project(texture_border_nan_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(border_nan_replay ../replay.cpp)
target_compile_features(border_nan_replay PRIVATE cxx_std_17)
target_link_libraries(border_nan_replay PRIVATE cuda_emulator::cuda_emulator)
