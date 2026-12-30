cmake_minimum_required(VERSION 3.18)
project(texture_gather_unnormalized_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(gather_unnormalized_replay ../replay.cpp)
target_compile_features(gather_unnormalized_replay PRIVATE cxx_std_17)
target_link_libraries(gather_unnormalized_replay PRIVATE cuda_emulator::cuda_emulator)
