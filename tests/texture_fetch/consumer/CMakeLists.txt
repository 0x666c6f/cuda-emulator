cmake_minimum_required(VERSION 3.18)
project(texture_fetch_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(fetch_replay ../replay.cpp)
target_compile_features(fetch_replay PRIVATE cxx_std_17)
target_link_libraries(fetch_replay PRIVATE cuda_emulator::cuda_emulator)
