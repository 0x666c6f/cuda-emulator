cmake_minimum_required(VERSION 3.18)
project(texture_corner_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(corner_replay ../replay.cpp)
target_compile_features(corner_replay PRIVATE cxx_std_17)
target_link_libraries(corner_replay PRIVATE cuda_emulator::cuda_emulator)

# It does not get the emulator.
add_executable(corner_reference ../reference.cpp)
target_compile_features(corner_reference PRIVATE cxx_std_17)
target_compile_options(corner_reference PRIVATE -ffp-contract=off)
