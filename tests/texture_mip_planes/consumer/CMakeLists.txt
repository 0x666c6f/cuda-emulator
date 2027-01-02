cmake_minimum_required(VERSION 3.18)
project(texture_mip_planes_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(mip_planes_replay ../replay.cpp)
target_compile_features(mip_planes_replay PRIVATE cxx_std_17)
target_link_libraries(mip_planes_replay PRIVATE cuda_emulator::cuda_emulator)
