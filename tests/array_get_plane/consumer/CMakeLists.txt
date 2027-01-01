cmake_minimum_required(VERSION 3.20)
project(array_get_plane_installed LANGUAGES CXX)

find_package(cuda_emulator CONFIG REQUIRED)

add_executable(array_get_plane_probe ../probe.cpp)
target_link_libraries(array_get_plane_probe PRIVATE cuda_emulator::cuda_emulator)
target_compile_features(array_get_plane_probe PRIVATE cxx_std_17)
target_compile_definitions(array_get_plane_probe PRIVATE CUDA_EMU_ENABLE_TEXTURES)  # the emulator's array functions, as in cuda_runtime.h
