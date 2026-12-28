cmake_minimum_required(VERSION 3.16)
project(quickstart LANGUAGES CXX)

find_package(cuda_emulator 0.2 REQUIRED)
add_executable(quickstart main.cpp)
target_link_libraries(quickstart PRIVATE cuda_emulator::cuda_emulator)
