cmake_minimum_required(VERSION 3.16)
project(quickstart LANGUAGES CXX)

find_package(sparkplug_cuda_emulator 0.1 REQUIRED)
add_executable(quickstart main.cpp)
target_link_libraries(quickstart PRIVATE sparkplug::cuda_emulator)
