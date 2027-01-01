cmake_minimum_required(VERSION 3.20)
project(installed_runtime_array_descriptor_layout LANGUAGES CXX)

# Use only the relocated package, never a source-tree or system package.
find_package(cuda_emulator 0.2 CONFIG REQUIRED
  NO_CMAKE_ENVIRONMENT_PATH NO_SYSTEM_ENVIRONMENT_PATH NO_CMAKE_SYSTEM_PATH
  NO_CMAKE_PACKAGE_REGISTRY NO_CMAKE_SYSTEM_PACKAGE_REGISTRY)

# An object library deliberately has no link step: this is a compile-only ABI probe.
add_library(normal OBJECT abi.cpp)
target_link_libraries(normal PRIVATE cuda_emulator::cuda_emulator)
target_compile_features(normal PRIVATE cxx_std_17)
target_compile_options(normal PRIVATE -Wall -Wextra -Werror -pedantic)
