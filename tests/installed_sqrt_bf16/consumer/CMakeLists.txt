cmake_minimum_required(VERSION 3.20)
project(installed_sqrt_bf16 LANGUAGES CXX)

# Under CMAKE_PREFIX_PATH and nowhere else. The CMAKE_FIND_USE_* variables would hide make and the compiler too.
find_package(cuda_emulator 0.2 CONFIG REQUIRED
  NO_CMAKE_ENVIRONMENT_PATH NO_SYSTEM_ENVIRONMENT_PATH NO_CMAKE_SYSTEM_PATH
  NO_CMAKE_PACKAGE_REGISTRY NO_CMAKE_SYSTEM_PACKAGE_REGISTRY)
include(headers.cmake)
add_executable(consumer host.cpp kernel.cpp)
target_link_libraries(consumer PRIVATE cuda_emulator::cuda_emulator)
