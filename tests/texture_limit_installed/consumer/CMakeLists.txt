cmake_minimum_required(VERSION 3.18)
project(texture_limit_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

# The CUDA sources of the captures on the installed emulator.
foreach(source limit_filter long_sides side_limits)
  add_executable(${source}_consumer consumer.cpp)
  target_compile_features(${source}_consumer PRIVATE cxx_std_17)
  target_compile_definitions(${source}_consumer PRIVATE "CUDA_SOURCE=\"${source}.cu\"")
  target_include_directories(${source}_consumer PRIVATE "${TEXTURE_FIXTURE}")
  target_link_libraries(${source}_consumer PRIVATE cuda_emulator::cuda_emulator)
endforeach()

# The rule of a GB10 on the host. It does not get the emulator.
add_executable(limit_reference "${TEXTURE_FIXTURE}/limit_filter.cpp")
target_compile_features(limit_reference PRIVATE cxx_std_17)
target_compile_options(limit_reference PRIVATE -ffp-contract=off)
