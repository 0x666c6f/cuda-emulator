cmake_minimum_required(VERSION 3.18)
project(texture_filter_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

# The CUDA sources of the captures on the installed emulator, and the bounds of the reads with several samples.
foreach(source POINT_ANISO VIEWS_MIXED)
  add_executable(${source} ../../texture/emulator.cpp)
  target_compile_definitions(${source} PRIVATE TEXTURE_${source})
endforeach()
add_executable(BOUNDS ../../texture/aniso_bounds.cpp)
foreach(program POINT_ANISO VIEWS_MIXED BOUNDS)
  target_compile_features(${program} PRIVATE cxx_std_17)
  target_link_libraries(${program} PRIVATE cuda_emulator::cuda_emulator)
endforeach()
