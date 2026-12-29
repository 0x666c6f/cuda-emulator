cmake_minimum_required(VERSION 3.16)
project(surface_signatures_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED CONFIG PATHS "${CMAKE_PREFIX_PATH}" NO_DEFAULT_PATH)

add_library(surface_signature_probe OBJECT generated.cpp)
target_link_libraries(surface_signature_probe PRIVATE cuda_emulator::cuda_emulator)
target_compile_features(surface_signature_probe PRIVATE cxx_std_17)
target_compile_definitions(surface_signature_probe PRIVATE CUDA_EMU_ENABLE_VECTORS)
target_compile_options(surface_signature_probe PRIVATE -fmax-errors=0 -fdiagnostics-color=never)
