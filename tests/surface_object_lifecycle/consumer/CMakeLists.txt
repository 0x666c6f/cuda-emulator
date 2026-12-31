cmake_minimum_required(VERSION 3.18)
project(surface_object_lifecycle_consumer LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(cpu_fixture cpu_fixture.cpp)
target_link_libraries(cpu_fixture PRIVATE cuda_emulator::cuda_emulator)
target_compile_features(cpu_fixture PRIVATE cxx_std_17)

add_executable(cpu_bad_desc cpu_fixture.cpp)
target_link_libraries(cpu_bad_desc PRIVATE cuda_emulator::cuda_emulator)
target_compile_features(cpu_bad_desc PRIVATE cxx_std_17)
target_compile_definitions(cpu_bad_desc PRIVATE FAULT_BAD_DESC=1)

add_executable(cpu_bad_write cpu_fixture.cpp)
target_link_libraries(cpu_bad_write PRIVATE cuda_emulator::cuda_emulator)
target_compile_features(cpu_bad_write PRIVATE cxx_std_17)
target_compile_definitions(cpu_bad_write PRIVATE FAULT_BAD_WRITE=1)
