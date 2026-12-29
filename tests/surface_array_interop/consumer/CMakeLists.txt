cmake_minimum_required(VERSION 3.18)
project(surface_array_interop_fixture LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

function(add_interop_target name src)
  add_executable(${name} ${src})
  target_link_libraries(${name} PRIVATE cuda_emulator::cuda_emulator)
  target_compile_features(${name} PRIVATE cxx_std_17)
  target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
endfunction()

add_interop_target(h2d_public h2d_public.cpp)
add_interop_target(h2d_bad_pitch h2d_public.cpp)
target_compile_definitions(h2d_bad_pitch PRIVATE FAULT_BAD_SRC_PITCH=1)

add_interop_target(d2h_public d2h_public.cpp)
add_interop_target(d2h_bad_pitch d2h_public.cpp)
target_compile_definitions(d2h_bad_pitch PRIVATE FAULT_BAD_DST_PITCH=1)

add_interop_target(d2d_public d2d_public.cpp)
add_interop_target(d2d_bad_offset d2d_public.cpp)
target_compile_definitions(d2d_bad_offset PRIVATE FAULT_OFFSET_SHIFT=1)
