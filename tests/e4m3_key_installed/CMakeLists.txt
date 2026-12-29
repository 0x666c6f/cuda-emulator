cmake_minimum_required(VERSION 3.16)
project(installed_e4m3_key_widening LANGUAGES CXX)
find_package(cuda_emulator CONFIG REQUIRED)
add_executable(e4m3_key_replay check.cpp)
target_link_libraries(e4m3_key_replay PRIVATE cuda_emulator::cuda_emulator)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(capture_dir "${CMAKE_CURRENT_SOURCE_DIR}/../fp8_gb10")
set(expected "${CMAKE_CURRENT_BINARY_DIR}/e4m3-gb10.bin")
add_custom_command(OUTPUT "${expected}"
  COMMAND "${Python3_EXECUTABLE}" -IB "${CMAKE_CURRENT_SOURCE_DIR}/extract.py"
    "${capture_dir}/check.py" "${expected}"
  DEPENDS extract.py "${capture_dir}/check.py" "${capture_dir}/gb10.hex"
  VERBATIM)
add_custom_target(e4m3_key_expected DEPENDS "${expected}")
add_dependencies(e4m3_key_replay e4m3_key_expected)
install(TARGETS e4m3_key_replay RUNTIME DESTINATION share/e4m3-key-replay)
install(FILES verify.py "${expected}" DESTINATION share/e4m3-key-replay)
