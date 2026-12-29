cmake_minimum_required(VERSION 3.16)
project(installed_width512_normalization LANGUAGES CXX)
find_package(cuda_emulator CONFIG REQUIRED)

add_executable(norm_replay replay.cpp)
target_link_libraries(norm_replay PRIVATE cuda_emulator::cuda_emulator)
target_compile_options(norm_replay PRIVATE -ffp-contract=off)

set(replay_dir "share/normalization-width512")
install(TARGETS norm_replay RUNTIME DESTINATION "${replay_dir}")
install(PROGRAMS run-installed.sh DESTINATION "${replay_dir}")
install(FILES installed_check.py verify_reference.py compare.py freeze.py rational.py
  inputs.bin expect.bin gb10.bin SHA256SUMS gb10.sha256 DESTINATION "${replay_dir}")
