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

# The three commands of run-installed.sh.
enable_testing()
add_test(NAME width512_reference COMMAND python3 -B "${CMAKE_CURRENT_SOURCE_DIR}/verify_reference.py")
add_test(NAME width512_nominal COMMAND python3 -B "${CMAKE_CURRENT_SOURCE_DIR}/installed_check.py" "$<TARGET_FILE:norm_replay>" "nominal")
add_test(NAME width512_partial-only COMMAND python3 -B "${CMAKE_CURRENT_SOURCE_DIR}/installed_check.py" "$<TARGET_FILE:norm_replay>" "partial-only")
