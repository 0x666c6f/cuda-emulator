# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, such as that of CUDA 13.5, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI. Moved here from CMakeLists.txt as it was in #541.
fixture_tests(NAMES libcudacxx_memcpy_async_barrier_gb10 libcudacxx_memcpy_async_barrier_guards libcudacxx_memcpy_async_barrier_wrong_guard libcudacxx_memcpy_async_barrier_early_fault libcudacxx_memcpy_async_barrier_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(libcudacxx_ma_barrier_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_memcpy_async_barrier/check.py")
add_executable(libcudacxx_memcpy_async_barrier_gb10_bin tests/libcudacxx_memcpy_async_barrier/gb10_check.cpp)
add_executable(libcudacxx_memcpy_async_barrier_wrong_guard_bin tests/libcudacxx_memcpy_async_barrier/gb10_check.cpp)
add_executable(libcudacxx_memcpy_async_barrier_guards_bin tests/libcudacxx_memcpy_async_barrier/check.cpp)
add_executable(libcudacxx_memcpy_async_barrier_early_fault_bin tests/libcudacxx_memcpy_async_barrier/check.cpp)
foreach(target
  libcudacxx_memcpy_async_barrier_gb10_bin
  libcudacxx_memcpy_async_barrier_wrong_guard_bin
  libcudacxx_memcpy_async_barrier_guards_bin
  libcudacxx_memcpy_async_barrier_early_fault_bin)
  target_include_directories(${target} BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_memcpy_async_barrier/overlay")
  target_link_libraries(${target} PRIVATE cuda_emulator::cuda_emulator)
  target_compile_definitions(${target} PRIVATE CCCL_DISABLE_FP16_SUPPORT)
  target_include_directories(${target} SYSTEM PRIVATE "${CUDA_EMULATOR_LIBCUDACXX}")
endforeach()
target_compile_definitions(libcudacxx_memcpy_async_barrier_wrong_guard_bin PRIVATE CUDA_EMU_FAULT_WRONG_GUARD)
target_compile_definitions(libcudacxx_memcpy_async_barrier_early_fault_bin PRIVATE CUDA_EMU_FAULT_MEMCPY_ASYNC_EARLY)
add_test(NAME libcudacxx_memcpy_async_barrier_gb10 COMMAND ${libcudacxx_ma_barrier_check} --gb10 "$<TARGET_FILE:libcudacxx_memcpy_async_barrier_gb10_bin>")
add_test(NAME libcudacxx_memcpy_async_barrier_guards COMMAND ${libcudacxx_ma_barrier_check} --guards "$<TARGET_FILE:libcudacxx_memcpy_async_barrier_guards_bin>")
add_test(NAME libcudacxx_memcpy_async_barrier_wrong_guard COMMAND ${libcudacxx_ma_barrier_check} --wrong-guard "$<TARGET_FILE:libcudacxx_memcpy_async_barrier_wrong_guard_bin>")
add_test(NAME libcudacxx_memcpy_async_barrier_early_fault COMMAND ${libcudacxx_ma_barrier_check} --early-fault "$<TARGET_FILE:libcudacxx_memcpy_async_barrier_early_fault_bin>")
add_test(NAME libcudacxx_memcpy_async_barrier_installed COMMAND ${libcudacxx_ma_barrier_check} --installed "${CMAKE_BINARY_DIR}" "${CUDA_EMULATOR_LIBCUDACXX}" "${CMAKE_CXX_COMPILER}")
set_tests_properties(
  libcudacxx_memcpy_async_barrier_gb10
  libcudacxx_memcpy_async_barrier_guards
  libcudacxx_memcpy_async_barrier_wrong_guard
  libcudacxx_memcpy_async_barrier_early_fault
  libcudacxx_memcpy_async_barrier_installed
  PROPERTIES TIMEOUT 180)
