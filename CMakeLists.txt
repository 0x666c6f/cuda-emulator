cmake_minimum_required(VERSION 3.16)
project(sparkplug_cuda_sim VERSION 0.1.0 LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  message(FATAL_ERROR "The hosttest fiber implementation requires Linux and GNU C++.")
endif()

add_library(sparkplug_cuda_sim STATIC emu/cuda_emu.cpp)
target_compile_features(sparkplug_cuda_sim PUBLIC cxx_std_17)
target_compile_options(sparkplug_cuda_sim PUBLIC
  -fno-strict-aliasing
  -U_FORTIFY_SOURCE
  -fno-extern-tls-init
  -ffp-contract=off
)
target_include_directories(sparkplug_cuda_sim PUBLIC emu emu/include)

include(CTest)
if(BUILD_TESTING)
  add_executable(hosttest_smoke tests/hosttest_smoke.cpp)
  target_link_libraries(hosttest_smoke PRIVATE sparkplug_cuda_sim)
  add_test(NAME scalar_arithmetic COMMAND hosttest_smoke scalar)
  add_test(NAME warp_block_and_async COMMAND hosttest_smoke grid)
  add_test(NAME tensor_fragments COMMAND hosttest_smoke tensor)

  function(add_abort_test mode diagnostic)
    add_test(NAME "reject_${mode}"
      COMMAND "${CMAKE_COMMAND}"
        "-DTEST_BINARY=$<TARGET_FILE:hosttest_smoke>"
        "-DMODE=${mode}"
        "-DDIAGNOSTIC=${diagnostic}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/expect_abort.cmake")
  endfunction()

  add_abort_test(partial_barrier "some threads left the kernel, others wait at a barrier")
  add_abort_test(divergent_warp "the lanes of a warp are at different instructions")
  add_abort_test(unwaited_copy "a thread ends with a cp.async it never waited for")
  add_abort_test(shared_overrun "a write past the block's shared memory")
  add_abort_test(plain_ptx "an instruction the emulator does not have")
  add_abort_test(volatile_ptx "an instruction the emulator does not have")
endif()
