cmake_minimum_required(VERSION 3.16)
project(cuda_emulator VERSION 0.3.0 HOMEPAGE_URL https://github.com/0x666c6f/cuda-emulator LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  message(FATAL_ERROR "The fiber implementation requires Linux and GNU C++.")
endif()

# cuda_emulator::sim is the library. cuda_emulator::cuda_emulator is the one to link, here and from the installed package.
add_library(cuda_emulator_sim STATIC emu/api.cpp emu/cuda_emu.cpp)
add_library(cuda_emulator::sim ALIAS cuda_emulator_sim)
add_library(cuda_emulator INTERFACE)
target_link_libraries(cuda_emulator INTERFACE cuda_emulator_sim)
add_library(cuda_emulator::cuda_emulator ALIAS cuda_emulator)
target_compile_features(cuda_emulator_sim PUBLIC cxx_std_17)
target_compile_options(cuda_emulator_sim PUBLIC
  -fno-strict-aliasing
  -U_FORTIFY_SOURCE
  -fno-extern-tls-init
  -ffp-contract=off
)
# Opt-in: who links this one gets the race check for shared memory (docs/CUDA_SCOPE.md). It replaces memcpy, memmove and
# memset in the program, so it is no part of the library above.
add_library(cuda_emulator_races STATIC emu/shared_races.cpp)
add_library(cuda_emulator::races ALIAS cuda_emulator_races)
target_link_libraries(cuda_emulator_races PUBLIC cuda_emulator_sim)
target_compile_options(cuda_emulator_races
  PUBLIC -fno-lto # with it the compiler leaves its calls to the link, which makes none
  PRIVATE -fno-sanitize=thread
  INTERFACE -fsanitize=thread -fno-builtin-memcpy -fno-builtin-memmove -fno-builtin-memset)
target_compile_definitions(cuda_emulator_races INTERFACE CUDA_EMU_SHARED_RACES)

include(GNUInstallDirs)
set(package_include "${CMAKE_INSTALL_INCLUDEDIR}/cuda-emulator")
target_include_directories(cuda_emulator_sim PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/emu>"
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/emu/include>"
  "$<INSTALL_INTERFACE:${package_include}>"
  "$<INSTALL_INTERFACE:${package_include}/include>"
)

# The package is the core alone: headers, archives, CMake files and licenses.
include(CMakePackageConfigHelpers)
set(package_cmake "${CMAKE_INSTALL_LIBDIR}/cmake/cuda_emulator")
set_target_properties(cuda_emulator_sim PROPERTIES EXPORT_NAME sim)
set_target_properties(cuda_emulator_races PROPERTIES EXPORT_NAME races)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/cuda_emulator-config-version.cmake"
  COMPATIBILITY SameMinorVersion)
install(TARGETS cuda_emulator cuda_emulator_sim cuda_emulator_races EXPORT cuda_emulator ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(EXPORT cuda_emulator NAMESPACE cuda_emulator:: FILE cuda_emulator-targets.cmake
  DESTINATION "${package_cmake}")
install(FILES cmake/cuda_emulator-config.cmake
  "${CMAKE_CURRENT_BINARY_DIR}/cuda_emulator-config-version.cmake" DESTINATION "${package_cmake}")
install(DIRECTORY emu/ DESTINATION "${package_include}" FILES_MATCHING PATTERN "*.h")
install(FILES LICENSE NOTICE LICENSES/BSD-3-Clause-CUTLASS.txt
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/cuda-emulator")

include(CTest)
if(BUILD_TESTING)
  add_executable(hosttest_smoke tests/hosttest_smoke.cpp)
  target_link_libraries(hosttest_smoke PRIVATE cuda_emulator_sim)
  add_test(NAME scalar_arithmetic COMMAND hosttest_smoke scalar)
  add_test(NAME warp_block_and_async COMMAND hosttest_smoke grid)
  add_test(NAME common_barriers COMMAND hosttest_smoke barriers)
  add_test(NAME tensor_fragments COMMAND hosttest_smoke tensor)

  add_executable(quickstart examples/quickstart/main.cpp)
  target_link_libraries(quickstart PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME quickstart COMMAND quickstart)

  add_executable(api tests/api.cpp)
  target_link_libraries(api PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME api_and_abi COMMAND api)

  add_executable(generator tests/generator/check.cpp)
  target_link_libraries(generator PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME generator_default COMMAND generator default)
  add_test(NAME generator_seed COMMAND generator seed)

  add_executable(async_groups tests/async_groups/check.cpp)
  target_link_libraries(async_groups PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME async_groups COMMAND async_groups)

  add_executable(router_ties tests/router_ties/check.cpp)
  target_link_libraries(router_ties PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME router_ties COMMAND router_ties)

  add_executable(launch_ex tests/launch_ex/check.cpp)
  target_link_libraries(launch_ex PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME launch_ex_values COMMAND launch_ex values)

  add_executable(launch_count tests/launch_count/check.cpp tests/launch_count/at_abort.cpp)
  add_executable(launch_count_early tests/shared_races/start.cpp tests/launch_count/at_abort.cpp)
  target_link_libraries(launch_count_early PRIVATE cuda_emulator::races)
  foreach(target launch_count launch_count_early)
    target_link_options(${target} PRIVATE "LINKER:--wrap=abort")
  endforeach()
  add_test(NAME launch_count_refusals COMMAND "${CMAKE_COMMAND}" "-DPROGRAM=$<TARGET_FILE:launch_count>"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/launch_count/refusal.cmake")
  add_test(NAME launch_count_early COMMAND "${CMAKE_COMMAND}" "-DEARLY=$<TARGET_FILE:launch_count_early>"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/launch_count/refusal.cmake")
  target_link_libraries(launch_count PRIVATE cuda_emulator::cuda_emulator -pthread)
  add_test(NAME launch_count COMMAND launch_count)

  # Two rows of a slot reduction as a GB10 wrote them.
  add_executable(slot_reduce_gb10 tests/slot_reduce_gb10/check.cpp)
  target_link_libraries(slot_reduce_gb10 PRIVATE cuda_emulator::cuda_emulator)
  foreach(way once twice)
    add_test(NAME slot_reduce_gb10_${way} COMMAND slot_reduce_gb10 "${CMAKE_CURRENT_SOURCE_DIR}/tests/slot_reduce_gb10/rows.txt" ${way})
  endforeach()

  # The sum inside a tensor instruction, against the words of a GB10.
  add_executable(mma_gb10 tests/mma_gb10/check.cpp)
  target_link_libraries(mma_gb10 PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME mma_gb10_device COMMAND mma_gb10 device "${CMAKE_CURRENT_SOURCE_DIR}/tests/mma_gb10/gb10.txt")
  foreach(part rule places kept)
    add_test(NAME mma_gb10_${part} COMMAND mma_gb10 ${part})
  endforeach()

  # Runs hosttest_smoke in this mode, or the program given behind the diagnostic.
  function(add_abort_test mode diagnostic)
    set(program hosttest_smoke)
    if(ARGC GREATER 2)
      set(program "${ARGV2}")
    endif()
    add_test(NAME "reject_${mode}"
      COMMAND "${CMAKE_COMMAND}"
        "-DTEST_BINARY=$<TARGET_FILE:${program}>"
        "-DMODE=${mode}"
        "-DDIAGNOSTIC=${diagnostic}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/expect_abort.cmake")
  endfunction()

  add_executable(syncthreads_or tests/syncthreads_or/check.cpp)
  target_link_libraries(syncthreads_or PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME syncthreads_or_values COMMAND syncthreads_or values)
  foreach(mode syncthreads_or_host syncthreads_or_callback)
    add_abort_test(${mode} "__syncthreads_or outside a running block" syncthreads_or)
  endforeach()
  add_abort_test(syncthreads_or_partial "some threads left the kernel, others wait at a barrier" syncthreads_or)
  foreach(mode syncthreads_or_split syncthreads_or_mixed)
    add_abort_test(${mode} "threads of a block are at different barriers" syncthreads_or)
  endforeach()

  add_executable(syncwarp tests/syncwarp/check.cpp)
  target_compile_options(syncwarp PRIVATE -fsanitize=nonnull-attribute -fno-sanitize-recover=nonnull-attribute)
  target_link_libraries(syncwarp PRIVATE cuda_emulator::cuda_emulator -fsanitize=undefined)
  add_test(NAME syncwarp COMMAND syncwarp)

  add_executable(warp_scratch tests/warp_scratch/check.cpp)
  target_link_libraries(warp_scratch PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME warp_scratch_values COMMAND warp_scratch values)
  add_abort_test(scratch_host "warp scratch outside a running lane" warp_scratch)
  add_abort_test(scratch_bounds "invalid warp scratch access" warp_scratch)
  add_abort_test(scratch_unwritten "uninitialized warp scratch" warp_scratch)
  add_abort_test(scratch_writers "unordered warp scratch writer" warp_scratch)
  add_abort_test(scratch_owner "warp scratch used by another warp" warp_scratch)
  add_abort_test(scratch_publish "unordered warp scratch writer" warp_scratch)
  add_abort_test(scratch_reuse "warp scratch reused before peer reads complete" warp_scratch)
  foreach(level 0 2 3) # what the compiler inlines must not get past the check
    add_executable(shared_races_O${level} tests/shared_races/check.cpp)
    target_link_libraries(shared_races_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(shared_races_O${level} PRIVATE -O${level})
    add_test(NAME shared_races_O${level} COMMAND shared_races_O${level})
  endforeach()
  add_executable(shared_races_off tests/shared_races/check.cpp)
  target_link_libraries(shared_races_off PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME shared_races_off COMMAND shared_races_off)
  # One source, linked with and without the check, with link-time optimization asked for, and with the check but one file
  # without it, or with one whose accesses the compiler does not report because -flto came last.
  add_executable(cp_async_plain tests/shared_races/cp_async.cpp)
  target_link_libraries(cp_async_plain PRIVATE cuda_emulator::cuda_emulator)
  add_executable(cp_async_checked tests/shared_races/cp_async.cpp)
  target_link_libraries(cp_async_checked PRIVATE cuda_emulator::races)
  add_library(cp_async_object OBJECT tests/shared_races/cp_async.cpp)
  target_link_libraries(cp_async_object PRIVATE cuda_emulator::cuda_emulator)
  target_compile_definitions(cp_async_object PRIVATE main=other_main)
  add_executable(cp_async_partly tests/shared_races/cp_async.cpp $<TARGET_OBJECTS:cp_async_object>)
  target_link_libraries(cp_async_partly PRIVATE cuda_emulator::races)
  add_executable(cp_async_lto tests/shared_races/cp_async.cpp)
  target_link_libraries(cp_async_lto PRIVATE cuda_emulator::races)
  set_target_properties(cp_async_lto PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON)
  add_library(cp_async_silent_object OBJECT tests/shared_races/cp_async.cpp)
  target_link_libraries(cp_async_silent_object PRIVATE cuda_emulator::cuda_emulator)
  target_compile_options(cp_async_silent_object PRIVATE
    $<TARGET_PROPERTY:cuda_emulator_races,INTERFACE_COMPILE_OPTIONS> -flto)
  target_compile_definitions(cp_async_silent_object PRIVATE CUDA_EMU_SHARED_RACES main=other_main)
  add_executable(cp_async_silent tests/shared_races/cp_async.cpp $<TARGET_OBJECTS:cp_async_silent_object>)
  target_link_libraries(cp_async_silent PRIVATE cuda_emulator::races)
  foreach(kind plain checked lto partly silent)
    add_test(NAME shared_races_${kind} COMMAND "${CMAKE_COMMAND}" -DKIND=${kind} "-DPROGRAM=$<TARGET_FILE:cp_async_${kind}>"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/shared_races/cp_async.cmake")
  endforeach()
  # Launches in main, in constructors and before them. In the last program -flto came last.
  foreach(kind plain checked silent)
    add_executable(races_start_${kind} tests/shared_races/start.cpp)
    add_test(NAME shared_races_start_${kind} COMMAND "${CMAKE_COMMAND}" -DKIND=${kind} "-DPROGRAM=$<TARGET_FILE:races_start_${kind}>"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/shared_races/start.cmake")
  endforeach()
  target_link_libraries(races_start_plain PRIVATE cuda_emulator::cuda_emulator)
  target_link_libraries(races_start_checked PRIVATE cuda_emulator::races)
  add_library(races_lto_last INTERFACE)
  target_compile_options(races_lto_last INTERFACE -flto)
  target_link_libraries(races_start_silent PRIVATE cuda_emulator::races races_lto_last)
  # Another project uses the installed package, in Release with link-time optimization.
  add_test(NAME shared_races_package COMMAND "${CMAKE_COMMAND}" "-DEMULATOR_BUILD=${CMAKE_BINARY_DIR}"
    "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/shared_races_package" "-DCXX=${CMAKE_CXX_COMPILER}" "-DNM=${CMAKE_NM}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/shared_races/package.cmake")

  add_executable(block_order tests/block_order.cpp)
  target_link_libraries(block_order PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME block_order_values COMMAND block_order)
  add_abort_test(block_order_name "invalid block order" block_order)
  add_abort_test(block_order_seed "invalid block order" block_order)
  add_abort_test(block_order_size "too many blocks for seeded order" block_order)

  add_executable(barrier_rounds tests/barrier_rounds/check.cpp)
  target_link_libraries(barrier_rounds PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME barrier_rounds_values COMMAND barrier_rounds values)
  add_abort_test(syncwarp_sites "lanes of a warp are at different __syncwarp calls" barrier_rounds)
  add_abort_test(syncwarp_round "lanes of a warp are at different rounds of a __syncwarp" barrier_rounds)
  add_abort_test(syncwarp_host "__syncwarp outside a running warp" barrier_rounds)
  add_abort_test(syncthreads_round "threads of a block are at different rounds of a barrier" barrier_rounds)
  add_abort_test(syncthreads_round_host "__syncthreads outside a running block" barrier_rounds)
  add_abort_test(syncthreads_or_round_host "__syncthreads_or outside a running block" barrier_rounds)
  add_abort_test(syncthreads_or_round_mismatch "threads of a block are at different rounds of a barrier" barrier_rounds)
  add_abort_test(syncthreads_round_mixed "threads of a block are at different rounds of a barrier" barrier_rounds)

  add_executable(interleaved_blocks tests/interleaved_blocks/check.cpp)
  target_link_libraries(interleaved_blocks PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME interleaved_blocks_values COMMAND interleaved_blocks values)
  add_abort_test(active_blocks_zero "invalid active block count" interleaved_blocks)
  add_abort_test(active_blocks_high "invalid active block count" interleaved_blocks)
  add_abort_test(active_blocks_empty "invalid active block count" interleaved_blocks)
  add_abort_test(set_active_blocks_high "invalid active block count" interleaved_blocks)
  add_abort_test(switch_seed_bad "invalid block switch seed" interleaved_blocks)
  add_abort_test(switch_seed_empty "invalid block switch seed" interleaved_blocks)
  add_abort_test(shared_static_null "shared_static: nonnull base and positive size required" interleaved_blocks)
  add_abort_test(shared_static_zero "shared_static: nonnull base and positive size required" interleaved_blocks)
  add_abort_test(shared_static_overflow "shared_static: region overflows address space" interleaved_blocks)
  add_abort_test(shared_static_overlap_smem "shared_static: overlaps launch shared region" interleaved_blocks)
  add_abort_test(shared_static_overlap_static "shared_static: overlaps another static shared region" interleaved_blocks)
  add_abort_test(block_yield_host "block_yield outside a running fiber" interleaved_blocks)
  add_abort_test(interleaved_barrier "threads of a block are at different barriers" interleaved_blocks)
  add_abort_test(interleaved_unwaited_copy "a thread ends with a cp.async it never waited for" interleaved_blocks)
  add_abort_test(interleaved_overrun "a write past the block's shared memory" interleaved_blocks)

  add_executable(interleaved_races tests/interleaved_blocks/races.cpp)
  target_link_libraries(interleaved_races PRIVATE cuda_emulator::races)
  add_test(NAME interleaved_races_values COMMAND interleaved_races values)
  add_test(NAME reject_interleaved_static_race
    COMMAND "${CMAKE_COMMAND}"
      "-DTEST_BINARY=$<TARGET_FILE:interleaved_races>"
      "-DMODE=interleaved_static_race"
      "-DPATTERN=a data race in shared memory at byte [0-9]+: "
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/interleaved_blocks/expect_match.cmake")
  add_test(NAME reject_interleaved_cpasync_race
    COMMAND "${CMAKE_COMMAND}"
      "-DTEST_BINARY=$<TARGET_FILE:interleaved_races>"
      "-DMODE=interleaved_cpasync_race"
      "-DPATTERN=a data race in shared memory at byte [0-9]+: no barrier orders this read .* and the write \\(code 0x[0-9a-f]+\\) \\(in-flight cp\\.async\\)"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/interleaved_blocks/expect_match.cmake")
  add_test(NAME reject_interleaved_cpasync_4b_race
    COMMAND "${CMAKE_COMMAND}"
      "-DTEST_BINARY=$<TARGET_FILE:interleaved_races>"
      "-DMODE=interleaved_cpasync_4b_race"
      "-DPATTERN=a data race in shared memory at byte [0-9]+: no barrier orders this read .* and the write \\(code 0x[0-9a-f]+\\) \\(in-flight cp\\.async\\)"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/interleaved_blocks/expect_match.cmake")
  add_abort_test(interleaved_unreg_tls "unregistered static __shared__ accessed with interleaved blocks; call emu::shared_static" interleaved_races)

  # Recorded RTX 4060 Ti (sm_89, CUDA 13.5) parity for ABI 3 isolation, cp.async, barrier rounds, and race/sync checks.
  add_executable(sm89_abi3 tests/sm89_abi3/check.cpp)
  target_link_libraries(sm89_abi3 PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME sm89_abi3_device COMMAND sm89_abi3 "${CMAKE_CURRENT_SOURCE_DIR}/tests/sm89_abi3/sm89.txt")
  add_executable(sm89_abi3_ext tests/sm89_abi3/check_ext.cpp)
  target_link_libraries(sm89_abi3_ext PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME sm89_abi3_ext_device COMMAND sm89_abi3_ext "${CMAKE_CURRENT_SOURCE_DIR}/tests/sm89_abi3/sm89_ext.txt")
  add_executable(sm89_abi3_races tests/sm89_abi3/check_races.cpp)
  target_link_libraries(sm89_abi3_races PRIVATE cuda_emulator::races)
  add_test(NAME sm89_abi3_observations COMMAND sm89_abi3_races observations "${CMAKE_CURRENT_SOURCE_DIR}/tests/sm89_abi3/sm89_observations.txt")
  add_test(NAME reject_sm89_abi3_cpasync_race
    COMMAND "${CMAKE_COMMAND}"
      "-DTEST_BINARY=$<TARGET_FILE:sm89_abi3_races>"
      "-DMODE=race_cpasync"
      "-DPATTERN=a data race in shared memory at byte [0-9]+: no barrier orders this read .* and the write \\(code 0x[0-9a-f]+\\) \\(in-flight cp\\.async\\)"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/interleaved_blocks/expect_match.cmake")
  add_test(NAME reject_sm89_abi3_static_shfl
    COMMAND "${CMAKE_COMMAND}"
      "-DTEST_BINARY=$<TARGET_FILE:sm89_abi3_races>"
      "-DMODE=race_static_shfl"
      "-DPATTERN=a data race in shared memory at byte [0-9]+: no barrier orders this read .* and the write "
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/interleaved_blocks/expect_match.cmake")
  add_abort_test(sm89_abi3_syncwarp_sites "lanes of a warp are at different __syncwarp calls" sm89_abi3_races)
  add_abort_test(sm89_abi3_syncwarp_round_skip "lanes of a warp are at different rounds of a __syncwarp" sm89_abi3_races)
  foreach(case static_atomic_add static_atomic_max static_memcpy12 static_memset16 static_memcpy64)
    add_test(NAME reject_sm89_abi3_${case}
      COMMAND "${CMAKE_COMMAND}"
        "-DTEST_BINARY=$<TARGET_FILE:sm89_abi3_races>"
        "-DMODE=sm89_abi3_${case}"
        "-DPATTERN=a data race in shared memory at byte [0-9]+: no barrier orders this (read|write|atomic)"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/interleaved_blocks/expect_match.cmake")
  endforeach()
  add_test(NAME reject_sm89_abi3_cpasync_ldmatrix
    COMMAND "${CMAKE_COMMAND}"
      "-DTEST_BINARY=$<TARGET_FILE:sm89_abi3_races>"
      "-DMODE=sm89_abi3_cpasync_ldmatrix"
      "-DPATTERN=a data race in shared memory at byte [0-9]+: no barrier orders this ldmatrix and the write "
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/interleaved_blocks/expect_match.cmake")
  add_abort_test(sm89_abi3_syncthreads_round_skip "threads of a block are at different rounds of a barrier" sm89_abi3_races)
  add_abort_test(sm89_abi3_syncthreads_sites "threads of a block are at different barriers" sm89_abi3_races)

  foreach(mode block_host block_callback)
    add_abort_test(${mode} "__syncthreads outside a running block")
    set_tests_properties(reject_${mode} PROPERTIES TIMEOUT 5)
  endforeach()
  add_abort_test(partial_barrier "some threads left the kernel, others wait at a barrier")
  foreach(mode split_barrier split_warp one_lane_barrier skipped_barrier called_barrier)
    add_abort_test(${mode} "threads of a block are at different barriers")
  endforeach()
  add_abort_test(divergent_warp "the lanes of a warp are at different instructions")
  add_abort_test(unwaited_copy "a thread ends with a cp.async it never waited for")
  add_abort_test(shared_overrun "a write past the block's shared memory")
  add_abort_test(plain_ptx "an instruction the emulator does not have")
  add_abort_test(volatile_ptx "an instruction the emulator does not have")

  add_abort_test(null_config "a launch without a configuration" launch_ex)
  add_abort_test(null_kernel "a launch without a kernel" launch_ex)
  add_abort_test(null_attributes "launch attributes are counted and not given" launch_ex)
  add_abort_test(unknown_attribute "a launch attribute the emulator does not have" launch_ex)
  foreach(mode empty_x empty_y empty_z)
    add_abort_test(${mode} "a launch of an empty grid" launch_ex)
  endforeach()
  foreach(mode grid_x grid_y grid_z)
    add_abort_test(${mode} "a larger grid than a device takes" launch_ex)
  endforeach()
  add_abort_test(block_x "a larger block than a device takes" launch_ex)
  foreach(mode block_empty block_part block_y block_z)
    add_abort_test(${mode} "blocks are whole warps in x" launch_ex)
  endforeach()
  add_abort_test(smem_device "more shared memory than a block of the device may have" launch_ex)
  add_abort_test(smem_region "the test's shared region is too small" launch_ex)
  add_abort_test(nested "a launch from inside a kernel" launch_ex)

  add_executable(dsub_rn tests/dsub_rn/check.cpp)
  target_link_libraries(dsub_rn PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME dsub_rn_edges COMMAND dsub_rn edges)
  foreach(mode qnan snan pos_inf_pair neg_inf_pair)
    add_abort_test(dsub_rn_${mode} "dsub_rn has no exact NaN encoding" dsub_rn)
  endforeach()

  add_executable(tensor_inputs tests/tensor_inputs/check.cpp)
  target_link_libraries(tensor_inputs PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME tensor_input_values COMMAND tensor_inputs values)
  foreach(mode fp16_nan_lo fp16_nan_hi bf16_nan_lo bf16_nan_hi)
    add_abort_test(${mode} "NaN in finite E4M3 pair" tensor_inputs)
  endforeach()
  foreach(mode gather_null gather_unaligned)
    add_abort_test(${mode} "gather16 needs a nonnull aligned address" tensor_inputs)
  endforeach()
  foreach(mode gather_no_base gather_before gather_short gather_tail gather_wrap)
    add_abort_test(${mode} "gather16 outside allocation" tensor_inputs)
  endforeach()

  add_executable(indexed_core tests/indexed_core/check.cpp)
  target_link_libraries(indexed_core PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME indexed_core_values COMMAND indexed_core values)
  add_abort_test(mask "a shuffle over part of a warp" indexed_core)
  add_abort_test(width "a shuffle of another width than the warp" indexed_core)
  add_abort_test(source "a shuffle reads past the warp" indexed_core)

  add_executable(atomic_add_u32 tests/atomic_add/check.cpp)
  target_link_libraries(atomic_add_u32 PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME atomic_add_values COMMAND atomic_add_u32 values)
  add_abort_test(atomic_host "atomicAdd outside a running fiber" atomic_add_u32)
  add_abort_test(atomic_null "atomicAdd needs an aligned word" atomic_add_u32)
  add_abort_test(atomic_unaligned "atomicAdd needs an aligned word" atomic_add_u32)
  add_abort_test(atomic_guard "atomicAdd outside launch shared memory" atomic_add_u32)
  add_abort_test(atomic_weights "atomicAdd to read-only weights" atomic_add_u32)

  add_executable(atomic_or_u32 tests/atomic_or/check.cpp)
  target_link_libraries(atomic_or_u32 PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME atomic_or_scalar COMMAND atomic_or_u32 scalar)
  add_test(NAME atomic_or_values COMMAND atomic_or_u32 values)
  add_abort_test(atomic_or_host "atomicOr outside a running fiber" atomic_or_u32)
  add_abort_test(atomic_or_null "atomicOr needs an aligned word" atomic_or_u32)
  add_abort_test(atomic_or_unaligned "atomicOr needs an aligned word" atomic_or_u32)
  add_abort_test(atomic_or_guard "atomicOr outside launch shared memory" atomic_or_u32)
  add_abort_test(atomic_or_weights "atomicOr to read-only weights" atomic_or_u32)

  add_executable(atomic_and_u32 tests/atomic_and/check.cpp)
  target_link_libraries(atomic_and_u32 PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME atomic_and_scalar COMMAND atomic_and_u32 scalar)
  add_test(NAME atomic_and_values COMMAND atomic_and_u32 values)
  add_abort_test(atomic_and_host "atomicAnd outside a running fiber" atomic_and_u32)
  add_abort_test(atomic_and_null "atomicAnd needs an aligned word" atomic_and_u32)
  add_abort_test(atomic_and_unaligned "atomicAnd needs an aligned word" atomic_and_u32)
  add_abort_test(atomic_and_guard "atomicAnd outside launch shared memory" atomic_and_u32)
  add_abort_test(atomic_and_weights "atomicAnd to read-only weights" atomic_and_u32)
  add_abort_test(atomic_and_overlap "atomicAnd to read-only weights" atomic_and_u32)

  add_executable(atomic_max_u32 tests/atomic_max/check.cpp)
  target_link_libraries(atomic_max_u32 PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME atomic_max_values COMMAND atomic_max_u32 values)
  add_abort_test(atomic_max_host "atomicMax outside a running fiber" atomic_max_u32)
  add_abort_test(atomic_max_null "atomicMax needs an aligned word" atomic_max_u32)
  add_abort_test(atomic_max_unaligned "atomicMax needs an aligned word" atomic_max_u32)
  add_abort_test(atomic_max_guard "atomicMax outside launch shared memory" atomic_max_u32)
  add_abort_test(atomic_max_weights "atomicMax to read-only weights" atomic_max_u32)
  add_abort_test(atomic_max_overlap "atomicMax to read-only weights" atomic_max_u32)

  add_executable(cast_and_trap tests/cast_and_trap/check.cpp)
  target_link_libraries(cast_and_trap PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME int_as_float COMMAND cast_and_trap int_as_float)
  add_abort_test(trap_kernel "the kernel called __trap" cast_and_trap)
  add_abort_test(trap_host "the kernel called __trap" cast_and_trap)

  add_executable(double_rn tests/double_rn/check.cpp)
  target_link_libraries(double_rn PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME double_rn_edges COMMAND double_rn edges)
  add_abort_test(double_rn_inf "double RN requires finite operands" double_rn)
  add_abort_test(double_rn_nan "double RN requires finite operands" double_rn)

  add_executable(ddiv_rn tests/ddiv_rn/check.cpp)
  target_compile_definitions(ddiv_rn PRIVATE CUDA_EMU_ENABLE_DDIV_RN)
  target_link_libraries(ddiv_rn PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME ddiv_rn_edges COMMAND ddiv_rn)

  # Callers that are not built like the library.
  function(add_build_test mode diagnostic option)
    set(source "${CMAKE_CURRENT_BINARY_DIR}/${mode}.cpp")
    configure_file(tests/api.cpp "${source}" COPYONLY)
    add_executable("${mode}" "${source}")
    set_source_files_properties("${source}" PROPERTIES COMPILE_OPTIONS "${option}") # behind the library's own
    target_link_libraries("${mode}" PRIVATE cuda_emulator::cuda_emulator)
    add_abort_test("${mode}" "${diagnostic}" "${mode}")
  endfunction()

  add_build_test(other_layout "the library was built with other headers or another C++ library layout than its caller"
    -D_GLIBCXX_DEBUG)
  file(READ emu/api.h next_abi)
  string(REPLACE "EMULATOR_ABI 3" "EMULATOR_ABI 4" next_abi "${next_abi}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/next_abi/api.h" "${next_abi}")
  add_build_test(other_abi_number "the library was built with other headers or another C++ library layout than its caller"
    "")
  target_include_directories(other_abi_number BEFORE PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/next_abi")
  if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64") # its base instructions have a fused one; those of x86-64 do not
    add_build_test(fused_sums "the caller is built without -ffp-contract=off" "-O2;-ffp-contract=fast")
  endif()

  option(CUDA_EMULATOR_FIXTURES "Run additional standalone CPU fixtures in CTest" OFF)
  if(CUDA_EMULATOR_FIXTURES)
    add_executable(layout_prefix tests/layout_prefix/check.cpp)
    target_link_libraries(layout_prefix PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME layout_prefix COMMAND layout_prefix)

    add_executable(vision_norms tests/vision_norms/launch.cpp)
    target_link_libraries(vision_norms PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME vision_norms COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/vision_norms/check.py" "$<TARGET_FILE:vision_norms>")

    # The router checker builds its own temporary launcher with g++.
    add_test(NAME batch_router COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/batch_router/check.py")

    add_test(NAME e4m3_pack COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/e4m3_pack/check.py")

    set_tests_properties(layout_prefix vision_norms batch_router e4m3_pack
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)
  endif()

  # No program has a part of the race check unless it links it.
  get_property(targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  set(plain "")
  foreach(target IN LISTS targets)
    get_target_property(type ${target} TYPE)
    get_target_property(libraries ${target} LINK_LIBRARIES)
    if(type STREQUAL "EXECUTABLE" AND NOT "cuda_emulator::races" IN_LIST libraries)
      string(APPEND plain "$<TARGET_FILE:${target}>\n")
    endif()
  endforeach()
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/plain_programs.txt" CONTENT "${plain}")
  add_test(NAME shared_races_absent COMMAND "${CMAKE_COMMAND}" "-DNM=${CMAKE_NM}"
    "-DPLAIN=${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/plain_programs.txt" "-DCHECKED=$<TARGET_FILE:cp_async_checked>"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/shared_races/absent.cmake")
endif()
