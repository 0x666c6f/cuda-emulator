cmake_minimum_required(VERSION 3.16)
project(sparkplug_cuda_sim VERSION 0.2.0 LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  message(FATAL_ERROR "The hosttest fiber implementation requires Linux and GNU C++.")
endif()

# The target keeps its first name; sparkplug::cuda_emulator is the one to link, here and from the installed package.
add_library(sparkplug_cuda_sim STATIC emu/api.cpp emu/cuda_emu.cpp)
add_library(sparkplug::cuda_emulator ALIAS sparkplug_cuda_sim)
target_compile_features(sparkplug_cuda_sim PUBLIC cxx_std_17)
target_compile_options(sparkplug_cuda_sim PUBLIC
  -fno-strict-aliasing
  -U_FORTIFY_SOURCE
  -fno-extern-tls-init
  -ffp-contract=off
)
# Opt-in: who links this one gets the race check for shared and registered global memory (docs/CUDA_SCOPE.md). It replaces memcpy, memmove and
# memset in the program, so it is no part of the library above.
add_library(sparkplug_cuda_emulator_races STATIC emu/shared_races.cpp)
add_library(sparkplug::cuda_emulator_races ALIAS sparkplug_cuda_emulator_races)
target_link_libraries(sparkplug_cuda_emulator_races PUBLIC sparkplug_cuda_sim)
target_compile_options(sparkplug_cuda_emulator_races
  PUBLIC -fno-lto # with it the compiler leaves its calls to the link, which makes none
  PRIVATE -fno-sanitize=thread
  INTERFACE -fsanitize=thread -fno-builtin-memcpy -fno-builtin-memmove -fno-builtin-memset)
target_compile_definitions(sparkplug_cuda_emulator_races INTERFACE SPARKPLUG_EMU_SHARED_RACES)

include(GNUInstallDirs)
set(package_include "${CMAKE_INSTALL_INCLUDEDIR}/sparkplug-cuda-emulator")
target_include_directories(sparkplug_cuda_sim PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/emu>"
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/emu/include>"
  "$<INSTALL_INTERFACE:${package_include}>"
  "$<INSTALL_INTERFACE:${package_include}/include>"
)

# The package is the core alone: the Sparkplug adapter is no part of it.
include(CMakePackageConfigHelpers)
set(package_cmake "${CMAKE_INSTALL_LIBDIR}/cmake/sparkplug_cuda_emulator")
set_target_properties(sparkplug_cuda_sim PROPERTIES EXPORT_NAME cuda_emulator)
set_target_properties(sparkplug_cuda_emulator_races PROPERTIES EXPORT_NAME cuda_emulator_races)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/sparkplug_cuda_emulator-config-version.cmake"
  COMPATIBILITY SameMinorVersion)
install(TARGETS sparkplug_cuda_sim sparkplug_cuda_emulator_races EXPORT sparkplug_cuda_emulator ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(EXPORT sparkplug_cuda_emulator NAMESPACE sparkplug:: FILE sparkplug_cuda_emulator-targets.cmake
  DESTINATION "${package_cmake}")
install(FILES cmake/sparkplug_cuda_emulator-config.cmake
  "${CMAKE_CURRENT_BINARY_DIR}/sparkplug_cuda_emulator-config-version.cmake" DESTINATION "${package_cmake}")
install(DIRECTORY emu/ DESTINATION "${package_include}" FILES_MATCHING PATTERN "*.h")
install(FILES LICENSE NOTICE LICENSES/BSD-3-Clause-CUTLASS.txt
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/sparkplug-cuda-emulator")

include(CTest)
if(BUILD_TESTING)
  add_executable(hosttest_smoke tests/hosttest_smoke.cpp)
  target_link_libraries(hosttest_smoke PRIVATE sparkplug_cuda_sim)
  add_test(NAME scalar_arithmetic COMMAND hosttest_smoke scalar)
  add_test(NAME warp_block_and_async COMMAND hosttest_smoke grid)
  add_test(NAME common_barriers COMMAND hosttest_smoke barriers)
  add_test(NAME tensor_fragments COMMAND hosttest_smoke tensor)

  add_executable(quickstart examples/quickstart/main.cpp)
  target_link_libraries(quickstart PRIVATE sparkplug::cuda_emulator)
  add_test(NAME quickstart COMMAND quickstart)

  add_executable(api tests/api.cpp)
  target_link_libraries(api PRIVATE sparkplug::cuda_emulator)
  add_test(NAME api_and_abi COMMAND api)

  add_executable(generator tests/generator/check.cpp)
  target_link_libraries(generator PRIVATE sparkplug::cuda_emulator)
  add_test(NAME generator_default COMMAND generator default)
  add_test(NAME generator_seed COMMAND generator seed)

  add_executable(async_groups tests/async_groups/check.cpp)
  target_link_libraries(async_groups PRIVATE sparkplug::cuda_emulator)
  add_test(NAME async_groups COMMAND async_groups)

  add_executable(router_ties tests/router_ties/check.cpp)
  target_link_libraries(router_ties PRIVATE sparkplug::cuda_emulator)
  add_test(NAME router_ties COMMAND router_ties)

  add_executable(launch_ex tests/launch_ex/check.cpp)
  target_link_libraries(launch_ex PRIVATE sparkplug::cuda_emulator)
  add_test(NAME launch_ex_values COMMAND launch_ex values)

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
  target_link_libraries(syncthreads_or PRIVATE sparkplug::cuda_emulator)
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
  target_link_libraries(syncwarp PRIVATE sparkplug::cuda_emulator -fsanitize=undefined)
  add_test(NAME syncwarp COMMAND syncwarp)

  add_executable(warp_scratch tests/warp_scratch/check.cpp)
  target_link_libraries(warp_scratch PRIVATE sparkplug::cuda_emulator)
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
    target_link_libraries(shared_races_O${level} PRIVATE sparkplug::cuda_emulator_races)
    target_compile_options(shared_races_O${level} PRIVATE -O${level})
    add_test(NAME shared_races_O${level} COMMAND shared_races_O${level})
    add_executable(global_races_O${level} tests/global_races/check.cpp)
    target_link_libraries(global_races_O${level} PRIVATE sparkplug::cuda_emulator_races)
    target_compile_options(global_races_O${level} PRIVATE -O${level})
    add_test(NAME global_races_O${level} COMMAND global_races_O${level})
  endforeach()
  add_test(NAME global_races_interleaved COMMAND ${CMAKE_COMMAND} -E env SPARKPLUG_EMU_WARP_ORDER=interleaved:17 "$<TARGET_FILE:global_races_O2>")
  add_test(NAME global_races_reverse COMMAND ${CMAKE_COMMAND} -E env SPARKPLUG_EMU_WARP_ORDER=descending "$<TARGET_FILE:global_races_O2>")
  add_executable(shared_races_off tests/shared_races/check.cpp)
  target_link_libraries(shared_races_off PRIVATE sparkplug::cuda_emulator)
  add_test(NAME shared_races_off COMMAND shared_races_off)
  # One source, linked with and without the check, with link-time optimization asked for, and with the check but one file
  # without it, or with one whose accesses the compiler does not report because -flto came last.
  add_executable(cp_async_plain tests/shared_races/cp_async.cpp)
  target_link_libraries(cp_async_plain PRIVATE sparkplug::cuda_emulator)
  add_executable(cp_async_checked tests/shared_races/cp_async.cpp)
  target_link_libraries(cp_async_checked PRIVATE sparkplug::cuda_emulator_races)
  add_library(cp_async_object OBJECT tests/shared_races/cp_async.cpp)
  target_link_libraries(cp_async_object PRIVATE sparkplug::cuda_emulator)
  target_compile_definitions(cp_async_object PRIVATE main=other_main)
  add_executable(cp_async_partly tests/shared_races/cp_async.cpp $<TARGET_OBJECTS:cp_async_object>)
  target_link_libraries(cp_async_partly PRIVATE sparkplug::cuda_emulator_races)
  add_executable(cp_async_lto tests/shared_races/cp_async.cpp)
  target_link_libraries(cp_async_lto PRIVATE sparkplug::cuda_emulator_races)
  set_target_properties(cp_async_lto PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON)
  add_library(cp_async_silent_object OBJECT tests/shared_races/cp_async.cpp)
  target_link_libraries(cp_async_silent_object PRIVATE sparkplug::cuda_emulator)
  target_compile_options(cp_async_silent_object PRIVATE
    $<TARGET_PROPERTY:sparkplug_cuda_emulator_races,INTERFACE_COMPILE_OPTIONS> -flto)
  target_compile_definitions(cp_async_silent_object PRIVATE SPARKPLUG_EMU_SHARED_RACES main=other_main)
  add_executable(cp_async_silent tests/shared_races/cp_async.cpp $<TARGET_OBJECTS:cp_async_silent_object>)
  target_link_libraries(cp_async_silent PRIVATE sparkplug::cuda_emulator_races)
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
  target_link_libraries(races_start_plain PRIVATE sparkplug::cuda_emulator)
  target_link_libraries(races_start_checked PRIVATE sparkplug::cuda_emulator_races)
  add_library(races_lto_last INTERFACE)
  target_compile_options(races_lto_last INTERFACE -flto)
  target_link_libraries(races_start_silent PRIVATE sparkplug::cuda_emulator_races races_lto_last)
  # Another project uses the installed package, in Release with link-time optimization.
  add_test(NAME shared_races_package COMMAND "${CMAKE_COMMAND}" "-DEMULATOR_BUILD=${CMAKE_BINARY_DIR}"
    "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/shared_races_package" "-DCXX=${CMAKE_CXX_COMPILER}" "-DNM=${CMAKE_NM}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/shared_races/package.cmake")

  add_executable(barrier_guard tests/barrier_guard/check.cpp)
  target_link_libraries(barrier_guard PRIVATE sparkplug::cuda_emulator)
  add_test(NAME barrier_guard_values COMMAND barrier_guard values)
  add_abort_test(warp_host "__syncwarp outside a running warp" barrier_guard)
  add_abort_test(block_host "__syncthreads outside a running block" barrier_guard)
  foreach(mode warp_nonmember warp_zero)
    add_abort_test(${mode} "__syncwarp mask does not include the calling lane" barrier_guard)
  endforeach()
  foreach(mode warp_missing warp_loop warp_block)
    add_abort_test(${mode} "__syncwarp named lane did not reach the barrier" barrier_guard)
  endforeach()
  add_abort_test(warp_split "__syncwarp named lanes wait at different sites" barrier_guard)
  add_abort_test(warp_masks "__syncwarp named lanes disagree on the mask" barrier_guard)
  add_abort_test(warp_exchange "__syncwarp named lanes wait at different instructions" barrier_guard)
  add_abort_test(legacy_block "block barrier rendezvous missing arrivals; rebuild with the current emulator headers" barrier_guard)
  add_abort_test(legacy_warp "unlabelled __syncwarp; rebuild with the current emulator headers" barrier_guard)
  add_abort_test(block_split "threads of a block are at different barriers" barrier_guard)
  foreach(mode block_missing block_loop)
    add_abort_test(${mode} "some threads left the kernel, others wait at a barrier" barrier_guard)
  endforeach()
  foreach(mode scratch_before scratch_after)
    add_abort_test(${mode} "warp scratch does not support partial-mask __syncwarp" barrier_guard)
  endforeach()

  add_executable(adversarial_schedules tests/adversarial_schedules/check.cpp)
  target_link_libraries(adversarial_schedules PRIVATE sparkplug::cuda_emulator)
  add_test(NAME adversarial_schedules COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/adversarial_schedules/check.py" "$<TARGET_FILE:adversarial_schedules>")

  add_executable(block_order tests/block_order.cpp)
  target_link_libraries(block_order PRIVATE sparkplug::cuda_emulator)
  add_test(NAME block_order_values COMMAND block_order)
  add_abort_test(block_order_name "invalid block order" block_order)
  add_abort_test(block_order_seed "invalid block order" block_order)
  add_abort_test(block_order_size "too many blocks for seeded order" block_order)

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
  target_link_libraries(dsub_rn PRIVATE sparkplug::cuda_emulator)
  add_test(NAME dsub_rn_edges COMMAND dsub_rn edges)
  foreach(mode qnan snan pos_inf_pair neg_inf_pair)
    add_abort_test(dsub_rn_${mode} "dsub_rn has no exact NaN encoding" dsub_rn)
  endforeach()

  add_executable(tensor_inputs tests/tensor_inputs/check.cpp)
  target_link_libraries(tensor_inputs PRIVATE sparkplug::cuda_emulator)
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
  target_link_libraries(indexed_core PRIVATE sparkplug::cuda_emulator)
  add_test(NAME indexed_core_values COMMAND indexed_core values)
  add_abort_test(mask "a shuffle over part of a warp" indexed_core)
  add_abort_test(width "a shuffle of another width than the warp" indexed_core)
  add_abort_test(source "a shuffle reads past the warp" indexed_core)

  add_executable(atomic_add_u32 tests/atomic_add/check.cpp)
  target_link_libraries(atomic_add_u32 PRIVATE sparkplug::cuda_emulator)
  add_test(NAME atomic_add_values COMMAND atomic_add_u32 values)
  add_abort_test(atomic_host "atomicAdd outside a running fiber" atomic_add_u32)
  add_abort_test(atomic_null "atomicAdd needs an aligned word" atomic_add_u32)
  add_abort_test(atomic_unaligned "atomicAdd needs an aligned word" atomic_add_u32)
  add_abort_test(atomic_guard "atomicAdd outside launch shared memory" atomic_add_u32)
  add_abort_test(atomic_weights "atomicAdd to read-only weights" atomic_add_u32)

  add_executable(atomic_or_u32 tests/atomic_or/check.cpp)
  target_link_libraries(atomic_or_u32 PRIVATE sparkplug::cuda_emulator)
  add_test(NAME atomic_or_scalar COMMAND atomic_or_u32 scalar)
  add_test(NAME atomic_or_values COMMAND atomic_or_u32 values)
  add_abort_test(atomic_or_host "atomicOr outside a running fiber" atomic_or_u32)
  add_abort_test(atomic_or_null "atomicOr needs an aligned word" atomic_or_u32)
  add_abort_test(atomic_or_unaligned "atomicOr needs an aligned word" atomic_or_u32)
  add_abort_test(atomic_or_guard "atomicOr outside launch shared memory" atomic_or_u32)
  add_abort_test(atomic_or_weights "atomicOr to read-only weights" atomic_or_u32)

  add_executable(atomic_and_u32 tests/atomic_and/check.cpp)
  target_link_libraries(atomic_and_u32 PRIVATE sparkplug::cuda_emulator)
  add_test(NAME atomic_and_scalar COMMAND atomic_and_u32 scalar)
  add_test(NAME atomic_and_values COMMAND atomic_and_u32 values)
  add_abort_test(atomic_and_host "atomicAnd outside a running fiber" atomic_and_u32)
  add_abort_test(atomic_and_null "atomicAnd needs an aligned word" atomic_and_u32)
  add_abort_test(atomic_and_unaligned "atomicAnd needs an aligned word" atomic_and_u32)
  add_abort_test(atomic_and_guard "atomicAnd outside launch shared memory" atomic_and_u32)
  add_abort_test(atomic_and_weights "atomicAnd to read-only weights" atomic_and_u32)
  add_abort_test(atomic_and_overlap "atomicAnd to read-only weights" atomic_and_u32)

  add_executable(atomic_max_u32 tests/atomic_max/check.cpp)
  target_link_libraries(atomic_max_u32 PRIVATE sparkplug::cuda_emulator)
  add_test(NAME atomic_max_values COMMAND atomic_max_u32 values)
  add_abort_test(atomic_max_host "atomicMax outside a running fiber" atomic_max_u32)
  add_abort_test(atomic_max_null "atomicMax needs an aligned word" atomic_max_u32)
  add_abort_test(atomic_max_unaligned "atomicMax needs an aligned word" atomic_max_u32)
  add_abort_test(atomic_max_guard "atomicMax outside launch shared memory" atomic_max_u32)
  add_abort_test(atomic_max_weights "atomicMax to read-only weights" atomic_max_u32)
  add_abort_test(atomic_max_overlap "atomicMax to read-only weights" atomic_max_u32)

  add_executable(k03_primitives tests/k03_primitives/check.cpp)
  target_link_libraries(k03_primitives PRIVATE sparkplug::cuda_emulator)
  add_test(NAME int_as_float COMMAND k03_primitives int_as_float)
  add_abort_test(trap_kernel "the kernel called __trap" k03_primitives)
  add_abort_test(trap_host "the kernel called __trap" k03_primitives)

  add_executable(double_rn tests/double_rn/check.cpp)
  target_link_libraries(double_rn PRIVATE sparkplug::cuda_emulator)
  add_test(NAME double_rn_edges COMMAND double_rn edges)
  add_abort_test(double_rn_inf "double RN requires finite operands" double_rn)
  add_abort_test(double_rn_nan "double RN requires finite operands" double_rn)

  add_executable(ddiv_rn tests/ddiv_rn/check.cpp)
  target_compile_definitions(ddiv_rn PRIVATE SPARKPLUG_EMU_ENABLE_DDIV_RN)
  target_link_libraries(ddiv_rn PRIVATE sparkplug::cuda_emulator)
  add_test(NAME ddiv_rn_edges COMMAND ddiv_rn)

  # Callers that are not built like the library.
  function(add_build_test mode diagnostic option)
    set(source "${CMAKE_CURRENT_BINARY_DIR}/${mode}.cpp")
    configure_file(tests/api.cpp "${source}" COPYONLY)
    add_executable("${mode}" "${source}")
    set_source_files_properties("${source}" PROPERTIES COMPILE_OPTIONS "${option}") # behind the library's own
    target_link_libraries("${mode}" PRIVATE sparkplug::cuda_emulator)
    add_abort_test("${mode}" "${diagnostic}" "${mode}")
  endfunction()

  add_build_test(other_layout "the library was built with other headers or another C++ library layout than its caller"
    -D_GLIBCXX_DEBUG)
  file(READ emu/api.h next_abi)
  string(REPLACE "EMULATOR_ABI 2" "EMULATOR_ABI 3" next_abi "${next_abi}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/next_abi/api.h" "${next_abi}")
  add_build_test(other_abi_number "the library was built with other headers or another C++ library layout than its caller"
    "")
  target_include_directories(other_abi_number BEFORE PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/next_abi")
  if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64") # its base instructions have a fused one; those of x86-64 do not
    add_build_test(fused_sums "the caller is built without -ffp-contract=off" "-O2;-ffp-contract=fast")
  endif()

  option(SPARKPLUG_EMULATOR_FIXTURES "Run additional standalone CPU fixtures in CTest" OFF)
  if(SPARKPLUG_EMULATOR_FIXTURES)
    add_executable(layout_prefix tests/layout_prefix/check.cpp)
    target_link_libraries(layout_prefix PRIVATE sparkplug::cuda_emulator)
    add_test(NAME layout_prefix COMMAND layout_prefix)

    add_executable(vision_norms tests/vision_norms/launch.cpp)
    target_link_libraries(vision_norms PRIVATE sparkplug::cuda_emulator)
    add_test(NAME vision_norms COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/vision_norms/check.py" "$<TARGET_FILE:vision_norms>")

    # The router checker builds its own temporary launcher with g++.
    add_test(NAME batch_router COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/batch_router/check.py")

    # So does this one, at -O0 and -O2. It tests a header outside the core, which no target here uses.
    add_test(NAME launch_link_order COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/s2_stream/check.py" link)
    set_tests_properties(layout_prefix vision_norms batch_router launch_link_order
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)
  endif()

  # No program has a part of the race check unless it links it.
  get_property(targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  set(plain "")
  foreach(target IN LISTS targets)
    get_target_property(type ${target} TYPE)
    get_target_property(libraries ${target} LINK_LIBRARIES)
    if(type STREQUAL "EXECUTABLE" AND NOT "sparkplug::cuda_emulator_races" IN_LIST libraries)
      string(APPEND plain "$<TARGET_FILE:${target}>\n")
    endif()
  endforeach()
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/plain_programs.txt" CONTENT "${plain}")
  add_test(NAME shared_races_absent COMMAND "${CMAKE_COMMAND}" "-DNM=${CMAKE_NM}"
    "-DPLAIN=${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/plain_programs.txt" "-DCHECKED=$<TARGET_FILE:cp_async_checked>"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/shared_races/absent.cmake")
endif()
