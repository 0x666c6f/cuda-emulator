# SPDX-License-Identifier: Apache-2.0
# The replay of check-installs.sh as a project: TRANSLATOR is tools/inline_ptx.py.
cmake_minimum_required(VERSION 3.16)
project(installed_rsq_replay LANGUAGES CXX)
find_package(cuda_emulator CONFIG REQUIRED)
include(CTest)

if(BUILD_TESTING)
  get_target_property(include_dirs cuda_emulator::sim INTERFACE_INCLUDE_DIRECTORIES)
  list(TRANSFORM include_dirs PREPEND "-I")
  get_target_property(options cuda_emulator::sim INTERFACE_COMPILE_OPTIONS)
  foreach(order 0 1)
    # The name of the dependency file is that of an object, so that it is checked with the others.
    add_custom_command(OUTPUT "lowered_${order}.cpp"
      COMMAND "${CMAKE_CXX_COMPILER}" -std=c++17 ${options} ${include_dirs} -DCUDA_EMULATOR_TRANSLATE_PTX "-DDEVICE_MATH_FIRST=${order}"
        -E -P -MD -MF "input_${order}.o.d" "${CMAKE_CURRENT_SOURCE_DIR}/replay.cpp" -o "input_${order}.ii"
      COMMAND python3 -IB "${TRANSLATOR}" "input_${order}.ii" --strict -o "lowered_${order}.cpp" --report "ops_${order}.json"
      DEPENDS replay.cpp "${TRANSLATOR}" VERBATIM)
    add_executable(rsq_${order} "${CMAKE_CURRENT_BINARY_DIR}/lowered_${order}.cpp")
    target_link_libraries(rsq_${order} PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME rsq_route_${order} COMMAND grep -Fc "::emu::ptx::measured<2>" "${CMAKE_CURRENT_BINARY_DIR}/lowered_${order}.cpp")
    set_tests_properties(rsq_route_${order} PROPERTIES PASS_REGULAR_EXPRESSION "^1\n$")
    foreach(arm nominal wrong-output)
      add_test(NAME rsq_${order}_${arm} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/check.py" "$<TARGET_FILE:rsq_${order}>" "${arm}")
      set_tests_properties(rsq_${order}_${arm} PROPERTIES TIMEOUT 40)
    endforeach()
  endforeach()
endif()
