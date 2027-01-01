fixture_tests(NAMES array_get_plane array_get_plane_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(array_get_plane_probe tests/array_get_plane/probe.cpp)
target_link_libraries(array_get_plane_probe PRIVATE cuda_emulator::cuda_emulator)
target_compile_features(array_get_plane_probe PRIVATE cxx_std_17)
target_compile_definitions(array_get_plane_probe PRIVATE CUDA_EMU_ENABLE_TEXTURES)  # the emulator's array functions, as in cuda_runtime.h
add_test(NAME array_get_plane COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/array_get_plane/check.py" --exe "$<TARGET_FILE:array_get_plane_probe>")
add_test(NAME array_get_plane_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/array_get_plane/check.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(array_get_plane array_get_plane_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
