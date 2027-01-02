fixture_tests(NAMES f32_add_ftz_job2113_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME f32_add_ftz_job2113_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/check.py" "${CMAKE_CURRENT_BINARY_DIR}"
  "$<CONFIG>" "${CMAKE_CXX_COMPILER}" "${CMAKE_INSTALL_LIBDIR}")
set_tests_properties(f32_add_ftz_job2113_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
