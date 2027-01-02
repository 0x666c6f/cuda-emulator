fixture_tests(NAMES inline_ptx_mem_order_shared_cta_b128_installed)
add_test(NAME inline_ptx_mem_order_shared_cta_b128_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mem_order_shared_cta_b128/check.py"
  "${test_compiler}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_INSTALL_INCLUDEDIR}" "${CMAKE_INSTALL_LIBDIR}" "$<TARGET_FILE_NAME:cuda_emulator_sim>")
set_tests_properties(inline_ptx_mem_order_shared_cta_b128_installed PROPERTIES TIMEOUT 240)
