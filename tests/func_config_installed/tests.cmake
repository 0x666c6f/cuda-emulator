# A kernel's configuration on the installed runtime against GB10 gate 2300: one test for each part of gb10.txt.
fixture_tests(NAMES func_cache_config_installed func_shared_mem_config_installed func_attribute_dynamic_shared_installed
  func_attribute_carveout_installed func_attribute_cluster_installed func_attribute_policy_installed func_attribute_refused_installed
  func_config_last_error_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME func_cache_config_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/func_config_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" cache)
add_test(NAME func_shared_mem_config_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/func_config_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" shared)
add_test(NAME func_attribute_dynamic_shared_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/func_config_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" dynamic)
add_test(NAME func_attribute_carveout_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/func_config_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" carveout)
add_test(NAME func_attribute_cluster_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/func_config_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" cluster)
add_test(NAME func_attribute_policy_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/func_config_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" policy)
add_test(NAME func_attribute_refused_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/func_config_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" refused)
add_test(NAME func_config_last_error_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/func_config_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" errors)
set_tests_properties(func_cache_config_installed func_shared_mem_config_installed func_attribute_dynamic_shared_installed
  func_attribute_carveout_installed func_attribute_cluster_installed func_attribute_policy_installed func_attribute_refused_installed
  func_config_last_error_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
