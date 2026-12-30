# A program whose device code nvcc made. The part `nvcc` runs where CUDA_EMULATOR_TEST_NVCC names one
set(names nvcc_objects_container nvcc_objects_apart nvcc_objects_refused)
if(CUDA_EMULATOR_TEST_NVCC)
  list(APPEND names nvcc_objects_nvcc)
endif()
fixture_tests(NAMES ${names} NEEDS CUDA_EMULATOR_FIXTURES)
foreach(name IN LISTS names)
  string(REPLACE "nvcc_objects_" "" part ${name})
  add_test(NAME ${name} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/nvcc_objects/check.py" ${part}
    "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>" ${CUDA_EMULATOR_TEST_NVCC})
endforeach()
set_tests_properties(${names} PROPERTIES TIMEOUT 420)
