execute_process(
  COMMAND "${TEST_BINARY}" "${MODE}"
  RESULT_VARIABLE result
  ERROR_VARIABLE stderr
)
string(FIND "${stderr}" "cuda_emu: ${DIAGNOSTIC} (" diagnostic_position)
if(NOT result STREQUAL "Subprocess aborted" OR diagnostic_position EQUAL -1)
  message(FATAL_ERROR "${MODE} returned ${result}, expected SIGABRT with '${DIAGNOSTIC}'\n${stderr}")
endif()
