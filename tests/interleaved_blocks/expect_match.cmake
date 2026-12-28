execute_process(
  COMMAND "${TEST_BINARY}" "${MODE}"
  RESULT_VARIABLE result
  ERROR_VARIABLE stderr
)
if(NOT result STREQUAL "Subprocess aborted" OR NOT stderr MATCHES "^cuda_emu: ${PATTERN}")
  message(FATAL_ERROR "${MODE} returned ${result}, expected SIGABRT matching '${PATTERN}'\n${stderr}")
endif()
