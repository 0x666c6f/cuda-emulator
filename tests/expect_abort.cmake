# The kernel starts the crash reporter of the host for each abort, also where core files are off,
# and the test waits for it. A core limit of one byte is the kernel's sign for no reporter.
# The program is the same process, so its SIGABRT and its diagnostic are as without prlimit.
find_program(PRLIMIT prlimit)
set(limited)
if(PRLIMIT)
  set(limited "${PRLIMIT}" --core=1)
endif()
execute_process(
  COMMAND ${limited} "${TEST_BINARY}" "${MODE}"
  RESULT_VARIABLE result
  ERROR_VARIABLE stderr
)
if(limited AND stderr MATCHES "^prlimit: ")  # the limit cannot be set here, and nothing ran
  execute_process(
    COMMAND "${TEST_BINARY}" "${MODE}"
    RESULT_VARIABLE result
    ERROR_VARIABLE stderr
  )
endif()
string(FIND "${stderr}" "cuda_emu: ${DIAGNOSTIC} (" diagnostic_position)
if(NOT result STREQUAL "Subprocess aborted" OR diagnostic_position EQUAL -1)
  message(FATAL_ERROR "${MODE} returned ${result}, expected SIGABRT with '${DIAGNOSTIC}'\n${stderr}")
endif()
