fixture_tests(NAMES proof_deps)
add_test(NAME proof_deps COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/proof_deps/check.py")
set_tests_properties(proof_deps PROPERTIES TIMEOUT 120)
