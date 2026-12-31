# These have stand_in/ in the place of libcu++, so they need no toolkit. Those with a toolkit's libcu++ are in ../libcudacxx_cmath_toolkit.
fixture_tests(NAMES libcudacxx_cmath_header libcudacxx_cmath_faults libcudacxx_cmath_installed)
set(libcudacxx_cmath_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_cmath/check.py")
add_test(NAME libcudacxx_cmath_header COMMAND ${libcudacxx_cmath_check} header "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>")
add_test(NAME libcudacxx_cmath_faults COMMAND ${libcudacxx_cmath_check} faults "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>")
add_test(NAME libcudacxx_cmath_installed COMMAND ${libcudacxx_cmath_check} installed "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(libcudacxx_cmath_header libcudacxx_cmath_faults libcudacxx_cmath_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
