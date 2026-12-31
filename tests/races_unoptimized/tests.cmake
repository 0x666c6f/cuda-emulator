# The race check itself without optimization, as in a build without a build type. An inline function of the headers that it calls is then
# taken from the kernel file, whose copy calls the race check again: async_pending crashed or never ended.
fixture_tests(NAMES races_unoptimized)
add_library(races_unoptimized_library STATIC emu/shared_races.cpp)
target_link_libraries(races_unoptimized_library PUBLIC cuda_emulator_sim)
target_compile_options(races_unoptimized_library PRIVATE -fno-lto -fno-sanitize=thread -O0)
add_executable(races_unoptimized tests/async_pending/check.cpp)
target_link_libraries(races_unoptimized PRIVATE races_unoptimized_library cuda_emulator::races)
target_compile_options(races_unoptimized PRIVATE -O0)
add_test(NAME races_unoptimized COMMAND races_unoptimized)
set_tests_properties(races_unoptimized PROPERTIES TIMEOUT 60)
