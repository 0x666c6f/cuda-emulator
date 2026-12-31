#include <ptx_inline.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  const bool zero_substitution = argc == 3 && std::string_view(argv[2]) == "--zero-substitution";
  if (argc == 3 && !zero_substitution) return 2;

  constexpr std::uint32_t negative_qnan = 0xffc00000;
  constexpr std::uint64_t nan_word = 0x8000000000000000ull;
  std::ifstream input(argv[1]);
  std::uint32_t raw;
  std::uint64_t expected_plain, expected_ftz;
  if (!(input >> std::hex >> raw >> expected_plain >> expected_ftz) ||
      raw != negative_qnan || expected_plain != nan_word || expected_ftz != nan_word) return 2;
  input >> std::ws;
  if (!input.eof()) return 2;

  using emu::rounding::rd;
  const auto plain = emu::ptx::convert<std::uint64_t, float, rd, false, false>(raw);
  const auto ftz = emu::ptx::convert<std::uint64_t, float, rd, true, false>(raw);
  const auto actual_ftz = zero_substitution ? 0 : ftz;
  const bool plain_difference = plain != expected_plain;
  const bool ftz_difference = actual_ftz != expected_ftz;
  if (plain_difference || ftz_difference) {
    std::cout << "input " << std::hex << raw << " plain " << plain << " ftz " << actual_ftz
              << ", expected " << expected_plain << " and " << expected_ftz << '\n';
  }
  std::cout << "differences plain " << plain_difference << "/1, ftz " << ftz_difference << "/1\n";
  return plain_difference || ftz_difference ? 1 : 0;
}
