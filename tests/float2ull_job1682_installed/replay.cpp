#include <ptx_inline.h>

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  const bool substitute_infinity = argc == 3 &&
      std::string_view(argv[2]) == "--negative-infinity-substitution";
  if (argc == 3 && !substitute_infinity) return 2;

  constexpr std::uint32_t negative_signaling_nan = 0xff800001;
  constexpr std::uint32_t negative_infinity = 0xff800000;
  constexpr std::array encodings{negative_signaling_nan, negative_infinity};
  std::ifstream input(argv[1]);
  std::array<unsigned, 2> differences{};
  for (const auto encoding : encodings) {
    std::uint32_t raw;
    std::array<std::uint64_t, 2> expected{};
    if (!(input >> std::hex >> raw >> expected[0] >> expected[1]) || raw != encoding)
      return 2;

    using emu::rounding::ru;
    const auto ftz_input = substitute_infinity && raw == negative_signaling_nan
        ? negative_infinity : raw;
    const std::array<std::uint64_t, 2> actual{
        emu::ptx::convert<std::uint64_t, float, ru, false, false>(raw),
        emu::ptx::convert<std::uint64_t, float, ru, true, false>(ftz_input),
    };
    for (std::size_t setting = 0; setting < actual.size(); ++setting) {
      if (actual[setting] == expected[setting]) continue;
      ++differences[setting];
      std::cout << "input " << std::hex << raw << " setting " << setting
                << " got " << actual[setting] << ", expected " << expected[setting] << '\n';
    }
  }
  input >> std::ws;
  if (!input.eof()) return 2;
  std::cout << "differences plain " << differences[0] << "/2, ftz " << differences[1] << "/2\n";
  return differences[0] || differences[1] ? 1 : 0;
}
