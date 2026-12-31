#include <rounding.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

bool read_word(std::istream& stream, std::uint32_t& word) {
  word = 0;
  for (unsigned i = 0; i < 4; ++i) {
    const auto byte = stream.get();
    if (byte == std::char_traits<char>::eof()) return false;
    word |= std::uint32_t{static_cast<unsigned char>(byte)} << (8 * i);
  }
  return true;
}

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) return 2;
  const bool ties_away = argc == 4;
  if (ties_away && std::string_view(argv[3]) != "--ties-away") return 2;
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;

  unsigned differences = 0;
  for (unsigned row = 0; row < 11; ++row) {
    std::string source;
    std::uint32_t raw, nearest, away;
    if (!(input >> source >> std::hex >> raw >> nearest >> away)) return 2;

    std::uint32_t device_nearest;
    if (!read_word(golden, device_nearest) || device_nearest != nearest) {
      std::cerr << "invalid GB10 or exact reference at row " << row << '\n';
      return 2;
    }

    float value;
    static_assert(sizeof(value) == sizeof(raw));
    std::memcpy(&value, &raw, sizeof(value));
    const auto actual = ties_away ? static_cast<std::uint32_t>(std::round(value))
                                  : __float2uint_rn(value);
    const auto expected = ties_away ? away : nearest;
    if (actual != expected) {
      std::cerr << source << " input " << std::hex << raw << " got "
                << actual << ", expected " << expected << '\n';
      return 2;
    }
    differences += actual != nearest;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof()) return 2;
  std::cout << "nearest-even differences " << differences << "/11\n";
  return differences != 0 ? 1 : 0;
}
