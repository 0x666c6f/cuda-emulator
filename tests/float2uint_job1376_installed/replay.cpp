#include <rounding.h>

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
  const std::string_view control = argc == 4 ? argv[3] : "";
  const bool nearest_even = control == "--nearest-even";
  const bool signed_conversion = control == "--signed-conversion";
  if (argc == 4 && !nearest_even && !signed_conversion) return 2;
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;

  unsigned differences = 0;
  for (unsigned row = 0; row < 10; ++row) {
    std::string source;
    std::uint32_t raw, toward_zero, nearest;
    if (!(input >> source >> std::hex >> raw >> toward_zero >> nearest)) return 2;

    std::uint32_t device_toward_zero;
    if (!read_word(golden, device_toward_zero) || device_toward_zero != toward_zero) {
      std::cerr << "invalid GB10 or exact reference at row " << row << '\n';
      return 2;
    }

    float value;
    static_assert(sizeof(value) == sizeof(raw));
    std::memcpy(&value, &raw, sizeof(value));

    std::uint32_t actual;
    std::uint32_t expected = toward_zero;
    if (nearest_even) {
      actual = __float2uint_rn(value);
      expected = nearest;
    } else if (signed_conversion) {
      actual = static_cast<std::uint32_t>(__float2int_rz(value));
      constexpr std::uint32_t signed_max = 0x7fffffff;
      if (expected > signed_max) expected = signed_max;
    } else {
      actual = __float2uint_rz(value);
    }

    if (actual != expected) {
      std::cerr << source << " input " << std::hex << raw << " got "
                << actual << ", expected " << expected << '\n';
      return 2;
    }
    differences += actual != toward_zero;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof()) return 2;
  std::cout << "toward-zero differences " << differences << "/10\n";
  return differences != 0 ? 1 : 0;
}
