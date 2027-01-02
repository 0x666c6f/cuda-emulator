#include <rounding.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>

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
  const bool signed_conversion = control == "--signed-conversion";
  const bool swap_direction = control == "--swap-direction";
  if (argc == 4 && !signed_conversion && !swap_direction) return 2;
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;

  unsigned down_differences = 0;
  unsigned up_differences = 0;
  for (unsigned row = 0; row < 12; ++row) {
    std::string label;
    std::uint32_t raw;
    std::uint32_t expected_down, expected_up;
    if (!(input >> label >> std::hex >> raw >> expected_down >> expected_up)) return 2;

    std::uint32_t device_down, device_up;
    if (!read_word(golden, device_down) || !read_word(golden, device_up) ||
        device_down != expected_down || device_up != expected_up) {
      std::cerr << "invalid GB10 or exact reference at row " << row << '\n';
      return 2;
    }

    float value;
    static_assert(sizeof(value) == sizeof(raw));
    std::memcpy(&value, &raw, sizeof(value));
    auto down = signed_conversion ? static_cast<std::uint32_t>(__float2int_rd(value))
                                        : __float2uint_rd(value);
    auto up = signed_conversion ? static_cast<std::uint32_t>(__float2int_ru(value))
                                      : __float2uint_ru(value);
    if (swap_direction) std::swap(down, up);
    constexpr std::uint32_t signed_max = 0x7fffffff;
    auto want_down = signed_conversion && expected_down > signed_max ? signed_max : expected_down;
    auto want_up = signed_conversion && expected_up > signed_max ? signed_max : expected_up;
    if (swap_direction) std::swap(want_down, want_up);
    if (down != want_down || up != want_up) {
      std::cerr << label << " input " << std::hex << raw << " got "
                << down << ' ' << up << ", expected " << want_down
                << ' ' << want_up << '\n';
      return 2;
    }
    down_differences += down != expected_down;
    up_differences += up != expected_up;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof()) return 2;
  std::cout << "floor differences " << down_differences
            << "/12, ceiling differences " << up_differences << "/12\n";
  return down_differences || up_differences ? 1 : 0;
}
