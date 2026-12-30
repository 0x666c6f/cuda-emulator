#include <rounding.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

template <class To, class From>
To bits(From value) {
  static_assert(sizeof(To) == sizeof(From));
  To output;
  std::memcpy(&output, &value, sizeof(output));
  return output;
}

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
  const std::string_view variant = argc == 4 ? argv[3] : "";
  if (argc == 4 && variant != "--nearest-even") return 2;
  const auto convert = variant == "--nearest-even" ? __double2int_rn : __double2int_rd;
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;
  std::size_t changed = 0;
  bool positive_zero = false, negative_zero = false, upper_endpoint = false, lower_endpoint = false;
  for (std::size_t row = 0; row < 261; ++row) {
    std::string label;
    std::uint64_t x; std::uint32_t rd, rn;
    if (!(input >> label >> std::hex >> x >> rd >> rn)) return 2;
    std::uint32_t device_rd, device_rn;
    if (!read_word(golden, device_rd) || !read_word(golden, device_rn) ||
        rd != device_rd || rn != device_rn) {
      std::cerr << "invalid GB10 or rational reference at row " << row << '\n';
      return 2;
    }
    const auto input_value = bits<double>(x);
    const auto word = static_cast<std::uint32_t>(convert(input_value));
    const auto expected = variant == "--nearest-even" ? device_rn : device_rd;
    if (variant.empty() && static_cast<std::uint32_t>(__double2int_rn(input_value)) != device_rn) {
      std::cerr << "unexpected nearest-even result at row " << row << '\n';
      return 2;
    }
    positive_zero |= x == 0 && word == 0;
    negative_zero |= x == 0x8000000000000000ULL && word == 0;
    upper_endpoint |= x == 0x41dfffffffc00000ULL && word == 0x7fffffffU;
    lower_endpoint |= x == 0xc1e0000000000000ULL && word == 0x80000000U;
    if (word != expected) {
      std::cerr << label << " row " << row << " expected " << std::hex << expected
                << " got " << word << '\n';
      return 2;
    }
    changed += word != rd;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof() ||
      !positive_zero || !negative_zero || !upper_endpoint || !lower_endpoint) return 2;
  std::cout << changed << "/261 differences from round-down\n";
  return changed == 0 ? 0 : 1;
}
