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

bool read_word(std::istream& stream, std::uint64_t& word) {
  word = 0;
  for (unsigned i = 0; i < 8; ++i) {
    const auto byte = stream.get();
    if (byte == std::char_traits<char>::eof()) return false;
    word |= std::uint64_t{static_cast<unsigned char>(byte)} << (8 * i);
  }
  return true;
}

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) return 2;
  const std::string_view variant = argc == 4 ? argv[3] : "";
  if (argc == 4 && variant != "--nearest-even") return 2;
  const auto convert = variant == "--nearest-even" ? __double2ull_rn : __double2ull_ru;
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;
  std::size_t changed = 0;
  bool positive_zero = false, negative_zero = false, upper_endpoint = false;
  for (std::size_t row = 0; row < 193; ++row) {
    std::string label;
    std::uint64_t x, ru, rn;
    if (!(input >> label >> std::hex >> x >> ru >> rn)) return 2;
    std::uint64_t device_ru, device_rn;
    if (!read_word(golden, device_ru) || !read_word(golden, device_rn) ||
        ru != device_ru || rn != device_rn) {
      std::cerr << "invalid GB10 or rational reference at row " << row << '\n';
      return 2;
    }
    const auto input_value = bits<double>(x);
    const auto word = static_cast<std::uint64_t>(convert(input_value));
    const auto expected = variant == "--nearest-even" ? device_rn : device_ru;
    if (variant.empty() && static_cast<std::uint64_t>(__double2ull_rn(input_value)) != device_rn) {
      std::cerr << "unexpected nearest-even result at row " << row << '\n';
      return 2;
    }
    positive_zero |= x == 0 && word == 0;
    negative_zero |= x == 0x8000000000000000ULL && word == 0;
    upper_endpoint |= x == 0x43efffffffffffffULL && word == 0xfffffffffffff800ULL;
    if (word != expected) {
      std::cerr << label << " row " << row << " expected " << std::hex << expected
                << " got " << word << '\n';
      return 2;
    }
    changed += word != ru;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof() ||
      !positive_zero || !negative_zero || !upper_endpoint) return 2;
  std::cout << changed << "/193 differences from round-up\n";
  return changed == 0 ? 0 : 1;
}
