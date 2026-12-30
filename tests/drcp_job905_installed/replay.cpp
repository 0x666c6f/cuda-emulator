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
  if (argc == 4 && variant != "--round-down") return 2;
  const auto reciprocal = variant == "--round-down" ? __drcp_rd : __drcp_ru;
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;
  std::size_t changed = 0;
  for (std::size_t row = 0; row < 195; ++row) {
    std::string label;
    std::uint64_t x, ru, rd;
    if (!(input >> label >> std::hex >> x >> ru >> rd)) return 2;
    std::uint64_t device_ru, device_rd;
    if (!read_word(golden, device_ru) || !read_word(golden, device_rd) ||
        ru != device_ru || rd != device_rd) {
      std::cerr << "invalid GB10 or rational reference at row " << row << '\n';
      return 2;
    }
    const auto input_value = bits<double>(x);
    const auto word = bits<std::uint64_t>(reciprocal(input_value));
    const auto expected = variant == "--round-down" ? device_rd : device_ru;
    if (variant.empty() && bits<std::uint64_t>(__drcp_rd(input_value)) != device_rd) {
      std::cerr << "unexpected round-down result at row " << row << '\n';
      return 2;
    }
    if (word != expected) {
      std::cerr << label << " row " << row << " expected " << std::hex << expected
                << " got " << word << '\n';
      return 2;
    }
    changed += word != ru;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof()) return 2;
  std::cout << changed << "/195 differences from round-up\n";
  return changed == 0 ? 0 : 1;
}
