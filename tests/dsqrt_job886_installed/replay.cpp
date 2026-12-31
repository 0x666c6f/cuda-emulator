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
  if (argc == 4 && variant != "--round-down" && variant != "--clear-zero-sign") return 2;
  const auto root = variant == "--round-down" ? __dsqrt_rd : __dsqrt_rn;
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;
  constexpr std::uint64_t sign = std::uint64_t{1} << 63;
  std::size_t changed = 0;
  for (std::size_t row = 0; row < 527; ++row) {
    std::string label;
    std::uint64_t x, rn, rd;
    if (!(input >> label >> std::hex >> x >> rn >> rd)) return 2;
    std::uint64_t device_rn, device_rd;
    if (!read_word(golden, device_rn) || !read_word(golden, device_rd) ||
        rn != device_rn || rd != device_rd) {
      std::cerr << "invalid GB10 or rational reference at row " << row << '\n';
      return 2;
    }
    const auto input_value = bits<double>(x);
    auto word = bits<std::uint64_t>(root(input_value));
    auto expected = variant == "--round-down" ? device_rd : device_rn;
    if (variant.empty() && bits<std::uint64_t>(__dsqrt_rd(input_value)) != device_rd) {
      std::cerr << "unexpected round-down result at row " << row << '\n';
      return 2;
    }
    if (variant == "--clear-zero-sign" && (word & ~sign) == 0) word = 0;
    if (variant == "--clear-zero-sign" && (x & ~sign) == 0) expected = 0;
    if (word != expected) {
      std::cerr << label << " row " << row << " expected " << std::hex << expected
                << " got " << word << '\n';
      return 2;
    }
    changed += word != rn;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof()) return 2;
  std::cout << changed << "/527 differences from nearest-even\n";
  return changed == 0 ? 0 : 1;
}
