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
  const bool substitute_signed = argc == 4;
  if (substitute_signed && std::string_view(argv[3]) != "--signed") return 2;
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;
  std::size_t changed = 0;
  unsigned anchors = 0;
  for (std::size_t row = 0; row < 175; ++row) {
    std::string label;
    std::uint32_t operand;
    std::uint64_t expected_unsigned, expected_signed;
    if (!(input >> label >> std::hex >> operand >> expected_unsigned >> expected_signed)) return 2;
    std::uint64_t device_unsigned, device_signed;
    if (!read_word(golden, device_unsigned) || !read_word(golden, device_signed) ||
        expected_unsigned != device_unsigned || expected_signed != device_signed) {
      std::cerr << "invalid GB10 or rational reference at row " << row << '\n';
      return 2;
    }
    const float value = bits<float>(operand);
    const auto actual = substitute_signed ? static_cast<std::uint64_t>(__float2ll_rn(value))
                                         : __float2ull_rn(value);
    if (actual != (substitute_signed ? device_signed : device_unsigned)) {
      std::cerr << label << " row " << row << " unexpected result " << std::hex << actual << '\n';
      return 2;
    }
    if (operand == 0 && actual == 0) anchors |= 1;
    if (operand == 0x80000000U && actual == 0) anchors |= 2;
    if (operand == 0x5effffffU && actual == 0x7fffff8000000000ULL) anchors |= 4;
    if (operand == 0x5f000000U &&
        actual == (substitute_signed ? 0x7fffffffffffffffULL : 0x8000000000000000ULL)) anchors |= 8;
    if (operand == 0x5f000001U &&
        actual == (substitute_signed ? 0x7fffffffffffffffULL : 0x8000010000000000ULL)) anchors |= 16;
    if (operand == 0x5f7fffffU &&
        actual == (substitute_signed ? 0x7fffffffffffffffULL : 0xffffff0000000000ULL)) anchors |= 32;
    changed += actual != expected_unsigned;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof() || anchors != 63) return 2;
  std::cout << changed << "/175 differences from unsigned conversion\n";
  return changed == 0 ? 0 : 1;
}
