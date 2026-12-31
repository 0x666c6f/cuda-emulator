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
  for (std::size_t row = 0; row < 144; ++row) {
    std::string label;
    std::uint32_t operand;
    std::uint64_t expected_unsigned, expected_signed;
    if (!(input >> label >> std::hex >> operand >> expected_unsigned >> expected_signed)) return 2;
    std::uint64_t device_signed, device_unsigned;
    if (!read_word(golden, device_signed) || !read_word(golden, device_unsigned) ||
        expected_signed != device_signed || expected_unsigned != device_unsigned) {
      std::cerr << "invalid GB10 or integer reference at row " << row << '\n';
      return 2;
    }
    const auto actual = bits<std::uint64_t>(
        substitute_signed ? __int2double_rn(bits<std::int32_t>(operand))
                          : __uint2double_rn(operand));
    if (actual != (substitute_signed ? device_signed : device_unsigned)) {
      std::cerr << label << " row " << row << " unexpected result " << std::hex << actual << '\n';
      return 2;
    }
    if (operand == 0 && actual == 0) anchors |= 1;
    if (operand == 0x7fffffffU && actual == 0x41dfffffffc00000ULL) anchors |= 2;
    if (operand == 0x80000000U &&
        actual == (substitute_signed ? 0xc1e0000000000000ULL : 0x41e0000000000000ULL)) anchors |= 4;
    if (operand == 0x80000001U &&
        actual == (substitute_signed ? 0xc1dfffffffc00000ULL : 0x41e0000000200000ULL)) anchors |= 8;
    if (operand == 0xffffffffU &&
        actual == (substitute_signed ? 0xbff0000000000000ULL : 0x41efffffffe00000ULL)) anchors |= 16;
    changed += actual != expected_unsigned;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof() || anchors != 31) return 2;
  std::cout << changed << "/144 differences from unsigned conversion\n";
  return changed == 0 ? 0 : 1;
}
