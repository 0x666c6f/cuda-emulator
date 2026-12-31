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
  const bool substitute_signed = argc == 4;
  if (substitute_signed && std::string_view(argv[3]) != "--signed") return 2;
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;
  std::size_t changed = 0;
  unsigned anchors = 0;
  for (std::size_t row = 0; row < 206; ++row) {
    std::string label;
    std::uint64_t operand;
    std::uint32_t expected_unsigned, expected_signed;
    if (!(input >> label >> std::hex >> operand >> expected_unsigned >> expected_signed)) return 2;
    std::uint32_t device_unsigned, device_signed;
    if (!read_word(golden, device_unsigned) || !read_word(golden, device_signed) ||
        expected_unsigned != device_unsigned || expected_signed != device_signed) {
      std::cerr << "invalid GB10 or integer reference at row " << row << '\n';
      return 2;
    }
    const auto actual = bits<std::uint32_t>(
        substitute_signed ? __ll2float_rn(bits<long long>(operand))
                          : __ull2float_rn(operand));
    if (actual != (substitute_signed ? device_signed : device_unsigned)) {
      std::cerr << label << " row " << row << " unexpected result " << std::hex << actual << '\n';
      return 2;
    }
    if (operand == 0 && actual == 0) anchors |= 1;
    if (operand == 0x7fffffffffffffffULL && actual == 0x5f000000U) anchors |= 2;
    if (operand == 0x8000000000000000ULL &&
        actual == (substitute_signed ? 0xdf000000U : 0x5f000000U)) anchors |= 4;
    if (operand == 0xffffff8000000000ULL &&
        actual == (substitute_signed ? 0xd3000000U : 0x5f800000U)) anchors |= 8;
    if (operand == 0xffffffffffffffffULL &&
        actual == (substitute_signed ? 0xbf800000U : 0x5f800000U)) anchors |= 16;
    if (operand == 0xffffff7fffffffffULL &&
        actual == (substitute_signed ? 0xd3000000U : 0x5f7fffffU)) anchors |= 32;
    if (operand == 0xffffff8000000001ULL &&
        actual == (substitute_signed ? 0xd3000000U : 0x5f800000U)) anchors |= 64;
    changed += actual != expected_unsigned;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof() || anchors != 127) return 2;
  std::cout << changed << "/206 differences from unsigned conversion\n";
  return changed == 0 ? 0 : 1;
}
