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
  const bool substitute_unsigned = argc == 4;
  if (substitute_unsigned && std::string_view(argv[3]) != "--unsigned") return 2;
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;
  std::size_t changed = 0;
  bool zero = false, min = false, max = false;
  for (std::size_t row = 0; row < 306; ++row) {
    std::string label;
    std::uint32_t operand;
    std::uint64_t expected_signed, expected_unsigned;
    if (!(input >> label >> std::hex >> operand >> expected_signed >> expected_unsigned)) return 2;
    std::uint64_t device_signed, device_unsigned;
    if (!read_word(golden, device_signed) || !read_word(golden, device_unsigned) ||
        expected_signed != device_signed || expected_unsigned != device_unsigned) return 2;
    const auto actual = bits<std::uint64_t>(
        substitute_unsigned ? __uint2double_rn(operand)
                            : __int2double_rn(bits<std::int32_t>(operand)));
    if (actual != (substitute_unsigned ? device_unsigned : device_signed)) {
      std::cerr << label << " row " << row << " unexpected result " << std::hex << actual << '\n';
      return 2;
    }
    zero |= operand == 0 && actual == 0;
    min |= operand == 0x80000000U &&
        actual == (substitute_unsigned ? 0x41e0000000000000ULL : 0xc1e0000000000000ULL);
    max |= operand == 0x7fffffffU && actual == 0x41dfffffffc00000ULL;
    changed += actual != expected_signed;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof() || !zero || !min || !max) return 2;
  std::cout << changed << "/306 differences from signed conversion\n";
  return changed == 0 ? 0 : 1;
}
