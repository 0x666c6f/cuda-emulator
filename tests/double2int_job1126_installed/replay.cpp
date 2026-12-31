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
  const bool toward_zero = argc == 4;
  if (toward_zero && std::string_view(argv[3]) != "--toward-zero") return 2;
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;
  std::size_t changed = 0;
  unsigned anchors = 0;
  for (std::size_t row = 0; row < 65; ++row) {
    std::string label;
    std::uint64_t operand;
    std::uint32_t nearest, truncate;
    if (!(input >> label >> std::hex >> operand >> nearest >> truncate)) return 2;
    std::uint32_t device_nearest, device_truncate;
    if (!read_word(golden, device_nearest) || !read_word(golden, device_truncate) ||
        nearest != device_nearest || truncate != device_truncate) {
      std::cerr << "invalid GB10 or exact reference at row " << row << '\n';
      return 2;
    }
    const auto value = bits<double>(operand);
    const auto actual = static_cast<std::uint32_t>(
        toward_zero ? __double2int_rz(value) : __double2int_rn(value));
    if (actual != (toward_zero ? device_truncate : device_nearest)) {
      std::cerr << label << " row " << row << " unexpected result " << std::hex << actual << '\n';
      return 2;
    }
    if (operand == 0x41dfffffffc00000ULL && actual == 0x7fffffffU) anchors |= 1;
    if (operand == 0x41dfffffffbfffffULL &&
        actual == (toward_zero ? 0x7ffffffeU : 0x7fffffffU)) anchors |= 2;
    if (operand == 0x41dffffffee00000ULL &&
        actual == (toward_zero ? 0x7ffffffbU : 0x7ffffffcU)) anchors |= 4;
    if (operand == 0x41dffffffedfffffULL && actual == 0x7ffffffbU) anchors |= 8;
    if (operand == 0x41dffffffee00001ULL &&
        actual == (toward_zero ? 0x7ffffffbU : 0x7ffffffcU)) anchors |= 16;
    changed += actual != nearest;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof() || anchors != 31) return 2;
  std::cout << changed << "/65 differences from nearest-even\n";
  return changed == 0 ? 0 : 1;
}
