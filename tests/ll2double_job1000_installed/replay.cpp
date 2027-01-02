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
  const bool toward_zero = argc == 4;
  if (toward_zero && std::string_view(argv[3]) != "--toward-zero") return 2;
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;
  unsigned anchors = 0;
  std::size_t changed = 0;
  for (std::size_t row = 0; row < 577; ++row) {
    std::string label;
    std::uint64_t raw, nearest, truncate;
    if (!(input >> label >> std::hex >> raw >> nearest >> truncate)) return 2;
    std::uint64_t device_nearest, device_truncate;
    if (!read_word(golden, device_nearest) || !read_word(golden, device_truncate) ||
        nearest != device_nearest || truncate != device_truncate) {
      std::cerr << "invalid GB10 or integer reference at row " << row << '\n';
      return 2;
    }
    const auto value = bits<long long>(raw);
    const auto actual = bits<std::uint64_t>(toward_zero ? __ll2double_rz(value) : __ll2double_rn(value));
    if (actual != (toward_zero ? device_truncate : device_nearest)) {
      std::cerr << label << " row " << row << " unexpected result " << std::hex << actual << '\n';
      return 2;
    }
    if (raw == 0 && actual == 0) anchors |= 1;
    if (raw == 0x8000000000000000ULL && actual == 0xc3e0000000000000ULL) anchors |= 2;
    if (raw == 0x7fffffffffffffffULL &&
        actual == (toward_zero ? 0x43dfffffffffffffULL : 0x43e0000000000000ULL)) anchors |= 4;
    if (raw == 0x0020000000000001ULL && actual == 0x4340000000000000ULL) anchors |= 8;
    if (raw == 0x0020000000000003ULL &&
        actual == (toward_zero ? 0x4340000000000001ULL : 0x4340000000000002ULL)) anchors |= 16;
    changed += actual != nearest;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof() || anchors != 31) return 2;
  std::cout << changed << "/577 differences from nearest-even\n";
  return changed == 0 ? 0 : 1;
}
