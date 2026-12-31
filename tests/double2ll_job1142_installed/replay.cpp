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
  if (argc == 4 && variant != "--toward-zero") return 2;
  const auto convert = variant == "--toward-zero" ? __double2ll_rz : __double2ll_rn;
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;
  std::size_t changed = 0;
  unsigned anchors = 0;
  for (std::size_t row = 0; row < 57; ++row) {
    std::string label;
    std::uint64_t x, rn, rz;
    if (!(input >> label >> std::hex >> x >> rn >> rz)) return 2;
    std::uint64_t device_rn, device_rz;
    if (!read_word(golden, device_rn) || !read_word(golden, device_rz) ||
        device_rn != rn || device_rz != rz) {
      std::cerr << "invalid GB10 or exact reference at row " << row << '\n';
      return 2;
    }
    const auto word = static_cast<std::uint64_t>(convert(bits<double>(x)));
    const auto expected = variant == "--toward-zero" ? device_rz : device_rn;
    if (word != expected) {
      std::cerr << label << " row " << row << " expected " << std::hex << expected
                << " got " << word << '\n';
      return 2;
    }
    if (x == 0xbfe0000000000000ULL && word == 0) anchors |= 1;
    if (x == 0xc004000000000000ULL && word == 0xfffffffffffffffeULL) anchors |= 2;
    if (x == 0xc3e0000000000000ULL && word == 0x8000000000000000ULL) anchors |= 4;
    if (x == 0xc32ffffffffffffdULL && word == 0xfff0000000000002ULL) anchors |= 8;
    if (x == 0xc32ffffffffffffeULL && word == 0xfff0000000000001ULL) anchors |= 16;
    if (x == 0xc32fffffffffffffULL &&
        word == (variant == "--toward-zero" ? 0xfff0000000000001ULL : 0xfff0000000000000ULL)) anchors |= 32;
    if (x == 0xc330000000000000ULL && word == 0xfff0000000000000ULL) anchors |= 64;
    changed += word != rn;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof() || anchors != 127) return 2;
  std::cout << changed << "/57 differences from nearest-even\n";
  return changed == 0 ? 0 : 1;
}
