#define CUDA_EMU_ENABLE_DOUBLE_RN
#include <cuda_builtins.h>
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
  if (argc != 3 && (argc != 4 || std::string_view(argv[3]) != "--toward-zero")) {
    return 2;
  }
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;
  const auto multiply = argc == 4 ? __dmul_rz : __dmul_rn;
  std::size_t changed = 0;
  for (std::size_t i = 0; i < 310; ++i) {
    std::string label;
    std::uint64_t x, y, rn, rz;
    if (!(input >> label >> std::hex >> x >> y >> rn >> rz)) return 2;
    std::uint64_t device_rn, device_rz;
    if (!read_word(golden, device_rn) || !read_word(golden, device_rz) ||
        rn != device_rn || rz != device_rz) {
      std::cerr << "invalid GB10 or rational reference at row " << i << '\n';
      return 2;
    }
    const double a = bits<double>(x), b = bits<double>(y);
    const auto got = bits<std::uint64_t>(multiply(a, b));
    if (got != (argc == 4 ? device_rz : device_rn) ||
        bits<std::uint64_t>(__dmul_rz(a, b)) != device_rz) {
      std::cerr << label << " row " << i << " unexpected multiplication result\n";
      return 2;
    }
    changed += got != rn;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof()) return 2;
  std::cout << changed << "/310 differences from nearest-even\n";
  return changed == 0 ? 0 : 1;
}
