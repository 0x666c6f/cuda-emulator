#define CUDA_EMU_ENABLE_DSUB_RN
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
  if (argc != 3 && (argc != 4 || std::string_view(argv[3]) != "--round-down")) {
    return 2;
  }
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;
  const auto subtract = argc == 4 ? __dsub_rd : __dsub_rn;
  std::size_t changed = 0;
  std::size_t zero_sign_changes = 0;
  for (std::size_t i = 0; i < 516; ++i) {
    std::string label;
    std::uint64_t x, y, rn, rd;
    if (!(input >> label >> std::hex >> x >> y >> rn >> rd)) return 2;
    std::uint64_t device_rn, device_rd;
    if (!read_word(golden, device_rn) || !read_word(golden, device_rd) ||
        rn != device_rn || rd != device_rd) {
      std::cerr << "invalid GB10 or rational reference at row " << i << '\n';
      return 2;
    }
    const double a = bits<double>(x), b = bits<double>(y);
    const auto got = bits<std::uint64_t>(subtract(a, b));
    if (got != (argc == 4 ? device_rd : device_rn) ||
        bits<std::uint64_t>(__dsub_rd(a, b)) != device_rd) {
      std::cerr << label << " row " << i << " unexpected subtraction result\n";
      return 2;
    }
    changed += got != rn;
    constexpr auto sign = std::uint64_t{1} << 63;
    zero_sign_changes += (got ^ rn) == sign && (rn & ~sign) == 0;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof()) return 2;
  std::cout << changed << "/516 differences from nearest-even, "
            << zero_sign_changes << " zero-sign changes\n";
  return changed == 0 ? 0 : 1;
}
