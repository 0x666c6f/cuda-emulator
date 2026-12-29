#define CUDA_EMU_ENABLE_DDIV_RN
#include <cuda_builtins.h>
#include <rounding.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

constexpr std::size_t rows = 2048;

std::uint64_t read_word(std::istream& stream) {
  std::array<unsigned char, 8> bytes{};
  if (!stream.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) {
    throw std::runtime_error("missing fixture word");
  }
  std::uint64_t word = 0;
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    word |= std::uint64_t{bytes[i]} << (8 * i);
  }
  return word;
}

template <class To, class From>
To bits(From value) {
  static_assert(sizeof(To) == sizeof(From));
  To result;
  std::memcpy(&result, &value, sizeof(result));
  return result;
}

int main(int argc, char** argv) try {
  if (argc != 3 && (argc != 4 || std::string_view(argv[3]) != "--round-toward-zero")) {
    std::cerr << "usage: ddiv_replay INPUTS EXPECTED [--round-toward-zero]\n";
    return 2;
  }
  std::ifstream inputs(argv[1], std::ios::binary);
  std::ifstream expected(argv[2], std::ios::binary);
  if (!inputs || !expected) throw std::runtime_error("cannot open fixture");
  std::array<std::array<std::uint64_t, 2>, rows> operands{};
  for (auto& pair : operands) {
    pair[0] = read_word(inputs);
    pair[1] = read_word(inputs);
  }

  using Divide = double (*)(double, double);
  const std::array<Divide, 4> operations{
      __ddiv_rd, argc == 4 ? __ddiv_rz : __ddiv_rn, __ddiv_ru, __ddiv_rz};
  const std::array<const char*, 4> names{
      "__ddiv_rd", "__ddiv_rn", "__ddiv_ru", "__ddiv_rz"};

  std::size_t total = 0;
  for (std::size_t mode = 0; mode < operations.size(); ++mode) {
    std::size_t mismatches = 0;
    for (const auto& pair : operands) {
      const auto got = bits<std::uint64_t>(
          operations[mode](bits<double>(pair[0]), bits<double>(pair[1])));
      const auto want = read_word(expected);
      mismatches += got != want;
    }
    std::cout << names[mode] << ' ' << mismatches << '/' << rows << " mismatches\n";
    total += mismatches;
  }
  if (inputs.peek() != EOF || expected.peek() != EOF) {
    throw std::runtime_error("extra fixture data");
  }
  return total == 0 ? 0 : 1;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 2;
}
