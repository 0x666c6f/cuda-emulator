#include <rounding.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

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
  const bool signed_conversion = argc == 4;
  if (signed_conversion && std::string_view(argv[3]) != "--signed-conversion") return 2;
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;

  constexpr std::array modes{"rd", "ru", "rn", "rz"};
  std::array<unsigned, modes.size()> differences{};
  unsigned total = 0;
  for (unsigned row = 0; row < 12; ++row) {
    std::string source;
    std::uint32_t raw;
    std::array<std::uint32_t, modes.size()> unsigned_reference{}, signed_reference{};
    if (!(input >> source >> std::hex >> raw)) return 2;
    for (auto& word : unsigned_reference)
      if (!(input >> word)) return 2;
    for (auto& word : signed_reference)
      if (!(input >> word)) return 2;

    for (const auto word : unsigned_reference) {
      std::uint32_t device_word;
      if (!read_word(golden, device_word) || device_word != word) {
        std::cerr << "invalid GB10 or exact reference at row " << row << '\n';
        return 2;
      }
    }

    float value;
    static_assert(sizeof(value) == sizeof(raw));
    std::memcpy(&value, &raw, sizeof(value));
    const auto actual = signed_conversion
        ? std::array{static_cast<std::uint32_t>(__float2int_rd(value)),
                     static_cast<std::uint32_t>(__float2int_ru(value)),
                     static_cast<std::uint32_t>(__float2int_rn(value)),
                     static_cast<std::uint32_t>(__float2int_rz(value))}
        : std::array<std::uint32_t, modes.size()>{__float2uint_rd(value), __float2uint_ru(value),
                                                  __float2uint_rn(value), __float2uint_rz(value)};
    const auto& expected = signed_conversion ? signed_reference : unsigned_reference;
    for (std::size_t mode = 0; mode < modes.size(); ++mode) {
      if (actual[mode] != expected[mode]) {
        std::cerr << source << " input " << std::hex << raw << " mode " << modes[mode]
                  << " got " << actual[mode] << ", expected " << expected[mode] << '\n';
        return 2;
      }
      differences[mode] += actual[mode] != unsigned_reference[mode];
      total += actual[mode] != unsigned_reference[mode];
    }
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof()) return 2;
  std::cout << "differences rd " << differences[0] << "/12, ru " << differences[1]
            << "/12, rn " << differences[2] << "/12, rz " << differences[3] << "/12\n";
  return total != 0 ? 1 : 0;
}
