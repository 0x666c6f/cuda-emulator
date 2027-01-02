#include <cstdint>
#include <cstdio>
#include <string_view>
#include "ptx_traps.h"

double divide(double numerator, double denominator) {
  double answer;
  asm volatile("div.rn.f64 %0, %1, %2;" : "=d"(answer) : "d"(numerator), "d"(denominator));
  return answer;
}

bool is_nan(std::uint64_t word) {
  return (word & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL;
}

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  const std::string_view fault = argc == 3 ? std::string_view(argv[2]) : "";
  if (argc == 3 && fault != "--wrong-nan" && fault != "--finite-bit") return 2;
  FILE* input = std::fopen(argv[1], "r");
  if (!input) return 2;
  char operation[4];
  unsigned width;
  unsigned long long left, right, expected;
  int parsed = 0;
  while ((parsed = std::fscanf(input, "%3s %u %llx %llx %llx", operation, &width, &left, &right, &expected)) == 5) {
    if (std::string_view(operation) != "div" || width != 64) return 2;
    const auto a = emu::bits<double>(std::uint64_t(left));
    const auto b = emu::bits<double>(std::uint64_t(right));
    const bool choose_wrong_nan = fault == "--wrong-nan" && is_nan(left) && is_nan(right);
    auto actual = emu::bits<std::uint64_t>(choose_wrong_nan ? divide(b, a) : divide(a, b));
    if (fault == "--finite-bit" && left == 0x3ff0000000000000ULL && right == 0x4008000000000000ULL)
      actual ^= 1;
    std::printf("%016llx\n", static_cast<unsigned long long>(actual));
  }
  const bool valid = parsed == EOF && std::feof(input);
  return std::fclose(input) || !valid ? 2 : 0;
}
