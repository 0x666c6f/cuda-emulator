#include <cstdint>
#include <cstdio>
#include <string_view>
#include "ptx_traps.h"

float add(float left_operand, float right_operand) {
  float answer;
  asm volatile("add.rn.f32 %0, %1, %2;" : "=f"(answer) : "f"(left_operand), "f"(right_operand));
  return answer;
}

bool is_nan(std::uint32_t word) {
  return (word & 0x7fffffffU) > 0x7f800000U;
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
    if (std::string_view(operation) != "add" || width != 32) return 2;
    const auto a = emu::bits<float>(std::uint32_t(left));
    const auto b = emu::bits<float>(std::uint32_t(right));
    auto actual = emu::bits<std::uint32_t>(add(a, b));
    if (fault == "--wrong-nan" && (is_nan(left) || is_nan(right))) {
      const auto nan_input = is_nan(left) ? left : right;
      actual = std::uint32_t(nan_input) | 0x00400000U;
    }
    if (fault == "--finite-bit" && left == 0x3f800000U && right == 0x40400000U)
      actual ^= 1;
    std::printf("%08llx\n", static_cast<unsigned long long>(actual));
  }
  const bool valid = parsed == EOF && std::feof(input);
  return std::fclose(input) || !valid ? 2 : 0;
}
