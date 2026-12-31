#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <type_traits>
#include "ptx_traps.h"

float add(float a, float b) {
  float out;
  asm volatile("add.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
  return out;
}
double add(double a, double b) {
  double out;
  asm volatile("add.rn.f64 %0, %1, %2;" : "=d"(out) : "d"(a), "d"(b));
  return out;
}
float divide(float a, float b) {
  float out;
  asm volatile("div.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
  return out;
}
double divide(double a, double b) {
  double out;
  asm volatile("div.rn.f64 %0, %1, %2;" : "=d"(out) : "d"(a), "d"(b));
  return out;
}

template<class T> T plain_add(T a, T b) { return a + b; }
template<class T> T plain_divide(T a, T b) { return a / b; }

bool distinct_nan_inputs(std::uint64_t left, std::uint64_t right) {
  constexpr std::uint64_t magnitude = 0x7fffffffffffffff;
  constexpr std::uint64_t infinity = 0x7ff0000000000000;
  constexpr std::uint64_t quiet_bit = 0x0008000000000000;
  return (left & magnitude) > infinity && (right & magnitude) > infinity &&
         (left | quiet_bit) != (right | quiet_bit);
}

template<class F>
void row(bool is_divide, std::uint64_t left, std::uint64_t right, bool direct_profile) {
  using W = typename F::Bits;
  using T = typename F::Value;
  const T a = emu::bits<T>(W(left)), b = emu::bits<T>(W(right));
  using namespace emu::rounding;
  const bool guarded = sizeof(W) == 8 && !is_divide && distinct_nan_inputs(left, right);
  // Only the frozen direct-layout witness supplies the reversed machine order.
  const T modeled = is_divide ? div<F, rn>(a, b)
      : guarded && direct_profile ? add<F, rn>(b, a) : add<F, rn>(a, b);
  const auto model_bits = static_cast<unsigned long long>(emu::bits<W>(modeled));
  if (guarded) {
    std::printf("%llx guard\n", model_bits);
    return;
  }
  const T translated = is_divide ? divide(a, b) : add(a, b);
  std::printf("%llx %llx\n", model_bits,
              static_cast<unsigned long long>(emu::bits<W>(translated)));
}

int main(int argc, char** argv) {
  if (argc == 4 && std::string_view(argv[1]) == "--guard") {
    const auto left = std::strtoull(argv[2], nullptr, 16);
    const auto right = std::strtoull(argv[3], nullptr, 16);
    const double result = add(emu::bits<double>(std::uint64_t(left)),
                              emu::bits<double>(std::uint64_t(right)));
    std::printf("%llx\n", static_cast<unsigned long long>(emu::bits<std::uint64_t>(result)));
    return 0;
  }
  const bool direct_profile = argc == 3 && std::string_view(argv[2]) == "--direct-profile";
  if (argc != 2 && !direct_profile) return 2;
  FILE* input = std::fopen(argv[1], "r");
  if (!input) return 2;
  char op[4];
  unsigned width;
  unsigned long long left, right, expected;
  int parsed = 0;
  while ((parsed = std::fscanf(input, "%3s %u %llx %llx %llx", op, &width, &left, &right, &expected)) == 5) {
    const std::string_view name(op);
    if (name != "add" && name != "div") return 2;
    if (width == 32) row<emu::rounding::F32>(name == "div", left, right, direct_profile);
    else if (width == 64) row<emu::rounding::F64>(name == "div", left, right, direct_profile);
    else return 2;
  }
  const bool valid = parsed == EOF && std::feof(input);
  return std::fclose(input) || !valid ? 2 : 0;
}
