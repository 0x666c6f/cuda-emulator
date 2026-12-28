#include "cuda_builtins.h"

// The indirect call keeps the actual binary64 return path in the test.
static double (*volatile convert)(long long) = &__longlong_as_double;

int main() {
  const uint64_t words[] = {
      0x0000000000000000, 0x8000000000000000,  // zeros
      0x0000000000000001, 0x8000000000000001, 0x000fffffffffffff, 0x800fffffffffffff,
      0x0010000000000000, 0x8010000000000000, 0x7fefffffffffffff, 0xffefffffffffffff,
      0x3ff0000000000000, 0xbff0000000000000, 0x7ff0000000000000, 0xfff0000000000000,
      0x7ff8123456789abc, 0xfff8abcdef012345,  // quiet NaNs
      0x7ff0000000000001, 0xfff0123456789abc,  // signaling NaNs
      0x3ff71547652b82fe, 0x3fe62e42fee00000, 0x3dea39ef35793c76,  // 1/ln 2 and the two parts of ln 2
      0x0123456789abcdef, 0xfedcba9876543210, 0xffffffffffffffff};
  for (uint64_t word : words) {
    long long input;
    memcpy(&input, &word, sizeof input);
    const double result = convert(input);
    uint64_t got;
    memcpy(&got, &result, sizeof got);
    if (got != word) {
      fprintf(stderr, "%016llx became %016llx\n", (unsigned long long)word, (unsigned long long)got);
      return 1;
    }
  }
  // 2^n from the exponent bits, checked against an independent arithmetic construction.
  for (int e = -1022; e <= 1023; ++e)
    if (convert((long long)(e + 1023) << 52) != ldexp(1.0, e)) return 2;
  printf("%zu words, 2046 normal powers of two\n", sizeof words / sizeof *words);
}
