// The conversion alone. check.py gives the first magnitude of each code, from exact fractions.
#include "e4m3_pack.h"

int main(int argc, char** argv) {
  using namespace e4m3_pack;
  if (argc == 2 && !strcmp(argv[1], "boundaries")) {
    uint32_t lo, hi, want, seen = 0;
    int fields;
    while ((fields = scanf("%x%x%x", &lo, &hi, &want)) == 3) {
      const uint32_t got = pack(emu::bits<float>(lo), emu::bits<float>(hi));
      if (got != want) return printf("%08x %08x: %04x, not %04x\n", lo, hi, got, want), 1;
      ++seen;
    }
    if (fields != EOF || ferror(stdin) || !seen) return 3;
    return printf("%u boundaries\n", seen), 0;
  }
  if (argc == 4 && !strcmp(argv[1], "nan")) {
    const float x = emu::bits<float>((uint32_t)strtoul(argv[2], nullptr, 16));
    const uint32_t got = argv[3][0] == 'l' ? pack(x, 1.0f) : pack(1.0f, x);
    fprintf(stderr, "went on with %04x\n", got);
    return 2;
  }
  uint32_t first[128];
  for (uint32_t c = 0; c < 127u; c++)
    if (scanf("%x", &first[c]) != 1) return 3;
  first[127] = 0x7F800001u; // the first NaN
  if (argc == 3 && !strcmp(argv[1], "scan")) {
    const uint32_t sign = argv[2][0] == '-' ? 0x80000000u : 0u;
    uint64_t seen = 0;
    uint32_t last = 0;
    for (uint32_t c = 0; c < 127u; c++)
      for (uint32_t a = first[c]; a < first[c + 1u]; a++, seen++) {
        last = sign | a;
        const uint32_t got = code(emu::bits<float>(last)), want = c | (sign >> 24);
        if (got != want) return printf("%08x: %02x, not %02x\n", sign | a, got, want), 1;
      }
    return printf("%llu values through %08x\n", (unsigned long long)seen, last), 0;
  }
  uint32_t pairs = 0;
  for (uint32_t l = 0; l < 254u; l++)
    for (uint32_t h = 0; h < 254u; h++, pairs++) {
      const uint32_t sl = l / 127u, sh = h / 127u;
      const uint32_t got = pack(emu::bits<float>(sl << 31 | first[l % 127u]), emu::bits<float>(sh << 31 | first[h % 127u]));
      const uint32_t want = (sl << 7 | l % 127u) | (sh << 7 | h % 127u) << 8;
      if (got != want) return printf("pair %u %u: %04x, not %04x\n", l, h, got, want), 1;
    }
  return printf("%u pairs\n", pairs), 0;
}
