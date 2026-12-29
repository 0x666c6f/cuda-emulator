#include "tensor_inputs.h"
#include <cstdint>
#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
  const bool fault = argc == 2 && std::strcmp(argv[1], "--preserve-nan-sign") == 0;
  if (argc != 1 && !fault) return 2;
  for (uint32_t pair = 0; pair < 65536; ++pair) {
    // The PTX source is 16 bits. Deliberately keep the unused high word nonzero.
    uint32_t word = emu::tensor_inputs::e4m3x2_to_f16x2(0x5ab40000u | pair);
    if (fault) {
      if ((pair & 0xff) == 0xff) word ^= 0x00008000u;
      if ((pair >> 8) == 0xff) word ^= 0x80000000u;
    }
    const unsigned char bytes[] = {static_cast<unsigned char>(word),
        static_cast<unsigned char>(word >> 8), static_cast<unsigned char>(word >> 16),
        static_cast<unsigned char>(word >> 24)};
    if (std::fwrite(bytes, 1, sizeof(bytes), stdout) != sizeof(bytes)) return 3;
  }
  return std::fflush(stdout) != 0;
}
