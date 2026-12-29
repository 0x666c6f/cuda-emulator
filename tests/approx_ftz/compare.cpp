// SPDX-License-Identifier: Apache-2.0
// Manual raw-word comparison with a complete, read-only capture.
#include "approx_capture.h"
#include "approx_ftz.h"
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using U = uint32_t;
using emu::bits;

int main(int argc, char** argv) {
  if (argc != 3 || !argv[2][0] || argv[2][1] || argv[2][0] < '0' || argv[2][0] > '7') return 2;
  const int fd = open(argv[1], O_RDONLY);
  struct stat st{};
  if (fd < 0 || fstat(fd, &st) || st.st_size <= 0) return 3;
  void* p = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (p == MAP_FAILED) return 4;
  emu::ApproxFtzCapture t;
  if (!t.load(static_cast<const unsigned char*>(p), st.st_size)) return 5;

  const U part = argv[2][0] - '0';
  const char* names[] = {"ex2", "rcp", "rsqrt"};
  const auto nan_word = [](U v) { return (v & 0x7fffffffu) > 0x7f800000u; };
  bool failed = false;
  for (U c = 0; c < 3; ++c) {
    U count = 0, payload = 0, classes = 0;
    for (U i = 0; i < (1u << 29); ++i) {
      const U w = (part << 29) | i;
      const float x = bits<float>(w);
      U device;
      if (!t.lookup(w,c,device)) return 6;
      const U cpu = bits<U>(c == 0 ? emu::ex2_approx_ftz(x)
                               : c == 1 ? emu::rcp_approx_ftz(x) : emu::rsqrt_approx_ftz(x));
      if (cpu == device) continue;
      if (!count++) std::printf("%u %s first %08x portable %08x captured %08x\n",
                                part, names[c], w, cpu, device);
      payload += nan_word(cpu) && nan_word(device);
      classes += nan_word(cpu) != nan_word(device);
    }
    std::printf("%u %s 536870912 words, %u unequal, %u both NaNs, %u NaN class changes\n",
                part, names[c], count, payload, classes);
    failed |= classes != 0;
  }
  if (munmap(p, st.st_size)) return 7;
  return failed;
}
