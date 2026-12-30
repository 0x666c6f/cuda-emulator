// SPDX-License-Identifier: Apache-2.0
// Rebuild the fixture from a complete measurement, independently of Gb10ApproxFtz.
// Writes the unpacked byte stream to stdout and the reference digests to argv[2].
#include "approx_capture.h"
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 3) return 1;
  struct stat st{};
  const int fd = open(argv[1], O_RDONLY);
  if (fd < 0 || fstat(fd, &st) || st.st_size <= 0) return 2;
  void* file = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  emu::ApproxFtzCapture raw;
  if (file == MAP_FAILED || !raw.load(static_cast<const unsigned char*>(file), st.st_size)) return 3;

  constexpr uint32_t n = 1u << 23;
  constexpr uint32_t first[] = {0x40000000, 0x3f800000, 0x3f800000, 0x3f3504f2};
  std::vector<unsigned char> data(n);
  for (unsigned j = 0; j < 4; ++j) {
    uint32_t prev = first[j];
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t v;
      if (!raw.lookup((j == 3 ? 128 : 127) * n + i, j == 3 ? 2 : j, v)) return 4;
      const uint32_t step = j == 0 ? v - prev : prev - v;
      if (step > 3 || (!i && step)) return 5;
      data[(j * n + i) / 4] |= step << (2 * (i % 4));
      prev = v;
    }
  }

  FILE* f = std::fopen(argv[2], "wx");
  if (!f) return 6;
  for (uint32_t bin = 0; bin < 512; ++bin) {
    for (unsigned op = 0; op < 3; ++op) {
      unsigned long long hash = 14695981039346656037ull;
      for (uint32_t i = 0; i < n; ++i) {
        uint32_t v;
        if (!raw.lookup(bin * n + i, op, v)) return 7;
        hash = (hash ^ v) * 1099511628211ull;
      }
      if (std::fprintf(f, "%016llx%c", hash, op == 2 ? '\n' : ' ') < 0) return 8;
    }
  }
  if (std::fclose(f) || munmap(file, st.st_size)) return 9;
  return std::fwrite(data.data(), 1, data.size(), stdout) != data.size() || std::fflush(stdout);
}
