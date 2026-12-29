// SPDX-License-Identifier: Apache-2.0
// Check every encoding against per-column digests. With a full measurement
// also compare every word and independently reconstruct the two-bit stream.
#include "approx_capture.h"
#include "gb10_approx_ftz.h"
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using U = uint32_t;
constexpr U n = 1u << 23;

static bool rejected(emu::Gb10ApproxFtz& t, const unsigned char* p, size_t size) {
  U out = 42;
  return !t.load(p, size) && !t.lookup(0, 0, out) && out == 42;
}

static bool check_steps(const emu::ApproxFtzCapture& raw, const unsigned char* steps) {
  for (unsigned j = 0; j < 4; ++j) {
    U prev = 0;
    for (U i = 0; i < n; ++i) {
      U v;
      if (!raw.lookup((127 + (j == 3)) * n + i, j == 3 ? 2 : j, v)) return false;
      const U delta = !i ? 0 : j ? prev - v : v - prev;
      if (delta != ((steps[(j*n+i)/4] >> (2*(i%4))) & 3u)) return false;
      prev = v;
    }
  }
  return true;
}

template<unsigned op>
static bool column(const emu::Gb10ApproxFtz& t, const emu::ApproxFtzCapture* raw,
                   unsigned bin, uint64_t expected) {
  uint64_t hash = 14695981039346656037ull;
  for (U i = 0; i < n; ++i) {
    const U x = bin * n + i;
    U word;
    if (!t.lookup(x, op, word)) return false;
    if (raw) {
      U measured;
      if (!raw->lookup(x, op, measured) || word != measured) {
        std::fprintf(stderr, "op %u input %08x differs from capture\n", op, x);
        return false;
      }
    }
    hash = (hash ^ word) * 1099511628211ull;
  }
  if (hash == expected) return true;
  std::fprintf(stderr, "op %u bin %u digest mismatch\n", op, bin);
  return false;
}

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 1;
  emu::Gb10ApproxFtz t;
  std::vector<unsigned char> data(t.bytes);
  if (std::fread(data.data(), 1, data.size(), stdin) != data.size() ||
      std::getc(stdin) != EOF || std::ferror(stdin)) return 2;
  U out = 42;
  if (t.lookup(0, 0, out) || !rejected(t, nullptr, t.bytes) ||
      !rejected(t, data.data(), t.bytes - 1) || !rejected(t, data.data(), t.bytes + 1)) return 3;
  for (size_t i : {size_t(0), t.bytes / 2, t.bytes - 1}) {
    if (!t.load(data.data(), t.bytes)) return 4;
    data[i] ^= 128;
    if (!rejected(t, data.data(), t.bytes)) return 5;
    data[i] ^= 128;
  }
  if (!t.load(data.data(), t.bytes) || t.lookup(0, 3, out) || out != 42) return 6;
  emu::ApproxFtzCapture full;
  const emu::ApproxFtzCapture* raw = nullptr;
  struct stat st{};
  void* mapped = nullptr;
  if (argc == 3) {
    const int fd = open(argv[2], O_RDONLY);
    if (fd < 0 || fstat(fd, &st) || st.st_size <= 0) return 7;
    mapped = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED || !full.load(static_cast<const unsigned char*>(mapped), st.st_size) ||
        !check_steps(full, data.data())) return 8;
    raw = &full;
  }
  std::vector<unsigned char>().swap(data);
  FILE* f = std::fopen(argv[1], "r");
  if (!f) return 9;
  for (unsigned bin = 0; bin < 512; ++bin) {
    unsigned long long e, r, s;
    if (std::fscanf(f, "%llx %llx %llx", &e, &r, &s) != 3) return 10;
    if (!column<0>(t, raw, bin, e) || !column<1>(t, raw, bin, r) ||
        !column<2>(t, raw, bin, s)) return 11;
  }
  char extra;
  if (std::fscanf(f, " %c", &extra) != EOF || std::ferror(f) || std::fclose(f)) return 12;
  if (raw && munmap(mapped, st.st_size)) return 13;
  std::printf("3 x 4294967296 encodings, 1536 GB10 column digests%s, 6 bad loads refused\n",
              raw ? " and all raw words matched" : " matched");
}
