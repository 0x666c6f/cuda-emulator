// SPDX-License-Identifier: Apache-2.0
// Check every encoding against per-column digests. With a full measurement
// also compare every word and independently reconstruct the two-bit stream.
#include "approx_capture.h"
#include "approx_ftz.h"
#include "gb10_approx_ftz.h"
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <atomic>
#include <thread>

using U = uint32_t;
constexpr U n = 1u << 23;

// Run body(i) for i in [0, count) on several threads. Every item is still checked.
template<class F>
static bool parallel_all(unsigned count, F body) {
  unsigned hw = std::thread::hardware_concurrency();
  unsigned workers = hw == 0 ? 1 : (hw > 8 ? 8 : hw);
  if (workers > count) workers = count ? count : 1;
  std::atomic<unsigned> next{0};
  std::atomic<bool> ok{true};
  auto loop = [&] {
    for (unsigned i = next++; i < count; i = next++) {
      if (!ok.load(std::memory_order_relaxed)) return;
      if (!body(i)) ok.store(false, std::memory_order_relaxed);
    }
  };
  std::vector<std::thread> pool;
  for (unsigned w = 1; w < workers; ++w) pool.emplace_back(loop);
  loop();
  for (auto& t : pool) t.join();
  return ok.load();
}

static bool rejected(emu::Gb10ApproxFtz& t, const unsigned char* p, size_t size) {
  U out = 42;
  return !t.load(p, size) && !t.lookup(0, 0, out) && out == 42;
}

static bool check_steps(const emu::ApproxFtzCapture& raw, const unsigned char* steps) {
  return parallel_all(4, [&](unsigned j) {
    U prev = 0;
    for (U i = 0; i < n; ++i) {
      U v;
      if (!raw.lookup((127 + (j == 3)) * n + i, j == 3 ? 2 : j, v)) return false;
      const U delta = !i ? 0 : j ? prev - v : v - prev;
      if (delta != ((steps[(j*n+i)/4] >> (2*(i%4))) & 3u)) return false;
      prev = v;
    }
    return true;
  });
}

// Exercise every interpolation segment and both reciprocal square root
// exponent parities. Also probe interval boundaries for every sign/exponent.
// The separate compare.cpp sweep covers the remaining combinations.
template<unsigned op>
static bool arithmetic(const emu::Gb10ApproxFtz& table) {
  return parallel_all(512, [&](unsigned bin) {
    const bool whole = bin == 127 || (op == 2 && bin == 128);
    const U count = whole ? n : 4096;
    for (U i = 0; i < count; ++i) {
      // Both sides of the spacing grid, including zero and the last fraction.
      const U f = whole ? i : (i / 2) * 4096 + (i % 2 ? 4095 : 0);
      const U w = bin * n + f;
      U expected;
      if (!table.lookup(w, op, expected)) return false;
      const float x = emu::bits<float>(w);
      const U actual = emu::bits<U>(op == 0 ? emu::ex2_approx_ftz(x)
                                  : op == 1 ? emu::rcp_approx_ftz(x) : emu::rsqrt_approx_ftz(x));
      if (actual != expected) {
        std::fprintf(stderr, "op %u input %08x emulated %08x expected %08x\n", op, w, actual, expected);
        return false;
      }
    }
    return true;
  });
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
  if (!arithmetic<0>(t) || !arithmetic<1>(t) || !arithmetic<2>(t)) return 14;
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
  std::vector<unsigned long long> digests(512 * 3);
  for (unsigned bin = 0; bin < 512; ++bin) {
    if (std::fscanf(f, "%llx %llx %llx", &digests[bin*3], &digests[bin*3+1], &digests[bin*3+2]) != 3) return 10;
  }
  if (!parallel_all(512, [&](unsigned bin) {
    const unsigned long long e = digests[bin*3], r = digests[bin*3+1], s = digests[bin*3+2];
    if (!column<0>(t, raw, bin, e) || !column<1>(t, raw, bin, r) ||
        !column<2>(t, raw, bin, s)) return false;
    return true;
  })) return 11;
  char extra;
  if (std::fscanf(f, " %c", &extra) != EOF || std::ferror(f) || std::fclose(f)) return 12;
  if (raw && munmap(mapped, st.st_size)) return 13;
  std::printf("3 x 4294967296 encodings, 1536 GB10 column digests%s, 6 bad loads refused\n",
              raw ? " and all raw words matched" : " matched");
}
