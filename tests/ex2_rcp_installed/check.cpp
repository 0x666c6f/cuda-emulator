#include "approx_capture.h"
#include "approx_ftz.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
using Word = uint32_t;
constexpr Word mantissas = 1u << 23;
constexpr size_t capture_size = 2315280384;

bool dense(Word bin) {
  // Dense positive bins include two bases, the minimum normal, the RCP
  // underflow boundary, and the EX2 transition at exponent 134.
  switch (bin) {
    case 1: case 126: case 127: case 128: case 133: case 134: case 252: case 253:
      return true;
    default: return false;
  }
}
}

int main(int argc, char** argv) {
  const bool fault = argc == 3 && std::strcmp(argv[2], "--wrong-zero-sign") == 0;
  if (argc != 2 && !fault) return 2;
  const int fd = open(argv[1], O_RDONLY);
  struct stat st{};
  if (fd < 0 || fstat(fd, &st) || st.st_size != capture_size) return 3;
  const void* mapping = mmap(nullptr, capture_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (mapping == MAP_FAILED) return 4;
  emu::ApproxFtzCapture capture;
  if (!capture.load(static_cast<const unsigned char*>(mapping), capture_size)) return 5;

  std::set<Word> boundaries{0, 1, mantissas - 2, mantissas - 1, 0x3fffff, 0x400000, 0x400001};
  for (int segment = 0; segment < 64; ++segment) {
    for (int delta : {-2, -1, 0, 1, 2, 65536}) {
      const int fraction = (segment << 17) + delta;
      if (fraction >= 0 && fraction < static_cast<int>(mantissas))
        boundaries.insert(static_cast<Word>(fraction));
    }
  }

  uint64_t compared = 0, ex2_errors = 0, rcp_errors = 0;
  const auto compare = [&](Word input) {
    Word expected_ex2, expected_rcp;
    if (!capture.lookup(input, 0, expected_ex2) || !capture.lookup(input, 1, expected_rcp))
      return false;
    const float x = emu::bits<float>(input);
    const Word ex2 = emu::bits<Word>(emu::ex2_approx_ftz(x));
    Word rcp = emu::bits<Word>(emu::rcp_approx_ftz(x));
    if (fault && input == 0x80000000u) rcp ^= 0x80000000u;
    if (ex2 != expected_ex2 && ex2_errors++ == 0)
      std::printf("EX2 first mismatch %08x: got %08x, GB10 %08x\n", input, ex2, expected_ex2);
    if (rcp != expected_rcp && rcp_errors++ == 0)
      std::printf("RCP first mismatch %08x: got %08x, GB10 %08x\n", input, rcp, expected_rcp);
    ++compared;
    return true;
  };

  for (Word bin = 0; bin < 512; ++bin) {
    const Word base = bin << 23;
    if (dense(bin)) {
      for (Word fraction = 0; fraction < mantissas; ++fraction)
        if (!compare(base + fraction)) return 6;
    } else {
      for (Word fraction : boundaries)
        if (!compare(base + fraction)) return 6;
    }
  }

  if (munmap(const_cast<void*>(mapping), capture_size)) return 7;
  if (compared != 8ull * mantissas + 504ull * 384) return 8;
  std::printf("%llu words per route: EX2 %llu mismatches, RCP %llu mismatches\n",
              static_cast<unsigned long long>(compared),
              static_cast<unsigned long long>(ex2_errors),
              static_cast<unsigned long long>(rcp_errors));
  return ex2_errors || rcp_errors;
}
