// SPDX-License-Identifier: Apache-2.0
#include <fcntl.h>
#include <new>
#include <sys/mman.h>
#include <unistd.h>

#include "trace.h"
#include "cuda_emu.h" // adapters/sparkplug

void batch_region();
bool spk_linear_batch_takes(const SpkLinearArgs*);

int main(int argc, char** argv) {
  using namespace k03_probe;
  static_assert(sizeof(Tape::parts) == SPK_LINEAR_PARTS_BYTES);
  if (argc != 2) return 2;
  const int fd = open(argv[1], O_RDWR);
  if (fd < 0 || lseek(fd, 0, SEEK_END) != sizeof(Tape)) return 3;
  void* memory = mmap(nullptr, sizeof(Tape), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (memory == MAP_FAILED) return 4;
  tape = ::new (memory) Tape;
  SpkLinearArgs a{};
  a.w.dev = tape->weights;
  a.w.bytes = sizeof(tape->weights);
  a.w.format = SPK_FMT_INT4G32_T16;
  a.w.n = 64;
  a.w.k = 6144;
  a.w.stride_bytes = sizeof(tape->weights) / 4;
  a.x = tape->x;
  a.y = tape->y;
  a.rows = 4;
  a.epilogue = SPK_EPI_F32;
  a.row_sel = SPK_ROWS_ALL;
  if (!spk_linear_batch_takes(&a)) return 5;
  SpkRt* rt = emu::runtime(48);
  rt->linear_parts[0] = tape->parts;
  emu::B.rng = 0x9E3779B97F4A7C15ULL;
  emu::weights(a.w.dev, a.w.bytes);
  batch_region();
  if (spk_k_linear_decode(rt, &a) != SPK_OK) return 6;
  return munmap(memory, sizeof(Tape)) != 0;
}
