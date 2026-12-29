// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <stdio.h>
#include <stdlib.h>

namespace cg = cooperative_groups;
namespace invoke_test {
constexpr unsigned block_size = 64, dense_blocks = 12;
enum Fault { none, duplicate_one, duplicate_broadcast, flip_bit };

struct Packet { unsigned word[8]; };
struct Record {
  unsigned rank, size;
  unsigned one_count, one_tag;
  unsigned float_count, float_tag, float_received;
  unsigned packet_count;
  Packet sent, received;
};
static_assert(sizeof(Record) == 24 * sizeof(unsigned));

// Every callable records its own execution, using only the calling lane's slot.
struct Mark {
  __device__ void operator()(unsigned& calls, unsigned& tag, unsigned id) && {
    ++calls;
    tag = id ^ 0x5a5a1234u;
  }
};

struct MakePacket {
  __device__ Packet operator()(Record& r, unsigned id) & {
    ++r.packet_count;
    const unsigned key = id * 0x9e3779b9u;
    r.sent = Packet{{id, key, ~key, 0x80000000u, 1u, 0xff800000u, 0xffc00000u | id, key ^ 0xa5a5a5a5u}};
    return r.sent;
  }
};

template <class G>
__device__ void exercise(const G& group, Record& r, Fault fault) {
  const unsigned id = 1 + blockIdx.x * block_size + threadIdx.x;
  r.rank = group.thread_rank();
  r.size = group.size();
  cg::invoke_one(group, Mark{}, r.one_count, r.one_tag, id);
  if (fault == duplicate_one)
    cg::invoke_one(group, Mark{}, r.one_count, r.one_tag, id);

  auto make_float = [&]() {
    ++r.float_count;
    r.float_tag = 0x7fc00000u | id;
    return __uint_as_float(r.float_tag);
  };
  r.float_received = __float_as_uint(cg::invoke_one_broadcast(group, make_float));
  if (fault == duplicate_broadcast)
    (void)cg::invoke_one_broadcast(group, make_float);
  if (fault == flip_bit && r.rank == 1) r.float_received ^= 1u;

  MakePacket make;
  r.received = cg::invoke_one_broadcast(group, make, r, id);
}

template <unsigned Width>
__device__ void dense(Record& r) {
  auto tile = cg::tiled_partition<Width>(cg::this_thread_block());
  if (blockIdx.x < 6)
    exercise(tile, r, none);
  else
    exercise(cg::thread_block_tile<Width>(tile), r, none);
}

__global__ void sweep(Record* records, const unsigned* active, Fault fault) {
  const unsigned b = blockIdx.x, t = threadIdx.x;
  Record& r = records[block_size * b + t];
  if (b < dense_blocks) {
    switch (b % 6) {
      case 0: dense<1>(r); break;
      case 1: dense<2>(r); break;
      case 2: dense<4>(r); break;
      case 3: dense<8>(r); break;
      case 4: dense<16>(r); break;
      case 5: dense<32>(r); break;
    }
  } else {
    const unsigned i = (b - dense_blocks) * 2 + t / 32;
    if (active[i] & (1u << (t % 32)))
      exercise(cg::coalesced_threads(), r, i == 0 ? fault : none);
  }
}
}  // namespace invoke_test

#ifdef __CUDACC__
static void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(status));
    exit(1);
  }
}
#define CHECK(call) check_cuda((call), #call)
#endif

int main(int argc, char** argv) {
  using namespace invoke_test;
  constexpr unsigned masks = 192, blocks = dense_blocks + masks / 2;
  if (argc != 2 || argv[1][0] < '0' || argv[1][0] > '3' || argv[1][1]) return 2;
  static Record records[block_size * blocks]{};
  unsigned active[masks];
  if (fread(active, sizeof active, 1, stdin) != 1 || getc(stdin) != EOF || ferror(stdin)) return 3;
  const auto fault = static_cast<Fault>(atoi(argv[1]));
#ifdef __CUDACC__
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop, 0));
  fprintf(stderr, "%s sm_%d%d, %u blocks, %u threads per block\n", prop.name, prop.major, prop.minor,
          blocks, block_size);
  if (prop.major != 12 || prop.minor != 1 || fault != none) return 4;
  Record* device_records;
  unsigned* device_masks;
  CHECK(cudaMalloc(&device_records, sizeof records));
  CHECK(cudaMalloc(&device_masks, sizeof active));
  CHECK(cudaMemset(device_records, 0, sizeof records));
  CHECK(cudaMemcpy(device_masks, active, sizeof active, cudaMemcpyHostToDevice));
  sweep<<<blocks, block_size>>>(device_records, device_masks, fault);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(records, device_records, sizeof records, cudaMemcpyDeviceToHost));
  CHECK(cudaFree(device_masks));
  CHECK(cudaFree(device_records));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, block_size, 0, [&] { sweep(records, active, fault); });
#endif
  return fwrite(records, sizeof records, 1, stdout) == 1 && !fflush(stdout) ? 0 : 1;
}
