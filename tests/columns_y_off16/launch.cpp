/* Standalone CPU fixture for columns::a_pass_with_y_off_a_16_byte_boundary_has_its_bits_too.
 * Uses only public API 1 headers from emu/ and standard Linux/C++17 facilities. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include <vector>

#include "api.h"
#include "cuda_builtins.h"
#include "cuda_fp16.h"

namespace {

constexpr uint32_t kExperts = 12u;
constexpr uint32_t kTopK = 10u;
constexpr uint32_t kMid = 256u;
constexpr uint32_t kLat = 32u;
constexpr uint32_t kTile = 16u;
constexpr uint32_t kSubsW1 = kMid / 16u;     /* 16 tiles of 16 rows */
constexpr uint32_t kSubsW2 = kLat / kTile;   /* 2 tiles of 16 rows */
constexpr uint32_t kGroups2 = kMid / 32u;    /* 8 groups of 32 columns */
constexpr uint32_t kW1Codes = kMid * kLat / 2u;     /* 4096 */
constexpr uint32_t kW1Scales = kMid;                /* 256 */
constexpr uint32_t kW2Codes = kLat * kMid / 2u;     /* 4096 */
constexpr uint32_t kW2Scales = kLat * kGroups2;     /* 256 */
constexpr uint32_t kW2Bytes = kW2Codes + kW2Scales; /* 4352 */
constexpr uint32_t kStride = kW1Codes + kW1Scales + kW2Bytes; /* 8704 */
constexpr size_t kRecordsBytes = static_cast<size_t>(kExperts) * kStride; /* 104448 */

/* Compressed W2 scale plane per 16-row tile (128 bytes). */
constexpr uint32_t kPart = kTile * kGroups2;         /* 128 */
constexpr uint32_t kDeltas = kGroups2 * kTile / 4u;  /* 32 */
constexpr uint32_t kBaseAt = kDeltas;                /* 32 */
constexpr uint32_t kFarNoAt = kBaseAt + kTile;       /* 48 */
constexpr uint32_t kMarkAt = kFarNoAt + kTile;       /* 64 */
constexpr uint32_t kFarAt = kMarkAt + kGroups2;      /* 72 */
constexpr uint32_t kFarRows = (kPart - kFarAt) / kGroups2; /* 7 */
constexpr uint32_t kFar = 255u;
constexpr uint32_t kSpan = 3u;
constexpr uint32_t kCrowded = 2u;
static_assert(kPart == 128u && kFarRows == 7u && kCrowded <= kFarRows, "compressed W2 scale plane layout");

constexpr uint32_t kDraftRows = 32u;
constexpr uint32_t kPassRows = 600u;
constexpr uint32_t kPack = 16u;
constexpr uint32_t kAbsent = 0x7FC5A17Eu;
constexpr size_t kGuard = 128u;

enum { O_LINE = 0, O_TILE = 1 };
constexpr uint32_t SPK_OK = 0u;
constexpr uint32_t SPK_E_UNSUPPORTED = 2u;
constexpr uint32_t AUX_NONE = 0u;
constexpr uint32_t AUX_COLUMNS = 1u;
constexpr uint32_t AUX_CROWDED = 2u;

alignas(128) thread_local uint8_t shared_buf[65536];

struct Protected {
  size_t payload_bytes;
  size_t total_bytes;
  size_t map_bytes;
  uint8_t* base;
  uint8_t* data;

  explicit Protected(size_t bytes) : payload_bytes(bytes), total_bytes(bytes + 2u * kGuard) {
    const long ps = sysconf(_SC_PAGESIZE);
    const size_t page = ps > 0 ? static_cast<size_t>(ps) : 4096u;
    map_bytes = (total_bytes + page - 1u) / page * page;
    base = static_cast<uint8_t*>(mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (base == MAP_FAILED) emu::stop("mmap failed");
    data = base + kGuard;
    if ((reinterpret_cast<uintptr_t>(data) & 127u) != 0u) emu::stop("Protected data not 128-byte aligned");
    memset(base, 0xd3, kGuard);
    memset(data + payload_bytes, 0xc7, kGuard);
  }
  Protected(const Protected&) = delete;
  Protected& operator=(const Protected&) = delete;
  ~Protected() { munmap(base, map_bytes); }

  void seal_readonly() const {
    if (mprotect(base, map_bytes, PROT_READ) != 0) emu::stop("mprotect PROT_READ failed");
  }
};

struct GuardedOut {
  std::vector<uint8_t> raw;
  explicit GuardedOut(size_t inner_bytes, uint8_t fill) : raw(inner_bytes + 2u * kGuard + 128u, fill) {}
  uint8_t* aligned_base() {
    uintptr_t p = reinterpret_cast<uintptr_t>(raw.data());
    uintptr_t aligned = (p + 127u) & ~uintptr_t(127u);
    return reinterpret_cast<uint8_t*>(aligned);
  }
  const uint8_t* aligned_base() const {
    uintptr_t p = reinterpret_cast<uintptr_t>(raw.data());
    uintptr_t aligned = (p + 127u) & ~uintptr_t(127u);
    return reinterpret_cast<const uint8_t*>(aligned);
  }
};

struct GroupsView {
  uint32_t n_groups;
  const uint32_t* expert;
  const uint32_t* offset;
  const uint32_t* count;
  uint32_t total_entries;
  const uint32_t* token;
  const uint32_t* slot;
  const uint32_t* weight_bits;
};

GroupsView parse_groups(const uint8_t* buf, uint32_t rows) {
  const uint32_t* w = reinterpret_cast<const uint32_t*>(buf);
  const uint32_t cap = rows * kTopK;
  GroupsView g{};
  g.n_groups = min(w[0], kExperts);
  g.expert = w + 1u;
  g.offset = w + 13u;
  g.count = w + 25u;
  g.total_entries = min(w[37], cap);
  g.token = w + 40u;
  g.slot = w + 40u + cap;
  g.weight_bits = w + 40u + 2u * cap;
  return g;
}

/* Blocks execute serially in emu::run_grid; thread 0 advances the persistent stage queue. */
__device__ __forceinline__ uint32_t fetch_item(uint32_t* q) {
  const uint32_t old = *q;
  *q = old + 1u;
  return old;
}

__device__ __forceinline__ uint32_t e2m1_pair(uint32_t byte) {
  const uint32_t mag = __byte_perm(0x3E3C3800u, 0x46444240u, ((byte & 7u) << 4) | ((byte & 0x70u) << 8));
  return mag | ((byte & 8u) << 12) | ((byte & 0x80u) << 24);
}

__device__ __forceinline__ float e8m0_value(uint32_t e) {
  return e == 255u ? __uint_as_float(0x7FC00000u) : __uint_as_float(e ? (e << 23) : 0x00400000u);
}

__device__ __forceinline__ uint16_t f32_to_f16_rne(float v) { return __half_as_ushort(__float2half_rn(v)); }
__device__ __forceinline__ float bf16_to_f32_dev(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
  const uint32_t b = __float_as_uint(x);
  if ((b & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((b >> 16) | 0x0040u);
  const uint32_t lsb = (b >> 16) & 1u;
  return static_cast<uint16_t>((b + 0x7FFFu + lsb) >> 16);
}

/* Load-time W2 scale classifier and column/scale packer on the emulator (1 warp = 32 lanes per 16-row tile). */
template <bool WRITE>
__global__ void k_columns_reorder(const uint8_t* records, uint8_t* image, uint32_t* probe) {
  const uint32_t lane = threadIdx.x;
  const uint32_t expert = blockIdx.x / kSubsW2;
  const uint32_t tile = blockIdx.x % kSubsW2;
  const uint8_t* w2 = records + static_cast<size_t>(expert) * kStride + kW1Codes + kW1Scales;
  const uint8_t* exp_row = w2 + kW2Codes + (tile * kTile + (lane < kTile ? lane : 0u)) * kGroups2;

  uint8_t ex[kGroups2] = {};
  uint32_t lo = 255u, hi = 0u;
  if (lane < kTile) {
    for (uint32_t g = 0; g < kGroups2; ++g) {
      const uint32_t v = __ldg(exp_row + g);
      ex[g] = static_cast<uint8_t>(v);
      lo = min(lo, v);
      hi = max(hi, v);
    }
  }
  const bool far = (lane < kTile) && (hi - lo > kSpan);
  const uint32_t far_mask = __ballot_sync(0xFFFFFFFFu, far);
  const uint32_t all = static_cast<uint32_t>(__popc(far_mask));
  const uint32_t place = static_cast<uint32_t>(__popc(far_mask & ((1u << lane) - 1u)));

  if constexpr (!WRITE) {
    (void)image;
    const bool inv = (lane < kTile) && (lo == 0u || hi == 255u);
    const uint32_t inv_mask = __ballot_sync(0xFFFFFFFFu, inv);
    if (lane == 0u) {
      probe[0] += all;
      probe[1] += (all > kCrowded) ? 1u : 0u;
      probe[2] += static_cast<uint32_t>(__popc(inv_mask));
    }
    return;
  }

  (void)probe;
  /* Transpose W2 E2M1 codes from [32 rows][128 bytes] into [256 cols][16 bytes] for this 16-row tile. */
  uint8_t* img_w2 = image + static_cast<size_t>(expert) * kW2Bytes;
  for (uint32_t col = lane; col < kMid; col += 32u) {
    uint8_t packed[8] = {};
    for (uint32_t r = 0; r < kTile; ++r) {
      const uint32_t row = tile * kTile + r;
      const uint8_t byte = __ldg(w2 + row * (kMid / 2u) + col / 2u);
      const uint8_t nib = (byte >> (4u * (col & 1u))) & 0xFu;
      packed[r >> 1] |= static_cast<uint8_t>(nib << (4u * (r & 1u)));
    }
    memcpy(img_w2 + col * (kLat / 2u) + tile * 8u, packed, 8u);
  }

  /* Pack W2 scales for this 16-row tile into the 128-byte part. */
  uint8_t* plane = img_w2 + kW2Codes + tile * kPart;
  uint8_t* sm_deltas = shared_buf; /* 16 * 8 = 128 bytes */
  if (all > kCrowded) {
    if (lane < kTile) {
      for (uint32_t g = 0; g < kGroups2; ++g) plane[lane * kGroups2 + g] = ex[g];
    }
    return;
  }
  if (lane < kTile) {
    plane[kBaseAt + lane] = static_cast<uint8_t>(far ? kFar : lo);
    plane[kFarNoAt + lane] = static_cast<uint8_t>(far ? place : 0u);
    if (lane < kGroups2) plane[kMarkAt + lane] = static_cast<uint8_t>(kFar);
    if (far) {
      for (uint32_t g = 0; g < kGroups2; ++g) plane[kFarAt + place * kGroups2 + g] = ex[g];
    }
    if (lane >= all && lane < kFarRows) {
      for (uint32_t g = 0; g < kGroups2; ++g) plane[kFarAt + lane * kGroups2 + g] = 0u;
    }
    for (uint32_t g = 0; g < kGroups2; ++g) {
      sm_deltas[lane * kGroups2 + g] = static_cast<uint8_t>(far ? 0u : (ex[g] - lo));
    }
  }
  __syncwarp();
  if (lane < kGroups2) {
    uint32_t word = 0u;
    for (uint32_t r = 0; r < kTile; ++r) {
      word |= static_cast<uint32_t>(sm_deltas[r * kGroups2 + lane] & 3u) << (2u * r);
    }
    memcpy(plane + lane * 4u, &word, 4u);
  }
}

struct StageParams {
  const uint8_t* records;
  const uint16_t* a;
  GroupsView groups;
  uint16_t* h;
  float* y;
  uint32_t rows;
  uint32_t* next;
  uint32_t* other;
  bool wrong_order_700;
  bool dirty_queue_700;
  bool mask_y_align16;
  bool drop_last_col;
};

__device__ __forceinline__ uint32_t group_of_item(const uint32_t* pre_items, uint32_t n_groups, uint32_t item) {
  uint32_t lo = 0u, hi = n_groups;
  while (hi - lo > 1u) {
    const uint32_t mid = (lo + hi) >> 1;
    if (pre_items[mid] <= item) lo = mid;
    else hi = mid;
  }
  return lo;
}

/* W1 stage: h = clamp(W1 * a, 0, 16)^2 * 0.25 in FP16, plus sentinel kAbsent stamp on every slot of y. */
template <bool QUEUED>
__global__ void k_w1_mxfp4(StageParams p) {
  const uint32_t lane = threadIdx.x;
  const uint32_t r_lo = lane >> 2, tq = lane & 3u;
  uint32_t* sm = reinterpret_cast<uint32_t*>(shared_buf); /* pre_items[13] | take[1] */
  uint32_t* pre_items = sm;
  uint32_t* take = sm + 16u;

  if (lane == 0u) {
    uint32_t items = 0u;
    for (uint32_t gi = 0; gi < p.groups.n_groups; ++gi) {
      pre_items[gi] = items;
      items += ((p.groups.count[gi] + 7u) / 8u) * kSubsW1;
    }
    pre_items[p.groups.n_groups] = items;
    if constexpr (QUEUED) {
      if (blockIdx.x == 0u) *p.other = 0u;
      take[0] = fetch_item(p.next);
    } else {
      take[0] = blockIdx.x;
    }
  }
  if (blockIdx.x == 0u) {
    const uint32_t absent_bits = kAbsent;
    for (uint32_t s = lane; s < p.rows * kTopK; s += 32u) {
      memcpy(&p.y[static_cast<size_t>(s) * kLat], &absent_bits, sizeof absent_bits);
    }
  }
  __syncthreads();

  const uint32_t total = pre_items[p.groups.n_groups];
  for (uint32_t item = take[0]; item < total;) {
    const uint32_t gi = group_of_item(pre_items, p.groups.n_groups, item);
    const uint32_t local = item - pre_items[gi];
    const uint32_t chunk = local / kSubsW1;
    const uint32_t sub = local % kSubsW1;
    const uint32_t ent0 = p.groups.offset[gi] + chunk * 8u;
    const uint32_t cnt = min(8u, p.groups.offset[gi] + p.groups.count[gi] - ent0);
    const uint32_t expert = p.groups.expert[gi];
    const uint8_t* rec = p.records + static_cast<size_t>(expert) * kStride;
    const uint32_t row0 = sub * 16u + r_lo;
    const uint32_t row1 = row0 + 8u;

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t cb = 0; cb < 2u; ++cb) {
      const uint32_t col_lo = cb * 16u + 2u * tq;
      const uint32_t col_hi = col_lo + 8u;
      uint32_t a_frag[4];
      a_frag[0] = e2m1_pair(__ldg(rec + row0 * 16u + col_lo / 2u));
      a_frag[1] = e2m1_pair(__ldg(rec + row1 * 16u + col_lo / 2u));
      a_frag[2] = e2m1_pair(__ldg(rec + row0 * 16u + col_hi / 2u));
      a_frag[3] = e2m1_pair(__ldg(rec + row1 * 16u + col_hi / 2u));

      uint32_t b_frag[2] = {0u, 0u};
      if (r_lo < cnt) {
        const uint32_t tok = p.groups.token[ent0 + r_lo];
        if (tok < p.rows) {
          const uint16_t* a_row = p.a + static_cast<size_t>(tok) * kLat;
          memcpy(&b_frag[0], a_row + col_lo, 4u);
          memcpy(&b_frag[1], a_row + col_hi, 4u);
        }
      }
      emu::mma_fp16(c, a_frag, b_frag);
    }

    const float s_lo = e8m0_value(__ldg(rec + kW1Codes + row0));
    const float s_hi = e8m0_value(__ldg(rec + kW1Codes + row1));
    for (uint32_t z = 0; z < 2u; ++z) {
      const uint32_t m = 2u * tq + z;
      if (m < cnt) {
        const uint32_t tok = p.groups.token[ent0 + m];
        const uint32_t sl = p.groups.slot[ent0 + m];
        if (tok < p.rows && sl < kTopK) {
          const size_t base_h = static_cast<size_t>(tok * kTopK + sl) * kMid;
          const float v0 = __fmul_rn(s_lo, c[z]);
          const float u0 = v0 > 0.0f ? (v0 < 16.0f ? v0 : 16.0f) : 0.0f;
          p.h[base_h + row0] = f32_to_f16_rne(__fmul_rn(__fmul_rn(u0, u0), 0.25f));

          const float v1 = __fmul_rn(s_hi, c[2u + z]);
          const float u1 = v1 > 0.0f ? (v1 < 16.0f ? v1 : 16.0f) : 0.0f;
          p.h[base_h + row1] = f32_to_f16_rne(__fmul_rn(__fmul_rn(u1, u1), 0.25f));
        }
      }
    }

    __syncthreads();
    if (lane == 0u) {
      if constexpr (QUEUED) take[0] = fetch_item(p.next);
      else take[0] = item + gridDim.x;
    }
    __syncthreads();
    item = take[0];
  }
}

/* Reference W2 by row on the emulator: O_LINE (1 route/item, scalar y), O_TILE unqueued (8 routes/item, scalar y),
 * and O_TILE prefill GEMM (8 routes/item, cp.async staging + 16-byte aligned float4* y store). */
template <int ORD, bool QUEUED, bool GEMM_STORE16>
__global__ void k_w2_row(StageParams p) {
  const uint32_t lane = threadIdx.x;
  const uint32_t r_lo = lane >> 2, tq = lane & 3u;
  /* Shared memory layout (16-byte aligned regions inside shared_buf, smem = 8192):
   *   [0 .. 2048):    staged tile codes [16 rows][128 bytes] (when GEMM_STORE16)
   *   [2048 .. 6144): staged route h [8 routes][512 bytes] (when GEMM_STORE16)
   *   [6144 .. 6656): float red[8 routes][16 outputs]
   *   [6656 .. 6784): pre_items[16] + take[4] */
  uint8_t* sm_codes = shared_buf;
  uint16_t* sm_h = reinterpret_cast<uint16_t*>(shared_buf + 2048u);
  float* sm_red = reinterpret_cast<float*>(shared_buf + 6144u);
  uint32_t* pre_items = reinterpret_cast<uint32_t*>(shared_buf + 6656u);
  uint32_t* take = pre_items + 16u;
  (void)sm_codes;
  (void)sm_h;

  if (lane == 0u) {
    if constexpr (ORD == O_LINE) {
      pre_items[0] = p.groups.total_entries * kSubsW2;
    } else {
      uint32_t items = 0u;
      for (uint32_t gi = 0; gi < p.groups.n_groups; ++gi) {
        pre_items[gi] = items;
        items += ((p.groups.count[gi] + 7u) / 8u) * kSubsW2;
      }
      pre_items[p.groups.n_groups] = items;
    }
    if constexpr (QUEUED) {
      if (blockIdx.x == 0u) *p.other = 0u;
      take[0] = fetch_item(p.next);
    } else {
      take[0] = blockIdx.x;
    }
  }
  __syncthreads();

  const uint32_t total = (ORD == O_LINE) ? pre_items[0] : pre_items[p.groups.n_groups];
  for (uint32_t item = take[0]; item < total;) {
    uint32_t ent0 = 0u, cnt = 1u, tile = 0u, expert = 0u;
    if constexpr (ORD == O_LINE) {
      ent0 = item / kSubsW2;
      tile = item % kSubsW2;
      uint32_t gi = 0u;
      while (gi + 1u < p.groups.n_groups && p.groups.offset[gi + 1u] <= ent0) ++gi;
      expert = p.groups.expert[gi];
    } else {
      const uint32_t gi = group_of_item(pre_items, p.groups.n_groups, item);
      const uint32_t local = item - pre_items[gi];
      const uint32_t chunk = local / kSubsW2;
      tile = local % kSubsW2;
      ent0 = p.groups.offset[gi] + chunk * 8u;
      cnt = min(8u, p.groups.offset[gi] + p.groups.count[gi] - ent0);
      expert = p.groups.expert[gi];
    }

    const uint8_t* rec = p.records + static_cast<size_t>(expert) * kStride;
    const uint8_t* w2_codes = rec + kW1Codes + kW1Scales;
    const uint8_t* w2_scales = w2_codes + kW2Codes;
    const uint32_t row0 = tile * kTile + r_lo;
    const uint32_t row1 = row0 + 8u;

    if constexpr (GEMM_STORE16) {
      for (uint32_t idx = lane; idx < (kTile * (kMid / 2u)) / 16u; idx += 32u) {
        emu::copy_async(sm_codes + idx * 16u, w2_codes + tile * kTile * (kMid / 2u) + idx * 16u, 16u);
      }
      for (uint32_t m = 0; m < 8u; ++m) {
        if (m < cnt) {
          const uint32_t sl_idx = p.groups.token[ent0 + m] * kTopK + p.groups.slot[ent0 + m];
          const uint8_t* src_h = reinterpret_cast<const uint8_t*>(p.h + static_cast<size_t>(sl_idx) * kMid);
          uint8_t* dst_h = reinterpret_cast<uint8_t*>(sm_h + m * kMid);
          emu::copy_async(dst_h + lane * 16u, src_h + lane * 16u, 16u);
        }
      }
      emu::copies_commit();
      emu::copies_wait<0>();
      __syncthreads();
    }

    float gs[8][4] = {};
    for (uint32_t g = 0; g < kGroups2; ++g) {
      float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (uint32_t cb = 0; cb < 2u; ++cb) {
        const uint32_t col_lo = g * 32u + cb * 16u + 2u * tq;
        const uint32_t col_hi = col_lo + 8u;
        uint32_t a_frag[4];
        if constexpr (GEMM_STORE16) {
          a_frag[0] = e2m1_pair(sm_codes[r_lo * 128u + col_lo / 2u]);
          a_frag[1] = e2m1_pair(sm_codes[(r_lo + 8u) * 128u + col_lo / 2u]);
          a_frag[2] = e2m1_pair(sm_codes[r_lo * 128u + col_hi / 2u]);
          a_frag[3] = e2m1_pair(sm_codes[(r_lo + 8u) * 128u + col_hi / 2u]);
        } else {
          a_frag[0] = e2m1_pair(__ldg(w2_codes + row0 * 128u + col_lo / 2u));
          a_frag[1] = e2m1_pair(__ldg(w2_codes + row1 * 128u + col_lo / 2u));
          a_frag[2] = e2m1_pair(__ldg(w2_codes + row0 * 128u + col_hi / 2u));
          a_frag[3] = e2m1_pair(__ldg(w2_codes + row1 * 128u + col_hi / 2u));
        }
        uint32_t b_frag[2] = {0u, 0u};
        if (r_lo < cnt) {
          if constexpr (GEMM_STORE16) {
            const uint16_t* hr = sm_h + r_lo * kMid;
            memcpy(&b_frag[0], hr + col_lo, 4u);
            memcpy(&b_frag[1], hr + col_hi, 4u);
          } else {
            const uint32_t sl_idx = p.groups.token[ent0 + r_lo] * kTopK + p.groups.slot[ent0 + r_lo];
            const uint16_t* hr = p.h + static_cast<size_t>(sl_idx) * kMid;
            memcpy(&b_frag[0], hr + col_lo, 4u);
            memcpy(&b_frag[1], hr + col_hi, 4u);
          }
        }
        emu::mma_fp16(c, a_frag, b_frag);
      }
      const float s_lo = e8m0_value(__ldg(w2_scales + row0 * kGroups2 + g));
      const float s_hi = e8m0_value(__ldg(w2_scales + row1 * kGroups2 + g));
      gs[g][0] = __fmul_rn(s_lo, c[0]);
      gs[g][1] = __fmul_rn(s_lo, c[1]);
      gs[g][2] = __fmul_rn(s_hi, c[2]);
      gs[g][3] = __fmul_rn(s_hi, c[3]);
    }

    for (uint32_t comp = 0; comp < 4u; ++comp) {
      const uint32_t m = 2u * tq + (comp & 1u);
      const uint32_t out_r = (comp < 2u) ? r_lo : (r_lo + 8u);
      float v = 0.0f;
      if constexpr (ORD == O_LINE) {
        v = __fadd_rn(__fadd_rn(__fadd_rn(gs[0][comp], gs[1][comp]), __fadd_rn(gs[4][comp], gs[5][comp])),
                      __fadd_rn(__fadd_rn(gs[2][comp], gs[3][comp]), __fadd_rn(gs[6][comp], gs[7][comp])));
      } else {
        const float t0 = __fadd_rn(gs[0][comp], gs[1][comp]);
        const float t1 = __fadd_rn(gs[2][comp], gs[3][comp]);
        const float t2 = __fadd_rn(gs[4][comp], gs[5][comp]);
        const float t3 = __fadd_rn(gs[6][comp], gs[7][comp]);
        v = __fadd_rn(__fadd_rn(__fadd_rn(t0, t1), t2), t3);
      }
      if (m < cnt) {
        const float wgt = __uint_as_float(p.groups.weight_bits[ent0 + m]);
        sm_red[m * kTile + out_r] = __fmul_rn(__fmul_rn(v, wgt), 4.0f);
      }
    }
    __syncwarp();

    if constexpr (GEMM_STORE16) {
      for (uint32_t idx = lane; idx < cnt * (kTile / 4u); idx += 32u) {
        const uint32_t m = idx / (kTile / 4u);
        const uint32_t o4 = idx % (kTile / 4u);
        const uint32_t sl_idx = p.groups.token[ent0 + m] * kTopK + p.groups.slot[ent0 + m];
        const float* src = sm_red + m * kTile + o4 * 4u;
        float* dst = p.y + static_cast<size_t>(sl_idx) * kLat + tile * kTile + o4 * 4u;
        if ((reinterpret_cast<uintptr_t>(dst) & 15u) != 0u) emu::stop("GEMM float4 store requires 16-byte aligned y");
        const float4 v4 = {src[0], src[1], src[2], src[3]};
        memcpy(dst, &v4, sizeof v4);
      }
    } else {
      for (uint32_t idx = lane; idx < cnt * kTile; idx += 32u) {
        const uint32_t m = idx / kTile;
        const uint32_t o = idx % kTile;
        const uint32_t sl_idx = p.groups.token[ent0 + m] * kTopK + p.groups.slot[ent0 + m];
        p.y[static_cast<size_t>(sl_idx) * kLat + tile * kTile + o] = sm_red[m * kTile + o];
      }
    }

    __syncthreads();
    if (lane == 0u) {
      if constexpr (QUEUED) take[0] = fetch_item(p.next);
      else take[0] = item + gridDim.x;
    }
    __syncthreads();
    item = take[0];
  }
}

/* Decode E8M0 scale for output `o` (0..15) and group `g` (0..7) from a compressed/crowded 128-byte tile plane. */
__device__ __forceinline__ float decode_column_scale(const uint8_t* plane, uint32_t o, uint32_t g) {
  const bool crowded = __ldg(plane + kMarkAt) != kFar;
  if (crowded) {
    return e8m0_value(__ldg(plane + o * kGroups2 + g));
  }
  const uint8_t base = __ldg(plane + kBaseAt + o);
  if (base == kFar) {
    const uint8_t place = __ldg(plane + kFarNoAt + o);
    return e8m0_value(__ldg(plane + kFarAt + place * kGroups2 + g));
  }
  const uint8_t packed_d = __ldg(plane + g * 4u + (o >> 2));
  const uint32_t delta = (packed_d >> (2u * (o & 3u))) & 3u;
  return e8m0_value(base + delta);
}

/* Load the two E2M1 nibbles of (row_in_tile, col_even) and (row_in_tile, col_odd) from column-stored W2 codes.
 * Entry encoding: bits 31..16 = h_u16, bit 15 = valid, bit 14 = route(0/1), bits 13..11 = chain(0..7), bits 7..0 = col(0..255). */
__device__ __forceinline__ uint32_t column_code_pair(
    const uint8_t* w2_c0, const uint8_t* w2_c1, uint32_t tile, uint32_t row_in_tile, uint32_t e0, uint32_t e1) {
  uint32_t nib0 = 0u, nib1 = 0u;
  if ((e0 & 0x8000u) != 0u) {
    const uint32_t col0 = e0 & 0xFFu;
    const uint8_t* base0 = ((e0 & 0x4000u) != 0u) ? w2_c1 : w2_c0;
    const uint8_t b0 = __ldg(base0 + col0 * (kLat / 2u) + tile * 8u + (row_in_tile >> 1));
    nib0 = (b0 >> (4u * (row_in_tile & 1u))) & 0xFu;
  }
  if ((e1 & 0x8000u) != 0u) {
    const uint32_t col1 = e1 & 0xFFu;
    const uint8_t* base1 = ((e1 & 0x4000u) != 0u) ? w2_c1 : w2_c0;
    const uint8_t b1 = __ldg(base1 + col1 * (kLat / 2u) + tile * 8u + (row_in_tile >> 1));
    nib1 = (b1 >> (4u * (row_in_tile & 1u))) & 0xFu;
  }
  return e2m1_pair(nib0 | (nib1 << 4));
}

/* Sparse W2 by column (`k_w2_columns`): packs active non-zero h columns into m16n8k16 MMAs and stores scalar float y
 * (safe when y is at +8 off a 16-byte boundary). */
template <int ORD>
__global__ void k_w2_columns(StageParams p) {
  constexpr uint32_t R = (ORD == O_LINE) ? 1u : 2u;
  constexpr uint32_t STEPS = (ORD == O_LINE) ? 1u : 2u;
  const uint32_t lane = threadIdx.x;
  const uint32_t q = lane >> 2, tq = lane & 3u;
  const bool use_queue = (ORD == O_LINE) || (p.next != nullptr);

  /* Shared memory inside shared_buf (smem = 2048):
   *   [0 .. 512):    uint32_t list[8 * 16] (up to 8 packs of 16 entries)
   *   [512 .. 1024): float part[8 chains][16 outputs]
   *   [1024 .. 1040): take[1] */
  uint32_t* list = reinterpret_cast<uint32_t*>(shared_buf);
  float* part = reinterpret_cast<float*>(shared_buf + 512u);
  uint32_t* take = reinterpret_cast<uint32_t*>(shared_buf + 1024u);

  if (lane == 0u) {
    if (blockIdx.x == 0u && !p.dirty_queue_700) *p.other = 0u;
    take[0] = use_queue ? fetch_item(p.next) : blockIdx.x;
  }
  __syncthreads();

  const uint32_t total = ((p.groups.total_entries + R - 1u) / R) * kSubsW2;
  for (uint32_t item = take[0]; item < total;) {
    const uint32_t ent0 = (item / kSubsW2) * R;
    const uint32_t tile = item % kSubsW2;

    uint32_t live = 0u;
    uint32_t slot[2] = {0u, 0u};
    const uint8_t* rec[2] = {p.records, p.records};
    for (uint32_t r = 0; r < R; ++r) {
      const uint32_t ent = ent0 + r;
      if (ent < p.groups.total_entries) {
        uint32_t gi = 0u;
        while (gi + 1u < p.groups.n_groups && p.groups.offset[gi + 1u] <= ent) ++gi;
        const uint32_t e = p.groups.expert[gi];
        const uint32_t tok = p.groups.token[ent];
        const uint32_t sl = p.groups.slot[ent];
        if (e < kExperts && tok < p.rows && sl < kTopK) {
          live |= (1u << r);
          slot[r] = tok * kTopK + sl;
          rec[r] = p.records + static_cast<size_t>(e) * kStride;
        }
      }
    }

    if (live != 0u) {
      const uint8_t* w2_c0 = rec[0] + kW1Codes + kW1Scales;
      const uint8_t* w2_c1 = rec[R - 1u] + kW1Codes + kW1Scales;
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

      for (uint32_t st = 0; st < STEPS; ++st) {
        const uint32_t r_q = (ORD == O_LINE) ? 0u : (q >> 2);
        const uint32_t g_q = (ORD == O_LINE) ? q : (2u * (q & 3u) + st);
        const bool route_live = ((live >> r_q) & 1u) != 0u;
        const uint16_t* h_row = p.h + static_cast<size_t>(slot[r_q]) * kMid;

        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t u = 0; u < 2u; ++u) {
          const uint32_t col_base = g_q * 32u + u * 16u + 4u * tq;
          uint16_t hv[4] = {0u, 0u, 0u, 0u};
          uint32_t mine = 0u;
          if (route_live) {
            for (uint32_t i = 0; i < 4u; ++i) {
              const uint32_t col = col_base + i;
              const uint16_t bits = (p.drop_last_col && col == 255u) ? 0u : h_row[col];
              hv[i] = bits;
              if ((bits & 0x7FFFu) != 0u) mine |= (1u << i);
            }
          }
          const uint32_t n_act = static_cast<uint32_t>(__popc(mine));
          const uint32_t d0 = __ballot_sync(0xFFFFFFFFu, (n_act & 1u) != 0u);
          const uint32_t d1 = __ballot_sync(0xFFFFFFFFu, (n_act & 2u) != 0u);
          const uint32_t d2 = __ballot_sync(0xFFFFFFFFu, (n_act & 4u) != 0u);
          auto count_lanes = [&](uint32_t mask) -> uint32_t {
            return static_cast<uint32_t>(__popc(d0 & mask)) +
                   (static_cast<uint32_t>(__popc(d1 & mask)) << 1) +
                   (static_cast<uint32_t>(__popc(d2 & mask)) << 2);
          };

          const uint32_t all_act = count_lanes(0xFFFFFFFFu);
          const uint32_t before = (1u << lane) - 1u;
          uint32_t at = count_lanes(before);
          uint32_t np = all_act ? 1u : 0u;
          if (all_act > kPack) {
            uint32_t pk = 0u, fill = 0u, place = 0u;
            for (uint32_t j = 0; j < 8u; ++j) {
              const uint32_t nj = count_lanes(15u << (4u * j));
              if (fill + nj > kPack) {
                ++pk;
                fill = 0u;
              }
              if (j == q) place = pk * kPack + fill;
              fill += nj;
            }
            at = place + count_lanes(before & (15u << (4u * q)));
            np = pk + 1u;
          }

          for (uint32_t z = lane; z < np * kPack; z += 32u) list[z] = 0u;
          __syncwarp();
          for (uint32_t i = 0; i < 4u; ++i) {
            if ((mine >> i) & 1u) {
              list[at++] = (static_cast<uint32_t>(hv[i]) << 16) | 0x8000u | (r_q << 14) | (q << 11) | (col_base + i);
            }
          }
          __syncwarp();

          for (uint32_t pk = 0; pk < np; ++pk) {
            const uint32_t* pack = list + pk * kPack;
            const uint32_t e0 = pack[2u * tq + 0u];
            const uint32_t e1 = pack[2u * tq + 1u];
            const uint32_t e2 = pack[8u + 2u * tq + 0u];
            const uint32_t e3 = pack[8u + 2u * tq + 1u];

            auto b_half = [&](uint32_t e) -> uint32_t {
              return ((e & 0x8000u) != 0u && ((e >> 11) & 7u) == q) ? (e >> 16) : 0u;
            };
            uint32_t b_frag[2];
            b_frag[0] = b_half(e0) | (b_half(e1) << 16);
            b_frag[1] = b_half(e2) | (b_half(e3) << 16);

            uint32_t a_frag[4];
            a_frag[0] = column_code_pair(w2_c0, w2_c1, tile, q, e0, e1);
            a_frag[1] = column_code_pair(w2_c0, w2_c1, tile, q + 8u, e0, e1);
            a_frag[2] = column_code_pair(w2_c0, w2_c1, tile, q, e2, e3);
            a_frag[3] = column_code_pair(w2_c0, w2_c1, tile, q + 8u, e2, e3);
            emu::mma_fp16(c, a_frag, b_frag);
          }
          __syncwarp();
        }

        for (uint32_t comp = 0; comp < 4u; ++comp) {
          const uint32_t ch = 2u * tq + (comp & 1u);
          const uint32_t out_r = (comp < 2u) ? q : (q + 8u);
          const uint32_t r_ch = (ORD == O_LINE) ? 0u : (ch >> 2);
          const uint32_t g_ch = (ORD == O_LINE) ? ch : (2u * (ch & 3u) + st);
          if ((live >> r_ch) & 1u) {
            const uint8_t* plane = rec[r_ch] + kW1Codes + kW1Scales + kW2Codes + tile * kPart;
            const float sc = decode_column_scale(plane, out_r, g_ch);
            acc[comp] = __fadd_rn(acc[comp], __fmul_rn(sc, c[comp]));
          }
        }
      }

      for (uint32_t comp = 0; comp < 4u; ++comp) {
        const uint32_t ch = 2u * tq + (comp & 1u);
        const uint32_t out_r = (comp < 2u) ? q : (q + 8u);
        part[ch * kTile + out_r] = acc[comp];
      }
      __syncwarp();

      float* y_dst = p.mask_y_align16
                         ? reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(p.y) & ~uintptr_t(15u))
                         : p.y;
      if (lane < kTile) {
        if constexpr (ORD == O_LINE) {
          const float v = __fadd_rn(__fadd_rn(__fadd_rn(part[0u * kTile + lane], part[1u * kTile + lane]),
                                              __fadd_rn(part[4u * kTile + lane], part[5u * kTile + lane])),
                                    __fadd_rn(__fadd_rn(part[2u * kTile + lane], part[3u * kTile + lane]),
                                              __fadd_rn(part[6u * kTile + lane], part[7u * kTile + lane])));
          const float wgt = __uint_as_float(p.groups.weight_bits[ent0]);
          y_dst[static_cast<size_t>(slot[0]) * kLat + tile * kTile + lane] = __fmul_rn(__fmul_rn(v, wgt), 4.0f);
        } else {
          for (uint32_t r = 0; r < 2u; ++r) {
            if ((live >> r) & 1u) {
              const float a0 = part[(4u * r + 0u) * kTile + lane];
              const float a1 = part[(4u * r + 1u) * kTile + lane];
              const float a2 = part[(4u * r + 2u) * kTile + lane];
              const float a3 = part[(4u * r + 3u) * kTile + lane];
              const float v = p.wrong_order_700
                                  ? __fadd_rn(__fadd_rn(a0, a2), __fadd_rn(a1, a3))
                                  : __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3);
              const float wgt = __uint_as_float(p.groups.weight_bits[ent0 + r]);
              y_dst[static_cast<size_t>(slot[r]) * kLat + tile * kTile + lane] = __fmul_rn(__fmul_rn(v, wgt), 4.0f);
            }
          }
        }
      }
      __syncwarp();
    }

    __syncthreads();
    if (lane == 0u) {
      take[0] = use_queue ? fetch_item(p.next) : (item + gridDim.x);
    }
    __syncthreads();
    item = take[0];
  }
}

/* Blocked W2-by-column prefill GEMM (`k_w2_columns_gemm`): taken only when !lines && queue && rows > kPassRows (600),
 * i.e. when y IS 16-byte aligned. Stages column codes and route h via cp.async and writes 16-byte float4 into y. */
__global__ void k_w2_columns_gemm(StageParams p) {
  const uint32_t lane = threadIdx.x;
  const uint32_t r_lo = lane >> 2, tq = lane & 3u;
  /* Shared memory inside shared_buf (smem = 12288):
   *   [0 .. 4096):    staged W2 column codes [256 cols][16 bytes]
   *   [4096 .. 8192): staged route h [8 routes][512 bytes]
   *   [8192 .. 8704): float sm_out[8 routes][16 outputs]
   *   [8704 .. 8832): pre_items[16] + take[4] */
  uint8_t* sm_w2 = shared_buf;
  uint16_t* sm_x = reinterpret_cast<uint16_t*>(shared_buf + 4096u);
  float* sm_out = reinterpret_cast<float*>(shared_buf + 8192u);
  uint32_t* pre_items = reinterpret_cast<uint32_t*>(shared_buf + 8704u);
  uint32_t* take = pre_items + 16u;

  if (lane == 0u) {
    uint32_t items = 0u;
    for (uint32_t gi = 0; gi < p.groups.n_groups; ++gi) {
      pre_items[gi] = items;
      items += ((p.groups.count[gi] + 7u) / 8u) * kSubsW2;
    }
    pre_items[p.groups.n_groups] = items;
    if (blockIdx.x == 0u) *p.other = 0u;
    take[0] = fetch_item(p.next);
  }
  __syncthreads();

  const uint32_t total = pre_items[p.groups.n_groups];
  for (uint32_t item = take[0]; item < total;) {
    const uint32_t gi = group_of_item(pre_items, p.groups.n_groups, item);
    const uint32_t local = item - pre_items[gi];
    const uint32_t chunk = local / kSubsW2;
    const uint32_t tile = local % kSubsW2;
    const uint32_t ent0 = p.groups.offset[gi] + chunk * 8u;
    const uint32_t cnt = min(8u, p.groups.offset[gi] + p.groups.count[gi] - ent0);
    const uint32_t expert = p.groups.expert[gi];
    const uint8_t* rec = p.records + static_cast<size_t>(expert) * kStride;
    const uint8_t* w2_col = rec + kW1Codes + kW1Scales;
    const uint8_t* plane = w2_col + kW2Codes + tile * kPart;

    for (uint32_t idx = lane; idx < kW2Codes / 16u; idx += 32u) {
      emu::copy_async(sm_w2 + idx * 16u, w2_col + idx * 16u, 16u);
    }
    for (uint32_t m = 0; m < 8u; ++m) {
      if (m < cnt) {
        const uint32_t sl_idx = p.groups.token[ent0 + m] * kTopK + p.groups.slot[ent0 + m];
        const uint8_t* src_h = reinterpret_cast<const uint8_t*>(p.h + static_cast<size_t>(sl_idx) * kMid);
        uint8_t* dst_h = reinterpret_cast<uint8_t*>(sm_x + m * kMid);
        emu::copy_async(dst_h + lane * 16u, src_h + lane * 16u, 16u);
      }
    }
    emu::copies_commit();
    emu::copies_wait<0>();
    __syncthreads();

    float gs[8][4] = {};
    for (uint32_t g = 0; g < kGroups2; ++g) {
      float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (uint32_t cb = 0; cb < 2u; ++cb) {
        const uint32_t col_lo = g * 32u + cb * 16u + 2u * tq;
        const uint32_t col_hi = col_lo + 8u;
        auto pack_col_pair = [&](uint32_t row_in_t, uint32_t c_even) -> uint32_t {
          const uint8_t b0 = sm_w2[c_even * 16u + tile * 8u + (row_in_t >> 1)];
          const uint8_t b1 = sm_w2[(c_even + 1u) * 16u + tile * 8u + (row_in_t >> 1)];
          const uint32_t n0 = (b0 >> (4u * (row_in_t & 1u))) & 0xFu;
          const uint32_t n1 = (b1 >> (4u * (row_in_t & 1u))) & 0xFu;
          return e2m1_pair(n0 | (n1 << 4));
        };
        uint32_t a_frag[4];
        a_frag[0] = pack_col_pair(r_lo, col_lo);
        a_frag[1] = pack_col_pair(r_lo + 8u, col_lo);
        a_frag[2] = pack_col_pair(r_lo, col_hi);
        a_frag[3] = pack_col_pair(r_lo + 8u, col_hi);

        uint32_t b_frag[2] = {0u, 0u};
        if (r_lo < cnt) {
          const uint16_t* hr = sm_x + r_lo * kMid;
          memcpy(&b_frag[0], hr + col_lo, 4u);
          memcpy(&b_frag[1], hr + col_hi, 4u);
        }
        emu::mma_fp16(c, a_frag, b_frag);
      }
      const float s_lo = decode_column_scale(plane, r_lo, g);
      const float s_hi = decode_column_scale(plane, r_lo + 8u, g);
      gs[g][0] = __fmul_rn(s_lo, c[0]);
      gs[g][1] = __fmul_rn(s_lo, c[1]);
      gs[g][2] = __fmul_rn(s_hi, c[2]);
      gs[g][3] = __fmul_rn(s_hi, c[3]);
    }

    for (uint32_t comp = 0; comp < 4u; ++comp) {
      const uint32_t m = 2u * tq + (comp & 1u);
      const uint32_t out_r = (comp < 2u) ? r_lo : (r_lo + 8u);
      const float t0 = __fadd_rn(gs[0][comp], gs[1][comp]);
      const float t1 = __fadd_rn(gs[2][comp], gs[3][comp]);
      const float t2 = __fadd_rn(gs[4][comp], gs[5][comp]);
      const float t3 = __fadd_rn(gs[6][comp], gs[7][comp]);
      const float v = __fadd_rn(__fadd_rn(__fadd_rn(t0, t1), t2), t3);
      if (m < cnt) {
        const float wgt = __uint_as_float(p.groups.weight_bits[ent0 + m]);
        sm_out[m * kTile + out_r] = __fmul_rn(__fmul_rn(v, wgt), 4.0f);
      }
    }
    __syncwarp();

    for (uint32_t idx = lane; idx < cnt * (kTile / 4u); idx += 32u) {
      const uint32_t m = idx / (kTile / 4u);
      const uint32_t o4 = idx % (kTile / 4u);
      const uint32_t sl_idx = p.groups.token[ent0 + m] * kTopK + p.groups.slot[ent0 + m];
      const float* src = sm_out + m * kTile + o4 * 4u;
      float* dst = p.y + static_cast<size_t>(sl_idx) * kLat + tile * kTile + o4 * 4u;
      if ((reinterpret_cast<uintptr_t>(dst) & 15u) != 0u) emu::stop("k_w2_columns_gemm requires 16-byte aligned y");
      const float4 v4 = {src[0], src[1], src[2], src[3]};
      memcpy(dst, &v4, sizeof v4);
    }

    __syncthreads();
    if (lane == 0u) take[0] = fetch_item(p.next);
    __syncthreads();
    item = take[0];
  }
}

/* Slot reduction + RMSNorm (eps = 1e-5f) -> BF16 out, zero-filling unrouted slots marked with kAbsent. */
__global__ void k_expert_reduce(float* y, uint16_t* out, const uint16_t* nw, uint32_t top_k) {
  const uint32_t j = threadIdx.x;
  const uint32_t t = blockIdx.x;
  float* row_y = y + static_cast<size_t>(t) * top_k * kLat;
  uint32_t absent = 0u;
  for (uint32_t s = 0; s < top_k; ++s) {
    uint32_t tag = 0u;
    memcpy(&tag, &row_y[s * kLat], sizeof tag);
    if (tag == kAbsent) absent |= (1u << s);
  }
  __syncthreads();

  float acc = 0.0f;
  for (uint32_t s = 0; s < top_k; ++s) {
    if ((absent >> s) & 1u) {
      row_y[s * kLat + j] = 0.0f;
    } else {
      acc = __fadd_rn(acc, row_y[s * kLat + j]);
    }
  }
  float sq = __fmul_rn(acc, acc);
  for (uint32_t mask = 16u; mask > 0u; mask >>= 1) {
    sq = __fadd_rn(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, mask));
  }
  const float r = 1.0f / sqrtf(__fadd_rn(__fmul_rn(sq, 0.03125f), 1e-5f));
  const float w = bf16_to_f32_dev(__ldg(nw + j));
  out[static_cast<size_t>(t) * kLat + j] = f32_to_bf16_rne(__fmul_rn(__fmul_rn(acc, r), w));
}

struct RuntimeQueues {
  uint32_t q[2] = {0u, 0u};
};

uint32_t run_moe_pass(
    RuntimeQueues& rt,
    const uint8_t* records,
    uint32_t aux,
    const uint16_t* a,
    const GroupsView& groups,
    uint16_t* h,
    float* y,
    uint16_t* out,
    const uint16_t* nw,
    uint32_t rows,
    bool wrong_order_700,
    bool dirty_queue_700,
    bool mask_y_align16,
    bool drop_last_col,
    const char* pass_tag) {
  const uintptr_t y_addr = reinterpret_cast<uintptr_t>(y);
  if ((reinterpret_cast<uintptr_t>(a) & 3u) != 0u || (reinterpret_cast<uintptr_t>(h) & 15u) != 0u || (y_addr & 7u) != 0u) {
    fprintf(stderr, "%s refuse y_mod16=%zu\n", pass_tag, static_cast<size_t>(y_addr & 15u));
    return SPK_E_UNSUPPORTED;
  }

  StageParams p{};
  p.records = records;
  p.a = a;
  p.groups = groups;
  p.h = h;
  p.y = y;
  p.rows = rows;
  p.wrong_order_700 = wrong_order_700;
  p.dirty_queue_700 = dirty_queue_700;
  p.mask_y_align16 = mask_y_align16;
  p.drop_last_col = drop_last_col;

  const bool by_col = (aux == AUX_COLUMNS || aux == AUX_CROWDED);
  const bool prefill_gemm_takes = (rows > kDraftRows) && ((y_addr & 15u) == 0u);

  emu::weights(records, kRecordsBytes);
  if (rows <= kDraftRows) {
    /* Step regime: queued W1 + queued O_LINE W2. */
    p.next = &rt.q[0];
    p.other = &rt.q[1];
    fprintf(stderr, "%s w1_queued grid=4,1,1 block=32,1,1 smem=256 y_mod16=%zu\n", pass_tag, static_cast<size_t>(y_addr & 15u));
    emu::run_grid(4u, 32u, 256u, [=] { k_w1_mxfp4<true>(p); });

    p.next = &rt.q[1];
    p.other = &rt.q[0];
    if (by_col) {
      fprintf(stderr, "%s w2_columns_line grid=4,1,1 block=32,1,1 smem=2048 queue=1\n", pass_tag);
      emu::run_grid(4u, 32u, 2048u, [=] { k_w2_columns<O_LINE>(p); });
    } else {
      fprintf(stderr, "%s w2_row_line grid=4,1,1 block=32,1,1 smem=8192 queue=1\n", pass_tag);
      emu::run_grid(4u, 32u, 8192u, [=] { k_w2_row<O_LINE, true, false>(p); });
    }
  } else if (prefill_gemm_takes) {
    /* Long pass with 16-byte aligned y: queued prefill GEMM W1 + queued GEMM W2 (cp.async + float4 y). */
    p.next = &rt.q[0];
    p.other = &rt.q[1];
    fprintf(stderr, "%s w1_queued_gemm grid=4,1,1 block=32,1,1 smem=256 y_mod16=%zu\n", pass_tag, static_cast<size_t>(y_addr & 15u));
    emu::run_grid(4u, 32u, 256u, [=] { k_w1_mxfp4<true>(p); });

    p.next = &rt.q[1];
    p.other = &rt.q[0];
    if (by_col && rows > kPassRows) {
      fprintf(stderr, "%s w2_columns_gemm grid=4,1,1 block=32,1,1 smem=12288 queue=1\n", pass_tag);
      emu::run_grid(4u, 32u, 12288u, [=] { k_w2_columns_gemm(p); });
    } else {
      fprintf(stderr, "%s w2_row_gemm grid=4,1,1 block=32,1,1 smem=8192 queue=1\n", pass_tag);
      emu::run_grid(4u, 32u, 8192u, [=] { k_w2_row<O_TILE, true, true>(p); });
    }
  } else {
    /* y is off a 16-byte boundary (y_mod16 == 8): GEMMs reject the pass, falling back to unqueued O_TILE
     * (k_w2_columns<O_TILE> with queue=false skips k_w2_columns_gemm even when rows > kPassRows = 600). */
    p.next = nullptr;
    p.other = nullptr;
    fprintf(stderr, "%s w1_unqueued grid=8,1,1 block=32,1,1 smem=256 y_mod16=%zu\n", pass_tag, static_cast<size_t>(y_addr & 15u));
    emu::run_grid(8u, 32u, 256u, [=] { k_w1_mxfp4<false>(p); });

    p.next = nullptr;
    p.other = &rt.q[0];
    if (by_col) {
      fprintf(stderr, "%s w2_columns_tile grid=8,1,1 block=32,1,1 smem=2048 queue=0\n", pass_tag);
      emu::run_grid(8u, 32u, 2048u, [=] { k_w2_columns<O_TILE>(p); });
    } else {
      /* Plain unqueued W2 leaves queues untouched; reset q[0] symmetrically for the reference arm. */
      rt.q[0] = 0u;
      fprintf(stderr, "%s w2_row_tile grid=8,1,1 block=32,1,1 smem=8192 queue=0\n", pass_tag);
      emu::run_grid(8u, 32u, 8192u, [=] { k_w2_row<O_TILE, false, false>(p); });
    }
  }

  emu::weights(nw, kLat * sizeof(uint16_t));
  fprintf(stderr, "%s reduce grid=%u,1,1 block=32,1,1 smem=64\n", pass_tag, rows);
  emu::run_grid(rows, 32u, 64u, [=] { k_expert_reduce(y, out, nw, kTopK); });
  return SPK_OK;
}

void read_exact(void* dst, size_t bytes) {
  if (fread(dst, 1u, bytes, stdin) != bytes) emu::stop("short stdin read");
}

void write_exact(const void* src, size_t bytes) {
  if (fwrite(src, 1u, bytes, stdout) != bytes) emu::stop("short stdout write");
}

void read_protected(Protected& buf) {
  std::vector<uint8_t> tmp(buf.total_bytes);
  read_exact(tmp.data(), buf.total_bytes);
  for (size_t i = 0; i < kGuard; ++i) {
    if (tmp[i] != 0xd3u || tmp[kGuard + buf.payload_bytes + i] != 0xc7u) emu::stop("corrupt input guard on stdin");
  }
  memcpy(buf.data, tmp.data() + kGuard, buf.payload_bytes);
  buf.seal_readonly();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 6) {
    fprintf(stderr, "usage: y_off16 ROWS PASS BACKEND MODE FILL\n");
    return 3;
  }
  const int rows_arg = atoi(argv[1]);
  if (rows_arg != 24 && rows_arg != 700) return 3;
  const uint32_t rows = static_cast<uint32_t>(rows_arg);

  const bool pass_seq = !strcmp(argv[2], "sequence");
  const bool pass_mis4 = !strcmp(argv[2], "misaligned4");
  if (!pass_seq && !pass_mis4) return 3;

  const bool use_columns = !strcmp(argv[3], "columns");
  if (!use_columns && strcmp(argv[3], "plain") != 0) return 3;

  const bool wrong_order_700 = !strcmp(argv[4], "wrong-order-700");
  const bool dirty_queue_700 = !strcmp(argv[4], "dirty-queue-700");
  const bool mask_y_align16 = !strcmp(argv[4], "mask-y-align16");
  const bool drop_last_col = !strcmp(argv[4], "drop-last-col");
  if (!wrong_order_700 && !dirty_queue_700 && !mask_y_align16 && !drop_last_col && strcmp(argv[4], "clean") != 0) {
    return 3;
  }

  const int fill_arg = atoi(argv[5]);
  if (fill_arg < 0 || fill_arg > 255) return 3;
  const uint8_t fill = static_cast<uint8_t>(fill_arg);

  emu::require_build();
  emu::shared_region(shared_buf, sizeof shared_buf);

  const size_t a_bytes = static_cast<size_t>(rows) * kLat * sizeof(uint16_t);
  const size_t grp_bytes = (40u + 3u * static_cast<size_t>(rows) * kTopK) * sizeof(uint32_t);
  const size_t nw_bytes = kLat * sizeof(uint16_t);

  Protected plain_rec(kRecordsBytes);
  Protected p1_a(a_bytes);
  Protected p1_grp(grp_bytes);
  Protected p2_a(a_bytes);
  Protected p2_grp(grp_bytes);
  Protected nw(nw_bytes);

  read_protected(plain_rec);
  read_protected(p1_a);
  read_protected(p1_grp);
  read_protected(p2_a);
  read_protected(p2_grp);
  read_protected(nw);
  if (fgetc(stdin) != EOF || ferror(stdin)) return 3;

  Protected col_rec(kRecordsBytes);
  memcpy(col_rec.data, plain_rec.data, kRecordsBytes);
  uint32_t stats[4] = {0u, 0u, 0u, 0u};
  uint32_t probe[3] = {0u, 0u, 0u};

  if (use_columns) {
    const size_t img_bytes = static_cast<size_t>(kExperts) * kW2Bytes;
    GuardedOut image(img_bytes, 0x5Au);
    uint8_t* img_ptr = image.aligned_base() + kGuard;
    emu::weights(plain_rec.data, kRecordsBytes);
    fprintf(stderr, "reorder_count grid=%u,1,1 block=32,1,1 smem=256\n", kExperts * kSubsW2);
    emu::run_grid(kExperts * kSubsW2, 32u, 256u, [&] { k_columns_reorder<false>(plain_rec.data, img_ptr, probe); });
    stats[0] = kExperts;
    stats[1] = probe[0];
    stats[2] = probe[1];
    if (probe[2] == 0u) {
      fprintf(stderr, "reorder_write grid=%u,1,1 block=32,1,1 smem=256\n", kExperts * kSubsW2);
      emu::run_grid(kExperts * kSubsW2, 32u, 256u, [&] { k_columns_reorder<true>(plain_rec.data, img_ptr, probe); });
      for (uint32_t e = 0; e < kExperts; ++e) {
        memcpy(col_rec.data + static_cast<size_t>(e) * kStride + kW1Codes + kW1Scales,
               img_ptr + static_cast<size_t>(e) * kW2Bytes,
               kW2Bytes);
      }
      /* Overwrite scratch image with 0xA5 before any MoE launch (columns.rs:208). */
      memset(img_ptr, 0xA5, img_bytes);
      for (size_t i = 0; i < kGuard; ++i) {
        if (image.aligned_base()[i] != 0x5Au || image.aligned_base()[kGuard + img_bytes + i] != 0x5Au) {
          emu::stop("reorder scratch guard overwritten");
        }
      }
      stats[3] = probe[1] != 0u ? AUX_CROWDED : AUX_COLUMNS;
    }
  }
  col_rec.seal_readonly();

  const uint8_t* active_rec = use_columns ? col_rec.data : plain_rec.data;
  const uint32_t active_aux = use_columns ? stats[3] : AUX_NONE;
  const GroupsView g1 = parse_groups(p1_grp.data, rows);
  const GroupsView g2 = parse_groups(p2_grp.data, rows);

  const size_t h_bytes = static_cast<size_t>(rows) * kTopK * kMid * sizeof(uint16_t);
  const size_t y_bytes = static_cast<size_t>(rows) * kTopK * kLat * sizeof(float);
  const size_t out_bytes = static_cast<size_t>(rows) * kLat * sizeof(uint16_t);

  /* Pass 1 y has +16 extra inner bytes and starts at +8 (off a 16-byte boundary), or +4 for misaligned4 refusal. */
  GuardedOut p1_h(h_bytes, fill);
  GuardedOut p1_y(y_bytes + 16u, fill);
  GuardedOut p1_out(out_bytes, fill);
  GuardedOut p2_h(h_bytes, fill);
  GuardedOut p2_y(y_bytes, fill);
  GuardedOut p2_out(out_bytes, fill);

  const size_t y1_shift = pass_mis4 ? 4u : 8u;
  uint16_t* h1_ptr = reinterpret_cast<uint16_t*>(p1_h.aligned_base() + kGuard);
  float* y1_ptr = reinterpret_cast<float*>(p1_y.aligned_base() + kGuard + y1_shift);
  uint16_t* out1_ptr = reinterpret_cast<uint16_t*>(p1_out.aligned_base() + kGuard);

  uint16_t* h2_ptr = reinterpret_cast<uint16_t*>(p2_h.aligned_base() + kGuard);
  float* y2_ptr = reinterpret_cast<float*>(p2_y.aligned_base() + kGuard);
  uint16_t* out2_ptr = reinterpret_cast<uint16_t*>(p2_out.aligned_base() + kGuard);

  RuntimeQueues rt{};
  /* Seed q[0] = 1 before rows=700 Pass 1 so clean Pass 1 proves *other = 0 resets q[0] for Pass 2,
   * while dirty-queue-700 proves skipping *other = 0 corrupts Pass 2 item 0. */
  if (rows > kDraftRows && !pass_mis4) rt.q[0] = 1u;

  uint32_t p1_q[2] = {0u, 0u};
  uint32_t p2_q[2] = {0u, 0u};
  uint32_t status = run_moe_pass(
      rt, active_rec, active_aux, reinterpret_cast<const uint16_t*>(p1_a.data), g1,
      h1_ptr, y1_ptr, out1_ptr, reinterpret_cast<const uint16_t*>(nw.data),
      rows, wrong_order_700, dirty_queue_700, mask_y_align16, drop_last_col, "p1");
  p1_q[0] = rt.q[0];
  p1_q[1] = rt.q[1];

  if (status == SPK_OK && pass_seq) {
    status = run_moe_pass(
        rt, active_rec, active_aux, reinterpret_cast<const uint16_t*>(p2_a.data), g2,
        h2_ptr, y2_ptr, out2_ptr, reinterpret_cast<const uint16_t*>(nw.data),
        rows, false, false, false, false, "p2");
    p2_q[0] = rt.q[0];
    p2_q[1] = rt.q[1];
  }

  const uint32_t header[12] = {
      status, stats[0], stats[1], stats[2], stats[3],
      probe[0], probe[1], probe[2], p1_q[0], p1_q[1], p2_q[0], p2_q[1]};
  write_exact(header, sizeof header);
  if (use_columns) write_exact(col_rec.base, col_rec.total_bytes);
  write_exact(p1_h.aligned_base(), h_bytes + 2u * kGuard);
  write_exact(p1_y.aligned_base(), y_bytes + 16u + 2u * kGuard);
  write_exact(p1_out.aligned_base(), out_bytes + 2u * kGuard);
  write_exact(p2_h.aligned_base(), h_bytes + 2u * kGuard);
  write_exact(p2_y.aligned_base(), y_bytes + 2u * kGuard);
  write_exact(p2_out.aligned_base(), out_bytes + 2u * kGuard);
  return fflush(stdout) == 0 ? 0 : 3;
}
