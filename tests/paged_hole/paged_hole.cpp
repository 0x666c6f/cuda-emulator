/* paged_hole.cpp — standalone CPU fixture for a 256-entry page table with 0xFFFFFFFF unmapped holes,
 * positive mapped controls, 0xA5 spare-page and logical-tail guards, and non-state scratch outputs.
 *
 *   paged_hole INPUTS OUTPUT FILL SEED
 *
 * Built and run by paged_hole.py against emu/api.cpp and emu/cuda_emu.cpp alone (no adapter or engine). */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "api.h"
#include "cuda_builtins.h"
#include "ptx_traps.h"

namespace {

constexpr uint32_t kPageShift = 8u;
constexpr uint32_t kPageTokens = 1u << kPageShift;  // 256 positions per page
constexpr uint32_t kTableEntries = 256u;            // 256-entry uint32 page table
constexpr uint32_t kPageUnmapped = 0xFFFFFFFFu;
constexpr uint8_t kGuardByte = 0xA5u;
constexpr uint8_t kStaleByte = 0x5Au;

constexpr uint32_t kLayers = 2u;
constexpr uint32_t kLogicalPages = 6u;
constexpr uint64_t kCapTokens = (uint64_t)kLogicalPages * kPageTokens;  // 1536
constexpr uint32_t kSparePages = 3u;
constexpr uint32_t kPhysPages = kLogicalPages + kSparePages;  // 9
constexpr uint32_t kMaxPhysPages = 16u;
constexpr uint32_t kPrefillN = 1024u;
constexpr uint32_t kHolePage = 1u;  // [256, 512)
constexpr uint32_t kTopK = 32u;
constexpr uint32_t kTotalRows = 1044u;

constexpr uint32_t kKvWords = 8u;       // 32 bytes per KV row
constexpr uint32_t kKeyWords = 4u;      // 16 bytes per index-key row
constexpr uint32_t kScratchWords = 4u;  // 16 bytes per launched row
constexpr uint32_t kAttnWords = 4u;     // 16 bytes per attended row
constexpr uint32_t kInWords = 16u;      // 64 bytes per input row

constexpr uint64_t kCapTokensHigh = 260ull * kPageTokens;  // 66560
constexpr uint32_t kPhysPagesHigh = 4u;

constexpr uint32_t kBlockThreads = 64u;
constexpr size_t kBufGuard = 512u;

alignas(128) thread_local uint32_t shared_words[4096];

__device__ __forceinline__ uint32_t okey_bits(uint32_t b) {
  if ((b & 0x7FFFFFFFu) == 0u) return 0x80000000u;
  if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ uint64_t resolve_kv_row(const uint32_t* page_table, uint64_t pos) {
  if (!page_table) return pos;
  const uint64_t page_idx = pos >> kPageShift;
  if (page_idx >= kTableEntries) return (uint64_t)kPageUnmapped << kPageShift;
  const uint32_t entry = page_table[page_idx];
  return ((uint64_t)entry << kPageShift) | (pos & (kPageTokens - 1u));
}

__device__ __forceinline__ int32_t attend_row_i32(const uint32_t* page_table, int32_t s, uint64_t cap_tokens) {
  if (s < 0 || (uint64_t)s >= cap_tokens) return -1;
  const uint64_t at = resolve_kv_row(page_table, (uint64_t)s);
  return (at >> 31) ? -1 : (int32_t)at;
}

__global__ void k_paged_append(const float* in_rows, float* kv_pool, float* key_pool, float* scratch_out,
                               const uint32_t* page_table, uint32_t phys_pages, uint64_t cap_tokens,
                               uint64_t start_pos, uint32_t first_row, uint32_t window_rows,
                               uint32_t* page_writes) {
  const uint32_t r = blockIdx.x;
  const uint32_t layer = blockIdx.y;
  const uint32_t t = threadIdx.x;
  if (r >= window_rows) return;

  const float* in = in_rows + ((size_t)layer * kTotalRows + first_row + r) * kInWords;
  if (t < 32u) {
    float s = t < kInWords ? in[t] : 0.0f;
    for (uint32_t o = 16u; o > 0u; o >>= 1u) s = __fadd_rn(s, __shfl_xor_sync(0xFFFFFFFFu, s, o));
    if (t == 0u) shared_words[0] = __float_as_uint(s);
  } else {
    const uint32_t u = t - 32u;
    float s = u < kInWords ? __fmul_rn(in[u], 0.5f) : 0.0f;
    for (uint32_t o = 16u; o > 0u; o >>= 1u) s = __fadd_rn(s, __shfl_xor_sync(0xFFFFFFFFu, s, o));
    if (u == 0u) shared_words[1] = __float_as_uint(s);
  }
  __syncthreads();

  const uint64_t pos = start_pos + r;
  const uint64_t rec_at = (pos < cap_tokens)
                              ? resolve_kv_row(page_table, pos)
                              : ((uint64_t)kPageUnmapped << kPageShift);
  uint64_t dst_page = rec_at >> kPageShift;
  const bool mapped = layer < kLayers && dst_page != kPageUnmapped && dst_page < phys_pages;

  float* sc_dst = scratch_out + ((size_t)layer * kTotalRows + first_row + r) * kScratchWords;
  if (t < kScratchWords) {
    const float sc_vals[kScratchWords] = {
        __uint_as_float(shared_words[0]),
        __uint_as_float(shared_words[1]),
        __fmaf_rn(in[12], in[15], in[0]),
        __fmaf_rn(in[8], in[11], in[4]),
    };
    sc_dst[t] = sc_vals[t];
  }

  if (mapped) {
    const uint64_t phys_row = (dst_page << kPageShift) | (pos & (kPageTokens - 1u));
    float* kv_dst = kv_pool + ((size_t)layer * phys_pages * kPageTokens + phys_row) * kKvWords;
    float* key_dst = key_pool + ((size_t)layer * phys_pages * kPageTokens + phys_row) * kKeyWords;
    if (t < kKvWords) kv_dst[t] = in[4u + t];
    if (t < kKeyWords) key_dst[t] = in[t];
    if (t == 0u && page_writes) page_writes[layer * kMaxPhysPages + dst_page] += 1u;
  }
}

__global__ void k_paged_scan_select(const float* in_rows, const float* key_pool, const uint32_t* page_table,
                                    uint32_t phys_pages, uint64_t cap_tokens, const uint32_t* query_rows,
                                    const uint64_t* query_positions, uint32_t out_slot, uint32_t max_slots,
                                    int32_t* sel_out, uint32_t* page_reads) {
  const uint32_t qi = blockIdx.x;
  const uint32_t layer = blockIdx.y;
  const uint32_t t = threadIdx.x;
  const uint32_t q_row = query_rows[qi];
  const uint64_t q_pos = query_positions[qi];
  const uint64_t visible = q_pos + 1u;
  int32_t* sel_dst = sel_out + ((size_t)layer * max_slots + out_slot + qi) * kTopK;

  if (visible <= kTopK || visible > cap_tokens) {
    if (t < kTopK) sel_dst[t] = (visible <= kTopK && t < visible) ? (int32_t)t : -1;
    return;
  }

  const float* q_in = in_rows + ((size_t)layer * kTotalRows + q_row) * kInWords;
  const float q0 = q_in[12], q1 = q_in[13], q2 = q_in[14], hw = q_in[15];

  int32_t* top_pos = reinterpret_cast<int32_t*>(shared_words);
  uint32_t* page_key = shared_words + 32;
  int32_t* page_pos = reinterpret_cast<int32_t*>(shared_words + 32 + kPageTokens);

  uint32_t my_k = 0u;
  int32_t my_p = -1;

  for (uint64_t c0 = 0; c0 < visible; c0 += kPageTokens) {
    const uint64_t k0 = resolve_kv_row(page_table, c0);
    const uint64_t p0 = k0 >> kPageShift;
    const uint64_t rem = visible - c0;
    const uint32_t span = rem < kPageTokens ? (uint32_t)rem : kPageTokens;

    if (p0 == kPageUnmapped || p0 >= phys_pages) {
      const uint32_t hole_okey = okey_bits(0xFF800000u);
      for (uint32_t off = t; off < span; off += kBlockThreads) {
        page_key[off] = hole_okey;
        page_pos[off] = (int32_t)(c0 + off);
      }
    } else {
      if (t == 0u && page_reads) page_reads[layer * kMaxPhysPages + p0] += span;
      for (uint32_t off = t; off < span; off += kBlockThreads) {
        const float* kp = key_pool + ((size_t)layer * phys_pages * kPageTokens + k0 + off) * kKeyWords;
        float dot = __fmul_rn(q0, kp[0]);
        dot = __fmaf_rn(q1, kp[1], dot);
        dot = __fmaf_rn(q2, kp[2], dot);
        const float scaled = __fmul_rn(dot, kp[3]);
        const float relu = max(scaled, 0.0f);
        const float score = __fmul_rn(hw, relu);
        page_key[off] = okey_bits(__float_as_uint(score));
        page_pos[off] = (int32_t)(c0 + off);
      }
    }
    __syncthreads();

    if (t < kTopK) {
      for (uint32_t off = 0; off < span; ++off) {
        const uint32_t ck = page_key[off];
        const int32_t cp = page_pos[off];
        const bool beats = (my_p < 0) || (ck > my_k) || (ck == my_k && cp > my_p);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, beats);
        const uint32_t prev_k = __shfl_up_sync(0xFFFFFFFFu, my_k, 1);
        const int32_t prev_p = (int32_t)__shfl_up_sync(0xFFFFFFFFu, (uint32_t)my_p, 1);
        if (mask != 0u) {
          const uint32_t ins = (uint32_t)__builtin_ctz(mask);
          if (t == ins) {
            my_k = ck;
            my_p = cp;
          } else if (t > ins) {
            my_k = prev_k;
            my_p = prev_p;
          }
        }
      }
    }
    __syncthreads();
  }

  if (t < kTopK) top_pos[t] = my_p;
  __syncthreads();

  if (t < kTopK) {
    uint32_t valid_cnt = 0u;
    for (uint32_t j = 0; j < kTopK; ++j) {
      if (top_pos[j] >= 0) ++valid_cnt;
    }
    if (t >= valid_cnt) sel_dst[t] = -1;
    if (my_p >= 0) {
      uint32_t rank = 0u;
      for (uint32_t j = 0; j < kTopK; ++j) {
        if (top_pos[j] >= 0 && top_pos[j] < my_p) ++rank;
      }
      sel_dst[rank] = my_p;
    }
  }
}

__global__ void k_paged_attend(const float* kv_pool, const int32_t* sel_table, const uint32_t* page_table,
                               uint32_t phys_pages, uint64_t cap_tokens, const uint32_t* sel_slots,
                               uint32_t out_slot, uint32_t max_sel_slots, uint32_t max_attn_slots,
                               float* attn_out, uint32_t* page_reads) {
  const uint32_t ai = blockIdx.x;
  const uint32_t layer = blockIdx.y;
  const uint32_t t = threadIdx.x;
  const uint32_t s_slot = sel_slots[ai];
  const int32_t* sel = sel_table + ((size_t)layer * max_sel_slots + s_slot) * kTopK;

  if (t < kTopK) {
    const int32_t spos = attend_row_i32(page_table, sel[t], cap_tokens);
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, wt = 0.0f;
    if (spos >= 0 && ((uint32_t)spos >> kPageShift) < phys_pages) {
      const uint32_t p_idx = (uint32_t)spos >> kPageShift;
      if (page_reads) page_reads[layer * kMaxPhysPages + p_idx] += 1u;
      const float* kv = kv_pool + ((size_t)layer * phys_pages * kPageTokens + (uint32_t)spos) * kKvWords;
      const float rank_w = (float)(kTopK - t) * 0.25f;
      const float wk = __fmul_rn(rank_w, kv[7]);
      v0 = __fmul_rn(wk, kv[4]);
      v1 = __fmul_rn(wk, kv[5]);
      v2 = __fmul_rn(wk, kv[6]);
      wt = rank_w;
    }
    for (uint32_t o = 16u; o > 0u; o >>= 1u) {
      v0 = __fadd_rn(v0, __shfl_xor_sync(0xFFFFFFFFu, v0, o));
      v1 = __fadd_rn(v1, __shfl_xor_sync(0xFFFFFFFFu, v1, o));
      v2 = __fadd_rn(v2, __shfl_xor_sync(0xFFFFFFFFu, v2, o));
      wt = __fadd_rn(wt, __shfl_xor_sync(0xFFFFFFFFu, wt, o));
    }
    if (t == 0u) {
      shared_words[0] = __float_as_uint(v0);
      shared_words[1] = __float_as_uint(v1);
      shared_words[2] = __float_as_uint(v2);
      shared_words[3] = __float_as_uint(wt);
    }
  } else {
    const uint32_t u = t - kTopK;
    const int32_t spos = attend_row_i32(page_table, sel[u], cap_tokens);
    float k0_acc = 0.0f;
    if (spos >= 0 && ((uint32_t)spos >> kPageShift) < phys_pages) {
      const float* kv = kv_pool + ((size_t)layer * phys_pages * kPageTokens + (uint32_t)spos) * kKvWords;
      const float rank_w = (float)(kTopK - u) * 0.25f;
      const float wk = __fmul_rn(rank_w, kv[7]);
      k0_acc = __fmul_rn(wk, kv[0]);
    }
    for (uint32_t o = 16u; o > 0u; o >>= 1u) {
      k0_acc = __fadd_rn(k0_acc, __shfl_xor_sync(0xFFFFFFFFu, k0_acc, o));
    }
    if (u == 0u) shared_words[4] = __float_as_uint(k0_acc);
  }
  __syncthreads();

  float* attn_dst = attn_out + ((size_t)layer * max_attn_slots + out_slot + ai) * kAttnWords;
  if (t == 0u) {
    attn_dst[0] = __uint_as_float(shared_words[0]);
    attn_dst[1] = __uint_as_float(shared_words[1]);
    attn_dst[2] = __fadd_rn(__uint_as_float(shared_words[2]), __fmul_rn(__uint_as_float(shared_words[4]), 0.5f));
    attn_dst[3] = __uint_as_float(shared_words[3]);
  }
}

[[noreturn]] void fail(const std::string& what) {
  std::fprintf(stderr, "paged_hole: %s\n", what.c_str());
  std::exit(3);
}

template <class T>
struct GuardedBuf {
  uint8_t* raw = nullptr;
  size_t count = 0;
  uint8_t guard = 0;

  GuardedBuf(size_t n, uint8_t fill_val) : count(n), guard(fill_val) {
    const size_t payload = n * sizeof(T);
    const size_t total = ((2u * kBufGuard + payload + 127u) & ~size_t(127u));
    void* p = nullptr;
    if (posix_memalign(&p, 128u, total) != 0 || !p) fail("allocation failed");
    raw = static_cast<uint8_t*>(p);
    std::memset(raw, fill_val, total);
  }

  ~GuardedBuf() { std::free(raw); }
  GuardedBuf(const GuardedBuf&) = delete;
  GuardedBuf& operator=(const GuardedBuf&) = delete;

  T* data() { return reinterpret_cast<T*>(raw + kBufGuard); }
  const T* data() const { return reinterpret_cast<const T*>(raw + kBufGuard); }
  const uint8_t* bytes() const { return raw + kBufGuard; }
  uint8_t* bytes() { return raw + kBufGuard; }
  const uint8_t* prefix() const { return raw; }
  const uint8_t* suffix() const { return raw + kBufGuard + count * sizeof(T); }

  void verify_guards(const char* name) const {
    for (size_t i = 0; i < kBufGuard; ++i) {
      if (raw[i] != guard || suffix()[i] != guard) fail(std::string(name) + ": buffer guard clobbered");
    }
  }
};

void launch_append(const GuardedBuf<float>& in_rows, GuardedBuf<float>& kv_pool, GuardedBuf<float>& key_pool,
                   GuardedBuf<float>& scratch_out, const GuardedBuf<uint32_t>& page_table, uint32_t phys_pages,
                   uint64_t cap_tokens, uint64_t start_pos, uint32_t first_row, uint32_t window_rows,
                   uint32_t* page_writes = nullptr) {
  const std::vector<uint32_t> pt_before(page_table.data(), page_table.data() + kTableEntries);
  emu::run_grid(dim3(window_rows + 1u, kLayers, 1u), dim3(kBlockThreads, 1u, 1u), 8u * sizeof(uint32_t), [&] {
    k_paged_append(in_rows.data(), kv_pool.data(), key_pool.data(), scratch_out.data(), page_table.data(),
                   phys_pages, cap_tokens, start_pos, first_row, window_rows, page_writes);
  });
  page_table.verify_guards("page_table");
  kv_pool.verify_guards("kv_pool");
  key_pool.verify_guards("key_pool");
  scratch_out.verify_guards("scratch_out");
  if (std::memcmp(page_table.data(), pt_before.data(), kTableEntries * sizeof(uint32_t)) != 0)
    fail("page_table mutated by append");
}

void launch_scan_select(const GuardedBuf<float>& in_rows, const GuardedBuf<float>& key_pool,
                        const GuardedBuf<uint32_t>& page_table, uint32_t phys_pages, uint64_t cap_tokens,
                        const std::vector<uint32_t>& q_rows, const std::vector<uint64_t>& q_pos,
                        uint32_t out_slot, uint32_t max_slots, GuardedBuf<int32_t>& sel_out,
                        uint32_t* page_reads = nullptr) {
  const std::vector<uint32_t> pt_before(page_table.data(), page_table.data() + kTableEntries);
  emu::run_grid(dim3((uint32_t)q_rows.size(), kLayers, 1u), dim3(kBlockThreads, 1u, 1u), 576u * sizeof(uint32_t), [&] {
    k_paged_scan_select(in_rows.data(), key_pool.data(), page_table.data(), phys_pages, cap_tokens,
                        q_rows.data(), q_pos.data(), out_slot, max_slots, sel_out.data(), page_reads);
  });
  page_table.verify_guards("page_table");
  key_pool.verify_guards("key_pool");
  sel_out.verify_guards("sel_out");
  if (std::memcmp(page_table.data(), pt_before.data(), kTableEntries * sizeof(uint32_t)) != 0)
    fail("page_table mutated by scan_select");
}

void launch_attend(const GuardedBuf<float>& kv_pool, const GuardedBuf<int32_t>& sel_table,
                   const GuardedBuf<uint32_t>& page_table, uint32_t phys_pages, uint64_t cap_tokens,
                   const std::vector<uint32_t>& sel_slots, uint32_t out_slot, uint32_t max_sel_slots,
                   uint32_t max_attn_slots, GuardedBuf<float>& attn_out, uint32_t* page_reads = nullptr) {
  const std::vector<uint32_t> pt_before(page_table.data(), page_table.data() + kTableEntries);
  emu::run_grid(dim3((uint32_t)sel_slots.size(), kLayers, 1u), dim3(kBlockThreads, 1u, 1u), 16u * sizeof(uint32_t), [&] {
    k_paged_attend(kv_pool.data(), sel_table.data(), page_table.data(), phys_pages, cap_tokens,
                   sel_slots.data(), out_slot, max_sel_slots, max_attn_slots, attn_out.data(), page_reads);
  });
  page_table.verify_guards("page_table");
  kv_pool.verify_guards("kv_pool");
  sel_table.verify_guards("sel_table");
  attn_out.verify_guards("attn_out");
  if (std::memcmp(page_table.data(), pt_before.data(), kTableEntries * sizeof(uint32_t)) != 0)
    fail("page_table mutated by attend");
}

std::string reassemble_logical_kv(const GuardedBuf<float>& kv_pool, const uint32_t* pt, uint32_t phys_pages,
                                  uint32_t num_logical_pages) {
  const size_t page_bytes = (size_t)kPageTokens * kKvWords * sizeof(float);
  const std::string fill_page(page_bytes, (char)kGuardByte);
  std::string out;
  out.reserve((size_t)kLayers * num_logical_pages * page_bytes);
  for (uint32_t l = 0; l < kLayers; ++l) {
    const uint8_t* base = kv_pool.bytes() + (size_t)l * phys_pages * page_bytes;
    for (uint32_t lp = 0; lp < num_logical_pages; ++lp) {
      const uint32_t e = pt[lp];
      if (e == kPageUnmapped) {
        out += fill_page;
      } else {
        out.append(reinterpret_cast<const char*>(base + (size_t)e * page_bytes), page_bytes);
      }
    }
  }
  return out;
}

void write_framed(std::ofstream& out, const uint8_t* prefix, const std::string& payload, const uint8_t* suffix) {
  out.write(reinterpret_cast<const char*>(prefix), kBufGuard);
  out.write(payload.data(), (std::streamsize)payload.size());
  out.write(reinterpret_cast<const char*>(suffix), kBufGuard);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) fail("usage: paged_hole INPUTS OUTPUT FILL SEED");
  const uint8_t fill = (uint8_t)std::strtoul(argv[3], nullptr, 0);
  const uint64_t seed = std::strtoull(argv[4], nullptr, 0);

  std::ifstream in_file(argv[1], std::ios::binary);
  const std::string given((std::istreambuf_iterator<char>(in_file)), {});
  constexpr size_t kRowsBytes = (size_t)kLayers * kTotalRows * kInWords * sizeof(float);
  constexpr size_t kShuffleBytes = 16u * sizeof(uint32_t);
  if (given.size() != kRowsBytes + kShuffleBytes) fail("inputs have the wrong size");

  GuardedBuf<float> in_rows((size_t)kLayers * kTotalRows * kInWords, kGuardByte);
  std::memcpy(in_rows.bytes(), given.data(), kRowsBytes);
  uint32_t sc_pages[16] = {};
  std::memcpy(sc_pages, given.data() + kRowsBytes, kShuffleBytes);

  emu::require_build();
  emu::shared_region(shared_words, sizeof shared_words);
  emu::B.rng = seed;

  std::ofstream captured(argv[2], std::ios::binary);
  const size_t pw_kv = (size_t)kPageTokens * kKvWords * sizeof(float);
  const size_t pw_key = (size_t)kPageTokens * kKeyWords * sizeof(float);

  /* Case 1: InOrder 256-entry page table with page 1 [256, 512) unmapped to 0xFFFFFFFF after prefill. */
  {
    GuardedBuf<uint32_t> pt(kTableEntries, kGuardByte);
    for (uint32_t i = 0; i < kTableEntries; ++i) pt.data()[i] = i < kLogicalPages ? i : kPageUnmapped;
    GuardedBuf<float> kv((size_t)kLayers * kLogicalPages * kPageTokens * kKvWords, kGuardByte);
    GuardedBuf<float> key((size_t)kLayers * kLogicalPages * kPageTokens * kKeyWords, kGuardByte);
    GuardedBuf<float> sc((size_t)kLayers * kTotalRows * kScratchWords, fill);
    GuardedBuf<int32_t> sel((size_t)kLayers * 4u * kTopK, fill);
    GuardedBuf<float> attn((size_t)kLayers * 4u * kAttnWords, fill);

    launch_append(in_rows, kv, key, sc, pt, kLogicalPages, kCapTokens, 0u, 0u, kPrefillN);
    launch_scan_select(in_rows, key, pt, kLogicalPages, kCapTokens, {1023u}, {1023ull}, 0u, 4u, sel);
    launch_attend(kv, sel, pt, kLogicalPages, kCapTokens, {0u}, 0u, 4u, 4u, attn);

    pt.data()[kHolePage] = kPageUnmapped;
    launch_attend(kv, sel, pt, kLogicalPages, kCapTokens, {0u}, 1u, 4u, 4u, attn);
    launch_append(in_rows, kv, key, sc, pt, kLogicalPages, kCapTokens, 1024u, 1024u, 1u);
    launch_scan_select(in_rows, key, pt, kLogicalPages, kCapTokens, {1024u}, {1024ull}, 1u, 4u, sel);
    launch_attend(kv, sel, pt, kLogicalPages, kCapTokens, {1u}, 2u, 4u, 4u, attn);

    launch_append(in_rows, kv, key, sc, pt, kLogicalPages, kCapTokens, 261u, 1025u, 2u);
    launch_scan_select(in_rows, key, pt, kLogicalPages, kCapTokens, {1025u}, {261ull}, 2u, 4u, sel);
    launch_attend(kv, sel, pt, kLogicalPages, kCapTokens, {2u}, 3u, 4u, 4u, attn);
    launch_append(in_rows, kv, key, sc, pt, kLogicalPages, kCapTokens, kCapTokens, 1027u, 2u);

    std::string body = reassemble_logical_kv(kv, pt.data(), kLogicalPages, kLogicalPages);
    for (uint32_t l = 0; l < kLayers; ++l)
      body.append(reinterpret_cast<const char*>(kv.bytes() + ((size_t)l * kLogicalPages + kHolePage) * pw_kv), pw_kv);
    for (uint32_t l = 0; l < kLayers; ++l)
      body.append(reinterpret_cast<const char*>(sel.bytes() + ((size_t)l * 4u + 1u) * kTopK * 4u), kTopK * 4u);
    for (uint32_t l = 0; l < kLayers; ++l)
      body.append(reinterpret_cast<const char*>(attn.bytes() + ((size_t)l * 4u + 1u) * 16u), 3u * 16u);
    for (uint32_t l = 0; l < kLayers; ++l)
      body.append(reinterpret_cast<const char*>(sc.bytes() + ((size_t)l * kTotalRows + 1024u) * 16u), 5u * 16u);
    write_framed(captured, sc.prefix(), body, attn.suffix());
  }

  /* Case 2: Shuffled 256-entry table with 3 physical 0xA5 spare pages, NaN-poisoned hole page, and R/W counters. */
  {
    std::vector<uint32_t> spares;
    for (uint32_t p = 0; p < kPhysPages; ++p) {
      bool used = false;
      for (uint32_t i = 0; i < kLogicalPages; ++i) used = used || (sc_pages[i] == p);
      if (!used) spares.push_back(p);
    }
    if (spares.size() != kSparePages) fail("expected three spare pages");

    auto run_shuffled = [&](bool poison_nan, std::string& spare_kv_out, std::string& spare_key_out,
                            std::string& tail_kv_out, std::string& sel_out_s, std::string& attn_out_s,
                            std::string& sc_out_s, uint32_t rw_summary[8]) {
      GuardedBuf<uint32_t> pt(kTableEntries, kGuardByte);
      for (uint32_t i = 0; i < kTableEntries; ++i) pt.data()[i] = i < kLogicalPages ? sc_pages[i] : kPageUnmapped;
      GuardedBuf<float> kv((size_t)kLayers * kPhysPages * kPageTokens * kKvWords, kGuardByte);
      GuardedBuf<float> key((size_t)kLayers * kPhysPages * kPageTokens * kKeyWords, kGuardByte);
      GuardedBuf<float> sc((size_t)kLayers * kTotalRows * kScratchWords, fill);
      GuardedBuf<int32_t> sel((size_t)kLayers * 4u * kTopK, fill);
      GuardedBuf<float> attn((size_t)kLayers * 4u * kAttnWords, fill);

      launch_append(in_rows, kv, key, sc, pt, kPhysPages, kCapTokens, 0u, 0u, kPrefillN);
      launch_scan_select(in_rows, key, pt, kPhysPages, kCapTokens, {1023u}, {1023ull}, 0u, 4u, sel);

      const uint32_t hole_phys = pt.data()[kHolePage];
      const uint32_t map4_phys = pt.data()[4];
      pt.data()[kHolePage] = kPageUnmapped;

      if (poison_nan) {
        const uint32_t nan_bits = 0x7FC00001u;
        for (uint32_t l = 0; l < kLayers; ++l) {
          uint32_t* kv_p = reinterpret_cast<uint32_t*>(kv.bytes() + ((size_t)l * kPhysPages + hole_phys) * pw_kv);
          uint32_t* key_p = reinterpret_cast<uint32_t*>(key.bytes() + ((size_t)l * kPhysPages + hole_phys) * pw_key);
          for (size_t w = 0; w < pw_kv / 4u; ++w) kv_p[w] = nan_bits;
          for (size_t w = 0; w < pw_key / 4u; ++w) key_p[w] = nan_bits;
        }
      }

      uint32_t pr[kLayers * kMaxPhysPages] = {};
      uint32_t pw[kLayers * kMaxPhysPages] = {};
      launch_attend(kv, sel, pt, kPhysPages, kCapTokens, {0u}, 1u, 4u, 4u, attn, pr);
      launch_append(in_rows, kv, key, sc, pt, kPhysPages, kCapTokens, 1024u, 1024u, 1u, pw);
      launch_scan_select(in_rows, key, pt, kPhysPages, kCapTokens, {1024u}, {1024ull}, 1u, 4u, sel, pr);
      launch_attend(kv, sel, pt, kPhysPages, kCapTokens, {1u}, 2u, 4u, 4u, attn, pr);
      launch_append(in_rows, kv, key, sc, pt, kPhysPages, kCapTokens, 261u, 1025u, 2u, pw);
      launch_scan_select(in_rows, key, pt, kPhysPages, kCapTokens, {1025u}, {261ull}, 2u, 4u, sel, pr);
      launch_attend(kv, sel, pt, kPhysPages, kCapTokens, {2u}, 3u, 4u, 4u, attn, pr);
      launch_append(in_rows, kv, key, sc, pt, kPhysPages, kCapTokens, kCapTokens, 1027u, 2u, pw);

      for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t sp : spares) {
          spare_kv_out.append(reinterpret_cast<const char*>(kv.bytes() + ((size_t)l * kPhysPages + sp) * pw_kv), pw_kv);
          spare_key_out.append(reinterpret_cast<const char*>(key.bytes() + ((size_t)l * kPhysPages + sp) * pw_key), pw_key);
        }
      }
      const std::string log_kv = reassemble_logical_kv(kv, pt.data(), kPhysPages, kLogicalPages);
      const size_t per_layer = (size_t)kLogicalPages * pw_kv;
      for (uint32_t l = 0; l < kLayers; ++l)
        tail_kv_out.append(log_kv.data() + l * per_layer + 1025u * 32u, per_layer - 1025u * 32u);
      for (uint32_t l = 0; l < kLayers; ++l)
        sel_out_s.append(reinterpret_cast<const char*>(sel.bytes() + ((size_t)l * 4u + 1u) * kTopK * 4u), kTopK * 4u);
      for (uint32_t l = 0; l < kLayers; ++l)
        attn_out_s.append(reinterpret_cast<const char*>(attn.bytes() + ((size_t)l * 4u + 1u) * 16u), 3u * 16u);
      for (uint32_t l = 0; l < kLayers; ++l)
        sc_out_s.append(reinterpret_cast<const char*>(sc.bytes() + ((size_t)l * kTotalRows + 1024u) * 16u), 5u * 16u);

      rw_summary[0] = pr[hole_phys];
      rw_summary[1] = pw[hole_phys];
      rw_summary[2] = pr[kMaxPhysPages + hole_phys];
      rw_summary[3] = pw[kMaxPhysPages + hole_phys];
      rw_summary[4] = pr[map4_phys];
      rw_summary[5] = pw[map4_phys];
      rw_summary[6] = pr[kMaxPhysPages + map4_phys];
      rw_summary[7] = pw[kMaxPhysPages + map4_phys];
    };

    std::string sp_kv, sp_key, tail_kv, sel_s, attn_s, sc_s;
    std::string unused1, unused2, unused3, sel_nan, attn_nan, unused4;
    uint32_t rw_clean[8] = {}, rw_nan[8] = {};
    run_shuffled(false, sp_kv, sp_key, tail_kv, sel_s, attn_s, sc_s, rw_clean);
    run_shuffled(true, unused1, unused2, unused3, sel_nan, attn_nan, unused4, rw_nan);

    GuardedBuf<uint8_t> frame_guard(1u, fill);
    std::string body = sp_kv + sp_key + tail_kv + sel_s + attn_s + sc_s + sel_nan + attn_nan;
    body.append(reinterpret_cast<const char*>(rw_clean), sizeof rw_clean);
    write_framed(captured, frame_guard.prefix(), body, frame_guard.suffix());
  }

  /* Case 3: Boundary-crossing decode windows [254..258) and [510..514) straddling hole page 1 [256, 512). */
  {
    std::vector<uint32_t> spares;
    for (uint32_t p = 0; p < kPhysPages; ++p) {
      bool used = false;
      for (uint32_t i = 0; i < kLogicalPages; ++i) used = used || (sc_pages[i] == p);
      if (!used) spares.push_back(p);
    }
    GuardedBuf<uint32_t> pt(kTableEntries, kGuardByte);
    for (uint32_t i = 0; i < kTableEntries; ++i) pt.data()[i] = i < kLogicalPages ? sc_pages[i] : kPageUnmapped;
    const uint32_t hole_phys = pt.data()[kHolePage];
    pt.data()[kHolePage] = kPageUnmapped;

    GuardedBuf<float> kv((size_t)kLayers * kPhysPages * kPageTokens * kKvWords, kGuardByte);
    GuardedBuf<float> key((size_t)kLayers * kPhysPages * kPageTokens * kKeyWords, kGuardByte);
    for (uint32_t l = 0; l < kLayers; ++l) {
      std::memset(kv.bytes() + ((size_t)l * kPhysPages + hole_phys) * pw_kv, kStaleByte, pw_kv);
      std::memset(key.bytes() + ((size_t)l * kPhysPages + hole_phys) * pw_key, kStaleByte, pw_key);
    }
    GuardedBuf<float> sc((size_t)kLayers * kTotalRows * kScratchWords, fill);
    GuardedBuf<int32_t> sel((size_t)kLayers * kTopK, kGuardByte);
    const int32_t edge_sel[8] = {254, 255, 256, 257, 510, 511, 512, 513};
    for (uint32_t l = 0; l < kLayers; ++l) {
      for (uint32_t k = 0; k < kTopK; ++k) sel.data()[l * kTopK + k] = k < 8u ? edge_sel[k] : -1;
    }
    GuardedBuf<float> attn((size_t)kLayers * kAttnWords, fill);

    launch_append(in_rows, kv, key, sc, pt, kPhysPages, kCapTokens, 254u, 1029u, 4u);
    launch_append(in_rows, kv, key, sc, pt, kPhysPages, kCapTokens, 510u, 1033u, 4u);
    launch_attend(kv, sel, pt, kPhysPages, kCapTokens, {0u}, 0u, 1u, 1u, attn);

    const std::string log_kv = reassemble_logical_kv(kv, pt.data(), kPhysPages, kLogicalPages);
    const size_t per_layer = (size_t)kLogicalPages * pw_kv;
    const uint32_t probes[12] = {253u, 254u, 255u, 256u, 257u, 258u, 509u, 510u, 511u, 512u, 513u, 514u};
    std::string body;
    for (uint32_t l = 0; l < kLayers; ++l) {
      for (uint32_t p : probes) body.append(log_kv.data() + l * per_layer + (size_t)p * 32u, 32u);
    }
    for (uint32_t l = 0; l < kLayers; ++l)
      body.append(reinterpret_cast<const char*>(kv.bytes() + ((size_t)l * kPhysPages + hole_phys) * pw_kv), pw_kv);
    for (uint32_t l = 0; l < kLayers; ++l) {
      for (uint32_t sp : spares)
        body.append(reinterpret_cast<const char*>(kv.bytes() + ((size_t)l * kPhysPages + sp) * pw_kv), pw_kv);
    }
    body.append(reinterpret_cast<const char*>(attn.bytes()), (size_t)kLayers * 16u);
    for (uint32_t l = 0; l < kLayers; ++l)
      body.append(reinterpret_cast<const char*>(sc.bytes() + ((size_t)l * kTotalRows + 1029u) * 16u), 8u * 16u);
    write_framed(captured, sc.prefix(), body, attn.suffix());
  }

  /* Case 4: Full 256-entry table high-entry control (entry 0 -> phys 2, 1..254 -> 0xFFFFFFFF, entry 255 -> phys 1). */
  {
    GuardedBuf<uint32_t> pt(kTableEntries, kGuardByte);
    for (uint32_t i = 0; i < kTableEntries; ++i) pt.data()[i] = kPageUnmapped;
    pt.data()[0] = 2u;
    pt.data()[255] = 1u;

    GuardedBuf<float> kv((size_t)kLayers * kPhysPagesHigh * kPageTokens * kKvWords, kGuardByte);
    GuardedBuf<float> key((size_t)kLayers * kPhysPagesHigh * kPageTokens * kKeyWords, kGuardByte);
    GuardedBuf<float> sc((size_t)kLayers * kTotalRows * kScratchWords, fill);
    GuardedBuf<int32_t> sel((size_t)kLayers * kTopK, kGuardByte);
    const int32_t high_sel[7] = {0, 256, 32768, 65279, 65534, 65535, 65536};
    for (uint32_t l = 0; l < kLayers; ++l) {
      for (uint32_t k = 0; k < kTopK; ++k) sel.data()[l * kTopK + k] = k < 7u ? high_sel[k] : -1;
    }
    GuardedBuf<float> attn((size_t)kLayers * kAttnWords, fill);

    launch_append(in_rows, kv, key, sc, pt, kPhysPagesHigh, kCapTokensHigh, 0u, 1040u, 1u);
    launch_append(in_rows, kv, key, sc, pt, kPhysPagesHigh, kCapTokensHigh, 65534u, 1037u, 3u);
    launch_attend(kv, sel, pt, kPhysPagesHigh, kCapTokensHigh, {0u}, 0u, 1u, 1u, attn);

    std::string body;
    const uint32_t spots[6][2] = {{2u, 0u}, {2u, 1u}, {1u, 253u}, {1u, 254u}, {1u, 255u}, {1u, 0u}};
    for (uint32_t l = 0; l < kLayers; ++l) {
      const uint8_t* base = kv.bytes() + (size_t)l * kPhysPagesHigh * pw_kv;
      for (const auto& s : spots) {
        body.append(reinterpret_cast<const char*>(base + ((size_t)s[0] * kPageTokens + s[1]) * 32u), 32u);
      }
    }
    for (uint32_t l = 0; l < kLayers; ++l) {
      for (uint32_t sp : {0u, 3u})
        body.append(reinterpret_cast<const char*>(kv.bytes() + ((size_t)l * kPhysPagesHigh + sp) * pw_kv), pw_kv);
    }
    body.append(reinterpret_cast<const char*>(attn.bytes()), (size_t)kLayers * 16u);
    for (uint32_t l = 0; l < kLayers; ++l)
      body.append(reinterpret_cast<const char*>(sc.bytes() + ((size_t)l * kTotalRows + 1037u) * 16u), 4u * 16u);
    write_framed(captured, sc.prefix(), body, attn.suffix());
  }

  if (std::memcmp(in_rows.bytes(), given.data(), kRowsBytes) != 0) fail("input rows changed");
  in_rows.verify_guards("in_rows");
  captured.close();
  if (!captured) fail("cannot write output");
  return 0;
}
