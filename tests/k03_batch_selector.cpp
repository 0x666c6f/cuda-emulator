/* k03_batch_selector.cpp: Multi-format K03 batch-selector boundary, decode fallback, and refusal witness
 * (`MXFP8_T16`, `INT4G32_T16` u4/u4_rows_smem/wide-K/non-u4, and `RAW_BF16`) for `sparkplug-cuda-emulator`.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Links against a separate selector translation unit built from `tests/k03_batch_selector.h` (plus an optional
 * strong-stub companion TU in ODR verification mode); defines neither `spk_linear_batch_takes` nor
 * `spk_linear_batch` here so link-time symbol resolution and adapter-level refusal are exercised directly.
 */
#define SPK_L2HINT_K03 0
#include <cuda_emu.h> /* adapters/sparkplug/cuda_emu.h */

#include "api.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

void k03_selector_unit_require_build();

namespace {

constexpr size_t kRegion = 128u << 10;
alignas(128) thread_local uint32_t smem[kRegion / 4u];
alignas(128) thread_local float part[kRegion / 4u];

struct K03LaunchRecord {
  const void* fn_ptr;
  const char* tag;
  uint32_t grid_x, grid_y, grid_z;
  uint32_t block_x, block_y, block_z;
  uint64_t shared_bytes;
};

static thread_local std::vector<K03LaunchRecord> g_launches;

template <class... K, class... A>
void k03_record_and_launch(SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem_bytes, A&&... args) {
  K03LaunchRecord rec = {
      (const void*)kernel, "unknown", grid.x, grid.y, grid.z, block.x, block.y, block.z, (uint64_t)smem_bytes,
  };
  g_launches.push_back(rec);
  emu::launch(rt, kernel, grid, block, smem_bytes, std::forward<A>(args)...);
}

SpkStatus k03_record_launched(SpkRt*, const char* what) {
  if (!g_launches.empty()) g_launches.back().tag = what;
  return SPK_OK;
}

}  // namespace

#undef spk_launch
#define spk_launch k03_record_and_launch
#define spk_launched k03_record_launched

#include "k03_linear.cu"

#undef spk_launch
#define spk_launch emu::launch
#undef spk_launched

#include "k03_small_m.cu"

bool spk_linear_fp8_takes(const SpkLinearArgs*) { return false; }
SpkStatus spk_linear_fp8(SpkRt* rt, const SpkLinearArgs*) {
  return spk_fail(rt, SPK_E_UNSUPPORTED, "the FP8 kernels are not here");
}

namespace {

const char* resolve_kernel_name(const K03LaunchRecord& r) {
  if (r.fn_ptr == (const void*)(&k_linear_decode<W_MXFP8>)) return "k_linear_decode<W_MXFP8>";
  if (r.fn_ptr == (const void*)(&k_linear_decode<W_INT4>)) return "k_linear_decode<W_INT4>";
  if (r.fn_ptr == (const void*)(&k_linear_decode_bf16)) return "k_linear_decode_bf16";
  if (r.fn_ptr == (const void*)(&k_linear_u4)) return "k_linear_u4";
  return r.tag;
}

void require(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "k03_batch_selector FAIL: %s\n", msg);
    std::exit(1);
  }
}

uint64_t splitmix64_like(uint64_t i) {
  uint64_t x = i + 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

uint16_t host_f32_to_bf16(float x) {
  uint32_t b = emu::bits<uint32_t>(x);
  if ((b & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((b >> 16) | 0x0040u);
  const uint32_t lsb = (b >> 16) & 1u;
  return (uint16_t)((b + 0x7FFFu + lsb) >> 16);
}

struct GuardedBuf {
  static constexpr uint8_t kGuard = 0x3Cu;
  static constexpr size_t kLine = 128u;
  std::vector<uint8_t> raw;
  size_t off = 0;
  size_t len = 0;

  explicit GuardedBuf(size_t n, uint8_t fill = kGuard) : len(n) {
    const size_t body = ((n + kLine - 1u) / kLine) * kLine;
    raw.assign(kLine + body + kLine + kLine, kGuard);
    uintptr_t p = (uintptr_t)raw.data();
    size_t align_pad = (kLine - (p % kLine)) % kLine;
    off = align_pad + kLine;
    std::memset(raw.data() + off, fill, n);
  }
  uint8_t* ptr() { return raw.data() + off; }
  const uint8_t* ptr() const { return raw.data() + off; }
  bool front_intact() const {
    for (size_t i = off - kLine; i < off; ++i)
      if (raw[i] != kGuard) return false;
    return true;
  }
  bool back_intact() const {
    for (size_t i = off + len; i < off + len + kLine; ++i)
      if (raw[i] != kGuard) return false;
    return true;
  }
  bool all_equal(uint8_t b) const {
    const uint8_t* p = ptr();
    for (size_t i = 0; i < len; ++i)
      if (p[i] != b) return false;
    return true;
  }
};

uint64_t mxfp8_tile_stride(uint64_t k) {
  const uint64_t groups = k / 32ull;
  return ((groups * 528ull + 127ull) / 128ull) * 128ull;
}

uint64_t int4_tile_stride(uint64_t k) {
  const uint64_t groups = k / 32ull;
  return ((groups * 296ull + 127ull) / 128ull) * 128ull;
}

uint64_t weight_stride(uint32_t fmt, uint32_t k) {
  if (fmt == SPK_FMT_MXFP8_T16) return mxfp8_tile_stride(k);
  if (fmt == SPK_FMT_INT4G32_T16) return int4_tile_stride(k);
  return (uint64_t)k * 2ull;
}

size_t weight_bytes(uint32_t fmt, uint32_t n, uint32_t k) {
  if (fmt == SPK_FMT_RAW_BF16) return (size_t)n * k * 2u;
  return (size_t)((n + 15u) / 16u) * (size_t)weight_stride(fmt, k);
}

struct LinearFixture {
  uint32_t fmt, n, k, max_rows;
  GuardedBuf w;
  GuardedBuf x;
  GuardedBuf add;

  LinearFixture(uint32_t fmt_, uint32_t n_, uint32_t k_, uint32_t max_rows_, uint64_t salt)
      : fmt(fmt_),
        n(n_),
        k(k_),
        max_rows(max_rows_),
        w(weight_bytes(fmt_, n_, k_)),
        x((size_t)max_rows_ * k_ * 2u),
        add((size_t)max_rows_ * n_ * 2u) {
    if (fmt == SPK_FMT_MXFP8_T16) {
      const size_t stride = (size_t)mxfp8_tile_stride(k_);
      const size_t codes = (size_t)k_ * 16u;
      for (size_t i = 0; i < w.len; ++i) {
        const uint64_t h = splitmix64_like(salt ^ 0x3F8ull ^ (uint64_t)i);
        if (i % stride < codes) {
          const uint8_t b = (uint8_t)h;
          w.ptr()[i] = (b & 0x7Fu) == 0x7Fu ? 0x3Cu : b;
        } else {
          w.ptr()[i] = (uint8_t)(118u + (h % 6u));
        }
      }
    } else if (fmt == SPK_FMT_INT4G32_T16) {
      const size_t groups = k_ / 32u;
      const size_t stride = (size_t)int4_tile_stride(k_);
      const size_t tiles = (n_ + 15u) / 16u;
      std::memset(w.ptr(), 0, w.len);
      for (size_t tl = 0; tl < tiles; ++tl) {
        uint8_t* tbase = w.ptr() + tl * stride;
        for (size_t i = 0; i < groups * 256u; ++i) {
          tbase[i] = (uint8_t)splitmix64_like(salt ^ (uint64_t)(tl * 8191u + i));
        }
        uint16_t* sc = (uint16_t*)(tbase + groups * 256u);
        for (size_t i = 0; i < groups * 16u; ++i) {
          const uint64_t h = splitmix64_like(salt ^ 0x55AAull ^ (uint64_t)(tl * 131u + i));
          const float sv = 0.03125f * (float)(1u + (h % 8u));
          sc[i] = host_f32_to_bf16(sv);
        }
        uint64_t* zp = (uint64_t*)(tbase + groups * 288u);
        for (size_t g = 0; g < groups; ++g) {
          zp[g] = 0x8888888888888888ull ^ (splitmix64_like(salt ^ (uint64_t)(tl * 17u + g)) & 0x1111111111111111ull);
        }
      }
    } else {
      for (size_t i = 0; i < (size_t)n_ * k_; ++i) {
        const uint64_t h = splitmix64_like(salt ^ 0xBF16ull ^ (uint64_t)i);
        const float wv = ((float)(h % 4001ull) - 2000.0f) / 16000.0f;
        const uint16_t bf = host_f32_to_bf16(wv);
        std::memcpy(w.ptr() + 2u * i, &bf, 2);
      }
    }

    for (size_t i = 0; i < (size_t)max_rows_ * k_; ++i) {
      const uint64_t h = splitmix64_like(salt ^ ((uint64_t)i * 31ull + 7ull));
      const float v = ((float)(h % 20001ull) - 10000.0f) / 10000.0f;
      const float act = v * v * v * (((h >> 40) & 63ull) == 0ull ? 24.0f : 3.0f);
      const uint16_t bf = host_f32_to_bf16(act);
      std::memcpy(x.ptr() + 2u * i, &bf, 2);
    }
    for (size_t i = 0; i < (size_t)max_rows_ * n_; ++i) {
      const uint64_t h = splitmix64_like(77ull ^ ((uint64_t)i * 31ull + 7ull));
      const float v = ((float)(h % 20001ull) - 10000.0f) / 10000.0f;
      const float act = v * v * v * (((h >> 40) & 63ull) == 0ull ? 24.0f : 3.0f);
      const uint16_t bf = host_f32_to_bf16(act);
      std::memcpy(add.ptr() + 2u * i, &bf, 2);
    }
  }
};

size_t elem_bytes(uint32_t epilogue) { return epilogue == SPK_EPI_F32 ? 4u : 2u; }

struct CallResult {
  SpkStatus status;
  std::string err;
  bool batch_takes;
  std::vector<K03LaunchRecord> launches;
  GuardedBuf y;
};

SpkLinearArgs make_args(
    const LinearFixture& f,
    GuardedBuf& y,
    const GuardedBuf& ctl,
    uint32_t rows,
    uint32_t epilogue,
    uint32_t ksplit,
    bool commit_mode,
    uint32_t first_row_off,
    bool pass_add,
    uint32_t override_n) {
  const uint32_t n = override_n ? override_n : f.n;
  SpkLinearArgs a = {};
  a.w.dev = f.w.ptr();
  a.w.bytes = f.w.len;
  a.w.format = f.fmt;
  a.w.n = n;
  a.w.k = f.k;
  a.w.stride_bytes = weight_stride(f.fmt, f.k);
  a.x = f.x.ptr() + (size_t)first_row_off * f.k * 2u;
  a.y = y.ptr();
  a.add = pass_add ? (f.add.ptr() + (size_t)first_row_off * n * 2u) : nullptr;
  a.ctl = (const SpkStepCtl*)ctl.ptr();
  a.wht_sign_mask = 0x9A3C51F077E20B6Dull;
  a.clamp = 16.0f;
  a.epilogue = epilogue;
  a.rows = rows;
  a.row_sel = commit_mode ? SPK_ROWS_COMMIT : SPK_ROWS_ALL;
  a.ksplit = ksplit;
  return a;
}

bool query_selector_only(
    const LinearFixture& f,
    uint32_t rows,
    uint32_t epilogue,
    uint32_t ksplit,
    bool commit_mode = false) {
  GuardedBuf y(16u, 0x11u);
  SpkStepCtl ctl_val = {};
  GuardedBuf ctl(sizeof(SpkStepCtl), 0u);
  std::memcpy(ctl.ptr(), &ctl_val, sizeof(SpkStepCtl));
  SpkLinearArgs a = make_args(f, y, ctl, rows, epilogue, ksplit, commit_mode, 0u, true, 0u);
  return spk_linear_batch_takes(&a);
}

CallResult run_decode(
    SpkRt* rt,
    const LinearFixture& f,
    uint32_t rows,
    uint32_t epilogue,
    uint32_t ksplit,
    bool commit_mode = false,
    uint32_t commit_row = 0u,
    uint32_t first_row_off = 0u,
    bool pass_add = true,
    uint32_t override_n = 0u) {
  const uint32_t n = override_n ? override_n : f.n;
  require(first_row_off + rows <= f.max_rows, "fixture row slice out of bounds");
  CallResult res{SPK_OK, "", false, {}, GuardedBuf((size_t)rows * n * elem_bytes(epilogue), 0x11u)};
  SpkStepCtl ctl_val = {};
  ctl_val.commit_row = commit_row;
  GuardedBuf ctl(sizeof(SpkStepCtl), 0u);
  std::memcpy(ctl.ptr(), &ctl_val, sizeof(SpkStepCtl));
  SpkLinearArgs a = make_args(f, res.y, ctl, rows, epilogue, ksplit, commit_mode, first_row_off, pass_add, override_n);

  res.batch_takes = spk_linear_batch_takes(&a);
  g_launches.clear();
  rt->err[0] = '\0';
  emu::shared_region(smem, kRegion);
  emu::weights(a.w.dev, a.w.bytes);
  res.status = spk_k_linear_decode(rt, &a);
  res.err = rt->err;
  res.launches = g_launches;
  require(f.w.front_intact() && f.w.back_intact(), "weight guard corrupted");
  require(f.x.front_intact() && f.x.back_intact(), "input guard corrupted");
  require(ctl.front_intact() && ctl.back_intact(), "ctl guard corrupted");
  require(res.y.front_intact() && res.y.back_intact(), "output guard corrupted");
  return res;
}

std::vector<uint8_t> run_small(SpkRt* rt, const LinearFixture& f, uint32_t rows, uint32_t epilogue, uint32_t slices) {
  GuardedBuf y((size_t)rows * f.n * elem_bytes(epilogue), 0x11u);
  GuardedBuf scratch((size_t)rows * f.n * 4u, 0x55u);
  SpkStepCtl ctl_val = {};
  GuardedBuf ctl(sizeof(SpkStepCtl), 0u);
  std::memcpy(ctl.ptr(), &ctl_val, sizeof(SpkStepCtl));
  SpkLinearArgs a = make_args(f, y, ctl, rows, epilogue, 0u, false, 0u, true, 0u);
  SpkSmallCut cut = {slices, 1u, 0u, rows, scratch.ptr()};
  emu::shared_region(part, kRegion);
  emu::weights(a.w.dev, a.w.bytes);
  const SpkStatus st = spk_small_linear(rt, &a, &cut);
  require(st == SPK_OK, "spk_small_linear failed");
  require(y.front_intact() && y.back_intact() && scratch.front_intact() && scratch.back_intact(), "small guard corrupted");
  return std::vector<uint8_t>(y.ptr(), y.ptr() + y.len);
}

void write_file_bytes(const std::string& path, const void* data, size_t n) {
  FILE* fp = std::fopen(path.c_str(), "wb");
  require(fp != nullptr, "cannot open output file");
  require(std::fwrite(data, 1, n, fp) == n, "short write");
  std::fclose(fp);
}

void print_call_json(FILE* fp, const CallResult& c) {
  std::fprintf(fp,
               "{\"status\":%d,\"err\":\"%s\",\"batch_takes\":%s,\"output_bytes\":%zu,\"first_byte\":%u,\"all_17\":%s,"
               "\"front_guard\":%s,\"back_guard\":%s,\"launches\":[",
               (int)c.status,
               c.err.c_str(),
               c.batch_takes ? "true" : "false",
               c.y.len,
               c.y.len ? (unsigned)c.y.ptr()[0] : 0u,
               c.y.all_equal(0x11u) ? "true" : "false",
               c.y.front_intact() ? "true" : "false",
               c.y.back_intact() ? "true" : "false");
  for (size_t i = 0; i < c.launches.size(); ++i) {
    const auto& l = c.launches[i];
    std::fprintf(fp,
                 "%s{\"kernel\":\"%s\",\"tag\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"shared_bytes\":%llu}",
                 i ? "," : "",
                 resolve_kernel_name(l),
                 l.tag,
                 l.grid_x,
                 l.grid_y,
                 l.grid_z,
                 l.block_x,
                 l.block_y,
                 l.block_z,
                 (unsigned long long)l.shared_bytes);
  }
  std::fprintf(fp, "]}");
}

}  // namespace

int main(int argc, char** argv) {
  require(argc == 3, "usage: k03_batch_selector <mode> <out_dir>");
  const std::string mode = argv[1];
  const std::string out_dir = argv[2];
  const bool is_fixed = (mode == "fixed" || mode == "paired_strong_stub");

  emu::require_build();
  k03_selector_unit_require_build();
  SpkRt* rt = emu::runtime(48);

  FILE* rep = std::fopen((out_dir + "/obs_" + mode + ".json").c_str(), "wb");
  require(rep != nullptr, "cannot open obs json");
  std::fprintf(rep, "{\n  \"mode\": \"%s\",\n", mode.c_str());

  /* Suite A: MXFP8_T16 [64, 512], ksplit=8, SPK_EPI_F32, rows = 1..33 complete boundary sweep. */
  LinearFixture fA(SPK_FMT_MXFP8_T16, 64, 512, 33, 579ull);
  if (mode == "fixed") {
    write_file_bytes(out_dir + "/suiteA_w.bin", fA.w.ptr(), fA.w.len);
    write_file_bytes(out_dir + "/suiteA_x33.bin", fA.x.ptr(), fA.x.len);
    write_file_bytes(out_dir + "/suiteA_add33.bin", fA.add.ptr(), fA.add.len);
  }

  std::vector<std::vector<uint8_t>> alone_rows(8);
  if (is_fixed) {
    for (uint32_t r = 0; r < 8u; ++r) {
      CallResult single = run_decode(rt, fA, 1u, SPK_EPI_F32, 8u, false, 0u, r);
      require(single.status == SPK_OK && single.launches.size() == 1u, "MXFP8 single row status/launch");
      alone_rows[r].assign(single.y.ptr(), single.y.ptr() + single.y.len);
    }
  }

  std::fprintf(rep, "  \"suite_a_mxfp8_rows_1_to_33\": {\n");
  const uint32_t dump_rows[] = {1u, 8u, 9u, 16u, 24u, 32u, 33u};
  auto should_dump = [&](uint32_t r) {
    for (uint32_t d : dump_rows)
      if (d == r) return true;
    return false;
  };
  for (uint32_t rows = 1u; rows <= 33u; ++rows) {
    if (!is_fixed && !should_dump(rows)) continue;
    CallResult c = run_decode(rt, fA, rows, SPK_EPI_F32, 8u);
    if (should_dump(rows)) {
      write_file_bytes(out_dir + "/suiteA_out_r" + std::to_string(rows) + "_" + mode + ".bin", c.y.ptr(), c.y.len);
    }
    if (is_fixed) {
      if (rows <= 8u) {
        require(c.status == SPK_OK && !c.batch_takes && c.launches.size() == 1u, "MXFP8 rows 1..8 must run 1 decode");
        for (uint32_t r = 0; r < rows; ++r) {
          require(std::memcmp(c.y.ptr() + (size_t)r * 256u, alone_rows[r].data(), 256u) == 0, "MXFP8 window row != alone");
        }
      } else if (rows <= 32u) {
        require(c.batch_takes, "MXFP8 rows 9..32 must select batch");
        require((int)c.status == 2 && c.err == "the batch kernels are not here", "MXFP8 rows 9..32 must return status=2");
        require(c.launches.empty(), "MXFP8 rows 9..32 must run 0 launches");
        require(c.y.ptr()[0] == 17u && c.y.all_equal(17u), "MXFP8 rows 9..32 must write 0 bytes");
      } else {
        require(!c.batch_takes && c.status == SPK_OK && c.launches.size() == 5u, "MXFP8 row 33 must run 5 decode launches");
      }
    }
    std::fprintf(rep, "    \"%u\": ", rows);
    print_call_json(rep, c);
    std::fprintf(rep, "%s\n", rows == 33u ? "" : ",");
  }
  std::fprintf(rep, "  },\n");

  /* Suite B: MXFP8_T16 sub-9-row shared-memory overflow boundary [64, 8192], ksplit=2. */
  LinearFixture fB(SPK_FMT_MXFP8_T16, 64, 8192, 6, 913ull);
  if (mode == "fixed") {
    write_file_bytes(out_dir + "/suiteB_w.bin", fB.w.ptr(), fB.w.len);
    write_file_bytes(out_dir + "/suiteB_x6.bin", fB.x.ptr(), fB.x.len);
  }
  std::fprintf(rep, "  \"suite_b_mxfp8_smem_boundary\": {\n");
  for (uint32_t rows : {4u, 5u, 6u}) {
    CallResult c = run_decode(rt, fB, rows, SPK_EPI_F32, 2u);
    write_file_bytes(out_dir + "/suiteB_out_r" + std::to_string(rows) + "_" + mode + ".bin", c.y.ptr(), c.y.len);
    if (is_fixed) {
      if (rows <= 5u) require(c.status == SPK_OK && !c.batch_takes && c.launches.size() == 1u, "Suite B rows 4..5 green");
      else require(c.batch_takes && (int)c.status == 2 && c.launches.empty() && c.y.all_equal(17u), "Suite B row 6 refusal");
    }
    std::fprintf(rep, "    \"%u\": ", rows);
    print_call_json(rep, c);
    std::fprintf(rep, "%s\n", rows == 6u ? "" : ",");
  }
  std::fprintf(rep, "  },\n");

  /* Suite C: Exact SPK_LINEAR_PARTS_BYTES (4,718,592 B) capacity boundary [49152, 32], ks=1. */
  LinearFixture fC(SPK_FMT_MXFP8_T16, 49152, 32, 25, 1234ull);
  CallResult c24 = run_decode(rt, fC, 24u, SPK_EPI_F32, 0u);
  CallResult c25 = run_decode(rt, fC, 25u, SPK_EPI_F32, 0u);
  if (is_fixed) {
    require(c24.batch_takes && (int)c24.status == 2 && c24.launches.empty() && c24.y.all_equal(17u), "Suite C r=24 refusal");
    require(!c25.batch_takes && c25.status == SPK_OK && c25.launches.size() == 4u, "Suite C r=25 4-launch green");
    if (mode == "fixed") {
      write_file_bytes(out_dir + "/suiteC_out_r25_row0_fixed.bin", c25.y.ptr(), 256u);
      write_file_bytes(out_dir + "/suiteC_out_r25_row24_fixed.bin", c25.y.ptr() + (size_t)24u * 49152u * 4u, 256u);
    }
  }
  std::fprintf(rep, "  \"suite_c_parts_limit\": {\n    \"24\": ");
  print_call_json(rep, c24);
  std::fprintf(rep, ",\n    \"25\": ");
  print_call_json(rep, c25);
  std::fprintf(rep, "\n  },\n");

  /* Suite E: SPK_FMT_INT4G32_T16 selector & refusal coverage (u4 normal, u4 wide-K u4_rows_smem, and non-u4). */
  LinearFixture fE_u4(SPK_FMT_INT4G32_T16, 64, 1536, 33, 2001ull);
  LinearFixture fE_wide(SPK_FMT_INT4G32_T16, 64, 8704, 5, 2002ull);
  LinearFixture fE_non_u4(SPK_FMT_INT4G32_T16, 64, 736, 33, 2003ull);

  /* E1: u4==true [64, 1536]: rows 1..4 predicate false, rows 5..32 live refusal status=2, row 33 & commit predicate false. */
  bool e1_pred_1_to_4_all_false = true;
  for (uint32_t r = 1u; r <= 4u; ++r) {
    if (query_selector_only(fE_u4, r, SPK_EPI_F32, 0u, false)) e1_pred_1_to_4_all_false = false;
  }
  const bool e1_pred_r33 = query_selector_only(fE_u4, 33u, SPK_EPI_F32, 0u, false);
  const bool e1_pred_commit9 = query_selector_only(fE_u4, 9u, SPK_EPI_F32, 0u, true);
  CallResult e1_r5 = (mode == "fault_false_stub" || mode == "fault_naive_9to32")
                         ? CallResult{SPK_OK, "", query_selector_only(fE_u4, 5u, SPK_EPI_F32, 0u), {}, GuardedBuf(16u, 0x11u)}
                         : run_decode(rt, fE_u4, 5u, SPK_EPI_F32, 0u);
  if (is_fixed) {
    require(e1_pred_1_to_4_all_false && !e1_pred_r33 && !e1_pred_commit9, "INT4 u4 predicate 1..4/33/commit");
    for (uint32_t r = 5u; r <= 32u; ++r) {
      CallResult cr = run_decode(rt, fE_u4, r, SPK_EPI_F32, 0u);
      require(cr.batch_takes && (int)cr.status == 2 && cr.launches.empty() && cr.y.all_equal(17u), "INT4 u4 rows 5..32 refusal");
    }
    /* WHT64_HALF forces u4 == false even at K=1536: rows=5..8 become false (decode), rows=9..32 remain true (batch). */
    require(!query_selector_only(fE_u4, 8u, SPK_EPI_WHT64_HALF, 0u, false), "INT4 WHT64 rows=8 must not select batch");
    CallResult e1_wht9 = run_decode(rt, fE_u4, 9u, SPK_EPI_WHT64_HALF, 0u);
    require(e1_wht9.batch_takes && (int)e1_wht9.status == 2 && e1_wht9.launches.empty() && e1_wht9.y.all_equal(17u), "INT4 WHT64 rows=9 refusal");
  }

  /* E2: u4==true wide-K [64, 8704] (groups=272): u4_rows_smem(2)=91904 <= 98304 (false) vs u4_rows_smem(3)=169600 > 98304 (true, status=2). */
  const bool e2_r1 = query_selector_only(fE_wide, 1u, SPK_EPI_F32, 0u);
  const bool e2_r2 = query_selector_only(fE_wide, 2u, SPK_EPI_F32, 0u);
  const bool e2_r3_takes = query_selector_only(fE_wide, 3u, SPK_EPI_F32, 0u);
  if (is_fixed) {
    require(!e2_r1 && !e2_r2 && e2_r3_takes, "INT4 wide-K u4_rows_smem boundary r2 vs r3");
    for (uint32_t r : {3u, 4u}) {
      CallResult cw = run_decode(rt, fE_wide, r, SPK_EPI_F32, 0u);
      require(cw.batch_takes && (int)cw.status == 2 && cw.launches.empty() && cw.y.all_equal(17u), "INT4 wide-K r=3,4 refusal");
    }
  }

  /* E3: u4==false [64, 736] (groups=23 % 16 != 0): live execution across rows 1, 8, 9, 32, 33. */
  CallResult e3_r8 = run_decode(rt, fE_non_u4, 8u, SPK_EPI_F32, 8u);
  CallResult e3_r9 = run_decode(rt, fE_non_u4, 9u, SPK_EPI_F32, 8u);
  CallResult e3_r32 = run_decode(rt, fE_non_u4, 32u, SPK_EPI_F32, 8u);
  CallResult e3_r33 = run_decode(rt, fE_non_u4, 33u, SPK_EPI_F32, 8u);
  if (is_fixed) {
    require(!e3_r8.batch_takes && e3_r8.status == SPK_OK && e3_r8.launches.size() == 1u, "INT4 non-u4 r=8 green");
    require(std::strcmp(resolve_kernel_name(e3_r8.launches[0]), "k_linear_decode<W_INT4>") == 0, "INT4 non-u4 kernel name");
    for (uint32_t r = 0; r < 8u; ++r) {
      CallResult s1 = run_decode(rt, fE_non_u4, 1u, SPK_EPI_F32, 8u, false, 0u, r);
      require(std::memcmp(e3_r8.y.ptr() + (size_t)r * 256u, s1.y.ptr(), 256u) == 0, "INT4 non-u4 window != alone");
    }
    require(e3_r9.batch_takes && (int)e3_r9.status == 2 && e3_r9.launches.empty() && e3_r9.y.all_equal(17u), "INT4 non-u4 r=9 refusal");
    require(e3_r32.batch_takes && (int)e3_r32.status == 2 && e3_r32.launches.empty() && e3_r32.y.all_equal(17u), "INT4 non-u4 r=32 refusal");
    require(!e3_r33.batch_takes && e3_r33.status == SPK_OK && e3_r33.launches.size() == 5u, "INT4 non-u4 r=33 5-launch green");
  }
  std::fprintf(rep,
               "  \"suite_e_int4_branches\": {\"u4_r1_to_4_all_false\":%s,\"u4_r5_takes\":%s,\"u4_r33_takes\":%s,"
               "\"wide_k8704_r2_takes\":%s,\"wide_k8704_r3_takes\":%s,\"non_u4_r8\":",
               e1_pred_1_to_4_all_false ? "true" : "false",
               e1_r5.batch_takes ? "true" : "false",
               e1_pred_r33 ? "true" : "false",
               e2_r2 ? "true" : "false",
               e2_r3_takes ? "true" : "false");
  print_call_json(rep, e3_r8);
  std::fprintf(rep, ",\"non_u4_r9\":");
  print_call_json(rep, e3_r9);
  std::fprintf(rep, ",\"non_u4_r32\":");
  print_call_json(rep, e3_r32);
  std::fprintf(rep, ",\"non_u4_r33\":");
  print_call_json(rep, e3_r33);
  std::fprintf(rep, "},\n");

  /* Suite F: SPK_FMT_RAW_BF16 [64, 256], SPK_EPI_F32: never selects batch across rows 1..33; dispatches k_linear_decode_bf16. */
  LinearFixture fF(SPK_FMT_RAW_BF16, 64, 256, 33, 3001ull);
  if (mode == "fixed") {
    write_file_bytes(out_dir + "/suiteF_bf16_w.bin", fF.w.ptr(), fF.w.len);
    write_file_bytes(out_dir + "/suiteF_bf16_x33.bin", fF.x.ptr(), fF.x.len);
  }
  std::fprintf(rep, "  \"suite_f_raw_bf16\": {\n");
  const uint32_t bf16_rows[] = {1u, 4u, 8u, 9u, 16u, 24u, 32u, 33u};
  for (size_t bi = 0; bi < sizeof(bf16_rows) / sizeof(bf16_rows[0]); ++bi) {
    const uint32_t r = bf16_rows[bi];
    CallResult cb = run_decode(rt, fF, r, SPK_EPI_F32, 0u);
    if (mode == "fixed" && (r == 1u || r == 8u || r == 9u || r == 32u || r == 33u)) {
      write_file_bytes(out_dir + "/suiteF_bf16_out_r" + std::to_string(r) + "_fixed.bin", cb.y.ptr(), cb.y.len);
    }
    if (is_fixed) {
      const size_t want_l = (r + 7u) / 8u;
      require(!cb.batch_takes && cb.status == SPK_OK && cb.launches.size() == want_l, "RAW_BF16 must never select batch");
      require(std::strcmp(resolve_kernel_name(cb.launches[0]), "k_linear_decode_bf16") == 0, "RAW_BF16 kernel name");
    }
    std::fprintf(rep, "    \"%u\": ", r);
    print_call_json(rep, cb);
    std::fprintf(rep, "%s\n", bi + 1u == sizeof(bf16_rows) / sizeof(bf16_rows[0]) ? "" : ",");
  }
  std::fprintf(rep, "  }");

  if (mode == "fixed") {
    /* Suite D: All 6 epilogues at rows=8 (green) vs rows=9 & rows=32 (refusal), commit_row, and invalid-arg guards. */
    const uint32_t all_epis[6] = {
        SPK_EPI_F32, SPK_EPI_NONE, SPK_EPI_CLAMPED_RELU2_BF16, SPK_EPI_ADD_BF16, SPK_EPI_HALF, SPK_EPI_WHT64_HALF,
    };
    const char* epi_names[6] = {"f32", "bf16", "relu2", "add", "half", "wht64"};
    std::fprintf(rep, ",\n  \"suite_d_epilogues\": {\n");
    for (int ei = 0; ei < 6; ++ei) {
      const uint32_t epi = all_epis[ei];
      CallResult g8 = run_decode(rt, fA, 8u, epi, 8u);
      require(g8.status == SPK_OK && !g8.batch_takes && g8.launches.size() == 1u, "epi rows=8 green");
      if (epi != SPK_EPI_WHT64_HALF) {
        std::vector<uint8_t> small_want = run_small(rt, fA, 8u, epi, 8u);
        require(std::memcmp(g8.y.ptr(), small_want.data(), g8.y.len) == 0, "epi rows=8 != spk_small_linear");
      }
      write_file_bytes(out_dir + "/suiteD_epi_" + epi_names[ei] + "_r8.bin", g8.y.ptr(), g8.y.len);

      CallResult r9 = run_decode(rt, fA, 9u, epi, 8u);
      CallResult r32 = run_decode(rt, fA, 32u, epi, 8u);
      require(r9.batch_takes && (int)r9.status == 2 && r9.launches.empty() && r9.y.all_equal(17u), "epi rows=9 refusal");
      require(r32.batch_takes && (int)r32.status == 2 && r32.launches.empty() && r32.y.all_equal(17u), "epi rows=32 refusal");
      std::fprintf(rep, "    \"%s\": {\"r8\": ", epi_names[ei]);
      print_call_json(rep, g8);
      std::fprintf(rep, ", \"r9\": ");
      print_call_json(rep, r9);
      std::fprintf(rep, ", \"r32\": ");
      print_call_json(rep, r32);
      std::fprintf(rep, "}%s\n", ei == 5 ? "" : ",");
    }
    std::fprintf(rep, "  },\n");

    CallResult cm9 = run_decode(rt, fA, 9u, SPK_EPI_F32, 8u, true, 2u);
    CallResult cm32 = run_decode(rt, fA, 32u, SPK_EPI_F32, 8u, true, 31u);
    CallResult alone31 = run_decode(rt, fA, 1u, SPK_EPI_F32, 8u, false, 0u, 31u);
    require(cm9.status == SPK_OK && !cm9.batch_takes && cm9.launches.size() == 1u, "commit_row=2 on rows=9");
    require(std::memcmp(cm9.y.ptr() + 2u * 256u, alone_rows[2].data(), 256u) == 0, "commit_row=2 bytes");
    for (size_t i = 0; i < cm9.y.len; ++i)
      if (i < 2u * 256u || i >= 3u * 256u) require(cm9.y.ptr()[i] == 17u, "commit_row=2 non-selected byte modified");

    require(cm32.status == SPK_OK && !cm32.batch_takes && cm32.launches.size() == 1u, "commit_row=31 on rows=32");
    require(std::memcmp(cm32.y.ptr() + 31u * 256u, alone31.y.ptr(), 256u) == 0, "commit_row=31 bytes");
    for (size_t i = 0; i < 31u * 256u; ++i) require(cm32.y.ptr()[i] == 17u, "commit_row=31 prefix modified");

    CallResult inv_wht = run_decode(rt, fA, 8u, SPK_EPI_WHT64_HALF, 8u, false, 0u, 0u, true, 48u);
    CallResult inv_n = run_decode(rt, fA, 9u, SPK_EPI_F32, 8u, false, 0u, 0u, true, 50u);
    CallResult inv_add = run_decode(rt, fA, 9u, SPK_EPI_ADD_BF16, 8u, false, 0u, 0u, false, 64u);
    require(inv_wht.status == SPK_E_INVALID && inv_wht.launches.empty() && inv_wht.y.all_equal(17u), "inv_wht fail-closed");
    require(inv_n.status == SPK_E_INVALID && !inv_n.batch_takes && inv_n.launches.empty() && inv_n.y.all_equal(17u), "inv_n fail-closed");
    require(inv_add.status == SPK_E_INVALID && inv_add.launches.empty() && inv_add.y.all_equal(17u), "inv_add fail-closed");

    std::fprintf(rep, "  \"suite_d_commit_and_invalid\": {\"commit_r9_row2\": true, \"commit_r32_row31\": true, \"invalid_guards_passed\": 3}\n");
  } else {
    std::fprintf(rep, "\n");
  }

  std::fprintf(rep, "}\n");
  std::fclose(rep);
  return 0;
}
