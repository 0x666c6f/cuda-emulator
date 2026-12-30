// SPDX-License-Identifier: Apache-2.0
#include "setup.h"
#include "fp8.cuh"
#include "sites.inc"

constexpr U rows = 65536, outcols = 128, incols = 16;

__device__ __forceinline__ void emit(U* out, const float x[4]) {
  for (int j = 0; j < 4; ++j) out[j] = __float_as_uint(x[j]);
}
__device__ __forceinline__ void emit(U* out, const int x[4]) {
  for (int j = 0; j < 4; ++j) out[j] = U(x[j]);
}
__device__ __forceinline__ void emit(U* out, uint4 x) {
  out[0] = x.x; out[1] = x.y; out[2] = x.z; out[3] = x.w;
}
__device__ __forceinline__ void emit(U* out, uint64_t x) {
  out[0] = U(x);
  out[1] = U(x >> 32);
}

__global__ void helpers(const U* in, U* results) {
  extern __shared__ __align__(128) U scratch[];
  const U lane = threadIdx.x, i = blockIdx.x * 32 + lane;
  const U* x = in + incols * i;
  U* out = results + i * outcols;
  spk_prefetch_l2(in + incols * blockIdx.x * 32, 32 * incols * 4, lane, 32);
  spk_pdl_entry();

  int d[4];
  k03_batch::mma_m16n8k32_s8s8(d, x, x[4], x[5], int(x[6]), int(x[7]));
  emit(out, d);
  k03_linear::mma_m16n8k64_u4s4(d, x[0], x[1], x[2], x[3], x[4], x[5]);
  emit(out + 4, d);
  k03_linear::mma_m16n8k32_u8s8(d, x[0], x[1], x[2], x[3], x[4], x[5]);
  emit(out + 8, d);
  float c[4];
  k03_linear::mma_bf16(c, x, x[4], x[5]); emit(out + 12, c);
  k03_linear::mma_bf16_acc(c, x + 2, x[6], x[7]); emit(out + 16, c);
  k11_dsa::dsa_mma_bf16(c, x + 4, x[8], x[9]); emit(out + 20, c);
  k11_dsa::mma_bf16_acc(c, x, x[4], x[5]); emit(out + 24, c);
  k06_experts::mma_f16_new(c, x, x[4], x[5]); emit(out + 28, c);
  k06_experts::mma_f16_acc(c, x + 2, x[6], x[7]); emit(out + 32, c);
  k08_prefill::pf_mma_new(c, x + 1, x[5], x[6]); emit(out + 36, c);
  k08_prefill::pf_mma_acc(c, x + 3, x[7], x[8]); emit(out + 40, c);
  mma_m16n8k16(c, x, x + 4); emit(out + 44, c);
  fp8::mma_mxf8_new(c, x, x[4], x[5], x[10], x[11]); emit(out + 48, c);
  fp8::mma_mxf8(c, x + 2, x[6], x[7], x[11], x[10]); emit(out + 52, c);

  out[56] = k08_columns::e2m1_pair(i);
  out[57] = k08_prefill::pf_pair(i);
  out[58] = k11_dsa::e4m3x2_to_f16x2(i);
  out[59] = k11_dsa::e4m3x2_to_bf16x2(i);
  out[60] = k03_linear::gemm_e4m3x2_bf16x2(i);
  out[61] = k03_linear::codes_less_zero(i | (i << 12), 0xc300c300u | ((i >> 8) & 15u) * 65537u);
  const float a = __uint_as_float(i << 16), b = __uint_as_float(x[12]);
  out[62] = pack_f16(a, b);
  out[63] = pack_bf16_finite(a, b);
  out[64] = fp8::pack_e4m3(a, b);

  k08_prefill::pf_ask(x);
  const auto early = spk_l2_policy_evict_first(), late = spk_l2_policy_evict_last();
  emit(out + 65, early);
  emit(out + 67, late);
  out[69] = spk_ld_stream4(x + 1, early);
  emit(out + 70, spk_ld_stream8(x + 2, late));
  emit(out + 72, spk_ld_stream16(x + 4, late));
  emit(out + 76, spk_ld_stream16_early(x, early));
  auto v = spk_ld_stream32(x + 8);
  for (int j = 0; j < 8; ++j) out[80 + j] = v.v[j];
  emit(out + 88, spk_ld_gather16(x + 8, late));
  out[92] = spk_ld_block4(x + 15);
  emit(out + 93, spk_ld_block8(x + 10));
  emit(out + 95, spk_ld_block16(x + 12));
  emit(out + 99, spk_ld_block16_early(x + 4));
  emit(out + 103, spk_ld_keep16(x, late));

  U* dst = scratch + lane * 24;
  cp_async16(dst, x);
  cp_async4(dst + 4, x + 4);
  cp_async4z(dst + 5, x + 5, i % 5);
  k08_prefill::pf_copy8(dst + 6, x + 6);
  cp_commit();
  k07_ring::cp_weights(dst + 8, x + 8);
  k11_dsa::kv_cp_async16z_cg(dst + 12, x + 12, i % 17, late);
  cp_async16z(dst + 16, x, i % 17);
  cp_commit();
  cp_wait<1>();
  for (int j = 0; j < 8; ++j) out[107 + j] = dst[j];
  cp_wait<0>();
  __syncthreads();
  for (int j = 8; j < 20; ++j) out[107 + j] = dst[j];
  U* p = scratch + ((lane * 13 + blockIdx.x) % 32) * 24 + 8;
  U r[6];
  k08_prefill::pf_ldmatrix_x2(r[0], r[1], U(__cvta_generic_to_shared(p)));
  k11_dsa::dsa_ldmatrix_x4(r[2], r[3], r[4], r[5], p + 4);
  out[127] = pack_bf16(a, b);
  for (int j = 0; j < 6; ++j) results[rows * outcols + 6 * i + j] = r[j];
}

__global__ void activation(const U* in, U* out, ClampP scale) {
  for (U j = threadIdx.x; j < rows; j += blockDim.x) {
    const float x = __uint_as_float(j << 16), y = __uint_as_float(in[j]);
    out[j * 4] = clamped_relu2_pair(x, __uint_as_float(~j << 16), scale);
    out[j * 4 + 1] = __float_as_uint(rcp_in_range(j & 1 ? -y : y));
    out[j * 4 + 2] = __float_as_uint(sqrt_in_range(y));
    out[j * 4 + 3] = __float_as_uint(clamp_tanh(x, scale));
  }
}

#ifndef __CUDACC__
alignas(128) thread_local U scratch[32 * 24 + 4096];
#endif

int main() {
  constexpr U first = rows * incols, outputs = rows * (outcols + 6), total = rows * (incols + 10);
  Words input(total);
  U state = 0x9aca1e;
  for (U j = 0; j < 10 * rows; ++j) {
    state = state * 1664525u + 1013904223u;
    input[first + j] = ((67u + j % 160u) << 23) | (state & 0x7fffff);
  }
  constexpr U edge[] = {0, 0x80000000u, 0x7f80ff80u, 0x7fc17f81u, 0x00018001u, 0x7f7fff7fu, 0x7c00fc00u, 0x7e007c01u};
  for (U i = 0; i < rows; ++i) {
    for (U j = 0; j < incols; ++j) {
      U x = step(state);
      if (i / 32 < 8) x = edge[(i / 32 + j) % 8];
      else if (i & 32) {
        if (j < 10) x = 0x38003800u | (x & 0x83ff83ffu);
        if (j == 10 || j == 11) x = 120 + x % 15;
      }
      input[i * incols + j] = x;
    }
  }
  save("helpers.in", input);
  Buffers mem(input, outputs + 40 * rows + 32, first);
#ifdef __CUDACC__
  helpers<<<rows / 32, 32, 32 * 24 * 4>>>(mem.x, mem.y);
  check(cudaGetLastError());
#else
  emu::shared_region(scratch, sizeof(scratch));
  emu::run_grid(rows / 32, 32, 32 * 24 * 4, [&] { helpers(mem.x, mem.y); });
#endif
  for (U i = 0; i < 10; ++i) {
    ClampP scale{};
    if (!scale.set(0.5f * (1u << i))) std::exit(7);
    U *x = mem.x + first + i * rows, *y = mem.y + outputs + 4 * i * rows;
#ifdef __CUDACC__
    activation<<<1, 256>>>(x, y, scale);
    check(cudaGetLastError());
#else
    emu::run_grid(1, 256, 0, [&] { activation(x, y, scale); });
#endif
  }
  Words result = mem.result();
  for (U j = outputs + 40 * rows; j < result.size(); ++j)
    if (result[j] != guard) return 8;
  save("helpers.out", result);
}
