constexpr uint32_t kAbsent = 0x7FC5A17Eu; /* a NaN payload no computation produces */
__device__ __forceinline__ float bf16_to_f32(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

/* f32 → BF16, round to nearest even; NaN stays NaN (numerics::f32_to_bf16). */
__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
  const uint32_t b = __float_as_uint(x);
  if ((b & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((b >> 16) | 0x0040u);
  const uint32_t lsb = (b >> 16) & 1u;
  return (uint16_t)((b + 0x7FFFu + lsb) >> 16);
}

static void spk_pdl_entry() {} // One isolated launch with resident inputs.
struct RedP {
  float* y;                 /* f32 [rows·top_k, k_lat] */
  uint16_t* out;            /* BF16 [rows, k_lat] */
  const uint16_t* weight;   /* BF16 [k_lat] */
  float eps;
  uint32_t k_lat, top_k, skip_norm;
};

/* w25_reduce_norm: zero-fills the slots without a route, then out[row] = RMSNorm(Σ_slots y).
 * One block per row. Shared: sum[k_lat] | partial[8]. */
__global__ void __launch_bounds__(256) k_expert_reduce(RedP p) {
  spk_pdl_entry();
  float* const sum_s = (float*)emu::B.sm;
  const uint32_t tid = threadIdx.x, t = blockIdx.x, KL = p.k_lat;
  float* part = sum_s + KL;
  float* y = p.y + (uint64_t)t * p.top_k * KL;
  uint32_t absent = 0;
  for (uint32_t s = 0; s < p.top_k; s++) {
    if (__float_as_uint(y[(uint64_t)s * KL]) == kAbsent) absent |= 1u << s;
  }
  __syncthreads();
  float sq = 0.0f;
  for (uint32_t j = tid; j < KL; j += 256u) {
    float acc = 0.0f;
    for (uint32_t s = 0; s < p.top_k; s++) {
      if ((absent >> s) & 1u) {
        y[(uint64_t)s * KL + j] = 0.0f;
      } else {
        acc += y[(uint64_t)s * KL + j];
      }
    }
    sum_s[j] = acc;
    sq += acc * acc;
  }
  results[t].lane[tid] = sq;
  if (p.skip_norm) return;
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
  if ((tid & 31u) == 0) {
    part[tid >> 5] = sq;
    results[t].warp[tid >> 5] = sq;
  }
  __syncthreads();
  float ms = 0.0f;
  for (uint32_t w = 0; w < 8u; w++) ms += part[reverse_order ? 7u - w : w];
  const float arg = ms / (float)KL + p.eps;
  const float root = sqrtf(arg);
  const float r = 1.0f / root;
  if (!tid) {
    results[t].total = ms;
    results[t].arg = arg;
    results[t].root = root;
    results[t].r = r;
  }
  for (uint32_t j = tid; j < KL; j += 256u) {
    p.out[(uint64_t)t * KL + j] = f32_to_bf16(sum_s[j] * r * bf16_to_f32(p.weight[j]));
  }
}

__global__ void __launch_bounds__(256) fused_reduce(RedP p) {
  spk_pdl_entry();
  float* const sum_s = (float*)emu::B.sm;
  const uint32_t tid = threadIdx.x, t = blockIdx.x, KL = p.k_lat;
  float* part = sum_s + KL;
  float* y = p.y + (uint64_t)t * p.top_k * KL;
  uint32_t absent = 0;
  for (uint32_t s = 0; s < p.top_k; s++) {
    if (__float_as_uint(y[(uint64_t)s * KL]) == kAbsent) absent |= 1u << s;
  }
  __syncthreads();
  float sq = 0.0f;
  for (uint32_t j = tid; j < KL; j += 256u) {
    float acc = 0.0f;
    for (uint32_t s = 0; s < p.top_k; s++) {
      if ((absent >> s) & 1u) {
        y[(uint64_t)s * KL + j] = 0.0f;
      } else {
        acc += y[(uint64_t)s * KL + j];
      }
    }
    sum_s[j] = acc;
    sq = __fmaf_rn(acc, acc, sq);
  }
  results[t].lane[tid] = sq;
  if (p.skip_norm) return;
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
  if ((tid & 31u) == 0) {
    part[tid >> 5] = sq;
    results[t].warp[tid >> 5] = sq;
  }
  __syncthreads();
  float ms = 0.0f;
  for (uint32_t w = 0; w < 8u; w++) ms += part[reverse_order ? 7u - w : w];
  const float arg = ms / (float)KL + p.eps;
  const float root = sqrtf(arg);
  const float r = 1.0f / root;
  if (!tid) {
    results[t].total = ms;
    results[t].arg = arg;
    results[t].root = root;
    results[t].r = r;
  }
  for (uint32_t j = tid; j < KL; j += 256u) {
    p.out[(uint64_t)t * KL + j] = f32_to_bf16(sum_s[j] * r * bf16_to_f32(p.weight[j]));
  }
}
