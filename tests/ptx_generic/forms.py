# SPDX-License-Identifier: Apache-2.0
"""Writes a CUDA program that runs each instruction at a generic address with an order or a scope, and each generic load and store.

forms.py PART PARTS > program.cu    the names come from tools/inline_ptx.py. ptxas takes these and no others: README.md says how that was found"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import inline_ptx  # noqa: E402

KIND = {8: ('unsigned short', 'h'), 16: ('unsigned short', 'h'), 32: ('unsigned', 'r'), 64: ('unsigned long long', 'l')}


def split(name):
    """ld.acquire.gpu.s16 gives ld, s16 and nothing; atom.add.relaxed.cta.u32 gives atom, u32 and add"""
    first, *middle, last = name.split('.')
    op = [m for m in middle if m in ('add', 'min', 'max', 'inc', 'dec', 'and', 'or', 'xor', 'exch', 'cas')]
    return first, last, op[0] if op else ''


def body(name, wide=False):
    first, field, op = split(name)
    bits = int(re.search(r'\d+', field)[0])
    if bits == 128:
        put = lambda reg, at: f'mov.b128 {reg}, {{%{at}, %{at + 1}}}; '
        if first == 'ld':
            return f'asm volatile("{{ .reg .b128 d; {name} d, [%2]; mov.b128 {{%0, %1}}, d; }}" : "=l"(old.x), "=l"(old.y) : "l"(p) : "memory");'
        if first == 'st':
            return f'asm volatile("{{ .reg .b128 v; {put("v", 1)}{name} [%0], v; }}" :: "l"(p), "l"(b.x), "l"(b.y) : "memory");'
        if op == 'exch':
            return f'asm volatile("{{ .reg .b128 d; .reg .b128 v; {put("v", 3)}{name} d, [%2], v; mov.b128 {{%0, %1}}, d; }}" : "=l"(old.x), "=l"(old.y) : "l"(p), "l"(b.x), "l"(b.y) : "memory");'
        return (f'asm volatile("{{ .reg .b128 d; .reg .b128 c; .reg .b128 v; {put("c", 3)}{put("v", 5)}{name} d, [%2], c, v; mov.b128 {{%0, %1}}, d; }}" : "=l"(old.x), "=l"(old.y) '
                ': "l"(p), "l"(c.x), "l"(c.y), "l"(b.x), "l"(b.y) : "memory");')
    of, k = ('float', 'f') if field == 'f32' else ('double', 'd') if field == 'f64' else KIND[64 if wide else bits]
    get = f'{of} r = 0, vb = as<{of}>(b), vc = as<{of}>(c); (void)vb, (void)vc; '
    if first == 'ld':
        text = f'asm volatile("{name} %0, [%1];" : "={k}"(r) : "l"(p) : "memory");'
    elif first == 'st' or first == 'red':
        text = f'asm volatile("{name} [%0], %1;" :: "l"(p), "{k}"(vb) : "memory");'
    elif op == 'cas':
        text = f'asm volatile("{name} %0, [%1], %2, %3;" : "={k}"(r) : "l"(p), "{k}"(vc), "{k}"(vb) : "memory");'
    else:
        text = f'asm volatile("{name} %0, [%1], %2;" : "={k}"(r) : "l"(p), "{k}"(vb) : "memory");'
    return get + text + ' memcpy(&old, &r, sizeof r);'


def program(part, parts):
    names = sorted(inline_ptx.GENERIC)
    runs = [(n, w) for n in names for w in ((False, True) if n[:2] in ('ld', 'st') and re.search(r'\.[bsu](8|16|32)$', n) else (False,))][part::parts]
    out = ['''// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstring>
#include <vector>
#if defined(__CUDACC__) && !defined(CUDA_EMU_NVCC)
#define LAUNCH(kernel, ...) kernel<<<1, 256>>>(__VA_ARGS__)
#define FAILED cudaGetLastError() != cudaSuccess
#else
#include "cuda_runtime.h"
#include "ptx_traps.h"
alignas(128) static unsigned char region[65536];
#define LAUNCH(kernel, ...) emu::shared_region(region, sizeof region), emu::run_grid({1}, {256}, 0, [&] { kernel(__VA_ARGS__); })
#define FAILED false
#endif
struct alignas(16) Pair { unsigned long long x, y; };
template <class T> __device__ T as(const Pair& v) { T r; memcpy(&r, &v, sizeof r); return r; }
/* The bits of 16 numbers for each size: zeros, ones, the ends of the signed ones, and of FP32 and FP64 the smallest and the largest, infinities and NaNs of both signs */
__device__ Pair number(int i, int bits) {
  static const unsigned long long k64[16] = {0, 0x8000000000000000ull, 1, 0xFFFFFFFFFFFFFFFFull, 0x7FFFFFFFFFFFFFFFull, 0x000FFFFFFFFFFFFFull, 0x8000000000000001ull, 0x0010000000000000ull,
                                             0x7FEFFFFFFFFFFFFFull, 0x7FF0000000000000ull, 0xFFF0000000000000ull, 0x7FF0000000000001ull, 0xFFF8000000000123ull, 0x3FF0000000000000ull, 0xBFF0000000000001ull, 0x0123456789ABCDEFull};
  static const unsigned k32[16] = {0, 0x80000000u, 1, 0xFFFFFFFFu, 0x7FFFFFFFu, 0x007FFFFFu, 0x80000001u, 0x00800000u, 0x7F7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7F800001u, 0xFFC00123u, 0x3F800000u, 0xBF800001u, 0x89ABCDEFu};
  if (bits == 32) return {k32[i] | 0xA5A5A5A500000000ull, 0};
  if (bits < 32) return {(k32[i] >> 16 ^ k32[i]) & 0xFFFFu | 0x5A5A5A5A5A5A0000ull, 0};
  return {k64[i], k64[(i * 7 + 3) % 16]};
}
''']
    for i, (name, wide) in enumerate(runs):
        out.append(f'__device__ void form{i}(void* p, Pair b, Pair c, Pair& old) {{ {body(name, wide)} }}  // {name}\n')
    step = 64
    for k in range(0, len(runs), step):
        out.append(f'''__global__ void kernel{k // step}(Pair* memory, Pair* out) {{  // a form for each of the two memories: what the word was, and is
  __shared__ Pair words[256];
  const int t = threadIdx.x;
''')
        for i in range(k, min(k + step, len(runs))):
            bits = int(re.search(r'\d+', runs[i][0].rsplit('.', 1)[1])[0])
            out.append(f'''  for (int s = 0; s < 2; ++s) {{
    Pair* const p = s ? words + t : memory + t; const Pair a = number(t % 16, {bits}), b = number(t / 16, {bits}); const int at = ({i - k} * 2 + s) * 512 + t * 2;
    *(volatile unsigned long long*)&p->x = a.x, *(volatile unsigned long long*)&p->y = a.y; Pair old = {{0, 0}};
    form{i}(p, b, t % 3 ? a : b, old);
    out[at] = old; out[at + 1].x = *(volatile unsigned long long*)&p->x, out[at + 1].y = *(volatile unsigned long long*)&p->y;
  }}
''')
        out.append('}\n')
    out.append('static const char* const names[] = {' + ', '.join(f'"{n}{" wide" if w else ""}"' for n, w in runs) + '};\n')
    out.append(f'''int main() {{
  Pair *memory, *out; const size_t bytes = {step} * 2 * 512 * sizeof(Pair); cudaMalloc(&memory, 256 * sizeof(Pair)); cudaMalloc(&out, bytes); std::vector<Pair> host(bytes / sizeof(Pair));
  void (*const kernels[])(Pair*, Pair*) = {{{', '.join(f'kernel{k}' for k in range((len(runs) + step - 1) // step))}}};
  for (int k = 0, i = 0; i < {len(runs)}; ++k) {{
    cudaMemset(out, 0, bytes);
    switch (k) {{
''')
    for k in range((len(runs) + step - 1) // step):
        out.append(f'      case {k}: LAUNCH(kernel{k}, memory, out); break;\n')
    out.append(f'''    }}
    cudaMemcpy(host.data(), out, bytes, cudaMemcpyDeviceToHost);
    if (FAILED) return puts("a launch failed"), 1;
    for (int j = 0; j < {step} && i < {len(runs)}; ++j, ++i)
      for (int s = 0; s < 2; ++s) {{
        unsigned long long h = 14695981039346656037ull;
        for (size_t b = 0; b < 512 * sizeof(Pair); ++b) h = (h ^ ((const unsigned char*)&host[(j * 2 + s) * 512])[b]) * 1099511628211ull;
        printf("%s %s %016llx\\n", names[i], s ? "shared" : "global", h);
      }}
  }}
}}
''')
    return ''.join(out)


if __name__ == '__main__':
    print(program(int(sys.argv[1]), int(sys.argv[2])), end='')
