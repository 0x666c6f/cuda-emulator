"""Writes the CUDA source of this test: each wmma.mma that ptxas 13.5 takes for an sm_121a, with its loads and its stores. make.py > wmma.cu"""
import itertools

SHAPES = {'m16n16k16': (16, 16, 16), 'm8n32k16': (8, 32, 16), 'm32n8k16': (32, 8, 16), 'm16n16k8': (16, 16, 8), 'm8n8k32': (8, 8, 32), 'm8n8k128': (8, 8, 128), 'm8n8k4': (8, 8, 4)}
BITS = {'f16': 16, 'bf16': 16, 'tf32': 32, 'f32': 32, 'f64': 64, 's32': 32, 'u8': 8, 's8': 8, 'u4': 4, 's4': 4, 'b1': 1}
LAYOUTS = ('row', 'col')


def products():
    """The shape, the layouts of A and B, the types of D, A and C, and what is special: an operation, a rounding or an end."""
    three = [s for s in SHAPES if s.endswith('k16')]
    for shape, a, b in itertools.product(three, LAYOUTS, LAYOUTS):
        for d, c in itertools.product(('f16', 'f32'), repeat=2):
            yield shape, a, b, d, 'f16', c, ''
        yield shape, a, b, 'f32', 'bf16', 'f32', ''
        for t, end in itertools.product(('s8', 'u8'), ('', 'satfinite')):
            yield shape, a, b, 's32', t, 's32', end
    for a, b in itertools.product(LAYOUTS, LAYOUTS):
        yield 'm16n16k8', a, b, 'f32', 'tf32', 'f32', ''
        for rounding in ('', 'rn', 'rz', 'rm', 'rp'):
            yield 'm8n8k4', a, b, 'f64', 'f64', 'f64', rounding
    for t, end in itertools.product(('s4', 'u4'), ('', 'satfinite')):
        yield 'm8n8k32', 'row', 'col', 's32', t, 's32', end
    for op in ('xor', 'and'):
        yield 'm8n8k128', 'row', 'col', 's32', 'b1', 's32', op


def name(shape, a, b, d, t, c, more):
    types = f'{d}.{c}' if t == 'f16' else f'{d}.{t}.{t}.{c}'
    op = f'.{more}.popc' if more in ('xor', 'and') else ''
    return f'wmma.mma{op}.sync.aligned.{a}.{b}.{shape}' + (f'.{more}' if more[:1] == 'r' else '') + f'.{types}' + ('.satfinite' if more == 'satfinite' else '')


def registers(shape, use, t):
    m, n, k = SHAPES[shape]
    if use == 'c':
        return m * n * BITS[t] // 32 // (64 if t == 'f64' else 32)
    return 8 if t == 'f16' else {'a': m, 'b': n}[use] * k * BITS[t] // 32 // (64 if t == 'f64' else 32)


def side(shape, use, layout):
    """The elements side by side, which are the stride if there is no other."""
    m, n, k = SHAPES[shape]
    return {'a': (k, m), 'b': (n, k), 'c': (n, m)}[use][layout == 'col']


def group(first, count):
    return '{' + ', '.join(f'%{first + i}' for i in range(count)) + '}'


def load(i, use, shape, layout, t, count, float_registers):
    """One of the ways to name a memory, with a stride or without, and FP32 in float registers in every other product."""
    space, stride = ('.global', '', '.shared', '.shared::cta')[(i + ord(use)) % 4], (i // 4 + ord(use)) % 3
    kind = 'd' if t == 'f64' else 'f' if float_registers and t == 'f32' else 'r'
    out = ', '.join(f'"={kind}"({"to_" if kind == "f" else ""}{use}[{r}])' for r in range(count))
    apart = side(shape, use, layout) + 16 * 8 // BITS[t] * (stride == 2) * (2 if t == 'f16' and use != 'c' else 1)
    where = f'"r"(at(near->{use}))' if 'shared' in space else f'"l"(&far->{use})'
    text = f'wmma.load.{use}.sync.aligned.{layout}.{shape}{space}.{t} {group(0, count)}, [%{count}]' + (f', %{count + 1}' if stride else '') + ';'
    code = f'  asm volatile("{text}" : {out} : {where}' + (f', "r"({apart})' if stride else '') + ' : "memory");\n'
    return code + (f'  for (U i = 0; i < {count}; ++i) {use}[i] = __float_as_uint(to_{use}[i]);\n' if kind == 'f' else '')


def kernel(i, product):
    shape, la, lb, d, t, c, more = product
    counts = [registers(shape, u, x) for u, x in (('c', d), ('a', t), ('b', t), ('c', c))]
    word, letter, lc, ld = 'double' if d == 'f64' else 'U', 'd' if d == 'f64' else 'r', LAYOUTS[i % 2], LAYOUTS[i // 2 % 2]
    floats = i % 2 == 1
    text = f'// {name(*product)}\n__global__ void k{i}(const Input* in, Output* out) {{\n  SHARED\n  const Input* const far = in + blockIdx.x;\n  Input* const near = (Input*)smem;\n  copy(near, far);\n'
    text += f'  {word} d[{counts[0]}], a[{counts[1]}], b[{counts[2]}], c[{counts[3]}];\n  float to_a[8], to_b[8], to_c[8];\n  (void)to_a, (void)to_b, (void)to_c;\n'
    text += load(i, 'a', shape, la, t, counts[1], floats) + load(i, 'b', shape, lb, t, counts[2], floats) + load(i, 'c', shape, lc, c, counts[3], floats)
    firsts = list(itertools.accumulate([0] + counts))
    ins = ', '.join(f'"{letter}"({v}[{r}])' for v, n in zip('abc', counts[1:]) for r in range(n))
    text += f'  asm volatile("{name(*product)} ' + ', '.join(group(f, n) for f, n in zip(firsts, counts)) + ';" : ' + ', '.join(f'"={letter}"(d[{r}])' for r in range(counts[0])) + f' : {ins} : "memory");\n'
    space, wide = ('.global', '', '.shared::cta')[i % 3], i // 3 % 2
    apart = side(shape, 'c', ld) + 16 * 8 // BITS[d]
    where = '"r"(at(near->a))' if 'shared' in space else '"l"(out[blockIdx.x].d)'
    text += '  Output& to = out[blockIdx.x];\n  if (!threadIdx.x) fill(near->a), fill(to.d);\n  __syncthreads();\n'
    text += f'  asm volatile("wmma.store.d.sync.aligned.{ld}.{shape}{space}.{d} [%0], {group(1, counts[0])}' + (f', %{counts[0] + 1}' if wide else '') + f';" : : {where}, '
    text += ', '.join(f'"{letter}"(d[{r}])' for r in range(counts[0])) + (f', "r"({apart})' if wide else '') + ' : "memory");\n  __syncthreads();\n'
    if 'shared' in space:
        text += '  if (!threadIdx.x) memcpy(to.d, near->a, sizeof to.d);\n'
    return text + '  keep(to.words[threadIdx.x], 0, d), keep(to.words[threadIdx.x], 8, a), keep(to.words[threadIdx.x], 16, b), keep(to.words[threadIdx.x], 24, c);\n}\n'


def source():
    all_ = list(products())
    text = HEAD + ''.join(kernel(i, p) for i, p in enumerate(all_))
    text += 'int main(int argc, char** argv) {\n  FILE* const f = argc == 2 ? fopen(argv[1], "wb") : nullptr;\n  if (!f) return 2;\n'
    for i, (shape, _, _, d, t, c, _) in enumerate(all_):
        text += f'  run(f, k{i}, {i}, Kind::{t}, Kind::{c});\n'
    return text + '  return fclose(f) ? 5 : 0;\n}\n'


HEAD = r'''// Written by make.py: do not change.
#include "../ptx_bulk/common.h"

struct Input { alignas(64) Byte a[2048], b[2048], c[2048]; };
struct Output { alignas(64) Byte d[2048]; U words[32][32]; };
enum class Kind { f64, f32, tf32, f16, bf16, s32, u8, s8, u4, s4, b1 };

__device__ void copy(Input* to, const Input* from) {
  for (U i = threadIdx.x; i < sizeof *to / 8; i += blockDim.x) ((L*)to)[i] = ((const L*)from)[i];
  __syncthreads();
}
__device__ void fill(Byte* p) { for (U i = 0; i < 2048 / 8; ++i) ((L*)p)[i] = 0xA5A5A5A5A5A5A5A5u; }
template <class T, U N>
__device__ void keep(U* to, U at, const T (&x)[N]) {
  for (U i = 0; i < 8; ++i) to[at + i] = i < sizeof x / 4 ? ((const U*)x)[i] : 0;
}
// Numbers of some size, with subnormal ones, zeros, infinities and NaNs between them, or integers with their ends.
inline L number(Random& r, Kind kind, bool plain) {
  const auto real = [&](int exponent, int fraction) {
    const int most = (1 << exponent) - 1, middle = most / 2;
    const L sign = r.next() & 1, bits = r.next() & ((L(1) << fraction) - 1);
    L e = L(middle - 2 + int(r.below(5)));
    if (!plain && !r.below(24)) e = r.below(4) ? r.below(L(most) + 1) : r.below(2) * most;
    return sign << (exponent + fraction) | e << fraction | (r.below(12) ? bits : r.below(2) * (bits & 1));
  };
  switch (kind) {
    case Kind::f64: return real(11, 52);
    case Kind::f32: case Kind::tf32: return real(8, 23);
    case Kind::f16: return real(5, 10);
    case Kind::bf16: return real(8, 7);
    case Kind::s32: return plain ? r.next() >> 40 : r.below(2) ? 0x7FFFFFFFu - r.below(300) : 0x80000000u + r.below(300);
    default: return plain ? r.next() : r.below(3) ? 0x7F7F7F7Fu ^ (r.below(2) ? 0xFFFFFFFFu : 0u) : r.next();
  }
}
inline void draw(Byte (&to)[2048], Random& r, Kind kind, bool plain) {
  const U size = kind == Kind::f64 ? 8 : kind == Kind::f16 || kind == Kind::bf16 ? 2 : kind == Kind::u8 || kind == Kind::s8 ? 1 : 4;
  for (U i = 0; i < sizeof to; i += size) { const L x = number(r, kind, plain); memcpy(to + i, &x, size); }
}
inline void run(FILE* f, void (*kernel)(const Input*, Output*), U product, Kind factors, Kind sum) {
  std::vector<Input> cases(16);
  for (U i = 0; i < 16; ++i) {
    Random r{product * 64 + i};
    draw(cases[i].a, r, factors, i < 8), draw(cases[i].b, r, factors, i < 8), draw(cases[i].c, r, sum, i % 8 < 4);
  }
  Gpu<Input> in(cases);
  Gpu<Output> out(16);
  launch(16, 32, 1, sizeof(Input), kernel, in.p, out.p);
  save(f, out.back());
}

'''

if __name__ == '__main__':
    print(source(), end='')
