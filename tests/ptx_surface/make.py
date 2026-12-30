"""The kernels of ../surface/access.cu as suld.b and sust.b of PTX, for nvcc and for tools/inline_ptx.py. make.py FOLDER writes access.cu there, and run.cpp of ../surface beside it.

The place says by which of the names with that many bytes a lane reads and writes. The second read has the next name."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GEOMETRIES = {'1d': ('cudaSurfaceType1D', 'x'), '2d': ('cudaSurfaceType2D', 'xy'), '3d': ('cudaSurfaceType3D', 'xyzz'),  # PTX has a fourth number there that says nothing
              'a1d': ('cudaSurfaceType1DLayered', 'zx'), 'a2d': ('cudaSurfaceType2DLayered', 'zxyy')}
MODES = {'trap': 'cudaBoundaryModeTrap', 'clamp': 'cudaBoundaryModeClamp', 'zero': 'cudaBoundaryModeZero'}
# Registers, the type of one in memory and of the register, and its constraint. 8 bits are in a register of 16 or 32.
FORMS = {1: [(1, 'b8', 'unsigned char', 'unsigned short', 'h'), (1, 'b8', 'unsigned char', 'unsigned', 'r')],
         2: [(1, 'b16', 'unsigned short', 'unsigned short', 'h'), (2, 'b8', 'unsigned char', 'unsigned short', 'h')],
         4: [(1, 'b32', 'unsigned', 'unsigned', 'r'), (2, 'b16', 'unsigned short', 'unsigned short', 'h'), (4, 'b8', 'unsigned char', 'unsigned short', 'h'), (1, 'b32', 'float', 'float', 'f')],
         8: [(1, 'b64', 'unsigned long long', 'unsigned long long', 'l'), (2, 'b32', 'unsigned', 'unsigned', 'r'), (4, 'b16', 'unsigned short', 'unsigned short', 'h'), (1, 'b64', 'double', 'double', 'd')],
         16: [(2, 'b64', 'unsigned long long', 'unsigned long long', 'l'), (4, 'b32', 'unsigned', 'unsigned', 'r')]}


def source():
    out = ['''// SPDX-License-Identifier: Apache-2.0
#include <string.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "ptx_traps.h"
#endif
struct Point { int x, y, z; };
''']
    for write in (False, True):
        out.append(f'template <int BYTES, cudaSurfaceBoundaryMode mode>\n__device__ void {"put" if write else "get"}(int kind, cudaSurfaceObject_t s, Point p, unsigned which, {"const " * write}void* value) {{')
        for size, forms in FORMS.items():
            for i, (n, name, memory, register, c) in enumerate(forms):
                out.append(f'  if constexpr (BYTES == {size}) if (which % {len(forms)} == {i}) {{\n    {memory} part[{n}];\n    {register} v[{n}];')
                if write:
                    out.append(f'    memcpy(part, value, {size});\n    for (int i = 0; i < {n}; i++) v[i] = part[i];')
                for mode, constant in MODES.items():
                    out.append(f'    if constexpr (mode == {constant}) switch (kind) {{')
                    for geometry, (type_, axes) in GEOMETRIES.items():
                        first = n if not write else 0
                        place = ', '.join(f'%{first + 1 + "xyz".index(a)}' for a in axes)
                        place = f'[%{first}, {{{place}}}]'
                        ends = f'"l"(s), "r"(p.x), "r"(p.y), "r"(p.z)'
                        registers = '{' + ', '.join(f'%{i + 4 * write}' for i in range(n)) + '}'
                        values = ', '.join(f'"{"" if write else "="}{c}"(v[{i}])' for i in range(n))
                        full = f'{".b." + geometry}{f".v{n}" if n > 1 else ""}.{name}.{mode}'
                        case = 'default' if geometry == 'a2d' else f'case {type_}'  # the faces of a cubemap are layers for PTX
                        out.append(f'      {case}: asm volatile("sust{full} {place}, {registers};" : : {ends}, {values} : "memory"); break;' if write else
                                   f'      {case}: asm volatile("suld{full} {registers}, {place};" : {values} : {ends}); break;')
                    out.append('    }')
                if not write:  # a register is wider than 8 bits, and the rest of it is 0
                    out.append(f'    for (int i = 0; i < {n}; i++) part[i] = v[i]' + (' < 256 ? v[i] : 0xEE' if name == 'b8' else '') + f';\n    memcpy(value, part, {size});')
                out.append('  }')
        out.append('}')
    out.append('''__device__ inline unsigned number(Point p, unsigned step) { return unsigned(p.x) / step + p.y + p.z; }
template <class T, cudaSurfaceBoundaryMode mode>
__global__ void store(int kind, cudaSurfaceObject_t s, Point p, T v) { put<sizeof(T), mode>(kind, s, p, number(p, sizeof(T)), &v); }
template <class T, cudaSurfaceBoundaryMode mode>
__global__ void load(int kind, cudaSurfaceObject_t s, Point p, T* out) {
  T v;
  for (unsigned i = 0; i < 2; i++) get<sizeof(T), mode>(kind, s, p, number(p, sizeof(T)) + i, &v), out[i] = v;
}
''')
    return '\n'.join(out)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    (folder / 'access.cu').write_text(source())
    (folder / 'run.cpp').write_text((HERE.parent / 'surface/run.cpp').read_text())
