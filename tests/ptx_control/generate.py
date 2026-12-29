# SPDX-License-Identifier: Apache-2.0
"""Generate the size/ignore-src/copy-size forms in identical order for both compilers."""
from pathlib import Path
import sys


def generate(where):
    lines = []
    sizes = []
    for mode, widths in [('ca', (4, 8, 16)), ('cg', (16,))]:
        for scope in ('', '::cta'):
            for cache in ('', '.L2::cache_hint'):
                for prefetch in ('', '.L2::64B', '.L2::128B', '.L2::256B'):
                    op = f'cp.async.{mode}.shared{scope}.global{cache}{prefetch}'
                    for width in widths:
                        i = len(sizes)
                        sizes.append(width)
                        lines.append(f'  case {i}: {{')
                        lines.append(f'    const U count = i % {width + 1};')
                        for part in range(3):
                            if part != 0:
                                lines.append('    asm volatile("cp.async.commit_group;" ::: "memory");')
                            if part == 2:
                                lines.append('    asm volatile("cp.async.wait_group 1;" ::: "memory");')
                                lines.append('    for (U j = 0; j < 8; ++j) dst[j] = ptr[j];')
                            src = f'src + {part * 4}'
                            local = f'ptr + {part * 8}'
                            size = [str(width), 'count', f'ignore ? 0u : {width}u'][part]
                            lines.append('#ifdef NATIVE')
                            lines.append(f'    __nv_memcpy_async_shared_global_{width}({local}, {src}, {size});')
                            lines.append('#else')
                            args = [f'"r"(addr + {part * 32})', f'"l"({src})']
                            start = end = ''
                            body = f'{op} [%0],[%1],{width}'
                            if part == 1:
                                args.append('"r"(count)')
                                body += ',%2'
                            elif part == 2:
                                args.append('"r"(ignore)')
                                start, end = '{ .reg .pred p; setp.ne.u32 p,%2,0; ', ' }'
                                body += ',p'
                            if cache:
                                body += ',%' + str(len(args))
                                args.append('"l"(policy)')
                            lines.append(f'    asm volatile("{start}{body};{end}"')
                            lines.append('                 : : ' + ', '.join(args) + ' : "memory");')
                            lines.append('#endif')
                        lines.append('    break;')
                        lines.append('  }')
    (where / 'schedule.inc').write_text('\n'.join(lines) + '\n')
    return sizes


if __name__ == '__main__':
    print(generate(Path(sys.argv[1])))
