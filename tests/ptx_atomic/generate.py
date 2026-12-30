# SPDX-License-Identifier: Apache-2.0
"""Independent matrix of PTX spellings to assemble with the CUDA compiler."""
from pathlib import Path
import sys


def cases():
    for space in ('', '.global', '.shared', '.shared::cta'):
        for semantics in ('', '.relaxed'):
            for scope in ('', '.cta', '.gpu', '.sys'):
                for shared in (True, False) if not space else [space != '.global']:
                    yield semantics + scope + space, scope, shared, space.startswith('.shared')
    # The actual _block and _system intrinsics emit the reversed qualifier order.
    for scope in ('.cta', '.sys'):
        yield '.global' + scope, scope, False, False
        yield '.shared' + scope, scope, True, True


def generate(work):
    spellings = set()
    text = []
    for i, (q, scope, shared, narrow) in enumerate(cases()):
        c, e = 'atom' + q + '.cas.b128', 'atom' + q + '.exch.b128'
        suffix = {'.cta': '_block', '.sys': '_system'}.get(scope, '')
        spellings.update((c, e))
        address = '"r"(U(__cvta_generic_to_shared(p)))' if narrow else '"l"(p)'
        typ = 'S' if i % 2 else 'Q'
        text.append(f'''    case {i}: {{
      Q* p = {'s' if shared else 'g'};
      start(p, value);
#ifdef NATIVE
      __u128AtomicCAS{suffix}(p, &compare, &a, &o[0]);
      __u128AtomicExch{suffix}(p, &b, &o[1]);
      __u128AtomicCAS{suffix}(p, &b, &c, &o[2]);
      __u128AtomicCAS{suffix}(p, &other, &a, &o[3]);
#else
      {typ} t;
      asm volatile("{c} %0,[%1],%2,%3;" : "=q"(t) : {address}, "q"(compare), "q"(a) : "memory");
      o[0] = Q(t);
      asm volatile("{e} %0,[%1],%2;" : "=q"(o[1]) : {address}, "q"({typ}(b)) : "memory");
      asm volatile("{c} %0,[%1],%2,%3;" : "=q"(o[2]) : {address}, "q"(b), "q"(c) : "memory");
      asm volatile("{{ .reg .b128 first; .reg .b128 last; mov.b128 first,{{%3,%4}}; "
                   "{c} last,[%2],first,%5; mov.b128 {{%0,%1}},last; }}"
                   : "=l"(lo), "=l"(hi) : {address}, "l"(L(other)), "l"(L(other >> 64)), "q"(a) : "memory");
      o[3] = Q(lo) | (Q(hi) << 64);
#endif
      finish(p, o);
      break;
    }}''')
    if len(text) != 44 or len(spellings) != 72:
        sys.exit('unexpected matrix')
    (work / 'updates.inc').write_text('\n'.join(text) + '\n')
    return spellings | {'mov.b128'}


if __name__ == '__main__':
    print(len(generate(Path(sys.argv[1]))), 'direct opcodes')
