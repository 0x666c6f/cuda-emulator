# SPDX-License-Identifier: Apache-2.0
"""The hinted global loads and stores: every candidate spelling, the ones ptxas 13.5 takes for sm_121a, and the
rule that predicts them. ptxas itself is not needed here: DIGEST is the SHA-256 of its accepted list."""
import hashlib
import itertools
import re

SCOPES = ('cta', 'cluster', 'gpu', 'sys')
L1 = ('', '.L1::evict_normal', '.L1::evict_unchanged', '.L1::evict_first', '.L1::evict_last', '.L1::no_allocate')
L2 = ('', '.L2::evict_normal', '.L2::evict_first', '.L2::evict_last')
HINT = ('', '.L2::cache_hint')
SIZE = ('', '.L2::64B', '.L2::128B', '.L2::256B')
SCALARS = ('b8', 'u8', 's8', 'b16', 'u16', 's16', 'b32', 'u32', 's32', 'b64', 'u64', 's64', 'f32', 'f64')
VECTORS = tuple(f'v{n}.{t}' for n in (2, 4) for t in SCALARS)
LOAD_TYPES = tuple(sorted(('b128',) + SCALARS + VECTORS))
ORDERS = {'ld': ('', '.weak', '.volatile') + tuple(f'.{o}.{s}' for o in ('relaxed', 'acquire') for s in SCOPES),
          'st': ('', '.weak', '.volatile') + tuple(f'.{o}.{s}' for o in ('relaxed', 'release') for s in SCOPES)}
# SHA-256 of '\n'.join(sorted(accepted)) for ptxas 13.5 (V13.5.79), --gpu-name sm_121a, over candidates().
DIGEST = '539e388f42e1d991ac56f6d1c4d6969fe1d0e676d6be5cbf0fc6f8d028b877f6'


def candidates():
    for op in ('ld', 'st'):
        for order, l1, l2, hint, size, field in itertools.product(ORDERS[op], L1, L2, HINT, SIZE, LOAD_TYPES):
            yield f'{op}{order}.global{l1}{l2}{hint}{size}.{field}'


def accepted(spelling):
    """ptxas's rule, equal to its answer on every candidate (DIGEST)."""
    m = re.fullmatch(r'(ld|st)([.\w]*?)\.global((?:\.L1::\w+)?)((?:\.L2::evict_\w+)?)((?:\.L2::cache_hint)?)'
                     r'((?:\.L2::\d+B)?)\.((?:v\d\.)?\w+)', spelling)
    op, order, l1, l2, hint, size, field = m.groups()
    if op == 'st' and size:
        return False
    if order == '.volatile' and (l1 or hint):
        return False
    return not l2 or bool(re.fullmatch(r'v4\.[bsuf]64', field))


def digest(names):
    return hashlib.sha256('\n'.join(sorted(names)).encode()).hexdigest()


ORDERED_TYPES = ('b16', 'b32', 'b64', 'f32', 'f64', 's16', 's32', 's64', 'u16', 'u32', 'u64')


def in_scope(spelling):
    """Accepted, with a hint-free access that the emulator lowers: plain, .weak and .volatile in every type,
    .relaxed, .acquire and .release at cta, gpu and sys in 11 scalar types."""
    if not accepted(spelling):
        return False
    order, field = re.fullmatch(r'(?:ld|st)([.\w]*?)\.global.*?\.((?:v\d\.)?[bsuf]\d+)', spelling).groups()
    if order in ('', '.weak', '.volatile'):
        return True
    return order.split('.')[-1] != 'cluster' and field in ORDERED_TYPES


def scope():
    return [c for c in candidates() if in_scope(c)]
