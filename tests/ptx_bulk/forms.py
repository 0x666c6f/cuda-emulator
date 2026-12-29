"""Names of bulk copies, bulk reductions, st.async, red.async and mbarrier, and those beside them, each with operands.

forms.py PTXAS writes names.txt: those that ptxas takes for an sm_121a."""
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations, product
from pathlib import Path

TX = '.mbarrier::complete_tx::bytes'
SPACES = ['', '.global', '.shared', '.shared::cta', '.shared::cluster']


def statements():
    """{name: operands}, where a register is a letter of its kind and a number."""
    out = {}

    def add(name, *args):
        out[name] = ', '.join(args)

    def orders(head, needed, more, args):
        for n in range(len(more) + 1):
            for some in permutations([needed, *more], n + 1):
                if needed in some:
                    add(head + ''.join(some), *args(some))

    place = lambda space, n: f'[%{"r" if "shared" in space else "l"}{n}]'
    for to, source in product(SPACES, SPACES):
        orders(f'cp.async.bulk{to}{source}', TX, ['.L2::cache_hint', '.multicast::cluster', '.ignore_oob'], lambda some: [
            place(to, 1), place(source, 2), '%r3', *(['%r5', '%r6'] if '.ignore_oob' in some else []), place(to, 4), *(['%h1'] if '.multicast::cluster' in some else []),
            *(['%l5'] if '.L2::cache_hint' in some else [])])
        orders(f'cp.async.bulk{to}{source}', '.bulk_group', ['.L2::cache_hint', '.cp_mask', '.bytemask'], lambda some: [
            place(to, 1), place(source, 2), '%r3', *(['%h1'] if '.cp_mask' in some or '.bytemask' in some else []), *(['%l5'] if '.L2::cache_hint' in some else [])])
    types = ['f16', 'bf16', 'f32', 'f64', 'u32', 's32', 'u64', 's64', 'b32', 'b64', 'u16', 'f16x2']
    for op, t in product(['add', 'add.noftz', 'min', 'max', 'inc', 'dec', 'and', 'or', 'xor', 'cas', 'exch'], types):
        hint = ['%l5']
        for h in ('', '.L2::cache_hint'):
            for tail in (f'.bulk_group{h}.{op}.{t}', f'.bulk_group.{op}.{t}{h}', f'.{op}.{t}.bulk_group{h}'):
                add('cp.reduce.async.bulk.global.shared::cta' + tail, '[%l1]', '[%r2]', '%r3', *(hint if h else []))
        for tail in (f'{TX}.{op}.{t}', f'.{op}.{t}{TX}'):
            add('cp.reduce.async.bulk.shared::cluster.shared::cta' + tail, '[%r1]', '[%r2]', '%r3', '[%r4]')
        value = '%l3' if t.endswith('64') else '%h3' if t in ('f16', 'bf16', 'u16') else '%r3'
        for tail in (f'.shared::cluster{TX}', f'{TX}.shared::cluster'):
            add(f'red.async.relaxed.cluster{tail}.{op}.{t}', '[%r1]', value, '[%r4]')
    for t, (vector, n) in product(types + ['b8', 'b16', 's16'], [('', 1), ('.v2', 2), ('.v4', 4), ('.v8', 8)]):
        kind = 'l' if t.endswith('64') else 'h' if t in ('f16', 'bf16', 'u16', 'b16', 's16', 'b8') else 'r'
        value = ', '.join(f'%{kind}{i % 4 + 1}' for i in range(n))
        add(f'st.async.weak.shared::cluster{TX}{vector}.{t}', '[%r5]', value if n == 1 else '{' + value + '}', '[%r6]')
    for tail in ('commit_group', 'commit_group.read', 'wait_group', 'wait_group.read', 'wait_group.sync_restrict::proxy::async', 'wait_group.read.sync_restrict::proxy::async'):
        add('cp.async.bulk.' + tail, *(['3'] if 'wait' in tail else []))
    for space, h in product(['', '.global', '.shared'], ['', '.L2::cache_hint', '.L2::evict_last']):
        add(f'cp.async.bulk.prefetch.L2{space}{h}', '[%l1]', '%r2', *(['%l5'] if 'hint' in h else []))
    for x in ['alias', 'alias.acquire.sys', 'alias.release.sys', 'async', 'async.global', 'async.shared', 'async.shared::cta', 'async.shared::cluster', 'generic']:
        add('fence.proxy.' + x)
    for sem, s, c in product(['acquire', 'release'], ['shared::cta', 'shared::cta::read', 'shared::cluster', 'shared::cluster::read'], ['cta', 'cluster', 'gpu']):
        add(f'fence.proxy.async::generic.{sem}.sync_restrict::{s}.{c}')
    for c in ('cta', 'cluster', 'gpu'):
        add('fence.mbarrier_init.release.' + c)

    for space in ['', '.shared', '.shared::cta', '.shared::cluster']:
        word = place(space, 1)
        add(f'mbarrier.init{space}.b64', word, '%r2')
        add(f'mbarrier.inval{space}.b64', word)
        for sem, scope in product(['', '.relaxed', '.release', '.acquire'], ['', '.cta', '.cluster', '.gpu']):
            for op in ('arrive', 'arrive_drop'):
                state = '_' if space.endswith('cluster') else '%l5'
                add(f'mbarrier.{op}{sem}{scope}{space}.b64', state, word, '%r2')
                add(f'mbarrier.{op}.expect_tx{sem}{scope}{space}.b64', state, word, '%r2')
            for op in ('expect_tx', 'complete_tx'):
                add(f'mbarrier.{op}{sem}{scope}{space}.b64', word, '%r2')
            for op, parity in product(['test_wait', 'try_wait'], ['', '.parity']):
                add(f'mbarrier.{op}{parity}{sem}{scope}{space}.b64', '%p1', word, '%r2' if parity else '%l5')
    add('mbarrier.pending_count.b64', '%r1', '%l5')
    return out


def takes(ptxas, name, args):
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / 'a.ptx'
        file.write_text('.version 9.5\n.target sm_121a\n.address_size 64\n.visible .entry k() {\n.reg .b16 %h<9>; .reg .b32 %r<9>; .reg .b64 %l<9>; .reg .pred %p<9>;\n' + f'{name} {args};\nret;\n}}\n')
        return not subprocess.run([ptxas, '-arch=sm_121a', file, '-o', file.with_suffix('.o')], capture_output=True).returncode


if __name__ == '__main__':
    every = statements()
    with ThreadPoolExecutor() as pool:
        good = [name for name, ok in zip(every, pool.map(lambda x: takes(sys.argv[1], *x), every.items())) if ok]
    Path(__file__).with_name('names.txt').write_text('\n'.join(sorted(good)) + '\n')
    print(f'{len(every)} names, {len(good)} taken')
