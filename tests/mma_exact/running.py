# SPDX-License-Identifier: Apache-2.0
"""Run only with the checked header and a fresh matching executable."""
import os
from pathlib import Path
import signal
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from running_source import missing


def check(root, program):
    bad = missing(root)
    if bad:
        raise SystemExit('\n'.join(bad))
    env = os.environ.copy()
    env.pop('CUDA_EMU_BLOCK_ORDER', None)
    count = 0

    def case(op, where, page, want, order='ascending'):
        nonlocal count
        env['CUDA_EMU_WARP_ORDER'] = order
        args = [program, op, where, page]
        p = subprocess.run(args, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=8)
        code = 0 if where == 'legal' else -signal.SIGABRT
        if (p.returncode, p.stdout, p.stderr) != (code, b'', want.encode('ascii')):
            raise SystemExit(f'{args} {order}: got {p.returncode} {p.stdout!r} {p.stderr!r}, want {code}, empty stdout, {want!r}')
        count += 1

    def stopped(message, t, block='0.0.0'):
        return f'cuda_emu: {message} (block {block}, thread {t}, warp {t//32}, lane {t%32})\n'

    for order in ('legacy', 'ascending', 'descending', 'seeded:37', 'interleaved:73'):
        case('all', 'legal', 'rw', '17408 words, 0 unlike\n', order)
    for op in ('fp16', 'bf_zero', 'bf_acc'):
        for where, t in (('before', 0), ('after', 0), ('exchange', 31), ('second', 63), ('barrier', 31)):
            want = stopped('exact mma outside a running lane', t, '1.1.1' if where == 'after' else '0.0.0')
            for page in ('rw', 'ro', 'a', 'c') + (('b',) if op == 'fp16' else ()):
                case(op, where, page, want + 'operands=0 context=0\n')
        for field in ('a', 'b') + (() if op == 'bf_zero' else ('c',)):
            case(op, 'nonfinite', field, stopped('nonfinite operand in exact mma', 31))
        case(op, 'mix', 'rw', stopped('the lanes of a warp are at different instructions', 5))
    # Stand-ins touch a saved copy only. Neither mutates the scheduler or operand pages.
    for which, verdict in (('operand', 'operands=1 context=0'), ('context', 'operands=0 context=1')):
        case('fp16', 'audit', which, stopped('audit control', 31) + verdict + '\n')
    if count != 83:
        raise SystemExit(f'incomplete: {count}')
    print(f'{count} cases, 87040 legal D words, 0 unexpected outcomes')


if __name__ == '__main__':
    check(sys.argv[1], sys.argv[2])
