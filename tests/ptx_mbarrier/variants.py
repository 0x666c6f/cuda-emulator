#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate the six fixed address and ordering variants for device and emulator."""
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
MODES = ('shared', 'cta', 'generic', 'ordered_shared', 'ordered_cta', 'ordered_generic', 'header')
# header: the copy arrival as CUDA's cuda::ptx::cp_async_mbarrier_arrive writes it, the generic spelling with a 32-bit shared address
HEADER = ('cp.async.mbarrier.arrive.shared.b64 [%0];" :: SLOT(p)', 'cp.async.mbarrier.arrive.b64 [%0];" :: SLOT(p)')
PATTERN = re.compile(r'\b((?:cp\.async\.)?mbarrier\.(?:init|inval|arrive(?:_drop)?(?:\.noComplete)?|'
                     r'(?:test|try)_wait(?:\.parity)?))\.shared\.b64\b')


def make(mode, out):
    if mode not in MODES:
        raise ValueError(mode)
    text = (HERE / 'arrivals.cu').read_text()
    if mode == 'header':
        if text.count(HEADER[0]) != 1:
            raise ValueError('expected one copy arrival')
        out.write_text(text.replace(*HEADER))
        return
    scope = {'shared': '.shared', 'cta': '.shared::cta', 'generic': ''}[mode.split('_')[-1]]

    def qualify(match):
        op = match[1]
        if mode.startswith('ordered_'):
            if op.startswith('mbarrier.arrive'):
                op += '.release.cta'
            elif '_wait' in op:
                op += '.acquire.cta'
        return op + scope + '.b64'

    result, count = PATTERN.subn(qualify, text)
    if count != 23:
        raise ValueError(f'expected 23 sites, got {count}')
    if not scope:
        result = result.replace('SLOT(p)', '"l"(p)')
    if mode == 'shared' and result != text:
        raise ValueError('baseline must be unchanged')
    out.write_text(result)


if __name__ == '__main__':
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    for tag in MODES:
        make(tag, dest / (tag + '.cu'))
