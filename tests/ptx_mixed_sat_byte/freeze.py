# SPDX-License-Identifier: Apache-2.0
"""Check all native words against an independent oracle and freeze per-form digests."""
import hashlib
import json
from pathlib import Path
import sys
from check import FORMS, ROW, ROWS, panel, need
from oracle import expected


def main():
    directory = Path(sys.argv[1])
    capture = {mode: (directory / (mode + '-out') / 'pairs.bin').read_bytes()
               for mode in ('normal', 'low', 'mutant')}
    need(capture['normal'] == capture['low'], 'native optimizer changed the outputs')
    changed = dict.fromkeys(FORMS, 0)
    for index, (normal, mutant) in enumerate(zip(ROW.iter_unpack(capture['normal']),
                                                 ROW.iter_unpack(capture['mutant']))):
        for name, actual in (('normal', normal), ('mutant', mutant)):
            want = expected(index, FORMS, name == 'mutant')
            if actual != want:
                for form, got, ref in zip(FORMS, actual, want):
                    if got != ref:
                        sys.exit(f'{name} row {index} {form}: native {got:#06x} oracle {ref:#06x}')
        for form, before, after in zip(FORMS, normal, mutant):
            changed[form] += before != after
    gold = {name: panel(raw) for name, raw in capture.items()}
    gold['source'] = hashlib.sha256(Path(__file__).with_name('convert.cu').read_bytes()).hexdigest()
    gold['changed_rows'] = changed
    print(json.dumps(gold, indent=2) + '\n', end='')
    print(f'Independent oracle agrees on {ROWS * len(FORMS):,} words per panel.', file=sys.stderr)


if __name__ == '__main__':
    main()
