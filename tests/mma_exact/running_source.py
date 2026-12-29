# SPDX-License-Identifier: Apache-2.0
"""Only read source. A missing entry guard must never be tested by calling it."""
from pathlib import Path
import sys

ENTRIES = {
    'fp16': 'const uint32_t b[2]',
    'mma_bf16': 'uint32_t b0, uint32_t b1',
    'mma_bf16_acc': 'uint32_t b0, uint32_t b1',
}
FIRST = 'if (!B.cur || B.cur->state != RUN) stop("exact mma outside a running lane");'


def missing(root):
    header = (Path(root) / 'emu/mma_exact.h').read_text(encoding='utf-8')
    failures = []
    for name, last in ENTRIES.items():
        head = 'inline void ' + name + '(float c[4], const uint32_t a[4], ' + last + ') {'
        if header.count(head) != 1:
            failures.append(name + ': signature missing or repeated')
            continue
        body = header.split(head, 1)[1].lstrip()
        if not body.startswith(FIRST):
            failures.append(name + ': first line is ' + body.partition('\n')[0])
    return failures


if __name__ == '__main__':
    bad = missing(sys.argv[1])
    for failure in bad:
        print(failure)
    print(f'{len(ENTRIES)} entries, {len(bad)} missing first checks')
    sys.exit(int(bool(bad)))
