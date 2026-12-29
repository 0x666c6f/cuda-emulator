# SPDX-License-Identifier: Apache-2.0
"""Verify the three raw streams from --words or a manual hardware capture."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

# Each narrowing pair gives four uint32 words in RZ, RP, RZ.sat, RP.sat order.
# Expansion gives a single uint32. Check the exact size before the contents.
STREAMS = (
    ('FP32', 24800, '3f43ef99b7e76ad0b663df7996954b4baccf28c1d1513eb9e4e2ea994077fbc8'),
    ('BF16', 1048576, '51c24e11906395367a2cb7b80f02aed31bd88b4302527fe76f95d72fb2489684'),
    ('expand', 65536, 'feb9713d2f34b056eddcfaaf1859c25d0a038f321e6bbf536262548685409133'),
)


def verify(data):
    size = 4 * sum(words for _, words, _ in STREAMS)
    if len(data) != size:
        raise ValueError(f'expected {size} bytes, got {len(data)}')
    offset = 0
    for name, words, expected in STREAMS:
        end = offset + 4 * words
        digest = sha256(data[offset:end]).hexdigest()
        if digest != expected:
            raise ValueError(f'{name}: got {digest}, expected {expected}')
        print(f'{name} {words} words {digest}')
        offset = end


if __name__ == '__main__':
    if len(sys.argv) == 2:
        verify(subprocess.check_output([sys.argv[1], '--words'], timeout=30))
    elif len(sys.argv) == 3 and sys.argv[1] == '--capture':
        verify(Path(sys.argv[2]).read_bytes())
    else:
        raise SystemExit('replay.py HOST_BINARY | --capture FILE')
