# SPDX-License-Identifier: Apache-2.0
"""Hash the raw input and each complete output column separately."""
import hashlib
from pathlib import Path
import struct

from forms import forms

ROWS = 65536
OPS = tuple(name for name, _, _ in forms())
ROW = struct.Struct(f'<{len(OPS)}Q')
SLOT = struct.Struct('<Q')


def digests(directory):
    directory = Path(directory)
    source = (directory / 'rounding.in').read_bytes()
    target = (directory / 'rounding.out').read_bytes()
    if len(source) != ROWS * 48 or len(target) != ROWS * ROW.size:
        raise ValueError('incomplete GB10 input or output')
    columns = [hashlib.sha256() for _ in OPS]
    for row in ROW.iter_unpack(target):
        for column, word in zip(columns, row):
            column.update(SLOT.pack(word))
    return {'input': hashlib.sha256(source).hexdigest(),
            'panel': hashlib.sha256(target).hexdigest(),
            'outputs': dict(zip(OPS, (column.hexdigest() for column in columns)))}
