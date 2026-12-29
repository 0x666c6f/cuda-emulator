# SPDX-License-Identifier: Apache-2.0
"""Prepare exact inputs, or inspect a self-contained GB10 capture."""
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rounding as model


def inputs(data):
    for key, (entry, _) in model.KEYS.items():
        selector = model.check.SELECT.index(model.SELECT[entry])
        yield key, entry, struct.pack('<I', selector) + data[key]


def inspect(suite, raw):
    suite = model.with_groups(suite)
    data, gold = suite
    model.require(len(raw) == 2056 * len(data), 'wrong capture size')
    records = {}
    for i, (key, entry, packet) in enumerate(inputs(data)):
        chunk = raw[2056*i:2056*(i+1)]
        model.require(chunk[:1540] == packet and chunk[1540:1544] == packet[:4], key)
        records[key] = packet[4:], entry, chunk[1544:]
    status, label = model.classify(suite, records)
    for name in next(iter(gold.values())):
        errors = 0
        first = None
        for key, (_, _, actual) in records.items():
            expected = gold[key][name]
            if expected != actual:
                errors += sum(a != b for a,b in zip(struct.iter_unpack('<I',expected),
                                                   struct.iter_unpack('<I',actual)))
                if first is None:
                    first = key, model.first(expected, actual)
        print(name, errors, first)
    print(status, label)
    model.require(status == 'matched', (status,label))
    return label


if __name__ == '__main__':
    frozen = model.suite()
    if sys.argv[1:] == ['--inputs']:
        for _, _, frame in inputs(frozen[0]):
            sys.stdout.buffer.write(frame)
    elif len(sys.argv) == 3 and sys.argv[1] == '--inspect':
        inspect(frozen, Path(sys.argv[2]).read_bytes())
    else:
        raise SystemExit('device.py --inputs | --inspect FILE')
