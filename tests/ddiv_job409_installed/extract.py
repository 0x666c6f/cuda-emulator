"""Extract the four double-division records from the retained GB10 job 409."""
from hashlib import sha256
from pathlib import Path
import runpy
import struct
import sys

capture, source, output = map(Path, sys.argv[1:])
rules = runpy.run_path(str(source / 'capture.py'))
data = capture.read_bytes()
if sha256(data).hexdigest() != '278e30cbe5deedc8f967f44a27d491d3d2147fe5064f504bfb8aea12ea6ec756':
    raise ValueError('wrong retained capture')
golden = {}
for line in (source / 'golden.txt').read_text().splitlines():
    digest, _, name = line.partition(' ')
    call, _, index = name.rpartition(' ')
    if call in {f'__ddiv_{mode}(double, double)' for mode in ('rd', 'rn', 'ru', 'rz')}:
        golden[int(index)] = digest
head, record = rules['HEAD'], rules['RECORD']
magic, count, threads, _, input_hash = head.unpack_from(data)
inputs = rules['inputs']()
if (magic, threads) != (rules['MAGIC'], 2048) or input_hash != rules['fnv'](struct.pack(f'<{len(inputs)}Q', *inputs)):
    raise ValueError('input generator differs from capture')
at = head.size
columns = {}
for _ in range(count):
    tag, case, width, n = record.unpack_from(data, at)
    if tag != b'CASE' or n != threads:
        raise ValueError('bad record')
    begin = at + record.size
    end = begin + width * n * 8
    if case in golden:
        payload = data[begin:end]
        if width != 1 or sha256(payload).hexdigest() != golden[case]:
            raise ValueError(f'wrong division column {case}')
        columns[case] = payload
    at = end + 8
if set(columns) != {816, 817, 818, 819}:
    raise ValueError('incomplete division capture')
output.joinpath('expected.bin').write_bytes(b''.join(columns[i] for i in sorted(columns)))
output.joinpath('inputs.bin').write_bytes(b''.join(struct.pack('<2Q', inputs[i], inputs[i+1])
                                                for i in range(0, len(inputs), 4)))
