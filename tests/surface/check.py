"""Check the replay or the original capture executable against the same GB10 records."""
import hashlib
from pathlib import Path
import resource
import signal
import subprocess
import sys

GOLDEN = Path(__file__).with_name('golden.txt')
# Geometry, active axes, elements. Widths follow the payload order in run.cpp.
SHAPES = [('1D', 'x', 3), ('2D', 'xy', 9), ('3D', 'xyz', 27), ('1DLayered', 'xz', 9),
          ('2DLayered', 'xyz', 27), ('Cubemap', 'xyz', 54), ('CubemapLayered', 'xyz', 108)]
WIDTHS = (4, 1, 2, 4, 8, 16, 1, 1, 2, 4, 8, 8, 4, 8, 16)
REJECT = {
    'expired': b'invalid or expired surface object',
    'null': b'null surface read destination',
    'geometry': b'surface geometry mismatch',
    'misaligned': b'misaligned surface byte offset',
    'width': b'surface access size differs',
    'extent': b'surface storage too small',
    'cube': b'invalid surface shape',
    'default': b'surface boundary trap',
    'mode': b'unknown surface boundary mode',
}


def expect_error(args, code, message):
    result = subprocess.run(args, capture_output=True)
    if result.returncode != code or message not in result.stderr:
        raise SystemExit(f'{args[1:]}: expected {code}, {message}, got {result.returncode}, {result.stderr}')


def split(data, shape):
    name, axes, cells = shape
    # Each active axis gets its own low and high probes, followed by one mixed corner.
    samples = cells + 18 + 12 * ('y' in axes) + 30 * ('z' in axes)
    offset = 0
    reads, writes = bytearray(), bytearray()
    for width in WIDTHS:
        for _ in range(samples):
            inputs = offset + 12 + width  # three int coordinates and the store operand
            end = inputs + 4 * width      # both read forms, before and after the store
            following = end + cells * width
            reads.extend(data[offset:end])
            writes.extend(data[offset:inputs])
            writes.extend(data[end:following])
            offset = following
    if offset != len(data):
        raise SystemExit(f'{name}: got {len(data)} bytes, expected {offset}')
    return {'surf' + name + 'read': reads, 'surf' + name + 'write': writes}


def matches(data, digest):
    return hashlib.sha256(data).hexdigest() == digest


def replay(exe, device):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    records = {name: digest for digest, name in (line.split() for line in GOLDEN.read_text().splitlines())}
    if len(records) != 2 * len(SHAPES):
        raise SystemExit('missing surface records')
    size = traps = 0
    for i, shape in enumerate(SHAPES):
        args = [exe, str(i)]
        data = subprocess.check_output(args)
        size += len(data)
        for name, stream in split(data, shape).items():
            if not matches(stream, records[name]):
                raise SystemExit(f'{name}: {hashlib.sha256(stream).hexdigest()}, expected {records[name]}')
            # Flip a bit of the last read result or memory snapshot.
            stream[-1] ^= 1
            if matches(stream, records[name]):
                raise SystemExit(f'{name}: accepted a corrupt result')
        for axis in shape[1]:
            for op in 'rw':
                expect_error([*args, op + axis], 70 if device else -signal.SIGABRT,
                             b'surface boundary trap (700)' if device else b'cuda_emu: surface boundary trap')
                traps += 1
    if not device:
        for case, message in REJECT.items():
            expect_error([exe, 'reject', case], -signal.SIGABRT, message)
    print(f'{size} bytes matched GB10, {traps} traps, {len(records)} corrupt outputs rejected')


if __name__ == '__main__':
    replay(sys.argv[1], sys.argv[2:] == ['--device'])
