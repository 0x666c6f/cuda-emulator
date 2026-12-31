"""check.py REPLAY: tex.level.3d without a filter between texels and with an offset along the depth returns the words of a GB10 in gb10.txt, past the first and the last slice and for every address
mode. No offset, the opposite one, one along the width, one in the coordinate, clamp for all modes, and another level do not."""
import subprocess, sys
from pathlib import Path

READS = 64
NAMES = [f'{sides}/{mode}/{level}' for sides in ('16x8x12', '9x17x11') for mode in ('wrap', 'mirror', 'border', 'clamp') for level in ('0.375', '1.625', 'nearest-1')]
# How many words change in each line. In the nearest level an offset and a place that moves as far are the same.
FAULTS = {
    'none': [60, 52, 52, 60, 60, 56, 60, 60, 60, 54, 48, 50, 60, 60, 52, 60, 56, 52, 60, 60, 60, 60, 44, 52],
    'opposite': [52, 44, 44, 58, 46, 50, 56, 36, 32, 60, 60, 60, 60, 52, 48, 60, 58, 52, 54, 28, 24, 60, 60, 60],
    'axis': [60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 58, 60, 60, 60, 60, 60, 60, 60, 60, 60],
    'coordinate': [60, 52, 0, 56, 52, 0, 38, 20, 0, 34, 12, 0, 60, 52, 0, 57, 50, 0, 39, 16, 0, 32, 10, 0],
    'clamp': [40, 52, 40, 40, 52, 40, 40, 52, 40, 0, 0, 0, 44, 50, 38, 36, 46, 36, 44, 56, 44, 0, 0, 0],
    'less': [64, 64, 64, 64, 64, 64, 42, 44, 42, 64, 64, 64, 64, 64, 64, 64, 64, 64, 43, 42, 43, 64, 64, 64],
    'more': [64, 64, 64, 64, 64, 64, 42, 24, 24, 64, 64, 64, 64, 64, 64, 64, 64, 64, 43, 20, 20, 64, 64, 64],
}


def words(text):
    lines = {line.split()[0]: line.split()[1:] for line in text.splitlines()}
    if list(lines) != NAMES or any(len(line) != READS for line in lines.values()):
        sys.exit(f'{len(lines)} lines in place of {len(NAMES)}, or lines that are not whole')
    return lines


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=50)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return words(done.stdout)


def main():
    golden, exact = words((Path(__file__).parent / 'gb10.txt').read_text()), run(sys.argv[1])
    wrong = [(name, i) for name in NAMES for i in range(READS) if exact[name][i] != golden[name][i]]
    for name, i in wrong[:20]:
        print(f'unlike the GB10: {name}, read {i}: {exact[name][i]}, not {golden[name][i]}')
    if wrong:
        sys.exit(f'{len(wrong)} of {len(NAMES) * READS} words differ')
    print(f'{len(NAMES) * READS} words like the GB10')
    for fault, expected in FAULTS.items():
        other = run(sys.argv[1], fault)
        counts = [sum(a != b for a, b in zip(golden[name], other[name], strict=True)) for name in NAMES]
        if counts != expected:
            sys.exit(f'{fault}: not the words that were checked change: {counts}')
        print(f'{fault}: {sum(counts)} words change, in {sum(n > 0 for n in counts)} lines')


if __name__ == '__main__':
    main()
