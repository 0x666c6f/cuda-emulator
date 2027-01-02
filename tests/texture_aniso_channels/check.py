"""check.py REPLAY: several samples from texels of one, two and four channels give the digests of a GB10, and textures of another channel count do not."""
import subprocess, sys
from pathlib import Path

COUNTS = {'1': 320, '2': 320, '4': 160}


def run(program, *args):
    done = subprocess.run([program, *args], capture_output=True, text=True, timeout=180)
    if done.returncode:
        sys.exit(f'{args} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return [line.split(' ')[-1] for line in done.stdout.splitlines()]


def main():
    names, golden = zip(*(line.split(' ') for line in (Path(__file__).parent / 'gb10.txt').read_text().splitlines()))
    channels = [name.split('/')[0] for name in names]
    if {count: channels.count(count) for count in COUNTS} != COUNTS or len(names) != sum(COUNTS.values()):
        sys.exit('gb10.txt is not whole')
    exact, other = run(sys.argv[1]), run(sys.argv[1], '1')
    if len(exact) != len(golden) or len(other) != len(golden):
        sys.exit('other lines than those of the GB10')
    wrong = [n for n, (a, b) in enumerate(zip(exact, golden)) if a != b]
    for n in wrong[:20]:
        print(f'unlike the GB10: line {n}: {names[n]}')
    if wrong:
        sys.exit(f'{len(wrong)} of {len(golden)} lines differ')
    # One channel for two and two for one: each such line changes, and none with four.
    if any((a != b) != (count != '4') for a, b, count in zip(other, golden, channels)):
        sys.exit('another number of channels goes unnoticed, or changes texels of four')
    print(f'{len(golden)} lines of 512 reads like the GB10: ' + ', '.join(f'{n} of {count}' for count, n in COUNTS.items()) + ' channels')


if __name__ == '__main__':
    main()
