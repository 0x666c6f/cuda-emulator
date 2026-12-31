"""check.py REPLAY: reads of cubemaps that blend two mipmap levels have the digests of a GB10 in ../texture/golden.txt, take no other face where none is due, and are not those of
the nearest level, of the next face, or of half a level more or less."""
import subprocess, sys
from pathlib import Path

CHANNELS = {'x1': 42, 'x2': 44, 'x4': 57}
BLENDED, APART, ACROSS = 26421, 26402, 2996  # reads that blend two levels, and those of them that differ on the next face, and that blend faces too
SEAMLESS = 28  # cases with a filter that goes on over the edges


def main():
    golden = [line.split(' ')[-1] for line in (Path(__file__).parents[1] / 'texture' / 'golden.txt').read_text().splitlines()]
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    cases = [line.split(' ') for line in done.stdout.splitlines()]
    if len({case[0] for case in cases}) != len(cases) or any(len(case) != 11 for case in cases):
        sys.exit('lines that are not whole, or twice there')
    counts = {channels: sum(case[1].split('/')[1].endswith(channels) for case in cases) for channels in CHANNELS}
    if counts != CHANNELS or len(cases) != sum(CHANNELS.values()):
        sys.exit(f'the cases are not those that were checked: {counts}')
    wrong = [case for case in cases if case[2] != golden[int(case[0])]]
    for number, name, *_ in wrong[:20]:
        print(f'unlike the GB10: case {number}, {name}')
    if wrong:
        sys.exit(f'{len(wrong)} of {len(cases)} cases differ')
    for number, name, exact, nearest, face, more, less, blended, apart, across, leaks in cases:
        if int(leaks):
            sys.exit(f'{leaks} reads take another face: case {number}, {name}')
        if not int(blended) or not int(apart):
            sys.exit(f'no read blends two levels, or none shows its face: case {number}, {name}')
        if bool(int(across)) != ('/linear/' in name and '/seamless' in name):
            sys.exit(f'faces are blended, or not, where they should not be: case {number}, {name}')
        for what, digest in (('the nearest level', nearest), ('the next face', face), ('half a level more', more), ('half a level less', less)):
            if digest == exact:
                sys.exit(f'{what} goes unnoticed: case {number}, {name}')
    found = sum(int(case[7]) for case in cases), sum(int(case[8]) for case in cases), sum(int(case[9]) for case in cases)
    if found != (BLENDED, APART, ACROSS) or sum(case[9] != '0' for case in cases) != SEAMLESS:
        sys.exit(f'the reads are not those that were checked: {found}')
    print(f'{len(cases)} cases like the GB10, with {BLENDED} reads that blend two levels, {APART} of them unlike the next face; {ACROSS} blend faces too, all in the {SEAMLESS} seamless cases with a filter; '
          'the nearest level, the next face, and half a level more or less change all')


if __name__ == '__main__':
    main()
