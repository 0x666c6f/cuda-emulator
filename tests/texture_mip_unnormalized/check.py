"""check.py REPLAY: each line of accept.cu is that of a GB10 in gb10.txt, and normalizedCoords = 1 for 0, or wrap for clamp, changes the reads that it must."""
import subprocess, sys
from pathlib import Path

KINDS = {'levels3': 48, 'levels1': 24, 'view1-1of3': 24, 'array': 24, 'refused': 22, 'living': 1}


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{command[1:]} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return done.stdout.splitlines()


def main():
    golden = (Path(__file__).resolve().parent / 'gb10.txt').read_text().splitlines()
    kinds = [line.split(' ')[0].split('/')[0] for line in golden]
    if {kind: kinds.count(kind) for kind in KINDS} != KINDS or len(golden) != sum(KINDS.values()):
        sys.exit('gb10.txt is not whole')
    exact, one, wrap = run(sys.argv[1]), run(sys.argv[1], 'normalized'), run(sys.argv[1], 'wrap')
    wrong = [f'  {a}\n  GB10: {b}' for a, b in zip(exact, golden) if a != b]
    if wrong or len(exact) != len(golden):
        sys.exit(f'{len(wrong)} of {len(golden)} lines are unlike the GB10:\n' + '\n'.join(wrong[:5]))
    shares = 0
    for line, with_one, with_wrap in zip(golden, one, wrap):
        name, *words = line.split(' ')
        if 'back' not in words:
            continue
        kind, mode, _, coordinates = name.split('/')
        off, several = coordinates == 'normalized0', kind in ('levels3', 'view1-1of3')
        # With 0 the coordinates of several levels are shares of a side as with 1, but wrap and mirror are clamp. Other arrays take texels.
        if (words[-2:] != with_one.split(' ')[-2:]) != (off and (not several or mode in ('wrap', 'mirror'))):
            sys.exit(f'normalizedCoords = 1 goes unnoticed, or changes other reads: {name}')
        if (words[-2:] != with_wrap.split(' ')[-2:]) != (not off and mode in ('wrap', 'clamp')):
            sys.exit(f'wrap for clamp goes unnoticed, or changes other reads: {name}')
        shares += off and several
    print(f'{len(golden)} lines like the GB10: {shares} textures of several levels with normalizedCoords = 0, which read shares of a side and clamp for wrap and mirror; '
          f'{KINDS["refused"]} refused ones, which keep what was in the object')


if __name__ == '__main__':
    main()
