"""check.py REPLAY: reads of layers with a linear filter on smaller mipmap levels have the digests of a GB10 in ../texture/golden.txt, no texel of another layer has a part in them, and no filter,
the next layer or another level in their place does not have these digests."""
import subprocess, sys
from pathlib import Path

CASES = [15, 153, 402, 770, 958, 1092, 1142, 1211, 1280, 1552, 1621, 1694, 1763, 2265, 2361, 2403, 2541, 2683, 2890, 2909]
AT_THE_END = {153, 958, 1092, 1211, 1552, 2403}  # cases that are at their last level already
READS = [4783, 1841, 4184]  # that blend texels of a smaller level, those of them that differ on the next layer, and those with the first or last row


def main():
    golden = [line.split(' ')[-1] for line in (Path(__file__).resolve().parents[1] / 'texture' / 'golden.txt').read_text().splitlines()]
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    cases = [line.split(' ') for line in done.stdout.splitlines()]
    if [case[0] for case in cases] != [str(number) for number in CASES] or any(len(case) != 11 for case in cases):
        sys.exit('other cases than those that were checked')
    wrong = [f'case {case[0]}, {case[1]}' for case in cases if case[2] != golden[int(case[0])]]
    if wrong:
        sys.exit(f'{len(wrong)} of {len(cases)} cases are unlike the GB10: ' + '; '.join(wrong[:10]))
    for number, name, exact, *others in cases:
        for what, digest in zip(('no filter', 'the next layer', 'a level more', 'a level less'), others):
            if (digest == exact) != (what == 'a level more' and int(number) in AT_THE_END):
                sys.exit(f'{what} goes unnoticed, or shows where there is none: case {number}, {name}')
        if '0' in others[4:7] or others[7] != '0':
            sys.exit(f'no read of a kind, or one that changes with another layer: case {number}, {name}: {others[4:]}')
    reads = [sum(int(case[n]) for case in cases) for n in (7, 8, 9)]
    if reads != READS:
        sys.exit(f'the reads are not those that were checked: {reads}')
    print(f'{len(cases)} cases like the GB10. {reads[0]} reads blend texels of a smaller level, {reads[2]} of them with the first or last row of their layer; {reads[1]} differ on the next layer, and none changes '
          f'with the texels of other layers. No filter, the next layer and a level less change all cases, a level more {len(cases) - len(AT_THE_END)}')


if __name__ == '__main__':
    main()
