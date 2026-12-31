"""check.py REPLAY: reads whose derivatives give a level far over the last one, with a bias that brings it back, return the words of a GB10 in gb10.txt.
A level that is cut before the bias, or a wrong level, does not."""
import subprocess, sys
from pathlib import Path

READS = 1024
BIASES = ('-9.5', '-11.37', '-13', '-14.5')
NAMES = [f'{call}/{bias}' for call in ('tex1DGrad', 'tex1DLayeredGrad', 'tex2DGrad', 'tex2DLayeredGrad', 'tex3DGrad') for bias in BIASES]
FIRST, LAST = '00000000', '44c00000'  # level 0, and 256 times level 6
# Per fault the words that change in the four lines of a function: in the two of lines, and in the other three. A level less makes the bias -14.5
# -15.5, which a GB10 ends at -15 (tests/texture_aniso_level), so that the last line of each function changes by half a level only.
FAULTS = {'early': ((879, 879, 879, 879), (879, 879, 879, 879)), 'last': ((970, 941, 913, 890), (969, 939, 911, 889)), 'less': ((112, 112, 111, 104), (112, 112, 111, 105))}


def words(text):
    lines = {}
    for line in text.splitlines():
        name, *runs = line.split(' ')
        lines[name] = [word for run in runs for word, _, n in [run.partition('*')] for _ in range(int(n or 1))]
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
    between = sum(word not in (FIRST, LAST) for line in golden.values() for word in line)
    print(f'{len(NAMES) * READS} words like the GB10, {between} of them between the first level and the last')
    for fault, (flat, others) in FAULTS.items():
        other = run(sys.argv[1], fault)
        counts = [sum(a != b for a, b in zip(golden[name], other[name], strict=True)) for name in NAMES]
        if counts != [*flat * 2, *others * 3]:
            sys.exit(f'{fault}: not the words that were checked change: {counts}')
        print(f'{fault}: {sum(counts)} words change, some in every line')


if __name__ == '__main__':
    main()
