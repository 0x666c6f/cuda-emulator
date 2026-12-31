"""check.py REPLAY: offsets and whole coordinates give every digest that a GB10 gave, wrong ones do not, and what was not measured stops with its name."""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WAYS = ['as C++ has it', 'with an offset', 'with whole coordinates', 'with both']
COUNTS = [1200, 835, 783, 783]
# What a wrong caller asks for, and the ways that it must change: no other may differ.
FAULTS = [('the texel after the one asked for', {2, 3}), ('x and y are swapped', {2, 3}), ('whole numbers are taken as FP32 coordinates', {2, 3}), ('no offset', {1, 3}),
          ('the opposite offset', {1, 3}), ('an offset in x only', {1, 3}), ('the offset is added to the coordinate', {1, 3})]
CUBE, OUTSIDE = 'a texture offset on linear memory or a cubemap is not there', 'a texture offset outside -8 to 7 is not there'
VIEW = 'a texture offset or whole coordinates through a resource view are not there'
STOPS = ['whole coordinates for a cubemap or tex2Dgather are not there', CUBE, 'whole coordinates for a cubemap or tex2Dgather are not there', CUBE, OUTSIDE, OUTSIDE,
         'a gradient read with maxAnisotropy over 1 is not there', VIEW, VIEW]


def run(program, *args):
    done = subprocess.run([program, *map(str, args)], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{args} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return [line.split(' ') for line in done.stdout.splitlines()]


def differing(got, golden):
    """The digests that are not those of the GB10, as (case, way)."""
    if [line[:2] for line in got] != [line[:2] for line in golden] or any(len(line) != 6 for line in got):
        sys.exit(f'{len(got)} cases, and {len(golden)} of a GB10, or in another order')
    return {(n, w) for n, (a, b) in enumerate(zip(got, golden)) for w in range(4) if a[2 + w] != b[2 + w]}


def main():
    program = sys.argv[1]
    golden = [line.split(' ') for line in (Path(__file__).parent / 'gb10.txt').read_text().splitlines()]
    if [sum(line[2 + w] != '-' for line in golden) for w in range(4)] != COUNTS:
        sys.exit('gb10.txt is not whole')
    with ThreadPoolExecutor(4) as pool:
        exact, *faulty = pool.map(lambda fault: run(program, *[fault] * bool(fault)), range(len(FAULTS) + 1))
    wrong = differing(exact, golden)
    for n, w in sorted(wrong)[:20]:
        print(f'unlike the GB10: case {n}, {golden[n][1]} {WAYS[w]}')
    if wrong:
        sys.exit(f'{len(wrong)} of {sum(COUNTS)} digests differ')
    for (name, ways), got in zip(FAULTS, faulty):
        bad = differing(got, golden)
        if {w for _, w in bad} != ways:
            sys.exit(f'{name}: went unnoticed, or changed other reads than it is about')
        print(f'{name}: {len(bad)} digests differ')
    # Linear memory by whole coordinates gives the words of tex1Dfetch, and the next texel does not.
    fetches = {(n, 0) for n, line in enumerate(golden) if line[1] == 'tex1Dfetch'}
    memory, after = (differing(run(program, len(FAULTS) + k), golden) for k in (1, 2))
    if memory or len(fetches) != 53 or after != fetches:
        sys.exit(f'linear memory by whole coordinates: {len(memory)} digests differ, and {len(after)} of {len(fetches)} by the next texel')
    print(f'linear memory by whole coordinates: {len(fetches)} digests like the GB10')
    for number, words in enumerate(STOPS):
        done = subprocess.run([program, 'stop', str(number)], capture_output=True, text=True, timeout=100, preexec_fn=no_core)
        if done.returncode != -6 or words not in done.stderr:
            sys.exit(f'read {number} did not stop with "{words}": {done.returncode} {done.stderr[-200:]}')
    print(f'{len(STOPS)} reads stop with their name')
    # Along each side of a volume alone: -8 and 7 are the last that are there.
    for side, step in enumerate((1, 16, 256)):
        for offset in (-8, -1, 0, 7):
            got, texel = run(program, 'limit', side, offset), 8 * (1 + 16 + 256) + offset * step
            if got != [[str(texel)]]:
                sys.exit(f'an offset of {offset} along side {side}: {got}, not texel {texel}')
        for offset in (-2147483648, -9, 8, 2147483647):
            done = subprocess.run([program, 'limit', str(side), str(offset)], capture_output=True, text=True, timeout=100, preexec_fn=no_core)
            if done.returncode != -6 or done.stdout or OUTSIDE not in done.stderr:
                sys.exit(f'an offset of {offset} along side {side} did not stop with "{OUTSIDE}": {done.returncode} {(done.stdout + done.stderr)[-200:]}')
    print('offsets of -8 to 7 are there along each side, and -9 and 8 stop')
    print(f'{sum(COUNTS)} digests like the GB10, of 384 reads each: ' + ', '.join(f'{n} {way}' for n, way in zip(COUNTS, WAYS)))


def no_core():
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


if __name__ == '__main__':
    main()
