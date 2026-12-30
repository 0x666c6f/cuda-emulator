"""check.py REPLAY: derivatives on cubemaps with sides on both sides of 16,384, up to the largest, give the digests of a GB10; and the bounds are where they should be."""
import resource, subprocess, sys
from pathlib import Path

SIDES = [8191, 16383, 16384, 16385, 17001, 20011, 32767, 32768]


def run(*command):
    limit = lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return subprocess.run(command, capture_output=True, text=True, timeout=100, preexec_fn=limit)


def digests(done):
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {done.stderr[-300:]}')
    return dict(line.split(' ') for line in done.stdout.splitlines())


def main():
    program = sys.argv[1]
    golden = dict(line.split(' ') for line in (Path(__file__).parent / 'gb10.txt').read_text().splitlines())
    if set(golden) != {f'{kind}/{side}/{way}' for kind in ('cube', 'layered') for side in SIDES for way in ('point', 'between', 'linear')}:
        sys.exit('gb10.txt is not whole')
    got = digests(run(program))
    wrong = sorted(key for key in golden.keys() | got.keys() if golden.get(key) != got.get(key))
    if wrong:
        sys.exit(f'{len(wrong)} of {len(golden)} lines are unlike the GB10: {" ".join(wrong)}')
    # One limit of 16,384 for the side must change what is over it, and nothing else. One texel more is too few to show.
    capped = digests(run(program, '1'))
    changed = {key for key in golden if capped[key] != golden[key]}
    longer = {key for key in golden if int(key.split('/')[1]) > 16385}
    if not longer <= changed or any(int(key.split('/')[1]) <= 16384 for key in changed):
        sys.exit('sides that are cut to 16,384 go unnoticed, or change shorter ones')
    if run(program, 'size').stdout.split() != ['0', '1']:
        sys.exit('the largest cubemap is not one of 32,768 texels a side')
    taken, stopped = run(program, 'several', '8192'), run(program, 'several', '8193')
    if taken.stdout != 'read\n' or stopped.returncode != -6 or 'a gradient read with maxAnisotropy over 1 is not there' not in stopped.stderr:
        sys.exit('several samples do not stop at sides over 8,192')
    print(f'{len(golden)} lines of 1,024 reads like the GB10, and {len(changed)} change with sides cut to 16,384')


if __name__ == '__main__':
    main()
