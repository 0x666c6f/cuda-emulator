# SPDX-License-Identifier: Apache-2.0
"""python3 -IB cases.py FOLDER   writes forms.inc and cases.bin for late.cu, and expected() works out what must come out from the text of PTX: a state names its phase, which has ended or not"""
import random, struct, sys
CASES, PHASES, WORDS, MOST = 32, 6, 8, (1 << 20) - 1; UNSET = 0xDEADBEEF
FORMS = [f'mbarrier.{w}{o}{s}.b64' for w in ('test_wait', 'try_wait') for o in ('', '.relaxed.cta', '.relaxed.cluster', '.acquire.cta', '.acquire.cluster') for s in ('', '.shared', '.shared::cta')]


def make():
    """(count, [(arrivals ahead, bytes, how many of them drop out)]). At least one arrival is missing beside the late one in each phase"""
    rng, out = random.Random(20261231), []
    for _ in FORMS:
        for i in range(CASES):
            n = first = rng.choice([3, 4, rng.randrange(5, 40), rng.randrange(40, MOST), MOST]); turns = []
            for p in range(PHASES):
                ahead = rng.choice([1, 0, n - 2, rng.randrange(n - 1)]); drop = rng.choice([0, 0, min(ahead, 1), rng.randrange(ahead + 1)])
                if n - drop < 3: drop = 0
                turns.append((ahead, rng.choice([0, 1, 4096, rng.randrange(MOST)]), drop)); n -= drop
            out.append((first, turns))
    return out
def packed(cases): return b''.join(struct.pack(f'<{1 + 3 * PHASES}I', n, *(x for t in turns for x in t)) for n, turns in cases)
def expected(cases, stale=False):
    out = []
    for n, turns in cases:
        for ahead, _, drop in turns: out += [1, 1, 1, n - ahead, int(stale), 1, UNSET, UNSET]; n -= drop
    return struct.pack(f'<{len(out)}I', *out)
def forms():
    lines = [f'WAIT({i}, asm volatile("{{ .reg .pred p; {n} p, [%1], %2; selp.u32 %0, 1, 0, p; }}" : "=r"(yes) : {chr(34)}{"r" if ".shared" in n else "l"}{chr(34)}({"to" if ".shared" in n else "wide"}), "l"(state) : "memory"))' for i, n in enumerate(FORMS)]
    return '#ifdef WAIT\n' + '\n'.join(lines) + f'\n#else\nconstexpr U kForms = {len(FORMS)}, kCases = {CASES}, kPhases = {PHASES}, kWords = {WORDS};\n#endif\n'


if __name__ == '__main__': open(f'{sys.argv[1]}/forms.inc', 'w').write(forms()); open(f'{sys.argv[1]}/cases.bin', 'wb').write(packed(make()))
