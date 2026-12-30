# SPDX-License-Identifier: Apache-2.0
"""python3 -IB cases.py FOLDER [wrong]   writes forms.inc and cases.bin for spellings.cu, and expected() works out what must come out

Every spelling of an arrival, of a change of the bytes and of a wait at an mbarrier that ptxas 13.5 takes for an sm_121a: 176. What must come out follows from the text of PTX: a phase ends when no arrival and no byte is missing,
and one that drops out is not expected in the next phase."""
import random, struct, sys
SPACES, CASES, MOST, UNSET = ('', '.shared', '.shared::cta', '.shared::cluster'), 32, (1 << 20) - 1, 0xDEADBEEF
WORDS = 12
def orders(strong): return ['', *(f'.{o}.{s}' for o in ('relaxed', strong) for s in ('cta', 'cluster'))]
# (name, kind, takes an address of 64 bits, is of another block, drops out, has a parity)
FORMS = [(f'mbarrier.{a}{more}{o}{s}.b64', kind, not s, s.endswith('cluster'), a.endswith('drop'), False) for a in ('arrive', 'arrive_drop') for more, kind in (('', 'arrive'), ('.noComplete', 'part'), ('.expect_tx', 'expecting'))
         for o in orders('release') for s in SPACES if kind != 'part' or o in ('', '.release.cta') and s != '.shared::cluster'] \
      + [(f'mbarrier.{k}{o}{s}.b64', k, not s, s.endswith('cluster'), False, False) for k in ('expect_tx', 'complete_tx') for o in orders('')[:3] for s in SPACES] \
      + [(f'mbarrier.{w}{p}{o}{s}.b64', 'wait', not s, False, False, bool(p)) for w in ('test_wait', 'try_wait') for p in ('', '.parity') for o in orders('acquire') for s in SPACES[:3]]


def make():
    """For each spelling and block: how many arrive, how many do so at once, the bytes expected before, those of the instruction, and the parity of the first phase"""
    rng, out = random.Random(20261230), []
    for name, kind, *_ in FORMS:
        for i in range(CASES):
            n = rng.choice([3, 4, rng.randrange(3, 40), rng.randrange(3, 40), rng.randrange(3, MOST + 1), MOST]); c = 1 if kind == 'expecting' or i % 4 == 0 else rng.choice([1, 2, n - 1, rng.randrange(1, n)]); before = rng.choice([0, 0, 16, rng.randrange(1, 1 << 19)]); k = rng.choice([1, 16, rng.randrange(1, 1 << 19)])
            if kind == 'complete_tx': before = max(before, 2); k = rng.choice([before, 1, rng.randrange(1, before + 1)])
            out.append((n, c, before, k, rng.randrange(2)))
    return out
def packed(cases): return b''.join(struct.pack('<5I', *c) for c in cases)
def expected(cases, wrong=False):
    """`wrong`, the control: every wait looks at the other phase, and nobody drops out"""
    out = []
    for i, (n, c, before, k, _) in enumerate(cases):
        _, kind, _, remote, drops, parity = FORMS[i // CASES]; see = lambda x: int(bool(x) != wrong); w = [UNSET] * WORDS
        if kind == 'wait': w[:8] = [n, see(0), see(1), see(0), see(1), n, see(0), see(1)]
        else:
            arrived = c if kind in ('arrive', 'part', 'expecting') else 0; bytes_ = before + (k if kind in ('expecting', 'expect_tx') else -k if kind == 'complete_tx' else 0)
            if arrived and not remote: w[0] = n
            w[1:5] = [see(0), see(1), n - arrived, see(not bytes_)]
            if bytes_ > 1: w[5] = see(0)
            if bytes_: w[6] = see(1)
            w[7], w[8] = n - (arrived if drops and not wrong else 0), see(1)
        out += w
    return struct.pack(f'<{len(out)}I', *out)
def forms(wrong=False):
    lines = []
    for i, (name, kind, wide, remote, drops, parity) in enumerate(FORMS):
        if wrong: name = name.replace('arrive_drop', 'arrive')
        a, where = ('"l"(wide)', '') if wide else ('"r"(to)', '')
        if kind == 'wait':
            what = '"r"(parity)' if parity else '"l"(state)'
            lines.append(f'WAIT({i}, asm volatile("{{ .reg .pred p; {name} p, [%1], %2; selp.u32 %0, 1, 0, p; }}" : "=r"(yes) : {a}, {what} : "memory"))')
        elif kind in ('expect_tx', 'complete_tx'): lines.append(f'DO({i}, asm volatile("{name} [%0], %1;" : : {a}, "r"(k) : "memory"))')
        elif remote: lines.append(f'DO({i}, asm volatile("{name} _, [%0], %1;" : : {a}, "r"({"k" if kind == "expecting" else "c"}) : "memory"))')
        elif kind == 'arrive' and i % 2: lines.append(f'DO({i}, if (c == 1) asm volatile("{name} %0, [%1];" : "=l"(state) : {a} : "memory"); else asm volatile("{name} %0, [%1], %2;" : "=l"(state) : {a}, "r"(c) : "memory"))')
        else: lines.append(f'DO({i}, asm volatile("{name} %0, [%1], %2;" : "=l"(state) : {a}, "r"({"k" if kind == "expecting" else "c"}) : "memory"))')
    kinds = {'arrive': 0, 'part': 0, 'expecting': 0, 'expect_tx': 1, 'complete_tx': 1, 'wait': 2}; signs = {'expecting': 1, 'expect_tx': 1, 'complete_tx': -1}
    lines.append(f'constexpr U kForms = {len(FORMS)}, kCases = {CASES}, kWords = {WORDS};')
    lines.append('struct Form { unsigned char kind, remote; signed char sign; };\n__device__ inline Form form_of(U f) {\n  switch (f) {')
    lines += [f'    case {i}: return {{{kinds[k]}, {int(r)}, {signs.get(k, 0)}}};' for i, (_, k, _, r, _, _) in enumerate(FORMS)]
    return '\n'.join(lines + ['  }\n  return {};\n}', ''])


if __name__ == '__main__':
    open(f'{sys.argv[1]}/forms.inc', 'w').write('#ifdef WAIT\n' + forms('wrong' in sys.argv).replace('constexpr U kForms', '#else\nconstexpr U kForms') + '#endif\n'); open(f'{sys.argv[1]}/cases.bin', 'wb').write(packed(make()))
