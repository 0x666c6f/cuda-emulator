"""Checks a proof manifest (docs/PROOF_MANIFEST.md) and counts its complete proofs.

    python3 tools/proof_manifest.py MANIFEST.json --ledger LEDGER.json [--artifacts DIR] [--target FILE --trust DIR --reviewer NAME]
    python3 tools/proof_manifest.py MANIFEST.json --ledger LEDGER.json --artifacts DIR --target FILE --decision ID

A manifest cannot accept itself: device_match and complete need a decision that the named reviewer signed. The keys and
the lists of what was revoked are in the --trust folder of whoever runs the check. The second form checks one proof that
has no decision yet, and prints what its reviewer would sign."""
import argparse, base64, datetime, hashlib, itertools, json, re, subprocess, sys
from pathlib import Path

SCHEMA, RUN, DECISION = ('sparkplug-cuda-emulator-' + s for s in ('proof/2', 'run/1', 'decision/2'))
STATES = ('planned', 'held', 'failed', 'cpu_match', 'device_match', 'complete')
TRACE, CPU, DEVICE, CPU_ROUTE, CUDA_ROUTE, COVERAGE = LABELS = (
    'SOURCE_TRACE', 'HOST_EMULATOR_PASS', 'DEVICE_GOLDEN_MATCH', 'ORDINARY_CPU_ROUTE_PASS', 'ORDINARY_CUDA_ROUTE_PASS', 'PRODUCTION_COVERAGE')
AXES = ('kernel', 'host_only', 'comparator', 'cli', 'abi')  # only a kernel has no "n/a: reason"
CLOSED, OPEN = 'RETAINED_SUFFICIENT', ('RECONCILABLE_OFFLINE', 'NEEDS_SCOPED_LIVE_WITNESS')
# Tests may use the same build. Each build receipt belongs to one ID and one key.
BUILD = {
    'CPU_and_device_ELFs_loaded_libraries_and_cubin_SASS',
    'clean_checkout_before_after_and_all_producer_digests',
    'pinned_selector_launcher_wrapper_allowlist_and_proof',
    'target_specific_vendor_toolchain_version_arch_flags_environment',
    'transitive_headers_sysroot_codegen_depfiles_archives_objects_maps_and_unique_symbol_resolution'}
DEVICE_ONLY = {
    'device_capture_producer_driver_hardware_raw_guarded_outputs',
    'normalized_pointers_layout_aliases_strides_launch_topology',
    'occupied_private_lock_live_positive_and_uncovered_no_execution'}
PROVENANCE = BUILD | DEVICE_ONLY | {
    'actual_mutation_control_receipts',
    'exact_ID_full_roster_ordered_shapes_seeds_ordered_args_and_raw_inputs',
    'independent_scalar_oracle_and_cpu_raw_outputs',
    'independent_target_receipt_and_revocation_check'}
INTS = {'bool': 1, 'u8': 1, 'i8': 1, 'u16': 2, 'i16': 2, 'u32': 4, 'i32': 4, 'u64': 8, 'i64': 8}
FLOATS = {'f16': 2, 'bf16': 2, 'f32': 4, 'f64': 8}
SHA, GIT, NAME = (re.compile(r) for r in ('[0-9a-f]{64}', '[0-9a-f]{40}', '[A-Za-z0-9_][A-Za-z0-9_.-]*'))
INCLUDE = re.compile(rb'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', re.M)


class Wrong(Exception):
    pass


def need(ok, what):
    if not ok:
        raise Wrong(what)


def obj(v, keys, what):
    """Exactly these fields: one more, such as a similar test's name, is no evidence."""
    need(isinstance(v, dict), f'{what} is no object')
    need(set(v) == set(keys.split()), f'{what} has the fields {sorted(v)}, not {sorted(keys.split())}')
    return v


def sha(v, what, kind=SHA):
    need(isinstance(v, str) and kind.fullmatch(v), f'{what} is no hash')
    return v


def count(v, what):
    need(type(v) is int and v >= 0, f'{what} is no count')
    return v


def words(v, what):
    need(isinstance(v, str) and v.strip(), f'{what} is empty')
    return v


def listed(v, what):
    need(isinstance(v, list), f'{what} is no list')
    return v


def some(v, what):
    need(isinstance(v, list) and v, f'{what} is no list with something in it')
    return v


def when(v, what):
    try:
        return datetime.datetime.strptime(v, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=datetime.timezone.utc)
    except (TypeError, ValueError):
        raise Wrong(f'{what} is no time such as 2026-01-31T12:00:00Z') from None


def known(v, streams, what):
    need(isinstance(v, str) and v in streams, f'{what}: {v!r} is no recorded stream')
    return streams[v]


def na(v):
    return isinstance(v, str) and v.startswith('n/a: ') and v[5:].strip() != ''


def canon(v):
    return json.dumps(v, sort_keys=True, separators=(',', ':')).encode()


def same(a, b):
    return canon(a) == canon(b)  # unlike ==, tells 1 from true


def hashed(b):
    return hashlib.sha256(b).hexdigest()


def digest(ids):
    return hashed(''.join(i + '\n' for i in sorted(ids)).encode())


def load(b, what):
    """JSON that says one thing: a name that is there twice would be read as its last value only."""
    def once(pairs):
        need(len({k for k, _ in pairs}) == len(pairs), f'{what} has a field twice')
        return dict(pairs)

    def number(c):
        raise Wrong(f'{what} has the number {c}')
    try:
        return json.loads(b, object_pairs_hook=once, parse_constant=number)
    except ValueError:
        raise Wrong(f'{what} is no JSON') from None


class Evidence:
    """The files behind one manifest. A receipt is of one ID and one purpose."""

    def __init__(self, folder):
        self.folder, self.used, self.plain, self.captures = folder, {}, set(), set()
        self.ranges, self.source_hashes, self.cases = {}, {}, {}
        self.programs, self.material = {}, set()
        self.entry(None)

    def entry(self, name):
        self.id, self.opened = name, set()

    def open(self, h, what, receipt=False):
        sha(h, what)
        need(receipt or h not in self.used, f'{what} is a receipt of {self.used.get(h)}')
        if not receipt:
            self.plain.add(h)
        need(self.folder is not None, f'{what}: a claim needs --artifacts')
        f = self.folder / h
        need(f.is_file() and not f.is_symlink(), f'{what}: no artifact {h}')
        b = f.read_bytes()
        need(hashed(b) == h, f'{what}: artifact {h} has other bytes')
        self.opened.add(h)
        return b

    def claim(self, h, what):
        b = self.open(h, what, receipt=True)
        need(h not in self.plain, f'{what} is a source, a program or an input')
        if h in self.used:
            purpose, owner = self.used[h]
            raise Wrong(f'{what} is the {purpose} of {owner}: a proof is of one ID')
        self.used[h] = (what, self.id)
        return b

    def capture(self, run, stream, want):
        """The bytes that this run wrote, in a file of its own."""
        what = f'capture runs/{run}/{stream["name"]}'
        f = self.folder / 'runs' / run / stream['name']
        need(f.is_file() and not any(p.is_symlink() for p in (f, f.parent, f.parent.parent)), f'{what} is no file')
        s = f.stat()
        need((s.st_dev, s.st_ino) not in self.captures, f'{what} is the file of another capture')
        self.captures.add((s.st_dev, s.st_ino))
        b = f.read_bytes()
        need(len(b) == stream['bytes'] and hashed(b) == want, f'{what} has other bytes')
        return b


def stream(s, output, at):
    """One buffer: where its elements are, and what is around them."""
    obj(s, 'name bytes sha256 dtype shape strides offset alias nonfinite' + ' prefill guard' * output, at)
    need(isinstance(s['name'], str) and NAME.fullmatch(s['name']) and s['name'] not in ('dispatch', 'refusals'), f'{at}: {s["name"]!r} is no stream name')
    at = s['name']
    count(s['bytes'], f'{at}: bytes'), count(s['offset'], f'{at}: offset'), sha(s['sha256'], at)
    t = s['dtype']
    packed = isinstance(t, str) and t.startswith('packed:') and t[7:].strip()
    need(isinstance(t, str) and (t in INTS or t in FLOATS or packed), f'{at}: dtype {t!r}')
    size = 1 if packed else INTS.get(t) or FLOATS[t]
    for k in ('shape', 'strides'):
        for n in some(s[k], f'{at}: {k}'):
            count(n, f'{at}: {k}')
    need(len(s['shape']) == len(s['strides']), f'{at}: shape and strides have other lengths')
    end = s['offset'] + (sum((n - 1) * d for n, d in zip(s['shape'], s['strides'])) + size if all(s['shape']) else 0)
    need(s['nonfinite'] in (('none',) if t in INTS else ('bits', 'refused')), f'{at}: nonfinite {s["nonfinite"]!r} for {t}')
    before = after = 0
    if output:
        need(s['bytes'] > 0 and all(s['shape']), f'{at} is empty')
        p, g = s['prefill'], s['guard']
        need(p is None or isinstance(p, str) and re.fullmatch('([0-9a-f]{2})+', p) and p.strip('0'), f'{at}: prefill is no pattern in hex with a bit set')
        need(isinstance(g, list) and len(g) == 2, f'{at}: guard is not two sizes')
        before, after = (count(n, f'{at}: guard') for n in g)
        need(p is not None or before == after == 0, f'{at}: a guard needs a prefill')
    need(before <= s['offset'] and end <= s['bytes'] - after, f'{at}: its elements end at {end}, outside its {s["bytes"]} bytes and guards')


def layout(s):
    """Collapse contiguous dimensions. Reject ambiguous overlapping views."""
    size = FLOATS.get(s['dtype'], INTS.get(s['dtype'], 1))
    span = width = size
    axes = []
    for stride, n in sorted(zip(s['strides'], s['shape'])):
        if n <= 1:
            continue
        need(stride >= span, f'{s["name"]}: overlapping elements')
        if not axes and stride == width:
            width *= n
        else:
            axes.append((stride, n))
        span += (n - 1) * stride
    return width, axes[::-1]


def element_byte(s, i):
    i -= s['offset']
    if i < 0:
        return False
    width, axes = layout(s)
    for stride, n in axes:
        index, i = divmod(i, stride)
        if index >= n:
            return False
    return i < width


def check_elements(s, b, inputs):
    """Compare only logical elements, including in transposed and padded buffers."""
    name, dtype = s['name'], s['dtype']
    width, axes = layout(s)
    alias = s['alias']
    if alias:
        initial = known(alias['stream'], inputs, name)
        start = alias['offset']
        initial = initial[start:start + len(b)]
        need(len(initial) == len(b), f'{name}: alias exceeds the input')
        pattern = None
    else:
        pattern = bytes.fromhex(s['prefill']) if s['prefill'] else None
    changed, prev = False, 0
    for indices in itertools.product(*(range(n) for _, n in axes)):
        lo = s['offset'] + sum(i * d for i, (d, _) in zip(indices, axes))
        hi = lo + width
        if alias:
            need(b[prev:lo] == initial[prev:lo], f'{name}: changed alias guard or padding')
            changed |= b[lo:hi] != initial[lo:hi]
        elif pattern and not changed:
            offset = lo % len(pattern)
            period = pattern[offset:] + pattern[:offset]
            changed = b[lo:hi] != (period * (width // len(period) + 1))[:width]
        if s['nonfinite'] == 'refused':
            need(dtype in FLOATS, f'{name}: unknown nonfinite encoding')
            mask = {'f16': 0x7c00, 'bf16': 0x7f80, 'f32': 0x7f800000, 'f64': 0x7ff0000000000000}[dtype]
            size = FLOATS[dtype]
            for i in range(lo, hi, size):
                need(int.from_bytes(b[i:i+size], 'little') & mask != mask, f'{name}: nonfinite element')
        prev = hi
    if alias:
        need(b[prev:] == initial[prev:], f'{name}: changed alias guard or padding')
    need(changed, f'{name}: untouched output elements or missing initial bytes')


def guarded(s, b):
    if s['prefill'] is not None:
        p = bytes.fromhex(s['prefill'])
        before, after = s['guard']
        whole = lambda a, z: bytes(p[i % len(p)] for i in range(a, z))
        need(b[:before] == whole(0, before) and b[len(b) - after:] == whole(len(b) - after, len(b)), f'{s["name"]}: a guard was written')


def argument(a, streams, at):
    need(isinstance(a, dict), f'{at} is no object')
    if 'stream' in a:
        obj(a, 'name stream offset', at)
        to = known(a['stream'], streams, at)
        need(count(a['offset'], f'{at}: offset') < max(1, to['bytes']), f'{at}: points behind {a["stream"]}')
    else:
        obj(a, 'name type value', at)
        t, v = a['type'], a['value']
        need(isinstance(t, str) and (t in INTS or t in FLOATS), f'{at}: type {t!r}, and a pointer is a stream with an offset')
        bits = 8 * (INTS.get(t) or FLOATS[t])
        low, high = (-(1 << bits - 1), 1 << bits - 1) if t[0] == 'i' else (0, 2 if t == 'bool' else 1 << bits)
        need(t in INTS and type(v) is int and low <= v < high or isinstance(v, str) and re.fullmatch('0x[0-9a-f]{%d}' % (bits // 4), v),
             f'{at}: the value is no {t}, nor its bits in hex')
    words(a['name'], f'{at}: name')


def launches(v, cases, streams):
    last = 0
    for i, l in enumerate(v):
        at = f'launch {i}'
        obj(l, 'case kernel grid block shared_bytes args', at)
        words(l['kernel'], f'{at}: kernel')
        count(l['shared_bytes'], f'{at}: shared_bytes')
        need(last <= count(l['case'], f'{at}: case') < cases, f'{at}: case {l["case"]} is not the next one')
        last = l['case']
        for k in ('grid', 'block'):
            need(isinstance(l[k], list) and len(l[k]) == 3 and all(type(x) is int and x > 0 for x in l[k]), f'{at}: {k} is not three sizes')
        for n, a in enumerate(some(l['args'], f'{at}: args')):
            argument(a, streams, f'{at}, argument {n}')


def refusals(v, p, axis, streams):
    ran, refused = {l['case'] for l in p['launches']}, {r['case'] for r in v if isinstance(r, dict) and 'case' in r and type(r['case']) is int}
    for i, r in enumerate(v):
        at = f'refusal {i}'
        obj(r, 'case locus result status_code message launches_after bytes_written intact control', at)
        need(count(r['case'], f'{at}: case') < len(p['cases']), f'{at}: there is no case {r["case"]}')
        need(r['locus'] in (('wrapper', 'shim') if axis == 'kernel' else ('wrapper', 'shim', 'host')), f'{at}: locus {r["locus"]!r}')
        words(r['result'], f'{at}: result'), words(r['message'], f'{at}: message')
        need(type(r['status_code']) is int, f'{at}: status_code is no integer')
        need(same([r['launches_after'], r['bytes_written']], [0, 0]) and r['case'] not in ran, f'{at}: something ran or was written after it')
        for s in some(r['intact'], f'{at}: intact'):
            known(s, streams, at)
        c = count(r['control'], f'{at}: control')
        need(c < len(p['cases']) and c not in refused and (axis != 'kernel' or c in ran), f'{at}: case {c} is no valid call that ran')


def falsifiers(p, axis, streams, good, e):
    broken, strong = set(), False
    for i, c in enumerate(some(p['falsifiers'], 'falsifiers')):
        obj(c, 'name defect kind breaks predicted_utc predicted observed_utc observed exit control_exit record_sha256', f'falsifier {i}')
        at = f'falsifier {words(c["name"], "falsifier name")}'
        words(c['defect'], f'{at}: defect')
        need(c['kind'] in ('compiled_mutant', 'altered_input', 'altered_record'), f'{at}: kind {c["kind"]!r}')
        need(c['breaks'] in ('inputs', 'dispatch', 'outputs'), f'{at}: breaks {c["breaks"]!r}')
        w = obj(c['predicted'], 'where index expected mutated', f'{at}: predicted')
        obj(c['observed'], 'where index expected mutated', f'{at}: observed')
        n = count(w['index'], f'{at}: index')
        if w['where'] in ('dispatch', 'refusals'):
            words(w['expected'], f'{at}: expected'), words(w['mutated'], f'{at}: mutated')
            need(n < len(p['launches' if w['where'] == 'dispatch' else 'refusals']), f'{at}: there is no {w["where"]} {n}')
        else:
            need(n < known(w['where'], streams, at)['bytes'], f'{at}: byte {n} is behind {w["where"]}')
            for k in ('expected', 'mutated'):
                need(isinstance(w[k], str) and re.fullmatch('[0-9a-f]{2}', w[k]), f'{at}: {k} is no byte in hex')
            need(good[w['where']][n] == int(w['expected'], 16), f'{at}: the good byte {n} of {w["where"]} is not {w["expected"]}')
        if c['breaks'] == 'outputs':
            need(any(s['name'] == w['where'] and element_byte(s, n) for s in p['outputs']),
                 f'{at}: the difference is outside output elements')
        elif c['breaks'] == 'inputs':
            need(not na(p['inputs']) and any(s['name'] == w['where'] and element_byte(s, n) for s in p['inputs']),
                 f'{at}: the difference is outside input elements')
        else:
            need(w['where'] in ('dispatch', 'refusals'), f'{at}: no dispatch difference')
        need(w['expected'] != w['mutated'], f'{at}: it changes nothing')
        need(same(w, c['observed']), f'{at} was not caught where it was predicted')
        need(when(c['predicted_utc'], f'{at}: predicted_utc') < when(c['observed_utc'], f'{at}: observed_utc'), f'{at}: predicted after it was seen')
        need(type(c['exit']) is int and c['exit'] != 0 and same(c['control_exit'], 0), f'{at}: the mutant must fail and the unchanged run pass')
        e.claim(c['record_sha256'], f'{at}: record')
        broken.add(c['breaks'])
        strong |= c['kind'] != 'altered_record' and c['breaks'] == 'outputs'
    must = {'outputs'} | ({'inputs'} if not na(p['inputs']) else set()) | ({'dispatch'} if p['launches'] else set())
    need(must <= broken, f'the falsifiers break only {sorted(broken)}')
    need(strong or axis != 'kernel', 'a changed record tests the comparison: no falsifier changes the kernel or its input and breaks outputs')


def run(m, x, side, h, e):
    """Opens one run's record. The end of the run, and the bytes it wrote."""
    p, at = x['proof'], f'{side} run'
    r = load(e.claim(h, at), at)
    obj(r, 'schema id side emulator consumer selector command host producer_sha256 started_utc finished_utc exit passed skipped streams launches refusals', at)
    need(r['schema'] == RUN and r['id'] == x['id'] and r['side'] == side, f'{at}: its record is of {r["schema"]!r}, {r["id"]!r}, {r["side"]!r}')
    need(same([r['emulator'], r['consumer']], [m['emulator'], m['consumer']]), f'{at} is of other commits')
    need(r['selector'] == p['selector'], f'{at} is of the test {r["selector"]!r}')
    words(r['command'], f'{at}: command'), words(r['host'], f'{at}: host')
    need(same([r['exit'], r['passed'], r['skipped']], [0, 1, 0]), f'{at}: exit {r["exit"]}, {r["passed"]} passed, {r["skipped"]} skipped, not one test that passed')
    end = when(r['finished_utc'], f'{at}: finished_utc')
    need(when(r['started_utc'], f'{at}: started_utc') <= end, f'{at} ends before it starts')
    program = r['producer_sha256']
    e.open(program, f'{at}: producer')
    need(program not in e.material, f'{at}: producer is source or data')
    # Routes carry no captures, but their programs still have a role across all IDs.
    role = {CPU_ROUTE: CPU, CUDA_ROUTE: DEVICE}.get(side, side)
    previous = e.programs.setdefault(program, role)
    need(previous == role, f'{at} has the program of the {previous} run')
    if side in (CPU_ROUTE, CUDA_ROUTE):
        need(r['streams'] is r['launches'] is r['refusals'] is None, f'{at}: a route records no bytes')
        return end, {}
    streams = [*([] if na(p['inputs']) else p['inputs']), *p['outputs']]
    need(isinstance(r['streams'], dict) and set(r['streams']) == {s['name'] for s in streams}, f'{at} has other streams')
    for s in streams:
        need(r['streams'][s['name']] == s['sha256'], f'{at}: {s["name"]} has other bytes')
    if side == 'REFERENCE':
        need(r['launches'] is None, f'{at}: the reference launches no kernel')
    else:
        need(same(r['launches'], p['launches']), f'{at}: the launches are not the expected ones')
    need(same(r['refusals'], p['refusals']), f'{at}: the refusals are not the expected ones')
    out = {}
    for s in p['outputs']:
        out[s['name']] = e.capture(h, s, s['sha256'])
        guarded(s, out[s['name']])
    return end, out


def sources(p, axis, e):
    def file(s, what):
        obj(s, 'path sha256', what)
        return words(s['path'], f'{what}: path'), e.open(s['sha256'], s['path'])
    text = file(p['source'], 'source')[1]
    case = e.claim(p['case_sha256'], 'case')
    need(case.strip() and case in text, 'the text of the case is not in its source')
    path, h = p['source']['path'], p['source']['sha256']
    need(e.source_hashes.setdefault(path, h) == h, f'{path}: conflicting source bytes')
    lo = text.index(case)
    hi = lo + len(case)
    need(text.find(case, lo + 1) < 0, 'ambiguous case text')
    ranges = e.ranges.setdefault(h, [])
    for a, b, other in ranges:
        need(hi <= a or b <= lo, f'case overlaps the source of {other}')
    normalized = hashed(b' '.join(case.split()))
    need(normalized not in e.cases, f'case reuses text of {e.cases.get(normalized)}')
    e.cases[normalized] = e.id
    ranges.append((lo, hi, e.id))
    kernels = [] if axis != 'kernel' and na(p['kernels']) else [file(s, 'a kernel') for s in some(p['kernels'], 'kernels')]
    headers = [file(s, 'a header') for s in listed(p['headers'], 'headers')]
    names = [n for n, _ in kernels + headers]
    need(len(set(names)) == len(names), 'a kernel or header is there twice')
    for n, b in kernels + headers:
        for i in INCLUDE.findall(b):
            i = re.sub(r'^(\.\.?/)+', '', i.decode(errors='replace'))
            need(any(o == i or o.endswith('/' + i) for o in names), f'{n} includes {i}, which is not listed')
    file(p['reference'], 'reference')
    need(p['reference']['sha256'] not in [s['sha256'] for s in [*([] if na(p['kernels']) else p['kernels']), *p['headers']]], 'the reference is the kernel itself')
    # Match the function identifier, never a template argument, comment or literal.
    code = b'\n'.join(b for _, b in kernels)
    return re.sub(rb"""//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""", b' ', code, flags=re.S)


def provenance(v, axis, signed, e):
    need(isinstance(v, dict) and set(v) == PROVENANCE, 'provenance has not exactly its 12 keys')
    for k in sorted(v):
        if na(v[k]):
            need(axis != 'kernel' and k in DEVICE_ONLY, f'{k}: n/a is not for this')
            continue
        obj(v[k], 'path sha256 class', k)
        need(v[k]['class'] in (CLOSED, *OPEN), f'{k}: class {v[k]["class"]!r}')
        need(v[k]['class'] == CLOSED or not signed, f'{k} is open')
        if v[k]['class'] == CLOSED or v[k]['sha256'] is not None:
            words(v[k]['path'], f'{k}: path')
            e.claim(v[k]['sha256'], k)


def kernel_outputs(p, streams, ran):
    """One named capture per output and run. Several launches may produce it within one case."""
    outputs = {s['name'] for s in p['outputs']}
    owners, pointers, regions = {}, {}, {}
    for case in sorted(ran):
        names = outputs.intersection(p['cases'][case]['streams'])
        need(names, f'case {case}: launched without an output')
        for name in sorted(names):
            need(name not in owners, f'{name}: shared output across launched cases')
            owners[name] = case

    # Resolve input aliases as well as output aliases before comparing addresses.
    def address(name, offset):
        alias = streams[name]['alias']
        if not alias:
            return name, offset
        base = alias['stream']
        need(streams[base]['alias'] is None, f'{name}: nested alias')
        need(alias['offset'] + streams[name]['bytes'] <= streams[base]['bytes'], f'{name}: alias exceeds its buffer')
        return base, alias['offset'] + offset

    for launch in p['launches']:
        for a in launch['args']:
            if 'stream' in a:
                need(a['stream'] in p['cases'][launch['case']]['streams'], 'argument outside its case')
                base, offset = address(a['stream'], a['offset'])
                pointers.setdefault(base, {}).setdefault(offset, set()).add(launch['case'])

    for s in p['outputs']:
        name = s['name']
        need(s['prefill'] is not None and all(s['guard']), f'{name}: a launch gets it without a prefill and a guard on both sides')
        need(name in owners, f'{name}: no launched case owns the output')
        base, start = address(name, 0)
        users = pointers.get(base, {}).get(start + s['offset'], set())
        need(owners[name] in users, f'{name}: no launch receives the output in case {owners[name]}')
        regions.setdefault(base, []).append((start, start + s['bytes'], name))
    for base, spans in regions.items():
        spans.sort()
        for left, right in zip(spans, spans[1:]):
            need(left[1] <= right[0], f'{left[2]} and {right[2]}: overlapping output buffers')
        # An interior pointer via a different alias still reaches this output.
        i = 0
        for offset, cases in sorted(pointers[base].items()):
            while i < len(spans) and offset >= spans[i][1]:
                i += 1
            if i < len(spans) and offset >= spans[i][0]:
                name = spans[i][2]
                need(cases == {owners[name]}, f'{name}: shared output pointer across launched cases')


def proof(m, x, e):
    """Everything but the decision. The time when the last run or falsifier ended."""
    p, axis, labels = x['proof'], x['axis'], x['labels']
    obj(p, 'author selector source case_sha256 kernels headers reference reference_run_sha256 cases inputs outputs launches refusals falsifiers provenance', 'proof')
    words(p['author'], 'author')
    selector = ' '.join(words(p['selector'], 'selector').split())
    other = e.used.setdefault(('selector', selector), x['id'])
    need(other == x['id'], f'the selector is that of {other}')
    need(selector == p['selector'], 'noncanonical selector')
    if axis != 'kernel':
        need(na(p['kernels']) and p['launches'] == [], 'nonkernel axis with kernels or launches')
    code = sources(p, axis, e)
    streams, inputs = {}, [] if axis != 'kernel' and na(p['inputs']) else some(p['inputs'], 'inputs')
    for output, v in ((False, inputs), (True, some(p['outputs'], 'outputs'))):
        for s in v:
            stream(s, output, 'an output' if output else 'an input')
            need(s['name'] not in streams, f'two streams are called {s["name"]}')
            streams[s['name']] = s
    for s in streams.values():
        if s['alias'] is not None:
            a = obj(s['alias'], 'stream offset', f'{s["name"]}: alias')
            to = known(a['stream'], streams, f'{s["name"]}: alias')
            need(to is not s, f'{s["name"]} is an alias of itself')
            need(count(a['offset'], f'{s["name"]}: alias') < max(1, to['bytes']), f'{s["name"]}: its alias is behind {a["stream"]}')
    seen = set()
    for i, c in enumerate(some(p['cases'], 'cases')):
        obj(c, 'ordinal seed scalars streams', f'case {i}')
        need(same(c['ordinal'], i), f'case {i} has the ordinal {c["ordinal"]}')
        need(type(c['seed']) is int or isinstance(c['seed'], str) and c['seed'][:6] == 'none: ' and c['seed'][6:].strip(), f'case {i}: seed is no integer and no "none: reason"')
        need(isinstance(c['scalars'], dict) and all(type(v) in (int, str) for v in c['scalars'].values()), f'case {i}: a scalar is an integer, or a string with its exact bits')
        for s in some(c['streams'], f'case {i}: streams'):
            known(s, streams, f'case {i}')
            seen.add(s)
    need(seen == set(streams), f'no case has the streams {sorted(set(streams) - seen)}')
    launches((some if axis == 'kernel' else listed)(p['launches'], 'launches'), len(p['cases']), streams)
    refusals(listed(p['refusals'], 'refusals'), p, axis, streams)
    for l in p['launches']:
        stem = l['kernel'].partition('<')[0].strip().split('::')[-1]
        need(re.fullmatch(r'[A-Za-z_]\w*', stem) and re.search(rb'\b%s\s*\(' % stem.encode(), code),
             f'{l["kernel"]} is in no listed kernel file')
    refused = [r['case'] for r in p['refusals']]
    need(len(set(refused)) == len(refused), 'duplicate refusal')
    ran = {l['case'] for l in p['launches']}
    if axis != 'kernel':
        # run/1 witnesses one ordinary host test, with no separate call trace.
        need(len(p['cases']) - len(refused) == 1, 'unwitnessed host cases')
        for s in p['outputs']:
            if s['alias']:
                need(streams[s['alias']['stream']]['alias'] is None, f'{s["name"]}: nested alias')
    else:
        need(ran | set(refused) == set(range(len(p['cases']))), 'case without launch or refusal')
        kernel_outputs(p, streams, ran)
    good = {s['name']: e.open(s['sha256'], s['name']) for s in inputs}
    for s in inputs:
        need(len(good[s['name']]) == s['bytes'], f'{s["name"]} has not {s["bytes"]} bytes')
    e.material.update(e.opened)
    e.material.update(s['sha256'] for s in p['outputs'])
    need(e.material.isdisjoint(e.programs), 'earlier producer is source or data')
    ends = []
    for side, h in (('REFERENCE', p['reference_run_sha256']), *((k, labels[k]['receipt_sha256']) for k in (CPU, DEVICE, CPU_ROUTE, CUDA_ROUTE) if labels[k]['state'] == 'pass')):
        end, out = run(m, x, side, h, e)
        ends.append(end)
        good.update(out)
    initial = {i['name']: good[i['name']] for i in inputs}
    for s in p['outputs']:
        check_elements(s, good[s['name']], initial)
    falsifiers(p, axis, streams, good, e)
    provenance(p['provenance'], axis, x['state'] != 'cpu_match', e)
    return max(ends + [when(c['observed_utc'], '') for c in p['falsifiers']])


def wanted(m, x, e):
    """What a decision is about: this proof, all of its files and these commits, and nothing else."""
    return {'schema': DECISION, 'id': x['id'], 'state': x['state'], 'emulator': m['emulator'], 'consumer': m['consumer'], 'roster': m['roster'],
            'case_sha256': x['proof']['case_sha256'], 'evidence': sorted(e.opened), 'entry_sha256': hashed(canon({k: v for k, v in x.items() if k != 'review'})),
            'author': x['proof']['author'], 'selector': x['proof']['selector'], 'axis': x['axis'],
            'exceptions': {k: v for k, v in [(k, l['state']) for k, l in x['labels'].items()] +
                           list(x['proof']['provenance'].items()) + [(k, x['proof'][k]) for k in ('kernels', 'inputs')] if na(v)}}


def independent(keys, reviewer, author):
    """Restrict the trust file to unique principals and raw Ed25519 keys.

    OpenSSH enforces time and namespace options, but ownership is unconditional.
    """
    identities, owners = {}, set()
    identifier = r'[A-Za-z0-9_][A-Za-z0-9_.@+-]*'
    option = r'(?:valid-before|valid-after|namespaces)="[A-Za-z0-9_./:+-]+"'
    line = re.compile(rf'({identifier})[ \t]+(?:{option}(?:,{option})*[ \t]+)?ssh-ed25519[ \t]+([A-Za-z0-9+/]+)(?:[ \t]+[^\r\n]*)?')
    for raw in keys.read_bytes().decode('ascii').split('\n'):
        raw = raw.strip(' \t')
        if not raw or raw.startswith('#'):
            continue
        match = line.fullmatch(raw)
        need(match and '\x00' not in raw, 'unsupported allowed_signers line')
        who, key = match.groups()
        need(len(key) == 68 and base64.b64decode(key, validate=True).startswith(b'\0\0\0\x0bssh-ed25519\0\0\0 '),
             'invalid Ed25519 public key')
        need(key not in owners, 'the author is the reviewer or another principal shares a key')
        need(who.casefold() not in identities, 'duplicate reviewer identity')
        identities[who.casefold()] = who
        owners.add(key)
    need(isinstance(reviewer, str) and re.fullmatch(identifier, reviewer), 'invalid reviewer')
    need(identities.get(reviewer.casefold()) == reviewer, 'unregistered reviewer')
    need(author.strip().casefold() != reviewer.casefold(), 'the author is the reviewer')
    need(re.fullmatch(identifier, author) and identities.get(author.casefold()) == author, 'unregistered author')


def signed(want, x, end, e, trust, reviewer):
    need(trust is not None and reviewer, 'its decision needs --trust and --reviewer')
    keys, revoked, dead = (trust / n for n in ('allowed_signers', 'revoked_keys', 'revoked_decisions'))
    for f in (keys, revoked, dead):
        need(f.is_file() and not f.is_symlink(), f'the trust folder has no {f.name}')
    need(e.folder.resolve() not in (trust.resolve(), *trust.resolve().parents), 'the trust folder is among the artifacts')
    v = obj(x['review'], 'decision_sha256 signature_sha256', 'review')
    text = e.claim(v['decision_sha256'], 'decision')
    e.claim(v['signature_sha256'], 'signature')

    def verified(who):
        try:
            return subprocess.run(['ssh-keygen', '-Y', 'verify', '-f', keys, '-I', who, '-n', DECISION, '-s', e.folder / v['signature_sha256'], '-r', revoked],
                                  input=text, capture_output=True).returncode == 0
        except (OSError, ValueError) as w:
            raise Wrong(f'ssh-keygen did not run: {w}') from None
    independent(keys, reviewer, x['proof']['author'])
    need(verified(reviewer), f'the decision has no valid signature of {reviewer}')
    d = obj(load(text, 'the decision'), ' '.join([*want, 'verdict', 'reviewer', 'issued_utc', 'expires_utc']), 'the decision')
    need(d['verdict'] == 'accepted', f'the verdict is {d["verdict"]!r}')
    need(d['reviewer'] == reviewer, f'the decision is of {d["reviewer"]!r}')
    for k in want:
        need(same(d[k], want[k]), f'the decision is about another {k}')
    now = datetime.datetime.now(datetime.timezone.utc)
    need(end <= when(d['issued_utc'], 'issued_utc') <= now, 'the decision was not made between the last run and now')
    need(now < when(d['expires_utc'], 'expires_utc'), 'the decision has expired')
    need(when(d['expires_utc'], 'expires_utc') - when(d['issued_utc'], 'issued_utc') <= datetime.timedelta(days=31),
         'decision lifetime exceeds 31 days')
    lines = [l for l in dead.read_text().split('\n') if l and l[0] != '#']
    need(v['decision_sha256'] not in [sha(l, 'a line of revoked_decisions') for l in lines], 'the decision was revoked')


def labelled(x, e):
    """The six labels, each on its own. Returns what each says without its reason."""
    v = obj(x['labels'], ' '.join(LABELS), 'labels')
    says = {}
    for k in LABELS:
        l = obj(v[k], 'state receipt_sha256', k)
        s = says[k] = 'n/a' if na(l['state']) else l['state']
        need(s in ('not_run', 'pass', 'fail', 'n/a'), f'{k}: {s!r} is not not_run, pass, fail or "n/a: reason"')
        need(s != 'n/a' or x['axis'] != 'kernel' and k in (DEVICE, CUDA_ROUTE), f'{k}: n/a is not for this')
        need(l['receipt_sha256'] is None or s in ('pass', 'fail') and k != COVERAGE, f'{k}: {s} has no receipt')
        if s == 'fail' or s == 'pass' and (k == TRACE or x['state'] == 'failed'):
            e.claim(l['receipt_sha256'], f'{k} receipt')
    ran, maybe = {'pass'}, {'pass', 'n/a'}
    later = {'not_run', 'pass', 'n/a'}
    allowed = {
        'planned': [{'not_run', 'pass'}] + [{'not_run'}] * 5,
        'held': [{'not_run', 'pass'}] + [{'not_run'}] * 5,
        'failed': [{'not_run', 'pass', 'fail', 'n/a'}] * 5 + [{'not_run'}],
        'cpu_match': [ran, ran, {'not_run', 'n/a'}, later, {'not_run', 'n/a'}, {'not_run'}],
        'device_match': [ran, ran, ran, later, later, {'not_run'}],
        'complete': [ran, ran, maybe, ran, maybe, ran]}[x['state']]
    for k, ok in zip(LABELS, allowed):
        need(says[k] in ok, f'{k} is {says[k]} in the state {x["state"]}')
    need(x['state'] != 'failed' or 'fail' in says.values(), 'no label says what failed')


def admission(m, target, x, scope):
    """The verifier supplies the candidate and independent assignment, never the proof author."""
    need(target is not None, 'proof requires --target')
    obj(target, 'emulator consumer ledger_sha256 claims', 'target')
    for side in ('emulator', 'consumer'):
        need(same(target[side], m[side]), f'stale {side} candidate')
    need(target['ledger_sha256'] == m['roster']['ledger_sha256'], 'other target ledger')
    need(isinstance(target['claims'], dict) and x['id'] in target['claims'], 'no target assignment')
    assignment = obj(target['claims'][x['id']], 'axis author selector', 'target assignment')
    need(x['axis'] == assignment['axis'], 'axis differs from the target assignment')
    if x['axis'] != 'kernel':
        allowed = {'layout': 'abi', 'ABI layout only': 'abi', 'CUDA runtime, host comparator': 'comparator',
                   'host_only': 'host_only', 'cli': 'cli', 'comparator': 'comparator', 'abi': 'abi'}
        need(isinstance(scope, str) and allowed.get(scope) == x['axis'], 'ledger scope requires kernel')
    for k in ('author', 'selector'):
        need(x['proof'][k] == assignment[k], f'{k} differs from the target assignment')


def check(m, ledger, artifacts=None, trust=None, reviewer=None, draft=None, *, target=None):
    """The number of entries in each state, or what the reviewer of the entry `draft` would sign. Raises Wrong."""
    obj(m, 'schema emulator consumer roster entries', 'the manifest')
    need(m['schema'] == SCHEMA, f'schema {m["schema"]!r}')
    c = obj(m['consumer'], 'name commit tree', 'consumer')
    words(c['name'], 'consumer name')
    for x in (obj(m['emulator'], 'commit tree api abi', 'emulator'), c):
        sha(x['commit'], 'commit', GIT), sha(x['tree'], 'tree', GIT)
    need(count(m['emulator']['api'], 'api') and count(m['emulator']['abi'], 'abi'), 'API and ABI start at 1')
    r = obj(m['roster'], 'count sha256 ledger_sha256 kernel_scopes', 'roster')
    need(r['ledger_sha256'] == hashed(ledger), 'the ledger is not the one of the manifest')
    ledger = load(ledger, 'the ledger')
    need(isinstance(ledger, dict) and isinstance(ledger.get('rows'), dict) and ledger['rows'], 'the ledger has no rows')
    rows = ledger['rows']
    need(isinstance(ledger.get('proof_requirements'), (dict, list)) and set(ledger['proof_requirements']) == PROVENANCE, 'the ledger asks for other provenance')
    need(same([r['count'], r['sha256']], [len(rows), digest(rows)]), 'the roster is not the list of IDs')
    scopes = {i: v.get('scope') if isinstance(v, dict) else None for i, v in rows.items()}
    need(all(isinstance(scope, str) and scope in scopes.values() for scope in some(r['kernel_scopes'], 'kernel_scopes')), 'a kernel scope is not in the ledger')
    names = [x.get('id') if isinstance(x, dict) else None for x in some(m['entries'], 'entries')]
    need(names == sorted(rows), 'the entries are not every ID of the list once, in order')
    need(draft is None or draft in rows, f'there is no {draft}')
    states, e, decision = dict.fromkeys(STATES, 0), Evidence(artifacts), None
    for x in m['entries']:
        try:
            e.entry(x['id'])
            obj(x, 'id axis state reason next_gate limits labels proof review', 'the entry')
            state = x['state']
            need(state in STATES, f'state {state!r}')
            need(x['axis'] in AXES, f'axis {x["axis"]!r}')
            need(x['axis'] == 'kernel' or scopes[x['id']] not in r['kernel_scopes'], f'the ledger says {scopes[x["id"]]!r}, so the axis is kernel')
            claims = STATES.index(state) >= STATES.index('cpu_match')
            for k, on in (('reason', not claims), ('next_gate', state != 'complete'), ('limits', claims)):
                words(x[k], k) if on else need(x[k] is None, f'{k} is not for {state}')
            labelled(x, e)
            if claims:
                end = proof(m, x, e)
                admission(m, target, x, scopes[x['id']])
            else:
                need(x['proof'] is None, 'has a proof and does not claim it')
            if state in ('device_match', 'complete') and x['id'] != draft:
                signed(wanted(m, x, e), x, end, e, trust, reviewer)
            else:
                need(x['review'] is None, 'has a review and nothing to decide')
            if x['id'] == draft:
                need(state in ('device_match', 'complete'), f'nothing to decide in the state {state}')
                decision = {**wanted(m, x, e), 'verdict': None, 'reviewer': None, 'issued_utc': None, 'expires_utc': None}
        except Wrong as w:
            raise Wrong(f'{x["id"]}: {w}') from None
        states[state] += 1
    return decision if draft is not None else states


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('manifest', type=Path)
    a.add_argument('--ledger', type=Path, required=True)
    a.add_argument('--artifacts', type=Path)
    a.add_argument('--trust', type=Path)
    a.add_argument('--target', type=Path, help='independent candidate and per-ID assignments')
    a.add_argument('--reviewer')
    a.add_argument('--decision', metavar='ID')
    a = a.parse_args(argv)
    try:
        target = None
        if a.target:
            if a.artifacts:
                need(a.artifacts.resolve() not in a.target.resolve().parents, 'target among artifacts')
            target = load(a.target.read_bytes(), 'the target')
        m = load(a.manifest.read_bytes(), 'the manifest')
        s = check(m, a.ledger.read_bytes(), a.artifacts, a.trust, a.reviewer, a.decision, target=target)
    except (Wrong, OSError, UnicodeError, RecursionError, OverflowError) as w:
        print(f'refused: {w}')
        return 1
    if a.decision is not None:
        print(json.dumps(s, indent=1))
        return 0
    if any(s[k] for k in ('cpu_match', 'device_match', 'complete')):
        for side in ('emulator', 'consumer'):
            print(f'{side} commit {m[side]["commit"]} tree {m[side]["tree"]}')
    n = sum(s.values())
    print(', '.join(f'{k} {v}' for k, v in s.items()) + f' of {n}')
    print(f'complete: {s["complete"]}/{n}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
