# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py judge FILE            the words of main.cpp, from a GB10 too, against the rule and gb10.txt
python3 -IB check.py run PLAIN RACES       both builds of main.cpp, in several orders of the lanes and blocks
python3 -IB check.py falsify CXX LIBRARY   faults put into the emulator must show in main.cpp or races.cpp, and what nvcc refuses must not compile"""
import array, concurrent.futures, hashlib, math, os, pathlib, resource, shutil, struct, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; EMU = HERE.parents[1] / "emu"; FULL = (1 << 64) - 1
TYPES = [("signed char", 1, "s"), ("unsigned char", 1, "u"), ("short", 2, "s"), ("unsigned short", 2, "u"), ("int", 4, "s"), ("unsigned", 4, "u"), ("long long", 8, "s"), ("unsigned long long", 8, "u"),
         ("__int128", 16, "s"), ("unsigned __int128", 16, "u"), ("float", 4, "f"), ("double", 8, "f"), ("enum", 4, "e")]
CHANGES = ["add", "sub", "min", "max"]; LOGIC = ["and", "or", "xor"]
OPS = [f"fetch_{x}" for x in CHANGES] + CHANGES + [f"fetch_{x}" for x in LOGIC] + LOGIC + ["load", "store", "exchange", "cas", "cas unlike", "load_n", "store_n", "exchange_n", "cas_n", "cas_n unlike"]
BLOCKS, THREADS, FEW, WORDS, ROUNDS = 4, 128, 64, 5, 4
F32 = [0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x00800000, 0x80800000, 0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC01234, 0xFFA05678, 0x33800000]
F64 = [0, 1 << 63, 1, 1 << 63 | 1, 0x000FFFFFFFFFFFFF, 0x0010000000000000, 0x8010000000000000, 0x3FF0000000000000, 0xBFF0000000000000, 0x7FEFFFFFFFFFFFFF, 0xFFEFFFFFFFFFFFFF, 0x7FF0000000000000,
       0xFFF0000000000000, 0x7FF8000000001234, 0xFFF4000000005678, 0x3CA0000000000000]


def some(x):
    x &= FULL; x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 & FULL; x = (x ^ x >> 27) * 0x94D049BB133111EB & FULL
    return x ^ x >> 31


def special(kind, size, i):
    if kind == "f": return (F32 if size == 4 else F64)[i]
    top = 1 << 8 * size - 1
    return [0, 1, 2, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 1 << 31, 1 << 63, top, top - 1, top + 1, (1 << 128) - 1, (1 << 128) - 2, ((1 << 128) - 1) // 3][i] & (1 << 8 * size) - 1


def floats(op, size, a, b, shared):
    """add, sub, min and max on the bits of a (the word) and b, as a GB10 does them."""
    one, bits, exponent, quiet, sign = ("<f", "<I", 0x7F800000, 0x7FFFFFFF, 1 << 31) if size == 4 else ("<d", "<Q", 0x7FF << 52, 1 << 51, 1 << 63)
    value = lambda x: struct.unpack(one, struct.pack(bits, x))[0]
    nan = lambda x: x & ~sign > exponent
    memory = op == "add" and not shared  # the unit of global memory. Everything else is done as the lane's instructions do
    if op in ("min", "max"):
        if nan(a) and nan(b): return quiet if size == 4 else b | quiet
        if nan(a) or nan(b): return b if nan(a) else a
        key = lambda x: -(x & ~sign) - 1 if x & sign else x
        return (min if op == "min" else max)(a, b, key=key)
    if nan(a) or nan(b):
        if size == 4: return quiet
        return (b if nan(b) else a) if memory else (b if nan(b) and (op == "sub" or not nan(a)) else a) | quiet  # shared memory keeps the first of two, a lane's sub the second
    if op == "sub": b ^= sign
    if memory and size == 4: a, b = [x if x & exponent else x & sign for x in (a, b)]
    x, y = value(a), value(b)
    if math.isinf(x) and math.isinf(y) and x != y: return quiet if size == 4 else 0xFFF8 << 48
    s = x + y  # of two FP32 numbers in FP64 and then rounded: the same as rounded once
    try: r = struct.unpack(bits, struct.pack(one, s))[0]
    except OverflowError: r = exponent | (sign if s < 0 else 0)
    return r if not memory or size == 8 or r & exponent else r & sign


def once(kind, size, op, seed, me, shared):
    full = (1 << 8 * size) - 1; at = size * (me % THREADS % (16 // size)) * 8
    word = some(seed * 16 + 2) | some(seed * 16 + 3) << 64
    a, b = (special(kind, size, me // 16), special(kind, size, me % 16)) if me < 256 else ((some(seed * 16 + 7) << 64 | some(seed * 16 + 6)) & full, (some(seed * 16 + 9) << 64 | some(seed * 16 + 8)) & full)
    signed = lambda x: x - (full + 1) if kind == "s" and x >> 8 * size - 1 else x
    name = op.replace("fetch_", ""); old, new, done = a, a, 0
    if name in LOGIC: old, new = (0, a) if kind == "f" else (a, {"and": a & b, "or": a | b, "xor": a ^ b}[name])
    elif name in CHANGES:
        if kind == "e": old = 0
        elif kind == "f": new = floats(name, size, a, b, shared)
        else: new = {"add": a + b, "sub": a - b, "min": min(a, b, key=signed), "max": max(a, b, key=signed)}[name] & full
    elif "_n" in name and kind in "ef": old = 0
    elif "store" in name or "exchange" in name: new = b
    elif "cas" in name: done = "unlike" not in name; new = b if done else a
    if op in CHANGES + LOGIC or "store" in op: old = 0
    word = word & ~(full << at) | new << at
    return [old & FULL, old >> 64, word & FULL, word >> 64, done]


def common():
    n = BLOCKS * THREADS; wide = (41 + n * ROUNDS * (1 << 64 | FULL - 255)) & (1 << 128) - 1; x = 0
    for i in range(n * ROUNDS): x ^= some(i)
    signed = lambda v, bits: (v + (1 << bits - 1)) % (1 << bits) - (1 << bits - 1)
    each = n // 4 * ROUNDS; ones = sum(2 << i for i in range(31))
    # BLOCKS * 32 lanes have each byte, and as many each remainder of two
    data = struct.pack("<QQQdfiiiiII4B2hI", wide & FULL, wide >> 64, x, 1.0 + 0.5 * n * ROUNDS, 3.0 - 0.25 * n * ROUNDS, n * ROUNDS, signed(-ROUNDS * n * (n - 1) // 2, 32), 1000 - (n - 1), (n - 1) * (ROUNDS - 1),
                       0x80000000, ones, *[each * (i + 1) % 256 for i in range(4)], *[signed(-2 * each * (i + 3), 16) for i in range(2)], 0) + b"\xff" * (n * ROUNDS // 8)
    return data + bytes(-len(data) % 16)


def rule():
    out = array.array("Q")
    for i in range(len(TYPES) * len(OPS) * 2 * BLOCKS * THREADS):
        me, case = i % (BLOCKS * THREADS), i // (BLOCKS * THREADS); out.extend(once(*TYPES[case // 2 // len(OPS)][1:][::-1], OPS[case // 2 % len(OPS)], i + 1, me, case % 2))
    for i in range(len(OPS) * 60 * FEW): out.extend(once("s", 4, OPS[i // FEW // 60], i + (1 << 20), i % FEW, i // FEW % 2))
    return out.tobytes() + common()


def judge(data, want):
    if len(data) != len(want): return f"{len(data)} bytes, not {len(want)}"
    if data != want:
        a, b = array.array("Q", data), array.array("Q", want); wrong = [i for i in range(len(a)) if a[i] != b[i]]; at = wrong[0] // WORDS; first = len(TYPES) * len(OPS) * 2 * BLOCKS * THREADS
        if at < first: case = at // (BLOCKS * THREADS); where = f"{TYPES[case // 2 // len(OPS)][0]} {OPS[case // 2 % len(OPS)]} in {'shared' if case % 2 else 'global'} memory, input {at % (BLOCKS * THREADS)}"
        elif at < first + len(OPS) * 60 * FEW: case = (at - first) // FEW; where = f"int {OPS[case // 60]} order {case % 60 // 10} scope {case // 2 % 5}"
        else: where = "the blocks together"
        return f"{len(wrong)} words, first {where}: {a[wrong[0]]:x} and not {b[wrong[0]]:x}"
    return "" if hashlib.sha256(data).hexdigest() == (HERE / "gb10.txt").read_text().split()[0] else "not the digest of the GB10"


def output(program, **env):
    core = (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0)
    p = subprocess.run([program], capture_output=True, timeout=200, env={**os.environ, **env}, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, core))
    return p.stdout, p.stderr.decode()[-300:] if p.returncode else ""


def run(plain, races):
    want = rule(); jobs = [(p, dict(CUDA_EMU_WARP_ORDER=w, CUDA_EMU_BLOCK_ORDER=b)) for p in (plain, races) for w, b in (("legacy", "ascending"), ("descending", "descending"), ("interleaved:7", "seeded:3"))]
    with concurrent.futures.ThreadPoolExecutor(3) as pool: got = list(pool.map(lambda j: output(j[0], **j[1]), jobs))
    bad = [f"{j}: {e or judge(o, want)}" for j, (o, e) in zip(jobs, got) if e or judge(o, want)]
    if bad: sys.exit("\n".join(bad))
    print(f"{len(want) // 8} words as on a GB10, in {len(jobs)} runs")


FLAGS = ["-std=c++17", "-O1", "-w", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread", "-include", "nvcc.h"]
FAULTS = {"a sub that adds in the memory": ("return add_rn(a, -b);", "return atomics::sum(false, a, -b);"), "shared memory adds as global memory": ("emu::nv_atomics::plus(emu::cluster_shared(address, false),", "emu::nv_atomics::plus(false,"),
          "min and max without a sign": ("return (a < b) == least ? a : b;", "return (uint64_t(a) < uint64_t(b)) == least ? a : b;"), "the zeros are equal": ("return bool(copysign(1.0, double(a)) < 0.0) == least ? a : b;", "return a;"),
          "the first NaN of two": ("else return atomics::quiet(b);", "else return atomics::quiet(a);"), "a compare of 64 bits of 128": ("a.halves[0] == b.halves[0] && a.halves[1] == b.halves[1]", "a.halves[0] == b.halves[0]"),
          "`expected` stays": ("  memcpy(static_cast<void*>(expected), &want, sizeof want);  // also where it stored, as nvcc does\n", ""), "a failed exchange stores": ("writes ? &value : nullptr", "&value"), "or is xor": ("return a | b;", "return a ^ b;")}
RACES = ["-DCUDA_EMU_SHARED_RACES", "-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset"]
CHECK, CORE, NAMES = "shared_races.cpp", "cuda_emu.cpp", "nv_atomics.h"
RACE_FAULTS = {"the cluster of an atomic is lost": (CHECK, "void races_cluster_atomic() { S.own_cluster = true; }", "void races_cluster_atomic() {}"),
               "a cluster's atomic makes the next one so too": (CHECK, "  if (atomic(kind)) here.own_cluster = false;\n", ""),
               "a cluster's atomic is only looked at from its own side": (CHECK, "!(n.own_cluster || r->own_cluster)", "!n.own_cluster"),
               "the cluster is not looked at": (CHECK, "(n.cluster == r->cluster || !(n.own_cluster || r->own_cluster))", "true"),
               "another cluster's blocks are as one's own": (CHECK, "(n.cluster == r->cluster || !(n.own_cluster || r->own_cluster))", "!(n.own_cluster || r->own_cluster)"),
               "the shortcut forgets the cluster": (CHECK, "!b.mixed && !n->own_cluster && b.first", "!b.mixed && b.first"),
               "every fence acquires and releases": (CHECK, "{ fence(scope, acquire, release); }", "{ fence(scope, true, true); }"),
               "a fence has no scope": (CHECK, "{ fence(scope, acquire, release); }", "{ fence(2, acquire, release); }"),
               "128 bits have no order": (CORE, "value != nullptr, order, store,", "value != nullptr, __ATOMIC_RELAXED, store,"), "128 bits have no scope": (CORE, "  atomic_scope(scope);\n", ""),
               "seq_cst has no fence": (NAMES, "ordered_fence(s, true, true), order =", "order ="), "consume is relaxed": (NAMES, "order = __NV_ATOMIC_ACQUIRE;\n  return", "order = __NV_ATOMIC_RELAXED;\n  return"),
               "the order of a failure is lost": (NAMES, "else if (failure_order != __NV_ATOMIC_RELAXED)", "else if (false)"), "a cluster is the device": (NAMES, "scope == __NV_THREAD_SCOPE_CLUSTER ? 1u : 2u;", "2u;")}
REFUSED = {"a float in and": "float* p; __nv_atomic_fetch_and(p, 1.0f, 0, 3);", "a float in load_n": "float* p; __nv_atomic_load_n(p, 0, 3);", "3 bytes": "struct S { char a[3]; } *p, *q; __nv_atomic_load(p, q, 0, 3);",
           "a struct in add": "struct S { int a; } *p, v; __nv_atomic_add(p, v, 0, 3);", "an enum in add": "enum E { e } *p; __nv_atomic_add(p, e, 0, 3);", "a const word": "const int* p; __nv_atomic_load_n(p, 0, 3);",
           "a volatile word": "volatile int* p; __nv_atomic_add(p, 1, 0, 3);", "void": "void* p; __nv_atomic_load_n(p, 0, 3);"}


def falsify(cxx, library):
    want = rule(); bad = []; begin = 8 * WORDS * len(TYPES) * len(OPS) * 2 * BLOCKS * THREADS; end = begin + 8 * WORDS * len(OPS) * 60 * FEW; want = want[:begin] + bytes(end - begin) + want[end:]
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        work = pathlib.Path(folder)
        def fault(i, old, new):
            emu = work / f"emu{i}"; shutil.copytree(EMU, emu); text = (emu / "nv_atomics.h").read_text()
            if text.count(old) != 1: return f"does not compile: {text.count(old)} places"
            (emu / "nv_atomics.h").write_text(text.replace(old, new))
            p = subprocess.run([cxx, *FLAGS, "-DWITHOUT_ORDERS", f"-I{emu}", f"-I{emu}/include", HERE / "main.cpp", library, "-o", work / f"p{i}"], capture_output=True, text=True)
            if p.returncode: return "does not compile: " + p.stderr[-800:]
            data, error = output(work / f"p{i}"); return error or judge(data, want)
        def quiet(*command):
            p = subprocess.run([cxx, *FLAGS[:-2], *command], capture_output=True, text=True)
            if p.returncode: raise SystemExit(p.stderr[-800:])
        def races(i, file, old, new):
            emu = work / f"races{i}"; shutil.copytree(EMU, emu); text = (emu / file).read_text(); inside = [f"-I{emu}", f"-I{emu}/include"]; parts = []
            if text.count(old) != 1: return f"does not compile: {text.count(old)} places"
            (emu / file).write_text(text.replace(old, new))
            if file != NAMES: quiet(*inside, "-c", emu / file, "-o", emu / (file + ".o"))
            if file == NAMES: quiet(*FLAGS[-2:], *RACES, *inside, "-c", HERE / "races.cpp", "-o", emu / "races.o")
            objects = [emu / "races.o" if file == NAMES else base.result(), emu / (CHECK + ".o") if file == CHECK else check.result(), *([emu / (CORE + ".o")] if file == CORE else [])]
            quiet(*objects, "-Wl,--start-group", library, "-Wl,--end-group", "-o", work / f"q{i}")
            p = subprocess.run([work / f"q{i}"], capture_output=True, text=True, timeout=200); return p.stdout.splitlines()[-1] if p.stdout else p.stderr[-300:]
        def made(name, *command): quiet(*command, "-o", work / name); return work / name
        with_emu = [f"-I{EMU}", f"-I{EMU}/include", "-c"]
        base = pool.submit(made, "races.o", *FLAGS[-2:], *RACES, *with_emu, HERE / "races.cpp"); check = pool.submit(made, "check.o", *with_emu, EMU / CHECK)
        def refused(i, body):
            (work / f"r{i}.cpp").write_text("__global__ void k() { " + body + " }\n")
            return subprocess.run([cxx, *FLAGS, f"-I{EMU}", f"-I{EMU}/include", "-fsyntax-only", work / f"r{i}.cpp"], capture_output=True).returncode
        no = {n: pool.submit(refused, i, b) for i, (n, b) in enumerate({**REFUSED, "": "int* p; __nv_atomic_add(p, 1, 0, 3);"}.items())}
        found = {n: pool.submit(fault, i, *f) for i, (n, f) in enumerate(FAULTS.items())}
        concurrent.futures.wait([base, check]); seen = {n: pool.submit(races, i, *f) for i, (n, f) in enumerate(RACE_FAULTS.items())}
        bad += [f"{n or 'the control'}: compiles {not r.result()}" for n, r in no.items() if bool(r.result()) != bool(n)]
        for n, r in found.items():
            print(f"{n}: {r.result()[:150]}")
            if "words, first" not in r.result(): bad.append(f"not noticed: {n}: {r.result()}")
        for n, r in seen.items():
            print(f"{n}: {r.result()}")
            if not r.result().endswith("not as declared") or " 0 not" in r.result(): bad.append(f"not noticed: {n}: {r.result()}")
    if bad: sys.exit("\n".join(bad))
    print(f"{len(FAULTS) + len(RACE_FAULTS)} faults are found, {len(REFUSED)} calls do not compile")


WAITS = ("a load", "a failed compare_exchange", "an exchange that changes nothing")
NO_TURN = {"a load gives no turn": "  emu::nv_atomics::polled(word, old);  // a load in a loop that waits gives the others a turn\n",
           "a failed compare_exchange gives no turn": "  if (!done) emu::nv_atomics::polled(word, want);  // one that fails is a load\n",
           "an exchange that changes nothing gives no turn": "  if (!memcmp(&old, &value, sizeof old)) emu::nv_atomics::polled(address, old);  // one that changes nothing is a load\n"}


def waits(cxx, library):
    """Lane 0 waits for lane 32 with each of three __nv_atomic functions: each wait ends. With the turn taken away from one, that wait never ends."""
    bad = []
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        work = pathlib.Path(folder)
        def made(name, emu):
            p = subprocess.run([cxx, *FLAGS, f"-I{emu}", f"-I{emu}/include", HERE / "waits.cpp", library, "-o", work / name], capture_output=True, text=True)
            if p.returncode: raise SystemExit(p.stderr[-800:])
            return work / name
        def ends(program, how, limit):
            try:
                p = subprocess.run([program, str(how)], capture_output=True, text=True, timeout=limit, env={**os.environ, "CUDA_EMU_WARP_ORDER": "ascending"})
                return p.returncode == 0 and p.stdout == "42\n"
            except subprocess.TimeoutExpired:
                return False
        def changed(i, old):
            emu = work / f"turn{i}"; shutil.copytree(EMU, emu); text = (emu / NAMES).read_text()
            if text.count(old) != 1: raise SystemExit(f"the fault is in {text.count(old)} places")
            (emu / NAMES).write_text(text.replace(old, ""))
            return made(f"w{i}", emu)
        right = made("waits", EMU)
        for how, what in enumerate(WAITS):
            if not ends(right, how, 60): bad.append(f"the wait with {what} does not end")
        faulty = {n: pool.submit(changed, i, old) for i, (n, old) in enumerate(NO_TURN.items())}
        for how, (n, f) in enumerate(faulty.items()):
            if ends(f.result(), how, 10): bad.append(f"not noticed: {n}")
            else: print(f"{n}: the wait does not end in 10 s")
    if bad: sys.exit("\n".join(bad))
    print(f"{len(WAITS)} waits end, {len(NO_TURN)} without a turn do not")


if __name__ == "__main__":
    if sys.argv[1] == "judge": sys.exit(judge(pathlib.Path(sys.argv[2]).read_bytes(), rule()) or None)
    {"run": run, "falsify": falsify, "waits": waits}[sys.argv[1]](*sys.argv[2:])
