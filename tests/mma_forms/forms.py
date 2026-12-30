"""Every spelling of mma.sync and mma.sp.sync that the syntax blocks of the PTX ISA 9.5 allow (sections 9.7.16.5.14 and 9.7.16.6.3), and those next to them.

names() gives (name, how many sparsity selectors, whether ptxas 13.5 takes it for sm_121a). As a program it writes the kernels of capture.cu."""
from itertools import product

F8 = ["e4m3", "e5m2"]
F864 = F8 + ["e3m2", "e2m3", "e2m1"]
ORDERED = "sp::ordered_metadata"


def names():
    out = []

    def add(shape, d, a, b, c, op="", layouts="row.col", more="", end="", selectors=0, taken=True):
        head = "mma" + ("." + op if op else "")
        out.append((f"{head}.sync.aligned.{shape}.{layouts}{more}.{d}.{a}.{b}.{c}{end}", selectors, taken))

    for la, lb in product(["row", "col"], repeat=2):
        for d, c in product(["f16", "f32"], repeat=2):
            add("m8n8k4", d, "f16", "f16", c, layouts=f"{la}.{lb}", taken=(d, c) != ("f16", "f32"))
    for shape, t in product(["m16n8k8", "m16n8k16"], ["f16", "f32"]):
        add(shape, t, "f16", "f16", t)
    for shape, t in [("m16n8k4", "tf32"), ("m16n8k8", "tf32"), ("m16n8k8", "bf16"), ("m16n8k16", "bf16")]:
        add(shape, "f32", t, t, "f32")
    for shape, t, a, b in product(["m16n8k16", "m16n8k32"], ["f16", "f32"], F8, F8):
        add(shape, t, a, b, t)
    for t, a, b in product(["f16", "f32"], F864, F864):
        add("m16n8k32", t, a, b, t, more=".kind::f8f6f4")
    for t, a, b in product(["f16", "f32"], F864, F864):  # not in the syntax block, but ptxas has e4m3 and e5m2: the same instruction as without .kind
        add("m16n8k16", t, a, b, t, more=".kind::f8f6f4", taken=a in F8 and b in F8)
    for shape, r in product(["m8n8k4", "m16n8k4", "m16n8k8", "m16n8k16"], ["", ".rn", ".rz", ".rm", ".rp"]):
        add(shape, "f64", "f64", "f64", "f64", end=r)
    for shapes, types in [(["m8n8k16", "m16n8k16", "m16n8k32"], ["u8", "s8"]), (["m8n8k32", "m16n8k32", "m16n8k64"], ["u4", "s4"])]:
        for shape, sat, a, b in product(shapes, ["", ".satfinite"], types, types):
            add(shape, "s32", a, b, "s32", more=sat)
    for shape, op in product(["m8n8k128", "m16n8k128", "m16n8k256"], [".xor.popc", ".and.popc"]):
        add(shape, "s32", "b1", "b1", "s32", end=op)

    for op in ["sp", ORDERED]:
        ordered = op == ORDERED
        for (shape, n), t in product([("m16n8k16", 4), ("m16n8k32", 2)], ["f16", "f32"]):
            add(shape, t, "f16", "f16", t, op, selectors=n)
        for shape, t, n in [("m16n8k16", "bf16", 4), ("m16n8k32", "bf16", 2), ("m16n8k8", "tf32", 4), ("m16n8k16", "tf32", 2)]:
            add(shape, "f32", t, t, "f32", op, selectors=n)
        for t, a, b in product(["f32", "f16"], F8, F8):
            add("m16n8k64", t, a, b, t, op, selectors=1, taken=ordered or t == "f32")
        for t, a, b in product(["f16", "f32"], F864, F864):
            add("m16n8k64", t, a, b, t, op, more=".kind::f8f6f4", selectors=1, taken=ordered)
        for shapes, types in [([("m16n8k32", 2), ("m16n8k64", 1)], ["u8", "s8"]), ([("m16n8k64", 2), ("m16n8k128", 1)], ["u4", "s4"])]:
            for (shape, n), sat, a, b in product(shapes, ["", ".satfinite"], types, types):
                add(shape, "s32", a, b, "s32", op, more=sat, selectors=n)

    for op, k8, k4 in [("", "m16n8k32", "m16n8k64"), ("sp", "m16n8k64", "m16n8k128"), (ORDERED, "m16n8k64", "m16n8k128")]:
        scaled = dict(op=op, selectors=1 if op else 0)
        for a, b in product(F864, F864):
            add(k8, "f32", a, b, "f32", more=".kind::mxf8f6f4.block_scale.scale_vec::1X", end=".ue8m0", taken=op != "sp", **scaled)
        for kind, vec, s in [("mxf4", 2, "ue8m0"), ("mxf4nvf4", 2, "ue8m0"), ("mxf4nvf4", 4, "ue8m0"), ("mxf4nvf4", 4, "ue4m3"), ("mxf4nvf4", 2, "ue4m3")]:
            add(k4, "f32", "e2m1", "e2m1", "f32", more=f".kind::{kind}.block_scale.scale_vec::{vec}X", end="." + s, taken=op != "sp" and (vec, s) != (2, "ue4m3"), **scaled)
    return out


def taken():
    """(name, sparsity selector) of each instruction that a GB10 runs."""
    return [(name, s) for name, n, ok in names() if ok for s in range(max(n, 1))]


BITS = {"f64": 64, "f32": 32, "tf32": 32, "s32": 32, "f16": 16, "bf16": 16, "u8": 8, "s8": 8, "u4": 4, "s4": 4, "b1": 1}


def kernel(number, name, selector):
    parts = name.split(".")
    shape = next(p for p in parts if p[0] == "m" and p[1].isdigit())
    m, rest = shape[1:].split("n")
    n, k = map(int, rest.split("k"))
    d, a, b, c = [p for p in parts if p in BITS or p in F864][:4]
    sparse, scaled, packed = "sp" in parts or ORDERED in parts, "block_scale" in parts, "kind::mxf4" in parts or "kind::mxf4nvf4" in parts
    four = 4 if shape == "m8n8k4" and a == "f16" else 1
    unit = 64 if a == "f64" else 32
    bits = lambda t: 4 if packed and t == "e2m1" else BITS.get(t, 8)
    count = lambda x, y, t: four * x * y * bits(t) // 32 // unit
    counts = [count(int(m), n, d), count(int(m), k // 2 if sparse else k, a), count(n, k, b), count(int(m), n, c)]
    real = lambda t: "d" if t == "f64" else "f" if t == "f32" else "r"
    kinds = [real(d), "d" if a == "f64" else "r", "d" if a == "f64" else "r", real(c)]
    text, values, at = [], [], 0
    for letter, size, kind in zip("dabc", counts, kinds):
        text.append("{" + ",".join(f"%{at + i}" for i in range(size)) + "}")
        values.append(", ".join(f'"{"=" if letter == "d" else ""}{kind}"({letter}[{i}])' for i in range(size)))
        at += size
    more = []
    if sparse:
        text.append(f"%{at},{selector}")
        more.append('"r"(in.metadata)')
        at += 1
    if scaled:
        text.append(f"%{at},{{%{at + 2},%{at + 3}}},%{at + 1},{{%{at + 4},%{at + 5}}}")
        more += ['"r"(in.scale_a)', '"r"(in.scale_b)'] + [f'"h"((unsigned short)in.pick[{i}])' for i in range(4)]
    of = {"d": "double", "f": "float", "r": "uint32_t"}
    return (f"KERNEL({number}) {{\n  REGISTERS({of[kinds[0]]}, {counts[0]}, {of[kinds[1]]}, {counts[1]}, {counts[2]}, {of[kinds[3]]}, {counts[3]})\n"
            f'  asm volatile("{name} {",".join(text)};" : {values[0]} : {", ".join(values[1:] + more)});\n  RESULT\n}}\n')


if __name__ == "__main__":
    forms = taken()
    for i, (name, selector) in enumerate(forms):
        print(kernel(i, name, selector))
    print("struct Entry { const char* name; uint32_t selector; Launch launch; };\nstatic const Entry kEntries[] = {")
    for i, (name, selector) in enumerate(forms):
        print(f'  {{"{name}", {selector}, launch_{i}}},')
    print("};")
