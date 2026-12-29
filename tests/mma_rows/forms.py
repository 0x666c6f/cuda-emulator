"""ldmatrix, stmatrix and movmatrix by the syntax blocks of the PTX ISA 9.5 (sections 9.7.16.5.15 to 9.7.16.5.17), and the spellings beside them.

names() gives (name, registers, whether ptxas 13.5 takes it for sm_121a). As a program it writes the kernels of capture.cu."""
from itertools import product

SPACES = ["", ".shared", ".shared::cta"]


def taken(op, shape, count, trans, t):
    if count == 8:  # not in the ISA. ptxas 13.5 takes it with up to four registers, but writes the instruction of .x1
        return False
    if op == "movmatrix":
        return (shape, trans, t) == ("m8n8", ".trans", "b16")
    if shape == "m8n8":
        return t == "b16"
    if op == "stmatrix":
        return (shape, trans, t) == ("m16n8", ".trans", "b8")
    if shape == "m16n16":
        return trans == ".trans" and count < 4 and t in ("b8", "b8x16.b6x16_p32", "b8x16.b4x16_p64")
    return shape == "m8n16" and not trans and t in ("b8x16.b6x16_p32", "b8x16.b4x16_p64", "s8.s4")


def names():
    out = []
    for op, types in [("ldmatrix", ["b16", "b8", "b8x16.b6x16_p32", "b8x16.b4x16_p64", "s8.s4", "u8.u4"]), ("stmatrix", ["b16", "b8"])]:
        for shape, count, trans, space, t in product(["m8n8", "m16n16", "m8n16", "m16n8"], [1, 2, 4, 8], ["", ".trans"], SPACES, types):
            registers = count * (2 if shape == "m16n16" else 1)
            out.append((f"{op}.sync.aligned.{shape}.x{count}{trans}{space}.{t}", registers, taken(op, shape, count, trans, t)))
    for shape, trans, t in product(["m8n8", "m16n16", "m8n16", "m16n8"], ["", ".trans"], ["b16", "b8"]):
        out.append((f"movmatrix.sync.aligned.{shape}{trans}.{t}", 1, taken("movmatrix", shape, 1, trans, t)))
    return out


def kernel(number, name, count):
    if name.startswith("mov"):
        return f'KERNEL({number}, asm volatile("{name} %0,%1;" : "=r"(r[0]) : "r"(r[0])))'
    shared = ".shared" in name
    place = '"r"((unsigned)__cvta_generic_to_shared(p))' if shared else '"l"(p)'
    registers = "{" + ",".join(f"%{i}" for i in range(count)) + "}"
    if name.startswith("ld"):
        return f'KERNEL({number}, asm volatile("{name} {registers},[%{count}];" : {", ".join(f"""{chr(34)}=r{chr(34)}(r[{i}])""" for i in range(count))} : {place} : "memory"))'
    return f'KERNEL({number}, asm volatile("{name} [%{count}],{registers};" : : {", ".join(f"""{chr(34)}r{chr(34)}(r[{i}])""" for i in range(count))}, {place} : "memory"))'


if __name__ == "__main__":
    forms = [(name, count) for name, count, ok in names() if ok]
    for i, form in enumerate(forms):
        print(kernel(i, *form))
    print("struct Entry { const char* name; void (*launch)(const cases::Case*, cases::Result*); };\nstatic const Entry kEntries[] = {")
    for i, (name, _) in enumerate(forms):
        print(f'  {{"{name}", launch_{i}}},')
    print("};")
