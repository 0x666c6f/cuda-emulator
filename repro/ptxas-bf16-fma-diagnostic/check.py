"""check.py in1.bin out.bin: compare the 5 kernels of min.ptx (run by runner) with
(1) the operation each spelling names (reference.py), (2) the model of the emitted SASS:
scalar = operands read as FP16, FFMA in the named mode, FP16 round-to-nearest pack, .relu dropped;
packed = round-to-nearest BF16 fma with .relu kept. The two .rn controls are valid PTX and must match (1)."""
import array, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference as r
N = 1024
FORMS = ['fma.rz.bf16', 'fma.rz.relu.bf16', 'fma.rz.bf16x2', 'fma.rn.bf16', 'fma.rn.bf16x2']
def words(p):
    a = array.array('I'); a.frombytes(Path(p).read_bytes()); return a
def h16(w):
    return array.array('H', w.tobytes())
def apply(f, x, pair):
    if not pair:
        return f(*x)
    return f(x[0] & 0xffff, x[1] & 0xffff, x[2] & 0xffff) | f(x[0] >> 16, x[1] >> 16, x[2] >> 16) << 16
inp, out = words(sys.argv[1]), words(sys.argv[2])
a, b, c = inp[:N], inp[N:2 * N], inp[2 * N:3 * N]
ok = True
for k, op in enumerate(FORMS):
    mode, relu, pair = r.parse(op)
    x = list(zip(a, b, c)) if pair else list(zip(h16(a)[:N], h16(b)[:N], h16(c)[:N]))
    got = list(out[k * N:(k + 1) * N]) if pair else list(h16(out[k * N:(k + 1) * N])[:N])
    named = lambda p, q, s: r.ptx_bf16_fma(p, q, s, mode, relu)
    if mode == 'rn':
        model = named
    elif pair:
        model = lambda p, q, s: r.ptx_bf16_fma(p, q, s, 'rn', relu)
    else:
        model = lambda p, q, s: r.fp16_reading_model(p, q, s, mode)
    n_named = sum(got[i] != apply(named, x[i], pair) for i in range(N))
    n_model = sum(got[i] != apply(model, x[i], pair) for i in range(N))
    print(f'{op:18s} rows {N}  differ from named operation: {n_named:4d}  differ from SASS model: {n_model:4d}'
          f'  row 0: a={x[0][0]:#06x} b={x[0][1]:#06x} c={x[0][2]:#06x} observed={got[0]:#06x} named={apply(named, x[0], pair):#06x}')
    ok &= n_model == 0 and (mode != 'rn' or n_named == 0)
print('RESULT:', 'matches the reported behaviour' if ok else 'differs from the reported behaviour')
sys.exit(0 if ok else 1)
