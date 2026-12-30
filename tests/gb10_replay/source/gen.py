"""python3 -IB gen.py DECLARATIONS OUT     one call for each declaration of CUDA that the emulator has: OUT/cases.inc, OUT/clusters.inc and OUT/manifest.tsv
A case is a line of cases.inc: KIND(number, result type, ..., call). The number is the line of DECLARATIONS, from 0. values.h gives the arguments and kernel.cu the meaning of the kinds.
Each argument has exactly the type of the parameter, so that the overload is the declared one; coverage.py asks the compiler which one it is."""
import pathlib, re, sys
ALL = "0xffffffffu"
SOME = {"any": "int(in[2] % 40 == 0)", "all": "int(in[2] % 40 != 0)", "ballot": "int(in[2] & 1)", "count": "int(in[2] & 1)", "and": "int(in[2] % 300 != 0)", "or": "int(in[2] % 300 == 0)"}  # rare enough for both answers
FENCES = "no value: a fence returns nothing and changes no word, so a result with it and one without it are the same, or a race"


PLACE = "a word of the block's own, of another block of the cluster, or of global memory"
CLUSTER = {n: ("VALUE", (), "in a launch with clusters and in one without") for n in "__clusterDim __clusterRelativeBlockIdx __clusterGridDimInClusters __clusterIdx __clusterDimIsSpecified __clusterRelativeBlockRank __clusterSizeInBlocks".split()}
CLUSTER.update({"__isCtaShared": ("VALUE", ("place",), PLACE), "__isClusterShared": ("VALUE", ("place",), PLACE), "__cluster_query_shared_rank": ("VALUE", ("shared",), "a word of the block's own or of another block"),
                "__cluster_map_shared_rank": ("MAP", ("own", "peer"), "the word that the next block has at this place; the address is not the same on a device"),
                "__cluster_map_shared_multicast": ("CAST", ("own", "mask"), "the distance of the first word from that of the first element, and the second word"),
                "__cluster_barrier_arrive": ("ARRIVE", (), "a word of the next block, written before the arrival"), "__cluster_barrier_wait": ("WAIT", (), "a word of the next block, written before the arrival"),
                "__cluster_barrier_arrive_relaxed": ("RELAXED", (), "a word of the next block, written before a cluster fence and the arrival")})
SIZE = 124  # cases in a kernel, so 8 kernels for 985. Those of clusters have a kernel of their own


def bare(t):
    """the type of a value: without const at the top, and `int const` parameters are the same declaration"""
    t = " ".join(t.split()); t = re.sub(r"\*\s*const$", "*", t).strip()
    return t if t.endswith("*") else re.sub(r"\bconst\b\s*", "", t).strip()


def case(i, r, n, params):
    P = [bare(p) for p in params.split(",") if p.strip()]
    arg = lambda k, t=None: f"arg<{t or P[k]}, {k}>(in)"                         # any value
    call = lambda *a: f"{n}({', '.join(a)})"
    if n == "__threadfence_cluster": return "NOVALUE", f"NOVALUE({i}, {call()})", FENCES
    if n in CLUSTER: return CLUSTER[n][0], f"{CLUSTER[n][0]}({i}, {r}, {call(*CLUSTER[n][1])})", CLUSTER[n][2]
    if n.startswith("__threadfence"): return "NOVALUE", f"NOVALUE({i}, {call()})", FENCES
    if n == "__syncthreads": return "ORDER", f"ORDER({i}, block, blockDim.x, {call()})", "a word of a thread of another warp, written before the barrier"
    if n == "__syncwarp": return "ORDER", f"ORDER({i}, warp, 32, {call(ALL)})", "a word of another lane, written before the barrier"
    if n == "__cvta_generic_to_shared":                                           # an address is not the same on a device: the distance of two is
        return "VALUE", f"VALUE({i}, {r}, {n}(static_cast<const void*>(together + threadIdx.x)) - origin)", "distance from the first element"
    if n == "__activemask": return "VALUE", f"VALUE({i}, {r}, {call()})", "all lanes run together here; CUDA does not promise it"
    if n.startswith("__syncthreads_"): return "VALUE", f"VALUE({i}, {r}, {call(SOME[n.split('_')[-1]])})", "a predicate that holds for some threads, by block"
    if n in ("__any_sync", "__all_sync", "__ballot_sync"): return "VALUE", f"VALUE({i}, {r}, {call(ALL, SOME[n.strip('_').split('_')[0]])})", "a predicate that holds for some lanes, by warp"
    if n in ("__reduce_and_sync", "__reduce_or_sync"):                            # of 32 random words nothing is left, or everything is set
        return "VALUE", f"VALUE({i}, {r}, {call(ALL, arg(1) + (' | ' if 'and' in n else ' & ') + '(unsigned int)common')})", "full mask, words that share bits"
    if re.match(r"__u?(int|ll|short)2(half|bfloat16)|__(u?short|u?int|u?ll)2(half|bfloat16)", n):   # most integers are past the largest FP16
        return "VALUE", f"VALUE({i}, {r}, {call(f'wide<{P[0]}>(in)')})", "integers of every length"
    if n.startswith("__reduce_"): return "VALUE", f"VALUE({i}, {r}, {call(ALL, arg(1))})", "full mask"
    if n == "__match_any_sync": return "VALUE", f"VALUE({i}, {r}, {call(ALL, f'few<{P[1]}>(common, in[3] % 4)')})", "full mask, up to four values in a warp"
    if n == "__match_all_sync": return "FLAG", f"FLAG({i}, {r}, {call(ALL, f'few<{P[1]}>(common, warp & in[3] & 1)', '&flag')})", "full mask, one value in each second warp"
    if n.startswith("__shfl_"):
        o = {"__shfl_sync": "int((lane * 11 + 3) & 31)", "__shfl_xor_sync": "5", "__shfl_up_sync": "3u", "__shfl_down_sync": "7u"}[n]
        return "VALUE", f"VALUE({i}, {r}, {call(ALL, arg(1), o, '32')})", "full mask, one offset"
    if n == "__ldg": T = P[0].replace("const ", "").rstrip("*").strip(); return "VALUE", f"VALUE({i}, {r}, {call(f'at<{T}>(in)')})", "an element of the input"
    if n.startswith("atomic"):
        T = P[0].rstrip("*").strip(); a = [arg(k) for k in range(1, len(P))]
        if "CAS" in n: a[0] = f"sometimes<{T}>(in, before)"                       # the word that is there, for half of the threads
        return "ATOMIC", f"ATOMIC({i}, {r}, {T}, {call('cell', *a)})", "a global word of the thread's own: the old value, and the word after it"
    if n == "__fns": return "VALUE", f"VALUE({i}, {r}, {call(arg(0), arg(1) + ' & 31u', arg(2) + ' % 40')})", "a base up to 31: CUDA defines no other"
    if n in ("__vibmax_s32", "__vibmin_s32", "__vibmax_u32", "__vibmin_u32"): return "FLAG", f"FLAG({i}, {r}, {call(arg(0), arg(1), '&first')})", "the result, and the flag"
    if n.startswith("__vib"): return "FLAG", f"FLAG({i}, {r}, {call(arg(0), arg(1), '&first', '&second')})", "the result, and both flags"
    if any(p.endswith("*") for p in P): return "NOVALUE", None, "a pointer that this file does not know"
    return "VALUE", f"VALUE({i}, {r}, {call(*[arg(k) for k in range(len(P))])})", ""


def main(source, out):
    out.mkdir(parents=True, exist_ok=True); rows = [l.split(" | ") for l in source.read_text().splitlines()]; cases, clusters, table = [], [], []
    for i, (header, r, n, params, _) in enumerate(rows):
        kind, line, note = case(i, bare(r), n, params)
        if line is None: sys.exit(f"{i} {n}({params}): {note}")
        (clusters if header == "crt/sm_90_rt.h" else cases).append(line); table.append("\t".join((str(i), kind, header, f"{r} {n}({params})", note)))
    (out / "cases.inc").write_text("".join((f"#if PART == {i // SIZE}\n" if i % SIZE == 0 else "") + c + "\n" + ("#endif\n" if i % SIZE == SIZE - 1 or i == len(cases) - 1 else "") for i, c in enumerate(cases))); (out / "clusters.inc").write_text("".join(c + "\n" for c in clusters)); (out / "manifest.tsv").write_text("number\tkind\theader\tdeclaration\tnote\n" + "".join(t + "\n" for t in table))
    kinds = [t.split("\t")[1] for t in table]; print(len(rows), "declarations:", ", ".join(f"{k} {kinds.count(k)}" for k in sorted(set(kinds))))


if __name__ == "__main__": main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
