#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Experimental GB10 kernel rooflines. A prediction never establishes correctness."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

KINDS = """load store shared_load shared_store atomic shared_atomic local_load local_store
async commit wait block_barrier warp_barrier fence control branch move logic predicate
integer multiply wide divide float fma double convert special shuffle vote
tensor16 tensor8 tensor4mixed""".split()
FIELDS = """read written read_sectors write_sectors unique_read unique_write excess_sectors
uncoalesced read_lines write_lines local_read local_write shared_read shared_write waves
bank_extra bank_peak atomic_excess shared_atomic_excess divergent splits warp_max
longest.global longest.shared longest.arithmetic longest.exchange longest.tensor""".split()
PEAKS = {k for k in FIELDS if k.startswith("longest.")} | {"bank_peak", "warp_max"}
# A compiler may fold PTX operations. An optional attributed issue mix only
# changes the issue estimate. Dynamic traffic, branches and waits remain observed.
ISSUE = """move logic predicate integer multiply wide divide float fma double convert
special shuffle vote tensor16 tensor8 tensor4mixed branch control uniform paired sync memory""".split()
LAUNCHES = ["stream", "dependent", "graph", "graph_dependent"]
SHEET = json.loads(Path(__file__).with_name("gb10.json").read_text(encoding="utf-8"))
HW = SHEET["device"]
M = SHEET["measurements"]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def uint(n, key, low=0, high=2**64 - 1):
    require(type(n) is int and low <= n <= high, "invalid " + key)
    return n


def div_up(a, b):
    return (a + b - 1) // b


def occupancy(threads, registers, shared, dynamic):
    """Ordinary 1-D blocks, sm_121. No clusters, carveout changes or launch limits."""
    uint(threads, "threads", 1, HW["max_threads_per_block"])
    uint(registers, "registers", 0, 255)
    uint(shared, "shared")
    uint(dynamic, "dynamic")
    require(shared + dynamic <= HW["max_shared_memory_per_block_optin"], "shared memory per block")
    warps = div_up(threads, HW["warp_size"])
    # Allocation units in the CUDA occupancy implementation for this device.
    partitions = 4
    allocated = 256 * div_up(registers * HW["warp_size"], 256)
    smem = 128 * div_up(shared + dynamic + HW["reserved_shared_memory_per_block"], 128)
    require(allocated * partitions * div_up(warps, partitions) <= HW["max_registers_per_block"],
            "registers per block")
    limits = {"blocks": HW["max_blocks_per_multiprocessor"],
              "warps": HW["max_threads_per_multiprocessor"] // (warps * HW["warp_size"]),
              "shared": HW["max_shared_memory_per_multiprocessor"] // smem}
    if allocated:
        per_partition = HW["max_registers_per_multiprocessor"] // partitions
        limits["registers"] = (per_partition // allocated) * partitions // warps
    blocks = min(limits.values())
    require(blocks > 0, "no resident block")
    return {"blocks_per_sm": blocks, "warps_per_block": warps,
            "resident_warps": blocks * warps, "registers_per_warp": allocated,
            "smem_per_block": smem, "limits": limits,
            "occupancy": blocks * warps * HW["warp_size"] / HW["max_threads_per_multiprocessor"]}


def validate_counts(c):
    require(set(c) == set(FIELDS) | {"warps", "lanes"}, "missing or unknown counters")
    for mode in ("warps", "lanes"):
        require(set(c[mode]) == set(KINDS), "missing or unknown instruction class")
        for key in KINDS:
            uint(c[mode][key], key)
    for k in FIELDS:
        uint(c[k], k)
    w, lanes = c["warps"], c["lanes"]
    require(all(w[k] <= lanes[k] <= 32 * w[k] for k in KINDS), "lane mask")
    require(c["divergent"] <= w["branch"] and c["splits"] <= sum(w.values()), "branch counters")
    require(c["warp_max"] <= sum(w.values()), "warp path")
    require(c["atomic_excess"] <= lanes["atomic"] - w["atomic"], "atomic collisions")
    require(c["shared_atomic_excess"] <= 4 * (lanes["shared_atomic"] - w["shared_atomic"]),
            "shared atomic collisions")
    require(c["uncoalesced"] <= w["load"] + w["store"] + w["async"] + w["atomic"]
            and c["uncoalesced"] <= c["excess_sectors"] <= 31 * c["uncoalesced"],
            "coalescing")
    require(c["bank_peak"] <= 32 and c["bank_extra"] <= c["waves"] * 31, "banks")
    require(bool(c["waves"]) == bool(c["bank_peak"]) == bool(c["shared_read"] + c["shared_write"]),
            "shared transactions")
    for field, ops in (("read", ["load", "async", "atomic"]), ("written", ["store", "atomic"]),
                       ("shared_read", ["shared_load", "shared_atomic"]),
                       ("shared_write", ["shared_store", "shared_atomic", "async"]),
                       ("local_read", ["local_load"]), ("local_write", ["local_store"])):
        executed = sum(lanes[k] for k in ops)
        require(executed <= c[field] <= 16 * executed, field + " lane bytes")
    for rw, requested, operations in [
        ("read", c["read"], w["load"] + w["async"] + w["atomic"]),
        ("write", c["written"], w["store"] + w["atomic"])
    ]:
        sectors, lines, unique = c[rw + "_sectors"], c[rw + "_lines"], c["unique_" + rw]
        require(operations <= lines <= sectors <= min(lines * 4, operations * 32),
                rw + " transactions")
        require(sectors <= unique <= min(requested, sectors * 32) and requested <= 32 * unique,
                rw + " bytes")


def summarize(raw, registers=None, launch=None):
    """Fold a complete grid. Do not silently extrapolate an incomplete trace."""
    required = {"blocks", "threads", "shared", "dynamic", "kernel", "sample"}
    require(required <= set(raw) <= required | {"regions", "registers", "launch"},
            "missing or unknown grid key")
    n = uint(raw["blocks"], "blocks", 1, 2**31 - 1)
    nt = uint(raw["threads"], "threads", 1, 1024)
    sample = raw["sample"]
    require(isinstance(sample, list) and len(sample) == n and all(
        set(s) == {"cta", "counts"} and uint(s["cta"], "cta") == j for j, s in enumerate(sample)),
            "all CTAs required once, in grid order")
    counts = {k: 0 for k in FIELDS}
    for mode in ("warps", "lanes"):
        counts[mode] = dict.fromkeys(KINDS, 0)
    for item in sample:
        c = item["counts"]
        validate_counts(c)
        require(c["warp_max"] and sum(c["warps"].values()) <= div_up(nt, 32) * c["warp_max"]
                and sum(c["lanes"].values()) <= nt * c["warp_max"], "CTA mask or length")
        for k in FIELDS:
            counts[k] = max(counts[k], c[k]) if k in PEAKS else counts[k] + c[k]
        for mode in ("warps", "lanes"):
            for k, v in c[mode].items():
                counts[mode][k] += v
    result = {k: raw[k] for k in ("kernel", "blocks", "threads", "shared", "dynamic")}
    if registers is None:
        registers = raw["registers"]
    result.update(counts=counts, registers=registers, launch=raw.get("launch", "stream") if launch is None else launch)
    if "regions" in raw:
        result["regions"] = raw["regions"]
    return result


def hierarchy(c, regions, warm):
    """Convert requested sectors to estimated L2 and DRAM traffic."""
    capacity = HW["l2_cache_size"] / 32
    totals = [c["read_sectors"], c["write_sectors"]]
    lines = [c["read_lines"], c["write_lines"]]
    # 32-byte stride saturates sectors, 64 and 128-byte strides lose
    # roughly half of peak effective DRAM bandwidth per requested sector.
    # Bound the charge with observed line density. Allocation size alone
    # cannot distinguish sparse accesses from a dense prefix.
    burst = [min(2, max(1, 4 * l / max(1, n))) for l, n in zip(lines, totals)]
    if regions is None:
        require(not warm, "warm regions require reuse evidence")
        # No probe for reuse. Every sector transaction is cold.
        return totals, [n * b for n, b in zip(totals, burst)]
    access = [0, 0]
    l2, dram = [0, 0], [0, 0]
    seen = set()
    for r in regions:
        require(set(r) == {"name", "write", "size", "requests", "block_unique",
                           "intervals", "distinct", "reuse"}, "unexpected region keys")
        name, j = r["name"], uint(r["write"], "write direction", 0, 1)
        require(type(name) is str and name and (name, j) not in seen, "ambiguous region")
        seen.add((name, j))
        size, req, cta, epoch, unique = (uint(r[k], k, 1) for k in
                                         ("size", "requests", "block_unique", "intervals", "distinct"))
        hist = r["reuse"]
        require(unique <= cta <= epoch <= req and unique <= div_up(size, 32), "sector accounting")
        require(isinstance(hist, list) and len(hist) == 48 and sum(uint(v, "reuse") for v in hist) + unique == epoch,
                "reuse histogram")
        access[j] += req
        # First access per 32-byte sector per barrier phase. For allocations
        # no larger than the hot L1 chase range, allow reuse within the CTA.
        l2[j] += req if j else (cta if size <= 64 * 1024 else epoch)
        if name in warm:
            continue
        # Distance is a bucket of phase-distinct 32-byte references. Bucket
        # zero joins requests in the same barrier interval. Interpolate the
        # fraction outside the L2 capacity inside a straddling bucket.
        misses = unique
        for b, count in enumerate(hist[1:], 1):
            misses += count * min(1.0, max(0.0, 2.0 - capacity / 2**(b - 1)))
        # Sparse accesses transfer up to two sectors on the DRAM link.
        # Estimate from footprint density, bounded by the allocation size.
        dram[j] += misses * min(burst[j], div_up(size, 32) / unique)
    require(access == totals, "region traffic differs from dynamic counters")
    require(set(warm) <= {tag for tag, _ in seen}, "unknown warm region")
    return l2, dram


def issue_mix(p):
    w = p["counts"]["warps"]
    if "native_issue" in p:
        mix = p["native_issue"]
        require(set(mix) == set(ISSUE), "unexpected compiler class")
        for k, x in mix.items():
            require(type(x) in (float, int) and 0 <= x < 2**64 and math.isfinite(x), "issue " + k)
        require(sum(mix.values()) > 0, "empty compiler mix")
        return mix
    mix = {k: w.get(k, 0) for k in ISSUE}
    mix["sync"] = sum(w[k] for k in ("commit", "wait", "block_barrier", "warp_barrier", "fence"))
    mix["memory"] = sum(w[k] for k in KINDS[:9])
    return mix


def predict(p, *, warm=(), max_only=False):
    """Return one experimental estimate in microseconds plus the competing roofs."""
    required = {"kernel", "blocks", "threads", "shared", "dynamic", "registers", "counts", "launch"}
    require(required <= set(p) <= required | {"regions", "native_issue"}, "unknown or missing profile key")
    require(type(p["kernel"]) is str and p["kernel"], "kernel name")
    require(p["launch"] in LAUNCHES, "launch mode")
    blocks = uint(p["blocks"], "blocks", 1, 2**31 - 1)
    occ = occupancy(p["threads"], p["registers"], p["shared"], p["dynamic"])
    c = p["counts"]
    validate_counts(c)
    w = c["warps"]
    require(sum(w.values()) > 0 and c["warp_max"] > 0, "empty profile")
    wpb, resident = occ["warps_per_block"], occ["blocks_per_sm"]
    require(sum(w.values()) <= wpb * blocks * c["warp_max"], "impossible warp maximum")
    sm = min(blocks, HW["multiprocessor_count"])
    ghz = M["clock_ghz"]
    us = 1000 * ghz
    groups = div_up(blocks, sm * resident)
    active = wpb * min(resident, blocks / sm)
    l2, dram = hierarchy(c, p.get("regions"), warm)
    # A single-sector request per 128 B line costs about twice as much
    # per returned sector in the L2-only stride sweep. Distinguish that cost
    # from actual requested bytes and from the DRAM burst estimate.
    l2_service = [s * max(1, 2 * c[k + "_lines"] / max(1, c[k + "_sectors"]))
                  for s, k in zip(l2, ("read", "write"))]
    # Private arrays spill through the cache hierarchy. In the absence of
    # address interleaving data, charge contiguous bytes to L2.
    for j, field in enumerate(("local_read", "local_write")):
        l2[j] += div_up(c[field], 32)
        l2_service[j] += div_up(c[field], 32)
    l2_gbs = min(median(M["stream_l2_gbs"] + M["l2_read_gbs"]), sm * M["one_sm_l2_gbs"])
    dram_gbs = min(median(M["stream_dram_gbs"] + M["dram_read_gbs"]), sm * M["one_sm_dram_gbs"])
    memory = {
        "l2": .032 * (l2_service[0] / l2_gbs + l2_service[1] / min(l2_gbs, median(M["l2_write_gbs"]))),
        "dram": .032 * (dram[0] / dram_gbs + dram[1] / min(dram_gbs, median(M["dram_write_gbs"])))
    }
    op = M["ops"]
    i = issue_mix(p)
    # Saturated cycles per warp instruction, combined using the pairing sweeps.
    logic = median(M["mix"][k] / 2 for k in ("iadd+lop3", "prmt+lop3", "shl+lop3", "f2fp+lop3"))
    fp = median(op[k][0] for k in ("fma", "fadd", "fmul", "iadd"))
    issued = sum(i.values())
    logic_count = sum(i[k] for k in ("logic", "predicate", "convert", "integer"))
    tensor = (i["tensor16"] * op["mma bf16 k16"][0] + i["tensor8"] * op["mma s8 k32"][0] +
              i["tensor4mixed"] * op["mma u4s4 k64"][0])
    compute = {
        "issue": issued * fp,
        "integer": logic_count * logic,
        "multiply": (i["multiply"] * op["imad"][0] + i["wide"] * op["mul.wide"][0] +
                     i["paired"] * op["add.bf16x2"][0]),
        "float": (i["float"] + i["fma"]) * fp,
        "double": i["double"] * op["dadd"][0],
        "special": (i["special"] + i["divide"]) * op["ex2.approx"][0],
        "tensor": tensor,
        "uniform": i["uniform"] * logic
    }
    # The measured two-cycle shared port also serves shuffle. A 128 B
    # subrequest can consume multiple bank rounds. Count an async copy
    # once on the global path and include its shared write in the waves.
    wave_cost = M["bank_cycles"][3] / 32
    shared = max((w["shared_load"] + w["shared_store"] + w["shared_atomic"]) * M["bank_cycles"][0],
                 (c["waves"] + c["bank_extra"]) * wave_cost)
    l1 = max((w["load"] + w["store"] + w["atomic"] + w["async"]) * M["l1_warp_cycles"][0],
             (c["read_lines"] + c["write_lines"]) * M["l1_warp_cycles"][6] / 32)
    compute["load_store"] = (shared + l1 + w["shuffle"] * op["shfl.bfly"][0] +
                             w["vote"] * op["vote.ballot"][0])
    # At most one service per distinct updating lane. GB10 combines some
    # same-word requests. Inter-warp collisions are not observable here.
    duplicate = c["atomic_excess"] / max(1, c["lanes"]["atomic"])
    atom = M["global atomics, a word a lane"][0]
    same = M["global atomics, a word an SM"][0]
    compute["atomic"] = w["atomic"] * ((1 - duplicate) * atom + duplicate * same)
    compute = {key: v / (sm * us) for key, v in compute.items()}

    # Longest within-warp chains record separate maxima, never a sum
    # of unrelated paths. Account for latency in successive resident waves.
    l1_hit = max(0., 1 - l2[0] / max(1, c["read_sectors"]))
    missed = min(1., dram[0] / max(1, l2[0]))
    chase = M["chase"]
    global_cost = (l1_hit * median(chase["64"]) + (1 - l1_hit) *
                   ((1 - missed) * median(chase["2048"]) + missed * median(chase["2097152"])))
    branch_cap = min(1., i["branch"] / max(1, w["branch"]))
    uniform, diverged = M["jump_4_warps"]
    control = (uniform * i["branch"] + (diverged - uniform) * branch_cap * c["divergent"])
    control /= wpb * blocks
    sync1, sync16 = M["__syncthreads"]
    sync = (sync1 + (wpb - 1) * (sync16 - sync1) / 15) * w["block_barrier"] / (wpb * blocks)
    async_wait = w["wait"] * M["cp_cg_1k"] / (blocks * wpb)
    tensor_delay = max((op[name][1] for kind, name in (
        ("tensor16", "mma bf16 k16"), ("tensor8", "mma s8 k32"),
        ("tensor4mixed", "mma u4s4 k64")) if w[kind]), default=0)
    latency = max(c["warp_max"] * issued / sum(w.values()) + control,
                  c["longest.global"] * global_cost, c["longest.shared"] * M["shared_chase"],
                  c["longest.arithmetic"] * op["fma"][1], c["longest.exchange"] * op["shfl.bfly"][1],
                  c["longest.tensor"] * tensor_delay, async_wait)
    # One instruction per active scheduler per cycle when fewer than four
    # warps can issue. Account for partial grid tails in this latency floor.
    latency_us = max((latency + sync) * groups / us, issued / (sm * min(4, active) * us))
    mode = LAUNCHES.index(p["launch"])
    overhead = median(row[mode] for row in M["launch_250_cycles_us"]) - 250 / us
    cta_spacing = (M["cta_us"][2] - M["cta_us"][1]) / (48000 - 4800)
    dispatch = cta_spacing * blocks
    comp, mem = max(compute.values()), max(memory.values())
    alpha = 0 if max_only else M["unhidden_fraction"]
    mixed = max(comp, mem) + alpha * min(comp, mem)
    service = max(dispatch, latency_us, mixed)
    if overhead >= service or dispatch == service:
        bound, bottleneck = "launch", "setup" if overhead >= service else "dispatch"
    elif latency_us == service:
        bound, bottleneck = "latency", "wave"
    elif mem >= comp:
        bound, bottleneck = "bandwidth", max(memory, key=memory.get)
    else:
        bound, bottleneck = "compute", max(compute, key=compute.get)
    return {"kernel": p["kernel"], "predicted_us": overhead + service, "bound": bound,
            "limiter": bottleneck, "occupancy": occ, "waves": groups, "sms": sm,
            "warps_per_active_sm": active, "launch_us": overhead, "dispatch_us": dispatch,
            "latency_us": latency_us, "compute_us": compute, "bandwidth_us": memory,
            "joint_us": mixed, "unhidden_fraction": alpha,
            "l2_bytes": [32 * v for v in l2], "dram_bytes": [32 * v for v in dram],
            "l2_service_bytes": [32 * v for v in l2_service],
            "sector_efficiency": (c["unique_read"] + c["unique_write"]) /
                                 max(1, 32 * (c["read_sectors"] + c["write_sectors"])),
            "active_lane_fraction": sum(c["lanes"].values()) / (32 * sum(w.values())),
            "divergent_fraction": c["divergent"] / max(1, w["branch"]),
            "extra_bank_waves": c["bank_extra"], "estimated_native_issues": issued,
            "compiler_attribution": "native_issue" in p}


def graph(profiles, *, repeated=False, max_only=False):
    """Serial graph nodes. Warm all named buffers only if the entire graph fits."""
    require(isinstance(profiles, list) and profiles and all(isinstance(p, dict) for p in profiles),
            "empty graph or invalid kernel")
    sizes = {}
    for p in profiles:
        for r in p.get("regions", []):
            require(sizes.setdefault(r["name"], r["size"]) == r["size"], "inconsistent region sizes")
    warm = (repeated and all("regions" in p for p in profiles) and
            sum(sizes.values()) <= HW["l2_cache_size"])
    predictions = [predict(p, max_only=max_only,
                           warm={r["name"] for r in p["regions"]} if warm else set())
                   for p in profiles]
    return {"predicted_us": sum(r["predicted_us"] for r in predictions),
            "cache_resident": warm, "kernels": predictions}


def loads(text):
    def unique(pairs):
        body = dict(pairs)
        require(len(body) == len(pairs), "duplicate JSON key")
        return body

    p = json.loads(text, object_pairs_hook=unique)
    records = p if isinstance(p, list) else [p]
    require(all(isinstance(r, dict) for r in records), "expected a profile or array of profiles")
    return [summarize(r) if "sample" in r else r for r in records]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json", type=Path, help="kernel profile, or list in serial execution order")
    parser.add_argument("--repeated", action="store_true", help="allow a whole replay to remain in L2")
    parser.add_argument("--max-only", action="store_true", help="remove the partial-overlap term")
    args = parser.parse_args()
    try:
        records = loads(args.json.read_text(encoding="utf-8"))
        print(json.dumps(graph(records, repeated=args.repeated,
                               max_only=args.max_only), allow_nan=False, indent=2))
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
