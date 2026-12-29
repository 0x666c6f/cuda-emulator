# SPDX-License-Identifier: Apache-2.0
"""Exact device digest, counter checks, roof and input-validation controls."""
import copy
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from statistics import median

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import gb10 as model  # noqa: E402

DIGEST = "ea8e252248548aba8232eeb6cbb8440fc71a6e2f0c7b890940244b98d7cd2343"


def reference():
    mask = 2 ** 32 - 1
    data = [((j * 0x9e3779b9) ^ (j * j + 31)) & mask for j in range(7 * 128 * 8)]
    output = bytearray()
    for stride, step in ((1, 1), (8, 4)):
        totals = [0] * 28
        for cta in range(7):
            array = [data[(128 * cta + i) * stride] for i in range(128)]
            z = []
            for t, x in enumerate(array):
                y = array[(t * step) % 128]
                z.append((x ^ y if t % 2 else x + y) & mask)
            for t in range(128):
                value = z[t ^ 1]
                output.extend(struct.pack("<I", value))
                totals[cta * 4 + t % 4] += value
        output.extend(struct.pack("<28I", *(x & mask for x in totals)))
    return output


def refusal(call, why):
    try:
        call()
    except ValueError as err:
        if why in str(err):
            return
        raise
    raise AssertionError("incorrectly accepted " + why)


def check_device(trace, plain, directory):
    oracle = reference()
    assert len(oracle) == 7392 and hashlib.sha256(oracle).hexdigest() == DIGEST
    assert subprocess.check_output([plain]) == oracle
    assert subprocess.check_output([trace, "1", str(directory / "test")]) == oracle
    for i in (0, 3584, 3696, 7391):
        changed = bytearray(oracle)
        changed[i] ^= 0x80
        assert hashlib.sha256(changed).hexdigest() != DIGEST
    result = []
    for scattered, name in enumerate(("linear", "scattered")):
        path = directory / ("test-" + name + ".json")
        raw = json.loads(path.read_text())
        profile = model.loads(path.read_text())[0]
        c = profile["counts"]
        assert profile["kernel"] == name and profile["registers"] == 14
        assert profile["blocks"] == 7 and profile["threads"] == 128 and profile["shared"] == 512
        assert len(raw["sample"]) == 7 and len(profile["regions"]) == 4
        assert c["warps"]["branch"] == c["divergent"] == c["warps"]["block_barrier"] == 28
        assert c["splits"] == 56 and c["lanes"]["integer"] == c["lanes"]["logic"] == 448
        assert c["lanes"]["atomic"] == 896 and c["atomic_excess"] == 28 * 28
        assert c["read"] == c["written"] == 2 * 3584 and c["unique_read"] == 4032
        assert c["read_sectors"] == [140, 924][scattered] and c["write_sectors"] == 140
        assert c["excess_sectors"] == [0, 784][scattered] and c["uncoalesced"] == [0, 28][scattered]
        assert c["waves"] == 56 and c["bank_extra"] == [0, 84][scattered]
        assert c["shared_read"] == c["shared_write"] == 3584 and c["bank_peak"] == [1, 4][scattered]
        assert c["warp_max"] == 10 and c["longest.exchange"] == 1
        regions = {(r["name"], r["write"]): r for r in profile["regions"]}
        for direction in (0, 1):
            sums = regions["sums", direction]
            assert sums["requests"] == 28 and sums["block_unique"] == sums["intervals"] == 7
            assert sums["distinct"] == 4 and sums["reuse"][0] == 3
        assert regions["data", 0]["distinct"] == [112, 896][scattered]
        estimate = model.predict(profile)
        assert estimate["occupancy"]["blocks_per_sm"] == 12
        assert estimate["sms"] == 7 and estimate["waves"] == 1
        assert estimate["bound"] == "launch" and estimate["limiter"] == "setup"
        assert 0 < estimate["predicted_us"] < 10 and estimate["divergent_fraction"] == 1
        assert estimate["active_lane_fraction"] == .9
        argv = [sys.executable, "-IB", str(HERE / "gb10.py"), str(path)]
        assert json.loads(subprocess.check_output(argv))["kernels"][0] == estimate
        raw["sample"][0]["cta"] = 1
        refusal(lambda: model.summarize(raw), "CTAs")
        path.write_text(json.dumps(raw))
        proc = subprocess.run(argv, capture_output=True, check=False)
        assert proc.returncode == 2 and b"CTAs" in proc.stderr and not proc.stdout
        result.append(profile)
    a, b = map(model.predict, result)
    assert a["sector_efficiency"] > b["sector_efficiency"]
    assert a["compute_us"]["load_store"] < b["compute_us"]["load_store"]
    assert a["bandwidth_us"]["dram"] < b["bandwidth_us"]["dram"]
    cold = model.graph(result)
    hot = model.graph(result, repeated=True)
    assert not cold["cache_resident"] and hot["cache_resident"]
    assert cold["predicted_us"] == a["predicted_us"] + b["predicted_us"]
    assert all(row["dram_bytes"] == [0, 0] for row in hot["kernels"])
    return result[0]


def check_limits(p):
    for nt, regs, static, dynamic, resident in [
        (1, 8, 0, 0, 24), (96, 32, 0, 0, 16), (128, 72, 12288, 0, 7),
        (128, 49, 12288, 0, 7), (256, 32, 0, 37920, 2),
        (1024, 64, 0, 0, 1), (128, 16, 0, 101376, 1), (32, 255, 0, 0, 8)]:
        assert model.occupancy(nt, regs, static, dynamic)["blocks_per_sm"] == resident
    for args, why in [((0, 12, 0, 0), "threads"), ((1024, 65, 0, 0), "registers per block"),
                      ((16, 8, 0, 101377), "shared memory"), ((32, 256, 0, 0), "registers"),
                      ((1025, 1, 0, 0), "threads"), ((True, 16, 0, 0), "threads")]:
        refusal(lambda: model.occupancy(*args), why)
    refusal(lambda: model.loads('{"x":0,"x":1}'), "duplicate")
    refusal(lambda: model.loads('[0]'), "profile")
    refusal(lambda: model.graph([]), "empty")
    refusal(lambda: model.predict(dict(p, foo=1)), "profile key")
    refusal(lambda: model.predict(dict(p, launch="other")), "launch")
    refusal(lambda: model.predict(dict(p, native_issue={})), "compiler class")
    refusal(lambda: model.predict(dict(p, native_issue=dict.fromkeys(model.ISSUE, float("inf")))), "issue")
    for path, invalid, why in [
        (("counts", "read"), 0, "bytes"), (("counts", "read_lines"), -1, "read_lines"),
        (("counts", "warps", "load"), 0, "lane mask"), (("counts", "divergent"), 29, "branch"),
        (("counts", "atomic_excess"), 896, "atomic"), (("counts", "bank_peak"), 33, "banks"),
        (("regions", 0, "reuse", 0), 999, "histogram"), (("regions", 0, "requests"), 1, "sector"),
        (("regions", 0, "requests"), 113, "region traffic"),
        (("regions", 0, "size"), 1, "sector"), (("regions", 0, "write"), 2, "direction")]:
        v = copy.deepcopy(p)
        obj = v
        for key in path[:-1]:
            obj = obj[key]
        obj[path[-1]] = invalid
        refusal(lambda: model.predict(v), why)
    # A clock, application timing or speedup cannot be hidden on the input.
    refusal(lambda: model.predict(dict(p, predicted_us=1)), "profile key")
    refusal(lambda: model.predict(p, warm={"missing"}), "warm region")


def check_roofs(p):
    c = {k: 0 for k in model.FIELDS}
    c.update(warps=dict.fromkeys(model.KINDS, 0), lanes=dict.fromkeys(model.KINDS, 0))
    n = 48 * 12 * 4 * 4096
    v = dict(p, counts=c, blocks=48 * 12)
    del v["regions"]
    c.update(warp_max=4096)
    c["warps"]["fma"] = n
    c["lanes"]["fma"] = 32 * n
    a = model.predict(v)
    assert a["bound"] == "compute"
    c["longest.arithmetic"] = 4096
    v["registers"] = 255
    assert model.predict(v)["bound"] == "latency"
    c["longest.arithmetic"] = 0
    v["registers"] = 14
    c["warps"].update(fma=0, load=n)
    c["lanes"].update(fma=0, load=n*32)
    c.update(read=128*n, unique_read=128*n, read_sectors=4*n, read_lines=n)
    b = model.predict(v)
    assert b["bound"] == "bandwidth" and b["limiter"] == "dram"
    assert b["dram_bytes"][0] == n*128
    c.update(read_lines=32*n, read_sectors=32*n, uncoalesced=n, excess_sectors=28*n)
    d = model.predict(v)
    assert d["dram_bytes"][0] == n*2048 and d["sector_efficiency"] == .125
    assert d["l2_service_bytes"][0] == 2*d["l2_bytes"][0]
    assert d["predicted_us"] > b["predicted_us"] > a["predicted_us"]
    assert model.predict(v, max_only=True)["predicted_us"] < d["predicted_us"]
    c["warps"].update(load=0, tensor16=n)
    c["lanes"].update(load=0, tensor16=n*32)
    c.update(read=0, unique_read=0, read_sectors=0, read_lines=0, uncoalesced=0, excess_sectors=0)
    assert model.predict(v)["limiter"] == "tensor"
    ratios = [(both - max(read, alu)) / min(read, alu)
              for _, _, read, alu, both in model.M["unhidden_ratios"]]
    assert len(ratios) == 6 and median(ratios) == model.M["unhidden_fraction"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        profile = check_device(sys.argv[1], sys.argv[2], Path(tmp))
        check_limits(profile)
        check_roofs(profile)
    print("GB10 digest and 4 planted faults, CTA counts, occupancy, 4 roofs, validation passed")
