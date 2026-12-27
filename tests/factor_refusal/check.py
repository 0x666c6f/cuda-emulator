# SPDX-License-Identifier: Apache-2.0
"""Build and run K09 host validation and factor-commit refusal boundaries from pinned consumer blobs."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMMIT = "eff3b1e192c37b7dc3b488ab34ab483c58a8927a"
TREE = "87f1518fa411f0170a2ec5d301c56be7af2359c8"

PINS = {
    "cuda/tests/gdp_factor.rs": (
        "be52b2cdf0b6d63aee21ba9b5282ef73c2f2ba5d",
        "d156e79fb86be642247258e2fa1ed97c65777e6b7e1e3dc02375306ea15d68b6",
    ),
    "cuda/kernels/k09_decode.cu": (
        "da8062482b687ba0ce302e93d4825184e9cd8b56",
        "5d771f407941fcb61c3053a308b34925d9bff6c7ba911654a9448ec1fed7019a",
    ),
    "cuda/kernels/k09_gdp.cuh": (
        "410ab80770f44d2c351c0dc2cea232f9e29c0f01",
        "205a380f2b6d955268df9871a74360b50c4cf2b835ee794fa5feb014f1ad3387",
    ),
    "cuda/kernels/common.cuh": (
        "2c79fd93b7a66a3aaa7be7acba1f725ba1280df0",
        "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    ),
    "cuda/include/sparkplug_cuda.h": (
        "53dc3b5d568a7fd207349b98ce138fe1fef57589",
        "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    ),
    "cuda/shim/rt_internal.h": (
        "d36ad93ab79e1cc88b83ddbee270dc4be5f8d1f0",
        "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
    ),
    "cuda/src/device.rs": (
        "8227ecd9b9fc67d6976c9759db02329796a08bfb",
        "3e077bb5b5493c93eb20214e40c689fb3efd847bc77ee0b5f87ac521cd67be54",
    ),
    "core/src/backend.rs": (
        "d63c5b9aa4371b57a36fee5c808bfcc331273d9c",
        "58c6ab6fd4e1c79a0a4b5a52091fb340815ac2690e8be19639db9fc88c0859b6",
    ),
    "core/src/geometry.rs": (
        "ce7628e039ea96b0977b6b34fba9011a640ef1f9",
        "f15c4e067a848af43af4578c25c4266eba140318a6e9b6aa92e973001a2ea853",
    ),
    "core/src/error.rs": (
        "8e55ce45b3f58ac987acbdbcfd613e8a5f357283",
        "d5ee8458d8b86e45baa7f0d64bb9666ff0ded7228e4974a450ce1e913d22cf9d",
    ),
}


def read_all(repo):
    revs = subprocess.check_output(
        ["git", "--no-replace-objects", "-C", repo, "rev-parse", f"{COMMIT}^{{commit}}", f"{COMMIT}^{{tree}}"],
        text=True,
        timeout=10,
    ).splitlines()
    if revs != [COMMIT, TREE]:
        raise ValueError(f"unexpected Sparkplug commit or tree: {revs!r}")
    sources = {}
    for path, (want_blob, want_sha256) in PINS.items():
        data = subprocess.check_output(
            ["git", "--no-replace-objects", "-C", repo, "cat-file", "blob", f"{COMMIT}:crates/sparkplug-{path}"],
            timeout=10,
        )
        got_blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        got_sha256 = hashlib.sha256(data).hexdigest()
        if got_blob != want_blob or got_sha256 != want_sha256:
            raise ValueError(f"pin mismatch for {path}")
        sources[path] = data.decode("utf-8")
    return sources


def lines(source, first, last):
    # Inclusive, one-based ranges only on verified pinned sources.
    return "".join(source.splitlines(keepends=True)[first - 1 : last])


def prepare(repo, tmp):
    src = read_all(repo)
    (tmp / "sparkplug_cuda.h").write_text(src["cuda/include/sparkplug_cuda.h"], encoding="utf-8")
    (tmp / "rt_internal.h").write_text(src["cuda/shim/rt_internal.h"], encoding="utf-8")

    adapter = (ROOT / "adapters/sparkplug/runtime.cpp").read_text(encoding="utf-8")
    start = adapter.index("SpkStatus spk_fail(")
    fail = adapter[start : adapter.index("\n}", start) + 2]

    common = src["cuda/kernels/common.cuh"]
    spk_args = lines(common, 328, 332)
    spk_up = lines(common, 398, 398)
    if not spk_args.startswith("#define SPK_ARGS(rt, a, name)") or "spk_up(" not in spk_up:
        raise ValueError("unexpected common.cuh slices")

    gdp_cuh = src["cuda/kernels/k09_gdp.cuh"]
    factor_fn = lines(gdp_cuh, 84, 84)
    if "factor_floats(uint32_t nh, uint32_t dk, uint32_t dv)" not in factor_fn:
        raise ValueError("unexpected k09_gdp.cuh factor_floats slice")

    kernel = src["cuda/kernels/k09_decode.cu"]
    host_types = (
        fail
        + "\n"
        + spk_args
        + spk_up
        + lines(gdp_cuh, 13, 15)
        + factor_fn
        + lines(kernel, 32, 78)
    )
    (tmp / "host_types.inc").write_text(host_types, encoding="utf-8")

    decode = lines(kernel, 351, 458)
    sig = 'extern "C" SpkStatus spk_k_gdp_decode('
    boundary = "factor_floats(p.nh, p.dk, p.dv) > (uint64_t)p.dv * p.dk"
    if not decode.startswith(sig) or not decode.endswith("}\n"):
        raise ValueError("unexpected spk_k_gdp_decode bounds")
    if decode.count(boundary) != 1 or decode.count("p.rows > kMaxRows") != 1:
        raise ValueError("missing or ambiguous K09 refusal guard")

    normal = decode.replace(sig, "static SpkStatus normal_guard(", 1)
    mutant = normal.replace("static SpkStatus normal_guard(", "static SpkStatus weak_guard(", 1).replace(
        boundary, boundary + " + 1u", 1
    )
    (tmp / "guards.inc").write_text(normal + "\n" + mutant, encoding="utf-8")

    backend = src["core/src/backend.rs"]
    error = src["core/src/error.rs"]
    geometry = src["core/src/geometry.rs"]
    device = src["cuda/src/device.rs"]
    test = src["cuda/tests/gdp_factor.rs"]

    rust = (
        lines(backend, 16, 16)
        + lines(backend, 20, 26)
        + lines(backend, 792, 823)
        + lines(backend, 1488, 1494)
        + lines(error, 16, 28)
        + lines(geometry, 15, 70)
        + lines(device, 20, 29)
        + "pub struct Device {\n    pub rt: *mut SpkRt,\n}\nimpl Device {\n"
        + lines(device, 135, 148)
        + "    pub fn launch_gdp_decode(&mut self, a: &SpkGdpDecodeArgs) -> Result<(), BackendError> {\n"
        + "        let _ = entry_count(a.rows, a.entry_rows)?;\n"
        + "        let s = unsafe { ffi::spk_k_gdp_decode(self.rt, a) };\n"
        + '        self.check(s, "K09")\n'
        + "    }\n}\n"
        + lines(test, 18, 23)
        + "pub const G_GEOM: GdpGeom = G;\n"
        + "pub const D_MODEL: usize = D;\n"
        + "pub const MAX_WINDOW_ROWS: u32 = BUF_ROWS as u32;\n"
        + "pub fn base_args(ptrs: [Dev; 10]) -> SpkGdpDecodeArgs {\n"
        + "    let [u, x, out, decay_beta, conv, decay_params, o_norm_weight, ctl, slot, records] = ptrs;\n"
        + "    let g = G;\n"
        + "    let ring_offset = g.state_bytes();\n"
        + lines(test, 97, 116)
        + "    SpkGdpDecodeArgs { flags: SPK_GDP_FACTOR_COMMIT, ..a }\n}\n"
        + "pub fn consumer_refusals(a: SpkGdpDecodeArgs, mut visit: impl FnMut(SpkGdpDecodeArgs, bool)) {\n"
        + lines(test, 312, 316)
        + "        visit(call, invalid);\n    }\n}\n"
    )
    if rust.count("{") != rust.count("}"):
        raise ValueError("unbalanced generated Rust source")
    (tmp / "consumer.rs").write_text(rust, encoding="utf-8")


def main(repo):
    with tempfile.TemporaryDirectory(prefix="factor-refusal-") as directory:
        tmp = Path(directory)
        prepare(repo, tmp)
        obj = tmp / "guard.o"
        exe = tmp / "probe"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                tmp,
                "-I",
                ROOT / "emu/include",
                "-c",
                HERE / "guard.cpp",
                "-o",
                obj,
            ],
            check=True,
            timeout=30,
        )
        subprocess.run(["ar", "rcs", tmp / "libfactor_guard.a", obj], check=True, timeout=10)
        (tmp / "probe.rs").write_bytes((HERE / "probe.rs").read_bytes())
        subprocess.run(
            [
                "rustc",
                "--edition=2021",
                "-Dwarnings",
                "-Ccodegen-units=1",
                "-L",
                f"native={tmp}",
                "-l",
                "static=factor_guard",
                tmp / "probe.rs",
                "-o",
                exe,
            ],
            check=True,
            timeout=45,
        )
        subprocess.run([exe], check=True, timeout=10)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: check.py SPARKPLUG_GIT_REPOSITORY")
    main(sys.argv[1])
