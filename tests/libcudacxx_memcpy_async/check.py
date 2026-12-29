"""python3 -IB check.py PROGRAM ORDER...                  runs all memcpy_async + cuda::barrier checks across warp orders and scheduler-limit abort checks
python3 -IB check.py --early-fault CXX LIBCUDACXX       builds with CUDA_EMU_FAULT_MEMCPY_ASYNC_EARLY and verifies the fixture catches early completion
python3 -IB check.py --inventory CXX LIBCUDACXX [NVCC]  verifies cuda::barrier + memcpy_async overload inventory (implicit & explicit completion) and negative controls
python3 -IB check.py --gb10 PROGRAM ORDER...            compares gb10_check output bit-for-bit against GB10 golden.txt across warp schedules
python3 -IB check.py --wrong-guard CXX LIBCUDACXX       builds gb10_check with CUDA_EMU_FAULT_WRONG_GUARD and verifies golden comparison catches it
python3 -IB check.py --installed BUILD_DIR LIBCUDACXX   installs package to a clean prefix and runs standalone find_package consumer (job 480 + guards + early-completion)"""
import concurrent.futures, hashlib, os, pathlib, shutil, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
FLAGS = ["-std=c++17", "-ffp-contract=off", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-DCCCL_DISABLE_FP16_SUPPORT"]
WAIT_MSG = "a lane waits in libcu++ for another lane, which cannot run meanwhile"


def run_orders(program, orders):
    for order in orders:
        p = subprocess.run([program], env=dict(os.environ, CUDA_EMU_WARP_ORDER=order), capture_output=True, text=True)
        if p.returncode != 0:
            sys.exit(f"{order}: failed ({p.returncode})\n{p.stdout}\n{p.stderr}")
        print(f"{order}: {p.stdout.strip()}")

    if (CORE / "include/cuda/std/__thread/threading_support.h").is_file():
        for case, order in (
            ("sched_block_arrive_wait", "ascending"),
            ("sched_producer_consumer", "descending"),
            ("sched_device_blocks", "ascending"),
        ):
            p = subprocess.run([program, case], env=dict(os.environ, CUDA_EMU_WARP_ORDER=order), capture_output=True, text=True)
            if p.returncode == 0 or WAIT_MSG not in p.stderr:
                sys.exit(f"{case} ({order}): expected abort with {WAIT_MSG!r}, got rc={p.returncode}\n{p.stderr}")
            print(f"{case} ({order}): stopped as expected")
    else:
        print("scheduler-limit abort checks skipped (requires #220 threading_support.h)")


def early_fault(cxx, root):
    with tempfile.TemporaryDirectory() as tmp:
        exe = pathlib.Path(tmp) / "check_early"
        subprocess.run(
            [cxx, *FLAGS, "-w", "-O2", "-DCUDA_EMU_FAULT_MEMCPY_ASYNC_EARLY",
             "-I", CORE, "-I", CORE / "include", "-isystem", root,
             HERE / "check.cpp", CORE / "cuda_emu.cpp", CORE / "api.cpp",
             "-pthread", "-o", exe],
            check=True,
        )
        p = subprocess.run([exe], capture_output=True, text=True)
        if p.returncode == 0 or "early completion detected" not in p.stderr:
            sys.exit(f"early-completion control did not catch fault: rc={p.returncode}\n{p.stdout}\n{p.stderr}")
        print(f"early-completion control: caught ({p.stderr.strip()})")


def inventory(cxx, root, nvcc=None):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        # 1. Verify emulator host-C++ compilation of all public implicit & explicit completion forms
        subprocess.run(
            [cxx, *FLAGS, "-I", str(CORE), "-I", str(CORE / "include"), "-isystem", str(root),
             "-c", str(HERE / "inventory.cpp"), "-o", str(tmp / "inv_cxx.o")],
            check=True,
        )

        # 2. Verify real CUDA 13.5 device compilation (sm_121a) when nvcc is available
        if nvcc is None:
            cand = pathlib.Path(root).resolve().parents[1] / "bin/nvcc"
            nvcc = str(cand) if cand.is_file() else shutil.which("nvcc")
        nvcc_status = "skipped (nvcc not found)"
        if nvcc:
            subprocess.run(
                [nvcc, "-x", "cu", "-arch=sm_121a", "-std=c++17",
                 "-c", str(HERE / "inventory.cpp"), "-o", str(tmp / "inv_nvcc.o")],
                check=True,
            )
            nvcc_status = f"passed ({nvcc}, sm_121a)"

        # 3. Negative compile probes (wrong-overload / absent-member controls)
        head = (
            '#include "cuda_builtins.h"\n'
            '#include <cuda/barrier>\n'
            '#include <cuda/pipeline>\n'
            '#include <cuda/std/chrono>\n'
            'struct Comp { void operator()() const noexcept {} };\n'
            'struct NonTrivial { NonTrivial() {} NonTrivial(const NonTrivial&) {} };\n'
            'struct G { void sync() const {} size_t size() const { return 1; } size_t thread_rank() const { return 0; } };\n'
        )
        probes = [
            ("explicit_block_no_wait_parity", "no member named 'wait_parity'",
             "void f(cuda::barrier<cuda::thread_scope_block, Comp>& b) { b.wait_parity(false); }"),
            ("explicit_block_no_try_wait_for", "no member named 'try_wait_for'",
             "void f(cuda::barrier<cuda::thread_scope_block, Comp>& b) { (void)b.try_wait_for(b.arrive(), cuda::std::chrono::nanoseconds(0)); }"),
            ("implicit_thread_no_wait_parity", "is inaccessible",
             "void f(cuda::barrier<cuda::thread_scope_thread>& b) { b.wait_parity(false); }"),
            ("implicit_thread_private_token", "inaccessible",
             "using T = cuda::barrier<cuda::thread_scope_thread>::arrival_token;"),
            ("memcpy_async_align_lt_alignof", "alignment must be at least the alignof(T)",
             "void f(uint32_t* d, const uint32_t* s, cuda::barrier<cuda::thread_scope_block>& b) { cuda::memcpy_async(G{}, d, s, cuda::aligned_size_t<2>(4), b); }"),
            ("memcpy_async_non_trivially_copyable", "memcpy_async requires a trivially copyable type",
             "void f(NonTrivial* d, const NonTrivial* s, cuda::barrier<cuda::thread_scope_block>& b) { cuda::memcpy_async(d, s, sizeof(NonTrivial), b); }"),
            ("pipeline_commit_rejects_explicit_comp", "no matching function",
             "void f(cuda::pipeline<cuda::thread_scope_thread>& p, cuda::barrier<cuda::thread_scope_block, Comp>& b) { cuda::pipeline_producer_commit(p, b); }"),
        ]

        def check_probe(item):
            name, want, body = item
            p = subprocess.run(
                [cxx, *FLAGS, "-I", str(CORE), "-I", str(CORE / "include"), "-isystem", str(root),
                 "-c", "-x", "c++", "-", "-o", "/dev/null"],
                input=head + body + "\n",
                env=dict(os.environ, LC_ALL="C"),
                capture_output=True,
                text=True,
            )
            if p.returncode == 0 or want not in p.stderr:
                return f"{name}: expected failure containing {want!r}, got rc={p.returncode}\n{p.stderr[:1200]}"
            return None

        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            bad = [b for b in pool.map(check_probe, probes) if b]
        if bad:
            sys.exit("\n".join(bad))
        print(f"inventory: g++ emulator passed, nvcc {nvcc_status}, {len(probes)}/{len(probes)} negative controls caught")


def _digests(stream):
    r = {}
    while head := stream.readline():
        name, n = head.decode().split()
        words = stream.read(8 * int(n))
        if len(words) != 8 * int(n):
            sys.exit(f"short read for {name}")
        r[name] = f"{n} {hashlib.sha256(words).hexdigest()}"
    return r


def _compare_golden(program, order):
    with subprocess.Popen([program], stdout=subprocess.PIPE, env=dict(os.environ, CUDA_EMU_WARP_ORDER=order)) as p:
        given = _digests(p.stdout)
    if p.returncode != 0:
        sys.exit(f"{order}: {program} exited with {p.returncode}")
    want = {l.split()[2]: " ".join(l.split()[:2]) for l in (HERE / "golden.txt").read_text().splitlines() if l.strip()}
    if len(want) != 6 or sum(int(v.split()[0]) for v in want.values()) != 408 or given.keys() != want.keys():
        sys.exit(f"case mismatch: {sorted(given.keys() ^ want.keys())}")
    return sorted(n for n in want if given[n] != want[n])


def gb10_replay(program, orders):
    for order in orders:
        bad = _compare_golden(program, order)
        if bad:
            sys.exit(f"{order}: differed from GB10 golden.txt in {bad}")
        print(f"{order}: 6 cases (408 words) bit-exact with GB10 golden.txt")


def wrong_guard(cxx, root):
    with tempfile.TemporaryDirectory() as tmp:
        exe = pathlib.Path(tmp) / "gb10_wrong_guard"
        subprocess.run(
            [cxx, *FLAGS, "-w", "-O2", "-DCUDA_EMU_FAULT_WRONG_GUARD",
             "-I", str(CORE), "-I", str(CORE / "include"), "-isystem", str(root),
             str(HERE / "gb10_check.cpp"), str(CORE / "cuda_emu.cpp"), str(CORE / "api.cpp"),
             "-pthread", "-o", str(exe)],
            check=True,
        )
        bad = _compare_golden(str(exe), "legacy")
        if bad != ["implicit_scopes_and_zero"]:
            sys.exit(f"wrong-guard control expected only ['implicit_scopes_and_zero'], got {bad}")
        print(f"wrong-guard control: caught in {bad}")


def installed(build_dir, root):
    build_dir = pathlib.Path(build_dir).resolve()
    repo_root = HERE.parents[1].resolve()
    cache = (build_dir / "CMakeCache.txt").read_text()
    build_type = next((l.split("=", 1)[1].strip() for l in cache.splitlines() if l.startswith("CMAKE_BUILD_TYPE:")), "Release")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        prefix = tmp / "install"
        src = tmp / "consumer"
        bld = tmp / "build"
        src.mkdir()
        subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(prefix)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, "-IB", str(repo_root / "tools/check_core.py"), "--package", str(prefix)], check=True)
        for name in ("gb10_cases.h", "gb10_check.cpp", "check.cpp"):
            shutil.copy2(HERE / name, src / name)
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(memcpy_async_installed_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator REQUIRED CONFIG)\n"
            "add_executable(ma_gb10 gb10_check.cpp)\n"
            "add_executable(ma_wrong_guard gb10_check.cpp)\n"
            "add_executable(ma_cpu check.cpp)\n"
            "add_executable(ma_early_fault check.cpp)\n"
            "foreach(tgt ma_gb10 ma_wrong_guard ma_cpu ma_early_fault)\n"
            "  target_link_libraries(${tgt} PRIVATE cuda_emulator::cuda_emulator)\n"
            "  set_target_properties(${tgt} PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)\n"
            "  target_compile_definitions(${tgt} PRIVATE CCCL_DISABLE_FP16_SUPPORT)\n"
            f'  target_include_directories(${{tgt}} SYSTEM PRIVATE "{pathlib.Path(root).resolve()}")\n'
            "endforeach()\n"
            "target_compile_definitions(ma_wrong_guard PRIVATE CUDA_EMU_FAULT_WRONG_GUARD)\n"
            "target_compile_definitions(ma_early_fault PRIVATE CUDA_EMU_FAULT_MEMCPY_ASYNC_EARLY)\n"
        )
        subprocess.run(
            ["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}", f"-DCMAKE_PREFIX_PATH={prefix}"],
            check=True, stdout=subprocess.DEVNULL,
        )
        for meta in (bld / "CMakeCache.txt", bld / "CMakeFiles/ma_gb10.dir/link.txt", bld / "CMakeFiles/ma_cpu.dir/link.txt"):
            if meta.is_file() and str(repo_root) in meta.read_text():
                sys.exit(f"installed consumer referenced source tree in {meta.name}")
        subprocess.run(["cmake", "--build", str(bld), "-j"], check=True, stdout=subprocess.DEVNULL)

        # 1. Exact GB10 job 480 replay across 4 warp schedules (implicit + explicit completion + guards)
        gb10_replay(str(bld / "ma_gb10"), ("legacy", "ascending", "descending", "interleaved:3"))

        # 2. Untouched guard bytes & deferred completion CPU checks across 4 warp schedules
        for order in ("legacy", "ascending", "descending", "interleaved:3"):
            p = subprocess.run([str(bld / "ma_cpu")], env=dict(os.environ, CUDA_EMU_WARP_ORDER=order), capture_output=True, text=True)
            if p.returncode != 0:
                sys.exit(f"installed {build_type} ma_cpu ({order}): failed ({p.returncode})\n{p.stdout}\n{p.stderr}")

        # 3. Wrong-guard control caught solely in ['implicit_scopes_and_zero']
        bad_guard = _compare_golden(str(bld / "ma_wrong_guard"), "legacy")
        if bad_guard != ["implicit_scopes_and_zero"]:
            sys.exit(f"installed wrong-guard control expected only ['implicit_scopes_and_zero'], got {bad_guard}")

        # 4. Early-completion control caught
        p_early = subprocess.run([str(bld / "ma_early_fault")], capture_output=True, text=True)
        if p_early.returncode == 0 or "early completion detected" not in p_early.stderr:
            sys.exit(f"installed early-completion control did not catch fault: rc={p_early.returncode}\n{p_early.stdout}\n{p_early.stderr}")

        print(f"installed {build_type} consumer: job 480 (6 cases, 408 words) bit-exact across 4 schedules, guards ok, wrong-guard caught in {bad_guard}, early-completion caught, no source-tree links")


def main():
    if sys.argv[1] == "--early-fault":
        return early_fault(sys.argv[2], sys.argv[3])
    if sys.argv[1] == "--inventory":
        return inventory(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    if sys.argv[1] == "--gb10":
        return gb10_replay(sys.argv[2], sys.argv[3:])
    if sys.argv[1] == "--wrong-guard":
        return wrong_guard(sys.argv[2], sys.argv[3])
    if sys.argv[1] == "--installed":
        return installed(sys.argv[2], sys.argv[3])
    return run_orders(sys.argv[1], sys.argv[2:])


if __name__ == "__main__":
    sys.exit(main())
